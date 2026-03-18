import os
import math
import random
import logging
import sys
from pathlib import Path
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
from .data_loader import QuarterDataset, collate_batch
from .model import vae_kld, info_nce
from .models.nextbasket_baseline import NextBasketModelBaseline
from .models.nextbasket_no_dot import NextBasketModelNoDot
from .models.nextbasket_no_userpref import NextBasketModelNoUserPref
from .models.nextbasket_no_repeat import NextBasketModelNoRepeat
from .models.nextbasket_no_pricevae import NextBasketModelNoPriceVAE
from .models.nextbasket_no_infonce import NextBasketModelNoInfoNCE
from .models.nextbasket_only_ubi import NextBasketModelOnlyUBI
from .models.nextbasket_only_itemmeta import NextBasketModelOnlyItemMeta
from .models.nextbasket_attn_seq import NextBasketModelAttnSeq
from .models.nextbasket_no_price_all import NextBasketModelNoPriceAll

def auc_score(scores, labels):
    s = scores.detach().cpu().numpy()
    y = labels.detach().cpu().numpy()
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    import numpy as np
    r = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty_like(r)
    ranks[r] = np.arange(r.size)
    rp = ranks[: len(pos)]
    auc = (rp.sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))
    return float(auc)

USE_PAPER_METRICS = True

def metrics_at_k_old(logits, targets, ks):
    res = {}
    probs = torch.sigmoid(logits)
    bsz, V = probs.shape
    for k in ks:
        topk = torch.topk(probs, k=k, dim=1).indices
        hit = 0
        prec = 0.0
        rec = 0.0
        ndcg = 0.0
        for i in range(bsz):
            tg = targets[i].nonzero().squeeze(-1)
            tk = topk[i]
            if tg.numel() == 0:
                continue
            inter = set(tg.tolist()).intersection(set(tk.tolist()))
            hit += 1 if len(inter) > 0 else 0
            prec += len(inter) / k
            rec += len(inter) / max(1, tg.numel())
            dcg = 0.0
            for j, idx in enumerate(tk.tolist()):
                if idx in inter:
                    dcg += 1.0 / math.log2(j + 2)
            idcg = sum([1.0 / math.log2(j + 2) for j in range(min(k, tg.numel()))])
            ndcg += (dcg / idcg) if idcg > 0 else 0.0
        res[f"precision@{k}"] = prec / bsz
        res[f"recall@{k}"] = rec / bsz
        res[f"hr@{k}"] = hit / bsz
        res[f"ndcg@{k}"] = ndcg / bsz
    flat_auc = 0.0
    for i in range(bsz):
        flat_auc += auc_score(probs[i], targets[i])
    res["auc"] = flat_auc / bsz
    return res

def metrics_at_k_paper(logits, targets, ks):
    res = {}
    probs = torch.sigmoid(logits)
    bsz, V = probs.shape
    for k in ks:
        topk = torch.topk(probs, k=k, dim=1).indices
        hr_num = 0.0
        hr_den = 0.0
        prec_sum = 0.0
        rec_sum = 0.0
        valid = 0
        ndcg_sum = 0.0
        for i in range(bsz):
            tg = targets[i].nonzero().squeeze(-1)
            tk = topk[i]
            tg_list = tg.tolist()
            tk_list = tk.tolist()
            inter = set(tg_list).intersection(set(tk_list))
            hit_cnt = float(len(inter))
            hr_num += hit_cnt
            hr_den += float(max(0, len(tg_list)))
            if len(tg_list) > 0:
                valid += 1
                prec_sum += hit_cnt / float(k)
                rec_sum += hit_cnt / float(len(tg_list))
                dcg = 0.0
                for j, idx in enumerate(tk_list):
                    if idx in inter:
                        dcg += 1.0 / math.log2(j + 2)
                idcg = sum([1.0 / math.log2(j + 2) for j in range(min(k, len(tg_list)))])
                ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0
        res[f"hr@{k}"] = (hr_num / hr_den) if hr_den > 0 else 0.0
        res[f"precision@{k}"] = (prec_sum / valid) if valid > 0 else 0.0
        res[f"recall@{k}"] = (rec_sum / valid) if valid > 0 else 0.0
        res[f"ndcg@{k}"] = (ndcg_sum / valid) if valid > 0 else 0.0
        p = res[f"precision@{k}"]
        r = res[f"recall@{k}"]
        res[f"f1@{k}"] = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    flat_auc = 0.0
    for i in range(bsz):
        flat_auc += auc_score(probs[i], targets[i])
    res["auc"] = flat_auc / bsz
    return res

def metrics_at_k(logits, targets, ks):
    return metrics_at_k_paper(logits, targets, ks) if USE_PAPER_METRICS else metrics_at_k_old(logits, targets, ks)

def _eval_full(model, adj1, adj2, samples, num_items, device, ks):
    totals = {}
    count = 0
    for i in range(0, len(samples), 256):
        batch_s = samples[i:i+256]
        if not batch_s:
            continue
        batch = collate_batch(batch_s, num_items)
        for k in batch:
            batch[k] = batch[k].to(device)
        logits, item_emb, mu, logvar, recon, _ = model(adj1, adj2, batch)
        m = metrics_at_k(logits, batch["targets"], ks)
        bsz = len(batch_s)
        for k in m:
            totals[k] = totals.get(k, 0.0) + m[k] * bsz
        count += bsz
    for k in totals:
        totals[k] = totals[k] / max(1, count)
    return totals

def train_quarter(data_dir, quarter, device, limit_samples=None, epochs=3, model_name="baseline",
                  alpha_kld=0.1, beta_recon=1.0, gamma_nce=0.1, split_ratios=(0.7, 0.1, 0.2), eval_scope="earlier",
                  split_mode="ratio", window_days=(60, 15, 15)):
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    ds = QuarterDataset(data_dir, quarter)
    # 防泄漏：按用户时间划分，并仅用训练历史篮构图
    if split_mode == "calendar":
        (train_s, val_s, test_s,
         train_baskets, val_baskets, test_baskets,
         train_hist_baskets, val_hist_baskets, test_hist_baskets) = ds.get_samples_by_calendar(window_days=window_days, ratios=None)
    else:
        (train_s, val_s, test_s,
         train_baskets, val_baskets, test_baskets,
         train_hist_baskets, val_hist_baskets, test_hist_baskets) = ds.get_samples_by_user_time(ratios=split_ratios)
    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(str(logs_dir / f"train_{quarter}_{model_name}_{ts}.log"))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    adj1_train, _ = ds.build_graph_ubi(allowed_baskets=train_hist_baskets)
    if eval_scope == "same":
        adj1_val, _ = ds.build_graph_ubi(allowed_baskets=val_hist_baskets)
        adj1_test, _ = ds.build_graph_ubi(allowed_baskets=test_hist_baskets)
    else:
        adj1_val, _ = ds.build_graph_ubi(allowed_baskets=train_hist_baskets)
        adj1_test, _ = ds.build_graph_ubi(allowed_baskets=(train_hist_baskets | val_hist_baskets))
    include_pricelevel = (model_name != "no_price_all")
    adj2_train, _, _, num_freq = ds.build_graph_itemmeta(allowed_baskets=train_hist_baskets, include_pricelevel=include_pricelevel)
    if eval_scope == "same":
        adj2_val, _, _, _ = ds.build_graph_itemmeta(allowed_baskets=val_hist_baskets, include_pricelevel=include_pricelevel)
        adj2_test, _, _, _ = ds.build_graph_itemmeta(allowed_baskets=test_hist_baskets, include_pricelevel=include_pricelevel)
    else:
        adj2_val, _, _, _ = ds.build_graph_itemmeta(allowed_baskets=train_hist_baskets, include_pricelevel=include_pricelevel)
        adj2_test, _, _, _ = ds.build_graph_itemmeta(allowed_baskets=(train_hist_baskets | val_hist_baskets), include_pricelevel=include_pricelevel)
    adj1_train = adj1_train.to(device)
    adj1_val = adj1_val.to(device)
    adj1_test = adj1_test.to(device)
    adj2_train = adj2_train.to(device)
    adj2_val = adj2_val.to(device)
    adj2_test = adj2_test.to(device)
    model_map = {
        "baseline": NextBasketModelBaseline,
        "no_dot": NextBasketModelNoDot,
        "no_userpref": NextBasketModelNoUserPref,
        "no_repeat": NextBasketModelNoRepeat,
        "no_pricevae": NextBasketModelNoPriceVAE,
        "no_price_all": NextBasketModelNoPriceAll,
        "no_infonce": NextBasketModelNoInfoNCE,
        "only_ubi": NextBasketModelOnlyUBI,
        "only_itemmeta": NextBasketModelOnlyItemMeta,
        "attn_seq": NextBasketModelAttnSeq,
    }
    ModelCls = model_map.get(model_name, NextBasketModelBaseline)
    model = ModelCls((ds.num_users, ds.num_baskets, ds.num_items, ds.num_categories, ds.num_pricelevels, num_freq)).to(device)
    try:
        model_info = {
            "class": type(model).__name__,
            "emb_dim": getattr(model, "emb_dim", None),
            "gru_dim": getattr(getattr(model, "seq_gru", None).gru, "hidden_size", None) if getattr(model, "seq_gru", None) else None,
            "price_seq_len": getattr(getattr(model, "price_vae", None), "seq_len", None),
            "price_hidden": getattr(getattr(getattr(model, "price_vae", None), "fc1", None), "out_features", None),
            "price_z": getattr(getattr(getattr(model, "price_vae", None), "fc_mu", None), "out_features", None),
            "use_dot": getattr(model, "use_dot", None),
            "use_userpref": getattr(model, "use_userpref", None),
            "use_repeat": getattr(model, "use_repeat", None),
            "use_pricevae": getattr(model, "use_pricevae", None),
            "use_ubi": getattr(model, "use_ubi", None),
            "use_itemmeta": getattr(model, "use_itemmeta", None),
            "attn_seq": getattr(model, "attn_seq", None),
            "disable_infonce": getattr(model, "disable_infonce", None),
        }
    except Exception:
        model_info = {"class": type(model).__name__}
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1, verbose=False)
    ks = [5, 10, 15, 20, 25, 30]
    logger = logging.getLogger(f"train_{quarter}_{model_name}")
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.info(f"seed={seed} device={device}")
    logger.info(f"model={model_name} USE_PAPER_METRICS={USE_PAPER_METRICS} alpha_kld={alpha_kld} beta_recon={beta_recon} gamma_nce={gamma_nce}")
    logger.info(f"limit_samples={limit_samples}")
    logger.info(f"split_ratios={split_ratios}")
    logger.info(f"split_mode={split_mode} window_days={window_days}")
    logger.info(f"eval_scope={eval_scope}")
    logger.info(f"model_params: {model_info}")
    logger.info(f"data_dims: users={ds.num_users} baskets={ds.num_baskets} items={ds.num_items} categories={ds.num_categories} pricelevels={ds.num_pricelevels} freqlevels={num_freq} include_pricelevel={include_pricelevel}")
    leak_train = sum(1 for s in train_s if s.get("target_basket_id") in train_hist_baskets)
    if eval_scope == "same":
        leak_val = sum(1 for s in val_s if s.get("target_basket_id") in val_hist_baskets)
        leak_test = sum(1 for s in test_s if s.get("target_basket_id") in test_hist_baskets)
        logger.info(f"leakage_check: train_targets_in_train_hist={leak_train} val_targets_in_val_hist={leak_val} test_targets_in_test_hist={leak_test}")
    else:
        leak_val = sum(1 for s in val_s if s.get("target_basket_id") in train_hist_baskets)
        leak_test = sum(1 for s in test_s if s.get("target_basket_id") in (train_hist_baskets | val_hist_baskets))
        logger.info(f"leakage_check: train_targets_in_train_hist={leak_train} val_targets_in_train_hist={leak_val} test_targets_in_train_val_hist={leak_test}")
    logger.info(f"dataset sizes: train={len(train_s)} val={len(val_s)} test={len(test_s)}")
    pop_vec = ds.get_item_popularity().to(device)
    pop_alpha = 0.0
    best_val = -1.0
    best_state = None
    best_epoch = 0
    if isinstance(limit_samples, int) and limit_samples is not None and limit_samples > 0:
        train_s = train_s[:min(limit_samples, len(train_s))]
        val_lim = max(1, min(len(val_s), max(1, limit_samples // 10)))
        test_lim = max(1, min(len(test_s), max(1, limit_samples // 10)))
        val_s = val_s[:val_lim]
        test_s = test_s[:test_lim]
        logger.info(f"dataset sizes (after limit): train={len(train_s)} val={len(val_s)} test={len(test_s)}")
    for epoch in range(1, epochs + 1):
        random.shuffle(train_s)
        total_loss = 0.0
        for i in tqdm(range(0, len(train_s), 32), desc=f"Train {quarter} epoch {epoch}"):
            batch_s = train_s[i:i+32]
            if not batch_s:
                continue
            batch = collate_batch(batch_s, ds.num_items)
            for k in batch:
                batch[k] = batch[k].to(device)
            logits, item_emb, mu, logvar, recon, seq_rep = model(adj1_train, adj2_train, batch)
            logits = logits + pop_alpha * pop_vec.unsqueeze(0)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, batch["targets"], pos_weight=torch.tensor(2.0, device=device)
            )
            kld = vae_kld(mu, logvar)
            recon_mse = 0.0
            if getattr(model, "use_pricevae", False):
                seq_len = model.price_vae.seq_len
                price_seq = batch["price_seq"]
                if price_seq.size(1) >= seq_len:
                    price_target = price_seq[:, -seq_len:]
                else:
                    pad = torch.zeros((price_seq.size(0), seq_len - price_seq.size(1)), device=price_seq.device)
                    price_target = torch.cat([pad, price_seq], dim=1)
                recon_mse = F.mse_loss(recon, price_target)
            pos_idx = [t.nonzero().squeeze(-1) for t in batch["targets"]]
            q = seq_rep
            valid = [j for j, idx in enumerate(pos_idx) if idx.numel() > 0]
            nce = 0.0
            if len(valid) > 0 and not getattr(model, "disable_infonce", False):
                q_valid = q[valid]
                pos_emb_valid = torch.stack([item_emb[pos_idx[j]].mean(dim=0) for j in valid], dim=0)
                neg_idx = torch.randint(0, ds.num_items, (len(valid), 64), device=device)
                neg_emb_valid = item_emb[neg_idx.view(-1)].view(len(valid), 64, -1).mean(dim=1)
                nce = info_nce(q_valid, pos_emb_valid, neg_emb_valid)
            # BPR ranking loss
            bpr = 0.0
            num_neg = 10
            for bi in range(logits.size(0)):
                p = pos_idx[bi]
                if p.numel() == 0:
                    continue
                p_item = p[0]
                pos_score = logits[bi, p_item]
                neg_samples = torch.randint(0, ds.num_items, (num_neg,), device=device)
                neg_scores = logits[bi, neg_samples]
                bpr += torch.mean(-torch.log(torch.sigmoid(pos_score - neg_scores)))
            bpr = bpr / max(1, logits.size(0))
            loss = bce + alpha_kld * kld + gamma_nce * nce + beta_recon * (recon_mse if isinstance(recon_mse, torch.Tensor) else torch.tensor(0.0, device=device)) + 0.0 * bpr
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total_loss += float(loss.item())
        logger.info(f"epoch {epoch} train_loss={total_loss/ max(1, (len(train_s)//32)):.4f}")
        m = _eval_full(model, adj1_val, adj2_val, val_s, ds.num_items, device, ks)
        logger.info(f"val_metrics: {m}")
        cur = m.get("recall@20", 0.0)
        sched.step(cur)
        if cur > best_val:
            best_val = cur
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        else:
            if epoch - best_epoch >= 2:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    res = _eval_full(model, adj1_test, adj2_test, test_s, ds.num_items, device, ks)
    logger.info(f"best_epoch={best_epoch} best_val_recall@20={best_val:.4f}")
    logger.info(f"test_metrics: {res}")
    try:
        import csv
        summ_path = Path("logs") / f"ablation_{quarter}_summary.csv"
        header = [
            "model", "best_epoch",
            "precision@5", "recall@5", "hr@5", "ndcg@5", "f1@5",
            "precision@10", "recall@10", "hr@10", "ndcg@10", "f1@10",
            "precision@15", "recall@15", "hr@15", "ndcg@15", "f1@15",
            "precision@20", "recall@20", "hr@20", "ndcg@20", "f1@20",
            "precision@25", "recall@25", "hr@25", "ndcg@25", "f1@25",
            "precision@30", "recall@30", "hr@30", "ndcg@30", "f1@30",
            "auc"
        ]
        row = [
            model_name, best_epoch,
            res.get("precision@5", 0.0), res.get("recall@5", 0.0), res.get("hr@5", 0.0), res.get("ndcg@5", 0.0), res.get("f1@5", 0.0),
            res.get("precision@10", 0.0), res.get("recall@10", 0.0), res.get("hr@10", 0.0), res.get("ndcg@10", 0.0), res.get("f1@10", 0.0),
            res.get("precision@15", 0.0), res.get("recall@15", 0.0), res.get("hr@15", 0.0), res.get("ndcg@15", 0.0), res.get("f1@15", 0.0),
            res.get("precision@20", 0.0), res.get("recall@20", 0.0), res.get("hr@20", 0.0), res.get("ndcg@20", 0.0), res.get("f1@20", 0.0),
            res.get("precision@25", 0.0), res.get("recall@25", 0.0), res.get("hr@25", 0.0), res.get("ndcg@25", 0.0), res.get("f1@25", 0.0),
            res.get("precision@30", 0.0), res.get("recall@30", 0.0), res.get("hr@30", 0.0), res.get("ndcg@30", 0.0), res.get("f1@30", 0.0),
            res.get("auc", 0.0)
        ]
        write_header = not summ_path.exists()
        with open(summ_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(header)
            w.writerow(row)
    except Exception:
        logger.exception("write summary failed")
    return res

def main():
    data_dir = str(Path("data/processed/graph_rec_ids").resolve())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    quarters = []  # 要训练的季度列表；未提供则默认 ["2022Q4"]
    model_name = "baseline"  # 训练的模型/消融变体名称
    epochs = 3  # 训练轮数（全数据上建议适当增减）
    limit = None  # 样本上限；None 表示使用全部数据
    alpha_kld = 0.1  # 价格VAE的KLD损失权重（仅启用PriceVAE时有效）
    beta_recon = 1.0  # 价格序列重构MSE权重（仅启用PriceVAE时有效）
    gamma_nce = 0.1  # InfoNCE对比损失权重（未禁用时有效）
    split_ratios = (0.7, 0.1, 0.2)
    eval_scope = "earlier"
    split_mode = "ratio"
    window_days = (60, 15, 15)
    price_alpha = None
    for arg in sys.argv[1:]:
        if arg.startswith("--model="):
            model_name = arg.split("=", 1)[1]
        elif arg.startswith("--epochs="):
            try:
                epochs = int(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg.startswith("--limit="):
            try:
                limit = int(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg.startswith("--alpha_kld="):
            try:
                alpha_kld = float(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg.startswith("--beta_recon="):
            try:
                beta_recon = float(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg.startswith("--gamma_nce="):
            try:
                gamma_nce = float(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg.startswith("--split="):
            try:
                parts = arg.split("=", 1)[1].split(",")
                if len(parts) == 3:
                    split_ratios = (float(parts[0]), float(parts[1]), float(parts[2]))
            except Exception:
                pass
        elif arg.startswith("--eval_scope="):
            v = arg.split("=", 1)[1]
            if v in ("earlier", "same"):
                eval_scope = v
        elif arg.startswith("--split_mode="):
            v = arg.split("=", 1)[1]
            if v in ("ratio", "calendar"):
                split_mode = v
        elif arg.startswith("--window_days="):
            try:
                parts = arg.split("=", 1)[1].split(",")
                if len(parts) == 3:
                    window_days = (int(parts[0]), int(parts[1]), int(parts[2]))
            except Exception:
                pass
        else:
            quarters.append(arg)
    if not quarters:
        quarters = ["2022Q4"]
    results = {}
    for q in quarters:
        res = train_quarter(data_dir, q, device, limit_samples=limit, epochs=epochs, model_name=model_name,
                            alpha_kld=alpha_kld, beta_recon=beta_recon, gamma_nce=gamma_nce, split_ratios=split_ratios,
                            eval_scope=eval_scope, split_mode=split_mode, window_days=window_days)
        results[q] = res
    print(results)

if __name__ == "__main__":
    main()