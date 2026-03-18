import logging
import sys
import time
import copy
import csv
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from .model import vae_kld, info_nce
from .data_loader import collate_batch, QuarterDataset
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
from .models.nextbasket_cross_attn import NextBasketModelCrossAttn
from .models.nextbasket_cross_attn_no_price_all import NextBasketModelCrossAttnNoPriceAll
from .models.nextbasket_ubi_attn_only import NextBasketModelUBIAttnOnly
from .models.nextbasket_cross_attn_deep import NextBasketModelCrossAttnDeep
from .models.nextbasket_cross_attn_deep_vae import NextBasketModelCrossAttnDeepVAE
from .models.nextbasket_cross_attn_deep_vae_contrastive import NextBasketModelCrossAttnDeepVAEContrastive

def _parse_seq_line(line):
    uid_str, seq_str = line.strip().split(":", 1)
    uid = int(uid_str.strip())
    baskets = []
    parts = [p.strip() for p in seq_str.strip().split("|") if p.strip()]
    for p in parts:
        tokens = p.strip().split()
        items = []
        for x in tokens:
            try:
                items.append(int(x))
            except Exception:
                pass
        baskets.append(items)
    return uid, baskets

def _parse_price_line(line):
    uid_str, seq_str = line.strip().split(":", 1)
    uid = int(uid_str.strip())
    baskets = []
    parts = [p.strip() for p in seq_str.strip().split("|") if p.strip()]
    for p in parts:
        vals = [float(x) for x in p.strip().split() if len(x)]
        baskets.append(vals)
    return uid, baskets

def supervised_contrastive_loss(features, labels, temperature=0.07, min_overlap=1, user_ids=None, time_idx=None, time_window=None):
    if features.size(0) <= 1:
        return torch.tensor(0.0, device=features.device)
    labels = (labels > 0).float()
    overlap = torch.matmul(labels, labels.t())
    mask = (overlap >= float(min_overlap)).float()
    if user_ids is not None:
        uid = user_ids.view(-1, 1)
        same_user = (uid == uid.t()).float()
        if time_idx is not None and time_window is not None:
            t = time_idx.view(-1, 1)
            dt = (t - t.t()).abs()
            time_mask = (dt <= int(time_window)).float()
            same_user = same_user * time_mask
        mask = torch.max(mask, same_user)
    features = F.normalize(features, dim=1)
    logits = torch.matmul(features, features.t()) / temperature
    logits_max = torch.max(logits, dim=1, keepdim=True).values
    logits = logits - logits_max.detach()
    self_mask = torch.eye(features.size(0), device=features.device)
    mask = mask - self_mask
    exp_logits = torch.exp(logits) * (1.0 - self_mask)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)
    mask_sum = mask.sum(dim=1)
    valid = mask_sum > 0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=features.device)
    mean_log_prob_pos = (mask * log_prob).sum(dim=1) / torch.clamp(mask_sum, min=1.0)
    return (-mean_log_prob_pos[valid]).mean()

def contrastive_loss_with_masks(features, pos_mask, neg_mask, temperature=0.07, eps=1e-8):
    sim = torch.matmul(features, features.t()) / temperature
    sim = sim - sim.max(dim=1, keepdim=True).values
    exp_sim = torch.exp(sim) * neg_mask
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + eps)
    pos_sum = (pos_mask * log_prob).sum(dim=1)
    pos_cnt = pos_mask.sum(dim=1)
    loss = -(pos_sum / torch.clamp(pos_cnt, min=1.0)).mean()
    return loss

def build_pos_neg_masks(targets, user_ids, hist_mask, core_mask, cooccur_k=2, noncore_delta=2):
    bsz = targets.size(0)
    targets2 = torch.cat([targets, targets], dim=0)
    uid2 = torch.cat([user_ids, user_ids], dim=0).view(-1, 1)
    same_user2 = (uid2 == uid2.t())
    eye = torch.eye(bsz * 2, dtype=torch.bool, device=targets.device)
    core_mask = core_mask.view(1, -1).float()
    core_targets = targets2 * core_mask
    noncore_targets = targets2 * (1.0 - core_mask)
    overlap_core = torch.matmul(core_targets, core_targets.t())
    core_cnt = core_targets.sum(dim=1, keepdim=True)
    core_equal = (overlap_core == core_cnt) & (overlap_core == core_cnt.t()) & (core_cnt > 0) & (core_cnt.t() > 0)
    noncore_cnt = noncore_targets.sum(dim=1, keepdim=True)
    noncore_overlap = torch.matmul(noncore_targets, noncore_targets.t())
    noncore_diff = noncore_cnt + noncore_cnt.t() - 2.0 * noncore_overlap
    pos_mask = ((overlap_core >= float(cooccur_k)) & same_user2) | (core_equal & (noncore_diff <= float(noncore_delta)))
    pos_mask = pos_mask & (~eye)
    idx = torch.arange(bsz, device=targets.device)
    pos_mask[idx, idx + bsz] = True
    pos_mask[idx + bsz, idx] = True
    hist2 = torch.cat([hist_mask, hist_mask], dim=0)
    hist_overlap = torch.matmul(hist2, targets2.t())
    neg_mask = (hist_overlap == 0) & (~eye)
    neg_mask = neg_mask & (~pos_mask)
    return pos_mask.float(), neg_mask.float()

def build_core_mask(edge_basket_item_path, num_items, quantile=0.8):
    counts = np.zeros(num_items, dtype=np.float32)
    with open(edge_basket_item_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx == 0:
                continue
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            it = int(parts[1]) - 1
            if 0 <= it < num_items:
                counts[it] += 1.0
    if num_items == 0:
        return torch.zeros(0, dtype=torch.bool)
    if counts.max() <= 0:
        return torch.zeros(num_items, dtype=torch.bool)
    thr = np.quantile(counts[counts > 0], quantile) if np.any(counts > 0) else 0.0
    core = counts >= float(thr)
    return torch.tensor(core, dtype=torch.bool)

def focal_loss_with_logits(logits, targets, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * (1.0 - p_t).pow(gamma) * bce
    return loss.mean()

def rf_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    recency: Optional[torch.Tensor] = None,
    frequency: Optional[torch.Tensor] = None,
    value: Optional[torch.Tensor] = None,
    tau: float = 30.0,
    gamma: float = 2.0,
    alpha: float = 0.75,
    lambda_m: float = 0.0,
    eps: float = 1e-8,
    reduction: str = "mean",
):
    targets = targets.float()
    p = torch.sigmoid(logits).clamp(min=eps, max=1 - eps)
    w = torch.ones_like(targets)
    if recency is not None:
        recency = recency.float().clamp(min=0.0)
        w = w * torch.exp(-recency / tau)
    if frequency is not None:
        frequency = frequency.float().clamp(min=0.0)
        w = w * (1.0 + torch.log1p(frequency))
    if value is not None and lambda_m != 0.0:
        value = value.float()
        v = (value - value.mean()) / (value.std().clamp(min=eps))
        v = torch.sigmoid(v)
        w = w * (1.0 + lambda_m * v)
    pt = p * targets + (1 - p) * (1 - targets)
    ce = -(targets * torch.log(p) + (1 - targets) * torch.log(1 - p))
    focal = (1 - pt).pow(gamma) * ce
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = w * alpha_t * focal
    if reduction == "mean":
        return loss.sum() / w.sum().clamp(min=eps)
    if reduction == "sum":
        return loss.sum()
    return loss

def text_align_loss(gcn_emb, text_emb, temperature=0.07):
    g = F.normalize(gcn_emb, dim=1)
    t = F.normalize(text_emb, dim=1)
    logits = torch.matmul(g, t.t()) / temperature
    labels = torch.arange(g.size(0), device=g.device)
    loss1 = F.cross_entropy(logits, labels)
    loss2 = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss1 + loss2)

def _load_item_text_emb(path):
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    if p.suffix.lower() == ".pt":
        data = torch.load(str(p), map_location="cpu")
        if isinstance(data, dict) and "emb" in data:
            return data["emb"]
        return data
    if p.suffix.lower() == ".npy":
        return np.load(str(p))
    if p.suffix.lower() == ".npz":
        npz = np.load(str(p))
        if "emb" in npz:
            return npz["emb"]
        return npz[list(npz.keys())[0]]
    return None

def _load_user_text_emb(path):
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    if p.suffix.lower() == ".pt":
        data = torch.load(str(p), map_location="cpu")
        if isinstance(data, dict) and "emb" in data:
            return data["emb"]
        return data
    if p.suffix.lower() == ".npy":
        return np.load(str(p))
    if p.suffix.lower() == ".npz":
        npz = np.load(str(p))
        if "emb" in npz:
            return npz["emb"]
        return npz[list(npz.keys())[0]]
    return None

def _load_text_csv(path, num_entities, id_field):
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    texts = [""] * num_entities
    with open(p, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row:
                continue
            try:
                idx = int(row.get(id_field, "")) - 1
            except Exception:
                continue
            if 0 <= idx < num_entities:
                texts[idx] = row.get("text", "").strip()
    return texts

def _encode_texts_st(texts, model_name="BAAI/bge-small-zh-v1.5", batch_size=64, device=None):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None
    model = SentenceTransformer(model_name, device=device)
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    return np.asarray(emb, dtype=np.float32)

def _encode_texts_hf(texts, model_name="bert-base-chinese", batch_size=32, device=None, max_length=64):
    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
    except Exception:
        return None
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    if device is None:
        device = "cpu"
    model = model.to(device)
    model.eval()
    all_emb = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            emb = torch.nn.functional.normalize(emb, dim=1)
            all_emb.append(emb.cpu())
    return torch.cat(all_emb, dim=0).numpy().astype(np.float32)

def _tokenize_texts_hf(texts, model_name="bert-base-chinese", max_length=64):
    try:
        from transformers import AutoTokenizer
    except Exception:
        return None
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

def _align_user_text_emb(text_emb, num_users):
    if text_emb is None:
        return None
    if isinstance(text_emb, torch.Tensor):
        arr = text_emb.detach().cpu().numpy()
    else:
        arr = np.asarray(text_emb, dtype=np.float32)
    if arr.shape[0] >= num_users:
        arr = arr[:num_users]
    else:
        pad = np.zeros((num_users - arr.shape[0], arr.shape[1]), dtype=arr.dtype)
        arr = np.vstack([arr, pad])
    return arr

def _align_item_text_emb(text_emb, num_items):
    if text_emb is None:
        return None
    if isinstance(text_emb, torch.Tensor):
        arr = text_emb.detach().cpu().numpy()
    else:
        arr = np.asarray(text_emb, dtype=np.float32)
    if arr.shape[0] >= num_items:
        arr = arr[:num_items]
    else:
        pad = np.zeros((num_items - arr.shape[0], arr.shape[1]), dtype=arr.dtype)
        arr = np.vstack([arr, pad])
    return arr

class SegmentDataset:
    def __init__(self, data_dir, quarter, segment, min_hist=6):
        self.data_dir = Path(data_dir)
        self.quarter = quarter
        self.segment = segment
        self.min_hist = min_hist
        self.items_seq_path = self.data_dir / f"items_seq_{quarter}_{segment}.txt"
        self.prices_seq_path = self.data_dir / f"prices_seq_{quarter}_{segment}.txt"
        self.edge_user_basket = self.data_dir / f"edge_user_basket_ids_{quarter}_{segment}.txt"
        self.edge_basket_item = self.data_dir / f"edge_basket_item_ids_{quarter}_{segment}.txt"
        self.edge_item_pricelevel = self.data_dir / f"edge_item_pricelevel_ids_{quarter}_{segment}.txt"
        self.edge_item_category = self.data_dir / f"edge_item_category_ids_{quarter}_{segment}.txt"
        self.users_ids = self.data_dir / "users_ids.txt"
        self.items_ids = self.data_dir / "items_ids.txt"
        self.baskets_ids = self.data_dir / "baskets_ids.txt"
        self.categories_ids = self.data_dir / "categories_ids.txt"
        self.pricelevels_ids = self.data_dir / "pricelevels_ids.txt"
        self.user_sequences = {}
        self.price_sequences = {}
        self.num_users = max(0, self._count_ids(self.users_ids) - 1)
        self.num_items = max(0, self._count_ids(self.items_ids) - 1)
        self.num_baskets = max(0, self._count_ids(self.baskets_ids) - 1)
        self.num_categories = max(0, self._count_ids(self.categories_ids) - 1)
        self.num_pricelevels = max(0, self._count_ids(self.pricelevels_ids) - 1)
        self.num_freqlevels = 0
        self._load_sequences()
        self.user_basket_order = {}
        self._load_user_basket_order()

    def _count_ids(self, path):
        with open(path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)

    def _load_sequences(self):
        with open(self.items_seq_path, "r", encoding="utf-8") as f:
            for line in f:
                uid, baskets = _parse_seq_line(line)
                self.user_sequences[uid] = baskets
        with open(self.prices_seq_path, "r", encoding="utf-8") as f:
            for line in f:
                uid, baskets = _parse_price_line(line)
                self.price_sequences[uid] = baskets

    def _load_user_basket_order(self):
        by_user = {}
        with open(self.edge_user_basket, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx == 0:
                    continue
                parts = line.strip().split(",")
                u = int(parts[0])
                b = int(parts[1])
                d = parts[2]
                by_user.setdefault(u, []).append((d, b))
        for u, lst in by_user.items():
            lst.sort(key=lambda x: x[0])
            self.user_basket_order[u] = [b for _, b in lst]

    def build_graph_ubi(self, allowed_baskets=None):
        u_off = 0
        b_off = self.num_users
        i_off = self.num_users + self.num_baskets
        n = self.num_users + self.num_baskets + self.num_items
        rows = []
        cols = []
        vals = []
        with open(self.edge_user_basket, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx == 0:
                    continue
                parts = line.strip().split(",")
                u = int(parts[0]) - 1
                b = int(parts[1]) - 1
                if allowed_baskets is not None and (b + 1) not in allowed_baskets:
                    continue
                rows.append(u_off + u)
                cols.append(b_off + b)
                vals.append(1.0)
                rows.append(b_off + b)
                cols.append(u_off + u)
                vals.append(1.0)
        with open(self.edge_basket_item, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx == 0:
                    continue
                parts = line.strip().split(",")
                b = int(parts[0]) - 1
                it = int(parts[1]) - 1
                qty = float(parts[2]) if len(parts) > 2 else 1.0
                if allowed_baskets is not None and (b + 1) not in allowed_baskets:
                    continue
                rows.append(b_off + b)
                cols.append(i_off + it)
                vals.append(qty)
                rows.append(i_off + it)
                cols.append(b_off + b)
                vals.append(qty)
        idx = torch.tensor([rows, cols], dtype=torch.int64)
        v = torch.tensor(vals, dtype=torch.float32)
        adj = torch.sparse_coo_tensor(idx, v, (n, n))
        deg = torch.sparse.sum(adj, dim=1).to_dense()
        deg_inv_sqrt = torch.pow(torch.clamp(deg, min=1.0), -0.5)
        r = adj.coalesce()
        rr = r.indices()
        vv = r.values()
        vv = vv * deg_inv_sqrt[rr[0]] * deg_inv_sqrt[rr[1]]
        norm_adj = torch.sparse_coo_tensor(rr, vv, r.size())
        return norm_adj, n

    def build_graph_itemmeta(self, allowed_baskets=None, include_pricelevel=True):
        counts = {}
        date_map = {}
        latest = None
        from datetime import datetime
        with open(self.edge_user_basket, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx == 0:
                    continue
                parts = line.strip().split(",")
                b_id = int(parts[1])
                d = parts[2]
                date_map[b_id] = d
                try:
                    dt = datetime.strptime(d, "%Y-%m-%d")
                    latest = dt if latest is None or dt > latest else latest
                except Exception:
                    pass
        with open(self.edge_basket_item, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx == 0:
                    continue
                parts = line.strip().split(",")
                b = int(parts[0])
                it = int(parts[1]) - 1
                if allowed_baskets is not None and b not in allowed_baskets:
                    continue
                w = 1.0
                if b in date_map and latest is not None:
                    try:
                        dt = datetime.strptime(date_map[b], "%Y-%m-%d")
                        diff = (latest - dt).days
                        w = pow(0.5, diff / 30.0)
                    except Exception:
                        w = 1.0
                counts[it] = counts.get(it, 0.0) + float(w)
        arr = np.zeros(self.num_items, dtype=np.float32)
        for k, v in counts.items():
            if 0 <= k < self.num_items:
                arr[k] = v
        if self.num_items > 0:
            qs = np.quantile(arr, q=np.linspace(0, 1, 11))
        else:
            qs = np.zeros(11, dtype=np.float32)
        freq_bins = np.digitize(arr, qs[1:-1], right=False)
        num_freqlevels = 10
        self.num_freqlevels = num_freqlevels
        i_off = 0
        p_off = self.num_items
        c_off = self.num_items + self.num_pricelevels
        f_off = self.num_items + self.num_pricelevels + self.num_categories
        n = self.num_items + self.num_pricelevels + self.num_categories + num_freqlevels
        rows = []
        cols = []
        if include_pricelevel:
            with open(self.edge_item_pricelevel, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if idx == 0:
                        continue
                    parts = line.strip().split(",")
                    it = int(parts[0]) - 1
                    pl = int(parts[1]) - 1
                    rows.append(i_off + it)
                    cols.append(p_off + pl)
                    rows.append(p_off + pl)
                    cols.append(i_off + it)
        with open(self.edge_item_category, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx == 0:
                    continue
                parts = line.strip().split(",")
                it = int(parts[0]) - 1
                cg = int(parts[1]) - 1
                rows.append(i_off + it)
                cols.append(c_off + cg)
                rows.append(c_off + cg)
                cols.append(i_off + it)
        for it in range(self.num_items):
            fb = int(freq_bins[it]) if it < len(freq_bins) else 0
            rows.append(i_off + it)
            cols.append(f_off + fb)
            rows.append(f_off + fb)
            cols.append(i_off + it)
        vals = torch.ones(len(rows), dtype=torch.float32)
        idx = torch.tensor([rows, cols], dtype=torch.int64)
        adj = torch.sparse_coo_tensor(idx, vals, (n, n))
        deg = torch.sparse.sum(adj, dim=1).to_dense()
        deg_inv_sqrt = torch.pow(torch.clamp(deg, min=1.0), -0.5)
        r = adj.coalesce()
        rr = r.indices()
        vv = r.values()
        vv = vv * deg_inv_sqrt[rr[0]] * deg_inv_sqrt[rr[1]]
        norm_adj = torch.sparse_coo_tensor(rr, vv, r.size())
        return norm_adj, n, i_off, self.num_freqlevels

    def get_segment_samples(self):
        samples = []
        hist_set = set()
        for uid, baskets in self.user_sequences.items():
            prices = self.price_sequences.get(uid, [])
            m = min(len(baskets), len(prices))
            if uid not in self.user_basket_order:
                continue
            order = self.user_basket_order[uid]
            if len(order) < m:
                m = min(m, len(order))
            for t in range(1, m):
                sample = {
                    "user_id": uid,
                    "hist_baskets": baskets[:t],
                    "hist_prices": prices[:t],
                    "target_items": baskets[t],
                    "target_basket_id": order[t],
                    "time_idx": t
                }
                samples.append(sample)
                for hb in order[:t]:
                    hist_set.add(hb)
        return samples, hist_set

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

import math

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

def _eval_full(model, adj1, adj2, samples, num_items, device, ks):
    totals = {}
    count = 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for i in range(0, len(samples), 256):
            batch_s = samples[i:i+256]
            if not batch_s:
                continue
            batch = collate_batch(batch_s, num_items)
            for k in batch:
                batch[k] = batch[k].to(device)
            logits, item_emb, mu, logvar, recon, _ = model(adj1, adj2, batch)
            m = metrics_at_k_paper(logits, batch["targets"], ks)
            bsz = len(batch_s)
            for k in m:
                totals[k] = totals.get(k, 0.0) + m[k] * bsz
            count += bsz
    if was_training:
        model.train()
    for k in totals:
        totals[k] = totals[k] / max(1, count)
    return totals

def train_quarter(data_dir, quarter, device, limit_samples=None, epochs=3, model_name="baseline",
                  alpha_kld=0.1, beta_recon=1.0, gamma_nce=0.01, split_ratios=(0.7, 0.2, 0.1), eval_scope="earlier",
                  split_mode="ratio", window_days=(60, 15, 15), test_every=0, test_on_best=False, early_stop_patience=2,
                  batch_size=32, lr=1e-3, merge_train_into_test=False, kl_warmup_epochs=0, nce_warmup_epochs=0,
                  final_on_best=True, text_emb_path=None, text_align_weight=0.05, text_align_sample=2048,
                  text_align_temp=0.07, user_text_emb_path=None,
                  text_encoder=None, text_encoder_backend="st", text_batch_size=64, text_device=None,
                  text_max_length=64, item_text_csv=None, user_text_csv=None,
                  text_encoder_trainable=False):
    seed = 42
    import random
    random.seed(seed)
    import numpy as np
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
    file_handler = logging.FileHandler(str(logs_dir / f"train_{quarter}_{model_name}_v4_{ts}.log"))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    include_pricelevel = (model_name not in {"no_price_all", "cross_attn_no_price_all", "ubi_attn_only"})
    adj1_tr, _ = ds.build_graph_ubi(allowed_baskets=train_hist_baskets)
    if eval_scope == "same":
        adj1_va, _ = ds.build_graph_ubi(allowed_baskets=val_hist_baskets)
        te_allowed = set(test_hist_baskets)
        if merge_train_into_test:
            te_allowed = te_allowed | set(train_hist_baskets)
        adj1_te, _ = ds.build_graph_ubi(allowed_baskets=te_allowed)
    else:
        adj1_va, _ = ds.build_graph_ubi(allowed_baskets=train_hist_baskets)
        te_allowed = set(train_hist_baskets) | set(val_hist_baskets)
        adj1_te, _ = ds.build_graph_ubi(allowed_baskets=te_allowed)
    adj2_tr, _, _, num_freq = ds.build_graph_itemmeta(allowed_baskets=train_hist_baskets, include_pricelevel=include_pricelevel)
    if eval_scope == "same":
        adj2_va, _, _, _ = ds.build_graph_itemmeta(allowed_baskets=val_hist_baskets, include_pricelevel=include_pricelevel)
        te_allowed = set(test_hist_baskets)
        if merge_train_into_test:
            te_allowed = te_allowed | set(train_hist_baskets)
        adj2_te, _, _, _ = ds.build_graph_itemmeta(allowed_baskets=te_allowed, include_pricelevel=include_pricelevel)
    else:
        adj2_va, _, _, _ = ds.build_graph_itemmeta(allowed_baskets=train_hist_baskets, include_pricelevel=include_pricelevel)
        te_allowed = set(train_hist_baskets) | set(val_hist_baskets)
        adj2_te, _, _, _ = ds.build_graph_itemmeta(allowed_baskets=te_allowed, include_pricelevel=include_pricelevel)
    adj1_tr = adj1_tr.to(device)
    adj1_va = adj1_va.to(device)
    adj1_te = adj1_te.to(device)
    adj2_tr = adj2_tr.to(device)
    adj2_va = adj2_va.to(device)
    adj2_te = adj2_te.to(device)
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
        "cross_attn": NextBasketModelCrossAttn,
        "cross_attn_no_price_all": NextBasketModelCrossAttnNoPriceAll,
        "ubi_attn_only": NextBasketModelUBIAttnOnly,
        "cross_attn_deep": NextBasketModelCrossAttnDeep,
        "cross_attn_deep_vae": NextBasketModelCrossAttnDeepVAE,
        "cross_attn_deep_vae_contrastive": NextBasketModelCrossAttnDeepVAEContrastive,
    }
    ModelCls = model_map.get(model_name, NextBasketModelBaseline)
    model = ModelCls((ds.num_users, ds.num_baskets, ds.num_items, ds.num_categories, ds.num_pricelevels, num_freq))
    text_emb = None
    if text_encoder:
        item_texts = _load_text_csv(item_text_csv, ds.num_items, id_field="item_id_num")
        if item_texts is not None:
            if text_encoder_trainable and text_encoder_backend == "hf":
                try:
                    from transformers import AutoModel
                except Exception:
                    AutoModel = None
                if AutoModel is not None:
                    text_model = AutoModel.from_pretrained(text_encoder)
                    if text_device is not None:
                        text_model = text_model.to(text_device)
                    item_tokens = _tokenize_texts_hf(item_texts, model_name=text_encoder, max_length=text_max_length)
                    user_texts = _load_text_csv(user_text_csv, ds.num_users, id_field="user_id_num")
                    user_tokens = _tokenize_texts_hf(user_texts, model_name=text_encoder, max_length=text_max_length) if user_texts is not None else None
                    text_dim = int(text_model.config.hidden_size) if hasattr(text_model, "config") else None
                    if hasattr(model, "set_text_encoder"):
                        model.set_text_encoder(text_model, item_text_tokens=item_tokens, user_text_tokens=user_tokens,
                                               text_dim=text_dim, text_batch_size=text_batch_size, text_device=text_device)
            else:
                if text_encoder_backend == "hf":
                    text_emb = _encode_texts_hf(item_texts, model_name=text_encoder, batch_size=text_batch_size, device=text_device, max_length=text_max_length)
                else:
                    text_emb = _encode_texts_st(item_texts, model_name=text_encoder, batch_size=text_batch_size, device=text_device)
    else:
        text_emb = _load_item_text_emb(text_emb_path)
    if text_emb is not None:
        text_emb = _align_item_text_emb(text_emb, ds.num_items)
        model.encoder.set_item_text_emb(text_emb)
    user_text = None
    if not text_encoder_trainable:
        if text_encoder and hasattr(model, "set_user_text_emb"):
            user_texts = _load_text_csv(user_text_csv, ds.num_users, id_field="user_id_num")
            if user_texts is not None:
                if text_encoder_backend == "hf":
                    user_text = _encode_texts_hf(user_texts, model_name=text_encoder, batch_size=text_batch_size, device=text_device, max_length=text_max_length)
                else:
                    user_text = _encode_texts_st(user_texts, model_name=text_encoder, batch_size=text_batch_size, device=text_device)
        else:
            user_text = _load_user_text_emb(user_text_emb_path)
        if user_text is not None and hasattr(model, "set_user_text_emb"):
            user_text = _align_user_text_emb(user_text, ds.num_users)
            model.set_user_text_emb(user_text)
    model = model.to(device)
    logger = logging.getLogger(f"train_{quarter}_{model_name}_v4")
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.info(f"model={model_name} alpha_kld={alpha_kld} beta_recon={beta_recon} gamma_nce={gamma_nce}")
    logger.info(f"text_emb_path={text_emb_path} text_align_weight={text_align_weight} text_align_sample={text_align_sample} text_align_temp={text_align_temp} user_text_emb_path={user_text_emb_path}")
    logger.info(f"text_encoder={text_encoder} text_encoder_backend={text_encoder_backend} text_batch_size={text_batch_size} text_device={text_device} text_max_length={text_max_length} item_text_csv={item_text_csv} user_text_csv={user_text_csv} text_encoder_trainable={text_encoder_trainable}")
    logger.info(f"split_mode={split_mode} split_ratios={split_ratios} window_days={window_days} eval_scope={eval_scope}")
    logger.info(f"test_every={test_every} test_on_best={test_on_best} early_stop_patience={early_stop_patience} batch_size={batch_size} lr={lr} merge_train_into_test={merge_train_into_test} kl_warmup_epochs={kl_warmup_epochs} nce_warmup_epochs={nce_warmup_epochs} final_on_best={final_on_best}")
    logger.info(f"data_dims: users={ds.num_users} baskets={ds.num_baskets} items={ds.num_items} categories={ds.num_categories} pricelevels={ds.num_pricelevels} freqlevels={num_freq} include_pricelevel={include_pricelevel}")
    logger.info(f"split sizes: train={len(train_s)} val={len(val_s)} test={len(test_s)}")
    pop_vec = torch.zeros(ds.num_items, dtype=torch.float32, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1, verbose=False)
    ks = [5, 10, 15, 20, 25, 30]
    if isinstance(limit_samples, int) and limit_samples is not None and limit_samples > 0:
        train_s = train_s[:min(limit_samples, len(train_s))]
        val_lim = max(1, min(len(val_s), max(1, limit_samples // 10)))
        test_lim = max(1, min(len(test_s), max(1, limit_samples // 10)))
        val_s = val_s[:val_lim]
        test_s = test_s[:test_lim]
        logger.info(f"segment sizes (after limit): train={len(train_s)} val={len(val_s)} test={len(test_s)}")
    best_val = -1.0
    best_state = None
    best_epoch = 0
    lam_alpha = 1e-4
    import random
    total_steps = max(1, ((len(train_s) + batch_size - 1) // batch_size) * max(1, epochs))
    warmup_steps = max(1, int(0.1 * total_steps))
    repeat_on_step = int(0.3 * total_steps)
    cooccur_k = 2
    noncore_delta = 2
    core_mask = build_core_mask(ds.edge_basket_item, ds.num_items, quantile=0.8).to(device)
    global_step = 0
    for epoch in range(1, epochs + 1):
        random.shuffle(train_s)
        total_loss = 0.0
        accum_bce = 0.0
        accum_kld_p = 0.0
        accum_kld_b = 0.0
        accum_mse_b = 0.0
        accum_mse_p = 0.0
        accum_nce = 0.0
        accum_align = 0.0
        num_batches = 0
        for i in tqdm(range(0, len(train_s), batch_size), desc=f"Train {quarter} v2 epoch {epoch}"):
            batch_s = train_s[i:i+batch_size]
            if not batch_s:
                continue
            batch = collate_batch(batch_s, ds.num_items)
            for k in batch:
                batch[k] = batch[k].to(device)
            model.repeat_scale = 1.0 if global_step >= repeat_on_step else 0.0
            logits, item_emb, mu, logvar, recon, seq_rep = model(adj1_tr, adj2_tr, batch)
            logits = logits + pop_vec.unsqueeze(0)
            item_masks = batch["item_masks"]
            freq = item_masks.sum(dim=1)
            time_idx = torch.arange(item_masks.size(1), device=device).view(1, -1, 1)
            last_idx = (item_masks * time_idx).max(dim=1).values
            has_item = freq > 0
            recency = (item_masks.size(1) - 1) - last_idx
            recency = torch.where(has_item, recency, torch.full_like(recency, float(item_masks.size(1))))
            bce = rf_focal_loss(logits, batch["targets"], recency=recency, frequency=freq)
            kld = vae_kld(mu, logvar)
            kld_b = torch.tensor(0.0, device=device)
            recon_mse_b = torch.tensor(0.0, device=device)
            if hasattr(model, "basket_mu") and hasattr(model, "basket_logvar") and hasattr(model, "basket_recon") and hasattr(model, "basket_target"):
                kld_b = vae_kld(model.basket_mu, model.basket_logvar)
                recon_mse_b = F.mse_loss(model.basket_recon, model.basket_target)
            recon_mse = 0.0
            if getattr(model, "use_pricevae", False):
                if hasattr(model, "price_recon_vec") and hasattr(model, "price_target_vec"):
                    recon_mse = F.mse_loss(model.price_recon_vec, model.price_target_vec)
                else:
                    seq_len = model.price_vae.seq_len
                    price_seq = batch["price_seq"]
                    if price_seq.size(1) >= seq_len:
                        price_target = price_seq[:, -seq_len:]
                    else:
                        pad = torch.zeros((price_seq.size(0), seq_len - price_seq.size(1)), device=price_seq.device)
                        price_target = torch.cat([pad, price_seq], dim=1)
                    x = torch.log1p(torch.clamp(price_target, min=0.0))
                    q1 = torch.quantile(x, 0.25, dim=1, keepdim=True)
                    q3 = torch.quantile(x, 0.75, dim=1, keepdim=True)
                    iqr = q3 - q1
                    med = torch.median(x, dim=1, keepdim=True).values
                    x = torch.clamp(x, q1 - 1.5 * iqr, q3 + 1.5 * iqr)
                    x = (x - med) / torch.clamp(iqr, min=1e-6)
                    recon_mse = F.mse_loss(recon, x)
            nce = torch.tensor(0.0, device=device)
            if not getattr(model, "disable_infonce", False):
                if getattr(model, "contrastive_view1", None) is not None and getattr(model, "contrastive_view2", None) is not None:
                    feats = torch.cat([model.contrastive_view1, model.contrastive_view2], dim=0)
                    hist_mask = (batch["item_masks"].sum(dim=1) > 0).float()
                    pos_mask, neg_mask = build_pos_neg_masks(
                        batch["targets"], batch["user_ids"], hist_mask, core_mask,
                        cooccur_k=cooccur_k, noncore_delta=noncore_delta
                    )
                    nce = contrastive_loss_with_masks(feats, pos_mask, neg_mask)
                else:
                    nce = supervised_contrastive_loss(
                        model.contrastive_repr if hasattr(model, "contrastive_repr") else seq_rep,
                        batch["targets"],
                        user_ids=batch["user_ids"]
                    )
            beta_eff = alpha_kld * min(1.0, float(global_step + 1) / float(warmup_steps))
            gamma_eff = gamma_nce if nce_warmup_epochs <= 0 else gamma_nce * min(1.0, float(epoch) / float(max(1, nce_warmup_epochs)))
            align_loss = torch.tensor(0.0, device=device)
            if text_align_weight > 0.0 and getattr(model.encoder, "item_text_emb", None) is not None:
                gcn_base = getattr(model.encoder, "item_gcn_base", None)
                text_proj = getattr(model.encoder, "item_text_proj", None)
                if gcn_base is not None and text_proj is not None:
                    gcn_use = gcn_base
                    text_use = text_proj
                    if isinstance(text_align_sample, int) and text_align_sample > 0 and gcn_use.size(0) > text_align_sample:
                        idx = torch.randperm(gcn_use.size(0), device=device)[:text_align_sample]
                        gcn_use = gcn_use[idx]
                        text_use = text_use[idx]
                    align_loss = text_align_loss(gcn_use, text_use, temperature=text_align_temp)
            loss = bce + beta_eff * (kld + kld_b) + gamma_eff * nce + text_align_weight * align_loss + beta_recon * ((recon_mse if isinstance(recon_mse, torch.Tensor) else torch.tensor(0.0, device=device)) + recon_mse_b)
            if hasattr(model, "alpha_reg"):
                loss = loss + 0.0 * model.alpha_reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            global_step += 1
            total_loss += float(loss.item())
            accum_bce += float(bce.item())
            accum_kld_p += float(kld.item())
            accum_kld_b += float(kld_b.item())
            accum_mse_b += float(recon_mse_b.item())
            accum_mse_p += float(recon_mse.item()) if isinstance(recon_mse, torch.Tensor) else 0.0
            accum_nce += float(nce.item()) if isinstance(nce, torch.Tensor) else float(nce)
            accum_align += float(align_loss.item()) if isinstance(align_loss, torch.Tensor) else float(align_loss)
            num_batches += 1
        if num_batches > 0:
            logger.info(f"epoch {epoch} train_loss_avg={total_loss/num_batches:.4f} bce_avg={accum_bce/num_batches:.4f} kld_p_avg={accum_kld_p/num_batches:.4f} kld_b_avg={accum_kld_b/num_batches:.4f} mse_b_avg={accum_mse_b/num_batches:.4f} mse_p_avg={accum_mse_p/num_batches:.4f} nce_avg={accum_nce/num_batches:.4f} align_avg={accum_align/num_batches:.4f}")
        m = _eval_full(model, adj1_va, adj2_va, val_s, ds.num_items, device, ks)
        logger.info(f"val_metrics: {m}")
        cur = m.get("recall@20", 0.0)
        sched.step(cur)
        if cur > best_val:
            best_val = cur
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            if test_on_best:
                m_te_best = _eval_full(model, adj1_te, adj2_te, test_s, ds.num_items, device, ks)
                logger.info(f"test_metrics_on_best_epoch={epoch}: {m_te_best}")
        else:
            if isinstance(early_stop_patience, int) and early_stop_patience > 0:
                if epoch - best_epoch >= early_stop_patience:
                    break
        if isinstance(test_every, int) and test_every is not None and test_every > 0 and (epoch % test_every == 0):
            m_te = _eval_full(model, adj1_te, adj2_te, test_s, ds.num_items, device, ks)
            logger.info(f"test_metrics_epoch_{epoch}: {m_te}")
    if final_on_best and best_state is not None:
        model.load_state_dict(best_state)
    res = _eval_full(model, adj1_te, adj2_te, test_s, ds.num_items, device, ks)
    logger.info(f"best_epoch={best_epoch} best_val_recall@20={best_val:.4f}")
    logger.info(f"test_metrics: {res}")
    try:
        import csv
        summ_path = Path("logs") / f"ablation_{quarter}_summary_v4.csv"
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
    quarters = []
    model_name = "baseline"
    epochs = 3
    limit = None
    alpha_kld = 0.1
    beta_recon = 1.0
    gamma_nce = 0.01
    split_mode = "ratio"
    split_ratios = (0.7, 0.2, 0.1)
    window_days = (60, 15, 15)
    eval_scope = "earlier"
    text_emb_path = str(Path("data/processed/graph_rec_ids/item_text_emb.npy").resolve())
    text_align_weight = 0.05
    text_align_sample = 2048
    text_align_temp = 0.07
    user_text_emb_path = None
    text_encoder = None
    text_encoder_backend = "st"
    text_batch_size = 64
    text_device = None
    text_max_length = 64
    item_text_csv = None
    user_text_csv = None
    text_encoder_trainable = False
    test_every = 0
    test_on_best = False
    final_on_best = True
    early_stop_patience = 0
    batch_size = 32
    lr = 1e-3
    merge_train_into_test = False
    kl_warmup_epochs = 0
    nce_warmup_epochs = 0
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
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
        elif arg.startswith("--split_mode="):
            split_mode = arg.split("=", 1)[1]
        elif arg.startswith("--split_ratios="):
            try:
                parts = [float(x) for x in arg.split("=", 1)[1].split(",")]
                if len(parts) == 3:
                    split_ratios = (parts[0], parts[1], parts[2])
            except Exception:
                pass
        elif arg.startswith("--window_days="):
            try:
                parts = [int(x) for x in arg.split("=", 1)[1].split(",")]
                if len(parts) == 3:
                    window_days = (parts[0], parts[1], parts[2])
            except Exception:
                pass
        elif arg.startswith("--eval_scope="):
            eval_scope = arg.split("=", 1)[1]
        elif arg.startswith("--text_emb_path="):
            text_emb_path = arg.split("=", 1)[1]
        elif arg == "--text_emb_path" and i + 1 < len(args):
            text_emb_path = args[i + 1]
            i += 2
            continue
        elif arg.startswith("--text_align_weight="):
            try:
                text_align_weight = float(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg == "--text_align_weight" and i + 1 < len(args):
            try:
                text_align_weight = float(args[i + 1])
            except Exception:
                pass
            i += 2
            continue
        elif arg.startswith("--text_align_sample="):
            try:
                text_align_sample = int(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg == "--text_align_sample" and i + 1 < len(args):
            try:
                text_align_sample = int(args[i + 1])
            except Exception:
                pass
            i += 2
            continue
        elif arg.startswith("--text_align_temp="):
            try:
                text_align_temp = float(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg.startswith("--user_text_emb_path="):
            user_text_emb_path = arg.split("=", 1)[1]
        elif arg == "--user_text_emb_path" and i + 1 < len(args):
            user_text_emb_path = args[i + 1]
            i += 2
            continue
        elif arg.startswith("--text_encoder="):
            text_encoder = arg.split("=", 1)[1]
        elif arg == "--text_encoder" and i + 1 < len(args):
            text_encoder = args[i + 1]
            i += 2
            continue
        elif arg.startswith("--text_encoder_backend="):
            text_encoder_backend = arg.split("=", 1)[1]
        elif arg == "--text_encoder_backend" and i + 1 < len(args):
            text_encoder_backend = args[i + 1]
            i += 2
            continue
        elif arg.startswith("--text_batch_size="):
            try:
                text_batch_size = int(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg == "--text_batch_size" and i + 1 < len(args):
            try:
                text_batch_size = int(args[i + 1])
            except Exception:
                pass
            i += 2
            continue
        elif arg.startswith("--text_device="):
            text_device = arg.split("=", 1)[1]
        elif arg == "--text_device" and i + 1 < len(args):
            text_device = args[i + 1]
            i += 2
            continue
        elif arg.startswith("--text_max_length="):
            try:
                text_max_length = int(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg == "--text_max_length" and i + 1 < len(args):
            try:
                text_max_length = int(args[i + 1])
            except Exception:
                pass
            i += 2
            continue
        elif arg.startswith("--item_text_csv="):
            item_text_csv = arg.split("=", 1)[1]
        elif arg == "--item_text_csv" and i + 1 < len(args):
            item_text_csv = args[i + 1]
            i += 2
            continue
        elif arg.startswith("--user_text_csv="):
            user_text_csv = arg.split("=", 1)[1]
        elif arg == "--user_text_csv" and i + 1 < len(args):
            user_text_csv = args[i + 1]
            i += 2
            continue
        elif arg.startswith("--text_encoder_trainable="):
            try:
                text_encoder_trainable = bool(int(arg.split("=", 1)[1]))
            except Exception:
                pass
        elif arg == "--text_encoder_trainable" and i + 1 < len(args):
            try:
                text_encoder_trainable = bool(int(args[i + 1]))
            except Exception:
                pass
            i += 2
            continue
        elif arg == "--text_align_temp" and i + 1 < len(args):
            try:
                text_align_temp = float(args[i + 1])
            except Exception:
                pass
            i += 2
            continue
        elif arg.startswith("--test_every="):
            try:
                test_every = int(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg == "--test_on_best":
            test_on_best = True
        elif arg.startswith("--final_on_best="):
            try:
                final_on_best = bool(int(arg.split("=", 1)[1]))
            except Exception:
                pass
        elif arg.startswith("--early_stop_patience="):
            try:
                early_stop_patience = int(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg.startswith("--batch_size="):
            try:
                batch_size = int(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg.startswith("--lr="):
            try:
                lr = float(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg == "--merge_train_into_test":
            merge_train_into_test = True
        elif arg.startswith("--kl_warmup_epochs="):
            try:
                kl_warmup_epochs = int(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg.startswith("--nce_warmup_epochs="):
            try:
                nce_warmup_epochs = int(arg.split("=", 1)[1])
            except Exception:
                pass
        elif arg.startswith("--test_every="):
            try:
                test_every = int(arg.split("=", 1)[1])
            except Exception:
                pass
        else:
            if not arg.startswith("--"):
                quarters.append(arg)
        i += 1
    if not quarters:
        quarters = ["2022Q4"]
    results = {}
    for q in quarters:
        res = train_quarter(data_dir, q, device, limit_samples=limit, epochs=epochs, model_name=model_name,
                            alpha_kld=alpha_kld, beta_recon=beta_recon, gamma_nce=gamma_nce,
                            split_ratios=split_ratios, eval_scope=eval_scope, split_mode=split_mode, window_days=window_days,
                            test_every=test_every, test_on_best=test_on_best, early_stop_patience=early_stop_patience,
                            batch_size=batch_size, lr=lr, merge_train_into_test=merge_train_into_test,
                            kl_warmup_epochs=kl_warmup_epochs, nce_warmup_epochs=nce_warmup_epochs,
                            final_on_best=final_on_best, text_emb_path=text_emb_path,
                            text_align_weight=text_align_weight, text_align_sample=text_align_sample,
                            text_align_temp=text_align_temp, user_text_emb_path=user_text_emb_path,
                            text_encoder=text_encoder, text_encoder_backend=text_encoder_backend,
                            text_batch_size=text_batch_size, text_device=text_device,
                            text_max_length=text_max_length, item_text_csv=item_text_csv, user_text_csv=user_text_csv,
                            text_encoder_trainable=text_encoder_trainable)
        results[q] = res
    print(results)

if __name__ == "__main__":
    main()
