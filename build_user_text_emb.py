import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

def _read_items(items_path):
    items = []
    with open(items_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        _ = next(reader, None)
        for row in reader:
            if not row or len(row) < 2:
                continue
            items.append(row[1].strip())
    return items

def _read_users(users_path):
    users = []
    with open(users_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        _ = next(reader, None)
        for row in reader:
            if not row or len(row) < 2:
                continue
            try:
                id_num = int(row[0])
            except Exception:
                id_num = None
            users.append((id_num, row[1].strip()))
    return users

def _read_meta(meta_path, text_cols, key_cols):
    meta = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key_parts = [row.get(c, "").strip() for c in key_cols]
            key = "|".join([k for k in key_parts if k])
            if not key:
                continue
            attrs = {c: row.get(c, "").strip() for c in text_cols}
            meta[key] = attrs
    return meta

def _parse_item(item_id):
    parts = item_id.split("|")
    breed = parts[0].strip() if parts else ""
    grade = parts[1].strip() if len(parts) > 1 else ""
    return breed, grade

def _topk(counter, k):
    return [x for x, _ in sorted(counter.items(), key=lambda x: x[1], reverse=True)[:k]]

def _embed_hash(texts, dim=256, ngram_min=2, ngram_max=4):
    import hashlib
    X = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        t = text.strip()
        if not t:
            continue
        for n in range(ngram_min, ngram_max + 1):
            if len(t) < n:
                continue
            for j in range(len(t) - n + 1):
                ng = t[j:j + n]
                h = int(hashlib.md5(ng.encode("utf-8")).hexdigest(), 16)
                X[i, h % dim] += 1.0
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = X / norms
    return X

def _embed_tfidf(texts, dim=256, ngram_min=2, ngram_max=4, max_features=50000):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
    except Exception:
        return None
    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(ngram_min, ngram_max),
        max_features=max_features,
    )
    X = vec.fit_transform(texts)
    if X.shape[1] <= dim:
        emb = X.toarray().astype(np.float32)
    else:
        svd = TruncatedSVD(n_components=dim, random_state=42)
        emb = svd.fit_transform(X).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms
    return emb

def _embed_st(texts, model_name="BAAI/bge-small-zh-v1.5", batch_size=64, device=None):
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

def _embed_bert(texts, model_name="bert-base-chinese", batch_size=32, device=None, max_length=64):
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=str(Path("data/processed/graph_rec_ids")))
    parser.add_argument("--quarter", type=str, required=True)
    parser.add_argument("--items_path", type=str, default=None)
    parser.add_argument("--users_path", type=str, default=None)
    parser.add_argument("--meta_csv", type=str, nargs="*", default=[])
    parser.add_argument("--text_cols", type=str, default="l3_breeds_class_nm,gender,province_nm")
    parser.add_argument("--item_key_cols", type=str, default="forsale_breeds_nm,fg_grade_nm")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--tau_days", type=float, default=180.0)
    parser.add_argument("--embedder", type=str, default="hashing", choices=["hashing", "tfidf", "bge-small", "bert"])
    parser.add_argument("--model_name", type=str, default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=64)
    parser.add_argument("--text_out", type=str, default=None)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--ngram_min", type=int, default=2)
    parser.add_argument("--ngram_max", type=int, default=4)
    parser.add_argument("--out_path", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    items_path = Path(args.items_path) if args.items_path else (data_dir / "items_ids.txt")
    users_path = Path(args.users_path) if args.users_path else (data_dir / "users_ids.txt")
    edge_user_basket = data_dir / f"edge_user_basket_ids_{args.quarter}.txt"
    edge_basket_item = data_dir / f"edge_basket_item_ids_{args.quarter}.txt"
    if args.out_path:
        out_path = Path(args.out_path)
    else:
        out_path = data_dir / f"user_text_emb_{args.quarter}.npy"

    items = _read_items(items_path)
    users = _read_users(users_path)
    num_users = len(users)

    text_cols = [c.strip() for c in args.text_cols.split(",") if c.strip()]
    key_cols = [c.strip() for c in args.item_key_cols.split(",") if c.strip()]
    meta_map = {}
    for p in args.meta_csv:
        if p:
            meta_map.update(_read_meta(p, text_cols, key_cols))

    basket_user = {}
    basket_date = {}
    with open(edge_user_basket, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        _ = next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            u = int(row[0]) - 1
            b = int(row[1]) - 1
            d = row[2].strip()
            basket_user[b] = u
            try:
                basket_date[b] = datetime.strptime(d, "%Y-%m-%d")
            except Exception:
                basket_date[b] = None

    latest_by_user = {}
    for b, u in basket_user.items():
        dt = basket_date.get(b)
        if dt is None:
            continue
        cur = latest_by_user.get(u)
        if cur is None or dt > cur:
            latest_by_user[u] = dt

    counters = [defaultdict(float) for _ in range(num_users)]
    counters_grade = [defaultdict(float) for _ in range(num_users)]
    counters_series = [defaultdict(float) for _ in range(num_users)]
    counters_gender = [defaultdict(float) for _ in range(num_users)]
    counters_province = [defaultdict(float) for _ in range(num_users)]

    with open(edge_basket_item, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        _ = next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            b = int(row[0]) - 1
            it = int(row[1]) - 1
            qty = float(row[2]) if len(row) > 2 and row[2] else 1.0
            u = basket_user.get(b)
            if u is None or u < 0 or u >= num_users:
                continue
            dt = basket_date.get(b)
            latest = latest_by_user.get(u)
            if dt is None or latest is None:
                w = 1.0
            else:
                diff = (latest - dt).days
                w = float(np.exp(-diff / max(1e-6, args.tau_days)))
            w = w * qty
            item_id = items[it] if 0 <= it < len(items) else ""
            breed, grade = _parse_item(item_id)
            if breed:
                counters[u][breed] += w
            if grade:
                counters_grade[u][grade] += w
            attrs = meta_map.get(item_id, {})
            series = attrs.get("l3_breeds_class_nm", "")
            gender = attrs.get("gender", "")
            province = attrs.get("province_nm", "")
            if series:
                counters_series[u][series] += w
            if gender:
                counters_gender[u][gender] += w
            if province:
                counters_province[u][province] += w

    texts = []
    for u in range(num_users):
        segs = []
        breeds = _topk(counters[u], args.topk)
        if breeds:
            segs.append("品种偏好: " + "、".join(breeds))
        grades = _topk(counters_grade[u], args.topk)
        if grades:
            segs.append("等级偏好: " + "、".join(grades))
        series = _topk(counters_series[u], args.topk)
        if series:
            segs.append("系列偏好: " + "、".join(series))
        genders = _topk(counters_gender[u], args.topk)
        if genders:
            segs.append("性别偏好: " + "、".join(genders))
        provinces = _topk(counters_province[u], args.topk)
        if provinces:
            segs.append("地区偏好: " + "、".join(provinces))
        if segs:
            texts.append("用户偏好: " + "; ".join(segs))
        else:
            texts.append("")

    emb = None
    if args.embedder == "tfidf":
        emb = _embed_tfidf(texts, dim=args.dim, ngram_min=args.ngram_min, ngram_max=args.ngram_max)
    elif args.embedder == "bge-small":
        emb = _embed_st(texts, model_name=args.model_name, batch_size=args.batch_size, device=args.device)
    elif args.embedder == "bert":
        emb = _embed_bert(texts, model_name=args.model_name, batch_size=args.batch_size, device=args.device, max_length=args.max_length)
    if emb is None:
        emb = _embed_hash(texts, dim=args.dim, ngram_min=args.ngram_min, ngram_max=args.ngram_max)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), emb)
    print(f"saved: {out_path} shape={emb.shape}")

    if args.text_out:
        text_out = Path(args.text_out)
        text_out.parent.mkdir(parents=True, exist_ok=True)
        with open(text_out, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["user_id_num", "user_id", "text"])
            for idx, text in enumerate(texts):
                user_id_num, user_id = users[idx]
                writer.writerow([user_id_num, user_id, text])
        print(f"saved: {text_out}")

if __name__ == "__main__":
    main()
