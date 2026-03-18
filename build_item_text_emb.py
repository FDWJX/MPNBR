import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

def _read_items(items_path):
    items = []
    with open(items_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if not row or len(row) < 2:
                continue
            try:
                id_num = int(row[0])
            except Exception:
                id_num = None
            items.append((id_num, row[1].strip()))
    return items

def _read_meta(meta_path, text_cols, key_cols):
    meta = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key_parts = [row.get(c, "").strip() for c in key_cols]
            key = "|".join([k for k in key_parts if k])
            if not key:
                continue
            text_parts = [row.get(c, "").strip() for c in text_cols]
            text = " ".join([t for t in text_parts if t])
            if not text:
                continue
            meta.setdefault(key, set()).add(text)
    return meta

def _merge_texts(items, meta_map):
    texts = []
    for _, item_id in items:
        key = item_id.strip()
        if key in meta_map:
            extra = " ".join(sorted(meta_map[key]))
            texts.append(f"{item_id} {extra}".strip())
        else:
            texts.append(item_id)
    return texts

def _hash_embed(texts, dim=256, ngram_min=2, ngram_max=4):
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

def _tfidf_embed(texts, dim=256, ngram_min=2, ngram_max=4, max_features=50000):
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

def _st_embed(texts, model_name="BAAI/bge-small-zh-v1.5", batch_size=64, device=None):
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

def _bert_embed(texts, model_name="bert-base-chinese", batch_size=32, device=None, max_length=64):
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
    parser.add_argument("--items_path", type=str, default=str(Path("data/processed/graph_rec_ids/items_ids.txt")))
    parser.add_argument("--meta_csv", type=str, nargs="*", default=[])
    parser.add_argument("--text_cols", type=str, default="forsale_breeds_nm,feed_breeds_nm,gender,l3_breeds_class_nm,l3_org_inv_nm,fg_grade_nm,province_nm")
    parser.add_argument("--item_key_cols", type=str, default="forsale_breeds_nm,fg_grade_nm")
    parser.add_argument("--embedder", type=str, default="hashing", choices=["hashing", "tfidf", "bge-small", "bert"])
    parser.add_argument("--model_name", type=str, default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=64)
    parser.add_argument("--text_out", type=str, default=None)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--ngram_min", type=int, default=2)
    parser.add_argument("--ngram_max", type=int, default=4)
    parser.add_argument("--out_path", type=str, default=str(Path("data/processed/graph_rec_ids/item_text_emb.npy")))
    args = parser.parse_args()

    items = _read_items(args.items_path)
    text_cols = [c.strip() for c in args.text_cols.split(",") if c.strip()]
    key_cols = [c.strip() for c in args.item_key_cols.split(",") if c.strip()]
    meta_map = {}
    for p in args.meta_csv:
        if p:
            meta_map.update(_read_meta(p, text_cols, key_cols))
    texts = _merge_texts(items, meta_map)

    emb = None
    if args.embedder == "tfidf":
        emb = _tfidf_embed(texts, dim=args.dim, ngram_min=args.ngram_min, ngram_max=args.ngram_max)
    elif args.embedder == "bge-small":
        emb = _st_embed(texts, model_name=args.model_name, batch_size=args.batch_size, device=args.device)
    elif args.embedder == "bert":
        emb = _bert_embed(texts, model_name=args.model_name, batch_size=args.batch_size, device=args.device, max_length=args.max_length)
    if emb is None:
        emb = _hash_embed(texts, dim=args.dim, ngram_min=args.ngram_min, ngram_max=args.ngram_max)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), emb)
    print(f"saved: {out_path} shape={emb.shape}")

    if args.text_out:
        text_out = Path(args.text_out)
        text_out.parent.mkdir(parents=True, exist_ok=True)
        with open(text_out, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["item_id_num", "item_id", "text"])
            for idx, text in enumerate(texts):
                item_id_num, item_id = items[idx]
                writer.writerow([item_id_num, item_id, text])
        print(f"saved: {text_out}")

if __name__ == "__main__":
    main()
