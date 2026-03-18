import os
import math
import random
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import torch
# 大多数
def _parse_seq_line(line: str) -> Tuple[int, List[List[int]]]:
    uid_str, seq_str = line.strip().split(":", 1)
    uid = int(uid_str.strip())
    baskets = []
    parts = [p.strip() for p in seq_str.strip().split("|") if p.strip()]
    for p in parts:
        if not p:
            continue
        tokens = p.strip().split()
        items = []
        for x in tokens:
            if not len(x):
                continue
            try:
                items.append(int(x))
            except Exception:
                continue
        baskets.append(items)
    return uid, baskets

def _parse_price_line(line: str) -> Tuple[int, List[List[float]]]:
    uid_str, seq_str = line.strip().split(":", 1)
    uid = int(uid_str.strip())
    baskets = []
    parts = [p.strip() for p in seq_str.strip().split("|") if p.strip()]
    for p in parts:
        vals = [float(x) for x in p.strip().split() if len(x)]
        baskets.append(vals)
    return uid, baskets

class QuarterDataset:
    def __init__(self, data_dir: str, quarter: str, min_hist: int = 6):
        self.data_dir = Path(data_dir)
        self.quarter = quarter
        self.min_hist = min_hist
        self.items_seq_path = self.data_dir / f"items_seq_{quarter}.txt"
        self.prices_seq_path = self.data_dir / f"prices_seq_{quarter}.txt"
        self.edge_user_basket = self.data_dir / f"edge_user_basket_ids_{quarter}.txt"
        self.edge_basket_item = self.data_dir / f"edge_basket_item_ids_{quarter}.txt"
        self.edge_item_pricelevel = self.data_dir / f"edge_item_pricelevel_ids_{quarter}.txt"
        self.edge_item_category = self.data_dir / f"edge_item_category_ids_{quarter}.txt"
        self.users_ids = self.data_dir / "users_ids.txt"
        self.items_ids = self.data_dir / "items_ids.txt"
        self.baskets_ids = self.data_dir / "baskets_ids.txt"
        self.categories_ids = self.data_dir / "categories_ids.txt"
        self.pricelevels_ids = self.data_dir / "pricelevels_ids.txt"
        self.user_sequences = {}
        self.price_sequences = {}
        self.num_users = 0
        self.num_items = 0
        self.num_baskets = 0
        self.num_categories = 0
        self.num_pricelevels = 0
        self.num_freqlevels = 0
        self._load_sequences()
        self._load_counts()
        self._popularity = None
        self.user_basket_order = {}
        self._load_user_basket_order()

    def _load_sequences(self):
        with open(self.items_seq_path, "r", encoding="utf-8") as f:
            for line in f:
                uid, baskets = _parse_seq_line(line)
                self.user_sequences[uid] = baskets
        with open(self.prices_seq_path, "r", encoding="utf-8") as f:
            for line in f:
                uid, baskets = _parse_price_line(line)
                self.price_sequences[uid] = baskets

    def _count_ids(self, path: Path) -> int:
        with open(path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)

    def _load_counts(self):
        self.num_users = max(0, self._count_ids(self.users_ids) - 1)
        self.num_items = max(0, self._count_ids(self.items_ids) - 1)
        self.num_baskets = max(0, self._count_ids(self.baskets_ids) - 1)
        self.num_categories = max(0, self._count_ids(self.categories_ids) - 1)
        self.num_pricelevels = max(0, self._count_ids(self.pricelevels_ids) - 1)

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

    def build_graph_ubi(self, allowed_baskets: set = None) -> Tuple[torch.Tensor, int]:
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
        d_left = deg_inv_sqrt
        d_right = deg_inv_sqrt
        r = adj.coalesce()
        rr = r.indices()
        vv = r.values()
        vv = vv * d_left[rr[0]] * d_right[rr[1]]
        norm_adj = torch.sparse_coo_tensor(rr, vv, r.size())
        return norm_adj, n

    def build_graph_itemmeta(self, allowed_baskets: set = None, include_pricelevel: bool = True) -> Tuple[torch.Tensor, int, int, int]:
        counts = {}
        date_map = {}
        from datetime import datetime
        latest = None
        with open(self.edge_user_basket, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx == 0:
                    continue
                parts = line.strip().split(",")
                b_id = int(parts[1])
                d = parts[2]
                date_map[b_id] = d
                if allowed_baskets is None or b_id in allowed_baskets:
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
        d_left = deg_inv_sqrt
        d_right = deg_inv_sqrt
        r = adj.coalesce()
        rr = r.indices()
        vv = r.values()
        vv = vv * d_left[rr[0]] * d_right[rr[1]]
        norm_adj = torch.sparse_coo_tensor(rr, vv, r.size())
        return norm_adj, n, i_off, self.num_freqlevels

    def get_item_popularity(self) -> torch.Tensor:
        if self._popularity is not None:
            return self._popularity
        counts = {}
        with open(self.edge_basket_item, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx == 0:
                    continue
                parts = line.strip().split(",")
                it = int(parts[1]) - 1
                qty = float(parts[2]) if len(parts) > 2 else 1.0
                counts[it] = counts.get(it, 0.0) + qty
        import numpy as np
        arr = np.zeros(self.num_items, dtype=np.float32)
        for k, v in counts.items():
            if 0 <= k < self.num_items:
                arr[k] = v
        arr = np.log1p(arr)
        if arr.max() > 0:
            arr = arr / arr.max()
        self._popularity = torch.tensor(arr, dtype=torch.float32)
        return self._popularity

    def get_samples(self) -> List[Dict]:
        samples = []
        for uid, baskets in self.user_sequences.items():
            prices = self.price_sequences.get(uid, [])
            m = min(len(baskets), len(prices))
            for t in range(1, m):
                hist_b = baskets[:t]
                tgt_b = baskets[t]
                hist_p = prices[:t]
                samples.append({
                    "user_id": uid,
                    "hist_baskets": hist_b,
                    "hist_prices": hist_p,
                    "target_items": tgt_b
                })
        return samples

    def get_samples_by_user_time(self, ratios: Tuple[float, float, float] = (0.7, 0.1, 0.2)):
        train, val, test = [], [], []
        train_baskets, val_baskets, test_baskets = set(), set(), set()
        train_hist_baskets, val_hist_baskets, test_hist_baskets = set(), set(), set()
        hist_len = max(self.min_hist, 1)
        for uid, baskets in self.user_sequences.items():
            prices = self.price_sequences.get(uid, [])
            m = min(len(baskets), len(prices))
            if uid not in self.user_basket_order:
                continue
            order = self.user_basket_order[uid]
            if len(order) < m:
                # 对齐长度，如果边数据比序列少，截断到最短
                m = min(m, len(order))
            t_train = int(ratios[0] * m)
            t_val = int((ratios[0] + ratios[1]) * m)
            for t in range(1, m):
                sample = {
                    "user_id": uid,
                    "hist_baskets": baskets[:t],
                    "hist_prices": prices[:t],
                    "target_items": baskets[t],
                    "target_basket_id": order[t]
                }
                hist_ids = order[:t]
                if t < t_train:
                    train.append(sample)
                    train_baskets.add(order[t])
                    for hb in hist_ids:
                        train_hist_baskets.add(hb)
                elif t < t_val:
                    val.append(sample)
                    val_baskets.add(order[t])
                    for hb in hist_ids:
                        val_hist_baskets.add(hb)
                else:
                    test.append(sample)
                    test_baskets.add(order[t])
                    for hb in hist_ids:
                        test_hist_baskets.add(hb)
        return (
            train, val, test,
            train_baskets, val_baskets, test_baskets,
            train_hist_baskets, val_hist_baskets, test_hist_baskets
        )

    def split(self, samples: List[Dict], ratios: Tuple[float, float, float] = (0.7, 0.1, 0.2)) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        random.shuffle(samples)
        n = len(samples)
        n_train = int(ratios[0] * n)
        n_val = int(ratios[1] * n)
        train = samples[:n_train]
        val = samples[n_train:n_train + n_val]
        test = samples[n_train + n_val:]
        return train, val, test

    def get_samples_by_calendar(self, window_days: Tuple[int, int, int] = (60, 15, 15), ratios: Tuple[float, float, float] = None):
        from datetime import datetime, timedelta
        date_map = {}
        dates = []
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
                    dates.append(dt)
                except Exception:
                    pass
        if not dates:
            return self.get_samples_by_user_time(ratios=(0.7, 0.1, 0.2))
        dates_sorted = sorted(set(dates))
        start = dates_sorted[0]
        if ratios is None:
            d1, d2, d3 = window_days
            train_end = start + timedelta(days=d1 - 1)
            val_end = train_end + timedelta(days=d2)
        else:
            n = len(dates_sorted)
            t_train = max(1, int(ratios[0] * n))
            t_val = max(1, int((ratios[0] + ratios[1]) * n))
            train_end = dates_sorted[min(n - 1, t_train - 1)]
            val_end = dates_sorted[min(n - 1, t_val - 1)]
        train, val, test = [], [], []
        train_baskets, val_baskets, test_baskets = set(), set(), set()
        train_hist_baskets, val_hist_baskets, test_hist_baskets = set(), set(), set()
        for uid, baskets in self.user_sequences.items():
            prices = self.price_sequences.get(uid, [])
            m = min(len(baskets), len(prices))
            if uid not in self.user_basket_order:
                continue
            order = self.user_basket_order[uid]
            if len(order) < m:
                m = min(m, len(order))
            for t in range(1, m):
                b_id = order[t]
                d_str = date_map.get(b_id)
                try:
                    dt = datetime.strptime(d_str, "%Y-%m-%d") if d_str else None
                except Exception:
                    dt = None
                sample = {
                    "user_id": uid,
                    "hist_baskets": baskets[:t],
                    "hist_prices": prices[:t],
                    "target_items": baskets[t],
                    "target_basket_id": b_id
                }
                hist_ids = order[:t]
                if dt is None:
                    test.append(sample)
                    test_baskets.add(b_id)
                    for hb in hist_ids:
                        test_hist_baskets.add(hb)
                elif dt <= train_end:
                    train.append(sample)
                    train_baskets.add(b_id)
                    for hb in hist_ids:
                        train_hist_baskets.add(hb)
                elif dt <= val_end:
                    val.append(sample)
                    val_baskets.add(b_id)
                    for hb in hist_ids:
                        val_hist_baskets.add(hb)
                else:
                    test.append(sample)
                    test_baskets.add(b_id)
                    for hb in hist_ids:
                        test_hist_baskets.add(hb)
        return (
            train, val, test,
            train_baskets, val_baskets, test_baskets,
            train_hist_baskets, val_hist_baskets, test_hist_baskets
        )

def collate_batch(batch: List[Dict], num_items: int, max_hist: int = 20, min_hist: int = 6) -> Dict[str, torch.Tensor]:
    bsz = len(batch)
    seq_lens = [min(len(x["hist_baskets"]), max_hist) for x in batch]
    T = max(max(seq_lens), min_hist)
    item_emb_masks = torch.zeros((bsz, T, num_items), dtype=torch.float32)
    price_vecs = []
    price_lists = []
    max_prices = 0
    repeat_vec = torch.zeros((bsz, num_items), dtype=torch.float32)
    for i, sample in enumerate(batch):
        hb_full = sample["hist_baskets"]
        hp_full = sample["hist_prices"]
        item_counts = {}
        take = min(len(hb_full), T)
        hb = hb_full[-take:]
        hp = hp_full[-take:]
        pad_len = T - take
        hb = ([[]] * pad_len) + hb
        hp = ([[]] * pad_len) + hp
        for t, items in enumerate(hb):
            for it in items:
                if it - 1 < num_items:
                    item_emb_masks[i, t, it - 1] = 1.0
                    w = 0.8 ** (len(hb) - 1 - t)
                    c = item_counts.get(it, 0) + 1
                    item_counts[it] = c
                    repeat_vec[i, it - 1] += math.log1p(c) * w
        avgs = [float(np.mean(p)) if len(p) else 0.0 for p in hp]
        price_vecs.append(avgs)
        price_lists.append(hp)
        local_max = 0 if len(hp) == 0 else max(len(p) for p in hp)
        if local_max > max_prices:
            max_prices = local_max
    price_seq = torch.tensor(price_vecs, dtype=torch.float32)
    if max_prices <= 0:
        price_tokens = torch.zeros((bsz, T, 1), dtype=torch.float32)
    else:
        price_tokens = torch.zeros((bsz, T, max_prices), dtype=torch.float32)
        for i in range(bsz):
            hp = price_lists[i]
            for t in range(T):
                plist = hp[t] if t < len(hp) else []
                for j, v in enumerate(plist[:max_prices]):
                    price_tokens[i, t, j] = float(v)
    targets = torch.zeros((bsz, num_items), dtype=torch.float32)
    user_ids = torch.tensor([x["user_id"] for x in batch], dtype=torch.int64)
    time_idx = None
    if len(batch) > 0 and "time_idx" in batch[0]:
        time_idx = torch.tensor([x.get("time_idx", 0) for x in batch], dtype=torch.int64)
    for i, sample in enumerate(batch):
        for it in sample["target_items"]:
            if it - 1 < num_items:
                targets[i, it - 1] = 1.0
    out = {"item_masks": item_emb_masks, "price_seq": price_seq, "price_tokens": price_tokens, "targets": targets, "user_ids": user_ids, "repeat_vec": repeat_vec}
    if time_idx is not None:
        out["time_idx"] = time_idx
    return out
