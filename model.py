import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class DualGCNEncoder(nn.Module):
    def __init__(self, dims, emb_dim, num_layers=2):
        super().__init__()
        self.num_users, self.num_baskets, self.num_items, self.num_categories, self.num_pricelevels, self.num_freqlevels = dims
        self.num_layers = num_layers
        self.emb_user = nn.Embedding(self.num_users + 1, emb_dim)
        self.emb_basket = nn.Embedding(self.num_baskets + 1, emb_dim)
        self.emb_item = nn.Embedding(self.num_items + 1, emb_dim)
        self.emb_category = nn.Embedding(self.num_categories + 1, emb_dim)
        self.emb_pricelevel = nn.Embedding(self.num_pricelevels + 1, emb_dim)
        self.emb_frequency = nn.Embedding(self.num_freqlevels + 1, emb_dim)
        self.proj_item = nn.Linear(emb_dim * 2, emb_dim)
        self.item_text_emb = None
        self.text_proj = None
        self.text_fuse = None
        self.item_gcn_base = None
        self.item_text_proj = None

    def set_item_text_emb(self, item_text_emb):
        if item_text_emb is None:
            self.item_text_emb = None
            self.text_proj = None
            self.text_fuse = None
            return
        if not isinstance(item_text_emb, torch.Tensor):
            item_text_emb = torch.tensor(item_text_emb, dtype=torch.float32)
        self.item_text_emb = item_text_emb.float()
        text_dim = int(self.item_text_emb.size(1))
        self.text_proj = nn.Linear(text_dim, self.proj_item.out_features)
        self.text_fuse = nn.Linear(self.proj_item.out_features * 2, self.proj_item.out_features)

    def _lightgcn(self, adj, x):
        out = x
        all_emb = [x]
        for _ in range(self.num_layers):
            out = torch.sparse.mm(adj, out)
            all_emb.append(out)
        return torch.stack(all_emb, dim=0).mean(dim=0)

    def forward(self, adj_ubi, adj_itemmeta):
        n1 = self.num_users + self.num_baskets + self.num_items
        x1 = torch.zeros((n1, self.emb_item.embedding_dim), device=adj_ubi.device)
        x1[: self.num_users] = self.emb_user.weight[: self.num_users]
        x1[self.num_users: self.num_users + self.num_baskets] = self.emb_basket.weight[: self.num_baskets]
        x1[self.num_users + self.num_baskets:] = self.emb_item.weight[: self.num_items]
        h1 = self._lightgcn(adj_ubi, x1)
        item_h1 = h1[self.num_users + self.num_baskets: self.num_users + self.num_baskets + self.num_items]
        n2 = self.num_items + self.num_pricelevels + self.num_categories + self.num_freqlevels
        x2 = torch.zeros((n2, self.emb_item.embedding_dim), device=adj_itemmeta.device)
        x2[: self.num_items] = self.emb_item.weight[: self.num_items]
        x2[self.num_items: self.num_items + self.num_pricelevels] = self.emb_pricelevel.weight[: self.num_pricelevels]
        x2[self.num_items + self.num_pricelevels: self.num_items + self.num_pricelevels + self.num_categories] = self.emb_category.weight[: self.num_categories]
        x2[self.num_items + self.num_pricelevels + self.num_categories:] = self.emb_frequency.weight[: self.num_freqlevels]
        h2 = self._lightgcn(adj_itemmeta, x2)
        item_h2 = h2[: self.num_items]
        item_h = torch.cat([item_h1, item_h2], dim=1)
        item_out = self.proj_item(item_h)
        if self.item_text_emb is not None and self.text_proj is not None and self.text_fuse is not None:
            text_emb = self.item_text_emb[: self.num_items].to(item_out.device)
            text_proj = self.text_proj(text_emb)
            self.item_gcn_base = item_out
            self.item_text_proj = text_proj
            item_out = self.text_fuse(torch.cat([item_out, text_proj], dim=1))
        basket_out = h1[self.num_users: self.num_users + self.num_baskets]
        user_out = h1[: self.num_users]
        return item_out, basket_out, user_out

class PriceVAE(nn.Module):
    def __init__(self, seq_len, hidden_dim, z_dim):
        super().__init__()
        self.seq_len = seq_len
        self.fc1 = nn.Linear(seq_len, hidden_dim)
        self.drop1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)
        self.fc_dec1 = nn.Linear(z_dim, hidden_dim)
        self.drop2 = nn.Dropout(0.2)
        self.fc_dec2 = nn.Linear(hidden_dim, seq_len)

    def encode(self, x):
        h = F.relu(self.fc1(x))
        h = self.drop1(h)
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.fc_dec1(z))
        h = self.drop2(h)
        return self.fc_dec2(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return z, recon, mu, logvar

class PriceGRUVAE(nn.Module):
    def __init__(self, seq_len, hidden_dim, z_dim):
        super().__init__()
        self.seq_len = seq_len
        self.enc_gru = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)
        self.dec_init = nn.Linear(z_dim, hidden_dim)
        self.dec_gru = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.dec_out = nn.Linear(hidden_dim, 1)

    def encode(self, x):
        x = x.unsqueeze(-1)
        _, h = self.enc_gru(x)
        h_last = h[-1]
        mu = self.fc_mu(h_last)
        logvar = self.fc_logvar(h_last)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h0 = self.dec_init(z).unsqueeze(0)
        bsz = z.size(0)
        inp = torch.zeros((bsz, self.seq_len, 1), device=z.device)
        out, _ = self.dec_gru(inp, h0)
        recon = self.dec_out(out).squeeze(-1)
        return recon

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return z, recon, mu, logvar

class PriceGRUVAEVec(nn.Module):
    def __init__(self, seq_len, hidden_dim, z_dim, in_dim, num_layers=1):
        super().__init__()
        self.seq_len = seq_len
        self.in_dim = in_dim
        self.num_layers = num_layers
        self.enc_gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)
        self.dec_init = nn.Linear(z_dim, hidden_dim)
        self.dec_gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.dec_out = nn.Linear(hidden_dim, in_dim)

    def encode(self, x):
        _, h = self.enc_gru(x)
        h_last = h[-1]
        mu = self.fc_mu(h_last)
        logvar = self.fc_logvar(h_last)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, seq_len):
        h0 = self.dec_init(z).unsqueeze(0).repeat(self.num_layers, 1, 1)
        bsz = z.size(0)
        inp = torch.zeros((bsz, seq_len, self.in_dim), device=z.device)
        out, _ = self.dec_gru(inp, h0)
        recon = self.dec_out(out)
        return recon

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, x.size(1))
        return z, recon, mu, logvar
class BasketGRUVAE(nn.Module):
    def __init__(self, hidden_dim, z_dim, in_dim, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.enc_gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)
        self.dec_init = nn.Linear(z_dim, hidden_dim)
        self.dec_gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.dec_out = nn.Linear(hidden_dim, in_dim)

    def encode(self, x):
        _, h = self.enc_gru(x)
        h_last = h[-1]
        mu = self.fc_mu(h_last)
        logvar = self.fc_logvar(h_last)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, seq_len):
        h0 = self.dec_init(z).unsqueeze(0).repeat(self.num_layers, 1, 1)
        bsz = z.size(0)
        inp = torch.zeros((bsz, seq_len, self.dec_out.out_features), device=z.device)
        out, _ = self.dec_gru(inp, h0)
        recon = self.dec_out(out)
        return recon

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, x.size(1))
        return z, recon, mu, logvar

class SequenceGRU(nn.Module):
    def __init__(self, item_dim, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(item_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, basket_item_masks, item_embeddings):
        bsz, T, V = basket_item_masks.shape
        masked = torch.matmul(basket_item_masks, item_embeddings)
        cnts = torch.clamp(basket_item_masks.sum(dim=2, keepdim=True), min=1.0)
        pooled = masked / cnts
        x = self.proj(pooled)
        out, h = self.gru(x)
        return h[-1]

class NextBasketModel(nn.Module):
    def __init__(self, dims, emb_dim=64, gru_dim=128, price_hidden=128, price_z=32, price_seq_len=6):
        super().__init__()
        self.dims = dims
        self.encoder = DualGCNEncoder(dims, emb_dim)
        self.seq_gru = SequenceGRU(emb_dim, gru_dim)
        self.price_vae = PriceVAE(seq_len=price_seq_len, hidden_dim=price_hidden, z_dim=price_z)
        self.q_proj = nn.Linear(gru_dim + price_z, emb_dim)
        self.classifier = nn.Linear(gru_dim + price_z, dims[2])
        self.user_proj = nn.Linear(emb_dim, emb_dim)
        self.user_item_alpha = nn.Parameter(torch.tensor(0.5))
        self.repeat_alpha = nn.Parameter(torch.tensor(0.5))
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, adj_ubi, adj_itemmeta, batch):
        item_emb, basket_emb, user_emb = self.encoder(adj_ubi, adj_itemmeta)
        item_emb = F.normalize(item_emb, dim=1)
        seq_h = self.seq_gru(batch["item_masks"], item_emb)
        price_seq = batch["price_seq"]
        if price_seq.size(1) >= self.price_vae.seq_len:
            price_seq = price_seq[:, -self.price_vae.seq_len:]
        else:
            pad = torch.zeros((price_seq.size(0), self.price_vae.seq_len - price_seq.size(1)), device=price_seq.device)
            price_seq = torch.cat([pad, price_seq], dim=1)
        z, recon, mu, logvar = self.price_vae(price_seq)
        seq_rep = torch.cat([seq_h, z], dim=1)
        q = self.q_proj(seq_rep)
        user_ids = batch["user_ids"] - 1
        user_ids = torch.clamp(user_ids, min=0, max=self.dims[0]-1)
        u_pref = self.user_proj(user_emb[user_ids])
        dot_scores = torch.matmul(q, item_emb.t())
        user_scores = torch.matmul(u_pref, item_emb.t())
        logits = self.classifier(seq_rep) + dot_scores + self.user_item_alpha * user_scores + self.repeat_alpha * batch["repeat_vec"]
        return logits, item_emb, mu, logvar, recon, q

def vae_kld(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()

def info_nce(query, positives, negatives, temperature=0.07):
    q = F.normalize(query, dim=1)
    pos = F.normalize(positives, dim=1)
    neg = F.normalize(negatives, dim=1)
    pos_sim = torch.sum(q * pos, dim=1, keepdim=True)
    neg_sim = torch.matmul(q, neg.t())
    logits = torch.cat([pos_sim / temperature, neg_sim / temperature], dim=1)
    labels = torch.zeros(q.size(0), dtype=torch.long, device=q.device)
    return F.cross_entropy(logits, labels)
