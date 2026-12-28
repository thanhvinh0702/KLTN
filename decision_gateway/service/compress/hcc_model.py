"""Trainable HCC-Dual hierarchy matching the synthetic PoC checkpoint."""

import torch
from torch import nn


class HCCDual(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, k, h = config.hidden_size, config.slots, config.heads
        self.k = k
        self.max_chunks = config.max_chunks_per_stream
        self.q_d = nn.Parameter(torch.empty(k, d))
        self.q_s = nn.Parameter(torch.empty(k, d))
        nn.init.normal_(self.q_d, std=0.02)
        nn.init.normal_(self.q_s, std=0.02)
        self.pool = nn.MultiheadAttention(d, h, dropout=config.dropout, batch_first=True)
        self.condition = nn.MultiheadAttention(d, h, dropout=config.dropout, batch_first=True)
        self.condition_norm = nn.LayerNorm(d)

        self.stream_embedding = nn.Embedding(2, d)
        self.chunk_embedding = nn.Embedding(self.max_chunks, d)
        self.slot_embedding = nn.Embedding(k, d)
        for embedding in (self.stream_embedding, self.chunk_embedding, self.slot_embedding):
            nn.init.normal_(embedding.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=h, dim_feedforward=config.global_ff,
            dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.global_transformer = nn.TransformerEncoder(
            layer, num_layers=config.global_layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)

        self.fusion = nn.MultiheadAttention(d, h, dropout=config.dropout, batch_first=True)
        self.fusion_norm = nn.LayerNorm(d)
        self.classifier = nn.Linear(d, 2)

    def structural_embeddings(self, n, stream, device):
        if n > self.max_chunks:
            raise ValueError(f"{n} chunks exceed the configured position capacity {self.max_chunks}")
        stream_ids = torch.full((n, self.k), stream, dtype=torch.long, device=device)
        chunk_ids = torch.arange(n, device=device)[:, None].expand(n, self.k)
        slot_ids = torch.arange(self.k, device=device)[None, :].expand(n, self.k)
        return self.stream_embedding(stream_ids) + self.chunk_embedding(chunk_ids) + self.slot_embedding(slot_ids)

    def forward(self, h_d, valid_d, h_s, valid_s):
        # h_d: [P, max specification chunk length, d]
        # h_s: [M, max state chunk length, d]
        p, m = len(h_d), len(h_s)
        assert p > 0 and m > 0
        z_d, _ = self.pool(self.q_d.unsqueeze(0).expand(p, -1, -1), h_d, h_d,
                           key_padding_mask=~valid_d, need_weights=False)
        d_slots = z_d.flatten(0, 1).unsqueeze(0)  # [1, P*k, d]
        q_s = self.q_s.unsqueeze(0)
        delta_q, _ = self.condition(q_s, d_slots, d_slots, need_weights=False)
        q_hat = self.condition_norm(q_s + delta_q)
        z_s, _ = self.pool(q_hat.expand(m, -1, -1), h_s, h_s,
                           key_padding_mask=~valid_s, need_weights=False)

        z_d = z_d + self.structural_embeddings(p, 0, h_d.device)
        z_s = z_s + self.structural_embeddings(m, 1, h_s.device)
        z = torch.cat((z_d.flatten(0, 1), z_s.flatten(0, 1)), dim=0)
        g = self.global_transformer(z.unsqueeze(0)).squeeze(0)
        g_d = g[:p*self.k]                                          # [P*k, d]
        g_s = g[p*self.k:].reshape(m, self.k, h_s.size(-1))           # [M, k, d]

        # F2: memory = all specification slots + own global state slots.
        memory = torch.cat((g_d.unsqueeze(0).expand(m, -1, -1), g_s), dim=1)
        delta_h, _ = self.fusion(h_s, memory, memory, need_weights=False)
        enriched = self.fusion_norm(h_s + delta_h)
        logits = self.classifier(enriched[valid_s])                  # [L, 2], row-major source order
        assert len(logits) == int(valid_s.sum())
        return logits

