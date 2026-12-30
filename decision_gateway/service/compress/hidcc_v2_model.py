"""HiDCC v2 inference hierarchy matching the training notebook checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class F3TokenFusion(nn.Module):
    """All-slot cross-attention with K/V shared between query groups."""
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.heads = config.heads
        self.head_dim = d // self.heads
        self.dropout = config.dropout
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)

    def split_heads(self, x):
        # [tokens, d] -> [1, heads, tokens, head_dim]
        return x.reshape(len(x), self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)

    def project_memory(self, memory):
        return self.split_heads(self.k_proj(memory)), self.split_heads(self.v_proj(memory))

    def forward(self, query, key, value):
        q = self.split_heads(self.q_proj(query))
        attended = F.scaled_dot_product_attention(
            q, key, value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        merged = attended.squeeze(0).transpose(0, 1).reshape(len(query), -1)
        return self.out_proj(merged)


class RefinementBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, h = config.hidden_size, config.heads
        self.k_S = config.k_S
        self.query_batch_size = config.fusion_query_batch_size
        self.state_pool = nn.MultiheadAttention(d, h, dropout=config.dropout, batch_first=True)
        self.stream_embedding = nn.Embedding(2, d)
        self.state_chunk_embedding = nn.Embedding(config.max_chunks_per_stream, d)
        self.state_slot_embedding = nn.Embedding(self.k_S, d)
        for embedding in (self.stream_embedding, self.state_chunk_embedding, self.state_slot_embedding):
            nn.init.normal_(embedding.weight, std=0.02)

        # Retain the V1 global encoder's pre-norm layers and final LayerNorm.
        if config.global_layers:
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=h, dim_feedforward=config.global_ff,
                dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.global_transformer = nn.TransformerEncoder(
                layer, num_layers=config.global_layers,
                norm=nn.LayerNorm(d), enable_nested_tensor=False,
            )
        else:
            self.global_transformer = nn.Identity()

        self.fusion = F3TokenFusion(config)
        self.fusion_norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, config.fusion_ff),
            nn.GELU(),
            nn.Linear(config.fusion_ff, d),
        )
        self.ffn_norm = nn.LayerNorm(d)

    def refine_tokens(self, original, token_chunk_pos, key, value):
        # Only Q receives the shared state chunk embedding.
        delta = self.fusion(original + token_chunk_pos, key, value)
        x = self.fusion_norm(original + delta)
        return self.ffn_norm(x + self.ffn(x))

    def forward(self, h_s, valid_s, spec_slots, q_hat, state_lengths):
        m = h_s.shape[0]
        chunk_ids = torch.arange(m, device=h_s.device)
        slot_ids = torch.arange(self.k_S, device=h_s.device)
        chunk_pos = self.state_chunk_embedding(chunk_ids)
        slot_pos = self.state_slot_embedding(slot_ids)

        z_s, _ = self.state_pool(
            q_hat.expand(m, -1, -1), h_s, h_s,
            key_padding_mask=~valid_s, need_weights=False,
        )
        z_s = z_s + chunk_pos[:, None, :] + slot_pos[None, :, :]
        # Spec positions were already added once, before query conditioning.
        z_d = spec_slots + self.stream_embedding.weight[0]
        z_s = z_s + self.stream_embedding.weight[1]
        z = torch.cat((z_d, z_s.flatten(0, 1)), dim=0)
        g = self.global_transformer(z.unsqueeze(0)).squeeze(0)

        # F3: all specification and state slots are visible to every valid token.
        key, value = self.fusion.project_memory(g)
        flat = h_s[valid_s]
        token_chunk_ids = valid_s.nonzero(as_tuple=True)[0]
        groups = []
        for start in range(0, len(flat), self.query_batch_size):
            end = min(len(flat), start + self.query_batch_size)
            original = flat[start:end]
            positions = chunk_pos[token_chunk_ids[start:end]]
            groups.append(self.refine_tokens(original, positions, key, value))
        refined = torch.cat(groups, dim=0)
        # Restore padded chunk layout for the next state pooling operation.
        return pad_sequence(refined.split(state_lengths), batch_first=True)


class HiDCCV2(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, h = config.hidden_size, config.heads
        self.k_D, self.k_S = config.k_D, config.k_S
        self.max_chunks = config.max_chunks_per_stream
        self.q_d = nn.Parameter(torch.empty(self.k_D, d))
        self.q_s = nn.Parameter(torch.empty(self.k_S, d))
        nn.init.normal_(self.q_d, std=0.02)
        nn.init.normal_(self.q_s, std=0.02)
        self.spec_pool = nn.MultiheadAttention(d, h, dropout=config.dropout, batch_first=True)
        self.spec_chunk_embedding = nn.Embedding(self.max_chunks, d)
        self.spec_slot_embedding = nn.Embedding(self.k_D, d)
        nn.init.normal_(self.spec_chunk_embedding.weight, std=0.02)
        nn.init.normal_(self.spec_slot_embedding.weight, std=0.02)
        self.condition = nn.MultiheadAttention(d, h, dropout=config.dropout, batch_first=True)
        self.condition_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([RefinementBlock(config) for _ in range(config.refinement_blocks)])
        self.classifier = nn.Linear(d, 2)

    def forward(self, h_d, valid_d, h_s, valid_s):
        p, m = len(h_d), len(h_s)
        if not 0 < p <= self.max_chunks or not 0 < m <= self.max_chunks:
            raise ValueError("Specification/state chunk count exceeds position capacity.")
        z_d, _ = self.spec_pool(
            self.q_d.unsqueeze(0).expand(p, -1, -1), h_d, h_d,
            key_padding_mask=~valid_d, need_weights=False,
        )
        chunk_ids = torch.arange(p, device=h_d.device)
        slot_ids = torch.arange(self.k_D, device=h_d.device)
        z_d = z_d + self.spec_chunk_embedding(chunk_ids)[:, None, :]
        z_d = z_d + self.spec_slot_embedding(slot_ids)[None, :, :]
        spec_slots = z_d.flatten(0, 1)  # [P*k_D, d], fixed across blocks
        q_s = self.q_s.unsqueeze(0)
        memory = spec_slots.unsqueeze(0)
        delta_q, _ = self.condition(q_s, memory, memory, need_weights=False)
        q_hat = self.condition_norm(q_s + delta_q)  # [1, k_S, d]
        state_lengths = valid_s.sum(dim=1).tolist()

        for block in self.blocks:
            h_s = block(h_s, valid_s, spec_slots, q_hat, state_lengths)

        logits = self.classifier(h_s[valid_s])
        assert logits.shape == (sum(state_lengths), 2)
        return logits
