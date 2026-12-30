"""HiDCC v2 with verbatim sentence anchors, matching the anchor training checkpoints.

`HiDCCAnchor` lets every state token read the specification tokens during fusion.
`HiDCCSpecAnchor` lets each state sentence read specification slots and chosen rule
sentences, then adds the result to the tokens of that sentence.
"""

import re
from dataclasses import dataclass

import torch
from torch import nn

from .hidcc_v2_model import HiDCCV2, RefinementBlock

_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+$")


@dataclass(frozen=True)
class Segments:
    """Sentences or records in flat state-token coordinates; none crosses a chunk."""

    spans: list[tuple[int, int]]
    chunks: list[int]


def split_segments(state: str, offsets: list[tuple[int, int]], chunk_lengths: list[int], limit: int) -> Segments:
    """Split at newlines, sentence ends, chunk ends, and at most `limit` tokens."""
    chunk_of_end = {}
    end = 0
    for index, length in enumerate(chunk_lengths):
        end += length
        chunk_of_end[end] = index
    if end != len(offsets):
        raise ValueError("State chunks do not cover the token offsets")
    spans, chunks = [], []
    start = chunk = 0
    for token, (left, _) in enumerate(offsets):
        stop = token + 1
        text = state[left:offsets[stop][0] if stop < len(offsets) else len(state)]
        if stop in chunk_of_end or "\n" in text or _SENTENCE_END.search(text) or stop - start >= limit:
            spans.append((start, stop))
            chunks.append(chunk)
            start = stop
            if stop in chunk_of_end:
                chunk = chunk_of_end[stop] + 1
    return Segments(spans, chunks)


def _segment_means(tokens, segments: Segments):
    """Mean vector of each segment, and the segment index of each token."""
    device = tokens.device
    lengths = torch.tensor([end - start for start, end in segments.spans], device=device)
    segment_ids = torch.repeat_interleave(torch.arange(len(lengths), device=device), lengths)
    sums = torch.zeros(len(lengths), tokens.shape[1], device=device, dtype=tokens.dtype)
    return sums.index_add(0, segment_ids, tokens) / lengths[:, None], segment_ids


def _pick_segments(scores: list[float], spans, groups: list[int], budget: int) -> list[int]:
    """Take the best whole segments that fit each group's token budget."""
    used, picked = {}, []
    for index in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        start, end = spans[index]
        group = groups[index]
        if used.get(group, 0) + end - start <= budget:
            used[group] = used.get(group, 0) + end - start
            picked.append(index)
    return picked


def _picked_tokens(picked: list[int], segment_ids, count: int):
    """Flat token positions of the picked segments, in source order."""
    chosen = torch.zeros(count, dtype=torch.bool, device=segment_ids.device)
    chosen[torch.tensor(picked, dtype=torch.long, device=segment_ids.device)] = True
    return chosen[segment_ids].nonzero(as_tuple=True)[0]


class AnchorRefinementBlock(RefinementBlock):
    """Refinement block whose fusion reads extra memory rows besides the slots."""

    def __init__(self, config, norm: str):
        super().__init__(config)
        self.norm = norm

    def refine_tokens(self, original, token_chunk_pos, key, value):
        if self.norm == "post":
            return super().refine_tokens(original, token_chunk_pos, key, value)
        x = original + self.fusion(self.fusion_norm(original + token_chunk_pos), key, value)
        return x + self.ffn(self.ffn_norm(x))

    def forward(self, h_s, valid_s, spec_slots, q_hat, state_lengths, read_segments):
        m = h_s.shape[0]
        chunk_pos = self.state_chunk_embedding(torch.arange(m, device=h_s.device))
        slot_pos = self.state_slot_embedding(torch.arange(self.k_S, device=h_s.device))
        z_s, _ = self.state_pool(
            q_hat.expand(m, -1, -1), h_s, h_s,
            key_padding_mask=~valid_s, need_weights=False,
        )
        z_s = z_s + chunk_pos[:, None, :] + slot_pos[None, :, :] + self.stream_embedding.weight[1]
        z_d = spec_slots + self.stream_embedding.weight[0]
        g = self.global_transformer(torch.cat((z_d, z_s.flatten(0, 1)))[None])[0]

        flat, extra_memory = read_segments(self, h_s[valid_s])
        key, value = self.fusion.project_memory(torch.cat((g, extra_memory)))
        positions = chunk_pos[valid_s.nonzero(as_tuple=True)[0]]
        refined = torch.cat([
            self.refine_tokens(tokens, position, key, value)
            for tokens, position in zip(
                flat.split(self.query_batch_size), positions.split(self.query_batch_size), strict=True
            )
        ])
        return nn.utils.rnn.pad_sequence(refined.split(state_lengths), batch_first=True)


class HiDCCAnchor(HiDCCV2):
    def __init__(self, config, norm: str, anchor_budget: int):
        if norm not in ("pre", "post"):
            raise ValueError(f"Unknown refinement norm: {norm!r}")
        if anchor_budget < 1:
            raise ValueError("The anchor budget must be positive")
        super().__init__(config)
        d = config.hidden_size
        self.anchor_budget = anchor_budget
        self.blocks = nn.ModuleList(AnchorRefinementBlock(config, norm) for _ in range(config.refinement_blocks))
        self.sel_attn = nn.MultiheadAttention(d, config.heads, batch_first=True)
        self.sel_nq = nn.LayerNorm(d)
        self.sel_mlp = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.anchor_norm = nn.LayerNorm(d)

    def _spec_memory(self, spec_tokens, spec_slots, spec_segments):
        """Return the specification rows that each state sentence reads."""
        return spec_tokens

    def _fusion_inputs(self, flat, context, segment_ids, spec_tokens, anchors):
        """Return the state tokens entering fusion and the memory rows added to the slots."""
        return flat, torch.cat((self.anchor_norm(spec_tokens), anchors))

    def forward(self, h_d, valid_d, h_s, valid_s, segments: Segments, spec_segments: "SpecSegments | None" = None):
        p, m = len(h_d), len(h_s)
        if not 0 < p <= self.max_chunks or not 0 < m <= self.max_chunks:
            raise ValueError("Specification/state chunk count exceeds position capacity.")
        device = h_s.device
        z_d, _ = self.spec_pool(
            self.q_d[None].expand(p, -1, -1), h_d, h_d,
            key_padding_mask=~valid_d, need_weights=False,
        )
        z_d = z_d + self.spec_chunk_embedding(torch.arange(p, device=device))[:, None, :]
        z_d = z_d + self.spec_slot_embedding(torch.arange(self.k_D, device=device))[None, :, :]
        spec_slots = z_d.flatten(0, 1)
        q_s = self.q_s[None]
        delta_q, _ = self.condition(q_s, spec_slots[None], spec_slots[None], need_weights=False)
        q_hat = self.condition_norm(q_s + delta_q)
        state_lengths = valid_s.sum(dim=1).tolist()

        spec_tokens = h_d[valid_d]
        spec_memory = self._spec_memory(spec_tokens, spec_slots, spec_segments)
        segment_chunks = torch.tensor(segments.chunks, device=device)

        def read_segments(block, flat):
            means, segment_ids = _segment_means(flat, segments)
            pooled = self.sel_nq(means)
            context, _ = self.sel_attn(pooled[None], spec_memory[None], spec_memory[None], need_weights=False)
            scores = self.sel_mlp(torch.cat((pooled, context[0]), dim=-1)).squeeze(-1)
            picked = _pick_segments(scores.tolist(), segments.spans, segments.chunks, self.anchor_budget)
            tokens = _picked_tokens(picked, segment_ids, len(segments.spans))
            owner = segment_ids[tokens]
            anchors = self.anchor_norm(flat[tokens]) * (2 * torch.sigmoid(scores[owner]))[:, None]
            anchors = anchors + block.state_chunk_embedding(segment_chunks[owner]) + block.stream_embedding.weight[1]
            return self._fusion_inputs(flat, context[0], segment_ids, spec_tokens, anchors)

        for block in self.blocks:
            h_s = block(h_s, valid_s, spec_slots, q_hat, state_lengths, read_segments)
        return self.classifier(h_s[valid_s])


@dataclass(frozen=True)
class SpecSegments:
    """Rule sentences in flat specification-token coordinates."""

    segments: Segments
    question_tokens: int


class HiDCCSpecAnchor(HiDCCAnchor):
    """State sentences read specification slots plus verbatim rule sentences, not every token."""

    def __init__(self, config, norm: str, anchor_budget: int, spec_anchor_budget: int):
        if spec_anchor_budget < 1:
            raise ValueError("The specification anchor budget must be positive")
        super().__init__(config, norm, anchor_budget)
        d = config.hidden_size
        self.spec_anchor_budget = spec_anchor_budget
        self.sent_out = nn.Linear(d, d)
        self.spec_sel_norm = nn.LayerNorm(d)
        self.spec_sel_mlp = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.spec_anchor_norm = nn.LayerNorm(d)

    def _spec_memory(self, spec_tokens, spec_slots, spec_segments: SpecSegments):
        """Slots of every chunk, then the rule sentences most relevant to the question."""
        device = spec_tokens.device
        segments = spec_segments.segments
        means, segment_ids = _segment_means(spec_tokens, segments)
        # The question opens the specification. Without one, compare rules with the whole text.
        question = spec_tokens[:spec_segments.question_tokens or None].mean(dim=0)
        rules, question = self.spec_sel_norm(means), self.spec_sel_norm(question)
        scores = self.spec_sel_mlp(torch.cat((rules, question.expand_as(rules)), dim=-1)).squeeze(-1)
        # One budget for the whole specification, unlike the per-chunk budget of the state.
        picked = _pick_segments(scores.tolist(), segments.spans, [0] * len(segments.spans), self.spec_anchor_budget)
        tokens = _picked_tokens(picked, segment_ids, len(segments.spans))
        owner = segment_ids[tokens]
        anchors = self.spec_anchor_norm(spec_tokens[tokens]) * (2 * torch.sigmoid(scores[owner]))[:, None]
        chunks = torch.tensor(segments.chunks, device=device)[owner]
        return torch.cat((spec_slots, anchors + self.spec_chunk_embedding(chunks)))

    def _fusion_inputs(self, flat, context, segment_ids, spec_tokens, anchors):
        return flat + self.sent_out(context)[segment_ids], anchors
