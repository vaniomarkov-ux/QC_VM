# -*- coding: utf-8 -*-
"""
Created on Tue Feb 17 15:20:38 2026

@author: vanio
"""
from __future__ import annotations
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch.nn.functional as F
 
from plot_distributions import plotDistribution, plotDistributions
import pickle
from typing import Dict, List, Tuple, Union, Optional, Any,Literal
import math

torch.set_num_threads(14)
torch.set_num_interop_threads(1)
import warnings
from numbers import Integral

import numpy as np
from plot_distributions import plotDistribution,plotDistributions 
from dataclasses import dataclass
from collections import defaultdict

import random

import sys

from typing import Dict, List, Optional, Tuple

import numpy as np

def build_sequence_relative_mse_rows(
    data_by_len: Dict[int, List[Tuple[List[int], float]]],
    max_len: int,
    eps: float = 1e-15,
):
    """
    Construct full-sequence rows for the objective

        (1 / number_of_lengths)
        sum_L sum_s p_L(s)
            [ (q_theta,L(s) - p_L(s)) / max(p_L(s), tau) ]^2.

    Returns
    -------
    rows : list
        Each row is:

            (
                sequence,          # tuple[int, ...]
                empirical_prob,    # p_L(sequence)
                objective_weight,  # p_L(sequence) / number_of_lengths
                sequence_length,
            )
    """
    available_lengths = [
        int(length)
        for length in sorted(data_by_len.keys())
        if (
            1 <= int(length) <= max_len
            and data_by_len[length]
        )
    ]

    if not available_lengths:
        raise ValueError(
            "No nonempty distributions were found through max_len."
        )

    number_of_lengths = len(
        available_lengths
    )

    length_weight = (
        1.0 / number_of_lengths
    )

    rows = []

    for length in available_lengths:
        # Aggregate defensively in case a sequence occurs more than once.
        probability_by_sequence = {}

        for sequence, probability in data_by_len[length]:
            sequence = tuple(
                int(symbol)
                for symbol in sequence
            )

            if len(sequence) != length:
                raise ValueError(
                    f"Sequence {sequence} has length {len(sequence)}, "
                    f"but appears in the length-{length} distribution."
                )

            probability = float(probability)

            if not np.isfinite(probability):
                raise ValueError(
                    f"Nonfinite probability for sequence {sequence}."
                )

            if probability < 0.0:
                raise ValueError(
                    f"Negative probability for sequence {sequence}."
                )

            probability_by_sequence[sequence] = (
                probability_by_sequence.get(
                    sequence,
                    0.0,
                )
                + probability
            )

        probability_sum = float(
            sum(
                probability_by_sequence.values()
            )
        )

        if probability_sum <= eps:
            raise ValueError(
                f"Length-{length} distribution has zero mass."
            )

        for sequence, probability in (
            probability_by_sequence.items()
        ):
            empirical_probability = (
                probability / probability_sum
            )

            # Under the p-weighted relative objective, a zero-probability
            # row has zero objective weight and an undefined relative
            # denominator, so omit it.
            if empirical_probability <= 0.0:
                continue

            objective_weight = (
                length_weight
                * empirical_probability
            )

            rows.append(
                (
                    sequence,
                    empirical_probability,
                    objective_weight,
                    length,
                )
            )

    if not rows:
        raise ValueError(
            "No positive-probability sequence rows were constructed."
        )

    total_weight = sum(
        row[2]
        for row in rows
    )

    if not np.isclose(
        total_weight,
        1.0,
        rtol=1e-8,
        atol=1e-10,
    ):
        raise RuntimeError(
            "Sequence objective weights do not sum to one: "
            f"{total_weight:.12f}."
        )

    return rows

#------------------------------------------------------------------------------
def collate_sequence_probability_batch(
    batch,
    BOS: int,
    PAD: int,
    device,
):
    """
    Prepare a batch for calculating complete sequence probabilities.

    A sequence

        (a_1, ..., a_L)

    is evaluated through

        q(a_1 | BOS)
        q(a_2 | BOS, a_1)
        ...
        q(a_L | BOS, a_1, ..., a_{L-1}).

    Identical prefixes shared by different sequences are evaluated only
    once within the batch.

    Returns
    -------
    X : LongTensor, shape (number_of_unique_prefixes, max_context)
    prefix_lengths : LongTensor, shape (number_of_unique_prefixes,)
    transition_prefix_indices : LongTensor, shape (number_of_transitions,)
    transition_symbols : LongTensor, shape (number_of_transitions,)
    transition_owners : LongTensor, shape (number_of_transitions,)
    empirical_probabilities : FloatTensor, shape (batch_size,)
    objective_weights : FloatTensor, shape (batch_size,)
    """
    if len(batch) == 0:
        raise ValueError(
            "Cannot collate an empty batch."
        )

    prefix_to_index = {}
    prefix_token_rows = []

    transition_prefix_indices = []
    transition_symbols = []
    transition_owners = []

    empirical_probabilities = []
    objective_weights = []

    for owner_index, row in enumerate(batch):
        (
            sequence,
            empirical_probability,
            objective_weight,
            _sequence_length,
        ) = row

        sequence = tuple(
            int(symbol)
            for symbol in sequence
        )

        if len(sequence) == 0:
            raise ValueError(
                "Empty sequences are not supported."
            )

        empirical_probabilities.append(
            float(empirical_probability)
        )

        objective_weights.append(
            float(objective_weight)
        )

        for time_index, next_symbol in enumerate(
            sequence
        ):
            prefix = sequence[:time_index]

            prefix_index = prefix_to_index.get(
                prefix
            )

            if prefix_index is None:
                prefix_index = len(
                    prefix_token_rows
                )

                prefix_to_index[prefix] = (
                    prefix_index
                )

                # The model always sees BOS followed by the prefix.
                prefix_token_rows.append(
                    [BOS] + list(prefix)
                )

            transition_prefix_indices.append(
                prefix_index
            )

            transition_symbols.append(
                int(next_symbol)
            )

            transition_owners.append(
                owner_index
            )

    prefix_lengths = torch.as_tensor(
        [
            len(tokens)
            for tokens in prefix_token_rows
        ],
        dtype=torch.long,
        device=device,
    )

    maximum_context = int(
        prefix_lengths.max().item()
    )

    X = torch.full(
        (
            len(prefix_token_rows),
            maximum_context,
        ),
        fill_value=PAD,
        dtype=torch.long,
        device=device,
    )

    for row_index, tokens in enumerate(
        prefix_token_rows
    ):
        X[
            row_index,
            :len(tokens),
        ] = torch.as_tensor(
            tokens,
            dtype=torch.long,
            device=device,
        )

    transition_prefix_indices = torch.as_tensor(
        transition_prefix_indices,
        dtype=torch.long,
        device=device,
    )

    transition_symbols = torch.as_tensor(
        transition_symbols,
        dtype=torch.long,
        device=device,
    )

    transition_owners = torch.as_tensor(
        transition_owners,
        dtype=torch.long,
        device=device,
    )

    empirical_probabilities = torch.as_tensor(
        empirical_probabilities,
        dtype=torch.float32,
        device=device,
    )

    objective_weights = torch.as_tensor(
        objective_weights,
        dtype=torch.float32,
        device=device,
    )

    return (
        X,
        prefix_lengths,
        transition_prefix_indices,
        transition_symbols,
        transition_owners,
        empirical_probabilities,
        objective_weights,
    )
#------------------------------------------------------------------------------
def transformer_sequence_probabilities(
    model,
    X,
    prefix_lengths,
    transition_prefix_indices,
    transition_symbols,
    transition_owners,
    batch_size: int,
):
    """
    Calculate q_theta(sequence) for every complete sequence in a batch.

    Returns
    -------
    sequence_probabilities : FloatTensor, shape (batch_size,)
    sequence_log_probabilities : FloatTensor, shape (batch_size,)
    """
    logits = model(
        X,
        prefix_lengths,
    )

    log_probabilities = F.log_softmax(
        logits,
        dim=-1,
    )

    transition_log_probabilities = (
        log_probabilities[
            transition_prefix_indices,
            transition_symbols,
        ]
    )

    sequence_log_probabilities = torch.zeros(
        batch_size,
        dtype=transition_log_probabilities.dtype,
        device=transition_log_probabilities.device,
    )

    sequence_log_probabilities.scatter_add_(
        dim=0,
        index=transition_owners,
        src=transition_log_probabilities,
    )

    sequence_probabilities = torch.exp(
        sequence_log_probabilities
    )

    return (
        sequence_probabilities,
        sequence_log_probabilities,
    )
#------------------------------------------------------------------------------
"""
E2E: Scalable causal Transformer for a process-language model from per-length distributions q_n.

Setting:
- Alphabet size: k (e.g., 4 or 16)
- Data given as per-length normalized distributions:
    for each length n: sum_{|s|=n} q_n(s) = 1
- Often provided as a flat list: [['0', p], ['00', p], ...]
  We group by length and normalize per length.

Objective:
- Learn p_theta(a_t | prefix) for a stochastic process, i.e. complete transitions:
    sum_a p_theta(a | prefix) = 1
- Targets derived from q_n:
    q(a | u) = q_t(u+a) / q_{t-1}(u)
  (with additive smoothing delta for sparsity/inconsistency)

Model:
- Decoder-only GPT-style causal Transformer
- We represent a prefix by its last hidden state (like the GRU baseline),
  and predict next-symbol distribution.

Outputs:
- trained model + helpers
- scaling runs: Tiny/Small/Base/Large with params + NLL

Requires: torch
"""
# =============================================================================
# 1) DATA REFORMAT (same input encoding format)
# =============================================================================
def flat_int_lists_to_by_len(
    flat: List[List[Any]],
    k: int,
    max_len: int,
    renorm_each_len: bool = True,
    tol: float = 1e-6,
) -> Dict[int, List[Tuple[List[int], float]]]:
    """
    Input format like:
      flat = [ [[0], p], [[1], p], [[0,1], p], ... ]
    where sequence is a list[int] and p is float.

    Output:
      data_by_len[n] = [([tokens], p_norm), ...]  with sum_{|s|=n} p_norm = 1 (if renorm_each_len)
    """
    by_len = defaultdict(list)

    for seq, p in flat:
        # seq is list[int], p is float
        if not isinstance(seq, list):
            raise TypeError(f"Expected seq as list[int], got {type(seq)}")
        if not (1 <= len(seq) <= max_len):
            continue
        p = float(p)
        if p < 0:
            raise ValueError(f"Negative probability p={p} for seq={seq}")
        for a in seq:
            a = int(a)
            if not (0 <= a < k):
                raise ValueError(f"Symbol {a} out of range [0,{k-1}] in seq={seq}")

        by_len[len(seq)].append((seq, p))

    out: Dict[int, List[Tuple[List[int], float]]] = {}
    for n, lst in by_len.items():
        total = sum(p for _, p in lst)
        if total <= 0:
            raise ValueError(f"Total mass is zero for length {n}")
        if abs(total - 1.0) > tol:
            if renorm_each_len:
                lst = [(seq, p / total) for seq, p in lst]
            else:
                raise ValueError(f"Length {n} sum={total}, expected 1.0")
        out[n] = lst

    if 1 not in out:
        raise ValueError("Need length-1 distribution present.")
    return out
def flat_strings_to_by_len(
    flat: List[List[Union[str, float]]],
    alphabet: str,
    max_len: int,
    renorm_each_len: bool = True,
    tol: float = 1e-6,
) -> Dict[int, List[Tuple[List[int], float]]]:
    """
    Convert flat [['0103', p], ...] into per-length dict:
        data_by_len[n] = [([token_ids...], prob), ...]

    Each symbol must be ONE CHARACTER from `alphabet`.
    Examples:
      - k=4:  alphabet="0123"
      - k=16: alphabet="0123456789ABCDEF"  (hex, single-character tokens)

    If your raw file is already lexicographically ordered, that's fine (order is irrelevant).
    """
    k = len(alphabet)
    char2id = {ch: i for i, ch in enumerate(alphabet)}
    by_len: Dict[int, List[Tuple[List[int], float]]] = defaultdict(list)

    for s, p in flat:
        if not isinstance(s, str):
            raise TypeError(f"Expected seq as str, got {type(s)}")
        if not (1 <= len(s) <= max_len):
            continue
        p = float(p)
        if p < 0:
            raise ValueError(f"Negative probability p={p} for seq={s}")

        seq = []
        for ch in s:
            if ch not in char2id:
                raise ValueError(f"Symbol '{ch}' not in alphabet '{alphabet}' for seq={s}")
            seq.append(char2id[ch])

        by_len[len(seq)].append((seq, p))

    out: Dict[int, List[Tuple[List[int], float]]] = {}
    for n, lst in by_len.items():
        total = sum(p for _, p in lst)
        if total <= 0:
            raise ValueError(f"Total probability mass is zero for length {n}")
        if abs(total - 1.0) > tol:
            if renorm_each_len:
                lst = [(seq, p / total) for seq, p in lst]
            else:
                raise ValueError(f"Length {n} sum={total}, expected 1.0")
        out[n] = lst

    if 1 not in out:
        raise ValueError("Need length-1 distribution present.")
    return out


def token_lists_to_by_len(
    token_prob: List[Tuple[List[int], float]],
    k: int,
    max_len: int,
    renorm_each_len: bool = True,
    tol: float = 1e-6,
) -> Dict[int, List[Tuple[List[int], float]]]:
    """
    If you already have tokenized sequences: [([0,1,2], p), ...]
    Convert to per-length dict and normalize per length.
    """
    by_len: Dict[int, List[Tuple[List[int], float]]] = defaultdict(list)

    for seq, p in token_prob:
        if not (1 <= len(seq) <= max_len):
            continue
        p = float(p)
        if p < 0:
            raise ValueError(f"Negative probability p={p} for seq={seq}")
        for a in seq:
            if not (0 <= a < k):
                raise ValueError(f"Symbol {a} out of range [0,{k-1}] in seq={seq}")
        by_len[len(seq)].append((seq, p))

    out: Dict[int, List[Tuple[List[int], float]]] = {}
    for n, lst in by_len.items():
        total = sum(p for _, p in lst)
        if total <= 0:
            raise ValueError(f"Total probability mass is zero for length {n}")
        if abs(total - 1.0) > tol:
            if renorm_each_len:
                lst = [(seq, p / total) for seq, p in lst]
            else:
                raise ValueError(f"Length {n} sum={total}, expected 1.0")
        out[n] = lst

    if 1 not in out:
        raise ValueError("Need length-1 distribution present.")
    return out




def safe_pickle_dump(obj, filepath, protocol=pickle.HIGHEST_PROTOCOL):
    """Flattens and writes an object to disk safely for cross-OS compatibility."""
    flat_bytes = pickle.dumps(obj, protocol=protocol)
    with open(filepath, 'wb') as f:
        f.write(flat_bytes)

def safe_pickle_load(filepath):
    """Reads a flat byte stream from disk and safely reconstructs the object."""
    with open(filepath, 'rb') as f:
        return pickle.loads(f.read())


# =============================================================================
# 2) BUILD PREFIX -> NEXT-SYMBOL TRAINING SET
# =============================================================================

@dataclass
class PrefixExample:
    x: torch.LongTensor        # [BOS] + prefix
    length: int                # true length of x
    target: torch.FloatTensor  # soft target distribution over k symbols
    weight: float              # prefix mass q_{t-1}(prefix)


def _prob_maps(data_by_len: Dict[int, List[Tuple[List[int], float]]]) -> Dict[int, Dict[Tuple[int, ...], float]]:
    pm: Dict[int, Dict[Tuple[int, ...], float]] = {}
    for n, lst in data_by_len.items():
        m: Dict[Tuple[int, ...], float] = {}
        for s, p in lst:
            m[tuple(s)] = float(p)
        pm[n] = m
    return pm


def build_prefix_transition_examples(
    data_by_len: Dict[int, List[Tuple[List[int], float]]],
    k: int,
    max_len: int,
    delta: float = 1e-5,
) -> Tuple[List[PrefixExample], int, int, int]:
    """
    Tokens:
      symbols: 0..k-1
      BOS: k
      PAD: k+1

    Build examples:
      - t=1: input=[BOS], target=q_1(a1)
      - t>=2: for each u of length t-1 from q_{t-1}:
            target[a] = (q_t(u+a) + delta) / (q_{t-1}(u) + delta*k)
            weight = q_{t-1}(u)
    """
    BOS = k
    PAD = k + 1
    vocab_in = k + 2
    pm = _prob_maps(data_by_len)

    if 1 not in pm:
        raise ValueError("Missing length-1 distribution q_1.")

    examples: List[PrefixExample] = []

    # t=1: empty prefix
    q1 = pm[1]
    raw = [0.0] * k
    for (a,), p in q1.items():
        raw[a] += p
    denom = 1.0 + delta * k
    tgt = torch.tensor([(m + delta) / denom for m in raw], dtype=torch.float32)
    x = torch.tensor([BOS], dtype=torch.long)
    examples.append(PrefixExample(x=x, length=x.numel(), target=tgt, weight=1.0))

    # t=2..max_len
    for t in range(2, max_len + 1):
        if (t not in pm) or (t - 1 not in pm):
            continue
        q_t = pm[t]
        q_prev = pm[t - 1]

        for u, q_u in q_prev.items():
            if q_u <= 0:
                continue
            next_raw = [q_t.get(u + (a,), 0.0) for a in range(k)]
            denom = q_u + delta * k
            tgt = torch.tensor([(m + delta) / denom for m in next_raw], dtype=torch.float32)
            x = torch.tensor([BOS] + list(u), dtype=torch.long)
            examples.append(PrefixExample(x=x, length=x.numel(), target=tgt, weight=float(q_u)))

    return examples, BOS, PAD, vocab_in


def oracle_weighted_nll(examples: List[PrefixExample]) -> float:
    """
    Best achievable weighted NLL for these (smoothed) targets:
      sum_w H(target) / sum_w
    """
    num = 0.0
    den = 0.0
    for ex in examples:
        h = float(-(ex.target * torch.log(ex.target + 1e-30)).sum())
        num += ex.weight * h
        den += ex.weight
    return num / max(den, 1e-12)


def collate_batch(batch: List[PrefixExample], pad_token: int, device: torch.device):
    B = len(batch)
    maxT = max(ex.length for ex in batch)
    X = torch.full((B, maxT), pad_token, dtype=torch.long)
    L = torch.tensor([ex.length for ex in batch], dtype=torch.long)
    T = torch.stack([ex.target for ex in batch], dim=0)
    W = torch.tensor([ex.weight for ex in batch], dtype=torch.float32)

    for i, ex in enumerate(batch):
        X[i, :ex.length] = ex.x

    return X.to(device), L.to(device), T.to(device), W.to(device)

# =============================================================================
# 3) SCALABLE CAUSAL TRANSFORMER (GPT-style)
# =============================================================================

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask, key_padding_mask):
        # pre-norm attention
        y = self.ln1(x)
        y, _ = self.attn(y, y, y, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(y)

        # pre-norm FFN
        y = self.ln2(x)
        y = self.ff(y)
        x = x + self.drop2(y)
        return x


class CausalTransformerNextSymbol(nn.Module):
    """
    Decoder-only transformer that outputs logits over k symbols for the "next symbol"
    given a prefix. We take the hidden state at the last (non-pad) position.
    """
    def __init__(
        self,
        vocab_in: int,
        k: int,
        pad_idx: int,
        max_ctx: int,          # maximum input length (BOS + max prefix length)
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        tie_embeddings: bool = False,  # usually irrelevant here because output dim is k (not vocab_in)
    ):
        super().__init__()
        self.k = k
        self.pad_idx = pad_idx
        self.max_ctx = max_ctx
        self.d_model = d_model

        if d_ff is None:
            d_ff = 4 * d_model

        self.tok_emb = nn.Embedding(vocab_in, d_model, padding_idx=pad_idx)
        self.pos_emb = nn.Embedding(max_ctx, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, k)

        # precompute a max causal mask (bool) on CPU; we slice to T and move to device
        full = torch.triu(torch.ones(max_ctx, max_ctx, dtype=torch.bool), diagonal=1)
        self.register_buffer("_causal_mask_full", full, persistent=False)

    def forward(self, x: torch.LongTensor, lengths: torch.LongTensor, return_layers: bool = False):
        """
        x: (B,T) with PAD
        lengths: (B,) true lengths
        return_layers: if True, returns list of layer outputs (B,T,d_model) including final.
        """
        B, T = x.shape
        if T > self.max_ctx:
            raise ValueError(f"Input length T={T} exceeds max_ctx={self.max_ctx}. Increase max_ctx.")

        device = x.device
        pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)  # (B,T)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h = self.drop(h)

        key_padding_mask = (x == self.pad_idx)  # True = ignore
        attn_mask = self._causal_mask_full[:T, :T].to(device)  # True = mask

        layer_states = [] if return_layers else None
        for blk in self.blocks:
            h = blk(h, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
            if return_layers:
                layer_states.append(h)

        h = self.ln_f(h)
        if return_layers:
            layer_states.append(h)

        # gather last valid token state per example
        idx = (lengths - 1).view(B, 1, 1).expand(B, 1, h.size(-1))
        last = h.gather(1, idx).squeeze(1)  # (B,d_model)
        logits = self.head(last)            # (B,k)

        if return_layers:
            return logits, layer_states
        return logits


def soft_ce(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    return -(soft_targets * logp).sum(dim=-1)  # (B,)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 4) TRAINING + EVAL + REPRESENTATION EXTRACTION
# =============================================================================

@dataclass
class TrainedTransformerProcess:
    model: CausalTransformerNextSymbol
    k: int
    BOS: int
    PAD: int
    max_len: int
    device: torch.device

    @torch.no_grad()
    def next_dist(self, prefix: List[int], eps_mix: float = 0.0) -> torch.Tensor:
        self.model.eval()
        x = torch.tensor([self.BOS] + prefix, dtype=torch.long, device=self.device).unsqueeze(0)
        lengths = torch.tensor([x.size(1)], dtype=torch.long, device=self.device)
        logits = self.model(x, lengths).squeeze(0)
        p = torch.softmax(logits, dim=-1)
        if eps_mix > 0:
            p = (1 - eps_mix) * p + eps_mix * (torch.ones_like(p) / self.k)
        return p

    @torch.no_grad()
    def logprob_fixed_length(self, seq: List[int], eps_mix: float = 0.0) -> float:
        lp = 0.0
        prefix: List[int] = []
        for a in seq:
            p = self.next_dist(prefix, eps_mix=eps_mix)
            lp += float(torch.log(p[a] + 1e-30))
            prefix.append(a)
        return lp

    @torch.no_grad()
    def sample(self, length: int, temperature: float = 1.0) -> List[int]:
        self.model.eval()
        seq: List[int] = []
        for _ in range(length):
            x = torch.tensor([self.BOS] + seq, dtype=torch.long, device=self.device).unsqueeze(0)
            lengths = torch.tensor([x.size(1)], dtype=torch.long, device=self.device)
            logits = self.model(x, lengths).squeeze(0) / max(temperature, 1e-6)
            p = torch.softmax(logits, dim=-1)
            a = int(torch.multinomial(p, num_samples=1).item())
            seq.append(a)
        return seq

    @torch.no_grad()
    def embed_prefixes(self, prefixes: List[List[int]], layer: int = -1) -> torch.Tensor:
        """
        Extract a representation for each prefix: last-token hidden state at a chosen layer.

        layer index:
          -1 => final layernorm output (recommended)
          0..n_layers-1 => output after that block
        Returns:
          Z: (N, d_model)
        """
        self.model.eval()
        # batch by padding
        BOS = self.BOS
        PAD = self.PAD
        xs = [torch.tensor([BOS] + p, dtype=torch.long) for p in prefixes]
        lengths = torch.tensor([x.numel() for x in xs], dtype=torch.long, device=self.device)
        maxT = int(lengths.max().item())
        X = torch.full((len(xs), maxT), PAD, dtype=torch.long)
        for i, x in enumerate(xs):
            X[i, :x.numel()] = x
        X = X.to(self.device)

        logits, layer_states = self.model(X, lengths, return_layers=True)
        # layer_states includes per-block outputs + final ln_f output at the end
        h = layer_states[layer]  # (N,T,d)
        idx = (lengths - 1).view(-1, 1, 1).expand(h.size(0), 1, h.size(2))
        last = h.gather(1, idx).squeeze(1)  # (N,d)
        return last

def Rep(seq, gen_model):
    rep = gen_model.embed_prefixes([seq])
    return rep[0]



def train_transformer_process_old(
    data_by_len: Dict[int, List[Tuple[List[int], float]]],
    k: int,
    max_len: int = 7,
    delta: float = 1e-5,
    # Transformer config
    d_model: int = 256,
    n_layers: int = 4,
    n_heads: int = 4,
    d_ff: Optional[int] = None,
    dropout: float = 0.1,
    # optimization
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    epochs: int = 200,
    batch_size: int = 512,
    grad_clip: float = 1.0,
    seed: int = 0,
    device: Optional[str] = None,
    print_every: int = 25,
) -> TrainedTransformerProcess:
    random.seed(seed)
    torch.manual_seed(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    examples, BOS, PAD, vocab_in = build_prefix_transition_examples(
        data_by_len=data_by_len, k=k, max_len=max_len, delta=delta
    )

    oracle = oracle_weighted_nll(examples)
    max_ctx = max_len+1  # BOS + prefix up to length (max_len-1) => max_len tokens

    model = CausalTransformerNextSymbol(
        vocab_in=vocab_in,
        k=k,
        pad_idx=PAD,
        max_ctx=max_ctx,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        dropout=dropout,
    ).to(dev)


    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))

    n = len(examples)
    for ep in range(1, epochs + 1):
        idx = torch.randperm(n).tolist()
        total_loss_mass = 0.0
        total_mass = 0.0

        model.train()
        for i in range(0, n, batch_size):
            batch = [examples[j] for j in idx[i:i + batch_size]]
            X, L, T, W = collate_batch(batch, pad_token=PAD, device=dev)

            logits = model(X, L)            # (B,k)
            loss_vec = soft_ce(logits, T)   # (B,)
            loss = (W * loss_vec).sum() / (W.sum() + 1e-12)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            total_loss_mass += float((W * loss_vec).sum().detach().cpu())
            total_mass += float(W.sum().detach().cpu())

        if ep == 1 or (print_every and ep % print_every == 0):
            nll = total_loss_mass / max(total_mass, 1e-12)
            print(f"epoch {ep:4d}  weighted_NLL={nll:.8f}  (ppl={math.exp(nll):.4f})  gap_to_oracle={nll-oracle:+.6f}")

    return TrainedTransformerProcess(model=model, k=k, BOS=BOS, PAD=PAD, max_len=max_len, device=dev)
#------------------------------------------------------------------------------
def train_transformer_process(
    data_by_len: Dict[
        int,
        List[Tuple[List[int], float]],
    ],
    k: int,
    max_len: int = 7,
    delta: float = 1e-5,

    # Transformer configuration
    d_model: int = 256,
    n_layers: int = 4,
    n_heads: int = 4,
    d_ff: Optional[int] = None,
    dropout: float = 0.1,

    # Optimization
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    epochs: int = 200,
    batch_size: int = 512,
    grad_clip: float = 1.0,
    seed: int = 0,
    device: Optional[str] = None,
    print_every: int = 25,

    # New
    optimizer_name: str = "adamw",
    loss_kind: str = "weighted_nll",
    relative_floor: float = 0.0,
) -> TrainedTransformerProcess:
    """
    Train a causal Transformer generative process.

    loss_kind="weighted_nll"
        Existing transition-level weighted soft cross-entropy.

    loss_kind="relative_mse"
        Sequence-level probability-space relative MSE:

            (1 / number_of_lengths)
            sum_L sum_s p_L(s)
                [
                    (q_theta,L(s) - p_L(s))
                    / max(p_L(s), relative_floor)
                ]^2

        This is directly comparable to the quantum relative-MSE
        sequence-probability objective.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device is None:
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    dev = torch.device(device)

    loss_kind_normalized = (
        loss_kind.lower().strip()
    )

    if loss_kind_normalized in {
        "nll",
        "weighted_nll",
        "cross_entropy",
        "soft_ce",
    }:
        loss_kind_normalized = "weighted_nll"

    elif loss_kind_normalized in {
        "relative_mse",
        "relativemse",
        "relative-mse",
    }:
        loss_kind_normalized = "relative_mse"

    else:
        raise ValueError(
            "loss_kind must be 'weighted_nll' "
            "or 'relative_mse'."
        )

    relative_floor = float(
        relative_floor
    )

    if (
        not np.isfinite(relative_floor)
        or relative_floor < 0.0
    ):
        raise ValueError(
            "relative_floor must be finite and nonnegative."
        )

    # This still provides BOS, PAD, vocab_in and the transition examples
    # needed by the NLL branch.
    examples, BOS, PAD, vocab_in = (
        build_prefix_transition_examples(
            data_by_len=data_by_len,
            k=k,
            max_len=max_len,
            delta=delta,
        )
    )

    oracle = oracle_weighted_nll(
        examples
    )

    max_ctx = max_len + 1

    model = CausalTransformerNextSymbol(
        vocab_in=vocab_in,
        k=k,
        pad_idx=PAD,
        max_ctx=max_ctx,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        dropout=dropout,
    ).to(dev)

    optimizer_name_normalized = (
        optimizer_name.lower().strip()
    )

    if optimizer_name_normalized == "adam":
        opt = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.95),
        )

    elif optimizer_name_normalized == "adamw":
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.95),
        )

    else:
        raise ValueError(
            "optimizer_name must be 'adam' or 'adamw'."
        )

    number_of_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        "\nTransformer generative model"
        f"\n  loss kind       : {loss_kind_normalized}"
        f"\n  optimizer       : {optimizer_name_normalized}"
        f"\n  d_model         : {d_model}"
        f"\n  layers          : {n_layers}"
        f"\n  heads           : {n_heads}"
        f"\n  d_ff            : {d_ff or 4 * d_model}"
        f"\n  parameters      : {number_of_parameters:,}"
        f"\n  device          : {dev}",
        flush=True,
    )

    # ============================================================
    # Existing transition-level weighted NLL
    # ============================================================
    if loss_kind_normalized == "weighted_nll":
        number_of_examples = len(
            examples
        )

        print(
            f"  transition rows : {number_of_examples:,}"
            f"\n  oracle NLL      : {oracle:.8f}",
            flush=True,
        )

        for epoch in range(
            1,
            epochs + 1,
        ):
            permutation = torch.randperm(
                number_of_examples
            ).tolist()

            total_loss_mass = 0.0
            total_mass = 0.0

            model.train()

            for start in range(
                0,
                number_of_examples,
                batch_size,
            ):
                indices = permutation[
                    start:start + batch_size
                ]

                batch = [
                    examples[index]
                    for index in indices
                ]

                X, L, T, W = collate_batch(
                    batch,
                    pad_token=PAD,
                    device=dev,
                )

                opt.zero_grad(
                    set_to_none=True
                )

                logits = model(
                    X,
                    L,
                )

                loss_vector = soft_ce(
                    logits,
                    T,
                )

                loss = (
                    W * loss_vector
                ).sum() / (
                    W.sum() + 1e-12
                )

                loss.backward()

                if (
                    grad_clip is not None
                    and grad_clip > 0.0
                ):
                    nn.utils.clip_grad_norm_(
                        model.parameters(),
                        grad_clip,
                    )

                opt.step()

                total_loss_mass += float(
                    (
                        W * loss_vector
                    ).sum().detach().cpu()
                )

                total_mass += float(
                    W.sum().detach().cpu()
                )

            if (
                epoch == 1
                or (
                    print_every
                    and epoch % print_every == 0
                )
            ):
                nll = (
                    total_loss_mass
                    / max(
                        total_mass,
                        1e-12,
                    )
                )

                print(
                    f"epoch {epoch:4d}"
                    f"  weighted_NLL={nll:.8f}"
                    f"  ppl={math.exp(nll):.4f}"
                    f"  gap_to_oracle={nll - oracle:+.6f}",
                    flush=True,
                )

    # ============================================================
    # Sequence-level probability relative MSE
    # ============================================================
    else:
        sequence_rows = (
            build_sequence_relative_mse_rows(
                data_by_len=data_by_len,
                max_len=max_len,
            )
        )

        number_of_sequences = len(
            sequence_rows
        )

        print(
            f"  sequence rows   : {number_of_sequences:,}"
            f"\n  relative floor  : {relative_floor:.3e}"
            f"\n  oracle rel-MSE  : 0.0",
            flush=True,
        )

        for epoch in range(
            1,
            epochs + 1,
        ):
            permutation = torch.randperm(
                number_of_sequences
            ).tolist()

            # Because the fixed global row weights sum to one, this
            # accumulates the weighted objective over the epoch.
            total_relative_mse = 0.0

            model.train()

            for start in range(
                0,
                number_of_sequences,
                batch_size,
            ):
                indices = permutation[
                    start:start + batch_size
                ]

                batch = [
                    sequence_rows[index]
                    for index in indices
                ]

                (
                    X,
                    prefix_lengths,
                    transition_prefix_indices,
                    transition_symbols,
                    transition_owners,
                    empirical_probabilities,
                    objective_weights,
                ) = collate_sequence_probability_batch(
                    batch=batch,
                    BOS=BOS,
                    PAD=PAD,
                    device=dev,
                )

                opt.zero_grad(
                    set_to_none=True
                )

                (
                    model_probabilities,
                    _model_log_probabilities,
                ) = transformer_sequence_probabilities(
                    model=model,
                    X=X,
                    prefix_lengths=prefix_lengths,
                    transition_prefix_indices=(
                        transition_prefix_indices
                    ),
                    transition_symbols=(
                        transition_symbols
                    ),
                    transition_owners=(
                        transition_owners
                    ),
                    batch_size=len(batch),
                )

                denominator = torch.maximum(
                    empirical_probabilities,
                    torch.full_like(
                        empirical_probabilities,
                        relative_floor,
                    ),
                ).clamp_min(1e-12)

                per_sequence_loss = (
                    (
                        model_probabilities
                        - empirical_probabilities
                    )
                    / denominator
                ) ** 2

                # The global row weights sum to one. With uniform
                # minibatch sampling, N/B produces an unbiased estimate
                # of the complete weighted sum.
                batch_scaling = (
                    number_of_sequences
                    / len(batch)
                )

                loss = (
                    batch_scaling
                    * torch.sum(
                        objective_weights
                        * per_sequence_loss
                    )
                )

                loss.backward()

                if (
                    grad_clip is not None
                    and grad_clip > 0.0
                ):
                    nn.utils.clip_grad_norm_(
                        model.parameters(),
                        grad_clip,
                    )

                opt.step()

                # Do not include N/B here: every row appears once during
                # the epoch, so these contributions already sum to the
                # global weighted objective, evaluated along the training
                # trajectory.
                total_relative_mse += float(
                    torch.sum(
                        objective_weights
                        * per_sequence_loss.detach()
                    ).cpu()
                )

            if (
                epoch == 1
                or (
                    print_every
                    and epoch % print_every == 0
                )
            ):
                print(
                    f"epoch {epoch:4d}"
                    f"  weighted_relative_MSE="
                    f"{total_relative_mse:.8e}",
                    flush=True,
                )

    return TrainedTransformerProcess(
        model=model,
        k=k,
        BOS=BOS,
        PAD=PAD,
        max_len=max_len,
        device=dev,
    )


#------------------------------------------------------------------------------
#---New Loss Function Support
'''
from sequence_language_losses import (
    make_language_loss_weights,
    sequence_language_loss,
)
'''

# spport for
# loss_kind="relative_mse"
# loss_kind="nll_seq"
# loss_kind="log_ratio_mse"
# ---------------------------
# Dataset
# ---------------------------
PAD = -1  # must be outside symbol range {0,...,m-1}

class SeqDataset(Dataset):
    def __init__(self, sequences, emp_probs):
        self.sequences = sequences              # list[list[int]] lengths 1..7
        self.emp_probs = [float(x) for x in emp_probs]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.emp_probs[idx]

def collate_pad(batch):
    seqs, probs = zip(*batch)
    lens = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    T = int(lens.max())

    seq_pad = torch.full((len(seqs), T), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        seq_pad[i, :len(s)] = torch.tensor(s, dtype=torch.long)

    probs = torch.tensor(probs, dtype=torch.float32)
    return seq_pad, lens, probs

def sequence_prob_batch(self, seq_pad):
    """
    seq_pad: LongTensor [B, T] with symbols in {0..m-1} or PAD=-1
    returns: FloatTensor [B]
    """
    device = seq_pad.device
    B, T = seq_pad.shape
    d = self.d

    K = self.kraus_operators()       # [m, d, d]
    rho0 = self._make_rho0(device)   # [d, d]
    rho = rho0.unsqueeze(0).expand(B, d, d).clone()  # [B,d,d]

    for t in range(T):
        sym = seq_pad[:, t]                 # [B]
        active = (sym != PAD)               # [B]
        if not torch.any(active):
            break

        sym_a = sym[active]                 # [B_active]
        rho_a = rho[active]                 # [B_active,d,d]

        Kt = K.index_select(0, sym_a)       # [B_active,d,d]
        rho_a = torch.bmm(torch.bmm(Kt, rho_a), Kt.conj().transpose(1, 2))

        rho[active] = rho_a

    prob = torch.real(torch.diagonal(rho, dim1=-2, dim2=-1).sum(-1))
    return torch.clamp(prob, min=0.0)

#-----------------------------------------------------------------------------
def make_probability_loader(
    sequences,
    emp_probs,
    max_len,
    batch_size=2048,
    length_mixture="uniform",
    alpha=0.95,
    num_workers=0,
    device="cpu",
    seed=None,
):
    """
    Sample sequence examples WITH REPLACEMENT.

    Sampling probabilities:

        P_sample(s) = pi[L] * p_emp(s) / M[L]

    where
        L     = sequence length
        M[L]  = retained empirical probability mass at length L
        pi[L] = requested length mixture

    Existing SeqDataset and collate_pad are unchanged.

    Returns
    -------
    dataloader
    """

    p = np.asarray(emp_probs, dtype=np.float64)

    lengths = np.asarray(
        [len(s) for s in sequences],
        dtype=np.int64,
    )

    if len(p) != len(lengths) or len(p) == 0:
        raise ValueError("Invalid sequences or emp_probs.")

    if not np.all(np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("Empirical probabilities must be positive.")

    if np.any(lengths < 1) or np.any(lengths > max_len):
        raise ValueError("Invalid sequence lengths.")

    # ---------------------------------------------------------
    # Empirical probability mass at each sequence length.
    # ---------------------------------------------------------
    mass = np.bincount(
        lengths,
        weights=p,
        minlength=max_len + 1,
    )

    present_lengths = np.unique(lengths)
    K = len(present_lengths)

    # ---------------------------------------------------------
    # Define the length mixture pi[L].
    # ---------------------------------------------------------
    if length_mixture == "uniform":

        pi = np.ones(K, dtype=np.float64) / K

    elif length_mixture == "geometric":

        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive.")

        log_pi = (
            present_lengths.astype(np.float64) - 1.0
        ) * np.log(alpha)

        pi = np.exp(log_pi - log_pi.max())
        pi /= pi.sum()

    elif length_mixture == "none":

        # Sample from the pooled retained empirical masses,
        # without imposing a separate length mixture.
        pi = mass[present_lengths] / mass[present_lengths].sum()

    else:
        raise ValueError("Unknown length_mixture.")

    pi_by_length = np.zeros(
        max_len + 1,
        dtype=np.float64,
    )

    pi_by_length[present_lengths] = pi

    # ---------------------------------------------------------
    # Probability of sampling each individual sequence.
    # ---------------------------------------------------------
    sample_probs = (
        pi_by_length[lengths]
        * p
        / mass[lengths]
    )

    sample_probs /= sample_probs.sum()

    # ---------------------------------------------------------
    # Sample WITH replacement.
    #
    # num_samples controls the number of draws per epoch,
    # not the number of distinct examples visited.
    # ---------------------------------------------------------
    generator = None

    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(
            sample_probs,
            dtype=torch.double,
        ),
        num_samples=len(sequences),
        replacement=True,
        generator=generator,
    )

    # Existing dataset and collator.
    ds = SeqDataset(sequences, emp_probs)

    dataloader = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,               # Important: sampler replaces shuffle.
        num_workers=num_workers,
        collate_fn=collate_pad,
        pin_memory=(str(device).startswith("cuda")),
        drop_last=False,
    )

    print("Sampling distribution:")

    for L in present_lengths:
        print(
            f"  L={L}: "
            f"mass={mass[L]:.6f}, "
            f"sampling weight={pi_by_length[L]:.6f}, "
            f"expected/batch="
            f"{batch_size*pi_by_length[L]:.1f}"
        )

    return dataloader

#-----------------------------------------------------------------------------
def make_optimizer(optimizer_name, params, lr, weight_decay=0.0):
    name = optimizer_name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    raise ValueError(f"Unknown optimizer: {optimizer_name}")
#-----------------------------------------------------------------------------
LossKind = Literal["mse_prob", "nll_seq"]

def compute_loss_from_seq_probs(
    p_emp: torch.Tensor,          # (B,) empirical weights/probabilities
    p_mdl: torch.Tensor,          # (B,) model sequence probabilities
    loss_kind: LossKind = "nll_seq",
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Returns a scalar loss.

    - mse_prob:  mean( p_emp * (p_emp - p_mdl)^2 )
    - nll_seq:   weighted mean( -log p_mdl ) using weights p_emp
                (this matches the "distributional" NLL objective)
    """
    p_emp = p_emp.float()
    p_mdl = p_mdl.float()

    if loss_kind == "mse_prob":
        return torch.mean(p_emp * (p_emp - p_mdl) ** 2)

    if loss_kind == "nll_seq":
        # weights define the target distribution over the sampled sequences
        w = torch.clamp(p_emp, min=0.0)
        wsum = w.sum().clamp_min(eps)
        p_mdl = torch.clamp(p_mdl, min=eps)
        return (w * (-torch.log(p_mdl))).sum() / wsum

    raise ValueError(f"Unknown loss_kind: {loss_kind}")
#-----------------------------------------------------------------------------
def apply_length_mixture_weights(
    p_emp: torch.Tensor,      # (B,) per-length probs
    lens: torch.Tensor,       # (B,) lengths
    max_len: int,
    mixture: Literal["uniform", "geometric", "none"] = "uniform",
    alpha: float = 0.95,      # for geometric
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Returns reweighted p_emp suitable for pooled centering / NLL:
      p = pi_len * p_len(s), where sum_len pi_len = 1.

    - uniform:  pi_len = 1/max_len over lengths 1..max_len
    - geometric: pi_len ∝ alpha^len
    - none: returns p_emp unchanged
    """
    if mixture == "none":
        return p_emp

    lens = lens.long().clamp(min=1, max=max_len)
    device = p_emp.device

    if mixture == "uniform":
        pi = torch.full((max_len + 1,), 1.0 / max_len, device=device)  # pi[0] unused

    elif mixture == "geometric":
        w = torch.tensor([0.0] + [alpha ** l for l in range(1, max_len + 1)], device=device)
        pi = w / (w.sum().clamp_min(eps))

    else:
        raise ValueError("mixture must be 'uniform', 'geometric', or 'none'.")

    return p_emp * pi[lens]


#-----------------------------------------------------------------------------
def train(
    sequences, emp_probs, max_len,
    m: int, n_qubits: int,
    batch_size=4*512,
    lr=1e-3,
    epochs=50,
    learn_rho0=True,
    model=None,
    num_workers=0,
    device="cuda" if torch.cuda.is_available() else "cpu",
    optimizer_name="adam",
    loss_kind: str = "nll_seq",
    length_mixture: Literal[
        "uniform", "geometric", "none"
    ] = "uniform",
    alpha: float = 0.95,
):
    """
    Train sequence probabilities using the existing model/data interfaces.

    Required existing definitions:
        KrausInstrument
        SeqDataset
        collate_pad
        make_optimizer

    emp_probs:
        Original SAME-LENGTH empirical probabilities:
            p_emp[i] = P(sequence_i | length_i)

        Do not supply probabilities already multiplied by a length prior.

    loss_kind:
        "relative_mse":
            Fixed-weight relative squared probability error.

        "nll_seq":
            Fixed-weight sequence negative log likelihood.

        "mse_prob":
            Original legacy expression:
                mean(p_emp * (p_emp - p_mdl)**2)
            Kept for comparison. length_mixture is not applied to it.

    length_mixture:
        "uniform":
            Equal total objective weight per PRESENT sequence length.

        "geometric":
            Total length weight proportional to alpha**(L-1).
            alpha < 1 favors shorter lengths.
            alpha > 1 favors longer lengths.

        "none":
            Row weights proportional to p_emp over the whole table.

    Returns:
        model

    Also attaches:
        model.sequence_language_history
        model.sequence_language_weight_info

    Each call creates a new optimizer, including weights-only restarts.
    """

    # ------------------------------------------------------------
    # 1. Validate inputs.
    # ------------------------------------------------------------
    for name, value in (
        ("max_len", max_len),
        ("batch_size", batch_size),
        ("m", m),
        ("n_qubits", n_qubits),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer.")

    for name, value in (
        ("epochs", epochs),
        ("num_workers", num_workers),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < 0
        ):
            raise ValueError(
                f"{name} must be a nonnegative integer."
            )

    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive.")

    if loss_kind not in {
        "relative_mse",
        "nll_seq",
        "mse_prob",
    }:
        raise ValueError(
            "loss_kind must be relative_mse, nll_seq, or mse_prob."
        )

    if length_mixture not in {
        "uniform",
        "geometric",
        "none",
    }:
        raise ValueError("Unknown length_mixture.")

    device = torch.device(device)

    N = len(sequences)
    p_all = np.asarray(emp_probs, dtype=np.float64)

    if N == 0 or p_all.shape != (N,):
        raise ValueError(
            "Provide nonempty sequences and aligned emp_probs [N]."
        )

    if (
        not np.isfinite(p_all).all()
        or np.any(p_all <= 0)
        or np.any(p_all > 1)
    ):
        raise ValueError(
            "Observed-sequence probabilities must lie in (0, 1]."
        )

    lengths = np.asarray(
        [len(s) for s in sequences],
        dtype=np.int64,
    )

    if np.any(lengths < 1) or np.any(lengths > max_len):
        raise ValueError(
            "Sequence lengths must lie between 1 and max_len."
        )

    # ------------------------------------------------------------
    # 2. Compute fixed length-normalization factors ONCE.
    #
    # mass[L] = sum of empirical probabilities of supplied
    #           sequences having length L.
    # ------------------------------------------------------------
    mass = np.bincount(
        lengths,
        weights=p_all,
        minlength=max_len + 1,
    )

    counts = np.bincount(
        lengths,
        minlength=max_len + 1,
    )

    present = np.flatnonzero(counts)
    mass_present = mass[present]

    if length_mixture == "uniform":
        pi = (
            np.ones(len(present), dtype=np.float64)
            / len(present)
        )

    elif length_mixture == "geometric":
        a = float(alpha)

        if not np.isfinite(a) or a <= 0:
            raise ValueError(
                "geometric weighting requires finite alpha > 0."
            )

        # Stable calculation of pi[L] proportional to alpha**(L-1).
        log_pi = (
            present.astype(np.float64) - 1.0
        ) * np.log(a)

        pi = np.exp(log_pi - log_pi.max())
        pi /= pi.sum()

    else:  # "none"
        pi = mass_present / mass_present.sum()

    # Each batch row gets:
    #     weight = p_emp * coefficients[length]
    #
    # coefficients never depend on the current minibatch.
    coefficients = np.zeros(
        max_len + 1,
        dtype=np.float64,
    )

    coefficients[present] = pi / mass_present

    coeff = torch.as_tensor(
        coefficients,
        dtype=torch.float64,
        device=device,
    )

    bad_mass = [
        int(L)
        for L in present
        if not np.isclose(
            mass[L],
            1.0,
            atol=1e-5,
            rtol=1e-5,
        )
    ]

    if bad_mass:
        warnings.warn(
            f"Empirical mass differs from 1 at lengths {bad_mass}. "
            "Check filtering or use of global instead of same-length "
            "probabilities. Targets are NOT renormalized. "
            "NLL on retained rows fits the retention-conditioned "
            "target distribution.",
            RuntimeWarning,
            stacklevel=2,
        )

    # ------------------------------------------------------------
    # 3. Reuse your dataset and collator unchanged.
    # ------------------------------------------------------------


    dataloader = make_probability_loader(
        sequences=sequences,
        emp_probs=emp_probs,
        max_len=max_len,
        batch_size=batch_size,
        length_mixture=length_mixture,
        alpha=alpha,
        num_workers=0,
        device=device,
    )


    # ------------------------------------------------------------
    # 4. Model and optimizer.
    # ------------------------------------------------------------
    if model is None:
        model = KrausInstrument(
            m=m,
            d=2 ** n_qubits,
            learn_rho0=learn_rho0,
        )

    # Move before constructing the optimizer.
    model = model.to(device)

    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    if not trainable_params:
        raise ValueError("The model has no trainable parameters.")

    opt = make_optimizer(
        optimizer_name,
        trainable_params,
        lr,
        weight_decay=1e-4,
    )

    # Diagnostics only: return value remains just model.
    model.sequence_language_history = []

    model.sequence_language_weight_info = {
        int(L): {
            "n_sequences": int(counts[L]),
            "empirical_mass": float(mass[L]),
            "length_weight": float(pi[j]),
        }
        for j, L in enumerate(present)
    }

    if loss_kind == "mse_prob":
        print(
            "Legacy mse_prob loss: length_mixture is not applied."
        )
    else:
        print(
            f"Loss={loss_kind}; "
            f"length_mixture={length_mixture}"
        )

        for L, info in model.sequence_language_weight_info.items():
            print(
                f"  L={L}: "
                f"rows={info['n_sequences']:,}, "
                f"empirical mass={info['empirical_mass']:.6g}, "
                f"objective weight={info['length_weight']:.6f}"
            )

    # ------------------------------------------------------------
    # 5. Training loop.
    # ------------------------------------------------------------
    for ep in range(1, epochs + 1):
        model.train()

        total = 0.0
        n_seen = 0

        for seq_pad, lens, p_emp in dataloader:

            seq_pad = seq_pad.to(
                device, non_blocking=True
            )

            lens = lens.to(
                device=device,
                dtype=torch.long,
                non_blocking=True,
            )

            p_emp = p_emp.to(
                device=device,
                dtype=torch.float64,
                non_blocking=True,
            ).detach()

            B = seq_pad.size(0)

            # ----------------------------------------------------
            # Validate batch.
            # ----------------------------------------------------
            if p_emp.shape != (B,) or lens.shape != (B,):
                raise ValueError(
                    "collate_pad must return p_emp [B] and lens [B]."
                )

            if (
                torch.any(lens < 1)
                or torch.any(lens > max_len)
            ):
                raise ValueError("Invalid sequence lengths.")

            if (
                not torch.isfinite(p_emp).all()
                or torch.any(p_emp <= 0)
                or torch.any(p_emp > 1)
            ):
                raise ValueError("Invalid empirical probabilities.")

            # ----------------------------------------------------
            # Model probabilities: ONE forward pass.
            # ----------------------------------------------------
            opt.zero_grad(set_to_none=True)

            p_mdl = model.sequence_prob_batch(seq_pad)

            if (
                not torch.is_tensor(p_mdl)
                or p_mdl.shape != (B,)
                or not p_mdl.is_floating_point()
            ):
                raise ValueError(
                    "sequence_prob_batch must return "
                    "real probabilities [B]."
                )

            q = p_mdl.to(dtype=torch.float64)

            if (
                not torch.isfinite(q).all()
                or torch.any(q < 0)
                or torch.any(q > 1.0 + 1e-5)
            ):
                raise FloatingPointError(
                    "Model returned invalid sequence probabilities."
                )

            # ----------------------------------------------------
            # Loss for probability-weighted sampling WITH replacement.
            #
            # No additional probability or length weights.
            # ----------------------------------------------------
            if loss_kind == "relative_mse":

                relative_error = (q - p_emp) / p_emp
                loss = relative_error.square().mean()

            elif loss_kind == "nll_seq":

                if torch.any(q <= 0):
                    raise FloatingPointError(
                        "Nonpositive model probability in NLL."
                    )

                loss = -q.log().mean()

            else:
                raise ValueError(
                    "Use relative_mse or nll_seq with this sampler."
                )

            # ----------------------------------------------------
            # Backpropagation.
            # ----------------------------------------------------
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite loss at epoch {ep}."
                )

            if not loss.requires_grad:
                raise RuntimeError(
                    "Loss is detached; check model gradients."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                trainable_params,
                1.0,
                error_if_nonfinite=True,
            )

            opt.step()

            # ----------------------------------------------------
            # Epoch statistics.
            # ----------------------------------------------------
            total += float(loss.detach().cpu()) * B
            n_seen += B

        avg_loss = total / max(n_seen, 1)

        model.sequence_language_history.append({
            "epoch": ep,
            "online_loss": avg_loss,
        })

        if ep == 1 or ep % 100 == 0 or ep == epochs:
            print(
                f"epoch {ep:3d} | "
                f"{loss_kind} {avg_loss:.6e}"
            )

    return model
#-----------------------------------------------------------------------------
def save_model_weights(path, model, meta=None):
    payload = {
        "model_state": model.state_dict(),
        "meta": meta or {},
    }
    torch.save(payload, path)
#------------------------------------------------------------------------------

def predict_probs(model, sequences, batch_size=2048, device=None):
    """
    sequences: list[list[int]] (ragged lengths allowed)
    returns: list[float] probabilities in the same order
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    probs_out = []

    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i:i+batch_size]
            B = len(batch)
            T = max(len(s) for s in batch)

            seq_pad = torch.full((B, T), PAD, dtype=torch.long, device=device)
            for j, s in enumerate(batch):
                seq_pad[j, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)

            p = model.sequence_prob_batch(seq_pad)  # FloatTensor [B]
            probs_out.extend(p.detach().cpu().tolist())

    return probs_out


#------------------------------------------------------------------------------
#torch.set_num_threads(4)          # physical cores
#torch.set_num_interop_threads(1)  # usually best on CPU

#-----------------------------------------------------------------------------

fPath = '.\\data\\sequence_distributions\\'
fPath_8 = 'C:\\Vanio\\Projects\\Market Data Preparation\\Data\\Distributions\\Sequences\\'
fPath_11 = 'C:\\V\\Projects\\Market Data Preparation\\Data\\Distributions\\Sequences\\'
fPath_15 = 'C:\\Projects\\Market Data Preparation\\Data\\Distributions\\Sequences\\'
fPath_14 = 'C:\\Vanio\\Market Data Preparation\\Data\\Distributions\\Sequences\\'

fPath = fPath_15

mPath = '.\\models\\Kraus Models\\'

dates = ['20250303','20250304', '20250305', '20250306', '20250307',
         '20250310','20250311', '20250312', '20250313', '20250314',
         '20250317','20250318', '20250319', '20250320', '20250321',
         '20250324','20250325', '20250326', '20250327', '20250328',
         '20250331','20250401', '20250402' ]

dates_march = ['20250303','20250304','20250305','20250306','20250307','20250310','20250311','20250312','20250313','20250314',
               '20250317','20250318','20250319','20250320','20250321','20250324','20250325','20250326','20250327','20250328','20250331']


features     = ['log_mid',"tvi_n", 'sigma_W', 'vpin','ofi_L1_norm_n','ofi_L3_norm_n','ofi_L10_norm_n', 'log_spread','imbalance']
features     = ['log_mid','micro_price', 'vpin', 'ofi_L3_norm_n']
features     = ['log_mid', 'ofi_L3_norm_n', 'vpin','sigma_W']

features     = ['log_mid','sigma_W']

 

predictors = ['micro_price', 'log_mid_ret', 'ofi_L5_norm_n']
predictors_name = "mcr_logret_ofi_L5"

predicted = ['ca_5', 'ca_10', 'ca_20', 'ca_50' ]
clist = ['ca_5', 'ca_10', 'ca_20', 'ca_50']
horizons = [5, 10, 20, 50]
nclasses = ["adapt", "cent"]


variate = 'multivariate' # 'univariate', 'bivariate'


asset = 'AAPL'
asset = 'NVDA'

dates_march=['202503']

            # resampling 
#frequency = 1 #sec
#req_units = 'sec'


frequencies = {
    "event":  [20, 100, 200],
    "volume": [200, 500, 700],
}


# Then for 

feed  = 'MBP'

sampling = 'event'
frequency = 100 # 20, 200 

sampling = 'volume'
frequency = 700 # 500, 700 



#horizon   = 5
nclass    = 'cent'
encsym      =  4     # symbols used for encoding of one variable
max_seq_len =  6     # max sequence length to be used for training 

loss_fncts=["relative_mse", "wcxe"]

n_symbols = encsym   # observable symbols per sequence
n_sequences = len(predictors)           # number of sequences  
min_seq_prob = 1e-05                    # threshold for rare events
m = n_symbols**n_sequences              # number of observable symbols  


# Experiments design   
configs = [
        dict(
            name="T64",
            d_model=64,
            n_layers=2,
            n_heads=1,
            d_ff=256,
        ),
        dict(
            name="T128",
            d_model=128,
            n_layers=2,
            n_heads=2,
            d_ff=512,
        ),
        dict(
            name="T256",
            d_model=256,
            n_layers=2,
            n_heads=4,
            d_ff=1024,
        ),
        dict(
            name="T512",
            d_model=512,
            n_layers=2,
            n_heads=8,
            d_ff=2048,
        ),
        dict(
            name="T768",
            d_model=768,
            n_layers=2,
            n_heads=12,
            d_ff=3072,
        ),
]

configs = [
        dict(
            name="T256_3_4",
            d_model=256,
            n_layers=3,
            n_heads=4,
            d_ff=1024,
        ),
        
        dict(
            name="T256_4_4",
            d_model=256,
            n_layers=4,
            n_heads=4,
            d_ff=1024,
        ),
        
        dict(
            name="T512_3_8",
            d_model=512,
            n_layers=3,
            n_heads=8,
            d_ff=2048,
        ),
        
        dict(
            name="T512_4_8",
            d_model=512,
            n_layers=4,
            n_heads=8,
            d_ff=2048,
        ),
        
]

configs = [
        dict(
            name="T64_2_1_wcxe",
            d_model=64,
            n_layers=2,
            n_heads=1,
            d_ff=256,
            loss = 'wcxe',
        ),
        dict(
            name="T128_2_2_wcxe",
            d_model=128,
            n_layers=2,
            n_heads=2,
            d_ff=512,
            loss = 'wcxe',
        ),
        dict(
            name="T256_3_4_wcxe",
            d_model=256,
            n_layers=3,
            n_heads=4,
            d_ff=1024,
            loss = 'wcxe',
        ),
        dict(
            name="T256_4_4_wcxe",
            d_model=256,
            n_layers=4,
            n_heads=4,
            d_ff=1024,
            loss = 'wcxe',
        ),            
        dict(
            name="T512_3_4_wcxe",
            d_model=512,
            n_layers=3,
            n_heads=4,
            d_ff=2048,
            loss = 'wcxe',
        ),
        
        dict(
            name="T512_4_4_wcxe",
            d_model=512,
            n_layers=4,
            n_heads=4,
            d_ff=2048,
            loss = 'wcxe',
        ),
        
        dict(
            name="T512_4_8_wcxe",
            d_model=512,
            n_layers=4,
            n_heads=8,
            d_ff=2048,
            loss = 'wcxe',
        ),
        
        dict(
            name="T512_8_8_wcxe",
            d_model=512,
            n_layers=8,
            n_heads=8,
            d_ff=2048,
            loss = 'wcxe',
        ),
        
]    

configs = [
        dict(
            name="T512_2_2_wcxe",
            d_model=512,
            n_layers=2,
            n_heads=2,
            d_ff=256,
            loss = 'wcxe',
        ),
        dict(
            name="T512_4_2_wcxe",
            d_model=512,
            n_layers=4,
            n_heads=2,
            d_ff=256,
            loss = 'wcxe',
        ),
        dict(
            name="T512_4_4_wcxe",
            d_model=512,
            n_layers=4,
            n_heads=4,
            d_ff=256,
            loss = 'wcxe',
        ),
        dict(
            name="T512_4_8_wcxe",
            d_model=512,
            n_layers=4,
            n_heads=8,
            d_ff=256,
            loss = 'wcxe',
        )
        ,
        dict(
            name="T512_8_8_wcxe",
            d_model=512,
            n_layers=8,
            n_heads=8,
            d_ff=256,
            loss = 'wcxe',
        )
]

for asset in ['AAPL', 'INTC', 'NVDA']:
    for sampling in  ['event' ,'volume']:
        for frequency in frequencies[sampling]:
            
            date = dates_march[0]
            loss = loss_fncts[1]
            
            print(asset,'Predictors',predictors,date,  sampling, frequency, loss )
            print(50*'=')
            # Training data file
            distr_file_name = (
                f"MNT-SEQ-DSTR-{asset}-{feed}-{sampling}-{frequency}-{predictors_name}-"
                f"h{horizons[0]}-{horizons[-1]}-nc-{nclass}-sms-{encsym}-{date[0:6]}"
            )
    
    
            infname = fPath+distr_file_name 
            
            distrs_samples =  pickle.load(open( infname, "rb") ) 
            sequences_all = distrs_samples[1]
            emp_probs_all = [p[1]  for p in distrs_samples[0]]
            print('Training examples', distr_file_name)
            
            # One row per distinct observed sequence.
            lengths_all = np.asarray(
                [len(s) for s in sequences_all],
                dtype=np.int64,
            )
    
            # IMPORTANT:
            # These are the empirical sequence probabilities at their own lengths,
            # not class probabilities and not p(L)*p(sequence | L).
            p_emp_all = np.asarray(
                emp_probs_all,
                dtype=np.float64,
            )    
            
            sequences  = []
            emp_probs  = []
            seq_eprbs  = []   
            for i in range(len(sequences_all)):
                if len(sequences_all[i])<=max_seq_len and emp_probs_all[i] > min_seq_prob :
                    sequences.append(sequences_all[i])                    # target[1]
                    emp_probs.append(emp_probs_all[i])
                    seq_eprbs.append([sequences_all[i],emp_probs_all[i]]) # target[0/
                
            print('Number of examples ', len(sequences))
            
            
            
            k = m              # number of observable symbols  
            maxlen = max_seq_len
            data = flat_int_lists_to_by_len(seq_eprbs, k=k, max_len=maxlen, renorm_each_len=True)
    
    

    
            for cnf in configs:
                name = cnf['name']
                d_model = cnf['d_model']
                n_layers = cnf['n_layers']
                n_heads = cnf['n_heads']
                d_ff = cnf['d_ff']
                loss = cnf['loss']
                dropout=0.1
                
                    
            #------------------------------------------------------------------------------
            # End of Training Data Preparation
            #------------------------------------------------------------------------------    
                # Model file
                 
                
                save_file_name = 'TRN-MOD-'+asset+"-"+predictors_name+"-"+feed+'-'+sampling+'-'+str(frequency)+'-'
                save_file_name = save_file_name+'-sms-'+str(encsym)+'-'+ name+'-q_'+date
                model_file_name = "WGHTS_"+save_file_name+'.pt'
            
                print('Models to',save_file_name)
            
            #------------------------------------------------------------------------------
            # Support for balanced Loss function
            #------------------------------------------------------------------------------
                loss_kind="weighted_nll"
                loss_kind="relative_mse"
                
                modelM = None
                
                epochs=1000
                num_workers=0
                gpu_id = '0'
                
                if loss=='wcxe':
                    trained_proc = train_transformer_process_old(
                        data_by_len=data,
                        k=m,                    # number of observable symbols
                        max_len=max_seq_len,
                        delta=1e-4,
                        d_model=d_model,
                        n_layers=n_layers,
                        n_heads=n_heads,
                        d_ff=d_ff,
                        dropout=dropout,
                        epochs=epochs,
                        batch_size=512,
                         
                        # optimizer_name="adam", loss_kind="relative_mse",
                    )
                else:
                    trained_proc = train_transformer_process(
                        data_by_len=data,
                        k=m,
                        max_len=max_seq_len,
                        delta=1e-4,
                    
                        d_model=d_model,
                        n_layers=n_layers,
                        n_heads=n_heads,
                        d_ff=d_ff,
                        dropout=dropout,
                    
                        epochs=500,
                        batch_size=512,
                    
                        optimizer_name="adam",
                        loss_kind="relative_mse",
                    
                        # Use the same setting as the quantum objective initially.
                        relative_floor=0.0,
                    
                        device=(
                            f"cuda:{gpu_id}"
                            if torch.cuda.is_available()
                            else "cpu"
                        ),
                    )
            
                n_params = count_params(trained_proc.model)
                print(f"[model] d_model={d_model} layers={n_layers} heads={n_heads} d_ff={d_ff or 4*d_model} "
                      f"dropout={dropout}  params={n_params:,}")
                # print(f"[sanity] oracle weighted_NLL={oracle:.8f}  (perplexity={math.exp(oracle):.4f})")
                # Rep(seq, gen_model) 
                
                
                # emp_probs  = []
                # seq_eprbs  = []
                
                
                model_distribution=[]
                divergence = 0.0
                for i in range(len(sequences)):
                    sequence    = sequences[i]
                    target_probability   = emp_probs[i]
                    seq = [int(c) for c in sequence]
                    model_probability = np.exp(trained_proc.logprob_fixed_length(seq, eps_mix=1e-6))
                    model_distribution = model_distribution+[model_probability]
                    divergence = divergence+(model_probability-target_probability)**2    
            
                plot = True
                if plot:
                    plotDistributions(emp_probs[:600],model_distribution[:600], sequences[:600],
                                      name+' Cost='+str(divergence), 'Target', 'Model', c1 = 'blue', c2='red' )
                
                
               
                pickle.dump( [trained_proc], open( save_file_name, "wb") )
