"""Optional laboratory input adapter. No corpus imports or decoder ABI changes."""

from __future__ import annotations

import hashlib

import torch
from torch import nn

from ...kbcir.sequence_interfaces import FrozenTokenCodeSpec
from .contracts import canonical_json, require_sha256

COLUMNS = ("gc", "script", "block", "idna", "identifier")


class FeatureEmbedding(nn.Module):
    """Attach the current token's categorical embeddings and frozen primary bits.

    Missing rows (control IDs, partial UTF-8 and byte fallbacks) contribute
    exactly zero. The token embedding itself is preserved. Rebuild the lookup
    tensors from the verified input on restore and check their content pin.
    """

    def __init__(self, width, rows, generation, tokenizer, *, tokenizer_generation):
        super().__init__()
        self.generation = require_sha256(generation, "feature generation")
        self.tokenizer = require_sha256(tokenizer, "tokenizer")
        if generation != tokenizer_generation or not rows:
            raise ValueError("feature generation differs from tokenizer")
        spec = FrozenTokenCodeSpec(65536, 16, width)
        dictionaries = []
        for column in COLUMNS:
            values = sorted({row[column] for row in rows if row is not None})
            if not values or not all(isinstance(s, str) and s for s in values):
                raise ValueError("invalid feature column")
            dictionaries.append({s: i + 1 for i, s in enumerate(values)})
        self.tables = nn.ModuleList(
            nn.Embedding(len(values) + 1, width, padding_idx=0) for values in dictionaries
        )
        categories, primary = [], []
        for row in rows:
            if row is None:
                categories.append([0] * len(COLUMNS))
                primary.append([0] * width)
            else:
                categories.append([d[row[k]] for d, k in zip(dictionaries, COLUMNS, strict=True)])
                primary.append([int(bit) for bit in spec.code(row["uca"])])
        self.register_buffer(
            "categories", torch.tensor(categories, dtype=torch.long), persistent=False
        )
        self.register_buffer("primary", torch.tensor(primary, dtype=torch.int8), persistent=False)
        contract = canonical_json([generation, tokenizer, spec.digest, COLUMNS, rows])
        pin = hashlib.sha256(contract.encode()).digest()
        self.register_buffer("content_pin", torch.tensor(list(pin), dtype=torch.uint8))
        self.register_load_state_dict_pre_hook(self._check_pin)

    @staticmethod
    def _check_pin(module, state, prefix, *args):
        saved = state.get(prefix + "content_pin")
        if (
            not isinstance(saved, torch.Tensor)
            or saved.dtype != torch.uint8
            or not torch.equal(saved.cpu(), module.content_pin.cpu())
        ):
            raise ValueError("feature checkpoint belongs to a different table or tokenizer")

    def forward(self, token_ids, embeddings, *, generation, tokenizer):
        if generation != self.generation or tokenizer != self.tokenizer:
            raise ValueError("unbound feature input")
        if (
            token_ids.dtype != torch.long
            or not embeddings.is_floating_point()
            or embeddings.shape != (*token_ids.shape, self.primary.shape[1])
            or torch.any(token_ids < 0)
            or torch.any(token_ids >= len(self.primary))
        ):
            raise ValueError("invalid token or embedding shape")
        ids = self.categories[token_ids]
        extra = self.primary[token_ids].to(embeddings.dtype)
        for column, table in enumerate(self.tables):
            extra = extra + table(ids[..., column])
        return embeddings + extra.masked_fill((ids[..., :1] == 0), 0)
