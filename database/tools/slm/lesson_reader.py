"""Small supervised byte reader with two independently ablatable attention heads.

Torch is optional and used only by the laboratory. Inputs are paired raw fields.
No answer choices, family metadata, parser, source IDs or split IDs enter the net.
"""

from __future__ import annotations

from functools import lru_cache
from zlib import crc32

import torch
from torch import nn

BYTE = 192
RECORD = 64
WIDTH = BYTE + RECORD + 8
HIDDEN = 32


def bucket(text):
    return crc32(text.encode()) % RECORD


def record_key(row):
    return f"{row['script']}/{row['general_category']}"


class Encoding:
    """Only literal ASCII space divides words. Each input byte participates."""

    def __init__(self, rows=None):
        self.rows = rows
        self.word = lru_cache(maxsize=16384)(self._word)

    def _word(self, text):
        raw = b"\x01" + text.encode() + b"\x02"
        x = torch.zeros(WIDTH)
        bins = set()
        for size in (1, 2, 3):
            bins.update(crc32(raw[i : i + size]) % BYTE for i in range(len(raw) - size + 1))
        x[list(bins)] = len(bins) ** -0.5
        if self.rows is not None:
            rows = [self.rows[ord(c)] for c in text]
            for row in rows:
                x[BYTE + bucket(record_key(row))] += 1 / len(rows)
                x[BYTE + bucket("ccc" + str(row["ccc"]))] += 0.5 / len(rows)
            x[BYTE + bucket("end" + record_key(rows[-1]))] += 1
        return x

    def pair(self, context, question):
        """Encode two fields, retaining order and exact cross-field byte overlaps."""
        if not question:
            raise ValueError("empty question")
        fields = [s.split(" ") if s else [] for s in (context, question)]
        if any(not word for words in fields for word in words):
            raise ValueError("noncanonical spaces")
        features = torch.stack([self.word(w) for part in fields for w in part])
        cues = []
        for side, words in enumerate(fields):
            other = fields[1 - side]
            for i, word in enumerate(words):
                cues.append(
                    [
                        side,
                        1 - side,
                        i == 0,
                        i == len(words) - 1,
                        i / len(words),
                        word in other,
                        i > 0 and words[i - 1] in other,
                        i + 1 < len(words) and words[i + 1] in other,
                    ]
                )
        features[:, -8:] = torch.tensor(cues)
        return features

    def causal(self, context, question):
        """Previous byte plus the last *completed* scalar class, reset per item."""
        previous, group = 256, RECORD
        for char in context + "\n" + question:
            for value in char.encode():
                yield previous, group, value
                previous = value
            if self.rows is not None:
                group = bucket(record_key(self.rows[ord(char)]))

    def clear(self):
        self.word.cache_clear()


class Reader(nn.Module):
    """Shared byte/record reader and an auxiliary causal next-byte probe."""

    def __init__(self):
        super().__init__()
        self.local = nn.Linear(WIDTH, HIDDEN)
        self.mix = nn.Conv1d(HIDDEN, HIDDEN, 3, padding=1)
        self.attention = nn.Linear(HIDDEN, 2)
        self.judge = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 3))
        self.byte = nn.Embedding(257, 16)
        self.group = nn.Embedding(RECORD + 1, 8, padding_idx=RECORD)
        self.next_byte = nn.Linear(24, 256)

    def forward(self, words, valid, disable=None):
        if disable not in (None, 0, 1):
            raise ValueError("unknown attention head")
        hidden = self.local(words).tanh() * valid.unsqueeze(-1)
        hidden = (hidden + self.mix(hidden.transpose(1, 2)).transpose(1, 2)).tanh()
        scores = self.attention(hidden).masked_fill(~valid.unsqueeze(-1), float("-inf"))
        attended = torch.bmm(scores.softmax(1).transpose(1, 2), hidden)
        if disable is not None:
            attended = attended.clone()
            attended[:, disable] = 0
        return self.judge(attended.flatten(1))

    def predict_byte(self, previous, group):
        return self.next_byte(torch.cat((self.byte(previous), self.group(group)), dim=-1))
