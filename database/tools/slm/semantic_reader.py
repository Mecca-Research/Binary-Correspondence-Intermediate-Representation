"""Supervised attention over typed cues. Torch stays optional outside the lab.

A batch contains no source identifiers, labels or support indices. The caller
extracts candidate spans, lexical cue IDs and literal equality indicators.
Class order is no, yes, insufficient evidence. All heads are fit from scratch.
"""

from __future__ import annotations

import torch
from torch import nn

NUMBER, ROLE, EVIDENCE = range(3)
HEADS = ("role", "evidence", "contradiction")


class SemanticReader(nn.Module):
    """Two role candidates, two possible sources and an explicit null slot.

    The columns of a LongTensor are task, query cue, first and second cue,
    two subject matches, two target matches and query polarity. For roles
    the target is a participant. For evidence it is the object of a fact.
    A padded source has neither match. Cue 0 is reserved for unused fields.
    """

    def __init__(self, cues, width=8):
        super().__init__()
        self.request = nn.Embedding(cues, width, padding_idx=0)
        self.marker = nn.Embedding(cues, width, padding_idx=0)
        self.number = nn.Embedding(cues, width, padding_idx=0)
        self.evidence = nn.Linear(3, 1, bias=False)
        self.contradiction = nn.Embedding(2, 2)

    def forward(self, inputs, *, disable=None):
        if disable is not None and disable not in HEADS:
            raise ValueError("unknown ablation")
        task, query, left, right, who1, who2, match1, match2, negative = inputs.unbind(1)
        request = self.request(query)
        quantity = (self.number(left) * request).sum(1).sigmoid()
        markers = self.marker(torch.stack([left, right], 1))
        role = (markers * request[:, None, :]).sum(2).softmax(1)
        # Each candidate shares the same parameters. Null competes with both.
        zero = torch.zeros_like(left)
        subject = torch.stack([who1, who2, zero], 1)
        null = torch.stack([zero, zero, zero + 1], 1)
        # Distinct competing objects for one key can make null preferable.
        # The caller coalesces repeated assertions of the same fact.
        competing = torch.stack([zero, zero, who1 * who2], 1)
        keys = torch.stack([subject, null, competing], 2).to(request.dtype)
        source = self.evidence(keys).squeeze(2).softmax(1)
        polarity = self.contradiction(negative).softmax(1)
        if disable == "role":
            role = torch.full_like(role, 0.5)
        if disable == "evidence":
            source = torch.full_like(source, 1 / 3)
        if disable == "contradiction":
            polarity = torch.full_like(polarity, 0.5)

        target = torch.stack([match1, match2], 1)
        match = torch.where(task == NUMBER, quantity, (role * target).sum(1))
        match = torch.where(task == EVIDENCE, (source[:, :2] * target).sum(1), match)
        unknown = torch.where(task == EVIDENCE, source[:, 2], 0.0)
        contrary = (1 - unknown - match).clamp_min(0)
        # Attend to agreement vs contradiction without redistributing null mass.
        yes = polarity[:, 0] * match + polarity[:, 1] * contrary
        no = polarity[:, 0] * contrary + polarity[:, 1] * match
        return torch.stack([no, yes, unknown], 1), role, source

    def loss(self, inputs, labels, support):
        """Auxiliary supervision is supplied only by the training loop.

        Support denotes the requested participant (0/1), the relevant source
        (0/1/2 for null), or 0 for quantity. Avoid empty per-task reductions.
        """
        probabilities, role, source = self(inputs)

        def nll(scores, index):
            return -scores.gather(1, index[:, None]).squeeze(1).clamp_min(1e-12).log()

        task = inputs[:, 0]
        role_loss = nll(role, support.clamp_max(1)) * (task == ROLE)
        evidence_loss = nll(source, support) * (task == EVIDENCE)
        return (nll(probabilities, labels) + role_loss + evidence_loss).mean()
