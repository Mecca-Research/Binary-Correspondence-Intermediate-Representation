"""Dependency-free UC-8b pre-alignment targets from pinned records and complete keys."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from bcir.hosted.training.contracts import canonical_json, sha256_text
from bcir.kbcir.sequence_interfaces import FrozenTokenCodeSpec
from slm import record_profile as rp
from unicode.verified_search import engines


def levels(collator, text):
    parts = [[]]
    for weight in collator.sort_key(text):
        if weight:
            parts[-1].append(weight)
        else:
            parts.append([])
    if len(parts) != 3:
        raise ValueError("expected three collation levels")
    return tuple(tuple(p) for p in parts)


def edit(left, right):
    costs = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        prev, costs = costs, [i]
        for j, b in enumerate(right, 1):
            costs.append(min(prev[j] + 1, costs[-1] + 1, prev[j - 1] + int(a != b)))
    return costs[-1]


def distance(collator, a, b):
    return tuple(edit(x, y) for x, y in zip(levels(collator, a), levels(collator, b), strict=True))


def label(a, b):
    # Compatibility is a narrow orthographic proxy, not a morphological analyzer.
    compatible = (a["general_category"][0], a["script"]) == (b["general_category"][0], b["script"])
    case_pair = a["code_point"] != b["code_point"] and a["case_lower"] == b["case_lower"]
    return int(compatible) + 2 * int(case_pair)


@dataclass(frozen=True)
class Pair:
    ids: tuple[int, int]
    route: int
    distances: tuple[int, int, int]
    skeleton: bool


def build(root):
    rows = rp.records(root)
    source = engines(root, rp.GENERATION)
    prefix, _, atomic = rp.alphabet(rows)
    profile = rp.UnicodeRecordInterface(rp.learn([], rows, 260 + len(prefix)), rows)
    features = [profile.features.get(i) for i in range(profile.bpe.vocab_size)]
    letters = []
    for cp, row in sorted(rows.items()):
        if row["general_category"] != "Ll" or row["script"] != "Latn":
            continue
        upper = row["case_upper"].split()
        if len(upper) != 1:
            continue
        up = int(upper[0], 16)
        if up in rows and up != cp and rows[up]["case_lower"] == row["case_lower"]:
            letters.append((chr(cp), chr(up)))
    letters.sort(key=lambda p: sha256_text(p[0]))
    if len(letters) < 160:
        raise ValueError("insufficient case pairs")
    train, test = letters[:128], letters[128:160]

    def targets(items, digits):
        examples = []
        for i, (a, upper) in enumerate(items):
            other = items[(i + 1) % len(items)][0]
            for b in (a, upper, other, digits[i % len(digits)]):
                examples.append(
                    Pair(
                        (atomic[a], atomic[b]),
                        label(rows[ord(a)], rows[ord(b)]),
                        distance(source.collator, a, b),
                        source.security.confusable(a, b),
                    )
                )
        return tuple(examples)

    fit, held = targets(train, "01234567"), targets(test, "89")
    if {t for p in fit for t in p.ids} & {t for p in held for t in p.ids}:
        raise ValueError("held-out scalar contamination")
    return profile, features, fit, held, source.collator


def primary_digest(features):
    spec = FrozenTokenCodeSpec(65536, 16, 32)
    return hashlib.sha256(
        bytes(int(x) & 255 for f in features for x in (spec.code(f["uca"]) if f else [0] * 32))
    ).hexdigest()


def check(directory):
    from dataclasses import asdict
    from unicode.lookup_checks import require

    from bcir.hosted.training.pipeline import PipelineStageRecord, TrainingPipelineLedger
    from unicode.lookup_checks import refuse

    data = PipelineStageRecord("data", (), rp.GENERATION, rp.RECORDS, "characters")
    tokenizer = PipelineStageRecord("tokenizer", (rp.GENERATION,), TOKENIZER, rp.RECORDS, "bpe")
    pretrained = PipelineStageRecord("pretrain", (TOKENIZER,), "1" * 64, rp.RECORDS, "weights")
    ledger = TrainingPipelineLedger([data, tokenizer, pretrained])
    backward = PipelineStageRecord("prealign", ("1" * 64,), "2" * 64, TARGETS, "features")
    refuse(ledger.append, backward)
    rp.generation.publish(directory)
    profile, features, train, held, collator = build(directory)
    require(primary_digest(features) == PRIMARY, "primary bit code changed")
    require(distance(collator, "a", "æ")[0] > 0, "expansion lost")
    require(distance(collator, "a", "A") == (0, 0, 1), "tertiary distance")
    require(distance(collator, "e", "é") == (0, 1, 1), "secondary distance")
    require(distance(collator, "é", "e\u0301") == (0, 0, 0), "canonical equivalence")
    pin = sha256_text(canonical_json([asdict(p) for p in train + held]))
    require(pin == TARGETS, "labels differ from table oracle")
    require(profile.digest == TOKENIZER, "tokenizer pin")


PRIMARY = "eb157912c4435a0afda5600d800e5b19b45040da285eb01fcb88cf4577a25f68"
TARGETS = "4f91d021daa2c2f19c1d1bc1c64bf87d656177514d8576cb6fab987defb5c12b"
TOKENIZER = "fcd34b3e50ebd49e7197e1daedff53d0fc87aa5d7ec281380263b269935ddeba"
