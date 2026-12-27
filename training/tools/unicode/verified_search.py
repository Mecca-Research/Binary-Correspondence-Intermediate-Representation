"""SLM-6. Bind verifier callbacks to the same inputs as the published DER records."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from bcir.hosted.training.reasoning import (
    NoCandidateWithinBudget,
    ReasoningCandidate,
    SearchBudget,
    Verification,
    bounded_reasoning_search,
)
from bcir.hosted.training.unicode_idna import Options
from unicode import generation


def engines(root, digest):
    snap = generation.open_generation(root, expected_digest=digest)
    source = generation.fetch.character_input(snap.profile)
    pins = hashlib.sha256(b"".join(source.manifests)).hexdigest()
    if snap.pins_sha256 != pins:
        raise ValueError("engine inputs differ from published source pins")
    if hashlib.sha256(generation.wire.encode(source)).hexdigest() != snap.records_sha256:
        raise ValueError("engine inputs differ from published character records")
    return source


@dataclass(frozen=True)
class Outcome:
    status: str
    answer: str | None
    verified: int
    rejected_by_budget: int
    generation: str


class VerifiedSearch:
    """Only the host chooses a policy and reference. Proposals use strict UTF-8 bytes."""

    def __init__(self, root, digest):
        self._engines = engines(root, digest)
        self.digest = digest

    def verifier(self, policy, reference, scores):
        if type(policy) is not str or policy not in ("collate", "security", "idna"):
            raise ValueError("require a named generation engine")
        if not isinstance(reference, str) or not reference:
            raise ValueError("missing reference")
        source = self._engines
        options = Options(
            use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
        )
        if policy == "collate":
            target = source.collator.sort_key(reference)

            def accepts(text):
                return source.collator.sort_key(text) == target
        elif policy == "security":
            reserved = source.security.skeleton(reference)

            def accepts(text):
                source.security.check_identifier(text)
                return source.security.skeleton(text) != reserved
        else:
            target = source.idna.to_ascii(reference, options, verify_dns_length=True)

            def accepts(text):
                return source.idna.to_ascii(text, options, verify_dns_length=True) == target

        def verify(prompt, candidate):
            if prompt != tuple(reference.encode()):
                raise ValueError("verifier bound to another prompt")
            score = scores[candidate.digest]
            try:
                text = bytes(candidate.answer_ids).decode("utf-8")
                accepted = accepts(text)
            except ValueError:
                accepted = False
            return Verification(accepted, score, f"{policy}@{self.digest}")

        return verify

    def search(self, policy, reference, proposals, budget):
        if not isinstance(budget, SearchBudget):
            raise ValueError("require search budget")
        candidates, scores = [], {}
        for answer, score in proposals:
            if len(candidates) >= budget.candidates_per_round * budget.rounds:
                raise ValueError("too many proposals")
            candidate = ReasoningCandidate((), tuple(answer), "offline")
            candidates.append(candidate)
            scores.setdefault(candidate.digest, score)

        def propose(prompt, round_index, count):
            return candidates[round_index * count : (round_index + 1) * count]

        verify = self.verifier(policy, reference, scores)
        if not candidates:
            return Outcome("no-valid", None, 0, 0, self.digest)
        try:
            result = bounded_reasoning_search(tuple(reference.encode()), budget, propose, verify)
        except NoCandidateWithinBudget as stop:
            return Outcome("exhausted", None, 0, stop.rejected_by_budget, self.digest)
        status, answer = "no-valid", None
        if result.verification.accepted:
            status = "accepted"
            answer = bytes(result.selected.answer_ids).decode()
        elif result.exhausted or result.rejected_by_budget:
            status = "exhausted"
        return Outcome(status, answer, result.verified, result.rejected_by_budget, self.digest)


def check(directory):
    from unicode.lookup_checks import refuse, require

    snapshot = generation.publish(directory)
    service = VerifiedSearch(directory, snapshot.digest)
    budget = SearchBudget(1, 2, 64, 128)
    for policy, reference, bad, good in (
        ("idna", "bücher.example", "bad name.example", "xn--bcher-kva.example"),
        ("security", "m", "rn", "clear"),
        ("collate", "café", "cafe", "cafe\u0301"),
    ):
        for a, b in ((0.99, 0.01), (0.01, 0.99)):
            rows = [(bad.encode(), a), (good.encode(), b)]
            for order in (rows, rows[::-1]):
                result = service.search(policy, reference, order, budget)
                require(result.answer == good and result.verified == 2, "verifier followed score")
        denied = service.search(policy, reference, [(bad.encode(), 0.99), (b"\xff", 0.9)], budget)
        require(denied.status == "no-valid" and denied.answer is None, "invalid answer released")
    small = SearchBudget(1, 2, 3, 3)
    for proposals in ([(b"long", 0.9)], [(b"bad", 0.5), (b"ok", 0.3)]):
        out = service.search("collate", "ok", proposals, small)
        require(out.status == "exhausted" and out.answer is None, "budget bypass")
    rounds = [(b"long", 0.9), (b"ok", 0.1)]
    stopped = service.search("collate", "ok", rounds, SearchBudget(2, 1, 3, 3))
    require(stopped == Outcome("exhausted", None, 0, 1, snapshot.digest), "early budget stop")
    skipped = service.search("collate", "ok", rounds, SearchBudget(2, 1, 3, 5))
    require(skipped == Outcome("accepted", "ok", 1, 1, snapshot.digest), "candidate cap")
    mixed = [(b"beyond", 0.9), *rounds]
    stopped = service.search("collate", "ok", mixed, SearchBudget(2, 2, 3, 5))
    require(stopped == Outcome("exhausted", None, 0, 2, snapshot.digest), "lost budget stop")
    # Arbitrary replacement closures, including host Unicode implementations,
    # cannot be used as engine selectors.
    refuse(service.verifier, lambda text: text.casefold(), "x", {})
    refuse(generation.open_generation, directory, expected_digest="0" * 64)
