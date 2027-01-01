"""Deterministic release policy for a closed, single-valued relation.

The trusted reader enforces admission and conflict checks. A trusted domain
adapter must parse one complete, affirmative assertion and bind the query
slots. A citation alone never establishes an answer. No fitted code here.
"""

from __future__ import annotations

from hashlib import sha256

from bcir.hosted.training.unicode_normalize import nfc_lf

ABSTAIN = 2


def _field(value):
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        raise ValueError("expected a nonempty single field")
    return nfc_lf(value)


def check_fact(reader, observed, raw, parse, *, subject, relation, target, negative=False):
    """Recheck a previously observed lookup immediately before batch release.

    Return the only permitted class or 2 to veto every definite proposal.
    The caller supplies the original capture, never bytes reconstructed from
    the answer. The reader and parser are trusted, the proposal is not.
    """
    if type(negative) is not bool or type(raw) is not bytes:
        raise ValueError("invalid polarity or capture")
    pair = _field(subject), _field(relation)
    target = _field(target)
    if observed.status != "supported" or observed.citation is None or not observed.value:
        return ABSTAIN
    pin = observed.citation
    if (
        type(pin.begin) is not int
        or type(pin.end) is not int
        or not 0 <= pin.begin < pin.end <= len(raw)
        or sha256(raw).hexdigest() != pin.sha256
        or raw[pin.begin : pin.end] != observed.value.encode()
        or raw[pin.end : pin.end + 1] not in (b"", b"\n", b"\r")
    ):
        return ABSTAIN
    prefix = raw[: pin.begin].replace(b"\r", b"\n").rsplit(b"\n", 1)[-1]
    try:
        who, key, empty = prefix.decode().split("\t")
        if empty or (_field(who), _field(key)) != pair:
            return ABSTAIN
        fact = parse(_field(observed.value))
        if fact is None:
            return ABSTAIN
        actor, attribute, value = map(_field, fact)
    except ValueError:
        return ABSTAIN
    if (actor, attribute) != pair:
        return ABSTAIN
    # Re-evaluate source access and the entire authorized set after inference.
    current = reader.ask(subject, relation, mode="hybrid", k=3)
    if current.status != "supported" or current.citation != pin or current.value != observed.value:
        return ABSTAIN
    return int((value == target) != negative)


def release(proposal, allowed):
    """A verifier may veto, never correct, a learned answer."""
    if type(proposal) is not int or type(allowed) is not int:
        raise ValueError("expected integer classes")
    return proposal if proposal in (0, 1) and proposal == allowed else ABSTAIN


def qualifies(metrics, *, families, prior_loss, exact):
    """The language gate plus separate answerable and null requirements."""
    from .language_eval import course_gate

    if exact is not True or not course_gate(metrics, families=families, prior_loss=prior_loss):
        return False
    matrix = metrics["confusion"]
    answerable = metrics["n"] - metrics["unanswerable"]
    if (
        not metrics["unanswerable"]
        or not answerable
        or matrix[0][0] + matrix[1][1] < 0.85 * answerable
    ):
        return False
    return all(row[k] >= 0.85 * sum(row) for k, row in enumerate(matrix[:2]))
