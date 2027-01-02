"""Optional refusal filter and supervised temporal bindings for the language lab.

Neither method issues a proof or authorizes a release. The filter may only
veto an existing lexical choice. Its training examples contain no answer keys.
"""

from collections.abc import Iterable
from dataclasses import dataclass
import re

from bcir.hosted.training.unicode_normalize import nfc_lf


def _grams(text: str, width: int) -> set[str]:
    return {text[i : i + width] for i in range(len(text) - width + 1)}


def _coverage(query: set[str], document: set[str]) -> int:
    return 10_000 * len(query & document) // max(1, len(query))


def features(question: str, options: Iterable[str], passage: str) -> tuple[int, ...]:
    """Per-width question and option support, in basis points, on normalized inputs."""
    choices = tuple(options)
    output = []
    for width in (3, 5):
        text = _grams(passage, width)
        query = _grams(question, width)
        residuals = [_grams(option, width) - query for option in choices]
        output.extend(
            (
                _coverage(query, text),
                _coverage(set().union(*residuals), text),
                max((_coverage(r, text) for r in residuals), default=0),
            )
        )
    return tuple(output)


@dataclass(frozen=True)
class Refusal:
    weights: tuple[int, ...]
    cutoff: int

    def score(self, row: tuple[int, ...]) -> int:
        return sum(x * w for x, w in zip(row, self.weights, strict=True))

    def apply(self, proposal: int, row: tuple[int, ...]) -> int:
        """0 denotes no decision. Empty overlap and cutoff ties always abstain."""
        return proposal if any(row) and self.score(row) > self.cutoff else 0


def fit(
    training: Iterable[tuple[tuple[int, ...], tuple[int, ...]]],
    unrelated_dev: Iterable[tuple[int, ...]],
    *,
    budget_percent: int = 10,
) -> Refusal:
    """Fit paired mean differences, then cap false accepts on disjoint development rows.

    Each training pair is (question with its passage, same question with
    another passage). The scale is common to every feature, so retain sums
    for exact integer scoring. No assumptions on evaluation leakage rates.
    """
    if not 0 <= budget_percent < 100:
        raise ValueError("invalid budget")
    weights = [0] * 6
    for positive, negative in training:
        for i, (_, pos, neg) in enumerate(zip(weights, positive, negative, strict=True)):
            weights[i] += pos - neg
    if not any(weights):
        raise ValueError("empty or indistinguishable pairs")
    model = Refusal(tuple(weights), 0)
    dev = sorted((model.score(row) for row in unrelated_dev), reverse=True)
    if not dev:
        raise ValueError("missing calibration rows")
    return Refusal(model.weights, dev[len(dev) * budget_percent // 100])


class Residence:
    """Compose an annotated clause and a date envelope, accepting unique bindings only."""

    def __init__(self, frames: Iterable[str], dates: Iterable[str]):
        bodies = []
        for frame in frames:
            if frame.count("«A»") != 1 or frame.count("«P»") != 1:
                raise ValueError("one tagged subject and place required")
            pattern = re.escape(nfc_lf(frame))
            for placeholder, name in (("«A»", "actor"), ("«P»", "place")):
                pattern = pattern.replace(placeholder, rf"«(?P<{name}>[^«»\s]+)»")
            bodies.append(pattern)
        self.rules = []
        for date in dates:
            if date.count("{year}") != 1 or date.count("{body}") != 1:
                raise ValueError("one year and clause required")
            pattern = re.escape(nfc_lf(date)).replace(re.escape("{year}"), r"(?P<year>[0-9]{4})")
            for body in bodies:
                self.rules.append(re.compile(pattern.replace(re.escape("{body}"), body)))

    def bind(self, question: str) -> tuple[str, str, str] | None:
        text = nfc_lf(question)
        answers = {
            (m["actor"], "home@" + m["year"], m["place"])
            for rule in self.rules
            if (m := rule.fullmatch(text))
        }
        return answers.pop() if len(answers) == 1 else None
