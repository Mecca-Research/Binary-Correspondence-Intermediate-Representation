"""UAX #15 on supplied Unicode tables. No host database or corpus dependency."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

FORMS = ("NFC", "NFD", "NFKC", "NFKD")
_SURROGATE = re.compile(r"[\ud800-\udfff]")
# Unicode 17, §3.12. TBase itself is not a trailing Jamo.
_S, _L, _V, _T = 0xAC00, 0x1100, 0x1161, 0x11A7
_L_COUNT, _V_COUNT, _T_COUNT = 19, 21, 28
_N_COUNT = _V_COUNT * _T_COUNT
_S_COUNT = _L_COUNT * _N_COUNT


def _validate(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("expected Unicode text")
    if not text.isascii() and _SURROGATE.search(text):
        raise ValueError("expected Unicode scalar values")


def _hangul(first: int, second: int) -> int | None:
    if 0 <= first - _L < _L_COUNT and 0 <= second - _V < _V_COUNT:
        return _S + (first - _L) * _N_COUNT + (second - _V) * _T_COUNT
    if 0 <= first - _S < _S_COUNT and (first - _S) % _T_COUNT == 0 and 0 < second - _T < _T_COUNT:
        return first + second - _T
    return None


@dataclass(frozen=True)
class Normalizer:
    """Sparse tables for one release. Absent mappings mean identity, not deletion."""

    version: str
    combining: Mapping[int, int]
    decomposition: Mapping[int, tuple[int, ...]]
    compatibility: frozenset[int]
    composition: Mapping[tuple[int, int], int]
    qc: Mapping[str, Mapping[int, str]]
    folding: Mapping[int, str]
    nfkc_cf: Mapping[int, str]

    def quick_check(self, form: str, text: str) -> str:
        """Return Y, N or M. A Maybe needs the surrounding context."""
        if form not in FORMS:
            raise ValueError("expected NFC, NFD, NFKC or NFKD")
        _validate(text)
        if text.isascii():
            return "Y"
        answer = "Y"
        previous = 0
        checks = self.qc[form]
        for point in map(ord, text):
            cc = self.combining.get(point, 0)
            if 0 < cc < previous:
                return "N"
            previous = cc
            value = checks.get(point)
            if value == "N":
                return "N"
            if value == "M":
                answer = "M"
        return answer

    def is_normalized(self, form: str, text: str) -> bool:
        result = self.quick_check(form, text)
        return result == "Y" or (result == "M" and self._full(form, text) == text)

    def normalize(self, form: str, text: str, *, quick: bool = True) -> str:
        """Skip the full algorithm only on a definite Yes."""
        if quick:
            if self.quick_check(form, text) == "Y":
                return text
        else:
            if form not in FORMS:
                raise ValueError("expected NFC, NFD, NFKC or NFKD")
            _validate(text)
        return self._full(form, text)

    def _decompose(self, point: int, compat: bool, out: list[int]) -> None:
        index = point - _S
        if 0 <= index < _S_COUNT:
            out.extend((_L + index // _N_COUNT, _V + (index % _N_COUNT) // _T_COUNT))
            if index % _T_COUNT:
                out.append(_T + index % _T_COUNT)
            return
        parts = self.decomposition.get(point)
        if parts is None or (not compat and point in self.compatibility):
            out.append(point)
        else:
            for part in parts:
                self._decompose(part, compat, out)

    def _full(self, form: str, text: str) -> str:
        points: list[int] = []
        for point in map(ord, text):
            self._decompose(point, "K" in form, points)
        if len(points) < 2:
            return chr(points[0]) if points else ""

        # Stable sort within each non-starter run, including a leading run.
        start = 0
        for i in range(len(points) + 1):
            if i == len(points) or points[i] not in self.combining:
                if i - start > 1:
                    points[start:i] = sorted(points[start:i], key=self.combining.__getitem__)
                start = i + 1
        if form.endswith("C"):
            points = self._compose(points)
        return "".join(map(chr, points))

    def _compose(self, points: list[int]) -> list[int]:
        out: list[int] = []
        starter = None
        previous = 0
        for point in points:
            cc = self.combining.get(point, 0)
            if starter is not None and (previous == 0 or previous < cc):
                first = out[starter]
                composite = self.composition.get((first, point))
                if composite is None:
                    composite = _hangul(first, point)
                if composite is not None:
                    out[starter] = composite
                    # A consumed mark cannot block the next composition.
                    continue
            if cc == 0:
                starter = len(out)
            previous = cc
            out.append(point)
        return out

    def casefold(self, text: str) -> str:
        """Default full folding (C + F), independent of locale and normalization."""
        _validate(text)
        return text.translate(self.folding)

    def nfkc_casefold(self, text: str) -> str:
        """Unicode §3.13 R5: map NFKC_CF, then NFC across mapping boundaries."""
        _validate(text)
        return self.normalize("NFC", text.translate(self.nfkc_cf))
