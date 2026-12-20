"""UTS #46 nontransitional processing and RFC 3492, over caller-supplied Unicode tables."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

from .unicode_normalize import Normalizer, _validate

_DIGITS = "abcdefghijklmnopqrstuvwxyz0123456789"
_VALUES = {char: i for i, digit in enumerate(_DIGITS) for char in (digit, digit.upper())}
_MAX = 0xFFFFFFFF
# Cap quadratic work even for callers that deliberately disable DNS lengths.
_MAX_POINTS = 4096


def _adapt(delta: int, count: int, first: bool) -> int:
    """RFC 3492 §6.1: damp=700, skew=38, base=36, tmin=1, tmax=26."""
    delta //= 700 if first else 2
    delta += delta // count
    k = 0
    while delta > 455:
        delta //= 35
        k += 36
    return k + (36 * delta) // (delta + 38)


def _threshold(k: int, bias: int) -> int:
    return min(26, max(1, k - bias))


def punycode_encode(text: str) -> str:
    """Encode one scalar sequence, preserving basic case, without an ACE prefix."""
    _validate(text)
    if len(text) > _MAX_POINTS:
        raise ValueError("Punycode input too long")
    out = [c for c in text if c.isascii()]
    basic = handled = len(out)
    if basic:
        out.append("-")
    n, delta, bias = 128, 0, 72
    points = tuple(map(ord, text))
    for target in sorted({p for p in points if p >= n}):
        delta += (target - n) * (handled + 1)
        if delta > _MAX:
            raise ValueError("Punycode delta overflow")
        for p in points:
            if p < target:
                delta += 1
                if delta > _MAX:
                    raise ValueError("Punycode delta overflow")
            elif p == target:
                q, k = delta, 36
                while q >= (t := _threshold(k, bias)):
                    q, remainder = divmod(q - t, 36 - t)
                    out.append(_DIGITS[t + remainder])
                    k += 36
                out.append(_DIGITS[q])
                bias = _adapt(delta, handled + 1, handled == basic)
                delta = 0
                handled += 1
        delta += 1
        n = target + 1
    return "".join(out)


def punycode_decode(payload: str) -> str:
    """Decode a bare RFC 3492 payload. Reject bad digits, overflow and non-scalars."""
    if not isinstance(payload, str) or not payload.isascii():
        raise ValueError("expected ASCII Punycode")
    split = payload.rfind("-")
    if split > _MAX_POINTS:
        raise ValueError("Punycode output too long")
    # A delimiter requires a nonempty basic prefix. A leading '-' by
    # itself is a bad digit, not an alternative encoding of the empty string.
    out = list(payload[:split]) if split > 0 else []
    pos = split + 1 if split > 0 else 0
    n, i, bias = 128, 0, 72
    while pos < len(payload):
        if len(out) >= _MAX_POINTS:
            raise ValueError("Punycode output too long")
        old, weight, k = i, 1, 36
        while True:
            if pos == len(payload) or payload[pos] not in _VALUES:
                raise ValueError("invalid or truncated Punycode")
            digit = _VALUES[payload[pos]]
            pos += 1
            i += digit * weight
            if i > _MAX:
                raise ValueError("Punycode index overflow")
            t = _threshold(k, bias)
            if digit < t:
                break
            weight *= 36 - t
            if weight > _MAX:
                raise ValueError("Punycode weight overflow")
            k += 36
        count = len(out) + 1
        bias = _adapt(i - old, count, old == 0)
        step, i = divmod(i, count)
        n += step
        if n > 0x10FFFF or 0xD800 <= n <= 0xDFFF:
            raise ValueError("Punycode result is not a scalar")
        out.insert(i, chr(n))
        i += 1
    return "".join(out)


class Entry(NamedTuple):
    status: str
    mapping: str


class Result(NamedTuple):
    text: str
    failed: bool


@dataclass(frozen=True, kw_only=True)
class Options:
    use_std3_ascii_rules: bool
    check_hyphens: bool
    check_bidi: bool
    check_joiners: bool

    def __post_init__(self):
        if any(type(flag) is not bool for flag in vars(self).values()):
            raise TypeError("expected boolean IDNA flags")


_RTL = frozenset(("R", "AL", "AN"))
_COMMON = frozenset(("EN", "ES", "CS", "ET", "ON", "BN", "NSM"))


def _bidi_ok(classes: list[str]) -> bool:
    """RFC 5893 §2 applies to every non-empty label of a Bidi domain."""
    if classes[0] not in ("L", "R", "AL"):
        return False
    last = next(c for c in reversed(classes) if c != "NSM")
    seen = set(classes)
    if classes[0] == "L":
        return seen <= _COMMON | {"L"} and last in ("L", "EN")
    return seen <= _COMMON | _RTL and last in ("R", "AL", "AN", "EN") and not {"EN", "AN"} <= seen


@dataclass(frozen=True)
class IDNA:
    normalizer: Normalizer
    starts: tuple[int, ...]
    entries: tuple[Entry, ...]
    marks: frozenset[int]
    joining: Mapping[int, str]
    bidi: Mapping[int, str]

    def lookup(self, point: int) -> Entry:
        if type(point) is not int or not 0 <= point <= 0x10FFFF:
            raise ValueError("expected Unicode code point")
        return self.entries[bisect_right(self.starts, point) - 1]

    def _map(self, c: str) -> str:
        status, replacement = self.lookup(ord(c))
        return replacement if status in ("mapped", "ignored") else c

    def _context(self, label: str, pos: int) -> bool:
        """RFC 5892 Appendix A. Both joiners accept an immediately preceding virama."""
        if pos and self.normalizer.combining.get(ord(label[pos - 1])) == 9:
            return True
        if label[pos] == "\u200d":
            return False

        def neighbor(step: int) -> str:
            i = pos + step
            while 0 <= i < len(label):
                kind = self.joining.get(ord(label[i]), "U")
                if kind != "T":
                    return kind
                i += step
            return "U"

        return neighbor(-1) in ("L", "D") and neighbor(1) in ("R", "D")

    def _valid(self, label: str, options: Options) -> bool:
        if not self.normalizer.is_normalized("NFC", label):
            return False
        if options.check_hyphens:
            if label[2:4] == "--" or label.startswith("-") or label.endswith("-"):
                return False
        elif label.startswith("xn--"):
            return False
        if "." in label or ord(label[0]) in self.marks:
            return False
        for i, c in enumerate(label):
            if self.lookup(ord(c)).status not in ("valid", "deviation"):
                return False
            if options.use_std3_ascii_rules and c.isascii() and not (c.isalnum() or c == "-"):
                return False
            if options.check_joiners and c in "\u200c\u200d" and not self._context(label, i):
                return False
        return True

    def _process(self, domain: str, options: Options) -> Result:
        _validate(domain)
        if not isinstance(options, Options):
            raise TypeError("expected IDNA options")
        mapped = self.normalizer.normalize("NFC", "".join(self._map(c) for c in domain))
        labels = mapped.split(".")
        failed = False
        for i, label in enumerate(labels):
            if label.startswith("xn--"):
                try:
                    label = punycode_decode(label[4:])
                except ValueError:
                    failed = True
                    continue
                labels[i] = label
                # Validate decoded ACE directly, never remap it.
                if label.isascii():
                    failed = True
            if label and not self._valid(label, options):
                failed = True
        if options.check_bidi and not failed:
            # Only valid/deviation scalars survive validation, hence each
            # has an explicit UnicodeData class. Inspect after ACE decoding.
            classes = [[self.bidi[ord(c)] for c in s] for s in labels if s]
            if any(c in _RTL for row in classes for c in row):
                failed = not all(_bidi_ok(row) for row in classes)
        return Result(".".join(labels), failed)

    def to_unicode(self, domain: str, options: Options) -> Result:
        """Return display text and an error bit, even for invalid scalar labels."""
        text, failed = self._process(domain, options)
        # TestV2 X4_2: a final root dot is distinct from an empty interior label.
        return Result(text, failed or "" in text.removesuffix(".").split("."))

    def ascii_result(self, domain: str, options: Options, *, verify_dns_length: bool) -> Result:
        """Diagnostic conversion, including the candidate on failure. Not for DNS."""
        if type(verify_dns_length) is not bool:
            raise TypeError("expected boolean DNS length flag")
        text, failed = self._process(domain, options)
        labels = text.split(".")
        for i, label in enumerate(labels):
            if not label.isascii():
                try:
                    labels[i] = "xn--" + punycode_encode(label)
                except ValueError:
                    failed = True
        candidate = ".".join(labels)
        if verify_dns_length and (
            not 1 <= len(candidate.removesuffix(".")) <= 253
            or any(not 1 <= len(label) <= 63 for label in labels)
        ):
            failed = True
        return Result(candidate, failed)

    def to_ascii(self, domain: str, options: Options, *, verify_dns_length: bool) -> str:
        """Return a successful ToASCII result or refuse; never export failed candidates."""
        result = self.ascii_result(domain, options, verify_dns_length=verify_dns_length)
        if result.failed:
            raise ValueError("invalid IDNA domain")
        return result.text
