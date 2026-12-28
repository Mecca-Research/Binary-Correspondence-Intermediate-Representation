"""X.691 32: the useful time types (X.680 38.4) in PER.

PER encodes a DATE, a TIME-OF-DAY, a DATE-TIME or a DURATION "as if the type ... had been
replaced by the type specified in" its row of Table 2 (§32.1.2): a SEQUENCE of small integers,
defined in an environment of AUTOMATIC TAGS (§32.1.4). Those types are written here as the
schema objects they are, so PER's own encoder and decoder carry them in both variants, and this
module says only which value each component takes, and which component values no time has
(`TimeRules`, which OER's rows share: `oer_time`).

TIME itself is not here. Its rows are chosen by the property settings of X.680 38, which this
compiler does not model, and it is refused by name (`values.time_violation`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .constraints import Extensible, Union, ValueRange
from .schema import Asn1Type, Choice, Component, Primitive, Sequence
from .tags import Asn1Error, Universal
from .values import (
    DURATION_ELEMENTS,
    MAX_DECIMAL_DIGITS,
    canonical_time,
    duration_parts,
    duration_text,
    integer_text,
    value_shown,
)


def whole(name: str, constraint) -> Primitive:
    return Primitive(Universal.INTEGER, name, constraint=constraint)


def automatic(members) -> tuple[Component, ...]:
    """The components of an AUTOMATIC TAGS environment: [0], [1], ... in the order given."""
    return tuple(
        Component(name, kind, tag=tag, optional=optional)
        for tag, (name, kind, optional) in enumerate(members)
    )


def fields_of(name: str, *members) -> Sequence:
    return Sequence(automatic((field, kind, False) for field, kind in members), name)


def _small(name: str, high: int) -> Primitive:
    """`INTEGER (0..high, ..., high+1..MAX)`: a DURATION's elements are small, or are encoded as
    an extension (§32.6.1)."""
    return whole(name, Extensible(ValueRange(0, high), ValueRange(high + 1, None)))


#: §32.2.3: the years near the ones in use take a short alternative, and `remainder` the rest.
_YEARS = (("immediate", 2005, 2020), ("near-future", 2021, 2276), ("near-past", 1749, 2004))
_YEAR = Choice(
    automatic(
        [
            *((name, whole(name, ValueRange(low, high)), False) for name, low, high in _YEARS),
            (
                "remainder",
                whole("remainder", Union((ValueRange(None, 1748), ValueRange(2277, None)))),
                False,
            ),
        ]
    ),
    "YEAR-ENCODING",
)
_DATE = fields_of(
    "DATE-ENCODING",
    ("year", _YEAR),
    ("month", whole("month", ValueRange(1, 12))),
    ("day", whole("day", ValueRange(1, 31))),
)
#: §32.3.7, and X.696 29.3.5: 24 hours for the midnight a day ends with, and a 60th second for a leap second.
CLOCK = fields_of(
    "TIME-OF-DAY-ENCODING",
    ("hours", whole("hours", ValueRange(0, 24))),
    ("minutes", whole("minutes", ValueRange(0, 59))),
    ("seconds", whole("seconds", ValueRange(0, 60))),
)
_FRACTION = fields_of(
    "fractional-part",
    (
        "number-of-digits",
        whole("number-of-digits", Extensible(ValueRange(1, 3), ValueRange(4, None))),
    ),
    ("fractional-value", _small("fractional-value", 999)),
)
#: §32.6.1. `DURATION_ELEMENTS` is its order.
_DURATION = Sequence(
    automatic(
        [
            *(
                (element, _small(element, high), True)
                for element, high in zip(DURATION_ELEMENTS, (31, 15, 63, 31, 31, 63, 63))
            ),
            ("fractional-part", _FRACTION, True),
        ]
    ),
    "DURATION-INTERVAL-ENCODING",
)


@dataclass(frozen=True)
class TimeRules:
    """How one standard encodes the four times: `types` holds the type each is replaced by, `year`
    turns a year's number into the value of that type's year component, and `number` turns it back.
    The rest is the same in both: a time's components, and which of their values no time has."""

    name: str
    types: dict[int, Asn1Type]
    year: Callable[[int], object]
    number: Callable[[object], int]
    #: The clauses on a DURATION's weeks, its zero elements and its fraction's digits.
    weeks: str
    zero: str
    digits: str

    def _date(self, text: str) -> dict:
        year, month, day = map(int, text.split("-"))
        return {"year": self.year(year), "month": month, "day": day}

    def components(self, universal: int, text: str) -> dict:
        """The value of `types[universal]` that `text`, a time's notation, is encoded as."""
        text = canonical_time(universal, text)
        if universal == Universal.DATE:
            return self._date(text)
        if universal == Universal.TIME_OF_DAY:
            return _clock(text)
        if universal == Universal.DATE_TIME:
            date, _, clock = text.partition("T")
            return {"date": self._date(date), "time": _clock(clock)}
        # A zero element is left out unless it is the last, as the canonical notation does.
        parts = duration_parts(text)
        value: dict = {element: int(digits) for element, digits, _fraction in parts}
        fraction = parts[-1][2]
        if fraction:
            value["fractional-part"] = {
                "number-of-digits": len(fraction),
                "fractional-value": int(fraction),
            }
        return value

    def _date_text(self, value: dict) -> str:
        year = self.number(value["year"])
        if not 0 <= year <= 9999:
            raise Asn1Error(f"{self.name}: a DATE's year has four digits (X.680 38.4.1)")
        return f"{year:04d}-{value['month']:02d}-{value['day']:02d}"

    def _duration_text(self, value: dict) -> str:
        written = [element for element in DURATION_ELEMENTS if element in value]
        if not written or ("weeks" in value and len(written) > 1):
            raise Asn1Error(
                f"{self.name}: a DURATION has weeks if, and only if, it has none of the other "
                f"elements ({self.weeks})"
            )
        numbers = [value[element] for element in written]
        fraction = ""
        if "fractional-part" in value:
            digits = value["fractional-part"]["number-of-digits"]
            part = value["fractional-part"]["fractional-value"]
            if digits > MAX_DECIMAL_DIGITS:  # before they are written out: a peer sends this number
                raise Asn1Error(
                    f"{self.name}: a DURATION's fraction has more than {MAX_DECIMAL_DIGITS} digits, "
                    f"the most this model holds"
                )
            # It may be as far below 0, where `zfill` takes no number past a machine's.
            fraction = integer_text(part).zfill(max(digits, 0))
            if len(fraction) != digits:
                raise Asn1Error(
                    f"{self.name}: a DURATION's fraction is not one of {value_shown(digits)} digits "
                    f"({self.digits})"
                )
        parts = [(element, integer_text(number), "") for element, number in zip(written, numbers)]
        parts[-1] = (*parts[-1][:2], fraction)
        text = duration_text(parts)
        if len(duration_parts(text) or ()) != len(parts):
            raise Asn1Error(
                f"{self.name}: a DURATION's zero element is absent unless it is the last "
                f"({self.zero})"
            )
        return text

    def text(self, universal: int, value: dict) -> str:
        """The notation of the time that `value`, of type `types[universal]`, encodes, refused
        where no time encodes so."""
        if universal == Universal.DATE:
            text = self._date_text(value)
        elif universal == Universal.TIME_OF_DAY:
            text = _clock_text(value)
        elif universal == Universal.DATE_TIME:
            text = f"{self._date_text(value['date'])}T{_clock_text(value['time'])}"
        else:
            text = self._duration_text(value)
        return canonical_time(universal, text)


def _clock(text: str) -> dict:
    return dict(zip(("hours", "minutes", "seconds"), map(int, text.split(":"))))


def _clock_text(value: dict) -> str:
    return f"{value['hours']:02d}:{value['minutes']:02d}:{value['seconds']:02d}"


def _year(number: int) -> tuple[str, int]:
    for name, low, high in _YEARS:
        if low <= number <= high:
            return name, number
    return "remainder", number


def _year_number(value: tuple[str, int]) -> int:
    name, year = value
    if name != _year(year)[0]:
        raise Asn1Error(
            f"PER: the year is encoded in the alternative {name!r}, and {_year(year)[0]!r} is the "
            f"one that holds it (X.691 32.2.3)"
        )
    return year


#: Table 2's rows 7, 21, 33 and 37 (§32.2.7, §32.3.7, §32.4.1, §32.6.1).
PER_TIMES = TimeRules(
    "PER",
    {
        Universal.DATE: _DATE,
        Universal.TIME_OF_DAY: CLOCK,
        Universal.DATE_TIME: fields_of("DATE-TIME-ENCODING", ("date", _DATE), ("time", CLOCK)),
        Universal.DURATION: _DURATION,
    },
    _year,
    _year_number,
    weeks="X.691 32.6.2",
    zero="X.691 32.6.3",
    digits="X.691 32.6.5",
)

__all__ = ["CLOCK", "PER_TIMES", "TimeRules", "automatic", "fields_of", "whole"]
