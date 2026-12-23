"""X.696 29: the useful time types (X.680 38.4) in OER.

OER encodes a DATE, a TIME-OF-DAY, a DATE-TIME or a DURATION "as if it had been replaced by" the
SEQUENCE that Table 1, 2 or 3 names for its property settings (§29.1.2 to §29.1.5), defined with
AUTOMATIC TAGS (§29.1.7). They are PER's (X.691 32) but for two things: a year is one INTEGER of
any size, where PER has a CHOICE of four ranges, and a DURATION's elements are `INTEGER (0..MAX)`,
where PER's are small or an extension. `per_time.TimeRules` is the part they share.
"""

from __future__ import annotations

from .constraints import ValueRange
from .per_time import CLOCK, TimeRules, automatic, fields_of, whole
from .schema import Sequence
from .tags import Universal
from .values import DURATION_ELEMENTS

_ANY = ValueRange(0, None)
#: §29.2.3.
_DATE = fields_of(
    "DATE-ENCODING",
    ("year", whole("year", None)),
    ("month", whole("month", ValueRange(1, 12))),
    ("day", whole("day", ValueRange(1, 31))),
)
#: §29.4.1. `DURATION_ELEMENTS` is its order.
_DURATION = Sequence(
    automatic(
        [
            *((element, whole(element, _ANY), True) for element in DURATION_ELEMENTS),
            (
                "fractional-part",
                fields_of(
                    "fractional-part",
                    ("number-of-digits", whole("number-of-digits", _ANY)),
                    ("fractional-value", whole("fractional-value", _ANY)),
                ),
                True,
            ),
        ]
    ),
    "DURATION-INTERVAL-ENCODING",
)

#: Table 1's DATE-ENCODING, Table 2's TIME-OF-DAY-ENCODING (§29.3.5), the sequence of the two for a
#: DATE-TIME (§29.1.5), and Table 3's row.
OER_TIMES = TimeRules(
    "OER",
    {
        Universal.DATE: _DATE,
        Universal.TIME_OF_DAY: CLOCK,
        Universal.DATE_TIME: fields_of("DATE-TIME-ENCODING", ("date", _DATE), ("time", CLOCK)),
        Universal.DURATION: _DURATION,
    },
    year=int,
    number=int,
    weeks="X.696 29.4.3",
    zero="X.696 29.4.4",
    digits="X.696 29.4.5",
)

__all__ = ["OER_TIMES"]
