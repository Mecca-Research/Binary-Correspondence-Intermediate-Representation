"""What a reader says when it refuses a message: an error whose text has a bound.

A message is as long as its sender likes. A refusal that repeats the whole of a name, a text or a number takes it into
every log on its way, and a number of more digits than Python converts ends the refusal itself in an error that is none
of the format's (`docs/security/laws.md` L1, L3). So each reader outside the ASN.1 rails refuses with an error that is
made here, whatever its words show. The ASN.1 rails, whose compiled twins say the same words, cut a value where they
show it (`value_shown`). `bcir/tests/test_reading_in_proportion.py` holds both.
"""

from __future__ import annotations

from collections.abc import Callable

MOST = 400  # the characters of a refusal
#: The decimal digits of a number: as many as Python converts, whose time grows with the square of them
#: (`sys.int_info.default_max_str_digits`).
MAX_DIGITS = 4300


def held(text: str) -> str:
    """`text` in at most `MOST` characters: of a longer one the beginning, which says where, and the end, which says
    why."""
    return text if len(text) <= MOST else f"{text[:270]} ... {text[-120:]}"


class Refusal(Exception):
    """The error of a reader. A class that keeps a part of the text beside it (`detail`) keeps it `held` too."""

    def __init__(self, text: str = "") -> None:
        super().__init__(held(text))


def value_shown(value, most: int = 80) -> str:
    """`value` as the text of a refusal has it, in at most `most` characters."""
    try:
        return f"{value!r:.{most}}"
    except ValueError:
        if isinstance(value, int):
            return f"a number of {value.bit_length()} bits"
        return f"a {type(value).__name__} with a number of more than {MAX_DIGITS} digits in it"


def read_number(
    text: str,
    refuse: Callable[[str], Exception],
    where: str = "",
    most: int = MAX_DIGITS,
    base: int = 10,
) -> int:
    """The number that `text` writes, in at most `most` characters without its minus sign."""
    if len(text.removeprefix("-")) <= most:
        try:
            return int(text, base)
        except ValueError:  # Python can be told to convert fewer
            pass
    raise refuse(f"{where}a number of {len(text)} characters, where {most} digits are the most")
