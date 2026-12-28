"""Offline Unicode 17 bidi conformance. Test abstract classes and actual scalars separately."""

import bidi
import fetch
import idna
import rtl
from unicode.lookup_checks import refuse, require


def _levels(field):
    return tuple(None if token == "x" else int(token) for token in field.split())


def _vectors(raw):
    for line, text in enumerate(raw.decode().splitlines(), 1):
        fields = text.partition("#")[0].strip()
        if fields:
            yield line, fields


def characters(engine, data):
    total = 0
    for line, fields in _vectors(data):
        chars, base, expected, levels, indices = fields.split(";")
        points = tuple(int(c, 16) for c in chars.split())
        actual = engine.order(points, (0, 1, None)[int(base)])
        wanted = bidi.Order(int(expected), _levels(levels), tuple(map(int, indices.split())))
        if actual != wanted:
            raise ValueError(f"BidiCharacterTest.txt:{line} {actual} != {wanted}")
        total += 1
    require(total == 91707, "character bidi coverage")
    print(f"BidiCharacterTest.txt: {total} paragraph levels, level arrays and permutations")


def classes(data):
    total = cases = 0
    levels = indices = None
    for line, fields in _vectors(data):
        if fields.startswith("@Levels:"):
            levels = _levels(fields[8:])
        elif fields.startswith("@Reorder:"):
            indices = tuple(map(int, fields[9:].split()))
        else:
            kinds, mask = fields.split(";")
            types = kinds.split()
            cases += 1
            for bit, base in ((1, None), (2, 0), (4, 1)):
                if int(mask, 16) & bit:
                    actual = bidi.resolve(types, base)
                    if (actual.levels, actual.indices) != (levels, indices):
                        raise ValueError(
                            f"BidiTest.txt:{line} base={base} {actual} != {levels}, {indices}"
                        )
                    total += 1
    require((cases, total) == (490846, 770241), "bidi class coverage")
    print(f"BidiTest.txt: {cases} rows, {total} paragraph-direction cases")


def check(directory):
    files = fetch.verified(profile="rtl")[1]
    joining = idna._joining(fetch.verified(profile="idna")[1][idna.JOINING])
    source = fetch.verified(profile="characters")[1]
    engine = rtl.parse(files, joining, source)
    require(
        [rtl.BIDI[engine.classes[p]] for p in (0x590, 0x7BF, 0x20C1, 0x378)]
        == ["R", "AL", "ET", "L"],
        "regional bidi defaults",
    )
    for name, data in (
        ("BidiBrackets.txt", b"0041; 0042; o"),
        ("BidiMirroring.txt", b"0028; 0029"),
        ("ArabicShaping.txt", b"0628; BEH; R; BEH"),
        ("DerivedBidiClass.txt", b"0041; R"),
    ):
        refuse(rtl.parse, {**files, name: files[name] + data + b"\n"}, joining, source)
    for text in ("a\nb", "\ud800", "\u0378", "א" * (bidi.LIMIT + 1)):
        refuse(engine.line, text)
    refuse(engine.line, "abc", True)
    refuse(engine.line, "abc", 2)
    characters(engine, files["BidiCharacterTest.txt"])
    classes(files["BidiTest.txt"])
