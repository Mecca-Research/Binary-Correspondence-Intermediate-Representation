"""Independent pins for full character catalogs using the same Unicode 17 engines."""

from typing import NamedTuple

from . import unicode_tables


class Repertoire(NamedTuple):
    profile: str
    generation: str
    records: str
    rows: str
    count: int


LATIN = Repertoire(
    "latin-v5",
    unicode_tables.GENERATION_SHA256,
    "f3b8819b42e2265fe2dd4ae16fce8694538acdf483df394c00a7a818cf257d8a",
    "0691414678da3cb6705cafcc2d305530f535103037b7a3205519ee42813efb6d",
    2285,
)
GREEK = Repertoire(
    "latin-greek-v1",
    "9a20845889b9087c407572c4b12cc9a293f36b301bceeaa0901cb681f0ef2f9b",
    "c52e26462f7d5ce9d873d0f79863e02fe413faa30a0c6b6b85ee4ab4bc06fe57",
    "92c60a1523cea91b34cb2697edf7d8930a36dba568db7427f848566040f791a2",
    2802,
)

CYRILLIC = Repertoire(
    "latin-greek-cyrillic-v1",
    "e6f863f6a208ef3c6007ffa3f4ef784ff11d874f2eec05847300127a137114ea",
    "c0b97f52df8ee0b0a80d7d700c3a22b97097eaff80ba9d0d98a6ea924db2f224",
    "2f31e098638e9da5245ed0a203896e8711915a1a68b877bbed72442315e4aebd",
    3308,
)

REPERTOIRES = (LATIN, GREEK, CYRILLIC)


def pinned(digest: str) -> Repertoire:
    for item in REPERTOIRES:
        if digest == item.generation:
            return item
    raise ValueError("unsupported Unicode generation")
