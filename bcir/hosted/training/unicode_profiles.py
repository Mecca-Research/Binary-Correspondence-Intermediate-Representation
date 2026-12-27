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

ARMENIAN = Repertoire(
    "latin-greek-cyrillic-armenian-v1",
    "f3880c5e664f9ec5d890fead7332e5cf8ffe8058ecc4cfe61ddf3cc7036c66b6",
    "d65422b100f3ad9deb367284e83bf7b0ad69f6bad50d54a83dfc6d3183d99c21",
    "49af83479ec9fff5813b03a1a80e1c48c671ff25f2ba712a9f89470aa2bde5df",
    3399,
)

GEORGIAN = Repertoire(
    "latin-greek-cyrillic-armenian-georgian-v1",
    "a8643511088e25a6509467dc96690cfc6897a49cb81a2222041be2108c81641f",
    "8518582e00d27c747638346fe29a2129a04d7ea48845cbbcd54826820d53ca57",
    "bac1e857e6b226a32227c64ae684f3f975548289cd72eb3171aac76958260345",
    3573,
)

REPERTOIRES = (LATIN, GREEK, CYRILLIC, ARMENIAN, GEORGIAN)


def pinned(digest: str) -> Repertoire:
    for item in REPERTOIRES:
        if digest == item.generation:
            return item
    raise ValueError("unsupported Unicode generation")
