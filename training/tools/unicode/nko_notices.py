"""Constructed NKo timetable labels. Preserve tone marks, native digits and source order."""

from bcir.hosted.training.unicode_profiles import NKO
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def nko(epoch):
    opening, flight, bus, price = (
        ("߀߉:߀߀", "߀߈:߃߀", "߁߀:߂߀", "߁߂"),
        ("߁߁:߀߀", "߀߉:߄߅", "߁߂:߅߀", "߁߅"),
    )[epoch]
    return _captures(
        "nko",
        (
            f"# ߒߞߏ\r\nߛߓߍ ߞ߲߫ߏ ߁߂ {opening}߹ ߞߎ߲ߠߊ (BC17) {flight}߹\r\nߛߌߟߊ ߡߊ߬ߟߌ ߞߐ߬ߘߎ ߓߊ߲ߕߋ ߁߹",
            f"ߥߊ߯ߕߌ\n\nߡߏߓߌߟߌ ߓߡߊߞߐ {bus}߹ ߛߐ߲߬ߞߐ ߥߊߙߌ {price} ߾߹\nߓߏ߲ ߕߟߋ ߞߊߙߏ ߛߐ߰ߡߊ߹",
            "ߛߌߟߊ ߡߊ߬ߟߌ ߥߙߏߘߎ ߓߊ߲ߕߋ ߂߹\nߓߏ߲ ߞߊߙߏ ߕߟߋ ߥߎ߬ߙߊ߹",
        ),
    )


QUESTIONS = (
    ("ߛߓߍ ߞ߲߫ߏ ߁߂", None, 0, "ߞ߲߫ߏ ߁߂"),  # NFC query, original order in source
    ("ߞߎ߲ߠߊ BC17", None, 0, "(BC17)"),
    ("ߡߏߓߌߟߌ ߓߡߊߞߐ", None, 1, "ߓߡߊߞߐ"),
    ("ߛߐ߲߬ߞߐ ߥߊߙߌ", None, 1, "߾"),
    ("ߛߌߟߊ ߡߊ߬ߟߌ", None, None, "ambiguous"),
    ("ߛߌߟߊ ߡߊ߬ߟߌ", "ߞߐ߬ߘߎ", 0, "ߓߊ߲ߕߋ ߁"),
    ("ߛߌߟߊ ߡߊ߬ߟߌ", "ߥߙߏߘߎ", 2, "ߓߊ߲ߕߋ ߂"),
    ("ߓߏ߲ ߕߟߋ ߞߊߙߏ", None, None, "ambiguous"),
    ('ߓߏ߲ "ߕߟߋ ߞߊߙߏ"', None, 1, "ߛߐ߰ߡߊ"),
    ('ߓߏ߲ "ߞߊߙߏ ߕߟߋ"', None, 2, "ߥߎ߬ߙߊ"),
    ("ߛߌߟߊ ߡߊ߬ߟߌ", "ߕߟߋ߬ߓߋ", None, "abstain"),
    ("ߞߎ߲ߠߊ B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("ߛߓߍ ߞ߲ߏ ߁߂", None, None, "abstain"),  # Missing tone
    ("ߛߓߍ ߞ߲߫ߏ ߂߁", None, None, "abstain"),  # Reversed digits
    ("ߛߓߍ ߞ߲߫ߏ 12", None, None, "abstain"),  # ASCII digits
)
PANELS = ((NKO, nko, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, NKO.generation, nko, QUESTIONS)
    raw = "ߒߞߏ߸ ߞ߲߫ߏ ߁߂߹ ߞߺߊ".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)] == ["ߒߞߏ߸ ߞ߲߫ߏ ߁߂߹", "ߞߺߊ"]
        and tuple(documents.words(raw.decode())) == ("ߒߞߏ", "ߞ߲߫ߏ", "߁߂", "ߞߺߊ"),
        "NKo comma, exclamation or canonical tone order",
    )
