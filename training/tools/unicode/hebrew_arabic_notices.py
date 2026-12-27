"""Offline RTL notices. Retrieval and citations use logical source order throughout."""

from bcir.hosted.training.unicode_profiles import ARABIC, HEBREW
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def hebrew(epoch):
    opening, flight, train, price = (
        ("09:00", "08:30", "10:20", "12"),
        ("11:00", "09:45", "12:50", "15"),
    )[epoch]
    return _captures(
        "hebrew",
        (
            f"# הודעות\r\nספריית ש\u05c1\u05b8לוֹם נפתחת בשעה {opening}׃ "
            f"טיסה (BC17) ממריאה בשעה {flight}.\r\nאוטובוס יפו הצפוני יוצא מהתחנה הראשונה.",
            f"לוח זמנים\n\nהרכבת לחיפה מגיעה בשעה {train}. מחיר הכרטיס הוא {price} שקלים.\n"
            "אולם הר ים פתוח בבוקר.",
            "אוטובוס יפו הדרומי יוצא מהתחנה השנייה.\nאולם ים הר פתוח בערב.",
        ),
    )


def arabic(epoch):
    opening, flight, train, price = (
        ("٠٩:٠٠", "٠٨:٣٠", "١٠:٢٠", "١٢"),
        ("١١:٠٠", "٠٩:٤٥", "١٢:٥٠", "١٥"),
    )[epoch]
    return _captures(
        "arabic",
        (
            f"# إعلانات\r\nتفتح مكتبة ا\u0654ريحا الساعة {opening}؛ "
            f"تقلع رحلة (BC17) الساعة {flight}.\r\nحافلة يافا الشمالية تغادر من المحطة الأولى.",
            f"جدول المواعيد\n\nيصل قطار دِمَشْق الساعة {train}۔ ثمن التذكرة {price} دينارًا.\n"
            "قاعة نور البحر مفتوحة صباحًا.",
            "حافلة يافا الجنوبية تغادر من المحطة الثانية.\nقاعة البحر نور مفتوحة مساءً.",
        ),
    )


HEBREW_QUERIES = (
    ("ספריית ש\u05b8\u05c1לוֹם נפתחת", None, 0, "ש\u05c1\u05b8לוֹם"),
    ("טיסה BC17 ממריאה", None, 0, "(BC17)"),
    ("הרכבת לחיפה מגיעה", None, 1, "לחיפה"),
    ("מחיר הכרטיס", None, 1, "שקלים"),
    ("אוטובוס יפו", None, None, "ambiguous"),
    ("אוטובוס יפו", "הצפוני", 0, "הראשונה"),
    ("אוטובוס יפו", "הדרומי", 2, "השנייה"),
    ("אולם הר ים", None, None, "ambiguous"),
    ('אולם "הר ים"', None, 1, "בבוקר"),
    ('אולם "ים הר"', None, 2, "בערב"),
    ("אוטובוס יפו", "המערבי", None, "abstain"),
    ("טיסה B\u042117 ממריאה", None, None, "abstain"),  # Cyrillic ES
    ("טיסה BC17 לא ממריאה", None, None, "abstain"),
    ("ספריית שָׁלוֹם נסגרת", None, None, "abstain"),
    ("הנחה בכרטיס", None, None, "abstain"),
)
ARABIC_QUERIES = (
    ("تفتح مكتبة أريحا؟", None, 0, "ا\u0654ريحا"),
    ("تقلع رحلة BC17", None, 0, "(BC17)"),
    ("يصل قطار دِمَشْق", None, 1, "دِمَشْق"),
    ("ثمن التذكرة", None, 1, "دينارًا"),
    ("حافلة يافا", None, None, "ambiguous"),
    ("حافلة يافا", "الشمالية", 0, "الأولى"),
    ("حافلة يافا", "الجنوبية", 2, "الثانية"),
    ("قاعة نور البحر", None, None, "ambiguous"),
    ('قاعة "نور البحر"', None, 1, "صباحًا"),
    ('قاعة "البحر نور"', None, 2, "مساءً"),
    ("حافلة يافا", "الغربية", None, "abstain"),
    ("تقلع رحلة B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("لا تقلع رحلة BC17", None, None, "abstain"),
    ("تغلق مكتبة أريحا", None, None, "abstain"),
    ("خصم التذكرة", None, None, "abstain"),
)
PANELS = ((HEBREW, hebrew, HEBREW_QUERIES), (ARABIC, arabic, ARABIC_QUERIES))


def check(directory):
    for spec, sample, queries in PANELS:
        document_checks.check_notices(directory / sample.__name__, spec.generation, sample, queries)
    for mark in "׃؛؟۔":
        raw = ("שלום" + mark + " مرحبا").encode()
        require(
            [s.decode() for _, s in documents._segments(raw)] == ["שלום" + mark, "مرحبا"],
            "RTL source separator",
        )
    require(tuple(documents.words("أين، متى؟")) == ("أين", "متى"), "Arabic punctuation")
    require(tuple(documents.words("דָם")) != tuple(documents.words("דם")), "lost Hebrew vowel")
    require(tuple(documents.words("عَلَم")) != tuple(documents.words("عِلْم")), "lost Arabic vowel")
