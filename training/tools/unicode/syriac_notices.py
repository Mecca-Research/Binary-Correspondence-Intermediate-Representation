"""Constructed Syriac labels in two revisions of an offline timetable."""

from bcir.hosted.training.unicode_profiles import SYRIAC
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def syriac(epoch):
    opening, flight, train, price = (
        ("09:00", "08:30", "10:20", "12"),
        ("11:00", "09:45", "12:50", "15"),
    )[epoch]
    return _captures(
        "syriac",
        (
            f"# ܝܕܥܬܐ\r\nܒܝܬ ܟܬܒ̈ܐ ܒ\u0730\u0731ܐ {opening}܁ "
            f"ܛܝܪܐ (BC17) {flight}܂\r\nܐܘܪܚܐ ܕܐܘܪܗܝ ܓܪܒܝܐ ܬܪܥܐ ܩܕܡܝܐ܁",
            f"ܙܒܢܐ\n\nܩܛܪܐ ܕܢܨܝܒܝܢ {train}܀ ܛܝܡܐ ܕܦܬܩܐ {price} ܙܘܙ̈ܐ܁\nܒܝܬ ܫܡܫܐ ܘܪܕܐ ܒܨܦܪܐ܁",
            "ܐܘܪܚܐ ܕܐܘܪܗܝ ܬܝܡܢܝܐ ܬܪܥܐ ܬܪܝܢܐ܁\nܒܝܬ ܘܪܕܐ ܫܡܫܐ ܒܪܡܫܐ܁",
        ),
    )


QUESTIONS = (
    ("ܒܝܬ ܟܬܒ̈ܐ ܒ\u0731\u0730ܐ", None, 0, "ܒ\u0730\u0731ܐ"),
    ("ܛܝܪܐ BC17", None, 0, "(BC17)"),
    ("ܩܛܪܐ ܕܢܨܝܒܝܢ", None, 1, "ܕܢܨܝܒܝܢ"),
    ("ܛܝܡܐ ܕܦܬܩܐ", None, 1, "ܙܘܙ̈ܐ"),
    ("ܐܘܪܚܐ ܕܐܘܪܗܝ", None, None, "ambiguous"),
    ("ܐܘܪܚܐ ܕܐܘܪܗܝ", "ܓܪܒܝܐ", 0, "ܩܕܡܝܐ"),
    ("ܐܘܪܚܐ ܕܐܘܪܗܝ", "ܬܝܡܢܝܐ", 2, "ܬܪܝܢܐ"),
    ("ܒܝܬ ܫܡܫܐ ܘܪܕܐ", None, None, "ambiguous"),
    ('ܒܝܬ "ܫܡܫܐ ܘܪܕܐ"', None, 1, "ܒܨܦܪܐ"),
    ('ܒܝܬ "ܘܪܕܐ ܫܡܫܐ"', None, 2, "ܒܪܡܫܐ"),
    ("ܐܘܪܚܐ ܕܐܘܪܗܝ", "ܡܥܪܒܝܐ", None, "abstain"),
    ("ܛܝܪܐ B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("ܠܐ ܛܝܪܐ BC17", None, None, "abstain"),
    ("ܒܝܬ ܟܬܒ̈ܐ ܒܐ", None, None, "abstain"),
    ("ܛܝܡܐ ܕܠܚܡܐ", None, None, "abstain"),
)
PANELS = ((SYRIAC, syriac, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, SYRIAC.generation, syriac, QUESTIONS)
    for mark in "܀܁܂":
        raw = ("ܒ" + mark + " ܐ").encode()
        require(
            [s.decode() for _, s in documents._segments(raw)] == ["ܒ" + mark, "ܐ"]
            and tuple(documents.words(raw.decode())) == ("ܒ", "ܐ"),
            "Syriac terminator",
        )
    require(tuple(documents.words("ܒ݀")) != tuple(documents.words("ܒ݁")), "confusable mark folded")
