"""Two revisions of constructed Thaana labels with dependent vowels and sukun."""

from bcir.hosted.training.unicode_profiles import THAANA
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def thaana(epoch):
    opening, flight, ferry, price = (
        ("09:00", "08:30", "10:20", "12"),
        ("11:00", "09:45", "12:50", "15"),
    )[epoch]
    return _captures(
        "thaana",
        (
            f"# ޚަބަރު\r\nލައިބްރަރީ މާލެ {opening}. ފްލައިޓް (BC17) {flight}.\r\nބަނދަރު މާލެ އުތުރު ޖެޓީ 1.",
            f"ވަގުތު\n\nފެރީ އައްޑޫ {ferry}. ޓިކެޓު އަގު {price} ރުފިޔާ.\nގެ އިރު ހަނދު ހެނދުނު.",
            "ބަނދަރު މާލެ ދެކުނު ޖެޓީ 2.\nގެ ހަނދު އިރު ހަވީރު.",
        ),
    )


QUESTIONS = (
    ("ލައިބްރަރީ މާލެ", None, 0, "ލައިބްރަރީ މާލެ"),
    ("ފްލައިޓް BC17", None, 0, "(BC17)"),
    ("ފެރީ އައްޑޫ", None, 1, "އައްޑޫ"),
    ("ޓިކެޓު އަގު", None, 1, "ރުފިޔާ"),
    ("ބަނދަރު މާލެ", None, None, "ambiguous"),
    ("ބަނދަރު މާލެ", "އުތުރު", 0, "ޖެޓީ 1"),
    ("ބަނދަރު މާލެ", "ދެކުނު", 2, "ޖެޓީ 2"),
    ("ގެ އިރު ހަނދު", None, None, "ambiguous"),
    ('ގެ "އިރު ހަނދު"', None, 1, "ހެނދުނު"),
    ('ގެ "ހަނދު އިރު"', None, 2, "ހަވީރު"),
    ("ބަނދަރު މާލެ", "ހުޅަނގު", None, "abstain"),
    ("ފްލައިޓް B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("ފްލައިޓް BC17 ނޫން", None, None, "abstain"),
    ("ލައިބްރަރީ މަލެ", None, None, "abstain"),  # Short vowel
    ("ފެރީ އައޑޫ", None, None, "abstain"),  # Missing sukun
)
PANELS = ((THAANA, thaana, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, THAANA.generation, thaana, QUESTIONS)
    require(
        tuple(documents.words("މަލެ މާލެ އައޑޫ އައްޑޫ")) == ("މަލެ", "މާލެ", "އައޑޫ", "އައްޑޫ"),
        "Thaana search keys",
    )
