"""Constructed Hindi notices with conjuncts, native digits and canonical nukta variants."""

from bcir.hosted.training.unicode_profiles import DEVANAGARI
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def devanagari(epoch):
    opening, flight, bus, price = (
        ("०९:००", "०८:३०", "१०:२०", "१२"),
        ("११:००", "०९:४५", "१२:५०", "१५"),
    )[epoch]
    return _captures(
        "devanagari",
        (
            f"# सूचना\r\nक़िला पुस्तकालय कक्ष १२ में {opening} बजे खुलेगा। उड़ान (BC17) का समय {flight} है।\r\nजयपुर मार्ग उत्तर द्वार पर बस १।",
            f"समय सारणी\n\nदिल्ली से बस {bus} बजे चलेगी। छात्र टिकट का मूल्य {price} रुपये है॥\nकक्षा प्रथम समूह सुबह।",
            "जयपुर मार्ग दक्षिण द्वार पर बस २।\nकक्षा समूह प्रथम शाम।",
        ),
    )


QUESTIONS = (
    ("क़िला पुस्तकालय कक्ष १२", None, 0, "क़िला पुस्तकालय"),
    ("उड़ान BC17", None, 0, "(BC17)"),
    ("दिल्ली बस", None, 1, "दिल्ली से बस"),
    ("छात्र टिकट मूल्य", None, 1, "रुपये"),
    ("जयपुर मार्ग", None, None, "ambiguous"),
    ("जयपुर मार्ग", "उत्तर द्वार", 0, "बस १"),
    ("जयपुर मार्ग", "दक्षिण द्वार", 2, "बस २"),
    ("कक्षा प्रथम समूह", None, None, "ambiguous"),
    ('कक्षा "प्रथम समूह"', None, 1, "सुबह"),
    ('कक्षा "समूह प्रथम"', None, 2, "शाम"),
    ("जयपुर मार्ग", "पूर्व द्वार", None, "abstain"),
    ("उड़ान B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("किला पुस्तकालय कक्ष १२", None, None, "abstain"),  # Missing nukta
    ("क़िला पुस्तकालय ककष १२", None, None, "abstain"),  # Missing virama
    ("क़िला पुस्तकालय कक्ष 12", None, None, "abstain"),  # ASCII digits
)
PANELS = ((DEVANAGARI, devanagari, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, DEVANAGARI.generation, devanagari, QUESTIONS)
    raw = "क़िला। कक्ष १२॥ अगला".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)] == ["क़िला।", "कक्ष १२॥", "अगला"]
        and tuple(documents.words(raw.decode())) == ("क़िला", "कक्ष", "१२", "अगला"),
        "Devanagari danda boundaries or canonical spelling",
    )
