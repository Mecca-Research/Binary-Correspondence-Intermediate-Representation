"""Constructed Gujarati notices with original citations across canonical reordering."""

from bcir.hosted.training.unicode_profiles import GUJARATI
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def gujarati(epoch):
    opening, flight, train, fare = (
        ("૦૯:૦૦", "૦૮:૩૦", "૧૦:૨૦", "૧૨"),
        ("૧૧:૦૦", "૦૯:૪૫", "૧૨:૫૦", "૧૫"),
    )[epoch]
    return _captures(
        "gujarati",
        (
            f"# સૂચના\r\nકૉલેજનો વર્ગખંડ ૧૨ સવારે {opening} વાગ્યે ખૂલશે। ફ્લાઇટ (BC17) {flight} વાગ્યે ઊપડશે।\r\nસુરત માર્ગ ઉત્તર દ્વાર બસ ૧।",
            f"સમયપત્રક\n\nકોડ ક\u0acd\u0abcષ માટે ટ્રેન {train} વાગ્યે ઊપડશે। વિદ્યાર્થી ટિકિટનું ભાડું ૱{fare}॥\nટીમ નીલ કમળ સવારે।",
            "સુરત માર્ગ દક્ષિણ દ્વાર બસ ૨।\nટીમ કમળ નીલ સાંજે।",
        ),
    )


QUESTIONS = (
    ("કૉલેજનો વર્ગખંડ ૧૨", None, 0, "કૉલેજનો વર્ગખંડ"),
    ("ફ્લાઇટ BC17", None, 0, "(BC17)"),
    ("કોડ ક\u0abc\u0acdષ", None, 1, "ક\u0acd\u0abcષ"),
    ("વિદ્યાર્થી ટિકિટનું ભાડું", None, 1, "૱"),
    ("સુરત માર્ગ", None, None, "ambiguous"),
    ("સુરત માર્ગ", "ઉત્તર દ્વાર", 0, "બસ ૧"),
    ("સુરત માર્ગ", "દક્ષિણ દ્વાર", 2, "બસ ૨"),
    ("ટીમ નીલ કમળ", None, None, "ambiguous"),
    ('ટીમ "નીલ કમળ"', None, 1, "સવારે"),
    ('ટીમ "કમળ નીલ"', None, 2, "સાંજે"),
    ("સુરત માર્ગ", "પૂર્વ દ્વાર", None, "abstain"),
    ("ફ્લાઇટ B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("કોડ ક્ષ", None, None, "abstain"),  # Missing nukta
    ("કોલેજનો વર્ગખંડ ૧૨", None, None, "abstain"),  # O in place of candra O
    ("કૉલેજનો વર્ગખંડ 12", None, None, "abstain"),  # ASCII digits
)
PANELS = ((GUJARATI, gujarati, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, GUJARATI.generation, gujarati, QUESTIONS)
    raw = "ડા૰ શાહ। જ્ઞાન કેન્દ્ર॥ કક્ષ ૧૨".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)]
        == ["ડા૰ શાહ।", "જ્ઞાન કેન્દ્ર॥", "કક્ષ ૧૨"]
        and tuple(documents.words(raw.decode())) == ("ડા", "શાહ", "જ્ઞાન", "કેન્દ્ર", "કક્ષ", "૧૨"),
        "Gujarati abbreviation, danda or conjunct terms",
    )
