"""Telugu notices with canonical search keys and byte-exact citations."""

from bcir.hosted.training.unicode_profiles import TELUGU
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def telugu(epoch):
    opening, flight, train, fare = (
        ("౦౯:౦౦", "౦౮:౩౦", "౧౦:౨౦", "౧౨"),
        ("౧౧:౦౦", "౦౯:౪౫", "౧౨:౫౦", "౧౫"),
    )[epoch]
    return _captures(
        "telugu",
        (
            f"# ప్రకటన\r\nచైత్ర తెలుగు గ్రంథాలయం గది ౧౨ ఉదయం {opening} గంటలకు తెరుచుకుంటుంది. విమానం (BC17) {flight} గంటలకు బయలుదేరుతుంది.\r\nగుంటూరు మార్గం ఉత్తర ద్వారం బస్సు ౧.",
            f"సమయ పట్టిక\n\nమైత్రి రైలు {train} గంటలకు బయలుదేరుతుంది. విద్యార్థి టికెట్ ధర {fare} రూపాయలు.\nజట్టు నీలి పువ్వు ఉదయం.",
            "గుంటూరు మార్గం దక్షిణ ద్వారం బస్సు ౨.\nజట్టు పువ్వు నీలి సాయంత్రం.",
        ),
    )


QUESTIONS = (
    ("చైత్ర తెలుగు గ్రంథాలయం గది ౧౨", None, 0, "చైత్ర తెలుగు"),
    ("విమానం BC17", None, 0, "(BC17)"),
    ("మైత్రి రైలు", None, 1, "మైత్రి"),
    ("విద్యార్థి టికెట్ ధర", None, 1, "రూపాయలు"),
    ("గుంటూరు మార్గం", None, None, "ambiguous"),
    ("గుంటూరు మార్గం", "ఉత్తర ద్వారం", 0, "బస్సు ౧"),
    ("గుంటూరు మార్గం", "దక్షిణ ద్వారం", 2, "బస్సు ౨"),
    ("జట్టు నీలి పువ్వు", None, None, "ambiguous"),
    ('జట్టు "నీలి పువ్వు"', None, 1, "ఉదయం"),
    ('జట్టు "పువ్వు నీలి"', None, 2, "సాయంత్రం"),
    ("గుంటూరు మార్గం", "తూర్పు ద్వారం", None, "abstain"),
    ("విమానం B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("చైత్ర తెలుగు గరంథాలయం గది ౧౨", None, None, "abstain"),  # Missing virama
    ("మెత్రి రైలు", None, None, "abstain"),  # E instead of AI
    ("చైత్ర తెలుగు గ్రంథాలయం గది 12", None, None, "abstain"),  # ASCII digits
)
PANELS = ((TELUGU, telugu, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, TELUGU.generation, telugu, QUESTIONS)
    raw = "చైత్ర శైలి. మైత్రి రైలు. ౸ ౹ ౺ ౻ ౼ ౽ ౾ ౿".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)]
        == ["చైత్ర శైలి.", "మైత్రి రైలు.", "౸ ౹ ౺ ౻ ౼ ౽ ౾ ౿"]
        and tuple(documents.words(raw.decode())) == ("చైత్ర", "శైలి", "మైత్రి", "రైలు", *"౸౹౺౻౼౽౾౿"),
        "Telugu AI, fraction digits or Tuumu sign",
    )
