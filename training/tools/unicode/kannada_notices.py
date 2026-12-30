"""Kannada notices with recursive vowel composition and byte-exact citations."""

from bcir.hosted.training.unicode_profiles import KANNADA
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def kannada(epoch):
    opening, flight, train, fare = (
        ("೦೯:೦೦", "೦೮:೩೦", "೧೦:೨೦", "೧೨"),
        ("೧೧:೦೦", "೦೯:೪೫", "೧೨:೫೦", "೧೫"),
    )[epoch]
    return _captures(
        "kannada",
        (
            f"# ಸೂಚನೆ\r\nಕೋಲಾರ ಕನ್ನಡ ಗ್ರಂಥಾಲಯ ಕೊಠಡಿ ೧೨ ಬೆಳಿಗ್ಗೆ {opening} ಗಂಟೆಗೆ ತೆರೆಯುತ್ತದೆ. ವಿಮಾನ (BC17) {flight} ಗಂಟೆಗೆ ಹೊರಡುತ್ತದೆ.\r\nಮಂಡ್ಯ ಮಾರ್ಗ ಉತ್ತರ ದ್ವಾರ ಬಸ್ ೧.",
            f"ವೇಳಾಪಟ್ಟಿ\n\nಮೈಸೂರು ರೈಲು {train} ಗಂಟೆಗೆ ಹೊರಡುತ್ತದೆ. ವಿದ್ಯಾರ್ಥಿ ಟಿಕೆಟ್ ದರ {fare} ರೂಪಾಯಿ.\nತಂಡ ನೀಲಿ ಹೂವು ಬೆಳಿಗ್ಗೆ.",
            "ಮಂಡ್ಯ ಮಾರ್ಗ ದಕ್ಷಿಣ ದ್ವಾರ ಬಸ್ ೨.\nತಂಡ ಹೂವು ನೀಲಿ ಸಂಜೆ.",
        ),
    )


QUESTIONS = (
    ("ಕೋಲಾರ ಕನ್ನಡ ಗ್ರಂಥಾಲಯ ಕೊಠಡಿ ೧೨", None, 0, "ಕೋಲಾರ ಕನ್ನಡ"),
    ("ವಿಮಾನ BC17", None, 0, "(BC17)"),
    ("ಮೈಸೂರು ರೈಲು", None, 1, "ಮೈಸೂರು"),
    ("ವಿದ್ಯಾರ್ಥಿ ಟಿಕೆಟ್ ದರ", None, 1, "ರೂಪಾಯಿ"),
    ("ಮಂಡ್ಯ ಮಾರ್ಗ", None, None, "ambiguous"),
    ("ಮಂಡ್ಯ ಮಾರ್ಗ", "ಉತ್ತರ ದ್ವಾರ", 0, "ಬಸ್ ೧"),
    ("ಮಂಡ್ಯ ಮಾರ್ಗ", "ದಕ್ಷಿಣ ದ್ವಾರ", 2, "ಬಸ್ ೨"),
    ("ತಂಡ ನೀಲಿ ಹೂವು", None, None, "ambiguous"),
    ('ತಂಡ "ನೀಲಿ ಹೂವು"', None, 1, "ಬೆಳಿಗ್ಗೆ"),
    ('ತಂಡ "ಹೂವು ನೀಲಿ"', None, 2, "ಸಂಜೆ"),
    ("ಮಂಡ್ಯ ಮಾರ್ಗ", "ಪೂರ್ವ ದ್ವಾರ", None, "abstain"),
    ("ವಿಮಾನ B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("ಕೋಲಾರ ಕನನಡ ಗ್ರಂಥಾಲಯ ಕೊಠಡಿ ೧೨", None, None, "abstain"),  # Missing virama
    ("ಕೊಲಾರ ಕನ್ನಡ ಗ್ರಂಥಾಲಯ ಕೊಠಡಿ ೧೨", None, None, "abstain"),  # O instead of OO
    ("ಕೋಲಾರ ಕನ್ನಡ ಗ್ರಂಥಾಲಯ ಕೊಠಡಿ 12", None, None, "abstain"),  # ASCII digits
)
PANELS = ((KANNADA, kannada, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, KANNADA.generation, kannada, QUESTIONS)
    raw = "ಕೀರ್ತಿ ಸೇತುವೆ. ಮೈಸೂರು ಕೊಡಗು. ಕೋಲಾರ ಕೋಲಾರ ಕೋಲಾರ.".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)]
        == ["ಕೀರ್ತಿ ಸೇತುವೆ.", "ಮೈಸೂರು ಕೊಡಗು.", "ಕೋಲಾರ ಕೋಲಾರ ಕೋಲಾರ."]
        and tuple(documents.words(raw.decode()))
        == ("ಕೀರ್ತಿ", "ಸೇತುವೆ", "ಮೈಸೂರು", "ಕೊಡಗು", "ಕೋಲಾರ", "ಕೋಲಾರ", "ಕೋಲಾರ"),
        "Kannada vowel composition or source boundaries",
    )
