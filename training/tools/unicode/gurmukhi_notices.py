"""Constructed Punjabi notices with Gurmukhi source spans, qualifiers and literal digits."""

from bcir.hosted.training.unicode_profiles import GURMUKHI
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def gurmukhi(epoch):
    opening, flight, train, fare = (
        ("੦੯:੦੦", "੦੮:੩੦", "੧੦:੨੦", "੧੨"),
        ("੧੧:੦੦", "੦੯:੪੫", "੧੨:੫੦", "੧੫"),
    )[epoch]
    return _captures(
        "gurmukhi",
        (
            f"# ਸੂਚਨਾ\r\nਅਖ਼ਬਾਰ ਕਾਊਂਟਰ ੧੨ ਸਵੇਰੇ {opening} ਵਜੇ ਖੁੱਲ੍ਹੇਗਾ। ਉਡਾਣ (BC17) {flight} ਵਜੇ ਰਵਾਨਾ ਹੋਵੇਗੀ।\r\nਲੁਧਿਆਣਾ ਰੂਟ ਉੱਤਰੀ ਅੱਡਾ ਬੱਸ ੧।",
            f"ਸਮਾਂ ਸਾਰਣੀ\n\nਅੰਮ੍ਰਿਤਸਰ ਤੋਂ ਰੇਲ ਗੱਡੀ {train} ਵਜੇ ਚੱਲੇਗੀ। ਬੱਚਿਆਂ ਦੀ ਟਿਕਟ ਦਾ ਮੁੱਲ ₹{fare}॥\nਟੀਮ ਨੀਲਾ ਪੰਛੀ ਸਵੇਰੇ।",
            "ਲੁਧਿਆਣਾ ਰੂਟ ਦੱਖਣੀ ਅੱਡਾ ਬੱਸ ੨।\nਟੀਮ ਪੰਛੀ ਨੀਲਾ ਸ਼ਾਮ ਨੂੰ।",
        ),
    )


QUESTIONS = (
    ("ਅਖ਼ਬਾਰ ਕਾਊਂਟਰ ੧੨", None, 0, "ਅਖ਼ਬਾਰ ਕਾਊਂਟਰ"),
    ("ਉਡਾਣ BC17", None, 0, "(BC17)"),
    ("ਅੰਮ੍ਰਿਤਸਰ ਰੇਲ ਗੱਡੀ", None, 1, "ਅੰਮ੍ਰਿਤਸਰ"),
    ("ਬੱਚਿਆਂ ਦੀ ਟਿਕਟ", None, 1, "₹"),
    ("ਲੁਧਿਆਣਾ ਰੂਟ", None, None, "ambiguous"),
    ("ਲੁਧਿਆਣਾ ਰੂਟ", "ਉੱਤਰੀ ਅੱਡਾ", 0, "ਬੱਸ ੧"),
    ("ਲੁਧਿਆਣਾ ਰੂਟ", "ਦੱਖਣੀ ਅੱਡਾ", 2, "ਬੱਸ ੨"),
    ("ਟੀਮ ਨੀਲਾ ਪੰਛੀ", None, None, "ambiguous"),
    ('ਟੀਮ "ਨੀਲਾ ਪੰਛੀ"', None, 1, "ਸਵੇਰੇ"),
    ('ਟੀਮ "ਪੰਛੀ ਨੀਲਾ"', None, 2, "ਸ਼ਾਮ"),
    ("ਲੁਧਿਆਣਾ ਰੂਟ", "ਪੂਰਬੀ ਅੱਡਾ", None, "abstain"),
    ("ਉਡਾਣ B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("ਅਖਬਾਰ ਕਾਊਂਟਰ ੧੨", None, None, "abstain"),  # Missing nukta
    ("ਬਚਿਆਂ ਦੀ ਟਿਕਟ", None, None, "abstain"),  # Missing addak
    ("ਅਖ਼ਬਾਰ ਕਾਊਂਟਰ 12", None, None, "abstain"),  # ASCII digits
)
PANELS = ((GURMUKHI, gurmukhi, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, GURMUKHI.generation, gurmukhi, QUESTIONS)
    raw = "ਡਾ੶ ਸਿੰਘ। ਪੱਕਾ ਰੰਗ॥ ਕਮਰਾ ੧੨".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)]
        == ["ਡਾ੶ ਸਿੰਘ।", "ਪੱਕਾ ਰੰਗ॥", "ਕਮਰਾ ੧੨"]
        and tuple(documents.words(raw.decode())) == ("ਡਾ", "ਸਿੰਘ", "ਪੱਕਾ", "ਰੰਗ", "ਕਮਰਾ", "੧੨"),
        "Gurmukhi abbreviation, danda boundaries or addak",
    )
