"""Constructed Bengali notices. Cite the source spelling even when the query composes."""

from bcir.hosted.training.unicode_profiles import BENGALI
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def bengali(epoch):
    opening, flight, boat, fare = (
        ("০৯:০০", "০৮:৩০", "১০:২০", "১২"),
        ("১১:০০", "০৯:৪৫", "১২:৫০", "১৫"),
    )[epoch]
    return _captures(
        "bengali",
        (
            f"# বিজ্ঞপ্তি\r\nপড়ার কক্ষ ১২ খুলবে {opening} টায়। ফ্লাইট (BC17) ছাড়বে {flight} টায়।\r\nখুলনা রুট উত্তর ঘাট বাস ১।",
            f"সময়সূচি\n\nঢাকা থেকে নৌকা ছাড়বে {boat} টায়। ছাত্র টিকিটের দাম ৳{fare}॥\nদল নীল পাখি সকাল।",
            "খুলনা রুট দক্ষিণ ঘাট বাস ২।\nদল পাখি নীল সন্ধ্যা।",
        ),
    )


QUESTIONS = (
    ("পড়ার কক্ষ ১২", None, 0, "পড়ার কক্ষ"),
    ("ফ্লাইট BC17", None, 0, "(BC17)"),
    ("ঢাকা নৌকা", None, 1, "নৌকা"),
    ("ছাত্র টিকিটের দাম", None, 1, "৳"),
    ("খুলনা রুট", None, None, "ambiguous"),
    ("খুলনা রুট", "উত্তর ঘাট", 0, "বাস ১"),
    ("খুলনা রুট", "দক্ষিণ ঘাট", 2, "বাস ২"),
    ("দল নীল পাখি", None, None, "ambiguous"),
    ('দল "নীল পাখি"', None, 1, "সকাল"),
    ('দল "পাখি নীল"', None, 2, "সন্ধ্যা"),
    ("খুলনা রুট", "পূর্ব ঘাট", None, "abstain"),
    ("ফ্লাইট B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("পডার কক্ষ ১২", None, None, "abstain"),  # Missing nukta
    ("ঢাকা নোকা", None, None, "abstain"),  # O instead of AU
    ("পড়ার কক্ষ 12", None, None, "abstain"),  # ASCII digits
)
PANELS = ((BENGALI, bengali, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, BENGALI.generation, bengali, QUESTIONS)
    # U+09FD separates words within a sentence. The shared dandas end it.
    raw = "ড৽ রায়। কো নৌকা॥ কক্ষ ১২".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)] == ["ড৽ রায়।", "কো নৌকা॥", "কক্ষ ১২"]
        and tuple(documents.words(raw.decode())) == ("ড", "রায়", "কো", "নৌকা", "কক্ষ", "১২"),
        "Bengali abbreviation, danda boundaries or two-part vowels",
    )
