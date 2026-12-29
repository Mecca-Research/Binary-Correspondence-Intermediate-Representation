"""Constructed Odia notices. Canonical queries must cite the original UTF-8 spelling."""

from bcir.hosted.training.unicode_profiles import ODIA
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def odia(epoch):
    opening, flight, boat, fare = (
        ("୦୯:୦୦", "୦୮:୩୦", "୧୦:୨୦", "୧୨"),
        ("୧୧:୦୦", "୦୯:୪୫", "୧୨:୫୦", "୧୫"),
    )[epoch]
    return _captures(
        "odia",
        (
            f"# ସୂଚନା\r\nଓଡ଼ିଆ ପାଠାଗାର କକ୍ଷ ୧୨ ସକାଳ {opening}ରେ ଖୋଲିବ। ବିମାନ (BC17) {flight}ରେ ଛାଡ଼ିବ।\r\nପୁରୀ ମାର୍ଗ ଉତ୍ତର ଦ୍ୱାର ବସ୍ ୧।",
            f"ସମୟସୂଚୀ\n\nଚିଲିକା ନୌକା {boat}ରେ ଛାଡ଼ିବ। ଛାତ୍ର ଟିକେଟ ମୂଲ୍ୟ {fare} ଟଙ୍କା॥\nଦଳ ନୀଳ ପଦ୍ମ ସକାଳ।",
            "ପୁରୀ ମାର୍ଗ ଦକ୍ଷିଣ ଦ୍ୱାର ବସ୍ ୨।\nଦଳ ପଦ୍ମ ନୀଳ ସନ୍ଧ୍ୟା।",
        ),
    )


QUESTIONS = (
    ("ଓଡ଼ିଆ ପାଠାଗାର କକ୍ଷ ୧୨ ଖୋଲିବ", None, 0, "ଓଡ଼ିଆ ପାଠାଗାର"),
    ("ବିମାନ BC17", None, 0, "(BC17)"),
    ("ଚିଲିକା ନୌକା", None, 1, "ନୌକା"),
    ("ଛାତ୍ର ଟିକେଟ ମୂଲ୍ୟ", None, 1, "ଟଙ୍କା"),
    ("ପୁରୀ ମାର୍ଗ", None, None, "ambiguous"),
    ("ପୁରୀ ମାର୍ଗ", "ଉତ୍ତର ଦ୍ୱାର", 0, "ବସ୍ ୧"),
    ("ପୁରୀ ମାର୍ଗ", "ଦକ୍ଷିଣ ଦ୍ୱାର", 2, "ବସ୍ ୨"),
    ("ଦଳ ନୀଳ ପଦ୍ମ", None, None, "ambiguous"),
    ('ଦଳ "ନୀଳ ପଦ୍ମ"', None, 1, "ସକାଳ"),
    ('ଦଳ "ପଦ୍ମ ନୀଳ"', None, 2, "ସନ୍ଧ୍ୟା"),
    ("ପୁରୀ ମାର୍ଗ", "ପୂର୍ବ ଦ୍ୱାର", None, "abstain"),
    ("ବିମାନ B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("ଓଡିଆ ପାଠାଗାର କକ୍ଷ ୧୨ ଖୋଲିବ", None, None, "abstain"),  # Missing nukta
    ("ଚିଲିକା ନୋକା", None, None, "abstain"),  # O instead of AU
    ("ଓଡ଼ିଆ ପାଠାଗାର କକ୍ଷ 12 ଖୋଲିବ", None, None, "abstain"),  # ASCII digits
)
PANELS = ((ODIA, odia, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, ODIA.generation, odia, QUESTIONS)
    # Keep ISSHAR and the fractions as literal search terms.
    raw = "୰ ଗୋପାଳ। ବୈଠକ ନୌକା॥ ଭାଗ ୲ ୳ ୴ ୵ ୶ ୷".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)]
        == ["୰ ଗୋପାଳ।", "ବୈଠକ ନୌକା॥", "ଭାଗ ୲ ୳ ୴ ୵ ୶ ୷"]
        and tuple(documents.words(raw.decode())) == ("୰", "ଗୋପାଳ", "ବୈଠକ", "ନୌକା", "ଭାଗ", *"୲୳୴୵୶୷"),
        "Odia vowel signs, dandas, ISSHAR or fractional terms",
    )
