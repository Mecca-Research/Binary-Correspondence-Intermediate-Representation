"""Synthetic Tibetan timetables with shad, tsheg and a canonical exclusion."""

from bcir.hosted.training.unicode_profiles import TIBETAN
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def tibetan(epoch):
    opening, flight, train, fare = (
        ("༠༩:༠༠", "༠༨:༣༠", "༡༠:༢༠", "༡༢"),
        ("༡༡:༠༠", "༠༩:༤༥", "༡༢:༥༠", "༡༥"),
    )[epoch]
    return _captures(
        "tibetan",
        (
            f"# བརྡ་ཁྱབ\r\nལྷ་སའི་དཔེ་མཛོད་ཁང ཁང་མིག ༡༢ སྒོ་འབྱེད་དུས {opening}། གནམ་གྲུ (BC17) འཕུར་དུས {flight}།\r\nགཞིས་ཀ་རྩེའི་མོ་ཊ བྱང་སྒོ སྣུམ་འཁོར ༡།",
            f"དུས་ཚོད་རེའུ་མིག\n\nནག་ཆུའི་མེ་འཁོར ཐོན་དུས {train}། སློབ་མའི་འགྲུལ་རིན {fare} སྒོར།\nདྷ་རམ་ས་ལ མེ་ཏོག སྔོན་པོ ཞོགས་པ།",
            "གཞིས་ཀ་རྩེའི་མོ་ཊ ལྷོ་སྒོ སྣུམ་འཁོར ༢།\nདྷ་རམ་ས་ལ སྔོན་པོ མེ་ཏོག དགོང་མོ།",
        ),
    )


QUESTIONS = (
    ("ལྷ་སའི་དཔེ་མཛོད་ཁང ཁང་མིག ༡༢", None, 0, "ལྷ་སའི་དཔེ་མཛོད་ཁང"),
    ("གནམ་གྲུ BC17", None, 0, "(BC17)"),
    ("ནག་ཆུའི་མེ་འཁོར", None, 1, "ནག་ཆུའི"),
    ("སློབ་མའི་འགྲུལ་རིན", None, 1, "སྒོར"),
    ("གཞིས་ཀ་རྩེའི་མོ་ཊ", None, None, "ambiguous"),
    ("གཞིས་ཀ་རྩེའི་མོ་ཊ", "བྱང་སྒོ", 0, "སྣུམ་འཁོར ༡"),
    ("གཞིས་ཀ་རྩེའི་མོ་ཊ", "ལྷོ་སྒོ", 2, "སྣུམ་འཁོར ༢"),
    ("དྷ་རམ་ས་ལ མེ་ཏོག སྔོན་པོ", None, None, "ambiguous"),
    ('དྷ་རམ་ས་ལ "མེ་ཏོག སྔོན་པོ"', None, 1, "དྷ་རམ་ས་ལ"),
    ('དྷ་རམ་ས་ལ "སྔོན་པོ མེ་ཏོག"', None, 2, "དགོང་མོ"),
    ("གཞིས་ཀ་རྩེའི་མོ་ཊ", "ཤར་སྒོ", None, "abstain"),
    ("གནམ་གྲུ B\u042117", None, None, "abstain"),
    ('མེ་འཁོར "ནག་ཆུ"', None, None, "abstain"),
    ('མེ་འཁོར "ཆུའི་ནག"', None, None, "abstain"),
    ("ལྷ་སའི་དཔེ་མཛོད་ཁང ཁང་མིག 12", None, None, "abstain"),
)
PANELS = ((TIBETAN, tibetan, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, TIBETAN.generation, tibetan, QUESTIONS)
    raw = "དྷ་རམ་ས་ལ། ལྷ་ས༎".encode()
    require(
        [p.decode() for _, p in documents._segments(raw)] == ["དྷ་རམ་ས་ལ།", "ལྷ་ས༎"]
        and tuple(documents.words("དྷ་རམ")) == tuple(documents.words("དྷ་རམ"))
        and tuple(documents.words("ལྷ་ས")) == ("ལྷ", "ས"),
        "Tibetan source or canonical spelling",
    )
