"""Tamil notices with canonical search keys and byte-exact citations."""

from bcir.hosted.training.unicode_profiles import TAMIL
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def tamil(epoch):
    opening, flight, train, fare = (
        ("௦௯:௦௦", "௦௮:௩௦", "௧௦:௨௦", "௧௨"),
        ("௧௧:௦௦", "௦௯:௪௫", "௧௨:௫௦", "௧௫"),
    )[epoch]
    return _captures(
        "tamil",
        (
            f"# அறிவிப்பு\r\nஔவை தமிழ் நூலகம் அறை ௧௨ காலை {opening} மணிக்குத் திறக்கும். விமானம் (BC17) {flight} மணிக்குப் புறப்படும்.\r\nமதுரை வழி வடக்கு வாசல் பேருந்து ௧.",
            f"கால அட்டவணை\n\nகோவை ரயில் {train} மணிக்குப் புறப்படும். மாணவர் பயணச்சீட்டு விலை ௹{fare}.\nஅணி நீல மலர் காலை.",
            "மதுரை வழி தெற்கு வாசல் பேருந்து ௨.\nஅணி மலர் நீல மாலை.",
        ),
    )


QUESTIONS = (
    ("ஔவை தமிழ் நூலகம் அறை ௧௨", None, 0, "ஔவை தமிழ்"),
    ("விமானம் BC17", None, 0, "(BC17)"),
    ("கோவை ரயில்", None, 1, "கோவை"),
    ("மாணவர் பயணச்சீட்டு விலை", None, 1, "௹"),
    ("மதுரை வழி", None, None, "ambiguous"),
    ("மதுரை வழி", "வடக்கு வாசல்", 0, "பேருந்து ௧"),
    ("மதுரை வழி", "தெற்கு வாசல்", 2, "பேருந்து ௨"),
    ("அணி நீல மலர்", None, None, "ambiguous"),
    ('அணி "நீல மலர்"', None, 1, "காலை"),
    ('அணி "மலர் நீல"', None, 2, "மாலை"),
    ("மதுரை வழி", "கிழக்கு வாசல்", None, "abstain"),
    ("விமானம் B\u042117", None, None, "abstain"),  # Cyrillic ES
    ("ஔவை தமிழ நூலகம் அறை ௧௨", None, None, "abstain"),  # Missing pulli
    ("கொவை ரயில்", None, None, "abstain"),  # O instead of OO
    ("ஔவை தமிழ் நூலகம் அறை 12", None, None, "abstain"),  # ASCII digits
)
PANELS = ((TAMIL, tamil, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, TAMIL.generation, tamil, QUESTIONS)
    raw = "ஔவை கொடி. கோவை கௌரி. ௰ ௱ ௲ ௹".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)]
        == ["ஔவை கொடி.", "கோவை கௌரி.", "௰ ௱ ௲ ௹"]
        and tuple(documents.words(raw.decode())) == ("ஔவை", "கொடி", "கோவை", "கௌரி", *"௰௱௲௹"),
        "Tamil vowel composition, numbers or rupee sign",
    )
