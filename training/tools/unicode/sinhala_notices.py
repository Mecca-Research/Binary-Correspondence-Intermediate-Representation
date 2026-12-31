"""Sinhala timetables with recursive vowel normalization and original byte citations."""

from bcir.hosted.training.unicode_profiles import SINHALA
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def sinhala(epoch):
    opening, flight, train, fare = (
        ("෦෯:෦෦", "෦෮:෩෦", "෧෦:෨෦", "෧෨"),
        ("෧෧:෦෦", "෦෯:෪෫", "෧෨:෫෦", "෧෫"),
    )[epoch]
    return _captures(
        "sinhala",
        (
            f"# නිවේදනය\r\nකොළඹ මහජන පුස්තකාලයේ ශාලා අංක ෧෨ උදේ {opening} ට විවෘත වේ. ගුවන් යානය (BC17) {flight} ට පිටත් වේ.\r\nගාල්ල මාර්ගය උතුරු දොරටුව බස් ෧.",
            f"කාලසටහන\n\nකෝට්ටේ දුම්රිය {train} ට පිටත් වේ. ශිෂ්‍ය ප්‍රවේශපත් ගාස්තුව රුපියල් {fare} කි.\nකණ්ඩායම නිල් මල උදේ.",
            "ගාල්ල මාර්ගය දකුණු දොරටුව බස් ෨.\nකණ්ඩායම මල නිල් සවස.",
        ),
    )


QUESTIONS = (
    ("කොළඹ මහජන පුස්තකාලයේ ශාලා අංක ෧෨", None, 0, "කොළඹ මහජන"),
    ("ගුවන් යානය BC17", None, 0, "(BC17)"),
    ("කෝට්ටේ දුම්රිය", None, 1, "කෝට්ටේ"),
    ("ශිෂ්‍ය ප්‍රවේශපත් ගාස්තුව", None, 1, "රුපියල්"),
    ("ගාල්ල මාර්ගය", None, None, "ambiguous"),
    ("ගාල්ල මාර්ගය", "උතුරු දොරටුව", 0, "බස් ෧"),
    ("ගාල්ල මාර්ගය", "දකුණු දොරටුව", 2, "බස් ෨"),
    ("කණ්ඩායම නිල් මල", None, None, "ambiguous"),
    ('කණ්ඩායම "නිල් මල"', None, 1, "උදේ"),
    ('කණ්ඩායම "මල නිල්"', None, 2, "සවස"),
    ("ගාල්ල මාර්ගය", "නැගෙනහිර දොරටුව", None, "abstain"),
    ("ගුවන් යානය B\u042117", None, None, "abstain"),
    ("කෝටටේ දුම්රිය", None, None, "abstain"),
    ("කොට්ටේ දුම්රිය", None, None, "abstain"),
    ("කොළඹ මහජන පුස්තකාලයේ ශාලා අංක 12", None, None, "abstain"),
)
PANELS = ((SINHALA, sinhala, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, SINHALA.generation, sinhala, QUESTIONS)
    raw = "කොළඹ කෝට්ටේ. කේ කෞ. ෴".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)] == ["කොළඹ කෝට්ටේ.", "කේ කෞ.", "෴"]
        and tuple(documents.words(raw.decode())) == ("කොළඹ", "කෝට්ටේ", "කේ", "කෞ", "෴"),
        "Sinhala vowel signs or original byte ranges",
    )
