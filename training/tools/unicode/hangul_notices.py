"""Synthetic Korean timetables. Retrieve NFC keys and cite the original Jamo bytes."""

from bcir.hosted.training.unicode_profiles import HANGUL
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require

# 서울 and 부산, deliberately spelled with conjoining Jamo.
SEOUL = "\u1109\u1165\u110b\u116e\u11af"
BUSAN = "\u1107\u116e\u1109\u1161\u11ab"


def hangul(epoch):
    opening, flight, train, fare = (
        ("09:00", "08:30", "10:20", "1200"),
        ("11:00", "09:45", "12:50", "1500"),
    )[epoch]
    return _captures(
        "hangul",
        (
            f"# 공지\r\n{SEOUL} 도서관 12호 개관 시간 {opening}시.\r\n인천 항공편 (BC17) 출발 시간 {flight}.\r\n수원 버스 북문 1번 승강장.",
            f"시간표\n\n부산 열차 도착 시간 {train}.\n학생 요금 {fare}원.\n한강 문화 회관 오전 공연.",
            "수원 버스 남문 2번 승강장.\n한강 회관 문화 저녁 공연.",
        ),
    )


QUESTIONS = (
    ("서울 도서관 12호", None, 0, SEOUL),
    ("인천 항공편 BC17", None, 0, "(BC17)"),
    (BUSAN + " 열차", None, 1, "부산"),
    ("학생 요금", None, 1, "학생 요금"),
    ("수원 버스", None, None, "ambiguous"),
    ("수원 버스", "북문", 0, "1번 승강장"),
    ("수원 버스", "남문", 2, "2번 승강장"),
    ("한강 문화 회관", None, None, "ambiguous"),
    ('한강 "문화 회관"', None, 1, "오전 공연"),
    ('한강 "회관 문화"', None, 2, "저녁 공연"),
    ("수원 버스", "동문", None, "abstain"),
    ("인천 항공편 B\u042117", None, None, "abstain"),
    ('부산 "열차 출발"', None, None, "abstain"),
    ('서울 "도서관 서울"', None, None, "abstain"),
    ("ㅅㅓ울 도서관 12호", None, None, "abstain"),
)
PANELS = ((HANGUL, hangul, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, HANGUL.generation, hangul, QUESTIONS)
    require(
        tuple(documents.words(SEOUL + " " + BUSAN)) == ("서울", "부산")
        and tuple(documents.words("ㅅㅓ울")) != ("서울",),
        "conjoining and compatibility Jamo must retain distinct NFC behavior",
    )
