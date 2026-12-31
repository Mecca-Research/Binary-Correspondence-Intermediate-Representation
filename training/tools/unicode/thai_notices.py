"""Thai timetable fixtures. NFC orders marks and leaves SARA AM distinct."""

from bcir.hosted.training.unicode_profiles import THAI
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def thai(epoch):
    opening, flight, train, fare = (
        ("๐๙:๐๐", "๐๘:๓๐", "๑๐:๒๐", "๑๒"),
        ("๑๑:๐๐", "๐๙:๔๕", "๑๒:๕๐", "๑๕"),
    )[epoch]
    return _captures(
        "thai",
        (
            f"# ประกาศ\r\nห้องสมุดกรุงเทพ ห้อง ๑๒ เปิดเวลา {opening} น. เที่ยวบิน (BC17) ออกเวลา {flight} น.\r\nรถสายเชียงใหม่ ประตูเหนือ รถ ๑.",
            f"ตารางเวลา\n\nรถไฟไปท่าน้ำ ออกเวลา {train} น. ค่าโดยสารนักเรียน {fare} บาท.\nกลุ่ม ดอกไม้ สีฟ้า เช้า.",
            "รถสายเชียงใหม่ ประตูใต้ รถ ๒.\nกลุ่ม สีฟ้า ดอกไม้ เย็น.",
        ),
    )


QUESTIONS = (
    ("ห้องสมุดกรุงเทพ ห้อง ๑๒", None, 0, "ห้องสมุดกรุงเทพ"),
    ("เที่ยวบิน BC17", None, 0, "(BC17)"),
    ("รถไฟไปท่าน้ำ", None, 1, "ท่าน้ำ"),
    ("ค่าโดยสารนักเรียน", None, 1, "บาท"),
    ("รถสายเชียงใหม่", None, None, "ambiguous"),
    ("รถสายเชียงใหม่", "ประตูเหนือ", 0, "รถ ๑"),
    ("รถสายเชียงใหม่", "ประตูใต้", 2, "รถ ๒"),
    ("กลุ่ม ดอกไม้ สีฟ้า", None, None, "ambiguous"),
    ('กลุ่ม "ดอกไม้ สีฟ้า"', None, 1, "กลุ่ม"),
    ('กลุ่ม "สีฟ้า ดอกไม้"', None, 2, "เย็น"),
    ("รถสายเชียงใหม่", "ประตูตะวันออก", None, "abstain"),
    ("เที่ยวบิน B\u042117", None, None, "abstain"),
    ('รถไฟไป "ท่านํ้า"', None, None, "abstain"),
    ('รถไฟไป "ท่านำ"', None, None, "abstain"),
    ("ห้องสมุดกรุงเทพ ห้อง 12", None, None, "abstain"),
)
PANELS = ((THAI, thai, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, THAI.generation, thai, QUESTIONS)
    raw = "กลุ่ม. น้ำ.".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)] == ["กลุ่ม.", "น้ำ."]
        and tuple(documents.words("กลุ่ม")) == tuple(documents.words("กลุ่ม"))
        and tuple(documents.words("น้ำ")) != tuple(documents.words("นํ้า")),
        "Thai canonical order, compatibility or byte ranges",
    )
