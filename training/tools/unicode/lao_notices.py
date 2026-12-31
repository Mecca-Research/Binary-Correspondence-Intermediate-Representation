"""Lao timetable fixtures. NFC orders marks and leaves LAO VOWEL SIGN AM distinct."""

from bcir.hosted.training.unicode_profiles import LAO
from unicode import document_checks, documents
from unicode.armenian_georgian_notices import _captures
from unicode.lookup_checks import require


def lao(epoch):
    opening, flight, train, fare = (
        ("໐໙:໐໐", "໐໘:໓໐", "໑໐:໒໐", "໑໒"),
        ("໑໑:໐໐", "໐໙:໔໕", "໑໒:໕໐", "໑໕"),
    )[epoch]
    return _captures(
        "lao",
        (
            f"# ປະກາດ\r\nຫໍສະໝຸດວຽງຈັນ ຫ້ອງ ໑໒ ເປີດເວລາ {opening} ໂມງ. ຖ້ຽວບິນ (BC17) ອອກເວລາ {flight} ໂມງ.\r\nລົດສາຍປາກເຊ ປະຕູເໜືອ ລົດ ໑.",
            f"ຕາຕະລາງເວລາ\n\nລົດໄຟໄປທ່ານ້ຳ ອອກເວລາ {train} ໂມງ. ຄ່າໂດຍສານນັກຮຽນ {fare} ກີບ.\nກຸ່ມ ດອກໄມ້ ສີຟ້າ ຕອນເຊົ້າ.",
            "ລົດສາຍປາກເຊ ປະຕູໃຕ້ ລົດ ໒.\nກຸ່ມ ສີຟ້າ ດອກໄມ້ ຕອນແລງ.",
        ),
    )


QUESTIONS = (
    ("ຫໍສະໝຸດວຽງຈັນ ຫ້ອງ ໑໒", None, 0, "ຫໍສະໝຸດວຽງຈັນ"),
    ("ຖ້ຽວບິນ BC17", None, 0, "(BC17)"),
    ("ລົດໄຟໄປທ່ານ້ຳ", None, 1, "ທ່ານ້ຳ"),
    ("ຄ່າໂດຍສານນັກຮຽນ", None, 1, "ກີບ"),
    ("ລົດສາຍປາກເຊ", None, None, "ambiguous"),
    ("ລົດສາຍປາກເຊ", "ປະຕູເໜືອ", 0, "ລົດ ໑"),
    ("ລົດສາຍປາກເຊ", "ປະຕູໃຕ້", 2, "ລົດ ໒"),
    ("ກຸ່ມ ດອກໄມ້ ສີຟ້າ", None, None, "ambiguous"),
    ('ກຸ່ມ "ດອກໄມ້ ສີຟ້າ"', None, 1, "ກຸ່ມ"),
    ('ກຸ່ມ "ສີຟ້າ ດອກໄມ້"', None, 2, "ຕອນແລງ"),
    ("ລົດສາຍປາກເຊ", "ປະຕູຕາເວັນອອກ", None, "abstain"),
    ("ຖ້ຽວບິນ B\u042117", None, None, "abstain"),
    ('ລົດໄຟໄປ "ທ່ານໍ້າ"', None, None, "abstain"),
    ('ລົດໄຟໄປ "ທ່ານຳ"', None, None, "abstain"),
    ("ຫໍສະໝຸດວຽງຈັນ ຫ້ອງ 12", None, None, "abstain"),
)
PANELS = ((LAO, lao, QUESTIONS),)


def check(directory):
    document_checks.check_notices(directory, LAO.generation, lao, QUESTIONS)
    raw = "ກຸ່ມ. ນ້ຳ.".encode()
    require(
        [part.decode() for _, part in documents._segments(raw)] == ["ກຸ່ມ.", "ນ້ຳ."]
        and tuple(documents.words("ກຸ່ມ")) == tuple(documents.words("ກຸ່ມ"))
        and tuple(documents.words("ນ້ຳ")) != tuple(documents.words("ນໍ້າ")),
        "Lao canonical order, compatibility or byte ranges",
    )
