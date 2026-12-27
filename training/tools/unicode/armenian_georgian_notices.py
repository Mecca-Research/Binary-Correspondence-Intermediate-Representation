"""Separate Armenian and Georgian offline notices, including changed facts and ambiguous names."""

from bcir.hosted.training.unicode_profiles import ARMENIAN, GEORGIAN
from unicode import document_checks, documents, offline_rag as rag
from unicode.lookup_checks import require
from unicode.rag_checks import KINDS

# First four facts change. The other probes require clarification or withholding.
ARMENIAN_QUERIES = (
    ("Արեւ գրադարանը բացվո՞ւմ է", None, 0, "Արև» գրադարանը"),
    ("Օդանավը մեկնում է", None, 0, "Օդանավը մեկնում է"),
    ("Գյումրի գնացքը ժամանում է", None, 1, "Գյումրի» գնացքը"),
    ("Տոմսի արժեքը", None, 1, "Տոմսի արժեքը"),
    ("Սևան ավտոբուսը", None, None, "ambiguous"),
    ("Սևան ավտոբուսը", "հյուսիսային", 0, "առաջին կանգառից"),
    ("Սևան ավտոբուսը", "հարավային", 2, "երկրորդ կանգառից"),
    ("Սար Ծով սրահը", None, None, "ambiguous"),
    ('"Սար Ծով" սրահը', None, 1, "առավոտյան"),
    ('"Ծով Սար" սրահը', None, 2, "երեկոյան"),
    ("Սևան ավտոբուսը", "արևմտյան", None, "abstain"),
    ("Oդանավը մեկնում է", None, None, "abstain"),  # Latin O
    ("Օդանավը չի մեկնում", None, None, "abstain"),
    ("Արև գրադարանը փակվում է", None, None, "abstain"),
    ("Տոմսի զեղչը", None, None, "abstain"),
)
GEORGIAN_QUERIES = (
    ("ᲛᲖᲔ ბიბლიოთეკა იხსნება", None, 0, "მზე» იხსნება"),
    ("ყაზბეგის ავტობუსი გადის", None, 0, "ყაზბეგის ავტობუსი"),
    ("ბათუმის მატარებელი ჩამოდის", None, 1, "ბათუმის მატარებელი"),
    ("ბილეთის ფასი", None, 1, "ბილეთის ფასი"),
    ("გემი აფრა", None, None, "ambiguous"),
    ("გემი აფრა", "ჩრდილოეთის", 0, "პირველი ნავმისადგომიდან"),
    ("გემი აფრა", "სამხრეთის", 2, "მეორე ნავმისადგომიდან"),
    ("დარბაზი მთა ზღვა", None, None, "ambiguous"),
    ('დარბაზი "მთა ზღვა"', None, 1, "დილით"),
    ('დარბაზი "ზღვა მთა"', None, 2, "საღამოს"),
    ("გემი აფრა", "დასავლეთის", None, "abstain"),
    ("yაზბეგის ავტობუსი გადის", None, None, "abstain"),  # Latin y
    ("ყაზბეგის ავტობუსი არ გადის", None, None, "abstain"),
    ("მზე ბიბლიოთეკა იხურება", None, None, "abstain"),
    ("ბილეთის ფასდაკლება", None, None, "abstain"),
)


def _captures(tag, texts):
    return tuple(
        rag.Capture(kind, f"{tag}-{i}", text.encode())
        for i, (kind, text) in enumerate(zip(KINDS, texts, strict=True))
    )


def armenian(epoch):
    opening, flight, train, price = (
        ("09:00", "08:30", "10:20", "1200"),
        ("11:00", "09:45", "12:50", "1500"),
    )[epoch]
    return _captures(
        "armenian",
        (
            f"# Հայտարարություններ\r\n«Արև» գրադարանը բացվում է ժամը {opening}-ին։ "
            f"Օդանավը մեկնում է ժամը {flight}-ին։\r\nՀյուսիսային «Սևան» ավտոբուսը մեկնում է առաջին կանգառից։",
            f"Չվացուցակ\n\n«Գյումրի» գնացքը ժամանում է ժամը {train}-ին։ Տոմսի արժեքը {price} դրամ է։\n"
            "«Սար Ծով» սրահը բաց է առավոտյան։",
            "Հարավային «Սևան» ավտոբուսը մեկնում է երկրորդ կանգառից։\n«Ծով Սար» սրահը բաց է երեկոյան։",
        ),
    )


def georgian(epoch):
    opening, bus, train, price = (
        ("09:00", "08:30", "10:20", "12"),
        ("11:00", "09:45", "12:50", "15"),
    )[epoch]
    return _captures(
        "georgian",
        (
            f"# განცხადებები\r\nბიბლიოთეკა «მზე» იხსნება {opening} საათზე჻ "
            f"ყაზბეგის ავტობუსი გადის {bus} საათზე.\r\nჩრდილოეთის გემი «აფრა» გადის პირველი ნავმისადგომიდან.",
            f"განრიგი\n\nბათუმის მატარებელი ჩამოდის {train} საათზე. ბილეთის ფასი {price} ლარია.\n"
            "დარბაზი «მთა ზღვა» ღიაა დილით.",
            "სამხრეთის გემი «აფრა» გადის მეორე ნავმისადგომიდან.\nდარბაზი «ზღვა მთა» ღიაა საღამოს.",
        ),
    )


PANELS = ((ARMENIAN, armenian, ARMENIAN_QUERIES), (GEORGIAN, georgian, GEORGIAN_QUERIES))


def check(directory):
    for spec, sample, queries in PANELS:
        document_checks.check_notices(directory / sample.__name__, spec.generation, sample, queries)
    require(tuple(documents.words("Բացվո՞ւմ")) == ("բացվում",), "medial Armenian question")
    require(tuple(documents.words("ա՞բ")) != tuple(documents.words("a՞b")), "script separation")
    require(tuple(documents.words("a՞b")) != ("ab",), "unrelated key was joined")
    for mark in ("։", "჻"):
        raw = ("մեկ" + mark + " ორი").encode()
        require(
            [s.decode() for _, s in documents._segments(raw)] == ["մեկ" + mark, "ორი"],
            "native separator",
        )
