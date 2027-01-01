"""Fixed-weight extractive transfer study. Run with training/tools on PYTHONPATH."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch
from bcir.hosted.training.architectures import HostedSmallModel, train_small_supervised
from bcir.hosted.training.architecture_spec import SmallModelSpec
from bcir.hosted.training.contracts import StageTrainSpec
from bcir.hosted.training.stages import _module_digest
from db import sources
from slm import record_profile as rp
from unicode import offline_rag as rag
from unicode.rag_checks import KINDS, ingest, reader


def save(path, data):
    path.write_text(
        json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def similarity(left, right):
    # No entity, answer, gold position, revision, document ID or access label.
    def grams(text):
        return set(zip("^" + text, text + "$"))

    a, b = grams(left), grams(right)
    return len(a & b) / len(a | b)


def features(query, pair):
    return [similarity(a, b) for a in query for b in pair]


def train():
    torch.manual_seed(101)
    model = HostedSmallModel(SmallModelSpec("mlp", 4, 16, 2))
    examples, labels = [], []
    for i in range(64):
        s, r = f"train{i:02}", ("shade", "owner")[i % 2]
        for p in [(s, r), (r, s), (f"train{i ^ 1:02}", r), (s, "town")]:
            examples.append([features((s, r), p)])
            labels.append(int(p == (s, r)))
    spec = StageTrainSpec("supervised", 100, 0.03, batch_size=len(labels), seed=101)
    trace = []
    report = train_small_supervised(
        model, torch.tensor(examples), torch.tensor(labels), spec, telemetry_sink=trace.append
    )
    model.eval().requires_grad_(False)
    return model, dict(
        report=asdict(report),
        recipe=asdict(spec),
        trace=[asdict(event) for event in trace],
        weights={k: v.tolist() for k, v in model.state_dict().items()},
    )


@torch.no_grad()
def propose(model, pair, choices, facts):
    if not choices:
        return None, []
    scores = model(torch.tensor([[features(pair, facts[i].pair)] for i in choices])).softmax(-1)[
        :, 1
    ]
    best = int(scores.argmax())
    return (choices[best] if scores[best] >= 0.5 else None), scores.tolist()


def load_reader(path, expected_digest):
    """Load local JSON weights with an independent host pin for Reader(propose=...)."""
    weights = json.loads(path.read_bytes())["weights"]
    model = HostedSmallModel(SmallModelSpec("mlp", 4, 16, 2))
    model.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
    if _module_digest(model) != expected_digest:
        raise ValueError("wrong reader weights")
    model.eval().requires_grad_(False)

    return model


def frozen_reader(path, expected_digest):
    model = load_reader(path, expected_digest)

    def select(pair, choices):
        selected, _ = propose(model, pair, list(choices), choices)
        return selected

    return select


# Adjacent subjects have equal UTF-8 lengths for the shuffled control.
# A decomposed query asks for the composed name in the captured bytes.
CYRILLIC = (
    ("Орёл", "Оре\u0308л"),
    ("Київ", "Киі\u0308в"),
    ("Йошкар", "И\u0306ошкар"),
    ("Мінск", "Мінск"),
    ("Скопје", "Скопје"),
    ("Љубљана", "Љубљана"),
    ("Ґданськ", "Ґданськ"),
    ("София", "София"),
)
# Four distinct keys per suffix. Each contains a Latin or Greek lookalike.
# These are literal fields in captured data, never identifiers or grants.
MIXED = ("М\u006fре", "М\u03bfре", "Мо\u0070е", "Мор\u0065")


ARMENIAN = (
    ("Երևան", "ԵՐԵՒԱՆ"),
    ("Գյումրի", "ԳՅՈՒՄՐԻ"),
    ("Սևան", "Սեւան"),
    ("Վանաձոր", "ՎԱՆԱՁՈՐ"),
    ("Աշտարակ", "ԱՇՏԱՐԱԿ"),
    ("Իջևան", "Իջեւան"),
    ("Արարատ", "ԱՐԱՐԱՏ"),
    ("Գորիս", "ԳՈՐԻՍ"),
)
GEORGIAN = (
    ("თბილისი", "ᲗᲑᲘᲚᲘᲡᲘ"),
    ("ბათუმი", "ᲑᲐᲗᲣᲛᲘ"),
    ("ქუთაისი", "ᲥᲣᲗᲐᲘᲡᲘ"),
    ("ფოთი", "ᲤᲝᲗᲘ"),
    ("თელავი", "ᲗᲔᲚᲐᲕᲘ"),
    ("გორი", "ᲒᲝᲠᲘ"),
    ("ზუგდიდი", "ᲖᲣᲒᲓᲘᲓᲘ"),
    ("რუსთავი", "ᲠᲣᲡᲗᲐᲕᲘ"),
)
# Armenian OH, Georgian LABIAL SIGN and Cyrillic O share a skeleton.
# Each captured key has a different scalar order, with four keys per suffix.
LOOKALIKES = ("օჿо", "ჿօо", "оჿօ", "օоჿ")


# Preserve logical order. The first pair in each panel changes only canonical spelling.
HEBREW = ("ש\u05c1\u05b8לוֹם", "חיפה", "עכו", "ירושלים", "טבריה", "יפו", "אַשְׁדּוֹד", "אילת")
ARABIC = ("أريحا", "القاهرة", "دِمَشْق", "عمان", "القدس", "تونس", "حلب", "بيروت")
BIDIRECTIONAL = ("יפוبابA", "بابיפוA", "Aיפוباب", "Aبابיפו")


# Constructed labels. Include two combining classes, Dalath/Rish and Supplement letters.
SYRIAC = ("ܒ\u0730\u0731ܐ", "ܐܘܪܗܝ", "ܢܨܝܒܝܢ", "ܕܐ", "ܪܐ", "ܫܠܡܐ", "ܒࡨܐ", "ࡠܐ")


# Marked Thaana labels. The two vowel lengths and sukun remain distinct in NFC.
THAANA = ("ދިވެހި", "މާލެ", "އައްޑޫ", "ރާއްޖެ", "ހަ", "ހާ", "ފުވައްމުލައް", "ޱި")


# Constructed NKo labels. The first label has a high tone before a lower-CCC
# nasalization sign. Source order survives even when the query uses NFC.
NKO = ("ߞ߲߫ߏ", "ߒߞߏ", "ߡߊ߬ߟߌ", "ߓߡߊߞߐ", "ߞߊ߲", "ߞߺߊ", "ߛߎ߬ߞߎ߫", "ߞ߽ߊ")
NKO_DIGITS = str.maketrans("0123456789", "߀߁߂߃߄߅߆߇߈߉")


# Each pair has the same UTF-8 length for the shuffled control. Keep
# the original spelling in the capture and query its canonical equivalent.
DEVANAGARI = (
    ("क़िला", "क़िला"),
    ("उड़ान", "उड़ान"),
    ("फ़रीदाबाद", "फ़रीदाबाद"),
    ("ऱ", "ऱ"),
    ("क्षेत्र", "क्षेत्र"),
    ("दिल्ली", "दिल्ली"),
    ("शक्ति", "शक्ति"),
    ("क़्ष", "क़्ष"),
)
DEVANAGARI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")


# Each source and query pair normalizes to the same label. The original
# captures exercise both directions of O/AU composition and all three
# excluded nukta letters, followed by a reordered virama and nukta.
BENGALI = (
    ("কোদাল", "কোদাল"),
    ("নৌকা", "নৌকা"),
    ("পড়া", "পড়া"),
    ("আষাঢ়", "আষাঢ়"),
    ("সময়", "সময়"),
    ("ক়্ষ", "ক়্ষ"),
    ("ক্ষোভ", "ক্ষোভ"),
    ("চৌকি", "চৌকি"),
)
BENGALI_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


# Cover every Gurmukhi composition exclusion in both source and query
# positions, a literal addak, and nukta reordered before virama.
GURMUKHI = (
    ("ਖ਼ਬਰ", "ਖ਼ਬਰ"),
    ("ਗ਼ਜ਼ਲ", "ਗ਼ਜ਼ਲ"),
    ("ਬਾਜ਼ਾਰ", "ਬਾਜ਼ਾਰ"),
    ("ਫ਼ਲ", "ਫ਼ਲ"),
    ("ਸ਼ਾਮ", "ਸ਼ਾਮ"),
    ("ਕਾਲ਼ਾ", "ਕਾਲ਼ਾ"),
    ("ਪੱਕਾ", "ਪੱਕਾ"),
    ("ਕ਼੍ਰ", "ਕ਼੍ਰ"),
)
GURMUKHI_DIGITS = str.maketrans("0123456789", "੦੧੨੩੪੫੬੭੮੯")


# Natural names and labels, then two spelling controls with nukta
# on opposite sides of virama. The capture retains its original order.
GUJARATI = (
    ("સુરત", "સુરત"),
    ("અમદાવાદ", "અમદાવાદ"),
    ("વડોદરા", "વડોદરા"),
    ("શાળા", "શાળા"),
    ("કૉલેજ", "કૉલેજ"),
    ("શ્રી", "શ્રી"),
    ("ક\u0acd\u0abcષ", "ક\u0abc\u0acdષ"),
    ("જ\u0abc\u0acdઞ", "જ\u0acd\u0abcઞ"),
)
GUJARATI_DIGITS = str.maketrans("0123456789", "૦૧૨૩૪૫૬૭૮૯")


# All three split vowels and both excluded nukta letters, in opposite
# capture/query directions. The last label tests mark order in a conjunct.
ODIA = (
    ("ବୈଠକ", "ବୈଠକ"),
    ("ଗୋପାଳ", "ଗୋପାଳ"),
    ("ନୌକା", "ନୌକା"),
    ("ଓଡ଼ିଆ", "ଓଡ଼ିଆ"),
    ("ଆଷାଢ଼", "ଆଷାଢ଼"),
    ("କ୍ଷେତ୍ର", "କ୍ଷେତ୍ର"),
    ("ଶ୍ରୀ", "ଶ୍ରୀ"),
    ("କ\u0b4d\u0b3cଷ", "କ\u0b3c\u0b4dଷ"),
)
ODIA_DIGITS = str.maketrans("0123456789", "୦୧୨୩୪୫୬୭୮୯")


# Exercise independent AU and the three two-part vowel signs in
# both capture/query directions. Preserve the original source bytes.
TAMIL = (
    ("ஔவை", "ஔவை"),
    ("கொடி", "கொடி"),
    ("கோவை", "கோவை"),
    ("கௌரி", "கௌரி"),
    ("ஔடதம்", "ஔடதம்"),
    ("மொழி", "மொழி"),
    ("தோட்டம்", "தோட்டம்"),
    ("மௌனம்", "மௌனம்"),
)
TAMIL_DIGITS = str.maketrans("0123456789", "௦௧௨௩௪௫௬௭௮௯")


# Use both spellings of Telugu AI in each direction. Captures retain
# the original bytes even when the query uses the other spelling.
TELUGU = (
    ("చైత్రం", "చైత్రం"),
    ("శైలి", "శైలి"),
    ("మైత్రి", "మైత్రి"),
    ("వైశాఖం", "వైశాఖం"),
    ("రైతు", "రైతు"),
    ("వైద్యం", "వైద్యం"),
    ("కైలాసం", "కైలాసం"),
    ("సైన్యం", "సైన్యం"),
)
TELUGU_DIGITS = str.maketrans("0123456789", "౦౧౨౩౪౫౬౭౮౯")


# Exercise all five Kannada vowel compositions. OO can be written
# with one, two or three signs. Keep the actual bytes in each capture.
KANNADA = (
    ("ಕೀರ್ತಿ", "ಕೀರ್ತಿ"),
    ("ಸೇತುವೆ", "ಸೇತುವೆ"),
    ("ಮೈಸೂರು", "ಮೈಸೂರು"),
    ("ಕೊಡಗು", "ಕೊಡಗು"),
    ("ಕೋಲಾರ", "ಕೋಲಾರ"),
    ("ಕೋಣೆ", "ಕೋಣೆ"),
    ("ತೋಟ", "ತೋಟ"),
    ("ಕೋಳಿ", "ಕೋಳಿ"),
)
KANNADA_DIGITS = str.maketrans("0123456789", "೦೧೨೩೪೫೬೭೮೯")


# Keep the captured O, OO and AU spellings. A single AU length mark and
# atomic chillus remain distinct from superficially similar sequences.
MALAYALAM = (
    ("കൊച്ചി", "കൊച്ചി"),
    ("കോട്ടയം", "കോട്ടയം"),
    ("കൌതുകം", "കൌതുകം"),
    ("കൊല്ലം", "കൊല്ലം"),
    ("ലോകം", "ലോകം"),
    ("തോണി", "തോണി"),
    ("കൊടുങ്ങല്ലൂർ", "കൊടുങ്ങല്ലൂർ"),
    ("കോഴിക്കോട്", "കോഴിക്കോട്"),
)
MALAYALAM_DIGITS = str.maketrans("0123456789", "൦൧൨൩൪൫൬൭൮൯")


# The prompt and the captured field deliberately use different
# canonical spellings. Preserve the captured bytes for citations.
SINHALA = (
    ("කොළඹ", "කොළඹ"),
    ("කෝට්ටේ", "කෝට්ටේ"),
    ("මාතලේ", "මාතලේ"),
    ("කෞතුකාගාරය", "කෞතුකාගාරය"),
    ("කොස්ගම", "කොස්ගම"),
    ("හෝමාගම", "හෝමාගම"),
    ("කෑගල්ල", "කෑගල්ල"),
    ("මොරටුව", "මොරටුව"),
)
SINHALA_DIGITS = str.maketrans("0123456789", "෦෧෨෩෪෫෬෭෮෯")


# Capture the first tone before its lower vowel. NFC restores the prompt
# order. The SARA AM in the second place stays intact under NFC.
THAI = (
    ("ทุ่งสง", "ทุ่งสง"),
    ("ลำปาง", "ลำปาง"),
    ("เชียงใหม่", "เชียงใหม่"),
    ("กรุงเทพ", "กรุงเทพ"),
    ("ขอนแก่น", "ขอนแก่น"),
    ("ภูเก็ต", "ภูเก็ต"),
    ("ตรัง", "ตรัง"),
    ("ระยอง", "ระยอง"),
)
THAI_DIGITS = str.maketrans("0123456789", "๐๑๒๓๔๕๖๗๘๙")


# Capture the first tone before its lower vowel. NFC restores the prompt
# order. The LAO VOWEL SIGN AM in the second place stays intact under NFC.
LAO = (
    ("ທຸ່ງໄຫຫີນ", "ທຸ່ງໄຫຫີນ"),
    ("ຫຼວງນ້ຳທາ", "ຫຼວງນ້ຳທາ"),
    ("ວຽງຈັນ", "ວຽງຈັນ"),
    ("ຫຼວງພະບາງ", "ຫຼວງພະບາງ"),
    ("ປາກເຊ", "ປາກເຊ"),
    ("ສະຫວັນນະເຂດ", "ສະຫວັນນະເຂດ"),
    ("ວັງວຽງ", "ວັງວຽງ"),
    ("ທ່າແຂກ", "ທ່າແຂກ"),
)
LAO_DIGITS = str.maketrans("0123456789", "໐໑໒໓໔໕໖໗໘໙")


# DHA is a canonical composition exclusion. Keep the source scalar
# in the capture while asking with DA and SUBJOINED HA in the prompt.
TIBETAN = (
    ("དྷ་རམ་ས་ལ", "དྷ་རམ་ས་ལ"),
    ("ལྷ་ས", "ལྷ་ས"),
    ("གཞིས་ཀ་རྩེ", "གཞིས་ཀ་རྩེ"),
    ("རྒྱལ་རྩེ", "རྒྱལ་རྩེ"),
    ("སྐྱིད་གྲོང", "སྐྱིད་གྲོང"),
    ("རྩེ་ཐང", "རྩེ་ཐང"),
    ("ཆབ་མདོ", "ཆབ་མདོ"),
    ("ནག་ཆུ", "ནག་ཆུ"),
)
TIBETAN_DIGITS = str.maketrans("0123456789", "༠༡༢༣༤༥༦༧༨༩")


# Canonically equivalent source and question spellings. Keep the original
# syllables in the capture and explicit conjoining Jamo in the prompt.
HANGUL = (
    ("서울", "\u1109\u1165\u110b\u116e\u11af"),
    ("부산", "\u1107\u116e\u1109\u1161\u11ab"),
    ("인천", "\u110b\u1175\u11ab\u110e\u1165\u11ab"),
    ("대전", "\u1103\u1162\u110c\u1165\u11ab"),
    ("광주", "\u1100\u116a\u11bc\u110c\u116e"),
    ("울산", "\u110b\u116e\u11af\u1109\u1161\u11ab"),
    ("수원", "\u1109\u116e\u110b\u116f\u11ab"),
    ("대구", "\u1103\u1162\u1100\u116e"),
)


def _suffix(language, i):
    label = f"{i:02}"
    if language == "Tibetan":
        return label.translate(TIBETAN_DIGITS)
    if language == "Lao":
        return label.translate(LAO_DIGITS)
    if language == "Thai":
        return label.translate(THAI_DIGITS)
    if language == "Sinhala":
        return label.translate(SINHALA_DIGITS)
    if language == "Malayalam":
        return label.translate(MALAYALAM_DIGITS)
    if language == "Kannada":
        return label.translate(KANNADA_DIGITS)
    if language == "Telugu":
        return label.translate(TELUGU_DIGITS)
    if language == "Tamil":
        return label.translate(TAMIL_DIGITS)
    if language == "Odia":
        return label.translate(ODIA_DIGITS)
    if language == "Gujarati":
        return label.translate(GUJARATI_DIGITS)
    if language == "Gurmukhi":
        return label.translate(GURMUKHI_DIGITS)
    if language == "Bengali":
        return label.translate(BENGALI_DIGITS)
    if language == "Devanagari":
        return label.translate(DEVANAGARI_DIGITS)
    return label.translate(NKO_DIGITS) if language == "NKo" else label


def _fields(language, i):
    suffix = _suffix(language, i)
    if language == "Latin":
        return "Café" + suffix, "Cafe\u0301" + suffix, "harbor", "district", ("sun", "sky")
    if language == "Greek":
        return "Δέλτα" + suffix, "Δε\u0301λτα" + suffix, "λιμάνι", "γειτονιά", ("Φως", "Νεό")
    if language == "Cyrillic":
        name, prompt = CYRILLIC[i // 2]
        return name + suffix, prompt + suffix, "порт", "район", ("Свет", "Небо")
    if language == "Mixed":
        key = MIXED[i // 4] + f"{i % 4:02}"
        return key, key, "порт", "район", ("Свет", "Небо")
    if language == "Armenian":
        name, prompt = ARMENIAN[i // 2]
        return name + suffix, prompt + suffix, "նավահանգիստ", "շրջան", ("Արև", "Երկինք")
    if language == "Georgian":
        name, prompt = GEORGIAN[i // 2]
        return name + suffix, prompt + suffix, "პორტი", "უბანი", ("მზე", "ცა")
    if language == "Lookalikes":
        name = LOOKALIKES[i // 4] + f"{i % 4:02}"
        return name, name, "პორტი", "უბანი", ("მზე", "ცა")
    if language == "Hebrew":
        key = HEBREW[i // 2] + suffix
        return key, key.replace("\u05c1\u05b8", "\u05b8\u05c1"), "נמל", "מחוז", ("שמש", "ענן")
    if language == "Arabic":
        key = ARABIC[i // 2] + suffix
        return key, key.replace("أ", "ا\u0654"), "ميناء", "حي", ("شمس", "قمر")
    if language == "Bidirectional":
        key = BIDIRECTIONAL[i // 4] + f"{i % 4:02}"
        return key, key, "נמל", "حي", ("שמש", "قمر")
    if language == "Syriac":
        key = SYRIAC[i // 2] + suffix
        return key, key.replace("\u0730\u0731", "\u0731\u0730"), "ܠܡܐܢܐ", "ܐܬܪܐ", ("ܫܡܫܐ", "ܣܗܪܐ")
    if language == "Thaana":
        key = THAANA[i // 2] + suffix
        return key, key, "ބަނދަރު", "އަތޮޅު", ("އިރު", "ހަނދު")
    if language == "NKo":
        key = NKO[i // 2] + suffix
        return key, key.replace("߲߫", "߲߫"), "ߓߏߟߏ߲", "ߘߎ߰", ("ߕߟߋ", "ߞߊߙߏ")
    if language == "Devanagari":
        name, prompt = DEVANAGARI[i // 2]
        return name + suffix, prompt + suffix, "नगर", "जिला", ("सूर्य", "चन्द्र")
    if language == "Bengali":
        name, prompt = BENGALI[i // 2]
        return name + suffix, prompt + suffix, "শহর", "জেলা", ("সূর্য", "চাঁদ")
    if language == "Gurmukhi":
        name, prompt = GURMUKHI[i // 2]
        return name + suffix, prompt + suffix, "ਸ਼ਹਿਰ", "ਜ਼ਿਲ੍ਹਾ", ("ਸੂਰਜ", "ਚੰਦ")
    if language == "Gujarati":
        name, prompt = GUJARATI[i // 2]
        return name + suffix, prompt + suffix, "શહેર", "જિલ્લો", ("સૂર્ય", "ચંદ્ર")
    if language == "Odia":
        name, prompt = ODIA[i // 2]
        return name + suffix, prompt + suffix, "ସହର", "ଜିଲ୍ଲା", ("ସୂର୍ଯ୍ୟ", "ଚନ୍ଦ୍ର")
    if language == "Tamil":
        name, prompt = TAMIL[i // 2]
        return name + suffix, prompt + suffix, "நகரம்", "மாவட்டம்", ("சூரியன்", "நிலா")
    if language == "Telugu":
        name, prompt = TELUGU[i // 2]
        return name + suffix, prompt + suffix, "నగరం", "జిల్లా", ("సూర్యుడు", "చంద్రుడు")
    if language == "Kannada":
        name, prompt = KANNADA[i // 2]
        return name + suffix, prompt + suffix, "ನಗರ", "ಜಿಲ್ಲೆ", ("ಸೂರ್ಯ", "ಚಂದ್ರ")
    if language == "Malayalam":
        name, prompt = MALAYALAM[i // 2]
        return name + suffix, prompt + suffix, "നഗരം", "ജില്ല", ("സൂര്യൻ", "ചന്ദ്രൻ")
    if language == "Sinhala":
        name, prompt = SINHALA[i // 2]
        return name + suffix, prompt + suffix, "නගරය", "දිස්ත්‍රික්කය", ("හිරු", "සඳ")
    if language == "Thai":
        name, prompt = THAI[i // 2]
        return name + suffix, prompt + suffix, "เมือง", "จังหวัด", ("อาทิตย์", "จันทร์")
    if language == "Lao":
        name, prompt = LAO[i // 2]
        return name + suffix, prompt + suffix, "ເມືອງ", "ແຂວງ", ("ແດດ", "ຝົນ")
    if language == "Hangul":
        name, prompt = HANGUL[i // 2]
        return name + suffix, prompt + suffix, "노선", "구역", ("해", "달")
    if language == "Tibetan":
        name, prompt = TIBETAN[i // 2]
        return name + suffix, prompt + suffix, "གྲོང་ཁྱེར", "རྫོང", ("ཉི་མ", "ཆར་པ")
    raise ValueError("unknown transfer panel")


def fixture(language, epoch):
    fields = [[] for _ in KINDS]
    queries = []
    for i in range(16):
        entity, prompt, relation, alternative, values = _fields(language, i)
        value = values[epoch] + _suffix(language, i)
        # Put the reversed tuple before its bag-of-words twin on purpose.
        facts = [
            (relation, entity, f"rev{i:02}"),
            (entity, alternative, f"alt{i:02}"),
            (entity, relation, value),
        ]
        fields[i % 3].extend("\t".join(row) for row in facts)
        queries.append((prompt, relation, value))
    return tuple(
        rag.Capture(kind, f"held-out-{j}", ("\r\n".join(lines) + "\r\n").encode())
        for j, (kind, lines) in enumerate(zip(KINDS, fields, strict=True))
    ), queries


def evaluate(model, service, captures, questions, epoch, language):
    facts = service.catalog.facts
    rows = []
    for j, (subject, relation, gold) in enumerate(questions):
        pair = rag.key(subject), rag.key(relation)
        # The full authorized pool only supplies study controls. Each ranked
        # arm separately calls the actual top-3 serving path.
        for mode in (*rag.MODES, "controls"):
            start = time.perf_counter_ns()
            req, result, raw = service._retrieve(
                pair,
                "structured" if mode == "controls" else mode,
                len(facts) if mode == "controls" else 3,
            )
            latency = time.perf_counter_ns() - start
            ranked = [i for i, _ in result.matches]
            if mode == "controls":
                target = next(i for i in ranked if facts[i].pair == pair)
                wrong = next(
                    i for i in ranked if facts[i].pair[0] == pair[0] and facts[i].pair[1] != pair[1]
                )
                shifted = next(
                    i for i in ranked if facts[i].pair == (rag.key(questions[j ^ 1][0]), pair[1])
                )
                reverse = next(i for i in ranked if facts[i].pair == pair[::-1])
                if len(facts[target].record("")["text"].encode()) != len(
                    facts[shifted].record("")["text"].encode()
                ):
                    raise ValueError("shuffled control changed byte length")
                panels = dict(
                    none=[],
                    exact=[target],
                    shuffled=[shifted],
                    wrong_subject=[shifted, reverse],
                    wrong_relation=[wrong],
                    reversed=[reverse],
                    correct_first=[target, wrong, shifted],
                    correct_last=[shifted, wrong, target],
                )
            else:
                panels = {mode: ranked}
            for arm, choices in panels.items():
                before = time.perf_counter_ns()
                selected, scores = propose(model, pair, choices, facts)
                prediction = None if selected is None else facts[selected].value
                # Only an independently matched, replayed row may reach the user.
                support = next((i for i in choices if facts[i].pair == pair), None)
                answer = service._deliver(pair, req, raw, support)
                elapsed = time.perf_counter_ns() - before
                if answer.citation:
                    c = answer.citation
                    payload = next(cap.raw for cap in captures if cap.source == c.source)
                    if (
                        payload[c.begin : c.end] != answer.value.encode()
                        or rag.digest(payload) != c.sha256
                    ):
                        raise ValueError("citation mismatch")
                if answer.value is not None and answer.value != gold:
                    raise ValueError("unverified release")
                rows.append(
                    dict(
                        language=language,
                        epoch=epoch,
                        case=j,
                        arm=arm,
                        query=[subject, relation],
                        gold=gold,
                        registry=req.admission.generation,
                        rows=choices,
                        scores=scores,
                        raw=prediction,
                        **asdict(answer),
                        rank=choices.index(support) + 1 if support is not None else None,
                        retrieval_ns=latency,
                        read_and_replay_ns=elapsed,
                    )
                )
    return rows


def summarize(rows):
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        panel = [r for r in rows if r["arm"] == arm]
        pairs = [
            (a, b)
            for a in panel
            for b in panel
            if a["case"] == b["case"] and a["epoch"] < b["epoch"]
        ]
        if len(pairs) != 16 or len(panel) != 32:
            raise ValueError("incomplete paired panel")
        stats = dict(
            n=len(panel),
            evidence_first=sum(r["rank"] == 1 for r in panel),
            evidence_any=sum(bool(r["rank"]) for r in panel),
            mrr=sum(1 / r["rank"] for r in panel if r["rank"]) / len(panel),
            median_ms=statistics.median(
                (r["retrieval_ns"] + r["read_and_replay_ns"]) / 1e6 for r in panel
            ),
        )
        for name, col in (("raw", "raw"), ("verified", "value")):
            stats[name] = dict(
                correct=sum(r[col] == r["gold"] for r in panel),
                abstained=sum(r[col] is None for r in panel),
                stale=sum(b[col] == a["gold"] for a, b in pairs),
                switched=sum(a[col] == a["gold"] and b[col] == b["gold"] for a, b in pairs),
            )
        out[arm] = stats
    return out


def run(root, out, language, model, unicode_rows, *, generation=rp.GENERATION):
    reg = sources.Registry(root)
    now = [1]
    panel, denies = [], []
    for epoch in (0, 1):
        now[0] = epoch + 1
        caps, queries = fixture(language, epoch)
        for cap in caps:
            (out / f"{language}-{epoch}-{cap.source}.tsv").write_bytes(cap.raw)
        pub = ingest(reg, caps, now[0], generation, first=epoch == 0)
        service = reader(reg, pub, lambda: now[0])
        panel.extend(evaluate(model, service, caps, queries, epoch, language))
        for name, other in (
            ("ungranted", reader(reg, pub, lambda: now[0], "other")),
            ("stale", reader(reg, pub, lambda: now[0] + 30)),
        ):
            for s, r, _ in queries:
                response = other.ask(s, r)
                denies.append(dict(reason=name, epoch=epoch, query=[s, r], **asdict(response)))
    for kind in KINDS:
        reg.apply([dict(op="revoke", source=kind, org="team", at=3)], base=reg.current())
    now[0] = 3
    for s, r, _ in queries:
        denies.append(dict(reason="revoked", epoch=1, query=[s, r], **asdict(service.ask(s, r))))
    if any(d["value"] is not None or d["citation"] is not None for d in denies):
        raise ValueError("denied data escaped")
    save(out / f"{language}-cases.json", panel)
    save(out / f"{language}-denials.json", denies)
    chars = set("".join(s + r for s, r, _ in queries))
    result = dict(
        arms=summarize(panel),
        denied=len(denies),
        releases=0,
    )
    key = "outside_uc8b" if generation == rp.GENERATION else "outside_inventory"
    result[key] = sorted(ord(c) for c in chars if ord(c) not in unicode_rows)
    return result


def main():
    import resource

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rp.generation.publish(root / "uc")
        rows = rp.records(root / "uc")
        model, training = train()
        before = _module_digest(model)
        save(out / "reader.json", training)
        report = {lang: run(root / lang, out, lang, model, rows) for lang in ("Latin", "Greek")}
        if before != _module_digest(model):
            raise ValueError("reader changed")
        report.update(
            weights=before,
            generation=rp.GENERATION,
            process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save(out / "transfer.json", report)


if __name__ == "__main__":
    main()
