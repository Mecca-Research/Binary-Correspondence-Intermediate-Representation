"""Dependency-free UC-8b and UC-9 pre-alignment targets from pinned records and complete keys."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

from bcir.hosted.training.contracts import canonical_json, sha256_text
from bcir.kbcir.sequence_interfaces import FrozenTokenCodeSpec
from slm import record_profile as rp
from unicode.verified_search import engines


def levels(collator, text):
    parts = [[]]
    for weight in collator.sort_key(text):
        if weight:
            parts[-1].append(weight)
        else:
            parts.append([])
    if len(parts) != 3:
        raise ValueError("expected three collation levels")
    return tuple(tuple(p) for p in parts)


def edit(left, right):
    costs = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        prev, costs = costs, [i]
        for j, b in enumerate(right, 1):
            costs.append(min(prev[j] + 1, costs[-1] + 1, prev[j - 1] + int(a != b)))
    return costs[-1]


def distance(collator, a, b):
    return tuple(edit(x, y) for x, y in zip(levels(collator, a), levels(collator, b), strict=True))


def label(a, b):
    # Compatibility is a narrow orthographic proxy, not a morphological analyzer.
    compatible = (a["general_category"][0], a["script"]) == (b["general_category"][0], b["script"])
    case_pair = a["code_point"] != b["code_point"] and a["case_lower"] == b["case_lower"]
    return int(compatible) + 2 * int(case_pair)


@dataclass(frozen=True)
class Pair:
    ids: tuple[int, int]
    route: int
    distances: tuple[int, int, int]
    skeleton: bool


def build(root):
    rows = rp.records(root)
    source = engines(root, rp.GENERATION)
    prefix, _, atomic = rp.alphabet(rows)
    profile = rp.UnicodeRecordInterface(rp.learn([], rows, 260 + len(prefix)), rows)
    features = [profile.features.get(i) for i in range(profile.bpe.vocab_size)]
    letters = []
    for cp, row in sorted(rows.items()):
        if row["general_category"] != "Ll" or row["script"] != "Latn":
            continue
        upper = row["case_upper"].split()
        if len(upper) != 1:
            continue
        up = int(upper[0], 16)
        if up in rows and up != cp and rows[up]["case_lower"] == row["case_lower"]:
            letters.append((chr(cp), chr(up)))
    letters.sort(key=lambda p: sha256_text(p[0]))
    if len(letters) < 160:
        raise ValueError("insufficient case pairs")
    train, test = letters[:128], letters[128:160]

    def targets(items, digits):
        examples = []
        for i, (a, upper) in enumerate(items):
            other = items[(i + 1) % len(items)][0]
            for b in (a, upper, other, digits[i % len(digits)]):
                examples.append(
                    Pair(
                        (atomic[a], atomic[b]),
                        label(rows[ord(a)], rows[ord(b)]),
                        distance(source.collator, a, b),
                        source.security.confusable(a, b),
                    )
                )
        return tuple(examples)

    fit, held = targets(train, "01234567"), targets(test, "89")
    if {t for p in fit for t in p.ids} & {t for p in held for t in p.ids}:
        raise ValueError("held-out scalar contamination")
    return profile, features, fit, held, source.collator


def primary_digest(features):
    spec = FrozenTokenCodeSpec(65536, 16, 32)
    return hashlib.sha256(
        bytes(int(x) & 255 for f in features for x in (spec.code(f["uca"]) if f else [0] * 32))
    ).hexdigest()


def check(directory):
    from unicode.lookup_checks import require

    from bcir.hosted.training.pipeline import PipelineStageRecord, TrainingPipelineLedger
    from unicode.lookup_checks import refuse

    data = PipelineStageRecord("data", (), rp.GENERATION, rp.RECORDS, "characters")
    tokenizer = PipelineStageRecord("tokenizer", (rp.GENERATION,), TOKENIZER, rp.RECORDS, "bpe")
    pretrained = PipelineStageRecord("pretrain", (TOKENIZER,), "1" * 64, rp.RECORDS, "weights")
    ledger = TrainingPipelineLedger([data, tokenizer, pretrained])
    backward = PipelineStageRecord("prealign", ("1" * 64,), "2" * 64, TARGETS, "features")
    refuse(ledger.append, backward)
    rp.generation.publish(directory)
    profile, features, train, held, collator = build(directory)
    require(primary_digest(features) == PRIMARY, "primary bit code changed")
    require(distance(collator, "a", "æ")[0] > 0, "expansion lost")
    require(distance(collator, "a", "A") == (0, 0, 1), "tertiary distance")
    require(distance(collator, "e", "é") == (0, 1, 1), "secondary distance")
    require(distance(collator, "é", "e\u0301") == (0, 0, 0), "canonical equivalence")
    pin = sha256_text(canonical_json([asdict(p) for p in train + held]))
    require(pin == TARGETS, "labels differ from table oracle")
    require(profile.digest == TOKENIZER, "tokenizer pin")


PRIMARY = "eb157912c4435a0afda5600d800e5b19b45040da285eb01fcb88cf4577a25f68"
TARGETS = "4f91d021daa2c2f19c1d1bc1c64bf87d656177514d8576cb6fab987defb5c12b"
TOKENIZER = "fcd34b3e50ebd49e7197e1daedff53d0fc87aa5d7ec281380263b269935ddeba"


def _hangul_pairs(ids, rows, source, distractors, latin):
    """Balance LV and LVT syllables. Reserve five initial consonants for evaluation."""

    def split(initials, count, other, lower):
        pairs = []
        for i in range(count):
            lead = initials[i % len(initials)]
            # Use distinct medial vowels on a second pass through the same leads.
            vowel = (i * 5) % 21
            tail = 0 if i % 2 == 0 else 1 + (i * 11) % 27
            a = chr(0xAC00 + (lead * 21 + vowel) * 28 + tail)
            # Hangul has no Mn signs in the catalog. The second negative
            # script is also Lo, so category alone cannot solve the task.
            for b in (a, chr(0x1100 + lead), other[i], lower[i]):
                pairs.append(
                    Pair(
                        (ids[a], ids[b]),
                        label(rows[ord(a)], rows[ord(b)]),
                        distance(source.collator, a, b),
                        source.security.confusable(a, b),
                    )
                )
        return tuple(pairs)

    leads = sorted(range(19), key=lambda i: sha256_text(chr(0x1100 + i)))
    fit = split(leads[:14], 20, distractors[:20], latin[:20])
    held = split(leads[14:], 6, distractors[20:26], latin[20:26])
    return _checked_pairs(fit, held)


def rtl_pairs(rows, source, script):
    """Direct SLM-7 control for uncased scripts. Split scalars before pairing."""
    _, _, ids = rp.alphabet(rows)

    def sample(code, *categories):
        return sorted(
            (
                chr(cp)
                for cp, row in rows.items()
                if row["script"] == code
                and row["general_category"] in categories
                and rp.nfc_lf(chr(cp)) == chr(cp)
            ),
            key=sha256_text,
        )

    if script == "Hang":
        return _hangul_pairs(ids, rows, source, sample("Tibt", "Lo"), sample("Latn", "Ll"))

    letters = sample(script, "Lo")
    # Tamil (3 Mn), Kannada (8 Mn) and Sinhala (6 Mn) need Mc to supply ten
    # distinct signs. Sort the combined pool once before splitting.
    marks = (
        sample(script, "Mn", "Mc") if script in ("Taml", "Knda", "Sinh") else sample(script, "Mn")
    )
    latin = sample("Latn", "Ll")
    if len(letters) < 26 or len(marks) < 10 or len(latin) < 26:
        raise ValueError("insufficient uncased examples")

    def split(bases, signs, distractors):
        result = []
        for i, (a, other) in enumerate(zip(bases, distractors, strict=True)):
            for b in (a, bases[(i + 1) % len(bases)], signs[i % len(signs)], other):
                result.append(
                    Pair(
                        (ids[a], ids[b]),
                        label(rows[ord(a)], rows[ord(b)]),
                        distance(source.collator, a, b),
                        source.security.confusable(a, b),
                    )
                )
        return tuple(result)

    fit = split(letters[:20], marks[:8], latin[:20])
    held = split(letters[20:26], marks[8:10], latin[20:26])
    return _checked_pairs(fit, held)


def _checked_pairs(fit, held):
    if {i for p in fit for i in p.ids} & {i for p in held for i in p.ids}:
        raise ValueError("held-out scalar contamination")
    if any([p.route for p in part] != [1, 1, 0, 0] * n for part, n in ((fit, 20), (held, 6))):
        raise ValueError("unexpected uncased script labels")
    return fit, held


@dataclass(frozen=True)
class Pins:
    tokenizer: str
    targets: str
    primary: str


LATIN_PINS = Pins(TOKENIZER, TARGETS, PRIMARY)
RTL_PINS = {
    "Hebr": Pins(
        "1a0c8c201be97eee8af1a70f5a22cad5548bb19869c71efb7626a556f7efbb83",
        "5c734b754a560ec505546e5c76978f584427fa64ebc2b70c5a84bac162d29327",
        "2e458f7df24b2e41088188fe3477bcea9d589ece29f87a01e2c66c3de4d7ceaf",
    ),
    "Arab": Pins(
        "55a6f8a27b79e42b81b71a51b60099cb3e51d548d6db24869077ae4930d4d334",
        "9fb6fd13f233b26b7e44e227f9c4f0ebfd4cfb34c4bcc9d947424afef521de44",
        "5f2fcfa30cb1efdc7471f765a0d60053cd0bcd4ffba350227e23d245c41f5805",
    ),
    "Syrc": Pins(
        "ab3644791ca1a2024972e49d2ada805e26564ae67f4a93c10b6e78694f9c40f7",
        "d63d4c9213d447a893e9545d0931da9d20ff2e931cf8cd1d429c2ca47da1e8bb",
        "f9b7d97d55e2063c1a4501d84a05df113ff17ebf4d300cefbbfe5f5965ff9182",
    ),
    "Thaa": Pins(
        "547384df4fff6ecb173fa28c38a02b536b0a66f10b93aad337c413986b450bf9",
        "aa69c7317a9249d831df0208e85c5e2c7896ca1ea0e23bb9134b99941e9ffd15",
        "abcddc385cb31bd5fc84d37233ab215f536066f928cda3cc363e304a507c7be1",
    ),
    "Nkoo": Pins(
        "39088141b4cbf17d2931e25115a88fc2d7da050193df97ead2b54118531fd348",
        "bb08537174cf4801d2e129a3b8d1666781c373cc6bba9df1cec225387a1905ed",
        "3b55aef7f65fac1274aa1dac8f2104c3ccab786395e81af377ddea7f327cdf33",
    ),
    "Deva": Pins(
        "1a2acd1a6e4512198ceb90ba9963aad426fb77fa9aa6713be21d90d5b63a1eb4",
        "30ba493174789a660013ed856525cf930f9f62793c4044281feb0c68d31016d7",
        "c7a323cd98ce93f272c8d76652f0ab840873059f5bd363f3bd145ab48ec3034b",
    ),
    "Beng": Pins(
        "63534bf82f69ab02dddd18805d559c1cb424897aaf331f6eeb5bdc9faab651f4",
        "93a8d8ee8b91bd96062ccbeb79a5f9c821e77e5008b5f7583f809100898577b4",
        "4623157ca5f817ee7c5292a80f0c1629d13f23976fa57bfcd2f233122671dafd",
    ),
    "Guru": Pins(
        "a222539381ace797ab886ca07fb73178b115443e28c7631af4ed1565e35c60de",
        "448368585e0858ce6c51d154eb74d8fa2ea84eb95aa0bfa0cfa1908db500fdb4",
        "9474f6f2853d2600c4f8bce0f40022111e0ed48c8c70ecb87817c397647f37a4",
    ),
    "Gujr": Pins(
        "f3ec463b6d29b9b23a6e07c0d0c262b1e0251461b93b9e9e2a1020016a41255e",
        "15a2236e2214559644321cc3bc54ca2b4ba5eeb56ea35d64ff5ab8a053c6bb6e",
        "3ef8e5ae7bece8ce76771bc08eb633a16bdd25ce11a9dd87c86903cae760e25d",
    ),
    "Orya": Pins(
        "266d0b32fd01210c834428c376d4938fca37d1c5b91c5fd41eabcfc00b3a120f",
        "61d59e4934df1d8e478ab2ac6cf82738556060ade4eb4cbd333b46b6057cfc1e",
        "4b01ed7c979b19d24e5dcb0b759c90f6368ea8583cc44e2016cd8f83a7a8df2c",
    ),
    "Taml": Pins(
        "cffd3dffb0b1e65d01fb6ca8f553a4317ec157ac53c20f313266c58c2e6f01cb",
        "80e77ba21175d629a6f48f83c329b091e8169dab3749d95fed6085d2926a889c",
        "21a2c7a0d891966e3537cf8ed3a8cf5e172a69981ab6dad156be886ab461e6f0",
    ),
    "Telu": Pins(
        "d95a2468f6e259c79850eedb5b8fa73a3da4bc7c39e6d16b062cb57b399ffcb3",
        "20ec5faab2041f28f888d79b9ba2329d0280e3fc11a84d876ee0c47dd6f2b68a",
        "550738dfd2dfbc7d3adb4dd1851e5fb9399e6275c42570d5ed7714d792415421",
    ),
    "Knda": Pins(
        "21dd6aa7d98f4316242f0c3cce938257a8d911b5fc119c80297cff2ddb9c0bd7",
        "28bf25886ec4cfaf8f239ddf44c57b7e83d946b97268cb3813436c65fe7c4dfe",
        "e1fc6b18835b09e55998cbfe16ff87a5c6b21e193d3cdb627af2b54edcccba83",
    ),
    "Mlym": Pins(
        "18aa3bd8864b6e92c737be96bdf7cfff3bd31e02a96b815c7e75d8c802fa5721",
        "b133e1407b89bdde483a4a288631f645365bd85b30955d813cdbbaf564fa5f1f",
        "520e7bbfc82f7ea5f55f4fe02f570e092e34e03b6861256247486abd43a93a7a",
    ),
    "Sinh": Pins(
        "dde24689c20ed71f7bd8b7f5b8f0242c85db75115f3f65053dfea06b20d6b186",
        "e9841c5e1a345ebca8292851a31a6aa971fe4f8fad9ab35b5b7ede88e3136d4f",
        "821b4f28c612041707d12da7fa905692624de4b318f090b0ab48c03ffe74dd62",
    ),
    "Thai": Pins(
        "45a7b465a4337e3de5c60ec8bf0d8f8ad5f513882de2540c484b958b4c308e42",
        "599907ef55d04210106513c58ed45e6face8a5c7d4c173da2f50d2295ed065a2",
        "3f143cba9ddf62264e33158c693a32c4251fcd0a83323084aee46076daf009ee",
    ),
    "Laoo": Pins(
        "1ee249ad9ec0625f37fbf07f25fc1dcfc59d89b2c170fa33e07b5b163ecf2d1d",
        "23b489a5e15098dc449227c4f8da626edbc0857aac14ced351af6e68ce388283",
        "46a6858a68830980c258db456a9f19afadfa34e389b1f59e28b0bffd0d861c71",
    ),
    "Tibt": Pins(
        "a385c6e6a87bc0b13847720aa57dbbd9e9a647b4ecec620a0198970ddfa79b5b",
        "3a17b036f467404283ca3dfbb55363afc32c5829fe2394f5239cb11a8c86a864",
        "3eadd0538b8c4fb68f176b14bf29ca067f15522d8737c22cc7ce0166e6223b95",
    ),
    "Hang": Pins(
        "802197ed65f159bf7e38185e224a04cccc3cff8585d5e45f1f3cab8ccc08a730",
        "5646403aa1bddef269d181875f5980aa00050b4c2e7fc9ccd04a9feec6e2823b",
        "2f75104daeb79efe4f786dee9ea9287c33800a39d9fce5453aa2a4d6768dc6a0",
    ),
}


def rtl_inputs(rows, source, script, profile):
    """Verify all model inputs against the same repertoire before fitting."""
    fit, held = rtl_pairs(rows, source, script)
    features = [profile.features.get(i) for i in range(profile.bpe.vocab_size)]
    targets = [asdict(p) for p in fit + held]
    pins = Pins(profile.digest, sha256_text(canonical_json(targets)), primary_digest(features))
    if pins != RTL_PINS[script] or source.profile != profile.spec.profile:
        raise ValueError("uncased pre-alignment input drift")
    return features, fit, held
