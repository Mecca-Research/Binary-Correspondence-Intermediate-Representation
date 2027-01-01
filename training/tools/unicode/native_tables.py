"""Lower the verified Unicode 17 inputs to the immutable word tables in bcir_unicode.h."""

from __future__ import annotations

from bisect import bisect_right
import hashlib
import sys
import tempfile
from array import array
from collections import defaultdict
from pathlib import Path

import fetch
import generation
import collate
import security
import segment
import ucd
import wire
from bcir.hosted.training import (
    unicode_profiles,
    unicode_breaks,
    unicode_normalize,
    unicode_segment,
)

G = "Other CR LF Control Extend Regional_Indicator Prepend SpacingMark L V T LV LVT ZWJ".split()
W = (
    "Other CR LF Newline Extend Format ZWJ WSegSpace ALetter Hebrew_Letter Numeric "
    "Katakana ExtendNumLet Regional_Indicator MidLetter MidNumLet MidNum Single_Quote Double_Quote"
).split()
INCB = ["None", "Consonant", "Linker", "Extend"]
FORMS = ("NFC", "NFD", "NFKC", "NFKD")
MAGIC = 0x31435542
WIDTH = 25
LIMIT = 0x110000
SCRIPT = wire.SCRIPTS + ["Zzzz"] + sorted(security._CJK)


# Latin, CJK and the recommended set are encoded in the header, in the
# same coordinate system as the per-scalar augmented Script_Extensions.
def mask(names, vocabulary):
    return sum(1 << vocabulary.index(name) for name in set(names))


def limbs(bits, n=6):
    if bits >> (32 * n):
        raise ValueError("Unicode bit field overflow")
    return [(bits >> (32 * i)) & 0xFFFFFFFF for i in range(n)]


def words(data):
    if sys.byteorder != "little" or array("I").itemsize != 4:
        raise ValueError("native image requires little-endian 32-bit words")
    result = array("I")
    result.frombytes(data)
    return result


def _case(info):
    result = [len(info.folds), len(info.special)]
    for status, seq in info.folds:
        result.extend([ord(status), len(seq), *seq])
    for rule in info.special:
        for seq in (*rule[:3], " ".join(rule.conditions).encode("ascii")):
            result.extend([len(seq), *seq])
    return result


def lower(source):
    """Build the cold, range-coded representation once, before layout selection."""
    with tempfile.TemporaryDirectory() as tmp:
        snap = generation._publish(Path(tmp), source)
        spec = unicode_profiles.catalog_pin(snap.digest)
        if (spec.profile, spec.records) != (source.profile, snap.records_sha256):
            raise ValueError("unrecognized Unicode generation")
        der = (Path(tmp) / snap.generation_id / "data" / wire.FILE).read_bytes()
        if hashlib.sha256(der).hexdigest() != snap.records_sha256:
            raise ValueError("unbound DER stream")
    breaks, digest = segment.inputs()
    if digest != unicode_breaks.PINS_SHA256 or breaks != unicode_segment.packaged():
        raise ValueError("break tables disagree")
    training = unicode_normalize.packaged()
    c, s, d = source.collator, source.security, source.idna
    u = c.normalizer
    if training.engine != u:
        raise ValueError("normalization table mismatch")
    case = fetch.case_index()
    pool, offsets = array("I", [0, 0]), {}

    def intern(seq):
        tup = tuple(seq)
        if tup not in offsets:
            offsets[tup] = len(pool)
            pool.extend((len(tup), *tup))
        return offsets[tup]

    # A sorted index of UAX #44 loose keys. Keep the short name as the
    # scope so that values such as "N" cannot collide across properties.
    aliases = fetch.alias_index()
    entries = {}
    for key, value in aliases.properties.items():
        entries["p:" + key] = value.short
    for (scope, key), value in aliases.values.items():
        entries[scope + ":" + key] = value.short
    for key, value in aliases.by_name.items():
        entries["n:" + key] = f"{value.point}/{value.kind}/{value.name}"
    for index, (_, _, name) in enumerate(ucd.block_ranges(fetch.verified()[1]["Blocks.txt"]), 1):
        entries["b:" + str(index)] = name
    for point, names in aliases.by_point.items():
        entries["a:" + str(point)] = "|".join(f"{r.kind}/{r.name}" for r in names)
    table = []
    for key, value in sorted(entries.items()):
        table.extend((intern(map(ord, key)), intern(map(ord, value))))
    pool[1] = intern(table)

    # Only change points are visited for sparse maps. Include the successor
    # of every singleton so an exceptional mapping cannot leak into a gap.
    col = defaultdict(list)
    for key, elements in sorted(c.table.entries.items()):
        row = col[ord(key[0])]
        row.extend([len(key) - 1, *map(ord, key[1:]), len(elements)])
        for e in elements:
            row.extend(e)
    for lo, hi, _, _ in collate._RANGES:
        for cp in range(lo, hi + 1):
            if cp in c.assigned and cp not in col:
                col[cp] = [0, 2, *c.implicit(cp)[0], *c.implicit(cp)[1]]
    singles = set().union(
        col,
        u.combining,
        u.decomposition,
        u.folding,
        u.nfkc_cf,
        map(ord, s.profile.mapping),
        d.joining,
        s.zero,
        case.by_point,
        *u.qc.values(),
    )
    singles.update(ord(k) for k in s.representatives if len(k) == 1)
    for i, info in enumerate(s.flags.records):
        if "DI" in info.flags:
            singles.update(
                range(
                    s.flags.starts[i],
                    s.flags.starts[i + 1] if i + 1 < len(s.flags.starts) else LIMIT,
                )
            )
    cuts = singles | {p + 1 for p in singles}
    cuts.update((*s.flags.starts, *s.profile.starts, *c.flags.starts, *breaks.starts, *d.starts))
    for span in (*s.scripts.scripts, *s.scripts.extensions):
        cuts.update((span.first, span.last + 1))
    block = {}
    for i, (lo, hi, _) in enumerate(ucd.block_ranges(fetch.verified()[1]["Blocks.txt"]), 1):
        cuts.update((lo, hi + 1))
        block[hi + 1] = 0
        block[lo] = i
    ages = {}
    for lo, hi, age in ucd.age_ranges(fetch.verified(profile="characters")[1]["DerivedAge.txt"]):
        major, minor = map(int, age.split(b"."))
        cuts.update((lo, hi + 1))
        ages[lo] = (major << 4) | minor
        ages[hi + 1] = 0
    current_age = 0
    last = None
    for p in range(LIMIT):
        key = (d.bidi.get(p), p in d.marks, s.ltr[p])
        if key != last:
            cuts.add(p)
            last = key
    rows = array("I")
    current = 0
    for p in sorted(cuts):
        if p >= LIMIT:
            continue
        current = block.get(p, current)
        current_age = ages.get(p, current_age)
        cp = chr(p)
        core = s.flags.lookup(p)
        props = c.flags.lookup(p)
        script = s.scripts.lookup(p)
        scx = set(script.extensions)
        augmented = (
            set()
            if scx & {"Zyyy", "Zinh"}
            else scx.union(*(security._AUGMENT.get(x, ()) for x in scx))
        )
        seg = breaks.properties[bisect_right(breaks.starts, p) - 1]
        flags = (
            u.combining.get(p, 0)
            | G.index(seg.grapheme) << 8
            | W.index(seg.word) << 13
            | INCB.index(seg.incb) << 18
            | seg.pictographic << 20
        )
        allowed = s.profile.identifier_status(p) == "Allowed" or (
            p in u.decomposition and p not in u.compatibility and s._allowed(cp)
        )
        for i, flag in enumerate(
            (
                cp in training.whitespace,
                cp in training.controls,
                s.ltr[p],
                "DI" in core.flags,
                "XIDS" in core.flags,
                "XIDC" in core.flags,
                allowed,
                p in d.marks,
                "UIdeo" in props,
            ),
            21,
        ):
            flags |= int(flag) << i
        domain = d.lookup(p)
        attr = wire.der.IDNA.index(domain.status) | ("UDRLTC".index(d.joining.get(p, "U")) << 3)
        attr |= (wire.der.BIDI.index(d.bidi[p]) if p in d.bidi else 23) << 6
        for i, form in enumerate(FORMS):
            attr |= "YMN".index(u.qc[form].get(p, "Y")) << (12 + 2 * i)
        attr |= current_age << 20
        representative = s.confusable_class(p) if p in singles and not 0xD800 <= p <= 0xDFFF else p

        def expansion(form, p=p, cp=cp):
            if p not in u.decomposition:
                return 0
            text = u.normalize(form, cp, quick=False)
            return intern(map(ord, text)) if text != cp else 0

        row = [
            p,
            flags,
            expansion("NFD"),
            expansion("NFKD"),
            intern(map(ord, u.folding[p])) if p in u.folding else 0,
            intern(map(ord, u.nfkc_cf[p])) if p in u.nfkc_cf else 0,
            intern(map(ord, s.profile.mapping[cp])) if cp in s.profile.mapping else 0,
            intern(map(ord, domain.mapping)) if domain.status in ("mapped", "ignored") else 0,
            attr,
            s.zero.get(p, -1) + 1,
            *limbs(mask(augmented, SCRIPT)),
            intern(col[p]) if p in col else 0,
            current,
            SCRIPT.index(script.script),
            *limbs(mask(set(props + core.flags) & set(wire.PROPERTIES), wire.PROPERTIES), 2),
            mask(s.profile.identifier_type(p), wire.TYPES),
            intern(_case(case.by_point[p])) if p in case.by_point else 0,
            intern(sorted(SCRIPT.index(name) for name in scx)),
            representative + 1 if representative != p else 0,
        ]
        if len(row) != WIDTH:
            raise ValueError("unexpected native record width")
        if not rows or rows[-WIDTH + 1 :] != array("I", row[1:]):
            rows.extend(row)
    header = array("I", [MAGIC, len(rows) // WIDTH, len(pool), len(u.composition), 0, 0, WIDTH, 0])
    header.extend(words(bytes.fromhex(snap.digest + digest + snap.records_sha256)))
    for group in ({"Latn"}, security._CJK, security._RECOMMENDED - {"Cyrl", "Grek"}):
        header.extend(limbs(mask(group, SCRIPT)))
    pairs = array("I")
    for (left, right), result in sorted(u.composition.items()):
        pairs.extend((left, right, result))
    return header + rows + pool + pairs, der
