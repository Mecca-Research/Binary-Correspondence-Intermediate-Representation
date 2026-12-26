"""IF-9's telecom workload: S1AP control-plane messages, decoded and dispatched to a typed handler.

**The module and the messages.** S1AP is 3GPP TS 36.413's protocol between an LTE base station and
its core. asn1c's pinned checkout (`tools/compare/pins.json`) carries it, in two parts:
- `examples/s1ap-14.4.0.asn1`: the six modules of v14.4.0, extracted from the specification's text
  under 3GPP's copyright;
- nine APER captures, from nextepc's tests (`examples/sample.source.S1AP`).

Both are read from that checkout at the digests pinned here, never vendored. The RRC module beside
them (`rrc-7.1.0.asn1`) says further use is strictly prohibited, so it is not used. The tenth
capture there, `sample-DownlinkNASTransport-1.aper`, is no S1AP-PDU (its octets fail X.691's
padding rule as one), so it is not used either.

**The tape.** The nine captures, then `GENERATED` messages from IF-3's generator. Each generated
value's open types are given as `Contained` of the values their tables select, so its APER carries
them resolved, every one: a value written as DER, read back by the oracle's DER (which resolves
them), and wrapped (`schema.as_contained`). Each message is framed, after a u32 count, as a u32
length and the message's canonical APER octets.

**The work** (§4.2: decode plus dispatch to a typed handler). Each message is decoded, and every open
type is resolved to its typed value: the elementary procedure, then every protocol IE. Each message
is then dispatched to a typed handler, which folds the alternative, the procedure code, the
criticality and whether the procedure resolved. For each IE it folds the count first, then the IE's
id, its criticality and whether it resolved (`fold`).

**Same work** means both drivers' folds equal `fold`, and each driver re-encodes what it decoded to
the tape, octet for octet.
"""

from __future__ import annotations

import hashlib
import os
import struct

from .schema import FOLD_INIT

MODULE = "examples/s1ap-14.4.0.asn1"
MODULE_SHA256 = "2da94cebe5dc5facc3cb7b49df0481f81b20a5bc49295c8c2fb76d28f5ec4692"
CAPTURES = "examples/sample.source.S1AP"
#: The S1AP-PDU captures, by name, at their pinned digests.
CAPTURE_SHA256 = {
    "sample-S1AP-PDU-1.aper": "7a6953604fd6e15aced04ff17fe155050c4e9f4e258a117897109bf07410325b",
    "sample-S1AP-PDU-2.aper": "650ba43f3e3a32c8d718ddebe8f46f9b4889b81f8b2634489ec18d9ff108f50d",
    "sample-S1AP-PDU-3.aper": "71a13e00ef1657360e409fbf1ad384cdc1d60ed7afb6308df90bcb2d9460c883",
    "sample-S1AP-PDU-4.aper": "15ffd5b531b0a33661322abdb0f7589ca010ab76c43529621722d00b386e5270",
    "sample-S1AP-PDU-5.aper": "e80d7475f4a62b2857122ccc94fc822b5236b3df11746fb219ed93838b50c56b",
    "sample-S1AP-PDU-7.aper": "11b9554d04accabd3150999d20d31f4d81a08ac3ae2eb9ea67aeeb55dc971923",
    "sample-S1AP-PDU-8.aper": "95b545a24f2ec337971cec446349d1a7e6a75d9fa54595cce6175428c00d2f34",
    "sample-S1AP-PDU-9.aper": "e254a4f9445c7b00d8cb0cad0de7e9cb86b6f4259938503b7c7da10ae3af11d2",
    "sample-S1AP-PDU-10.aper": "6f6ff65d35af3abc1b5ec4bd11aa2dec93648f43721033e5aa48584930116c77",
}
ROOT = "S1AP-PDU"
#: The generator's seeds: one message each.
GENERATED = 2000
OUTCOMES = ("initiatingMessage", "successfulOutcome", "unsuccessfulOutcome")
_MASK = (1 << 64) - 1


class TelecomError(Exception):
    """A pinned input that is not the pinned octets, or a tape that is no framing of messages."""


def _pinned(path: str, sha256: str) -> bytes:
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        raise TelecomError(f"{path}: {exc}") from None
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise TelecomError(f"{path}: SHA-256 {got} is not the pinned {sha256}")
    return data


def load(asn1c: str) -> dict:
    """S1AP's types, compiled by BCIR's front end from asn1c's pinned copy of the six modules."""
    from bcir.frontends.asn1 import corpus

    text = _pinned(os.path.join(asn1c, MODULE), MODULE_SHA256).decode("utf-8")
    modules = [corpus.Module("s1ap", n, t) for n, t in corpus.extract_rfc_modules(text)]
    lowered: dict = {}
    rows = corpus.census(modules, ["s1ap"], lowered_out=lowered)
    refused = {k: r for k, r in rows.items() if r["status"] != "compiled"}
    if refused:
        raise TelecomError(f"S1AP does not compile: {refused}")
    types: dict = {}
    for module in lowered.values():
        types.update(module.types)
    return types


def _aper(kind, value) -> bytes:
    from bcir.asn1 import per

    return per.encode_per(kind, value, variant=per.PerVariant.ALIGNED)


def _read(kind, data: bytes):
    from bcir.asn1 import per

    return per.decode_per(data, kind, variant=per.PerVariant.ALIGNED)


def messages(asn1c: str, types: dict, count: int = GENERATED) -> list[bytes]:
    """The captures, then `count` generated messages with every open type resolved; each the
    oracle's canonical APER, which it decodes back to a value that re-encodes to the same octets."""
    from bcir.asn1.generate import random_value
    from bcir.asn1.schema import DER, Strictness, as_contained
    from bcir.asn1.tlv import decode_one, encode_tlv

    pdu = types[ROOT]
    out = []
    for name, digest in CAPTURE_SHA256.items():
        data = _pinned(os.path.join(asn1c, CAPTURES, name), digest)
        if _aper(pdu, _read(pdu, data)) != data:
            raise TelecomError(f"{name}: the oracle's APER of what it reads is not the capture")
        out.append(data)
    for seed in range(count):
        value = random_value(pdu, seed)
        der = decode_one(encode_tlv(pdu.encode(value)))
        resolved = pdu.decode(der, strictness=Strictness.DER)  # DER resolves each open type
        data = _aper(pdu, as_contained(pdu, resolved, DER))
        if _aper(pdu, _read(pdu, data)) != data:
            raise TelecomError(f"seed {seed}: the oracle does not read back what it wrote")
        out.append(data)
    return out


def tape(msgs: list[bytes]) -> bytes:
    """The messages framed: a u32 count, then each as a u32 length and its octets."""
    return struct.pack("<I", len(msgs)) + b"".join(struct.pack("<I", len(m)) + m for m in msgs)


def frames(data: bytes) -> list[bytes]:
    """`tape` read back; anything else is refused."""
    if len(data) < 4:
        raise TelecomError("a tape starts with a u32 count")
    (count,) = struct.unpack_from("<I", data)
    pos, out = 4, []
    for i in range(count):
        if len(data) - pos < 4:
            raise TelecomError(f"message {i}: no length")
        (n,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if len(data) - pos < n:
            raise TelecomError(f"message {i}: {n} octets, {len(data) - pos} left")
        out.append(data[pos : pos + n])
        pos += n
    if pos != len(data):
        raise TelecomError(f"{len(data) - pos} octets after the last message")
    return out


def _f(h: int, v: int) -> int:
    return ((h ^ (v & _MASK)) * 0x100000001B3) & _MASK


def fold(types: dict, msgs: list[bytes]) -> str:
    """The typed handler's fold over every message, as the oracle decodes them: 16 hex digits."""
    pdu = types[ROOT]
    h = FOLD_INIT
    for data in msgs:
        alt, body = _read(pdu, data)
        h = _f(h, OUTCOMES.index(alt))
        h = _f(h, body["procedureCode"])
        h = _f(h, body["criticality"])
        resolved = body.get("value.resolved")
        h = _f(h, 0 if resolved is None else 1)
        if isinstance(resolved, dict) and "protocolIEs" in resolved:
            ies = resolved["protocolIEs"]
            h = _f(h, len(ies))
            for ie in ies:
                h = _f(h, ie["id"])
                h = _f(h, ie["criticality"])
                h = _f(h, 1 if "value.resolved" in ie else 0)
    return f"{h:016x}"


# --- the drivers -------------------------------------------------------------------------------------

_DRIVER_COMMON = r"""
static size_t N_, CAP_;
static const uint8_t **F_;
static size_t *L_;
/* The tape's frames, pointed at in place: 0, or 2 when it is no framing of messages. */
static int s1_frames(const uint8_t *in, size_t n) {
  dr_in r = {in, n, 0, 0};
  uint32_t count = dr_u32(&r), i;
  if (r.bad) return 2;
  if (count > CAP_) { /* once, from the first input: nothing is allocated inside a timed call after */
    CAP_ = count;
    F_ = (const uint8_t **)dr_alloc(count ? count : 1, sizeof *F_);
    L_ = (size_t *)dr_alloc(count ? count : 1, sizeof *L_);
    s1_grow(count);
  }
  for (i = 0; i < count; i++) {
    uint32_t len = dr_u32(&r);
    const uint8_t *p = dr_take(&r, len);
    if (!p) return 2;
    F_[i] = p;
    L_[i] = len;
  }
  N_ = count;
  return r.pos == n ? 0 : 2;
}
/* Every held message encoded and framed into [out, out + cap). */
static int s1_encode_all(uint8_t *out, size_t cap, size_t *len) {
  size_t pos = 4, i;
  if (cap < 4) return 1;
  for (i = 0; i < 4; i++) out[i] = (uint8_t)(N_ >> (8 * i));
  for (i = 0; i < N_; i++) {
    size_t n = 0, k;
    int st;
    if (cap - pos < 4) return 1;
    st = s1_encode_one(i, out + pos + 4, cap - pos - 4, &n);
    if (st) return st;
    for (k = 0; k < 4; k++) out[pos + k] = (uint8_t)(n >> (8 * k));
    pos += 4 + n;
  }
  *len = pos;
  return 0;
}
static uint8_t *T_;
static size_t TCAP_;
static int s1_build(const uint8_t *tape, size_t n) { return s1_decode(tape, n); }
static int s1_encode(uint8_t *out, size_t cap, size_t *len) { return s1_encode_all(out, cap, len); }
static void s1_tape(dr_out *o) {
  size_t len = 0;
  if (!T_) { TCAP_ = 64u * (1u << 20); T_ = (uint8_t *)dr_alloc(TCAP_, 1); }
  if (s1_encode_all(T_, TCAP_, &len) == 0) dr_put(o, T_, len);
}
"""


def bcir_source(types: dict, prefix: str = "s1_") -> tuple[str, dict]:
    """BCIR's driver: S1AP-PDU's generated APER codec, each message decoded with its open types
    resolved (`v_sel`), and the typed handler a `switch` over the procedure each one resolved to."""
    from bcir.asn1.cgen import APER, CModel, generate

    out = generate(types, [ROOT], prefix=prefix, rules=[APER])
    model = CModel(types, [ROOT], prefix)
    root = model.root_type(ROOT)
    P = prefix
    arms = []
    for index, alt in enumerate(root.members):
        msg = alt.kind
        value = next(m for m in msg.members if m.name == "value")
        cases = []
        for sel, t in enumerate(value.contained, 1):
            ies = next((m for m in getattr(t, "members", ()) if m.name == "protocolIEs"), None)
            if t is None or t.wrapper or ies is None or ies.kind.kind != "seqof":
                continue
            item = next((m for m in ies.kind.element.kind.members if m.name == "value"), None)
            # an IE set with no row (`{ ... }`, NASDeliveryIndication's) resolves nothing: 0
            resolved = (
                "x->protocolIEs.v[i].value_sel != 0u" if item is not None and item.keys else "0u"
            )
            cases.append(
                f"      case {sel}u: {{\n"
                f"        const {P}{t.cname} *x = m->value_val.{t.cname};\n"
                f"        size_t i;\n        h = dr_fold(h, (uint64_t)x->protocolIEs.n);\n"
                f"        for (i = 0; i < x->protocolIEs.n; i++) {{\n"
                f"          h = dr_fold(h, (uint64_t)x->protocolIEs.v[i].id);\n"
                f"          h = dr_fold(h, (uint64_t)x->protocolIEs.v[i].criticality);\n"
                f"          h = dr_fold(h, {resolved});\n"
                f"        }}\n        break;\n      }}\n"
            )
        arms.append(
            f"  case {index}u: {{\n    const {P}{msg.cname} *m = &p->u.{alt.field};\n"
            f"    h = dr_fold(h, {index}u);\n"
            f"    h = dr_fold(h, (uint64_t)m->procedureCode);\n"
            f"    h = dr_fold(h, (uint64_t)m->criticality);\n"
            f"    h = dr_fold(h, m->value_sel != 0u);\n"
            f"    switch (m->value_sel) {{\n" + "".join(cases) + "      default:\n        break;\n"
            "    }\n    break;\n  }\n"
        )
    R = root.cname
    driver = (
        f"/* IF-9: BCIR's generated APER codec on S1AP -- emitted by bcir.compare.telecom. */\n"
        f'#include "driver.h"\n#include "{out.header_name}"\n'
        f"static {P}{R} *M_;\nstatic {P}arena A_;\n"
        f"static void s1_grow(size_t n) {{ M_ = ({P}{R} *)dr_alloc(n ? n : 1, sizeof *M_); }}\n"
        f"static int s1_encode_one(size_t i, uint8_t *out, size_t cap, size_t *len) {{\n"
        f"  return {P}aper_encode_{R}(&M_[i], out, cap, len);\n}}\n"
        f"static int s1_decode(const uint8_t *in, size_t n);\n"
        + _DRIVER_COMMON
        + f"static int s1_decode(const uint8_t *in, size_t n) {{\n"
        f"  size_t i;\n  int st = s1_frames(in, n);\n  if (st) return st;\n"
        f"  if (!A_.base) {{ A_.cap = 64u * n + (1u << 20); A_.base = (uint8_t *)dr_alloc(A_.cap, 1); }}\n"
        f"  A_.used = 0;\n"
        f"  for (i = 0; i < N_; i++)\n"
        f"    if ((st = {P}aper_decode_{R}(F_[i], L_[i], &M_[i], &A_)) != 0) return st;\n"
        f"  return 0;\n}}\n"
        f"static uint64_t s1_one(const {P}{R} *p, uint64_t h) {{\n  switch (p->tag) {{\n"
        + "".join(arms)
        + "  default:\n    break;\n  }\n  return h;\n}\n"
        "static uint64_t s1_consume(void) {\n  uint64_t h = DR_FOLD_INIT;\n  size_t i;\n"
        "  for (i = 0; i < N_; i++) h = s1_one(&M_[i], h);\n  return h;\n}\n"
        "int main(int argc, char **argv) {\n"
        '  dr_codec c = {"bcir-aper", s1_build, s1_encode, s1_decode, s1_consume, s1_tape, NULL};\n'
        "  return dr_main(argc, argv, &c);\n}\n"
    )
    return driver, {"links": out.links, out.header_name: out.header, f"{prefix}codec.c": out.source}


def asn1c_messages(gen: str) -> dict:
    """Each outcome's procedures as asn1c names them, read from the headers it wrote: the outcome's
    `<Outcome>__value_PR_<X>`, then, when `X`'s struct holds `protocolIEs`, the header holding it
    and the enumerator asn1c gives an IE whose id the set does not name -- `asn1cUnknown`, the
    alternative it adds to an extensible IE set to carry such an IE's octets -- or "0" where it
    adds none; (X, None, None) otherwise. A file keeps the module's hyphens; an identifier not."""
    import glob
    import re

    structs = {}  # struct name -> (its header, its body)
    unknown = {}  # IE struct name -> its asn1cUnknown enumerator
    for header in sorted(glob.glob(os.path.join(gen, "*.h"))):
        with open(header, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        for m in re.finditer(r"typedef struct (\w+) \{(.*?)\} \1_t;", text, re.S):
            structs.setdefault(m.group(1), (os.path.basename(header), m.group(2)))
        for m in re.finditer(r"\b((\w+)__value_PR_asn1cUnknown\d*)\b", text):
            unknown.setdefault(m.group(2), m.group(1))
    out = {}
    for outcome in ("InitiatingMessage", "SuccessfulOutcome", "UnsuccessfulOutcome"):
        try:
            with open(os.path.join(gen, f"{outcome}.h"), encoding="utf-8") as fh:
                text = fh.read()
        except OSError as exc:
            raise TelecomError(f"asn1c wrote no {outcome}.h: {exc}") from None
        names = re.findall(rf"\b{outcome}__value_PR_(\w+)", text)
        procs = []
        for name in dict.fromkeys(n for n in names if n != "NOTHING"):
            header, body = structs.get(name, (None, ""))
            held = re.search(r"\b(\w+)_t\s+protocolIEs;", body)
            if not held:
                procs.append((name, None, None))
                continue
            container = structs.get(held.group(1), (None, ""))[1]
            ie = re.search(r"A_SEQUENCE_OF\(struct (\w+)\)", container)
            if not ie:
                raise TelecomError(
                    f"{name}'s container {held.group(1)} holds no IE struct asn1c wrote"
                )
            procs.append((name, header, unknown.get(ie.group(1), "0")))
        if not procs:
            raise TelecomError(f"{outcome}.h names no procedure")
        out[outcome] = procs
    # each container holds its IEs as `struct <X>IEs *`, declared and no more where the headers
    # do not include their dependencies (`-fno-include-deps`): the walk needs their definitions
    out["_ies"] = sorted({h for name, (h, _) in structs.items() if name.endswith("IEs")})
    return out


def asn1c_source(gen: str) -> str:
    """asn1c's driver: its APER decoder (canonical, as BCIR's) into the structs it allocates, every
    open type resolved by asn1c's own information object tables, and the same typed handler."""
    procs = asn1c_messages(gen)
    ies = procs.pop("_ies")
    arms = []
    for index, (outcome, field) in enumerate(
        (("InitiatingMessage", "initiatingMessage"), ("SuccessfulOutcome", "successfulOutcome"),
         ("UnsuccessfulOutcome", "unsuccessfulOutcome"))
    ):  # fmt: skip
        cases = "".join(
            f"      case {outcome}__value_PR_{name}: WALK(m->value.choice.{name}, {unk}); break;\n"
            for name, has, unk in procs[outcome]
            if has
        )
        arms.append(
            f"  case S1AP_PDU_PR_{field}: {{\n    const {outcome}_t *m = p->choice.{field};\n"
            f"    h = dr_fold(h, {index}u);\n"
            f"    h = dr_fold(h, (uint64_t)m->procedureCode);\n"
            f"    h = dr_fold(h, (uint64_t)m->criticality);\n"
            f"    h = dr_fold(h, m->value.present != {outcome}__value_PR_NOTHING);\n"
            f"    switch (m->value.present) {{\n" + cases + "      default:\n        break;\n"
            "    }\n    break;\n  }\n"
        )
    includes = "".join(
        f'#include "{h}"\n'
        for h in dict.fromkeys(
            [*(h for outcome in procs.values() for _name, h, _u in outcome if h), *ies]
        )
    )
    return (
        "/* IF-9: asn1c's APER codec on S1AP -- emitted by bcir.compare.telecom. */\n"
        '#include "driver.h"\n#include "S1AP-PDU.h"\n#include "InitiatingMessage.h"\n'
        '#include "SuccessfulOutcome.h"\n#include "UnsuccessfulOutcome.h"\n'
        + includes
        + "static S1AP_PDU_t **M_;\n"
        "static void s1_grow(size_t n) { M_ = (S1AP_PDU_t **)dr_alloc(n ? n : 1, sizeof *M_); }\n"
        "static int s1_encode_one(size_t i, uint8_t *out, size_t cap, size_t *len) {\n"
        "  asn_enc_rval_t er = asn_encode_to_buffer(0, ATS_ALIGNED_CANONICAL_PER, &asn_DEF_S1AP_PDU, M_[i], out, cap);\n"
        "  if (er.encoded < 0) return 4;\n  if ((size_t)er.encoded > cap) return 1;\n"
        "  *len = (size_t)er.encoded;\n  return 0;\n}\n"
        "static int s1_decode(const uint8_t *in, size_t n);\n"
        + _DRIVER_COMMON
        + "static int s1_decode(const uint8_t *in, size_t n) {\n"
        "  size_t i;\n  int st = s1_frames(in, n);\n  if (st) return st;\n"
        "  for (i = 0; i < N_; i++) {\n"
        "    asn_dec_rval_t rv;\n"
        "    if (M_[i]) { ASN_STRUCT_FREE(asn_DEF_S1AP_PDU, M_[i]); M_[i] = 0; } /* asn1c allocates */\n"
        "    rv = asn_decode(0, ATS_ALIGNED_CANONICAL_PER, &asn_DEF_S1AP_PDU, (void **)&M_[i], F_[i], L_[i]);\n"
        "    if (rv.code != RC_OK) return 3;\n"
        "  }\n  return 0;\n}\n"
        "#define WALK(x, unknown) do { \\\n"
        "    int i_; \\\n"
        "    h = dr_fold(h, (uint64_t)(x)->protocolIEs.list.count); \\\n"
        "    for (i_ = 0; i_ < (x)->protocolIEs.list.count; i_++) { \\\n"
        "      h = dr_fold(h, (uint64_t)(x)->protocolIEs.list.array[i_]->id); \\\n"
        "      h = dr_fold(h, (uint64_t)(x)->protocolIEs.list.array[i_]->criticality); \\\n"
        "      h = dr_fold(h, (x)->protocolIEs.list.array[i_]->value.present != 0 && \\\n"
        "                     (int)(x)->protocolIEs.list.array[i_]->value.present != (int)(unknown)); \\\n"
        "    } \\\n  } while (0)\n"
        "static uint64_t s1_one(const S1AP_PDU_t *p, uint64_t h) {\n  switch (p->present) {\n"
        + "".join(arms)
        + "  default:\n    break;\n  }\n  return h;\n}\n"
        "static uint64_t s1_consume(void) {\n  uint64_t h = DR_FOLD_INIT;\n  size_t i;\n"
        "  for (i = 0; i < N_; i++) h = s1_one(M_[i], h);\n  return h;\n}\n"
        "int main(int argc, char **argv) {\n"
        '  dr_codec c = {"asn1c-aper", s1_build, s1_encode, s1_decode, s1_consume, s1_tape, NULL};\n'
        "  return dr_main(argc, argv, &c);\n}\n"
    )
