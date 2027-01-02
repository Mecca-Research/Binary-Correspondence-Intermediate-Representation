"""IF-1, IF-4: the check that `tools/asn1/codecs.py` makes, on small protocols of our own.

The tool holds the generated C of 3GPP's protocols to the oracle, out of sources that only CI fetches.
Three modules here stand for the ways in which those protocols are written: messages of containers whose
elements a table selects (BASIC-PER, aligned), messages with spare alternatives, contained encodings and
version brackets (BASIC-PER, unaligned), and the arguments of operations (BER). Their C holds, and each kind
of wrong C is found: of a check that cannot fail, a clean run over 3GPP's would say nothing.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import random
import re
import sys

from bcir.asn1 import cgen
from bcir.asn1 import tool as rails
from bcir.asn1.schema import Choice
from bcir.asn1.tags import Asn1Error
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1 import corpus as C
from bcir.tests.asn1_random_schemas import later_version

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
#: The host C compiler that the check builds with, or None: `tools/testing/faults/asn1-codecs.json` requires it.
_CC = __import__("bcir.toolchain", fromlist=["host_c_compiler"]).host_c_compiler()

_RELAY = """Relay DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Criticality ::= ENUMERATED { reject, ignore, notify }
FIELD ::= CLASS { &id INTEGER (0..65535) UNIQUE, &criticality Criticality, &Value }
  WITH SYNTAX { ID &id CRITICALITY &criticality TYPE &Value }
PROCEDURE ::= CLASS { &Start, &Done OPTIONAL, &code INTEGER (0..255) UNIQUE }
  WITH SYNTAX { START &Start [DONE &Done] CODE &code }
Fields { FIELD : Known } ::= SEQUENCE (SIZE (0..64)) OF Field {{ Known }}
Field { FIELD : Known } ::= SEQUENCE {
  id FIELD.&id ({Known}),
  criticality FIELD.&criticality ({Known}{@id}),
  value FIELD.&Value ({Known}{@id}) }
Message ::= CHOICE { start Start, done Done, ... }
Start ::= SEQUENCE { code PROCEDURE.&code ({Known}), value PROCEDURE.&Start ({Known}{@code}) }
Done ::= SEQUENCE { code PROCEDURE.&code ({Known}), value PROCEDURE.&Done ({Known}{@code}) }
Known PROCEDURE ::= { { START Setup DONE Ready CODE 1 } | { START Ready CODE 2 }, ... }
Setup ::= SEQUENCE { fields Fields {{ SetupFields }}, ... }
SetupFields FIELD ::= {
  { ID 1 CRITICALITY reject TYPE Node } | { ID 2 CRITICALITY ignore TYPE Cause } |
  { ID 3 CRITICALITY notify TYPE Address } | { ID 4 CRITICALITY ignore TYPE Cells } |
  { ID 5 CRITICALITY ignore TYPE Nothing }, ... }
Ready ::= SEQUENCE { node Node OPTIONAL, ..., name Name OPTIONAL, load INTEGER (0..255) OPTIONAL }
Node ::= INTEGER (0..4095)
Cause ::= CHOICE { radio ENUMERATED { overload, maintenance, ..., congestion }, other Nothing, ... }
Address ::= BIT STRING (SIZE (1..160, ...))
Name ::= PrintableString (SIZE (1..150, ...))
Nothing ::= NULL
Cells ::= SEQUENCE (SIZE (1..256)) OF SEQUENCE {
  cell INTEGER (0..268435455), offset INTEGER (-2147483648..2147483647) OPTIONAL,
  more Fields {{ NoFields }} OPTIONAL, ... }
NoFields FIELD ::= { ... }
END
"""
_BEARER = """Bearer DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Message ::= SEQUENCE { message CHOICE {
  c1 CHOICE { setup Setup, release Release, spare2 NULL, spare1 NULL }, future SEQUENCE { } } }
Setup ::= SEQUENCE { transaction INTEGER (0..3), extensions CHOICE { first First, future SEQUENCE { } } }
First ::= SEQUENCE {
  bearers SEQUENCE (SIZE (1..8)) OF Bearer OPTIONAL,
  inner OCTET STRING (CONTAINING Bearer) OPTIONAL,
  timers CHOICE { own OCTET STRING (CONTAINING Timers), none NULL },
  reports INTEGER,
  late OCTET STRING OPTIONAL,
  nonCritical SEQUENCE { } OPTIONAL }
Bearer ::= SEQUENCE {
  id INTEGER (1..32), offset Offset DEFAULT db0, ...,
  [[ delay ENUMERATED { ms10, ms20, spare2, spare1 } OPTIONAL, mask BIT STRING (SIZE (10)) OPTIONAL ]],
  [[ rate INTEGER (0..1023) OPTIONAL ]] }
Offset ::= ENUMERATED { db-2, db0, db2 }
Timers ::= SEQUENCE { t1 INTEGER (0..100), t2 INTEGER (0..100) OPTIONAL }
Release ::= SEQUENCE { cause ENUMERATED { loss, other }, wait INTEGER (1..16) OPTIONAL, ... }
Nothing ::= SEQUENCE { }
END
"""
_SERVICE = """Service DEFINITIONS IMPLICIT TAGS ::= BEGIN
Digits ::= OCTET STRING (SIZE (1..9))
Reason ::= ENUMERATED { busy (1), absent (2), ... }
Count ::= INTEGER (1..5)
Pin ::= NumericString (FROM ("0".."9")) (SIZE (4))
When ::= GeneralizedTime
Arg ::= SEQUENCE {
  digits [0] Digits, reason [1] EXPLICIT Reason OPTIONAL, flag [2] NULL OPTIONAL,
  count [3] Count DEFAULT 1, list [4] SEQUENCE SIZE (1..4) OF Digits OPTIONAL,
  big [5] INTEGER OPTIONAL, code [6] OBJECT IDENTIFIER OPTIONAL, ..., waiting [7] BOOLEAN OPTIONAL }
Result ::= CHOICE { done [0] Arg, failed [1] Reason, set SET { a [0] Count, b [1] Digits OPTIONAL } }
Reply ::= CHOICE { ok [0] Count, ... }
END
"""


def _tool():
    """`tools/asn1/codecs.py`, or None where there is no checkout of it (an installed wheel) or no compiler."""
    path = os.path.join(_ROOT, "tools", "asn1", "codecs.py")
    if not os.path.isfile(path):
        return None
    name = "bcir_asn1_codecs_tool"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def _types(text: str, *names: str) -> dict:
    types = compile_module(text, "t.asn1").module.types
    return {name: types[name] for name in names or types}


def test_the_c_of_a_protocol_of_each_kind_is_held_to_the_oracle():
    """Written, read, spelled in another way and damaged octets alike on both, with the open types read as
    values: nothing is found, and there was something of each to find, of a type that is a NULL as of another.
    The thorough tier runs the C under ASan and UBSan."""
    tool = _tool()
    if tool is None or _CC is None:
        return
    cc, flags = _CC, ()
    if os.environ.get("BCIR_THOROUGH") == "1":
        from bcir.tests.test_gen_c import _sanitizing_compiler

        flags = tool._SANITIZE
        cc = _sanitizing_compiler(flags)
        assert cc, "the thorough tier needs a compiler that runs a program under ASan and UBSan"
    for name, text, rule in (
        ("relay", _RELAY, "baper"),
        ("bearer", _BEARER, "buper"),
        ("service", _SERVICE, "ber"),
    ):
        types = _types(text)
        later = _types(later_version(text))
        row = tool.check(name, types, rule, cc=cc, seeds=6, damaged=6, flags=flags, later=later)
        assert not row.findings, (name, row.findings[:3])
        assert row.types == len(types) and not row.no_value, row.text()
        assert row.values == row.relayed == 6 * row.types, row.text()
        # the types of `bearer` have no extension marker, and so nothing of a later version
        assert bool(row.later) == (name != "bearer"), row.text()
        # each damaged copy by both decoders, and of another spelling one copy, and it by the strict one
        assert row.damaged == 2 * 6 * row.values + 3 * row.respelled, row.text()
        assert row.damaged > row.read > 20 and row.respelled > 5, row.text()
        assert (row.opened > 20) == (name == "relay"), row.text()


def _tampered(change):
    """What makes `change`, a pattern and what it becomes, in the generated C."""

    def tamper(source: str) -> str:
        changed, count = re.subn(change[0], change[1], source)
        assert count, f"{change[0]} is nowhere in the generated C"
        return changed

    return tamper


def _found(
    tool, text: str, rule: str, names, change, octets: str | None = None, **how
) -> list[str]:
    """What the check finds where `change` is made in the generated C, and `octets` are the damaged copy of each
    value."""
    if octets is not None:
        how["damage"] = lambda data, rng: ("octets", bytes.fromhex(octets))
    types, tamper = _types(text, *names), _tampered(change)
    return tool.check("own", types, rule, cc=_CC, tamper=tamper, **how).findings


def test_each_kind_of_wrong_c_is_found():
    """One line of the generated C changed at a time, each a mistake that a code generator could make, and
    each found as what it is: by what is written, by what is read, by the open types that are read as values,
    by damaged octets and the status that refuses them, or by C that does not compile or does not end."""
    tool = _tool()
    if tool is None or _CC is None:
        return
    written = r"  st = t_aper_enc_Node\(&w, v, 0u\);\n"
    read = r"  st = t_aper_dec_Node\(&r, v, a, 0u\);\n"
    bound = r"if \(t\d+ > 4095u\) return T_E_MALFORMED;"
    for root, change, octets, finding in (
        (
            "Node",
            (written, r"\g<0>  if (st == T_OK) st = T_E_VALUE;\n"),
            None,
            "written: C ERR 4, ",
        ),
        ("Node", (read, r"\g<0>  v->value ^= 1u;\n"), None, "whole d "),
        ("Ready", (r"v->has_load = 0u;", ";"), None, "whole d "),
        ("Start", (r"v->value_sel = 1u;", "v->value_sel = 0u;"), None, "the oracle OK 1 "),
        ("Node", (bound, ""), "1000", "octets d 1000: C UNWRITABLE ERR 4, the oracle ERR"),
        ("Node", ("return T_E_TRUNC", "return T_E_MALFORMED"), None, "C ERR 3, the oracle ERR 2"),
        ("Node", (r"if \(used != r\.len\) return", "if (used > r.len) return"), None, "more d "),
        ("Node", (r"\Z", "#error none\n"), None, "the generated C does not compile: "),
        ("Node", (read, r"\g<0>  a = NULL; v->value = (uint16_t)a->used;\n"), None, "ended with "),
    ):
        found = _found(tool, _RELAY, "baper", [root], change, octets, seeds=8, damaged=8)
        assert any(finding in line for line in found), (change, found[:3])
        assert all(line.startswith((f"{root}: ", "the generated C ")) for line in found), found


_WIDE = """Wide DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Priority ::= INTEGER (0..MAX)
Held ::= SEQUENCE { p Priority, b BOOLEAN }
END
"""


def test_a_number_that_c_has_no_room_for_is_read_as_its_limit():
    """An INTEGER with a bound and no end has values past 64 bits, which the C does not carry. The check draws
    one, gives the C nothing to write of it, and has it read the octets as its limit: that is counted, and is no
    finding. C that reads such octets as anything else is found."""
    tool = _tool()
    if tool is None or _CC is None:
        return
    row = tool.check("wide", _types(_WIDE), "ber", cc=_CC, seeds=6, damaged=6)
    assert not row.findings and row.types == 2 and row.values == 12, row.text()
    assert 1 <= row.limit < row.values and f"past what C carries: {row.limit};" in row.text()
    limit = r"if \(t->content_len > 8u\) return T_E_LIMIT;"
    change = (limit, "if (t->content_len > 8u) return T_E_MALFORMED;")
    found = _found(tool, _WIDE, "ber", ["Priority"], change, seeds=6, damaged=6)
    assert any("C ERR 3, the oracle ERR 5" in line for line in found), found[:3]


def test_what_c_reads_otherwise_than_the_oracle_is_known():
    """In BER a value outside the constraints of its type, which the oracle leaves to `admit`, is refused, and a time
    that DER has no octets for is read and not written; in DER alone a component of a later version is past the limit;
    and so is on every rule a number that its C type does not hold, and the index of an enumerator of a later version
    that has none there. An open type that was read as a value is written from the value, without the components that a
    later version added to it, and one with such an enumerator in it stays octets. An alternative or an enumerator of a
    later version is read and written as it came, and in BER as far as it is DER."""
    tool = _tool()
    if tool is None or _CC is None:
        return
    one = "T DEFINITIONS ::= BEGIN N ::= INTEGER (0..7, ...) END"
    far = rails.encode(_types(one)["N"], 1 << 70, "aper").hex()
    later = "30 06 80 01 AA 89 01 FF"  # an Arg with a component [9]
    hour = "18 0D" + b"2026122819,5Z".hex()  # a comma, and half an hour, which DER has in seconds
    local = "18 0C" + b"2026122819,5".hex()  # not saying how far from UTC: DER writes none
    for text, rule, root, octets, says, strict in (
        (_SERVICE, "ber", "Count", "02 01 06", "ERR", "ERR"),
        (_SERVICE, "ber", "Digits", "04 00", "ERR", "ERR"),
        (_SERVICE, "ber", "Pin", "12 03 30 38 32", "ERR", "ERR"),
        (_SERVICE, "ber", "Pin", "12 04 30 20 38 32", "ERR", "ERR"),
        (_SERVICE, "ber", "Reason", "0A 01 07", "OK 0 0a0107", "OK 0 0a0107"),
        (_SERVICE, "ber", "Reason", "0A 01 87", "ERR 5", "ERR 5"),
        # The last number that is an enumerator's own there, and the first that stands for an index.
        (_SERVICE, "ber", "Reason", "0A 05 00 FFFEFFFF", "OK 0 0a0500fffeffff", "OK 0 0a0500fffeffff"),
        (_SERVICE, "ber", "Reason", "0A 05 00 FFFF0000", "ERR 5", "ERR 5"),
        (_SERVICE, "ber", "Arg", later, "OK 0 30038001aa", "ERR 5"),
        (_SERVICE, "ber", "Reply", "81 01 01", "OK 0 810101", "OK 0 810101"),
        (_SERVICE, "ber", "Reply", "A1 03 01 01 01", "UNWRITABLE ERR 4", "ERR"),
        (_SERVICE, "ber", "Result", "83 00", "ERR", "ERR"),
        (_SERVICE, "ber", "When", hour, "OK 0 180f" + b"20261228193000Z".hex(), "ERR"),
        (_SERVICE, "ber", "When", local, "UNWRITABLE ERR 4", "ERR"),
        (one, "baper", "N", far, "ERR 5", ""),
        # A Ready with six additions, of which the second is there, and then the sixth too.
        (_RELAY, "baper", "Done", "01 07 C000000A80 0112", "OK 1 0107c0000002800112", ""),
        (_RELAY, "baper", "Done", "01 09 C000000A88 0112 01FF", "OK 1 0107c0000002800112", ""),
        # The first alternative and the second enumerator behind those of this version, by themselves and in a field.
        (_RELAY, "baper", "Cause", "80 01 00", "OK 0 800100", ""),
        (_RELAY, "baper", "Cause", "20 40", "OK 0 2040", ""),
        (_RELAY, "baper", "Setup", "01 0002 40 03 800100", "OK 1 0100024003800100", ""),
        (_RELAY, "baper", "Setup", "02 0002 40 02 2040 0001 00 02 0007", "OK 2 02000240022040000100020007", ""),
        # The last such index that C has, and the next, which it leaves as octets where they are.
        (_RELAY, "baper", "Cause", "30 02 3FFF", "OK 0 30023fff", ""),
        (_RELAY, "baper", "Cause", "30 02 4000", "ERR 5", ""),
        (_RELAY, "baper", "Setup", "01 0002 40 04 30023FFF", "OK 1 010002400430023fff", ""),
        (_RELAY, "baper", "Setup", "01 0002 40 04 30024000", "OK 0 0100024004" "30024000", ""),
        (_RELAY, "baper", "Cause", "C0 08" + "FF" * 8 + "01 00", "OK 0 c008" + "ff" * 8 + "0100", ""),
        (_RELAY, "baper", "Cause", "C0 09 01" + "00" * 8 + "01 00", "ERR 5", ""),
    ):  # fmt: skip
        types, data = _types(text, root), bytes.fromhex(octets)
        model = cgen.CModel(types, [root], "t_", wide=True)
        got = tool._oracle(model, root, data, rule)
        assert got == says, (root, octets, got)
        assert not strict or tool._oracle(model, root, data, "der") == strict, (root, octets)
        row = tool.check("own", types, rule, cc=_CC, damage=lambda *_, data=data: ("octets", data))
        assert not row.findings, (root, octets, row.findings[:3])
    # And the C is held to it: without the bounds of a Count, or without what tells a later version, it is found.
    bounds = r"if \(\(uint64_t\)v->value < 1u [^;]*\) return T_E_MALFORMED;"
    found = _found(tool, _SERVICE, "ber", ["Count"], (bounds, ""), "02 01 06")
    assert any("C UNWRITABLE ERR 4, the oracle ERR" in line for line in found), found
    found = _found(tool, _SERVICE, "ber", ["Arg"], (r"if \(later\) return T_E_LIMIT;", ""), later)
    assert any("d! " in line and "C ERR 3, the oracle ERR 5" in line for line in found), found


def test_a_next_version_whose_values_this_one_loses_is_found():
    """Of the next version of a type a value is sent on by the oracle, less what this version has no name for, and the C
    is asked for its octets. A next version that this one does not read is found, one of which it gives on another
    value, and C that takes an alternative of it for one of its own."""
    tool = _tool()
    if tool is None or _CC is None:
        return
    one = "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN %s END"
    cause = "Cause ::= CHOICE { none NULL, code INTEGER (0..7), ... }"
    same = later_version(one % cause)
    for text, root, wrong, finding in (
        (one % cause, "Cause", one % cause.replace("(0..7)", "(0..7000)"), "of the next version, not sent on: "),
        (one % "S ::= SEQUENCE { a NULL, ..., b BOOLEAN OPTIONAL }", "S",
         one % "S ::= SEQUENCE { a NULL, ..., c NULL OPTIONAL, b BOOLEAN OPTIONAL }", "of the next version, sent on as another"),
    ):  # fmt: skip
        row = tool.check("own", _types(text), "buper", cc=_CC, seeds=12, later=_types(wrong))
        assert any(finding in line for line in row.findings), (root, row.findings[:3])
    unknown = r"default: v->tag = 2u; v->u\.later_\.key = t\d+; break;"
    how = {"cc": _CC, "seeds": 12, "damage": lambda data, _rng: ("octets", data)}
    types, how["later"] = _types(one % cause), _types(same)
    assert not tool.check("own", types, "buper", **how).findings
    tamper = _tampered((unknown, "default: v->tag = 1u; break;"))
    found = tool.check("own", types, "buper", tamper=tamper, **how).findings
    assert found and all("of the next version d " in line for line in found), found[:3]
    assert any("the oracle OK 0 8" in line for line in found), found[:3]


def test_lengths_that_ber_allows_are_other_octets_of_the_same_value():
    """A respelling is BER of the same value and is not DER: indefinite lengths are among them, and lengths in
    more octets than the fewest. C whose decoder of DER reads them is found."""
    tool = _tool()
    if tool is None:
        return
    kind = _types(_SERVICE)["Arg"]
    value = {"digits": b"\x21\x43", "count": 3, "list": [b"\x01", b"\x02\x03"], "big": 1 << 80}
    data, rng, seen = rails.encode(kind, value, "der"), random.Random(1), set()
    for _ in range(40):
        other = tool._respelled(data, rng)
        assert rails.encode(kind, rails.decode(kind, other, "ber"), "der") == data
        try:
            rails.decode(kind, other, "der")
            assert other == data, other.hex()
        except Asn1Error:
            seen.add(other)
    assert len(seen) > 20 and {0x80, 0x82} <= {octets[1] for octets in seen}, len(seen)
    if _CC is None:
        return
    same = (
        r"return n == len && memcmp\(s, in, len\) == 0 \? T_OK : T_E_MALFORMED;",
        "return T_OK;",
    )
    found = _found(tool, _SERVICE, "ber", ["Arg"], same)
    assert any("respelled d! " in line and "C OK 0 " in line for line in found), found[:3]


def test_a_protocol_of_which_nothing_is_held_is_a_finding():
    """No type, a type without a value alone, one that has no C type and one that the emitter does not build, and
    a compiler that does not start: each is said, and none of them is a run without findings."""
    tool = _tool()
    if tool is None or _CC is None:
        return
    text = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
    KIND ::= CLASS { &id INTEGER UNIQUE, &Value OPTIONAL } Known KIND ::= { {&id 1} }
    None ::= SEQUENCE { id KIND.&id ({Known}), value KIND.&Value ({Known}{@id}) }
    Time ::= TIME Far ::= INTEGER (0..18446744073709551615, ...) END"""
    absent = os.path.join(_ROOT, "no-such-compiler")
    for types, cc, finding in (
        ({}, _CC, "nothing is held: 0 values, 0 damaged"),
        (_types(text, "None"), _CC, "nothing is held: 0 values, 0 damaged"),
        (_types(text, "Time"), _CC, "Time: no codec: cgen: "),
        (_types(text, "Far"), _CC, "not held to the end: Asn1Error: cgen: "),
        (_types(_RELAY, "Node"), absent, "not held to the end: FileNotFoundError: "),
    ):
        row = tool.check("own", types, "baper", cc=cc)
        assert len(row.findings) == 1 and row.findings[0].startswith(finding), row.findings


_CHOICES = """Choices DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Bits ::= BIT STRING { a(0), b(1) } (SIZE (1..8))
Kept ::= SEQUENCE { list SEQUENCE (SIZE (0..3)) OF Bits DEFAULT {}, set SET (SIZE (0..5)) OF INTEGER (0..9) }
When ::= UTCTime
END"""
_STEPS = """Steps DEFINITIONS AUTOMATIC TAGS ::= BEGIN
STEP ::= CLASS { &key Key UNIQUE, &Value } WITH SYNTAX { KEY &key TYPE &Value }
Key ::= SEQUENCE { code INTEGER (0..255), mode ENUMERATED { one, two } }
Step ::= SEQUENCE { key STEP.&key ({Known}), value STEP.&Value ({Known}{@key}) }
Known STEP ::= { { KEY { code 1, mode one } TYPE Load }, ... }
Load ::= SEQUENCE { level INTEGER (0..7) DEFAULT 3, ... }
END"""


def test_the_spellings_a_peer_may_choose_are_read_and_c_that_does_not_read_them_is_found():
    """A peer that writes BASIC-PER leaves 0 bits at the end of named bits, sends a list that is at its DEFAULT
    and a set in any order, and the C reads the value and writes it canonically; the decoder of the canonical
    form reads none of it, and what an open type has of it stays octets there. A time in another syntax is read,
    and written as DER has it. An open type that a SEQUENCE tells is octets to the C, which writes them as they
    came. C that has the two decoders' ways changed is found, C that forgets in an open type which of them it is,
    and C that does not read such a time or keeps its text."""
    tool = _tool()
    if tool is None or _CC is None:
        return
    for name, text, rule, opened in (
        ("choices", _CHOICES, "buper", False),
        ("steps", _STEPS, "baper", False),
        ("relay", _RELAY, "baper", True),
    ):
        row = tool.check(name, _types(text), rule, cc=_CC, seeds=12, damaged=1)
        assert not row.findings and row.respelled > 10, (row.text(), row.findings[:3])
        assert bool(row.opened) == opened, row.text()
    peers, own = r"(_root_Kept\(in, len, v, a, )1\)", r"(_root_Kept\(in, len, v, a, )0\)"
    for text, root, change, finding in (
        (_CHOICES, "Kept", (peers, r"\g<1>0)"), "respelled d "),
        (_CHOICES, "Kept", (own, r"\g<1>1)"), "respelled d! "),
        (_RELAY, "Start", (r"\.basic = rin->basic;", ".basic = 0;"), "respelled d "),
        (_CHOICES, "When", (r"if \(!t_utc_ber_ok\([^)]*\)\)", "if (1)"), "respelled d "),
        (_CHOICES, "When", (r"st = t_time_settle\([^)]*\);", ""), "respelled d "),
    ):
        found = _found(tool, text, "baper", [root], change, seeds=30, damaged=1)
        assert any(finding in line for line in found), (root, change, found[:3])


def test_the_command_line_says_what_was_held():
    """Each protocol has a line, a finding one of its own, and the last line the verdict: the exit code is 0, 1
    where something is found, and 2 where the check cannot run."""
    tool = _tool()
    if tool is None or _CC is None:
        return

    def ran(*argv: str) -> tuple[int, list[str]]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = tool.main(["--sources", "nowhere", "--cc", _CC, *argv])
            except SystemExit as exc:  # argparse's own refusal
                code = exc.code
        return code, out.getvalue().splitlines()

    code, said = ran()
    assert code == 2 and len(said) == 1 and said[0].startswith("asn1 codecs: UNAVAILABLE "), said
    code, said = ran("--cc", "no-such-compiler")
    assert (code, said) == (2, ["asn1 codecs: UNAVAILABLE no C compiler no-such-compiler"])
    assert ran("--seeds", "0") == (2, []) and ran("--only", "ts00000") == (2, [])
    if os.name == "nt":
        return  # no process is forked, and a new one has the corpus's protocols alone
    held = tool.PROTOCOLS, tool._LOWERED, tool._NEXT
    kept = [dict(each) for each in held]
    try:
        tool.PROTOCOLS.clear()
        tool.PROTOCOLS.update(relay="baper", service="ber", empty="baper")
        for each in (tool._LOWERED, tool._NEXT):
            each.update(relay=_types(_RELAY, "Ready"), service=_types(_SERVICE, "Count"))
        code, said = ran("--only", "relay", "service", "--jobs", "1")
        assert code == 0 and said[-1] == "asn1 codecs: PASS 2 protocols, 0 finding(s)", said
        assert [line.split(":")[0] for line in said[:-1]] == ["relay baper", "service ber"], said
        code, said = ran("--jobs", "1")
        assert code == 1 and said[-1] == "asn1 codecs: FAIL 3 protocols, 1 finding(s)", said
        assert "  - empty: nothing is held: 0 values, 0 damaged" in said, said
        del tool._NEXT["relay"]["Ready"]
        code, said = ran("--only", "relay", "--jobs", "1")
        assert code == 1 and "  - relay: Ready: the next version has no such type" in said, said
    finally:
        for each, was in zip(held, kept):
            each.clear()
            each.update(was)


def test_a_next_version_has_one_part_more_wherever_a_type_may():
    """Of each module that the front end reads: an alternative in each CHOICE and an item in each ENUMERATED that has an
    extension marker, and nothing in the others, so that the later version is one by the rules of X.680. A module that
    the front end refuses stays what it is, and is refused as before."""
    tool = _tool()
    if tool is None:
        return
    texts = {
        "Relay": _RELAY,
        "Service": _SERVICE,
        "Broken": "Broken DEFINITIONS ::= BEGIN T ::= END",
    }
    modules = [C.Module("own", name, text) for name, text in texts.items()]
    after = [tool._in_its_next(module) for module in modules]
    assert after[2] is modules[2] and all(new != old for new, old in zip(after, modules[:2]))
    now, then = {}, {}
    tool._lower(modules, ["own"], now)
    tool._lower(after, ["own"], then)
    assert set(now) == set(then) == {"own"} and set(now["own"]) == set(then["own"])
    parts = []
    for own in (now["own"], then["own"]):
        kinds = {**own, "radio": own["Cause"].named()["radio"].type}
        of = [n for n, k in kinds.items() if isinstance(k, Choice) or getattr(k, "enumeration", 0)]
        parts.append({name: len(kinds[name].named()) for name in of})
    added = {name: parts[1][name] - count for name, count in parts[0].items()}
    grown = dict.fromkeys(("Message", "Cause", "radio", "Reason", "Reply"), 1)
    assert added == {**grown, "Result": 0, "Criticality": 0}, added


def test_every_protocol_whose_modules_compile_is_held():
    """The specifications of the corpus that have a module that compiles, no more and no fewer, each read by a
    rule that its codec is generated for. 3GPP's are all held. Of what ITU-T and ETSI publish, each source with
    a module that compiles is held or is named with the reason why it is not, and none is both."""
    tool = _tool()
    if tool is None:
        return
    sources = C.load_manifest()["sources"]
    ours = {
        s["id"]
        for s in sources
        if all(part["url"].startswith("https://www.3gpp.org/") for part in C.source_parts(s))
    }
    rows = C.load_census()["all"]
    compiled = {key.split("/")[0] for key, row in rows.items() if row["status"] == "compiled"}
    bodies = {s["id"] for s in sources if not re.fullmatch(r"(rfc|ts)\d+", s["id"])}
    assert ours and bodies and not ours & bodies
    assert set(tool.PROTOCOLS) & ours == ours & compiled
    assert set(tool.PROTOCOLS) - ours == (bodies & compiled) - set(tool.NOT_HELD)
    assert set(tool.NOT_HELD) <= bodies & compiled and not set(tool.NOT_HELD) & set(tool.PROTOCOLS)
    assert all(len(why) > 40 for why in tool.NOT_HELD.values())
    assert {"x880", "q773", "etsi-its"} <= set(tool.PROTOCOLS) and tool.PROTOCOLS[
        "etsi-its"
    ] == "buper"
    assert set(tool.PROTOCOLS.values()) == set(tool._WRITES) == {"ber", "baper", "buper"}


def test_ci_holds_the_c_of_every_protocol():
    """The job that has the specifications runs this check over each of the protocols (L2), and over smaller ones
    under ASan and UBSan, both with the sources that it has fetched."""
    workflow = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    tool = _tool()
    if tool is None or not os.path.isfile(workflow):
        return  # an installed wheel carries no workflow
    with open(workflow, encoding="utf-8") as fh:
        jobs = re.split(r"\n  (?=[a-z][a-z0-9-]*:\n)", fh.read())
    owners = [job for job in jobs if "tools/asn1/codecs.py" in job]
    assert len(owners) == 1 and owners[0].startswith("asn1-corpus:"), "one job owns the check"
    job = " ".join(owners[0].split())
    runs = [
        run.split(" - name:")[0].split() for run in job.split("python3 tools/asn1/codecs.py ")[1:]
    ]
    assert "--fetch --check - name:" in job and len(runs) == 2, runs
    whole, sanitized = runs
    sources = ["--sources", "build/asn1-sources"]
    assert whole[:2] == sources and set(whole[2:]) <= {"--jobs", "4"}, whole
    assert sanitized[:2] == sources and "--sanitize" in sanitized, sanitized
    some = sanitized[sanitized.index("--only") + 1 :]
    assert {tool.PROTOCOLS[name] for name in some} == {"ber", "baper"}, some
