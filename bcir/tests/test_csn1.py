"""IF-13: CSN.1 (3GPP TS 24.007 Annex B), `bcir/frontends/csn1/` (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-13).

* **The reader** -- rules B1 to B8, A1, A2 and G1 on descriptions written for these tests, the
  constructions TS 44.060 adds ("=", "!", "&", "exclude", "==", "//", "val()"), their precedence,
  the specifications' spellings of a definition ("::=" with spaces, no ';' before the next one),
  and a refusal naming what it met for every construction it does not read.
* **The extraction** -- a Word document built here: a description over two rows of a table, a
  brace drawn from the Symbol font, a bit diagram and an explanation beside it, deleted and moved
  text, and a TS 24.008 description in CSN.1 paragraphs outside any table.
* **The codec** -- decoding as membership of the received set, encoding over the sent set: spare
  bits, L and H relative to the padding pattern and the message's offset, error branches and parts
  received but never sent taken last, "&" spans, "//" truncation both ways, "exclude", "==",
  "val()", resolution by block, clause, source and the whole corpus, and the search's bound; random
  members of the sent set decoded, re-encoded and decoded again to the same parts.
* **The corpus** -- errata that apply exactly as often as they say or refuse, the manifest's pins,
  the vendored censuses' schemas; and, given the fetched sources (`BCIR_CSN1_SOURCES`, the CI job
  `csn1-corpus`), both censuses re-derived and bit-exact fixtures derived by hand from TS 44.060's
  descriptions, one of them octet for octet the block osmo-pcu's own test decodes.

`tools/testing/faults/csn1.json` breaks each of these.
"""

from __future__ import annotations

import json
import os
import random
import re

from bcir.frontends.csn1 import codec as C
from bcir.frontends.csn1 import corpus as K
from bcir.frontends.csn1 import independent as I
from bcir.frontends.csn1 import notation as N
from bcir.frontends.csn1 import spec as S
from bcir.frontends.csn1.codec import Entry as E
from bcir.tests import word_fixtures as W

_SOURCES = os.environ.get("BCIR_CSN1_SOURCES", "")
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _refused(fn, *args, contains: str = "") -> str:
    try:
        fn(*args)
    except N.Csn1Error as exc:
        assert contains in str(exc), (contains, str(exc))
        return str(exc)
    raise AssertionError(f"{fn.__name__}{args!r} was not refused")


def _codec(text: str, **kw) -> C.Codec:
    defs, refused = N.parse(text)
    assert not refused, refused
    return C.Codec(C.grammar_of(defs), **kw)


def _members(codec: C.Codec, name: str, strings) -> list[bool]:
    return [codec.accepts(name, s) for s in strings]


# --- the reader ------------------------------------------------------------------------------------


def test_the_basic_rules_denote_the_sets_annex_b_gives():
    """B1-B4: "10 | 11" is {10, 11}; "1 0|1" is {10, 1} (concatenation binds tighter than choice);
    braces delimit; "null" is the empty string; "bit" is either bit."""
    c = _codec(
        "< a > ::= 10 | 11 ; < b > ::= 1 0|1 ; < c > ::= 1 {0|1} ; < d > ::= null | bit bit ;"
    )
    assert _members(c, "a", ["10", "11", "1", "0"]) == [True, True, False, False]
    assert _members(c, "b", ["10", "11", "1", "0"]) == [True, False, True, False]
    assert _members(c, "c", ["10", "11", "1"]) == [True, True, False]
    assert _members(c, "d", ["", "01", "1"]) == [True, True, False]


def test_names_compare_as_rule_b5_says():
    """Case, leading and trailing spaces and runs of spaces are not significant in a name."""
    c = _codec("< Bit  Pair > ::= bit (2) ; < x > ::= <bit pair> < BIT PAIR > ;")
    assert c.accepts("x", "0110") and not c.accepts("x", "011")


def test_definitions_end_at_the_next_definition_and_comments_at_the_line():
    """B6's ';' is optional before the next definition; "::=" may be printed ": :=" or ":: =";
    G1's "--" runs to the end of the line, so a ';' in a comment ends nothing."""
    defs, refused = N.parse("< a > :: = 0 -- one ; zero\n< b > : := 1 < a >\n< c >::= < b > ;")
    assert not refused and [d.name for d in defs] == ["a", "b", "c"]
    c = C.Codec(C.grammar_of(defs))
    assert c.accepts("c", "10") and not c.accepts("c", "1")


def test_one_refused_definition_takes_no_other_with_it():
    defs, refused = N.parse("< a > ::= 0 ; < b > ::= { 1 ; < c > ::= 1 ;")
    assert [d.name for d in defs] == ["a", "c"]
    assert [r[0] for r in refused] == ["b"] and "expected '}'" in refused[0][1]


def test_prose_after_a_texts_last_description_is_counted_and_csn1_after_it_refused():
    """A specification prints a field's explanation in the cell after the description: after the
    text's last ';' a word that is no CSN.1 keyword is prose, counted in `tail`; a part after it
    (a ';' printed too early) stays a refusal, as does text after any other definition."""
    defs, refused = N.parse("< a > ::= bit ;\nTLLI This field is the TLLI.")
    assert not refused and defs[0].tail > 0
    defs, refused = N.parse("< a > ::= bit ; < C_VALUE : bit (6) > ;")
    assert not defs and "text after the description" in refused[0][1]
    defs, refused = N.parse("< a > ::= bit ; prose < b > ::= 0 ;")
    assert [r[0] for r in refused] == ["a"]


def test_labels_and_exponents_read_as_rules_a1_and_a2_say():
    p = N.parse_one
    assert p("< Tag : 000 >") == N.Label("Tag", N.Bits("000"))
    assert p("< F : < Field type > >") == N.Label("F", N.Ref("Field type"))
    assert p("< F : Field type >") == N.Label("F", N.Ref("Field type"))  # a reference written bare
    assert p("bit (8)") == N.Repeat(N.AnyBit(), N.Num(8))
    assert p("bit*8") == N.Repeat(N.AnyBit(), N.Num(8))
    assert p("octet*(8*(4+1))") == N.Repeat(
        N.AnyBit(8), N.BinOp("*", N.Num(8), N.BinOp("+", N.Num(4), N.Num(1)))
    )
    assert p("bit (*)") == p("bit**") == N.Repeat(N.AnyBit(), None)
    assert p("bit (val(N) + 1)") == N.Repeat(N.AnyBit(), N.BinOp("+", N.Val("N"), N.Num(1)))
    # TS 44.060 writes val(N + 1) for val(N) + 1; an expression of another shape is refused
    assert p("bit (val(N_3G + 1))") == p("bit (val(N_3G) + 1)")
    _refused(p, "bit (val(2 * N))", contains="val() of an expression")
    # Annex B's sized sets, and TS 24.008's "bit-string(n)"
    assert p("< spare bit (3) >") == N.Repeat(N.Ref("spare bit"), N.Num(3))
    assert p("< octet string (2) >") == N.Repeat(N.Ref("octet"), N.Num(2))
    assert p("< x : bit-string(4) >") == N.Label("x", N.Repeat(N.AnyBit(), N.Num(4)))
    assert p("< x : bit string >") == N.Label("x", N.Repeat(N.AnyBit(), None))


def test_44060s_constructions_bind_as_its_descriptions_use_them():
    """Loosest first: "!", "|", "=", concatenation, then "&" and "exclude" between single parts, then
    the exponents, "==" and "//"."""
    p = N.parse_one
    assert p("0 ! 1 ! 0 1") == N.Errors(
        N.Bits("0"), (N.Bits("1"), N.Concat((N.Bits("0"), N.Bits("1"))))
    )
    assert p("0 | 1 = 0 ! 1") == N.Errors(
        N.Choice((N.Bits("0"), N.Send(N.Bits("1"), N.Bits("0")))), (N.Bits("1"),)
    )
    e = p("0 < X > ! < Ignore : bit (*) = < no string > >")
    assert type(e) is N.Errors and type(e.branches[0]) is N.Label
    assert type(e.branches[0].body) is N.Send and e.branches[0].body.sent == N.Ref("no string")
    s = p("null | 0 bit** = < no string > | 1 < X >")
    assert type(s) is N.Choice and type(s.alts[1]) is N.Send and len(s.alts) == 3
    x = p("< A : bit (4) > exclude 1111 < B : bit >")
    assert (
        type(x) is N.Concat
        and type(x.items[0]) is N.Exclude
        and x.items[0].excluded == N.Bits("1111")
    )
    w = p("< bit (val(L)) & { < C > < spare bits >** } >")
    assert type(w) is N.Within and type(w.body) is N.Concat
    assert p("< T : bit (6) == 1 10001 >") == N.Label(
        "T", N.Equals(N.Repeat(N.AnyBit(), N.Num(6)), "110001")
    )
    assert p("{ 0 | 1 < X > } //") == N.Truncated(p("0 | 1 < X >"))
    assert p("L H") == N.Concat((N.Pad("L"), N.Pad("H")))


def test_every_construction_the_reader_does_not_know_is_a_refusal_naming_it():
    p = N.parse_one
    _refused(p, "bit (p(N))", contains="a function in an exponent, p(...)")
    _refused(p, "{ 0 | 1 … }", contains="ellipsis")
    _refused(p, "< X : bit (3) ", contains="unterminated")
    _refused(p, "{ 0 | reserved }", contains="no description starts with")
    _refused(p, "{ 0 | }", contains="an empty description")
    _refused(p, "< : bit >", contains="a label needs a name")
    _refused(p, "bit (val( ))", contains="val() without the name of a label")


def test_a_description_is_read_to_a_bound_of_brackets_and_of_digits():
    """The bounds are BCIR's own. A bracket that a reading gives back, as that of a name in `<` and `>`, is not counted."""
    p, most = N.parse_one, N.MAX_DEPTH
    for left, right, within in (("{ ", " }", "0"), ("< a : ", " >", "0"), ("(", ")", "1")):
        whole = "bit (%s)" if left == "(" else "%s"
        p(whole % (left * most + within + right * most))
        deeper = whole % (left * (most + 1) + within + right * (most + 1))
        _refused(p, deeper, contains=f"brackets nested past {most}")
    many = p("{ " + " | ".join(["< a > < b : bit >"] * 200) + " }")
    assert len(many.alts) == 200
    given_back = "< bit ((x)) y > < b : bit > " * 2 * most  # a name, after it was tried as a bit
    assert len(p(given_back).items) == 4 * most
    digits = "7" * N.MAX_NUMBER
    for form in ("bit (%s)", "bit*%s", "bit (val(N) + %s)", "bit (val(N + %s))"):
        p(form % digits)
        _refused(p, form % (digits + "7"), contains=f"a number of {N.MAX_NUMBER + 1} characters")


def test_a_list_written_by_recursion_is_read_to_a_bound_and_then_refused_by_name():
    """`< v > ::= { 1 < b > < v > | 0 }` is a list, and each of its items a definition within the one before it."""
    c = _codec("< v > ::= { 1 < b : bit (2) > < v > | 0 } ;")
    bits = "110" * 60 + "0"
    parts = c.decode("v", bits)
    assert len(parts) == 60 and c.encode("v", parts) == bits
    for n in (1_000, 20_000):
        long = "110" * n + "0"
        for what, given in ((c.decode, long), (c.accepts, long), (c.encode, parts[:1] * n)):
            _refused(
                what,
                "v",
                given,
                contains="over the bound of nesting: < v > has definitions within definitions",
            )
    star = _codec(
        "< v > ::= { 1 < b : bit (2) > } ** 0 ;"
    )  # and one written with an exponent is not
    parts = star.decode("v", "110" * 5_000 + "0")
    assert len(parts) == 5_000 and star.encode("v", parts) == "110" * 5_000 + "0"


def test_the_name_in_val_has_one_blank_where_it_is_written_with_more():
    p = N.parse_one
    assert p("bit (val(  Length  of\n L3\t))") == p("bit (val(Length of L3))")
    assert p("bit (val( N  3 \n+\t1 ))") == N.Repeat(
        N.AnyBit(), N.BinOp("+", N.Val("N 3"), N.Num(1))
    )
    assert p("bit (val(N -1))") == N.Repeat(N.AnyBit(), N.BinOp("-", N.Val("N"), N.Num(1)))
    assert p("bit (val(N+1))") == N.Repeat(N.AnyBit(), N.Val("N+1"))  # one word: a name


# --- the extraction --------------------------------------------------------------------------------


def test_a_description_is_read_out_of_its_table_as_it_is_printed():
    """Two rows of one column are one description; a brace in the Symbol font is "{"; a line break
    inside a paragraph is a line break; deleted and moved text are not text; a bit diagram (one
    column per bit) and an explanation in the next column are not part of the description."""
    brace = '<w:r><w:sym w:font="Symbol" w:char="F07B"/></w:r>'
    rows = (
        "<w:tr>"
        + W.tc(
            W.p("&lt; m &gt; ::=", "TAL")
            + f"<w:p>{brace}<w:r><w:t> 0 | 1 &lt; X : bit &gt; }}</w:t><w:br/><w:t>&lt; Y : bit &gt;</w:t></w:r></w:p>",
            2,
        )
        + "</w:tr>"
        + "<w:tr>"
        + W.tc(W.p("&lt; Z : bit (2) &gt; ;", "TAL"), 2)
        + "</w:tr>"
        + "<w:tr>"
        + W.tc(W.p("1"))
        + W.tc(W.p("0"))
        + "</w:tr>"
        + "<w:tr>"
        + W.tc(W.p("Y : the explanation", "TAL"), 2)
        + "</w:tr>"
    )
    deleted = "<w:p><w:del><w:r><w:delText>&lt; gone &gt; ::= 1 ;</w:delText></w:r></w:del></w:p>"
    moved = "<w:moveFrom><w:p><w:r><w:t>&lt; moved &gt; ::= 1 ;</w:t></w:r></w:p></w:moveFrom>"
    doc = W.archive(
        W.p("11.2.99 A message", "Heading3") + deleted + moved + f"<w:tbl>{rows}</w:tbl>"
    )
    blocks = S.read(doc)
    assert len(blocks) == 1 and blocks[0].clause == "11.2.99 A message"
    defs, refused = N.parse(blocks[0].text)
    assert [d.name for d in defs] == ["m"] and defs[0].tail > 0  # "Y : the explanation" is prose
    c = C.Codec(C.grammar_of(defs))
    assert c.accepts("m", "1" + "1" + "0" + "01") and not c.accepts("m", "1")
    assert "{" in blocks[0].text and "gone" not in blocks[0].text and "moved" not in blocks[0].text
    assert "\n< Y" in blocks[0].text and "1\n0" not in blocks[0].text


def test_a_24008_description_in_csn1_paragraphs_is_read_too():
    """Outside a table, a run of paragraphs of a CSN.1 style is a block, with the unstyled lines
    between two of them and never one after the last."""
    doc = W.archive(
        W.p("10.5.5.99 An IE", "Heading4")
        + W.p("&lt; v &gt; ::=", "CSN1-noborder")
        + W.p("&lt; a : bit &gt;")
        + W.p("&lt; b : bit &gt; ;", "CSN1-noborder")
        + W.p("This explanation follows the description.")
    )
    blocks = S.read(doc)
    assert len(blocks) == 1 and "explanation" not in blocks[0].text
    defs, refused = N.parse(blocks[0].text)
    assert not refused and C.Codec(C.grammar_of(defs)).accepts("v", "01")


def test_an_archive_is_held_to_its_pin_and_its_bounds():
    doc = W.archive(W.p("x"))
    _refused_spec = []
    for bad, why in ((b"not a zip", "not a 3GPP archive"), (doc, "pinned")):
        try:
            S.read(bad, "0" * 64 if why == "pinned" else None)
        except S.SpecError as exc:
            _refused_spec.append(why in str(exc))
    assert _refused_spec == [True, True]
    try:
        S.read(W.zipped({"a.docx": b"x", "b.docx": b"x"}))
        raise AssertionError("two documents read")
    except S.SpecError as exc:
        assert "2 Word documents" in str(exc)


# --- the codec -------------------------------------------------------------------------------------

_ACK = """
< padding bits > ::= { null | 0 < spare padding > ! < Ignore : 1 bit** = < no string > > } ;
< ack > ::=
 < ID : bit (8) >
 < ACK : bit (2) >
 { null | 0 bit** = < no string >            -- an earlier release's receiver
 | 1 { 0 | 1 < EXT : bit (3) > }
   < padding bits > } ;
< message > ::=
 < TYPE : bit (2) == 01 > < ack >
 ! < Unknown message type : { bit (2) = < no string > } bit** > ;
"""


def test_a_message_round_trips_with_padding_relative_to_its_offset():
    """The padding pattern is octet 00101011 from an octet boundary: after an 8-bit header the
    message's own bit 0 is the pattern's bit 0, after a 3-bit one its bit 5."""
    c = _codec(_ACK)
    v = [E("TYPE", "01"), E("ID", "10100101"), E("ACK", "11")]
    for offset in (8, 3):
        out = c.encode("message", v, length=40, offset=offset)
        head = "01" + "10100101" + "11" + "1" + "0" + "0"
        pad = "".join(C.PATTERN_44060[(offset + p) % 8] for p in range(len(head), 40))
        assert out == head + pad
        assert c.decode("message", out, offset=offset) == v and not c.erroneous and not c.compatible
    # without a length, the shortest member of the sent set: the null alternative
    assert c.encode("message", v) == "01" + "10100101" + "11"


def test_l_and_h_are_the_patterns_bit_at_their_position_and_its_other_value():
    c = _codec("< x > ::= L L H < spare L > ;")
    # the pattern is 0 0 1 0 1 0 1 1: at offset 0, L L H < spare L > is 0 0 0 0 (H at position 2 is
    # not 1); at offset 2 it is 1 0 0 0; a spare L is received as either bit
    assert c.encode("x", []) == "0000" and c.accepts("x", "0001") and not c.accepts("x", "0010")
    assert c.encode("x", [], offset=2) == "1000" and c.accepts("x", "1001", offset=2)
    assert not c.accepts("x", "0000", offset=2)


def test_a_spare_bit_is_received_as_either_and_sent_as_zero():
    c = _codec("< x > ::= < A : bit > < spare bit > < spare half octet > ;")
    assert c.decode("x", "111111") == [E("A", "1")] and c.encode("x", [E("A", "1")]) == "100000"


def test_an_error_branch_and_a_part_never_sent_are_taken_last():
    """A wrong turn early must not be absorbed by an error branch late: the decoder takes a parse
    of the sent set's structure when the string has one, then one through a received-only part
    ("0 bit** = < no string >": an earlier release), then one through an error branch."""
    c = _codec(_ACK)
    ok = "01" + "10100101" + "11" + "1" + "1" + "101" + "0" + "0101011"
    assert [e.name for e in c.decode("message", ok, offset=8)] == ["TYPE", "ID", "ACK", "EXT"]
    assert not c.erroneous and not c.compatible
    old = "01" + "10100101" + "11" + "0" + "0101011"  # an earlier release's padding right after ACK
    assert c.decode("message", old, offset=8) == [
        E("TYPE", "01"),
        E("ID", "10100101"),
        E("ACK", "11"),
    ]
    assert c.compatible and not c.erroneous
    bad = "01" + "10100101" + "11" + "1" + "0" + "1" + "1111"  # padding bits starting with 1
    v = c.decode("message", bad, offset=8)
    assert c.erroneous and v[-1].name == "Ignore"
    unknown = "11" + "0101"
    assert c.decode("message", unknown)[0].name == "Unknown message type" and c.erroneous
    # an error branch or a never-sent part is never sent
    _refused(c.encode, "message", v, contains="no string of the sent set")


def test_a_span_reads_its_body_over_exactly_the_bits_it_spans():
    c = _codec(
        "< s > ::= < L : bit (4) > < bit (val(L) + 1) & { < C : bit (2) > < spare bit >** } > < T : bit > ;"
    )
    v = c.decode("s", "0010" + "110" + "1")
    assert v == [E("L", "0010"), E("C", "11"), E("T", "1")]
    assert c.encode("s", v) == "0010110" + "1"
    assert not c.accepts("s", "0000" + "1" + "1")  # a span of 1 bit cannot hold C
    assert not c.accepts("s", "0000" + "11" + "1")  # nor can C run past the span it is read in
    assert c.decode("s", "0001" + "11" + "1") == [E("L", "0001"), E("C", "11"), E("T", "1")]


def test_a_truncated_group_reads_zeros_past_the_end_and_is_sent_cut():
    c = _codec("< t > ::= < A : bit (2) > { { 0 | 1 < B : bit (3) > } < C : bit (2) > } // ;")
    assert c.decode("t", "11") == [E("A", "11"), E("C", "00")]  # '0' then C = 00 assumed
    assert c.decode("t", "11" + "1101") == [E("A", "11"), E("B", "101"), E("C", "00")]
    assert c.encode("t", [E("A", "11"), E("C", "00")], length=2) == "11"
    assert c.encode("t", [E("A", "11"), E("C", "00")]) == "11" + "0" + "00"
    _refused(c.encode, "t", [E("A", "11"), E("C", "01")], 2, contains="no string")


def test_exclude_equals_and_val_hold_their_values():
    c = _codec(
        "< x > ::= < N : bit (3) > exclude 111 { < R : bit (2) > } * val(N) < M : bit (2) == 10 > ;"
    )
    assert c.decode("x", "010" + "0110" + "10") == [
        E("N", "010"),
        E("R", "01"),
        E("R", "10"),
        E("M", "10"),
    ]
    assert not c.accepts("x", "111" + "10")
    assert not c.accepts("x", "111" + "00" * 7 + "10")  # N = 7 would fit: 111 is excluded
    assert c.accepts("x", "110" + "00" * 6 + "10")
    assert not c.accepts("x", "000" + "11")
    _refused(c.encode, "x", [E("N", "111"), E("M", "10")], contains="no string")
    assert c.encode("x", [E("N", "001"), E("R", "11"), E("M", "10")]) == "001" + "11" + "10"
    assert C.as_dict(c.decode("x", "010011010")) == {"N": "010", "R": ["01", "10"], "M": "10"}


def test_a_reference_resolves_by_block_then_clause_then_source_then_everywhere():
    p = lambda t: N.parse(t)[0]  # noqa: E731
    g = C.Grammar(
        [
            p("< m > ::= < d > ;"),  # 0: clause A, source s
            p("< d > ::= 1 ;"),  # 1: clause A, after it -- nearest
            p("< n > ::= < d > ;"),  # 2: clause B, source s
            p("< d > ::= 0 ;"),  # 3: clause C
            p("< e > ::= 1 ;"),  # 4: source t
            p("< e > ::= 0 ; < o > ::= < e > ;"),  # 5: source u, its own block first
        ],
        sources=["s", "s", "s", "s", "t", "u"],
        clauses=["A", "A", "B", "C", "D", "E"],
    )
    c = C.Codec(g)
    assert c.accepts("m", "1", scope=0) and not c.accepts("m", "0", scope=0)
    _refused(
        c.decode, "n", "1", 2, contains="2 different descriptions"
    )  # clause B has no d; s has two
    assert c.accepts("o", "0", scope=5) and not c.accepts("o", "1", scope=5)
    assert g.unresolved("m", 0) == {}
    assert g.unresolved("n", 2) == {
        "d": "< d > has 2 different descriptions and none in this scope"
    }


def test_the_census_names_what_a_message_cannot_reach():
    defs, _ = N.parse(
        "< m > ::= < A : bit (2) > < known > < unknown > { < B : bit > } * val(C) ; < known > ::= 1 ;"
    )
    g = C.grammar_of(defs)
    assert g.unresolved("m", 0) == {"unknown": "no definition", "val(c)": "no part labelled c"}


def test_the_search_is_bounded():
    """A string with no parse but exponentially many partial ones: refused at the bound, not
    searched to the end."""
    c = _codec("< x > ::= { bit ** } ** 1 ;", steps=500)
    _refused(c.decode, "x", "0" * 12, contains="bound")
    assert C.Codec(c.g).accepts("x", "0" * 12 + "1")


def test_random_members_of_the_sent_set_decode_and_reencode_to_the_same_parts():
    c = _codec(
        _ACK
        + "< s > ::= < L : bit (4) > < bit (val(L) + 1) & { < C : bit (2) > < spare bit >** } > { 1 < R : bit (3) > } ** 0 < padding bits > ;"
    )
    # a span's length is written back into the field that gives it: every attempt succeeds
    w = _codec("< w > ::= < L : bit (4) > < bit (val(L)) & { < C : bit (3) > } > ;")
    for seed in range(24):
        assert w.sample("w", random.Random(seed), tries=1)[:4] == "0011"
    rng = random.Random(20261220)
    for name in ("message", "s"):
        for _ in range(60):
            bits = c.sample(name, rng, length=48, offset=8)
            assert bits is not None and len(bits) == 48
            v = c.decode(name, bits, offset=8)
            assert not c.erroneous
            out = c.encode(name, v, length=48, offset=8)
            assert c.decode(name, out, offset=8) == v
            assert c.encode(name, c.decode(name, out, offset=8), length=48, offset=8) == out


# --- the corpus ------------------------------------------------------------------------------------


def test_an_erratum_applies_exactly_as_often_as_it_says():
    block = S.Block(0, "c", "< a > ::= { 0 | 1 X : bit }\n< b > ::= { 0 | 1 X : bit } ;")
    item = {
        "source": "s",
        "definition": "a",
        "printed": "1 X : bit }",
        "reads": "1 < X : bit > }",
        "why": "w",
    }
    texts, applied = K.apply_errata("s", [block], [item])
    assert "< X : bit >" in texts[0].split("< b >")[0] and "1 X : bit" in texts[0].split("< b >")[1]
    assert applied == [item]
    for bad in ({**item, "printed": "1 Y : bit }"}, {**item, "count": 2}):
        try:
            K.apply_errata("s", [block], [bad])
            raise AssertionError("an erratum that does not apply was applied")
        except K.CorpusError as exc:
            assert "not" in str(exc)
    # white space is any white space, no-break spaces and line breaks included
    item2 = {
        **item,
        "definition": "b",
        "printed": "{ 0 |\u00a01  X : bit }",
        "reads": "{ 0 | 1 < X : bit > }",
    }
    texts, _ = K.apply_errata("s", [block], [item2])
    assert texts[0].endswith("{ 0 | 1 < X : bit > } ;")


def test_the_vendored_files_hold_their_schemas():
    m = K.manifest()
    assert {s["id"] for s in m["sources"]} == {"44060", "24008"}
    assert all(s["url"].startswith("https://www.3gpp.org/") for s in m["sources"])
    errata = K.errata()
    assert errata and all(e["why"] and e["printed"] != e["reads"] for e in errata)
    assert {d.name for d in K.supplement()} >= {"TLLI / G-RNTI IE", "EGPRS Window Size IE"}
    census = json.load(open(os.path.join(K.CORPUS_DIR, K.CENSUS), encoding="utf-8"))
    assert census["schema"] == K.CENSUS_SCHEMA and set(census["sources"]) == {"44060", "24008"}
    assert sum(s["errata"] for s in census["sources"].values()) == len(errata)
    indep = json.load(open(os.path.join(K.CORPUS_DIR, "INDEPENDENT.json"), encoding="utf-8"))
    assert indep["fields_differ"] == 0 and indep["vectors"] == len(indep["rows"])
    assert indep["verdicts_agree"] == sum(r["verdicts_agree"] for r in indep["rows"])


def test_the_oracles_published_trace_is_read_as_its_fields():
    trace = (
        "DCSN1 INFO csnStreamDecoder (type: Pkt DL ASS (2): MESSAGE_TYPE = 2 | PAGE_MODE = 0 | "
        "Exist_PERSISTENCE_LEVEL = 0 |  : ID | Choice PacketDownlinkID = 0 |  : u.Global_TFI | "
        "u.DOWNLINK_TFI = 1 | u.DOWNLINK_TFI = 5 | : End u.Global_TFI | Slot[3].GAMMA_TN = 0 | "
        "CONTENTION_RESOLUTION_TLLI = 0xcf59564a | Padding = 11|43|"
    )
    assert I.their_fields(trace) == [
        ("messagetype", 2), ("pagemode", 0), ("downlinktfi", 5), ("gammatn", 0),
        ("contentionresolutiontlli", 0xCF59564A),
    ]  # fmt: skip
    ours = [("messagetype", 2), ("pagemode", 0), ("downlinktfi", 5), ("other", 1)]
    assert I.compare(ours, I.their_fields(trace)) == (3, [])
    assert I.compare([("pagemode", 1)], I.their_fields(trace)) == (0, ["pagemode"])
    ok = "*** testRlcMacDownlink ***\n+++Finish DECODE (0)+++\n+++Finish DECODE (-8)+++\n*** testRlcMacUplink ***\n"
    assert I.verdicts(ok) == {"testRlcMacDownlink": [0, -8], "testRlcMacUplink": []}


# --- given the fetched sources ---------------------------------------------------------------------


def _corpus():
    if not _SOURCES:
        return None
    return K.read_sources(_SOURCES)


def test_both_censuses_are_rederived_from_the_pinned_sources():
    read = _corpus()
    if read is None:
        return
    with open(os.path.join(K.CORPUS_DIR, K.CENSUS), encoding="utf-8") as fh:
        assert json.load(fh) == json.loads(K.dumps(K.census(read)))


def test_fixtures_derived_from_44060s_descriptions_are_bit_exact():
    """By hand from TS 44.060: an uplink control block is the MAC header 01 00000 0 (10.3.2) and the
    message; a Packet Control Acknowledgement (11.2.2) for TLLI C0123456 with CTRL_ACK 11, the
    Release 5 and 6 additions present and empty, is 000001, the TLLI, 11, 1 0 0 1 0, then padding
    bits: 0 and the pattern from the block's bit 54 (54 mod 8 = 6: "11", then octets 2b):
    40 07 00 48 d1 5b 93 2b*16. A Packet Uplink Dummy Control Block (11.2.8b) for TLLI 12345678
    with the Release 5 addition present and empty: 40 0c 48 d1 59 e2 2b*17. A Packet Downlink
    Dummy Control Block (11.2.8) under the header 01 00 0 001 (USF 1), PAGE_MODE 00, no
    PERSISTENCE_LEVEL: 41 94 2b*21 -- the block osmo-pcu's own test decodes."""
    read = _corpus()
    if read is None:
        return
    g = K.grammar(read)
    c = C.Codec(g)
    ul, dl = "Uplink RLC/MAC control message", "Downlink RLC/MAC control message"
    cases = [
        (ul, "01000000", [E("MESSAGE_TYPE", "000001"), E("TLLI/G-RNTI", format(0xC0123456, "032b")), E("CTRL_ACK", "11")],
         "40070048d15b93" + "2b" * 16),
        (ul, "01000000", [E("MESSAGE_TYPE", "000011"), E("TLLI / G-RNTI", format(0x12345678, "032b"))],
         "400c48d159e2" + "2b" * 17),
        (dl, "01000001", [E("MESSAGE_TYPE", "100101"), E("PAGE_MODE", "00")], "4194" + "2b" * 21),
    ]  # fmt: skip
    for which, header, entries, want in cases:
        scope = g.scope_of(which, "44060")
        bits = header + c.encode(which, entries, length=176, scope=scope, offset=8)
        assert bytes(int(bits[i : i + 8], 2) for i in range(0, 184, 8)).hex() == want, which
        got = "".join(format(b, "08b") for b in bytes.fromhex(want))
        assert c.decode(which, got[8:], scope=scope, offset=8) == entries


def test_the_independent_census_holds_against_the_oracles_published_results():
    read = _corpus()
    if read is None:
        return
    files = {}
    for name in I.OSMO_PCU["files"]:
        path = os.path.join(_SOURCES, "osmo-pcu", name)
        if not os.path.isfile(path):
            return
        files[name] = open(path, encoding="utf-8").read()
    rows = I.run(
        K.grammar(read),
        files["RLCMACTest.cpp"],
        files["RLCMACTest.ok"],
        files["RLCMACTest.err"],
        C.Codec,
    )
    with open(os.path.join(K.CORPUS_DIR, "INDEPENDENT.json"), encoding="utf-8") as fh:
        assert json.load(fh)["rows"] == json.loads(json.dumps(rows))
    assert all(not r["fields_differ"] for r in rows)


def test_ci_fetches_the_pinned_sources_and_requires_them():
    """One job owns the corpus (L2): it fetches by the manifest's pins, re-derives both censuses, and
    runs the source-bound tests with their sources required, so they cannot pass by returning early."""
    workflow = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if not os.path.isfile(workflow):
        return  # an installed wheel carries no workflow
    with open(workflow, encoding="utf-8") as fh:
        jobs = re.split(r"\n  (?=[a-z][a-z0-9-]*:\n)", fh.read())
    owners = [j for j in jobs if "tools/csn1/corpus.py" in j]
    assert len(owners) == 1 and owners[0].startswith("csn1-corpus:"), "one job owns the corpus"
    job = owners[0]
    assert "testdata/corpus/MANIFEST.json" in job and "csn1/independent.py" in job, (
        "the cache key hashes the pins"
    )
    assert "--sources build/csn1-sources --fetch --check" in job
    assert "BCIR_CSN1_SOURCES: build/csn1-sources" in job
    assert "--require bcir.tests.test_csn1:_SOURCES" in job
    me = "test_ci_fetches_the_pinned_sources_and_requires_them"
    bound = [
        n for n in globals() if n.startswith("test_") and n != me and "= _corpus()" in _source(n)
    ]
    assert len(bound) == 3, bound
    for name in bound:
        assert f"bcir.tests.test_csn1:{name}" in job, name


def _source(name: str) -> str:
    import inspect

    return inspect.getsource(globals()[name])


def test_a_live_runs_fields_are_classified_by_how_the_decoders_report_them():
    """`independent.classify`: the same values agree; osmo-pcu's octets, its value-plus-one lengths
    and a part one decoder does not read are reporting, not disagreement; a value both read and
    differ on is a misalignment."""
    assert I.classify("a", [5], [5], 4) == "agree"
    assert I.classify("a", [0xC0FFEE], [0xC0, 0xFF, 0xEE], 24) == "octets"
    assert I.classify("a", [0b101], [0b10100000], 3) == "misaligned"  # one octet is not an array
    assert I.classify("a", [0b101101101], [0b10110110, 0b10000000], 9) == "octets"  # left-aligned
    assert I.classify("n", [3, 7], [4, 8], 6, frozenset({"n"})) == "plus one"
    assert (
        I.classify("n", [3, 7], [4, 8], 6) == "misaligned"
    )  # only the named lengths are stored plus one
    assert I.classify("a", [1, 2, 3], [1, 2], 4) == "count only"
    assert I.classify("a", [1, 2], [2], 4) == "misaligned"


def _live():
    import importlib.util

    path = os.path.join(_ROOT, "tools", "csn1", "live.py")
    if not os.path.isfile(path):
        return None  # an installed wheel carries no tools
    spec = importlib.util.spec_from_file_location("bcir_csn1_live", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_reporting_difference_holds_only_where_the_values_pass_its_test():
    """The live run's attribution (`tools/csn1/live.py`): a reporting rule names a cause only when
    the values bear it out, so a misalignment that happens to fall on such a field stays
    unexplained."""
    live = _live()
    if live is None:
        return
    assert live._escape([15, 10, 15, 5], [10, 5]) and live._escape([15, 15, 8], [15, 8])
    assert not live._escape([15, 10, 5], [10, 6]) and not live._escape([10, 5], [10, 5])
    assert not live._escape([10, 5], [5])  # only a 1111 may be the one osmo-pcu reports as a choice
    assert live._octets_each([0xF5F84C40, 69], [245, 248, 76, 64, 69], [32, 8])
    assert not live._octets_each([0xF5F84C40, 69], [245, 248, 76, 64, 70], [32, 8])
    assert live._last_octet([0xACA81157], [0x57]) and not live._last_octet([0xACA81157], [0xAC])
    assert live._markers([11, 7, 1], [7, 1, 0]) and not live._markers([11, 7, 1], [7, 2, 0])
    assert live._named_apart([27, 8], [8]) and not live._named_apart([27, 8], [27])
    labels = {"tbf_est"}
    puan = "Packet Uplink Ack/Nack message content"
    assert live._deviation(puan, "tbfest", labels, [0], [1], [1]).startswith("deviation:")
    assert (
        live._deviation(puan, "tbfest", set(), [0], [1], [1]) is None
    )  # the block never reaches it
    psi2 = "PSI2 message content"
    assert live._deviation(psi2, "rflnumber", set(), [11, 7, 1], [7, 1, 0], [4, 4, 4]).startswith(
        "reporting:"
    )
    assert live._deviation(psi2, "rflnumber", set(), [11, 7, 1], [9, 1, 0], [4, 4, 4]) is None
    assert live._rejection(
        "MBMS Service Request message content", "csnStreamDecoder (type: unknown (15)):  ", set()
    )
    assert (
        live._rejection(live.PRR, "error NEED_MORE BITS TO UNPACK", set()) is None
    )  # no HFN_LSB here
