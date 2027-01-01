"""The lexical layer of XER in C (`runtime/c/bcir_xer.c`) reads and refuses what the Python rail does (`bcir/asn1/xer.py`).

The header says what the C twin decides, which is what no type decides: where a tag of a document begins and ends, by
which name, which characters a text has, and what is no part of either. So the two walk the same documents here: every
text of X.693's clause rows, the texts that senders with a random type write, and those with something in them changed
(`test_asn1_xer_peer`). What is compared is each tag's kind, the bounds of its name and the octet after it, for a
scanner that ends a tag one octet late has lost its place in all that follows; the characters of each text between two
tags; and of what is refused, the octet and the reason.

That it never reads or writes outside of its buffers, whatever the octets are, is the fuzzer's to show
(`runtime/c/fuzz_xer.c`), and here that the fuzzer would see it. Without a C compiler these tests say nothing.
"""

from __future__ import annotations

import os
import random
import subprocess
import tempfile

from bcir.asn1.codec import Asn1Error
from bcir.asn1.xer import (
    XML_PROLOG,
    _is_character,
    _string,
    _unescaped,
    escape_xmlcstring,
    parse,
    scan_tag,
)
from bcir.asn1.schema import Primitive
from bcir.asn1.tags import Universal
from bcir.tests import test_asn1_xer_peer
from bcir.tests.asn1_x693_rows import CONTROLS, DOCUMENTS, NO_SPELLING, ROWS, VERSIONS, document
from bcir.toolchain import host_c_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_SOURCES = ["bcir_xer.c", "test_xer.c"]
_CC = host_c_compiler()  # None in the quick tier, which hides the host's compilers
_SEED = 20260727

#: `bcir_xer_status`.
_STATUS = {
    0: "OK",
    1: "TRUNCATED",
    2: "MALFORMED",
    3: "EXCLUDED",
    4: "UNREPRESENTABLE",
    5: "OVERFLOW",
    6: "INVALID",
}
#: `bcir_xer_excluded`, and how the Python rail names each.
_EXCLUDED = {
    1: "a comment",
    2: "a processing instruction",
    3: "a CDATA section",
    4: "a document type declaration",
    5: "the ATTRIBUTE instruction of EXTENDED-XER",
    6: "the NAMESPACE instruction of EXTENDED-XER",
}
#: `bcir_xer_tag_kind`, as `scan_tag` has them.
_KIND = {0: "start", 1: "end", 2: "empty"}
#: What a walk goes on after.
_WALKED = (*_KIND.values(), "text")
_TEXT = Primitive(Universal.UTF8_STRING, "UTF8String")


def _build(tmp: str) -> str | None:
    if _CC is None:
        return None
    out = os.path.join(tmp, "test_xer")
    proc = None
    for std in ("c23", "c2x", "c11"):
        proc = subprocess.run(
            [
                _CC,
                f"-std={std}",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                _C,
                *[os.path.join(_C, name) for name in _SOURCES],
                "-o",
                out,
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return out
    raise AssertionError(f"the XER twin must build warning-clean:\n{proc.stderr[:3000]}")


def _run(binary: str, lines: list[str]) -> list[str]:
    proc = subprocess.run(
        [binary], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, f"driver exited {proc.returncode}: {proc.stderr[:2000]}"
    answers = proc.stdout.splitlines()
    assert len(answers) == len(lines)
    return answers


def _hex(data: bytes) -> str:
    return data.hex() if data else "-"


def _octets(printed: str) -> bytes:
    return b"" if printed == "-" else bytes.fromhex(printed)


# --- whole documents ---------------------------------------------------------------------


def _walked(octets: bytes) -> list | None:
    """What the Python rail finds in a document from its first octet on: each tag, each text beside one with its
    characters, or None for them where it has none, and why no tag begins where that is; None where the octets are no
    UTF-8. Every place is an octet's."""
    try:
        text = octets.decode()
    except UnicodeDecodeError:
        return None
    places = [0]
    for character in text:
        places.append(places[-1] + len(character.encode()))
    found: list = []
    at = 0
    while at < len(text):
        if text[at] != "<":
            stop = text.find("<", at)
            stop = len(text) if stop < 0 else stop
            try:
                characters = _unescaped(text, at, stop)
            except Asn1Error:
                characters = None
            found.append(("text", places[at], characters))
            at = stop
            continue
        try:
            kind, name, end = scan_tag(text, at)
        except Asn1Error as error:
            why = next((what for what in _EXCLUDED.values() if what in str(error)), "no tag")
            assert error.offset == places[at], (text, error)
            found.append((why, places[at]))
            break
        begins = at + (2 if kind == "end" else 1)
        found.append((kind, places[at], places[begins], len(name), places[end]))
        at = end
    return found


def _answered(line: str) -> list:
    """What the C twin says of a document (`walk` in `test_xer.c`), in the same words."""
    said, *words, last = line.split(" ")
    assert said == "OK", line
    found: list = []
    for word in words:
        kind, *rest = word.split(":")
        if kind == "t":
            at, characters = rest
            value = None if characters.startswith("!") else _octets(characters).decode()
            assert value is not None or _STATUS[int(characters[1:])] in ("MALFORMED", "TRUNCATED")
            found.append(("text", int(at), value))
        else:
            found.append((_KIND[int(kind)], *map(int, rest)))
    if last != ".":
        at, status, reason = map(int, last[1:].split(":"))
        if _STATUS[status] == "EXCLUDED":
            found.append((_EXCLUDED[reason], at))
        else:
            assert _STATUS[status] in ("MALFORMED", "TRUNCATED") and not reason, line
            found.append(("no tag", at))
    return found


def _hold(documents: list[bytes]) -> list[list]:
    """The same walk on both rails over each of the documents, and what was found. Its prolog (8.2.1) is no element,
    and is left to whoever has the whole of the document."""
    prolog = XML_PROLOG.encode()
    documents = [octets.removeprefix(b"\xef\xbb\xbf").removeprefix(prolog) for octets in documents]
    with tempfile.TemporaryDirectory() as tmp:
        binary = _build(tmp)
        if binary is None:
            return []
        answers = _run(binary, [f"walk {_hex(octets)}" for octets in documents])
    walks = []
    for octets, line in zip(documents, answers):
        mine, said = _walked(octets), _answered(line)
        if mine is None:  # refused as a whole (8.1.3), and by the twin at one place or another
            texts = [each[-1] for each in said if each[0] == "text"]
            assert said[-1][0] not in _WALKED or None in texts, (octets, said)
            continue
        assert said == mine, (octets, said, mine)
        walks.append(mine)
    return walks


def test_every_text_of_the_clause_rows_is_walked_alike():
    texts = [text for row in DOCUMENTS for text in (row.text, *row.others)]
    texts += [text for row in DOCUMENTS for text, _why in row.refused]
    for row in ROWS:
        texts += map(document, (row.text, *row.others, *(text for text, _why in row.refused)))
    texts += (document(row.text) for row in (*VERSIONS, *NO_SPELLING))
    walks = _hold([text.encode() for text in texts])
    if not walks:
        return
    ends = {walk[-1][0] for walk in walks if walk}
    assert ends >= {"end", "empty", "text", "no tag", *_EXCLUDED.values()}, ends


def test_the_documents_of_random_senders_are_walked_alike():
    """Those that BASIC-XER reads, and those near to them, of which some are no UTF-8."""
    documents = []
    for case in test_asn1_xer_peer._cases():
        r = random.Random(case.seed)
        for value in case.values:
            documents += (
                case.kind.peer.write(value).encode(),
                case.kind.peer.write(value, r).encode(),
            )
        documents += test_asn1_xer_peer._near(case, r)
    walks = _hold(documents)
    if not walks:
        return
    refused = sum(walk[-1][0] not in _WALKED for walk in walks if walk)
    assert len(documents) * 9 // 10 < len(walks) < len(documents) - 10, (len(documents), len(walks))
    assert 20 < refused < len(walks) // 4, (refused, len(walks))


def test_a_string_has_the_same_characters():
    """The twin reads a string with its control characters, which are elements to a walk; and without numeric escapes
    (9.1.3) those alone that `escape_xmlcstring` writes."""
    contents = []
    for case in test_asn1_xer_peer._cases():
        r = random.Random(case.seed)
        for value in case.values:
            todo = [parse(case.kind.peer.write(value, r))]
            while todo:
                element = todo.pop()
                todo += element.children
                if element.inner != element.end and all(map(_is_character, element.children)):
                    contents.append(element)
    with tempfile.TemporaryDirectory() as tmp:
        binary = _build(tmp)
        if binary is None:
            return
        texts = [element.text[element.inner : element.close].encode() for element in contents]
        lines = [f"unescape {numeric} {_hex(text)}" for text in texts for numeric in (1, 0)]
        # a numeric escape of each width that UTF-8 has, up to the last character: the cases' writers use few
        wide = (0xE9, 0x7FF, 0x800, 0xFFFD, 0x10000, 0x1F600, 0x10FFFF)
        lines += [
            f"unescape 1 {_hex(escape.encode())}"
            for code in wide
            for escape in (f"&#x{code:X};", f"&#{code};")
        ]
        answers = iter(_run(binary, lines))
    canonical = 0
    for element, text in zip(contents, texts):
        value = _string(element, _TEXT)
        assert next(answers) == f"OK {_hex(value.encode())}", (text, value)
        own = escape_xmlcstring(value).encode() == text
        assert next(answers) == (f"OK {_hex(value.encode())}" if own else "ERR 3"), (text, value)
        canonical += own
    assert canonical > 200 and len(contents) - canonical > 50, (canonical, len(contents))
    for code in wide:
        for _spelling in ("hexadecimal", "decimal"):
            assert next(answers) == f"OK {_hex(chr(code).encode())}", hex(code)


# --- the escaper -------------------------------------------------------------------------


def test_the_escaper_agrees_character_for_character():
    """X.680 12.15.4 and 12.15.5, and both rails read back what they write."""
    strings = ["", "a", "a<b>&c", "\t\n\r", "&&&", "<<<", ">>>", "".join(map(chr, range(32)))]
    strings += [
        "\u00e9\u4e2d\U0001f600",
        "\ud7ff",
        "\ue000",
        "\ufffd",
        "\u0080\u0085",
        "\U0010ffff",
    ]
    r = random.Random(_SEED)
    ranges = ((0, 0x7F), (0xA0, 0x2FF), (0x4E00, 0x4EFF), (0x10000, 0x100FF))
    for _ in range(120):
        strings.append("".join(chr(r.randint(*r.choice(ranges))) for _ in range(r.randint(0, 24))))
    with tempfile.TemporaryDirectory() as tmp:
        binary = _build(tmp)
        if binary is None:
            return
        answers = _run(binary, [f"escape {_hex(text.encode())}" for text in strings])
        written = [escape_xmlcstring(text).encode() for text in strings]
        for text, octets, got in zip(strings, written, answers):
            assert got == f"OK {_hex(octets)}", (text, got)
        for text, got in zip(strings, _run(binary, [f"unescape 0 {_hex(o)}" for o in written])):
            assert got == f"OK {_hex(text.encode())}", (text, got)


def test_a_character_without_a_place_in_a_document_is_refused_on_both_rails():
    """X.680 12.15.1, 12.15.8: U+FFFE and U+FFFF, by themselves and by their numbers; and a control character and a
    surrogate by its number. Nor has any other element than those of 12.15.5 a place in a string."""
    with tempfile.TemporaryDirectory() as tmp:
        binary = _build(tmp)
        if binary is None:
            return
        for text in ("\ufffe", "\uffff", "a\ufffe"):
            assert _run(binary, [f"escape {_hex(text.encode())}"]) == ["ERR 4"], text
            try:
                escape_xmlcstring(text)
            except Asn1Error as error:
                assert "12.15.1" in str(error)
            else:
                raise AssertionError(text)
        cases = ["\ufffe", "a\uffff", *map(chr, CONTROLS), *(f"&#{code};" for code in CONTROLS)]
        cases += ["&#55296;", "&#xDFFF;", "&#xfffe;", "&#65535;", "&#1114112;", "&#x110000;"]
        cases += [
            "&#xffffffffffffffff41;",
            "&#;",
            "&#x;",
            "&#X41;",
            "&#x4g;",
            "&#4",
            "&",
            "&a;",
            ">",
        ]
        cases += [
            "<tab/>",
            "<lf/>",
            "<cr/>",
            "<is5/>",
            "<NUL/>",
            "<nul />",
            "<nul></nul>",
            "<b>a</b>",
        ]
        answers = _run(binary, [f"unescape 1 {_hex(text.encode())}" for text in cases])
        for text, got in zip(cases, answers):
            assert got in ("ERR 1", "ERR 2"), (text, got)
            try:
                _string(parse(document(text)), _TEXT)
            except Asn1Error:
                continue
            raise AssertionError(text)


def test_a_text_that_ends_too_early_is_told_from_a_wrong_one():
    """A string, or a tag, that is good and is cut at any octet is what it has until there, or is TRUNCATED: a reader may go
    on where more octets come. What no octet more would make good is MALFORMED."""
    texts = ["a&amp;b", "&lt;&gt;", "&#65;", "&#x1F600;", "\u00e9\u4e2d\U0001f600"]
    texts += [escape_xmlcstring(chr(code)) for code in CONTROLS]
    tags = ["<a>", "</a>", "<a/>", "<a-b />", "<_XML-a\t>", "</BIT_STRING\n>", "<T1 \r\n/>"]
    wrong = [
        "&am;",
        "&amq",
        "&b",
        "&lte",
        "<nux",
        "<nul>",
        "<nul/x",
        "<nul ",
        "<q",
        "&#4x",
        "&#x4g",
    ]
    cuts = [text.encode()[:at] for text in texts for at in range(len(text.encode()))]
    ends = [tag.encode()[:at] for tag in tags for at in range(1, len(tag))]
    with tempfile.TemporaryDirectory() as tmp:
        binary = _build(tmp)
        if binary is None:
            return
        answers = _run(binary, [f"unescape 1 {_hex(cut)}" for cut in cuts])
        for cut, got in zip(cuts, answers):
            try:
                value = _string(parse(document(cut.decode())), _TEXT)
            except (Asn1Error, UnicodeDecodeError):
                assert got == "ERR 1", (cut, got)
            else:
                assert got == f"OK {_hex(value.encode())}", (cut, got)
        assert sum(got == "ERR 1" for got in answers) > 100, answers
        assert set(_run(binary, [f"tag {_hex(cut)} 0" for cut in ends])) == {"ERR 1"}, ends
        answers = _run(binary, [f"unescape 1 {_hex(text.encode())}" for text in wrong])
        assert set(answers) == {"ERR 2"}, list(zip(wrong, answers))


#: What libFuzzer does with an input, for each line of hexadecimal digits.
_ONE_BY_ONE = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);
int main(void) {
  static uint8_t data[4096];
  static char line[8200];
  while (fgets(line, sizeof line, stdin) != NULL) {
    size_t n = 0;
    unsigned octet;
    while (n < sizeof data && sscanf(line + 2 * n, "%2x", &octet) == 1) data[n++] = (uint8_t)octet;
    LLVMFuzzerTestOneInput(data, n);
  }
  return 0;
}
"""


def test_the_fuzzer_sees_a_read_past_the_end_of_a_document():
    """Every document that is cut, through the fuzzer's own entry with the sanitizers on: nothing is read behind it. And
    where the scanner has lost the bound of one read, which no answer that it gives shows, that read is seen."""
    from bcir.tests.test_gen_c import _sanitizing_compiler

    flags = ("-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all")
    cc = None if _CC is None else _sanitizing_compiler(flags)
    if cc is None:
        return
    documents = [
        "<a/>",
        "</a>",
        '<a b="1"/>',
        "<a:b>",
        "<_XMLa />",
        "<BIT_STRING>",
        "<!-- -->",
        "<?xml?>",
    ]
    documents += ["<![CDATA[x]]>", "<a>&amp;&#65;&#x41;</a>", "<nul/>", "\u00e9\u4e2d\U0001f600"]
    octets = [text.encode() for text in documents]
    lines = [whole[:at].hex() for whole in octets for at in range(len(whole) + 1)]
    with open(os.path.join(_C, "bcir_xer.c"), encoding="utf-8") as source:
        text = source.read()
    bound = "    if (cursor + 1 >= len) return BCIR_XER_TRUNCATED;\n"
    assert text.count(bound) == 1
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in (
            ("main.c", _ONE_BY_ONE),
            ("whole.c", text),
            ("lost.c", text.replace(bound, "")),
        ):
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as out:
                out.write(body)
        for unit in ("whole", "lost"):
            binary = os.path.join(tmp, unit)
            sources = [os.path.join(tmp, "main.c"), os.path.join(tmp, f"{unit}.c")]
            command = [cc, "-std=c11", "-O1", *flags, "-I", _C, *sources]
            command += [os.path.join(_C, "fuzz_xer.c"), "-o", binary]
            built = subprocess.run(command, capture_output=True, text=True, timeout=300)
            assert built.returncode == 0, built.stderr[-3000:]
            ran = subprocess.run(
                [binary], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=300
            )
            if unit == "whole":
                assert ran.returncode == 0, ran.stderr[:3000]
            else:
                assert "heap-buffer-overflow" in ran.stderr, (ran.returncode, ran.stderr[:3000])


def test_the_utf8_decoder_refuses_what_is_not_a_character():
    """8.1.3. Two readers that differ in what octets mean are a way past the first of them, and Python's own decoder
    is asked here."""
    cases = [
        b"\xc0\x80",  # U+0000 in two octets
        b"\xe0\x80\x80",  # and in three
        b"\xf0\x80\x80\x80",  # and in four
        b"\xed\xa0\x80",  # U+D800, a surrogate
        b"\xf4\x90\x80\x80",  # past U+10FFFF
        b"\xf5\x80\x80\x80",
        b"\x80",  # no first octet
        b"\xc3",  # cut off
        b"\xc3\x28",
        b"\xc3\xa9",
        b"\xed\x9f\xbf",
        b"\xf4\x8f\xbf\xbf",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        binary = _build(tmp)
        if binary is None:
            return
        answers = _run(binary, [f"utf8 {_hex(data)} 0" for data in cases])
    for data, got in zip(cases, answers):
        try:
            character = data.decode("utf-8")
        except UnicodeDecodeError:
            assert got.startswith("ERR"), (data, got)
        else:
            assert got == f"OK {ord(character)} {len(data)}", (data, got)


def test_white_space_is_four_characters():
    """8.1.4."""
    with tempfile.TemporaryDirectory() as tmp:
        binary = _build(tmp)
        if binary is None:
            return
        cases = {
            "   x": 3,
            "\t\n\r x": 4,
            "\x0bx": 0,
            "\x0cx": 0,
            "x": 0,
            "": 0,
            "\u00a0x": 0,
            " ": 1,
        }
        answers = _run(binary, [f"space {_hex(text.encode())} 0" for text in cases])
        assert answers == [f"OK {end}" for end in cases.values()]
