"""IF-17: XML 1.0 (Fifth Edition) with Namespaces in XML 1.0, `bcir/formats/xml10.py`
(docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-17).

* **The canonical form** -- James Clark's, the W3C suite's output form: sorted attributes,
  escapes, processing instructions kept and comments dropped, CDATA and character references
  read as text, line ends normalized, attribute values normalized by their declared types, the
  internal subset's attribute defaults applied, and notations in the second form.
* **Every fatal error by name** -- a table of documents that break one production or one
  well-formedness constraint each, each refused with its own message.
* **The profile's line** -- billion laughs and external-entity (XXE) documents refused before
  any expansion or fetch; parameter entities; the encodings read (UTF-8, UTF-16 with its byte
  order mark, US-ASCII, ISO-8859-1), the contradictions that are fatal, the encodings refused;
  XML 1.1 refused; each with its declared reason code.
* **Namespaces in XML 1.0** -- expanded names, undeclaring, and each constraint refused.
* **Bounds** -- depth (an explicit stack: 100,000 levels end in a refusal, not a recursion
  error), attributes, nodes and octets.
* **The writer** -- `read(write(d))` gives `d` back over random trees; what has no XML form is
  refused.
* **Totality** -- mutated documents end in a document or an `XmlError`.
* **The W3C XML Conformance Test Suite** -- when a fetched suite is named
  (`BCIR_XML_CONFORMANCE`, a directory `tools/formats/xml_conformance.py --fetch` made), it
  passes over the declared subset; CI's xml-conformance job fetches it and requires it.

`tools/testing/faults/xml10.json` breaks each of these.
"""

from __future__ import annotations

import os
import random
import re
import subprocess
import sys
import time

from bcir.formats import xml10 as X

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_SUITE = os.environ.get("BCIR_XML_CONFORMANCE", "")
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _refused(fn, kind: str, *fragments, code: str | None = None):
    try:
        fn()
    except X.XmlError as exc:
        assert exc.kind == kind, (exc.kind, str(exc))
        for f in fragments:
            assert f in str(exc), (f, str(exc))
        if code is not None:
            assert exc.code == code, (exc.code, str(exc))
        return exc
    raise AssertionError(f"not refused: {fragments}")


def _canon(text: str, **kw) -> str:
    return X.canonical(X.read(text.encode("utf-8"), X.Profile(**kw)))


def test_the_canonical_form_the_suite_uses():
    assert _canon('<doc b="2" a="1"><x/>t&amp;&lt;&gt;"\t</doc>') == (
        '<doc a="1" b="2"><x></x>t&amp;&lt;&gt;&quot;&#9;</doc>'
    )
    assert _canon(
        "<?pi data?><doc><!-- dropped --><?p?><![CDATA[<&>]]>&#x41;&#66;</doc><?q x?>"
    ) == ("<?pi data?><doc><?p ?>&lt;&amp;&gt;AB</doc><?q x?>")
    # line ends (§2.11) and attribute-value normalization (§3.3.3): white space to spaces, a
    # character reference kept as its character, non-CDATA types collapsed
    raw = b'<!DOCTYPE d [<!ATTLIST d t NMTOKENS #IMPLIED>]><d a="x\r\ny\tz&#10;" t="  a   b "/>\r\n'
    assert X.canonical(X.read(raw)) == '<d a="x y z&#10;" t="a b"></d>'
    assert X.canonical(X.read(b"<d>a\r\nb\rc</d>")) == "<d>a&#10;b&#10;c</d>"
    # the internal subset's defaults, the first declaration binding; #FIXED applied; notations
    doc = X.read(
        b'<!DOCTYPE d [<!ATTLIST d a CDATA "one" a CDATA "two" f CDATA #FIXED "fx" i ID #IMPLIED>'
        b"<!NOTATION n SYSTEM 'sys'><!NOTATION m PUBLIC 'pub'>]><d/>"
    )
    assert doc.root.attributes == [("a", "one"), ("f", "fx")]
    assert X.canonical(doc) == (
        "<!DOCTYPE d [\n<!NOTATION m PUBLIC 'pub'>\n<!NOTATION n SYSTEM 'sys'>\n]>\n"
        '<d a="one" f="fx"></d>'
    )


NOT_WF = (
    ("<doc>", "is not closed"),
    ("<a></b>", "Element Type Match"),
    ('<a x="1" x="2"/>', "Unique Att Spec"),
    ('<a x="<"/>', "No < in Attribute Values"),
    ("<a>]]></a>", "']]>' in character data"),
    ("<a><!-- a -- b --></a>", "'--' inside a comment"),
    ("<a><?xml x?></a>", "a processing instruction named xml"),
    ("<a/><?xml version='1.0'?>", "a processing instruction named xml"),
    (" <?xml version='1.0'?><a/>", "a processing instruction named xml"),
    ("<?xml version='2.0'?><a/>", "is no VersionNum"),
    ("<?xml encoding='UTF-8'?><a/>", "begins with its version"),
    ("<?xml version='1.0' standalone='maybe'?><a/>", "neither 'yes' nor 'no'"),
    ("<?xml version='1.0'standalone='yes'?><a/>", "white space before standalone"),
    ("<a>&#0;</a>", "Legal Character"),
    ("<a>&#xD800;</a>", "Legal Character"),
    ("<a>\x01</a>", "U+0001 is not an XML character"),
    ("<a>&nope;</a>", "WFC: Entity Declared"),
    ("<a>&amp</a>", "ends in ';'"),
    ("<a/>text", "content after the root element"),
    ("<a/><b/>", "content after the root element"),
    ("", "expected the root element"),
    ("<!DOCTYPE a [<!ELEMENT a %e;>]><a/>", "PEs in Internal Subset"),
    ('<!DOCTYPE a [<!ENTITY e "%p;">]><a/>', "PEs in Internal Subset"),
    ('<!DOCTYPE a [<!ENTITY % p SYSTEM "x" NDATA n>]><a/>', "NDATA on a parameter entity"),
    ("<!DOCTYPE a [<!ELEMENT a (#PCDATA|b)>]><a/>", "mixed content model"),
    ("<!DOCTYPE a [<!ELEMENT a (b|c,d)>]><a/>", "'|' and ',' mixed"),
    ("<!DOCTYPE a [<!ELEMENT a (b,)>]><a/>", "an element type in a content model"),
    ("<!DOCTYPE a [<!ATTLIST a x (|b) #IMPLIED>]><a/>", "Name or Nmtoken in an enumeration"),
    ("<!DOCTYPE a [<!ATTLIST a x CDATA>]><a/>", "white space before the default declaration"),
    ("<!DOCTYPE a [<![INCLUDE[ ]]>]><a/>", "expected a markup declaration"),
    ('<!DOCTYPE a PUBLIC "{bad}" "s"><a/>', "PubidChar"),
    ('<!DOCTYPE a PUBLIC "ok"><a/>', "needs a system literal"),
    ("<!DOCTYPE a><!DOCTYPE a><a/>", "a second document type declaration"),
    ("<a><!ELEMENT b ANY></a>", "'<!' in content"),
    ("<a b='1'c='2'/>", "white space between attributes"),
    ("<1a/>", "expected an element's name"),
)


def test_every_fatal_error_is_refused_by_name():
    for text, fragment in NOT_WF:
        _refused(lambda t=text: X.read(t.encode("utf-8")), "not-wf", fragment)


BILLION_LAUGHS = (
    '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
    + "".join(
        f'<!ENTITY lol{i} "{("&lol" + (str(i - 1) if i > 1 else "") + ";") * 10}">'
        for i in range(1, 10)
    )
    + "]><lolz>&lol9;</lolz>"
)


def test_the_profile_refuses_every_expansion_and_every_fetch():
    t0 = time.perf_counter()
    _refused(lambda: X.read(BILLION_LAUGHS.encode()), "profile", "&lol9;", code="entity")
    assert time.perf_counter() - t0 < 1.0  # refused before any expansion
    xxe = '<!DOCTYPE a [<!ENTITY x SYSTEM "file:///etc/passwd">]><a>&x;</a>'
    _refused(lambda: X.read(xxe.encode()), "profile", "external entity", code="external-entity")
    _refused(
        lambda: X.read(b'<!DOCTYPE a [<!ENTITY x SYSTEM "http://e/">]><a b="&x;"/>'),
        "profile",
        code="external-entity",
    )
    # an external subset is not read: an entity it might declare is refused, not called undeclared
    _refused(lambda: X.read(b'<!DOCTYPE a SYSTEM "a.dtd"><a>&e;</a>'), "profile", code="undeclared")
    _refused(lambda: X.read(b"<!DOCTYPE a [<!ENTITY e 'v'>]><a>&e;</a>"), "profile", code="entity")
    _refused(
        lambda: X.read(b"<!DOCTYPE a [<!ENTITY % p '<!ENTITY q \"v\">'> %p;]><a/>"),
        "profile",
        code="parameter-entity",
    )
    _refused(lambda: X.read(b"<?xml version='1.1'?><a/>"), "profile", code="version")
    # the predefined five, and declarations nothing references, are read
    assert (
        X.read(
            b"<!DOCTYPE a [<!ENTITY e 'v'><!ENTITY lt '&#38;#60;'>]><a>&lt;&gt;&amp;&apos;&quot;</a>"
        )
        .root.children[0]
        .data
        == "<>&'\""
    )


def test_the_encodings_read_and_the_contradictions_refused():
    for data in (
        "<a>é</a>".encode(),
        b"\xef\xbb\xbf<a>\xc3\xa9</a>",
        "\ufeff<a>é</a>".encode("utf-16-le"),
        "\ufeff<?xml version='1.0' encoding='UTF-16'?><a>é</a>".encode("utf-16-be"),
        "<?xml version='1.0' encoding='ISO-8859-1'?><a>é</a>".encode("latin-1"),
    ):
        assert X.read(data).root.children[0].data == "é", data
    assert X.read(b"<?xml version='1.0' encoding='us-ascii'?><a>x</a>").root.children[0].data == "x"
    for data, kind, fragment in (
        (b"<?xml version='1.0' encoding='UTF-16'?><a/>", "not-wf", "no UTF-16 byte order mark"),
        (
            b"\xef\xbb\xbf<?xml version='1.0' encoding='ISO-8859-1'?><a/>",
            "not-wf",
            "UTF-8 byte order mark",
        ),
        (
            "\ufeff<?xml version='1.0' encoding='UTF-8'?><a/>".encode("utf-16-le"),
            "not-wf",
            "UTF-16 byte order mark",
        ),
        (b"<a>\xff</a>", "not-wf", "is not utf-8"),
        (b"<?xml version='1.0' encoding='US-ASCII'?><a>\xc3\xa9</a>", "not-wf", "is not ascii"),
        (b"<?xml version='1.0' encoding='Shift_JIS'?><a/>", "profile", "Shift_JIS"),
        (b"\x00\x00\x00<", "profile", "UCS-4"),
    ):
        _refused(lambda d=data: X.read(d), kind, fragment)


def test_namespaces_in_xml_1_0():
    doc = X.read(
        b'<r xmlns="urn:d" xmlns:p="urn:p"><p:e p:a="1" a="2"/><e xmlns=""/><x:y xmlns:x="urn:x"/></r>'
    )
    r = doc.root
    assert (r.namespace, r.local) == ("urn:d", "r")
    assert [(c.namespace, c.local) for c in r.children] == [
        ("urn:p", "e"),
        (None, "e"),
        ("urn:x", "y"),
    ]
    assert X.read(b"<xml:a/>").root.namespace == X.XML_NS
    for text, fragment in (
        ("<p:a/>", "the prefix p is not declared"),
        ("<a p:b='1'/>", "the prefix p is not declared"),
        ("<a:b:c/>", "is no QName"),
        ("<:a/>", "is no QName"),
        ("<a xmlns:p=''/>", "undeclared with an empty value"),
        ("<a xmlns:xml='urn:x'/>", "the prefix xml is bound only to its own namespace"),
        (f"<a xmlns:x='{X.XML_NS}'/>", "the XML namespace is bound only to the prefix xml"),
        ("<a xmlns:xmlns='urn:x'/>", "the prefix xmlns is never declared"),
        (f"<a xmlns='{X.XMLNS_NS}'/>", "the xmlns namespace is bound to no prefix"),
        ("<a xmlns:p='urn:x' xmlns:q='urn:x' p:b='1' q:b='2'/>", "one expanded name"),
        ("<!DOCTYPE a [<!ENTITY a:b 'x'>]><a/>", "entity name 'a:b' holds a colon"),
        ("<!DOCTYPE a [<!NOTATION a:b SYSTEM 'x'>]><a/>", "notation name 'a:b' holds a colon"),
        ("<a><?a:b?></a>", "PI target 'a:b' holds a colon"),
    ):
        _refused(lambda t=text: X.read(t.encode()), "ns", fragment)
    assert X.read(b"<a:b:c/>", X.Profile(namespaces=False)).root.name == "a:b:c"


def _seconds(data: bytes) -> float:
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        X.read(data)
        best = min(best, time.perf_counter() - t0)
    return best


def test_reading_is_linear_in_adjacent_text_pieces():
    """L3: a text node of a million references costs a million steps, not a million squared --
    16 times the pieces costs about 16 times the time (a ratio; repeated concatenation would be
    hundreds of times)."""
    small = _seconds(b"<r>" + b"&amp;x" * 4000 + b"</r>")
    large = _seconds(b"<r>" + b"&amp;x" * 64000 + b"</r>")
    assert large / max(small, 1e-4) < 64, (small, large)


def test_bounds_end_in_refusals():
    deep = b"<a>" * 100_000 + b"</a>" * 100_000
    _refused(lambda: X.read(deep), "limit", "nested past 256")
    assert X.read(b"<a>" * 256 + b"</a>" * 256).root.name == "a"
    many = b"<a " + b" ".join(b'x%d="1"' % i for i in range(20)) + b"/>"
    _refused(lambda: X.read(many, X.Profile(max_attributes=10)), "limit", "more than 10 attributes")
    _refused(
        lambda: X.read(b"<a>" + b"<b/>" * 50 + b"</a>", X.Profile(max_nodes=20)),
        "limit",
        "more than 20 nodes",
    )
    _refused(
        lambda: X.read(b"<a/>" + b" " * 100, X.Profile(max_bytes=50)),
        "limit",
        "past this profile's 50",
    )
    _refused(
        lambda: X.read(b"<!DOCTYPE a [<!ELEMENT a " + b"(" * 300 + b"b" + b")" * 300 + b">]><a/>"),
        "limit",
        "content model nested past",
    )


_TAGS = ("a", "b", "p:q", "long-name.x", "\u6c34")


def _tree(rng: random.Random, depth: int = 0) -> X.Element:
    el = X.Element(rng.choice(_TAGS))
    for k in range(rng.randint(0, 3)):
        el.attributes.append(
            (f"at{k}", "".join(rng.choice("a <&>\"'\t\n\u00e9") for _ in range(rng.randint(0, 6))))
        )
    if any(n.startswith("p:") for n in [el.name] + [a for a, _ in el.attributes]):
        el.attributes.append(("xmlns:p", "urn:p"))
    for _ in range(rng.randint(0, 4) if depth < 4 else 0):
        roll = rng.random()
        if roll < 0.5:
            el.children.append(_tree(rng, depth + 1))
        elif roll < 0.75 and not (el.children and isinstance(el.children[-1], X.Text)):
            el.children.append(
                X.Text("".join(rng.choice("x <&>]]\n\r\t\u00e9") for _ in range(rng.randint(1, 8))))
            )
        elif roll < 0.88:
            el.children.append(X.PI("t", rng.choice(["", "d", "a b"])))
        else:
            el.children.append(X.Comment(rng.choice(["", " c ", "x-y"])))
    return el


def test_the_writer_round_trips_and_refuses_what_has_no_xml_form():
    rng = random.Random(1998)
    for _ in range(300 if _THOROUGH else 100):
        doc = X.Document(_tree(rng), prolog=[X.PI("pi", "x")], epilog=[X.Comment("e")])
        back = X.read(X.write(doc))
        assert X.canonical(back) == X.canonical(doc)
        assert X.write(back) == X.write(doc)
    for bad, fragment in (
        (X.Element("1x"), "no XML Name"),
        (X.Element("a", [("b", "\x01")]), "no XML character"),
        (X.Element("a", [("b", "1"), ("b", "2")]), "twice"),
        (X.Element("a", children=[X.Comment("a--b")]), "'--'"),
        (X.Element("a", children=[X.Comment("a-")]), "ending in '-'"),
        (X.Element("a", children=[X.PI("xml", "")]), "named xml"),
        (X.Element("a", children=[X.PI("p", "?>")]), "'?>'"),
        (X.Element("a", children=[X.Text("\ufffe")]), "no XML character"),
    ):
        _refused(lambda b=bad: X.write(X.Document(b)), "not-wf", fragment)


_OF_ANOTHER_KIND = (None, True, 5, 10**5000, 1.5, b"a", [1], {"a": 1}, "\ud800", object())


def test_a_tree_of_another_kind_or_within_itself_is_refused_in_both_forms():
    e = X.Element
    for form in (X.write, X.canonical):
        for value in _OF_ANOTHER_KIND:
            for tree in (
                e(value),
                e("a", [(value, "b")]),
                e("a", [("b", value)]),
                e("a", [value]),
                e("a", value) if not isinstance(value, list) else e("a", tuple(value)),
                e("a", [], value) if not isinstance(value, list) else e("a", [], tuple(value)),
                e("a", [], [value]),
                e("a", [], [X.Text(value)]),
                e("a", [], [X.PI(value, "")]),
                e("a", [], [X.PI("t", value)]),
                e("a", [], [X.Comment(value)]),
                value,
            ):
                _refused(lambda t=tree, f=form: f(X.Document(t)), "not-wf", "")
            for around in ({"prolog": value}, {"epilog": value}, {"prolog": [X.Text("a")]}):
                _refused(lambda a=around, f=form: f(X.Document(e("a"), **a)), "not-wf", "")
        for root in (X.Text("a"), X.Comment("a"), X.PI("a", "")):
            _refused(lambda r=root, f=form: f(X.Document(r)), "not-wf", "root is an element")
        loop = e("a", [], [e("b")])
        loop.children[0].children.append(loop)
        _refused(
            lambda f=form, a=loop: f(X.Document(a)), "not-wf", "the element a is within itself"
        )
    # one element in two places is no loop: it is written in both
    b = e("b", [("c", "d")], [X.Text("t")])
    assert X.canonical(X.Document(e("a", [], [b, b]))) == '<a><b c="d">t</b><b c="d">t</b></a>'
    assert X.write(X.Document(e("a", [], [e("b"), b]))).endswith(b'<a><b/><b c="d">t</b></a>')


SEEDS = (
    b"<?xml version='1.0'?><!DOCTYPE d [<!ATTLIST d a CDATA 'x'><!ELEMENT d (#PCDATA|e)*>]><d b='1'>t<e/>&amp;<![CDATA[c]]><?p q?><!--c--></d>",
    b"<r xmlns='urn:a' xmlns:p='urn:p'><p:e p:a='1'>&#x41;</p:e></r>",
    b"<!DOCTYPE a PUBLIC 'p' 's' [<!NOTATION n SYSTEM 's'><!ENTITY e SYSTEM 'x' NDATA n>]><a/>",
)


def test_the_reader_is_total_on_mutations():
    rng = random.Random(1008)
    outcomes = {"read": 0, "refused": 0}
    for _ in range(3000 if _THOROUGH else 800):
        raw = bytearray(rng.choice(SEEDS))
        for _ in range(rng.randint(1, 3)):
            k = rng.randrange(len(raw))
            raw[k] = rng.choice(b"<>&;#'\"=[]!?-/x \x00\xff\xc3%:")
        try:
            X.read(bytes(raw))
            outcomes["read"] += 1
        except X.XmlError:
            outcomes["refused"] += 1
    assert outcomes["read"] > 20 and outcomes["refused"] > 200, outcomes


def test_the_w3c_suite_passes_over_the_declared_subset():
    if not _SUITE:
        return
    done = subprocess.run(
        [
            sys.executable,
            os.path.join(_ROOT, "tools", "formats", "xml_conformance.py"),
            "--run",
            _SUITE,
        ],
        capture_output=True,
        timeout=1800,
    )
    out = done.stdout.decode("utf-8", "replace")
    assert done.returncode == 0 and out.rstrip().endswith("PASS"), out[-4000:]


def test_ci_fetches_the_pinned_suite_and_requires_it():
    """One pin (L14): the commit and the digest the script names are the ones CI's xml job caches
    and fetches -- read from both files, never copied. The job is the one place the suite runs."""
    script = os.path.join(_ROOT, "tools", "formats", "xml_conformance.py")
    workflow = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if not (os.path.isfile(script) and os.path.isfile(workflow)):
        return  # an installed wheel carries neither the script nor the workflow
    with open(script, encoding="utf-8") as fh:
        text = fh.read()
    pin = re.search(r'^PIN = "([0-9a-f]{40})"', text, re.M).group(1)
    assert re.search(r'^DIGEST = "[0-9a-f]{64}"', text, re.M), "the suite's digest is pinned"
    with open(workflow, encoding="utf-8") as fh:
        jobs = re.split(r"\n  (?=[a-z][a-z0-9-]*:\n)", fh.read())
    owners = [j for j in jobs if "xml_conformance.py" in j]
    assert len(owners) == 1 and owners[0].startswith("xml-conformance:"), "one job owns the suite"
    job = owners[0]
    assert pin in job, "the cache key names the pinned commit"
    for step in ("--fetch build/xml-conformance", "--run build/xml-conformance"):
        assert step in job, step
