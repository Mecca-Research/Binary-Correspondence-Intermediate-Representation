"""Offline passage retrieval. The service returns a cited excerpt or withholds it.

No document can set a grant or run a link. Only Reader.ask is reader-facing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import pairwise

from bcir.hosted.training import unicode_breaks, unicode_segment
from bcir.hosted.training.unicode_normalize import packaged
from unicode import envelope, lookup, offline_rag as rag

SCHEMA = "bcir.offline-passages.v1"
MODES = {"lexical": ("lexical",), "dense": ("dense",), "hybrid": ("lexical", "dense")}
# Keep negation and directional terms. Aliases represent search terms, never facts.
STOP = frozenset(
    (
        "a an the is are has does do did what when where which who how for of to at in on "
        "ποιο ποια ποιοσ πότε πού είναι η το ο τα στο στην στον του τησ"
    ).split()
)
ALIASES = {
    "harbour": "harbor",
    "departs": "depart",
    "leaves": "depart",
    "leave": "depart",
    "opening": "open",
    "opens": "open",
    "closes": "close",
    "closing": "close",
    "fee": "cost",
    "costs": "cost",
    "price": "cost",
    "located": "location",
    "starts": "start",
    "begins": "start",
    "begin": "start",
    "φεύγει": "αναχωρεί",
    "τιμή": "κόστος".replace("ς", "σ"),  # Final sigma is folded before lookup.
}
WORD = {"ALetter", "Numeric", "Hebrew_Letter", "Katakana"}
# Unrecognized non-ASCII words (including Han) must not silently disappear.
SEPARATORS = ".,:;?!-+*/_()[]{}<>=|#%&@^~$`'\"\\—–…‘’“”·•«»、，。！？։჻،؛؟۔׃܀܁܂߸߹।॥৽੶૰་༌།༎"
# Split the original bytes. A hard line wrap stays inside a sentence. A
# blank line or Markdown heading ends a passage even without punctuation.
# Armenian, Georgian, Hebrew, Arabic, Syriac, NKo, Devanagari and Tibetan terminators
# stay attached to the cited UTF-8 bytes, just like an ASCII full stop.
BREAK = re.compile(
    rb"(?<![^\r\n])#{1,6}[ \t]+[^\r\n]*|(?:(?<=[.!?;])|(?<=\xd6\x89)|(?<=\xe1\x83\xbb)|(?<=\xd7\x83)|(?<=\xd8[\x9b\x9f])|(?<=\xdb\x94)|(?<=\xdc[\x80-\x82])|(?<=\xdf\xb9)|(?<=\xe0\xa5[\xa4\xa5])|(?<=\xe0\xbc[\x8d\x8e]))[ \t\r\n]+|(?:\r\n|\n|\r(?!\n))[ \t]*(?=[\r\n])"
)
MAX_DOCUMENT = 1 << 20
MAX_PASSAGE = 4096


# A question mark can occur inside an Armenian word. Apply only to
# the folded search key, and only when flanked by Armenian letters.
ARMENIAN_QUESTION = re.compile(r"(?<=[\u0560-\u0588])\u055e(?=[\u0560-\u0588])")


def words(text):
    engine = unicode_segment.packaged()
    norm = packaged().engine
    text = norm.normalize("NFC", norm.casefold(norm.normalize("NFC", text)))
    text = ARMENIAN_QUESTION.sub("", text)
    for a, b in pairwise(engine.boundaries([text], kind="word")):
        word = text[a.scalar : b.scalar]
        if any(engine.lookup(ord(c)).word in WORD for c in word) or word.strip(
            SEPARATORS + packaged().whitespace
        ):
            yield word


def term(word):
    if word in ALIASES:
        return ALIASES[word]
    # Narrow English inflections. Quoted names and qualifiers must still
    # match the complete original word sequence, including endings.
    if re.fullmatch("[a-z]{5,}", word):
        if word.endswith(("shes", "ches", "xes", "zes", "sses")):
            return word[:-2]
        if word.endswith("s") and not word.endswith(("ss", "is", "us")):
            return word[:-1]
        if word.endswith("ed") and len(word) >= 6:
            return word[:-2]
    return word


def terms(tokens):
    return tuple(term(t) for t in tokens if t not in STOP)


@dataclass(frozen=True)
class Query:
    terms: tuple[str, ...]
    phrases: tuple[tuple[str, ...], ...]

    @classmethod
    def parse(cls, text, qualifier):
        # Matching doubles as verification. A bag match cannot satisfy an
        # explicitly ordered name. A qualifier is always literal.
        rag.key(text)
        pieces = text.split('"')
        if len(pieces) % 2 == 0:
            raise ValueError("unclosed quoted phrase")
        literal = pieces[1::2]
        if qualifier is not None:
            rag.key(qualifier)
            literal.append(qualifier)
        phrases = tuple(tuple(words(s)) for s in literal)
        if any(not p for p in phrases):
            raise ValueError("empty phrase")
        query = terms(words(text)) + (() if qualifier is None else terms(words(qualifier)))
        if not query:
            raise ValueError("query contains no searchable words")
        return cls(query, phrases)

    def supports(self, passage):
        if not set(self.terms).issubset(passage.terms):
            return False
        return all(
            any(passage.words[i : i + len(p)] == p for i in range(len(passage.words)))
            for p in self.phrases
        )


@dataclass(frozen=True)
class Passage:
    text: str
    citation: rag.Citation
    words: tuple[str, ...]
    terms: tuple[str, ...]

    @property
    def pair(self):
        return self.terms

    def record(self, identity):
        return {"id": identity, "text": self.text}


def _segments(raw):
    start = 0
    for match in BREAK.finditer(raw):
        yield start, raw[start : match.start()]
        if match.group().startswith(b"#"):
            yield match.start(), match.group()
        start = match.end()
    yield start, raw[start:]


def _passages(capture, revision, sha):
    raw = capture.raw
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_DOCUMENT or rag.digest(raw) != sha:
        raise ValueError("invalid document bytes or pin")
    raw.decode("utf-8")
    if re.search(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", raw):
        raise ValueError("unexpected control in text")
    for offset, block in _segments(raw):
        content = block.lstrip(b" \r\n\t")
        pos = offset + len(block) - len(content)
        excerpt = content.rstrip(b" \r\n\t")
        if len(excerpt) > MAX_PASSAGE:
            raise ValueError("oversized passage")
        text = excerpt.decode()
        tokens = tuple(words(text))
        keys = terms(tokens)
        if keys:
            citation = rag.Citation(
                capture.source, capture.object, revision, sha, pos, pos + len(excerpt)
            )
            yield Passage(text, citation, tokens, keys)


class Catalog(rag.Catalog):
    def __init__(self, passages, unicode_generation):
        super().__init__(passages, unicode_generation)
        # The source registry also pins the rendered bytes on every fetch.
        # Include segmentation and the exact token projection in snapshot identity.
        policy = [sorted(STOP), ALIASES, [(p.citation.end, p.words, p.terms) for p in self.facts]]
        self.manifest.update(
            schema=SCHEMA,
            segmentation=unicode_breaks.PINS_SHA256,
            terms=rag.digest(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()),
        )


def publish(registry, org, captures, at, unicode_generation):
    """The same source registry, snapshot admission and Q15 rail as TSV."""
    return rag._publish(
        registry, org, captures, at, unicode_generation, _passages, Catalog, MODES["hybrid"]
    )


class Reader(rag.ProtectedSearch):
    def __init__(self, published, authority):
        super().__init__(published, authority)
        if self.catalog.manifest["schema"] != SCHEMA:
            raise ValueError("expected a passage catalog")

    def _retrieve(self, query, mode, k):
        if mode not in MODES:
            raise ValueError("unsupported passage provider")
        return self._rank(query.terms, MODES[mode], k)

    def _deliver(self, query, req, raw):
        result = envelope.replay(raw, self.index, req)
        pin = rag.digest(raw)
        # Never resolve a question by score alone. An alternative outside
        # top-k counts. An inaccessible alternative cannot influence status.
        supported = {}
        for i in result.admission.rows:
            passage = self.catalog.facts[i]
            if query.supports(passage):
                supported[i] = passage
        if len({p.text for p in supported.values()}) > 1:
            lookup._current(self.index, req, result.admission.at)
            return rag.Answer(None, None, pin, "ambiguous")
        for i, _ in result.matches:
            if i in supported:
                p = supported[i]
                if result.records[i] != p.record(self.catalog.ids[i]):
                    raise ValueError("passage differs from replay")
                return self._release(p.text, p.citation, req, result, pin, "passage")
        return rag.Answer(None, None, pin, "abstain")

    def ask(self, question, *, qualifier=None, mode="hybrid", k=3):
        query = Query.parse(question, qualifier)
        req, _, raw = self._retrieve(query, mode, k)
        return self._deliver(query, req, raw)
