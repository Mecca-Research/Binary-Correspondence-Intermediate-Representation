"""IF-10 H2 and IF-9's JSON workload: three public JSON corpora under a schema, as harness datasets.

H2 asks whether JSON data *with a schema* compiles to an encoding smaller than Protocol Buffers,
JSON text with zstd and CBOR. Each corpus here gets a contract -- a BCIR JSON contract, §5's third
option -- that states what its documents are: which members an object has, which may be absent and
which null, each value's type at the width its source documents, and which strings come from a
closed set. Nothing in a contract is read off the corpus's values: a range, a size or an
enumeration inferred from the data is H3's question, behind extension markers.

A contract compiles to the comparator harness's neutral schema language (`bcir.compare.schema`), so
every comparator's own schema and driver is emitted from it as for the benchmark's datasets
(`tools/compare/compare.py`), and the corpus becomes a value tape (`tape`). The mapping is held to
carry the whole document: `document(tape)` gives back the JSON value the corpus parses to, and a
member the contract does not name, a missing one, a null where none is allowed or a value of
another type is refused, never dropped.

The neutral language is the benchmark's, so a contract keeps inside the shapes every comparator
there takes: a JSON object is a struct; a JSON array a list, or a struct (`Tuple`) where its length
and the meaning of each place are fixed, as a GeoJSON position or a pair of text offsets is; a
JSON object with arbitrary keys a list of key and value; and an array that may be absent, or that
sits directly in another array, a struct of one list (`Wrap`), since no comparator here nests a
list in an option or a list in a list alike.

The corpora are simdjson-data's (`DATA`, `CORPORA`; IF-10's H1 reads the same three). That
repository carries no license for them, so they are fetched by commit, held to their SHA-256 and
never vendored; their tapes are built from them in the work tree.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from . import schema as s

#: simdjson-data at a pinned commit, and each corpus's octets.
DATA = {
    "repo": "https://github.com/simdjson/simdjson-data",
    "commit": "4197c425e857f0ec38e89822fdd0bd9ea21f4daf",
}
CORPORA = {
    "twitter": (631515, "30721e496a8d73cfc50658923c34eb2c0fbe15ee6835005e43ee624d8dedf200"),
    "citm_catalog": (1727204, "a73e7a883f6ea8de113dff59702975e60119b4b58d451d518a929f31c92e2059"),
    "canada": (2251051, "f83b3b354030d5dd58740c68ac4fecef64cb730a0d12a90362a7f23077f50d78"),
}


class ContractError(ValueError):
    """A document that is no value of its contract: a member it does not name, a missing one, a
    null where none is allowed, a value of another type or out of its type's range."""


# --- the contract language ---------------------------------------------------------------------


@dataclass(frozen=True)
class Member:
    """An object's member: its JSON `key`, its name in the neutral schema (`name`: the key in
    snake case, which every comparator's identifiers take -- Protocol Buffers' C++ lowercases an
    accessor -- or another where the key is a keyword some comparator's language reserves), its
    type, and whether it may be absent or null (one or the other: either is an option in the
    neutral schema)."""

    name: str
    key: str
    type: object
    absent: bool = False
    null: bool = False


@dataclass(frozen=True)
class Obj:
    """A JSON object of exactly these members."""

    name: str
    members: tuple


@dataclass(frozen=True)
class Map:
    """A JSON object whose keys are data: a list of key and value, in the document's order."""

    name: str
    of: object


@dataclass(frozen=True)
class Tuple:
    """A JSON array of fixed length whose places mean different things: a struct of them."""

    name: str
    places: tuple  # ((name, type), ...)


@dataclass(frozen=True)
class Wrap:
    """A JSON array held as a struct of one list (`field`), where the neutral language takes no
    bare list: inside an option, or as another list's element."""

    name: str
    field: str
    of: object  # a List


@dataclass(frozen=True)
class Const:
    """A JSON string from a closed set the source documents: an enumeration, whose variants are
    the strings in camel case (`variant`), since Cap'n Proto refuses an underscore in one."""

    name: str
    values: tuple


def snake(key: str) -> str:
    """A JSON key as a neutral field name: `topicSubTopics` is `topic_sub_topics`."""
    out = "".join("_" + c.lower() if c.isupper() else c for c in key).lstrip("_")
    if not out.isidentifier() or not out.isascii():
        raise ValueError(f"{key!r} makes no identifier")
    return out


def variant(value: str) -> str:
    """A string of a closed set as an enumeration's variant: `animated_gif` is `AnimatedGif`."""
    out = "".join(p[:1].upper() + p[1:] for p in value.replace("-", "_").split("_"))
    if not out.isidentifier() or not out.isascii():
        raise ValueError(f"{value!r} makes no variant")
    return out


def member(key: str, t, *, absent: bool = False, null: bool = False, name: str = "") -> Member:
    if absent and null:
        raise ValueError(f"{key}: absent or null, not both (one option in the neutral schema)")
    return Member(name or snake(key), key, t, absent, null)


def neutral(t, made: dict | None = None):
    """The contract type `t` in the neutral schema language, each named type made once."""
    made = {} if made is None else made
    if isinstance(t, (s.Scalar, s.Text)):
        return t
    if isinstance(t, s.List):
        return s.List(neutral(t.of, made))
    if isinstance(t, (Obj, Map, Tuple, Wrap, Const)):
        if t.name in made:
            if made[t.name][0] != t:
                raise ValueError(f"two contract types are named {t.name}")
            return made[t.name][1]
        if isinstance(t, Const):
            names = tuple(variant(v) for v in t.values)
            if len(set(names)) != len(names):
                raise ValueError(f"{t.name}: two strings make one variant")
            out = s.Enum(t.name, names)
        elif isinstance(t, Obj):
            fields = []
            if len({m.name for m in t.members}) != len(t.members):
                raise ValueError(f"{t.name}: two members make one field name")
            for m in t.members:
                ft = neutral(m.type, made)
                fields.append((m.name, s.Opt(ft) if (m.absent or m.null) else ft))
            out = s.Struct(t.name, tuple(fields))
        elif isinstance(t, Map):
            out = s.Struct(t.name, (("key", s.STR), ("value", neutral(t.of, made))))
            out = s.List(out)
        elif isinstance(t, Tuple):
            out = s.Struct(t.name, tuple((n, neutral(p, made)) for n, p in t.places))
        else:
            if not isinstance(t.of, s.List):
                raise ValueError(f"{t.name} wraps no list")
            out = s.Struct(t.name, ((t.field, neutral(t.of, made)),))
        made[t.name] = (t, out)
        return out
    raise TypeError(f"no neutral type for {t!r}")


# --- a document as a value, and back -----------------------------------------------------------


def _kind(j) -> str:
    return type(j).__name__


def value(t, j, at: str = "$"):
    """The JSON value `j` (as `json.loads` gives it) as a value of `neutral(t)`, refused unless it
    is one: the document's every member lands somewhere, or nothing does."""
    if isinstance(t, s.Scalar):
        if t.name == "bool":
            if not isinstance(j, bool):
                raise ContractError(f"{at}: a boolean, not {_kind(j)}")
            return j
        if t.name in ("f32", "f64"):
            if isinstance(j, bool) or not isinstance(j, (int, float)):
                raise ContractError(f"{at}: a number, not {_kind(j)}")
            x = float(j)
            if isinstance(j, int) and x != j:
                raise ContractError(f"{at}: {j} is no binary64 value")
            return x
        if isinstance(j, bool) or not isinstance(j, int):
            raise ContractError(f"{at}: an integer, not {_kind(j)}")
        low, high = s.SCALARS[t.name][1]
        if not low <= j <= high:
            raise ContractError(f"{at}: {j} is no {t.name}")
        return j
    if isinstance(t, s.Text):
        if not isinstance(j, str):
            raise ContractError(f"{at}: a string, not {_kind(j)}")
        return j
    if isinstance(t, Const):
        if not isinstance(j, str) or j not in t.values:
            raise ContractError(f"{at}: {j!r} is none of {t.name}'s {t.values}")
        return t.values.index(j)
    if isinstance(t, (s.List, Wrap)):
        of = t.of if isinstance(t, s.List) else t.of.of
        if not isinstance(j, list):
            raise ContractError(f"{at}: an array, not {_kind(j)}")
        items = [value(of, x, f"{at}[{i}]") for i, x in enumerate(j)]
        return items if isinstance(t, s.List) else {t.field: items}
    if isinstance(t, Tuple):
        if not isinstance(j, list) or len(j) != len(t.places):
            raise ContractError(f"{at}: an array of {len(t.places)}, not {j!r}"[:200])
        return {n: value(p, x, f"{at}[{i}]") for i, ((n, p), x) in enumerate(zip(t.places, j))}
    if isinstance(t, Map):
        if not isinstance(j, dict):
            raise ContractError(f"{at}: an object, not {_kind(j)}")
        return [{"key": k, "value": value(t.of, x, f"{at}.{k}")} for k, x in j.items()]
    if isinstance(t, Obj):
        if not isinstance(j, dict):
            raise ContractError(f"{at}: an object, not {_kind(j)}")
        named = {m.key for m in t.members}
        stray = [k for k in j if k not in named]
        if stray:
            raise ContractError(f"{at}: {t.name} names no member {stray[0]!r}")
        out = {}
        for m in t.members:
            where = f"{at}.{m.key}"
            if m.key not in j:
                if not m.absent:
                    raise ContractError(f"{where}: a member {t.name} requires is missing")
                out[m.name] = None
            elif j[m.key] is None:
                if not m.null:
                    raise ContractError(f"{where}: null where {t.name} allows none")
                out[m.name] = None
            elif m.absent and m.null:  # pragma: no cover - `member` refuses the pair
                raise ContractError(f"{where}: absent or null, not both")
            else:
                out[m.name] = value(m.type, j[m.key], where)
        return out
    raise TypeError(f"no value for {t!r}")


def document(t, v):
    """`value`'s inverse: the JSON value a value of `neutral(t)` stands for."""
    if isinstance(t, (s.Scalar, s.Text)):
        return v
    if isinstance(t, Const):
        return t.values[v]
    if isinstance(t, s.List):
        return [document(t.of, x) for x in v]
    if isinstance(t, Wrap):
        return [document(t.of.of, x) for x in v[t.field]]
    if isinstance(t, Tuple):
        return [document(p, v[n]) for n, p in t.places]
    if isinstance(t, Map):
        return {e["key"]: document(t.of, e["value"]) for e in v}
    if isinstance(t, Obj):
        out = {}
        for m in t.members:
            x = v[m.name]
            if x is None and m.absent:
                continue
            out[m.key] = None if x is None else document(m.type, x)
        return out
    raise TypeError(f"no document for {t!r}")


def _pairs(pairs):
    seen = set()
    for key, _v in pairs:
        if key in seen:
            raise ContractError(f"duplicate key {key!r}: no single JSON value (RFC 8259 4)")
        seen.add(key)
    return dict(pairs)


def parse(text: bytes):
    """A corpus's JSON value, its integers exact (a contract's type decides their width), and a
    duplicate key refused."""
    return json.loads(text.decode("utf-8"), object_pairs_hook=_pairs)


def tape(name: str, text: bytes) -> bytes:
    """Corpus `name`'s value tape, held to carry the whole document: read back and turned into a
    document again, it is the JSON value `text` parses to."""
    contract = CONTRACTS[name]
    root = DATASETS[name]
    doc = parse(text)
    data = s.write(root, value(contract, doc))
    if document(contract, s.read(root, data)) != doc:
        raise ContractError(f"{name}: the tape does not carry the document back")
    return data


# --- H3: constraints inferred from one half, held to the other ----------------------------------


def halves(t, j):
    """A document of contract `t` split in two, each a document of `t`: an array's or a keyed
    object's elements alternate between the halves (even to the first, odd to the second), except
    that a single element is itself split, so a one-feature collection still parts its rings; every
    other member goes to both. H3 infers from the first half and is held to the second."""
    if isinstance(t, (s.List, Wrap, Map)):
        of = t.of.of if isinstance(t, Wrap) else t.of
        items = list(j.items()) if isinstance(t, Map) else list(j)
        if len(items) == 1:
            k, x = items[0] if isinstance(t, Map) else (None, items[0])
            a, b = halves(of, x)
            one, two = [(k, a)], [(k, b)]
        else:
            one, two = items[0::2], items[1::2]
        if isinstance(t, Map):
            return dict(one), dict(two)
        if len(items) == 1:
            return [one[0][1]], [two[0][1]]
        return one, two
    if isinstance(t, Obj):
        one, two = {}, {}
        for m in t.members:
            if m.key not in j:
                continue
            x = j[m.key]
            one[m.key], two[m.key] = (None, None) if x is None else halves(m.type, x)
        return one, two
    return j, j


def _walk(t, v, key: tuple, seen: dict) -> None:
    """Every integer and list size `v` holds, by the refinement key `idl.asn1` names it with."""
    if v is None:
        return
    if isinstance(t, s.Opt):
        _walk(t.of, v, key, seen)
    elif isinstance(t, s.Scalar) and t.name not in ("bool", "f32", "f64"):
        seen.setdefault(key, []).append(v)
    elif isinstance(t, s.List):
        seen.setdefault(key + ("size",), []).append(len(v))
        for x in v:
            _walk(t.of, x, key + ("item",) if not isinstance(t.of, s.Struct) else (), seen)
    elif isinstance(t, s.Struct):
        for name, f in t.fields:
            _walk(f, v[name], (t.name, name), seen)


def infer(root, v) -> dict:
    """The constraints H3 proposes from value `v` of `root`: each integer field's range and each
    list's size and, for a list of integers, its elements' range, as seen in `v`. Only a proposal:
    each goes behind an extension marker (`idl.asn1`'s `refine`), so the encoder is the checker."""
    seen: dict = {}
    _walk(root, v, (), seen)
    return {k: (min(xs), max(xs)) for k, xs in seen.items() if k}


def outside(root, v, refine: dict) -> int:
    """How many integers and list sizes in `v` fall outside what `refine` proposes: each is a
    value the extension marker carries."""
    seen: dict = {}
    _walk(root, v, (), seen)
    return sum(
        1
        for k, xs in seen.items()
        if k in refine
        for x in xs
        if not refine[k][0] <= x <= refine[k][1]
    )


# --- the contracts -----------------------------------------------------------------------------

I32, I64, F64, BOOL, STR = s.I32, s.I64, s.F64, s.BOOL, s.STR
m = member

# Twitter's v1.1 search response: the Tweet, User and Entities objects as Twitter's API reference
# documents them -- ids Int64, counts and offsets Int, the nullable members nullable, the members
# that only surface sometimes absent, and the closed sets of strings it lists as enumerations.
_INDICES = Tuple("Indices", (("start", I32), ("stop", I32)))
_HASHTAG = Obj("Hashtag", (m("text", STR), m("indices", _INDICES)))
_SYMBOL = Obj("Symbol", (m("text", STR), m("indices", _INDICES)))
_URL = Obj(
    "Url",
    (m("url", STR), m("expanded_url", STR), m("display_url", STR), m("indices", _INDICES)),
)
_MENTION = Obj(
    "UserMention",
    (m("screen_name", STR), m("name", STR), m("id", I64), m("id_str", STR),
     m("indices", _INDICES)),
)  # fmt: skip
_SIZE = Obj("Size", (m("w", I32), m("h", I32), m("resize", Const("Resize", ("fit", "crop")))))
_SIZES = Obj("Sizes", (m("thumb", _SIZE), m("small", _SIZE), m("medium", _SIZE), m("large", _SIZE)))
_MEDIA = Obj(
    "Media",
    (m("id", I64), m("id_str", STR), m("indices", _INDICES), m("media_url", STR),
     m("media_url_https", STR), m("url", STR), m("display_url", STR), m("expanded_url", STR),
     m("type", Const("MediaType", ("photo", "video", "animated_gif"))), m("sizes", _SIZES),
     m("source_status_id", I64, absent=True), m("source_status_id_str", STR, absent=True)),
)  # fmt: skip
_ENTITIES = Obj(
    "Entities",
    (m("hashtags", s.List(_HASHTAG)), m("symbols", s.List(_SYMBOL)), m("urls", s.List(_URL)),
     m("user_mentions", s.List(_MENTION)),
     m("media", Wrap("MediaList", "items", s.List(_MEDIA)), absent=True)),
)  # fmt: skip
_URLS = Obj("Urls", (m("urls", s.List(_URL)),))
_USER = Obj(
    "User",
    (m("id", I64), m("id_str", STR), m("name", STR), m("screen_name", STR), m("location", STR),
     m("description", STR), m("url", STR, null=True),
     m("entities", Obj("UserEntities", (m("description", _URLS), m("url", _URLS, absent=True)))),
     m("protected", BOOL, name="is_protected"), m("followers_count", I32),
     m("friends_count", I32), m("listed_count", I32), m("created_at", STR),
     m("favourites_count", I32), m("utc_offset", I32, null=True), m("time_zone", STR, null=True),
     m("geo_enabled", BOOL), m("verified", BOOL), m("statuses_count", I32), m("lang", STR),
     m("contributors_enabled", BOOL), m("is_translator", BOOL),
     m("is_translation_enabled", BOOL), m("profile_background_color", STR),
     m("profile_background_image_url", STR), m("profile_background_image_url_https", STR),
     m("profile_background_tile", BOOL), m("profile_image_url", STR),
     m("profile_image_url_https", STR), m("profile_banner_url", STR, absent=True),
     m("profile_link_color", STR), m("profile_sidebar_border_color", STR),
     m("profile_sidebar_fill_color", STR), m("profile_text_color", STR),
     m("profile_use_background_image", BOOL), m("default_profile", BOOL),
     m("default_profile_image", BOOL), m("following", BOOL, null=True),
     m("follow_request_sent", BOOL, null=True), m("notifications", BOOL, null=True)),
)  # fmt: skip
_PAIR = Tuple("Pair", (("first", F64), ("second", F64)))
_POINT = Obj("Point", (m("type", Const("PointType", ("Point",))), m("coordinates", _PAIR)))
_PLACE = Obj(
    "Place",
    (m("id", STR), m("url", STR), m("place_type", STR), m("name", STR), m("full_name", STR),
     m("country_code", STR), m("country", STR),
     m("bounding_box", Obj("BoundingBox", (
         m("type", Const("BoxType", ("Polygon",))),
         m("coordinates", s.List(Wrap("BoxRing", "points", s.List(_PAIR))))))),
     m("attributes", Map("Attribute", STR))),
)  # fmt: skip
_CONTRIBUTOR = Obj("Contributor", (m("id", I64), m("id_str", STR), m("screen_name", STR)))
_METADATA = Obj(
    "Metadata",
    (m("result_type", Const("ResultType", ("recent", "popular", "mixed"))),
     m("iso_language_code", STR)),
)  # fmt: skip


def _status(name: str, retweet) -> Obj:
    """A Tweet; at the top level it may hold the Tweet it retweets, which holds none."""
    tail = (m("retweeted_status", retweet, absent=True),) if retweet is not None else ()
    return Obj(
        name,
        (m("metadata", _METADATA), m("created_at", STR), m("id", I64), m("id_str", STR),
         m("text", STR), m("source", STR), m("truncated", BOOL),
         m("in_reply_to_status_id", I64, null=True), m("in_reply_to_status_id_str", STR, null=True),
         m("in_reply_to_user_id", I64, null=True), m("in_reply_to_user_id_str", STR, null=True),
         m("in_reply_to_screen_name", STR, null=True), m("user", _USER),
         m("geo", _POINT, null=True), m("coordinates", _POINT, null=True),
         m("place", _PLACE, null=True),
         m("contributors", Wrap("Contributors", "items", s.List(_CONTRIBUTOR)), null=True),
         m("retweet_count", I32), m("favorite_count", I32), m("entities", _ENTITIES),
         m("favorited", BOOL), m("retweeted", BOOL), m("possibly_sensitive", BOOL, absent=True),
         m("lang", STR), *tail),
    )  # fmt: skip


TWITTER = Obj(
    "Search",
    (m("statuses", s.List(_status("Status", _status("RetweetedStatus", None)))),
     m("search_metadata", Obj("SearchMetadata", (
         m("completed_in", F64), m("max_id", I64), m("max_id_str", STR), m("next_results", STR),
         m("query", STR), m("refresh_url", STR), m("count", I32), m("since_id", I64),
         m("since_id_str", STR))))),
)  # fmt: skip

# A ticketing catalog: the names of areas, categories and venues by id, events by id, and
# performances with their prices and seat categories. No reference documents it, so a number is
# the integer JSON Schema's `integer` names (int64), a name a string, and the members it always
# writes as null nullable strings.
_NAMES = Map("NameEntry", STR)
_EVENT = Obj(
    "Event",
    (m("description", STR, null=True), m("id", I64), m("logo", STR, null=True), m("name", STR),
     m("subTopicIds", s.List(I64)), m("subjectCode", STR, null=True),
     m("subtitle", STR, null=True), m("topicIds", s.List(I64))),
)  # fmt: skip
_PERFORMANCE = Obj(
    "Performance",
    (m("eventId", I64), m("id", I64), m("logo", STR, null=True), m("name", STR, null=True),
     m("prices", s.List(Obj("Price", (
         m("amount", I64), m("audienceSubCategoryId", I64), m("seatCategoryId", I64))))),
     m("seatCategories", s.List(Obj("SeatCategory", (
         m("areas", s.List(Obj("Area", (m("areaId", I64), m("blockIds", s.List(I64)))))),
         m("seatCategoryId", I64))))),
     m("seatMapImage", STR, null=True), m("start", I64), m("venueCode", STR)),
)  # fmt: skip
CITM = Obj(
    "Catalog",
    (m("areaNames", _NAMES), m("audienceSubCategoryNames", _NAMES), m("blockNames", _NAMES),
     m("events", Map("EventEntry", _EVENT)), m("performances", s.List(_PERFORMANCE)),
     m("seatCategoryNames", _NAMES), m("subTopicNames", _NAMES), m("subjectNames", _NAMES),
     m("topicNames", _NAMES), m("topicSubTopics", Map("IdsEntry", s.List(I64))),
     m("venueNames", _NAMES)),
)  # fmt: skip

# GeoJSON (RFC 7946): a FeatureCollection of Features whose geometry is a Polygon, each position a
# longitude and a latitude (3.1.1) -- the shape of this boundary file; `type` is each object's one
# constant, and a Feature's geometry and properties may be null (3.2).
_POSITION = Tuple("Position", (("lon", F64), ("lat", F64)))
_POLYGON = Obj(
    "Polygon",
    (m("type", Const("PolygonType", ("Polygon",))),
     m("coordinates", s.List(Wrap("Ring", "points", s.List(_POSITION))))),
)  # fmt: skip
CANADA = Obj(
    "FeatureCollection",
    (m("type", Const("CollectionType", ("FeatureCollection",))),
     m("features", s.List(Obj("Feature", (
         m("type", Const("FeatureType", ("Feature",))),
         m("properties", Obj("Properties", (m("name", STR),)), null=True),
         m("geometry", _POLYGON, null=True)))))),
)  # fmt: skip

#: Each corpus's contract, and its neutral schema (the harness's dataset).
CONTRACTS = {"twitter": TWITTER, "citm_catalog": CITM, "canada": CANADA}
DATASETS = {name: neutral(c) for name, c in CONTRACTS.items()}
