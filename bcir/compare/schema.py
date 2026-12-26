"""IF-8: one schema language for every comparator, and the value tape they all read and write.

A dataset's schema is written once, in the types below, and every comparator's own schema --
ASN.1 for BCIR and asn1c, `.proto`, `.fbs`, `.capnp`, XDR's `.x` -- and every driver is emitted
from it, so no two comparators can disagree about a field because two people wrote it twice.

The datasets are the four of the Rust serialization benchmark (`log`, `mesh`, `minecraft_savedata`
and `mk48`; MIT, github.com/djkoloski/rust_serialization_benchmark). Its own generator makes them:
`tools/compare/rsb_dump/main.rs` runs the benchmark's `Generate` impls with its seed and counts
and writes each value as a *tape* -- its leaves in declaration order and nothing else:

* an integer little-endian at its own width, a float its IEEE 754 bits the same way, a bool one
  octet (0 or 1), an enum variant its u32 index;
* a string or a list a u32 count, then its UTF-8 octets or its elements;
* an option one octet, 0 or 1, then the value when it is 1;
* a struct, a tuple and a fixed array their fields in order, with no count.

So each schema below mirrors a Rust struct field for field, in declaration order, and the tape
reader is its proof: a field missing, added or of another width makes it run past the tape or
stop short of its end, which `read` refuses.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

#: The scalars: little-endian struct codes, and the (low, high) range of each integer.
SCALARS = {
    "bool": ("<B", (0, 1)),
    "u8": ("<B", (0, 2**8 - 1)), "u16": ("<H", (0, 2**16 - 1)),
    "u32": ("<I", (0, 2**32 - 1)), "u64": ("<Q", (0, 2**64 - 1)),
    "i8": ("<b", (-(2**7), 2**7 - 1)), "i16": ("<h", (-(2**15), 2**15 - 1)),
    "i32": ("<i", (-(2**31), 2**31 - 1)), "i64": ("<q", (-(2**63), 2**63 - 1)),
    "f32": ("<f", None), "f64": ("<d", None),
}  # fmt: skip


class TapeError(ValueError):
    """A tape that is no value of its schema: cut short, run long, or a field out of range."""


@dataclass(frozen=True)
class Scalar:
    name: str  # a key of SCALARS


@dataclass(frozen=True)
class Text:
    """A UTF-8 string."""


@dataclass(frozen=True)
class Octets:
    """A list of u8, which every comparator here carries as its byte-string type."""


@dataclass(frozen=True)
class List:
    of: object


@dataclass(frozen=True)
class Opt:
    of: object


@dataclass(frozen=True)
class Array:
    of: object
    n: int


@dataclass(frozen=True)
class Struct:
    name: str
    fields: tuple  # ((name, type), ...)


@dataclass(frozen=True)
class Enum:
    name: str
    variants: tuple


def tup(name: str, *items) -> Struct:
    """A Rust tuple as a struct of positional fields `e0`, `e1`, ...: a tape spells the two alike,
    and every comparator's identifiers allow these names (Protocol Buffers' refuse `_0`)."""
    return Struct(name, tuple((f"e{i}", t) for i, t in enumerate(items)))


U8, U16, U32, U64 = Scalar("u8"), Scalar("u16"), Scalar("u32"), Scalar("u64")
I8, I16, I32, I64 = Scalar("i8"), Scalar("i16"), Scalar("i32"), Scalar("i64")
F32, F64, BOOL, STR = Scalar("f32"), Scalar("f64"), Scalar("bool"), Text()


def _log() -> Struct:
    address = Struct("Address", (("x0", U8), ("x1", U8), ("x2", U8), ("x3", U8)))
    log = Struct(
        "Log",
        (("address", address), ("identity", STR), ("userid", STR), ("date", STR),
         ("request", STR), ("code", U16), ("size", U64)),
    )  # fmt: skip
    return Struct("Logs", (("logs", List(log)),))


def _mesh() -> Struct:
    vector = Struct("Vector3", (("x", F32), ("y", F32), ("z", F32)))
    triangle = Struct(
        "Triangle", (("v0", vector), ("v1", vector), ("v2", vector), ("normal", vector))
    )
    return Struct("Mesh", (("triangles", List(triangle)),))


def _minecraft() -> Struct:
    game = Enum("GameType", ("Survival", "Creative", "Adventure", "Spectator"))
    item = Struct("Item", (("count", I8), ("slot", U8), ("id", STR)))
    abilities = Struct(
        "Abilities",
        (("walk_speed", F32), ("fly_speed", F32), ("may_fly", BOOL), ("flying", BOOL),
         ("invulnerable", BOOL), ("may_build", BOOL), ("instabuild", BOOL)),
    )  # fmt: skip
    pos = tup("Pos", F64, F64, F64)
    uuid = Array(U32, 4)
    entity = Struct(
        "Entity",
        (("id", STR), ("pos", pos), ("motion", tup("Motion", F64, F64, F64)),
         ("rotation", tup("Rotation", F32, F32)), ("fall_distance", F32), ("fire", U16),
         ("air", U16), ("on_ground", BOOL), ("no_gravity", BOOL), ("invulnerable", BOOL),
         ("portal_cooldown", I32), ("uuid", uuid), ("custom_name", Opt(STR)),
         ("custom_name_visible", BOOL), ("silent", BOOL), ("glowing", BOOL)),
    )  # fmt: skip
    book = Struct(
        "RecipeBook",
        (("recipes", List(STR)), ("to_be_displayed", List(STR)),
         *((name, BOOL) for name in (
             "is_filtering_craftable", "is_gui_open", "is_furnace_filtering_craftable",
             "is_furnace_gui_open", "is_blasting_furnace_filtering_craftable",
             "is_blasting_furnace_gui_open", "is_smoker_filtering_craftable", "is_smoker_gui_open",
         ))),
    )  # fmt: skip
    player = Struct(
        "Player",
        (("game_type", game), ("previous_game_type", game), ("score", I64), ("dimension", STR),
         ("selected_item_slot", U32), ("selected_item", item), ("spawn_dimension", Opt(STR)),
         ("spawn_x", I64), ("spawn_y", I64), ("spawn_z", I64), ("spawn_forced", Opt(BOOL)),
         ("sleep_timer", U16), ("food_exhaustion_level", F32), ("food_saturation_level", F32),
         ("food_tick_timer", U32), ("xp_level", U32), ("xp_p", F32), ("xp_total", I32),
         ("xp_seed", I32), ("inventory", List(item)), ("ender_items", List(item)),
         ("abilities", abilities), ("entered_nether_position", Opt(tup("Position", F64, F64, F64))),
         ("root_vehicle", Opt(tup("Vehicle", uuid, entity))), ("shoulder_entity_left", Opt(entity)),
         ("shoulder_entity_right", Opt(entity)), ("seen_credits", BOOL), ("recipe_book", book)),
    )  # fmt: skip
    return Struct("Players", (("players", List(player)),))


def _mk48() -> Struct:
    kind = Enum(
        "EntityType",
        ("ArleighBurke", "Bismarck", "Clemenceau", "Fletcher", "G5", "Iowa", "Kolkata", "Osa",
         "Yasen", "Zubr"),
    )  # fmt: skip
    transform = Struct(
        "Transform",
        (("altitude", I8), ("angle", U16), ("position", tup("Position", F32, F32)),
         ("velocity", I16)),
    )  # fmt: skip
    guidance = Struct("Guidance", (("angle", U16), ("submerge", BOOL), ("velocity", I16)))
    contact = Struct(
        "Contact",
        (("damage", U8), ("entity_id", U32), ("entity_type", Opt(kind)), ("guidance", guidance),
         ("player_id", Opt(U16)), ("reloads", List(BOOL)), ("transform", transform),
         ("turret_angles", List(U16))),
    )  # fmt: skip
    terrain = Struct("TerrainUpdate", (("chunk_id", tup("ChunkId", I8, I8)), ("data", Octets())))
    update = Struct(
        "Update",
        (("contacts", List(contact)), ("score", U32), ("world_radius", F32),
         ("terrain_updates", List(terrain))),
    )  # fmt: skip
    return Struct("Updates", (("updates", List(update)),))


#: The four datasets, by the benchmark's names: each root schema.
DATASETS = {
    "log": _log(),
    "mesh": _mesh(),
    "minecraft_savedata": _minecraft(),
    "mk48": _mk48(),
}


#: IF-9's selected-field access (§4.2): for each benchmark dataset, the root's list and the path,
#: inside each of its elements, to the one scalar a reader wants -- a log's size, a triangle's
#: normal's z, a player's score, an update's score.
SELECT = {
    "log": ("logs", "size"),
    "mesh": ("triangles", "normal", "z"),
    "minecraft_savedata": ("players", "score"),
    "mk48": ("updates", "score"),
}


def selected(name: str) -> tuple:
    """`SELECT[name]` resolved against the schema: the list field, the path inside an element, and
    the scalar at its end -- refused where a step names no field, crosses an option or ends
    anywhere but at a scalar, so no driver's walk can differ from it."""
    top = DATASETS[name]
    head, *path = SELECT[name]
    t = dict(top.fields)[head]
    if not isinstance(t, List) or not isinstance(t.of, Struct):
        raise TypeError(f"{name}.{head} is no list of structs")
    t = t.of
    for step in path:
        if not isinstance(t, Struct) or step not in dict(t.fields):
            raise TypeError(f"{name}: no field {step!r} on the selected path")
        t = dict(t.fields)[step]
    if not isinstance(t, Scalar):
        raise TypeError(f"{name}: the selected path ends at {t!r}, not a scalar")
    return head, tuple(path), t


def select_fold(name: str, value) -> str:
    """The fold of the selected field of every element of `value`, as `driver.h`'s `select` mode
    reaches it: the element count, then each element's field."""
    head, path, scalar = selected(name)
    items = value[head]
    h = _mix(FOLD_INIT, len(items))
    for item in items:
        for step in path:
            item = item[step]
        h = _fold(h, scalar, item)
    return f"{h:016x}"


def root(name: str):
    """Dataset `name`'s root schema: one of the benchmark's four, or a JSON corpus's under its
    contract (`bcir.compare.jsondocs`, IF-10's H2), whose tapes the harness builds from the corpus."""
    if name in DATASETS:
        return DATASETS[name]
    from . import jsondocs

    if name in jsondocs.DATASETS:
        return jsondocs.DATASETS[name]
    raise KeyError(f"no dataset {name!r}")


def structs(root) -> list[Struct]:
    """Every struct and enum `root` reaches, each once, leaves before the types that hold them."""
    out: list = []
    seen: set = set()

    def walk(t) -> None:
        if isinstance(t, (List, Opt, Array)):
            walk(t.of)
        elif isinstance(t, Struct):
            for _name, f in t.fields:
                walk(f)
            if t.name not in seen:
                seen.add(t.name)
                out.append(t)
        elif isinstance(t, Enum) and t.name not in seen:
            seen.add(t.name)
            out.append(t)

    walk(root)
    return out


# --- the tape -------------------------------------------------------------------------------------


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def take(self, n: int) -> bytes:
        if n > len(self.data) - self.pos:
            raise TapeError(f"the tape ends inside a value at octet {self.pos}")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def unpack(self, code: str):
        size = struct.calcsize(code)
        if size > len(self.data) - self.pos:
            raise TapeError(f"the tape ends inside a value at octet {self.pos}")
        (value,) = struct.unpack_from(code, self.data, self.pos)
        self.pos += size
        return value


def _read(r: _Reader, t):
    if isinstance(t, Scalar):
        value = r.unpack(SCALARS[t.name][0])
        if t.name == "bool":
            if value > 1:
                raise TapeError(f"a bool of {value} at octet {r.pos - 1}")
            return bool(value)
        return value
    if isinstance(t, Text):
        raw = r.take(r.unpack("<I"))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TapeError(f"a string that is not UTF-8 before octet {r.pos}") from exc
    if isinstance(t, Octets):
        return r.take(r.unpack("<I"))
    if isinstance(t, List):
        return [_read(r, t.of) for _ in range(r.unpack("<I"))]
    if isinstance(t, Opt):
        flag = r.unpack("<B")
        if flag > 1:
            raise TapeError(f"an option flag of {flag} at octet {r.pos - 1}")
        return _read(r, t.of) if flag else None
    if isinstance(t, Array):
        return [_read(r, t.of) for _ in range(t.n)]
    if isinstance(t, Struct):
        return {name: _read(r, f) for name, f in t.fields}
    if isinstance(t, Enum):
        index = r.unpack("<I")
        if index >= len(t.variants):
            raise TapeError(f"{t.name} has no variant {index}")
        return index
    raise TypeError(f"no tape for {t!r}")


def read(root, data: bytes):
    """The value `data` spells as a tape of `root`, every octet of it; `TapeError` otherwise."""
    r = _Reader(bytes(data))
    value = _read(r, root)
    if r.pos != len(r.data):
        raise TapeError(f"{len(r.data) - r.pos} octets past the value's end")
    return value


def _write(out: list, t, value) -> None:
    if isinstance(t, Scalar):
        code, bounds = SCALARS[t.name]
        if t.name == "bool":
            if not isinstance(value, bool):
                raise TapeError(f"a bool is True or False, not {value!r}")
            value = int(value)
        elif bounds is not None:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TapeError(f"a {t.name} is an int, not {value!r}")
            if not bounds[0] <= value <= bounds[1]:
                raise TapeError(f"{value} is no {t.name}")
        elif not isinstance(value, float):
            raise TapeError(f"a {t.name} is a float, not {value!r}")
        elif (
            t.name == "f32"
            and math.isfinite(value)
            and struct.unpack("<f", struct.pack("<f", value))[0] != value
        ):
            raise TapeError(f"{value!r} is no binary32 value")
        out.append(struct.pack(code, value))
    elif isinstance(t, Text):
        raw = value.encode("utf-8")
        out.append(struct.pack("<I", len(raw)) + raw)
    elif isinstance(t, Octets):
        out.append(struct.pack("<I", len(value)) + bytes(value))
    elif isinstance(t, List):
        out.append(struct.pack("<I", len(value)))
        for item in value:
            _write(out, t.of, item)
    elif isinstance(t, Opt):
        out.append(b"\x00" if value is None else b"\x01")
        if value is not None:
            _write(out, t.of, value)
    elif isinstance(t, Array):
        if len(value) != t.n:
            raise TapeError(f"an array of {t.n} holds {len(value)}")
        for item in value:
            _write(out, t.of, item)
    elif isinstance(t, Struct):
        for name, f in t.fields:
            _write(out, f, value[name])
    elif isinstance(t, Enum):
        if not isinstance(value, int) or not 0 <= value < len(t.variants):
            raise TapeError(f"{t.name} has no variant {value!r}")
        out.append(struct.pack("<I", value))
    else:
        raise TypeError(f"no tape for {t!r}")


def write(root, value) -> bytes:
    """`value` as a tape of `root`: `read`'s inverse, refusing what is no value of the schema."""
    out: list = []
    _write(out, root, value)
    return b"".join(out)


# --- the fold: what every driver's consumption must reach ----------------------------------------

FOLD_INIT = 0xCBF29CE484222325
_PRIME = 0x100000001B3
_MASK = (1 << 64) - 1


def _mix(h: int, v: int) -> int:
    return ((h ^ (v & _MASK)) * _PRIME) & _MASK


def _fold_bytes(h: int, raw: bytes) -> int:
    h = _mix(h, len(raw))
    for i in range(0, len(raw), 8):
        h = _mix(h, int.from_bytes(raw[i : i + 8], "little"))
    return h


def _fold(h: int, t, value) -> int:
    if isinstance(t, Scalar):
        if t.name == "f32":
            return _mix(h, struct.unpack("<I", struct.pack("<f", value))[0])
        if t.name == "f64":
            return _mix(h, struct.unpack("<Q", struct.pack("<d", value))[0])
        return _mix(h, int(value))  # a signed integer sign-extended: two's complement mod 2^64
    if isinstance(t, Text):
        return _fold_bytes(h, value.encode("utf-8"))
    if isinstance(t, Octets):
        return _fold_bytes(h, bytes(value))
    if isinstance(t, List):
        h = _mix(h, len(value))
        for item in value:
            h = _fold(h, t.of, item)
        return h
    if isinstance(t, Opt):
        if value is None:
            return _mix(h, 0)
        return _fold(_mix(h, 1), t.of, value)
    if isinstance(t, Array):
        for item in value:
            h = _fold(h, t.of, item)
        return h
    if isinstance(t, Struct):
        for name, f in t.fields:
            h = _fold(h, f, value[name])
        return h
    if isinstance(t, Enum):
        return _mix(h, value)
    raise TypeError(f"no fold for {t!r}")


def fold(root, value) -> str:
    """The 64-bit fold of every field of `value`, in the tape's order, as 16 hex digits: a list's
    count and an option's presence (0 or 1) before what they hold, a string's octet count before
    its octets taken eight at a time little-endian, a float by its bits, a signed integer two's
    complement -- exactly what `tools/compare/driver.h`'s `dr_fold*` compute, so a driver that
    decoded other values, or skipped a field, reaches another fold."""
    return f"{_fold(FOLD_INIT, root, value):016x}"
