"""IF-8: each comparator's schema, emitted from the one in `schema`.

Every comparator reads its own schema language, and each is written here from the neutral schema
with the same mapping of a field's type, so no comparator carries a field another lacks:

* ASN.1 (BCIR's generated codecs, asn1c): an integer its Rust type's exact range, a float a REAL
  whose constraint is zero or IEEE 754 binary32's or binary64's numbers (X.696 12.2, 12.3; a list
  of components alone leaves zero out, X.680 21.5 NOTE 2), an option an OPTIONAL component, a list of u8 an OCTET STRING, a list a SEQUENCE OF, an enum an
  ENUMERATED numbered as the tape numbers it.
* Protocol Buffers (proto3): unsigned integers `uint32`/`uint64`, signed ones `sint32`/`sint64`
  (zigzag: the format's own choice for values that may be negative), an option `optional` or a
  message's presence, a list `repeated` (packed), a list of u8 `bytes`.
* FlatBuffers: a struct of fixed-size fields a `struct`, anything else a `table`, an optional
  scalar `= null`, a fixed array `[T:n]` inside a struct.
* Cap'n Proto: an optional scalar or enum a union of `none :Void` and the value; an optional text,
  data or struct a null pointer.
* XDR (RFC 4506): every integer of 32 bits or fewer `int`/`unsigned int`, 64 `hyper`, an option
  XDR's optional-data `*`, a list `<>`, a list of u8 `opaque<>`.

Names: a struct keeps its Rust name, a field its Rust name (Cap'n Proto's camelCase, ASN.1's
hyphen-free identifiers), a tuple's fields `e0`, `e1`, ...
"""

from __future__ import annotations

from . import schema as s

_ASN1_INT = {
    "u8": "INTEGER (0..255)", "u16": "INTEGER (0..65535)", "u32": "INTEGER (0..4294967295)",
    "u64": "INTEGER (0..18446744073709551615)", "i8": "INTEGER (-128..127)",
    "i16": "INTEGER (-32768..32767)", "i32": "INTEGER (-2147483648..2147483647)",
    "i64": "INTEGER (-9223372036854775808..9223372036854775807)",
}  # fmt: skip
F32_ASN1 = (
    "REAL (0 | WITH COMPONENTS { mantissa (-16777215..16777215), base (2), exponent (-149..104) })"
)
F64_ASN1 = (
    "REAL (0 | WITH COMPONENTS { mantissa (-9007199254740991..9007199254740991), base (2), "
    "exponent (-1074..971) })"
)


def asn1_name(name: str) -> str:
    """An ASN.1 identifier for a Rust field name: X.680 12.3 allows no `_`."""
    head, *rest = name.split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in rest)


def _asn1_type(t, named: dict, hint: str, bounds: dict | None = None) -> str:
    """`t`'s ASN.1 type; with `bounds` (`asn1_bounds`) the bounded twin's: every list a SEQUENCE
    (SIZE (0..n)) OF, every text an IA5String (SIZE (0..n)), every octet list an OCTET STRING
    (SIZE (0..n)), `n` the most the dataset holds there."""
    if bounds is not None:
        if isinstance(t, s.Text):
            return f"IA5String (SIZE (0..{bounds[hint]}))"
        if isinstance(t, s.Octets):
            return f"OCTET STRING (SIZE (0..{bounds[hint]}))"
        if isinstance(t, s.List):
            name = f"{hint}List"
            item = _asn1_type(t.of, named, hint + "Item", bounds)
            named.setdefault(name, f"SEQUENCE (SIZE (0..{bounds[name]})) OF {item}")
            return name
        if isinstance(t, s.Array):
            name = f"{hint}Array"
            item = _asn1_type(t.of, named, hint + "Item", bounds)
            named.setdefault(name, f"SEQUENCE (SIZE ({t.n})) OF {item}")
            return name
    if isinstance(t, s.Scalar):
        if t.name == "bool":
            return "BOOLEAN"
        if t.name == "f32":
            return "F32"
        if t.name == "f64":
            return "F64"
        return _ASN1_INT[t.name]
    if isinstance(t, s.Text):
        return "UTF8String"
    if isinstance(t, s.Octets):
        return "OCTET STRING"
    if isinstance(t, (s.Struct, s.Enum)):
        return t.name
    if isinstance(t, s.List):
        name = f"{hint}List"
        named.setdefault(name, f"SEQUENCE OF {_asn1_type(t.of, named, hint + 'Item')}")
        return name
    if isinstance(t, s.Array):
        name = f"{hint}Array"
        named.setdefault(
            name, f"SEQUENCE (SIZE ({t.n})) OF {_asn1_type(t.of, named, hint + 'Item')}"
        )
        return name
    raise TypeError(f"no ASN.1 type for {t!r}")


def asn1_value(t, v):
    """A tape value of `t` as the oracle's value of the ASN.1 type `asn1` writes for it."""
    if isinstance(t, s.Struct):
        out = {}
        for name, f in t.fields:
            if isinstance(f, s.Opt):
                if v[name] is not None:
                    out[asn1_name(name)] = asn1_value(f.of, v[name])
            else:
                out[asn1_name(name)] = asn1_value(f, v[name])
        return out
    if isinstance(t, (s.List, s.Array)):
        return [asn1_value(t.of, x) for x in v]
    if isinstance(t, s.Scalar) and t.name in ("f32", "f64"):
        return float(v)
    if isinstance(t, s.Octets):
        return bytes(v)
    return v


def _extensible(bounds: tuple) -> str:
    """An inferred range behind an extension marker: a value outside it still encodes (X.680 49)."""
    return f"({bounds[0]}..{bounds[1]}, ...)"


def _refined(t, named: dict, hint: str, refine: dict, key: tuple) -> str:
    """`t`'s type with what `refine` infers for it at `key` -- an integer's range at `key`, a list's
    size at `key + ("size",)` and its elements' at `key + ("item",)` -- each extensible."""
    if isinstance(t, s.Scalar) and t.name in _ASN1_INT and key in refine:
        return f"INTEGER {_extensible(refine[key])}"
    if isinstance(t, s.List) and (key + ("size",) in refine or key + ("item",) in refine):
        name = f"{hint}List"
        size = (
            f"(SIZE {_extensible(refine[key + ('size',)])}) " if key + ("size",) in refine else ""
        )
        item = _refined(t.of, named, hint + "Item", refine, key + ("item",))
        named.setdefault(name, f"SEQUENCE {size}OF {item}")
        return name
    return _asn1_type(t, named, hint)


def _hint(struct: str, field: str) -> str:
    """The stem `asn1` names a field's list and item types after."""
    return struct + asn1_name(field)[:1].upper() + asn1_name(field)[1:]


def asn1_bounds(root, value) -> dict:
    """The bounded twin's sizes (IF-8, asn1scc): for every list type `asn1` names, and every text and
    octet list, the most elements or octets `value` holds there -- at least 1, so no bound is empty."""
    out: dict[str, int] = {}

    def walk(t, v, hint: str) -> None:
        if isinstance(t, s.Struct):
            for fname, ft in t.fields:
                inner = ft.of if isinstance(ft, s.Opt) else ft
                if isinstance(ft, s.Opt) and v[fname] is None:
                    _touch(inner, _hint(t.name, fname))
                    continue
                walk(inner, v[fname], _hint(t.name, fname))
        elif isinstance(t, s.List):
            out[f"{hint}List"] = max(out.get(f"{hint}List", 1), len(v))
            _touch(t.of, hint + "Item")
            for x in v:
                walk(t.of, x, hint + "Item")
        elif isinstance(t, s.Array):
            _touch(t.of, hint + "Item")
            for x in v:
                walk(t.of, x, hint + "Item")
        elif isinstance(t, (s.Text, s.Octets)):
            n = len(v.encode("utf-8")) if isinstance(v, str) else len(v)
            out[hint] = max(out.get(hint, 1), n)

    def _touch(t, hint: str) -> None:
        """A position the value never reaches still gets a bound (1)."""
        if isinstance(t, (s.Text, s.Octets)):
            out.setdefault(hint, 1)
        elif isinstance(t, (s.List, s.Array)):
            if isinstance(t, s.List):
                out.setdefault(f"{hint}List", 1)
            _touch(t.of, hint + "Item")

    for t in s.structs(root):
        if isinstance(t, s.Struct):
            for fname, ft in t.fields:
                _touch(ft.of if isinstance(ft, s.Opt) else ft, _hint(t.name, fname))
    walk(root, value, root.name)
    return out


def ascii_text(root, value) -> bool:
    """Whether every text `value` holds is IA5String's: ASCII, and no NUL (asn1scc holds a text as a
    NUL-terminated array)."""
    ok = True

    def walk(t, v) -> None:
        nonlocal ok
        if isinstance(t, s.Struct):
            for fname, ft in t.fields:
                if isinstance(ft, s.Opt):
                    if v[fname] is not None:
                        walk(ft.of, v[fname])
                else:
                    walk(ft, v[fname])
        elif isinstance(t, (s.List, s.Array)):
            for x in v:
                walk(t.of, x)
        elif isinstance(t, s.Text):
            ok = ok and all(0 < ord(c) < 128 for c in v)

    walk(root, value)
    return ok


def asn1(
    module: str, root, refine: dict | None = None, bounds: dict | None = None, plain_real=False
) -> str:
    """The ASN.1 module of `root`: one named type per struct, enum, list and array. `refine` (IF-10's
    H3) adds inferred constraints, each behind an extension marker: a range for an integer field at
    `(struct, field)`, and for a list field a size at `(struct, field, "size")` and its integers' range
    at `(struct, field, "item")`. Without it the module is the comparators' own.

    `bounds` (`asn1_bounds`) writes the bounded twin instead, the module asn1scc compiles, whose code
    allocates every list and string statically: each bounded by the dataset's most, and text as
    IA5String (asn1scc has no UTF8String). `plain_real` drops F32's and F64's constraint, whose WITH
    COMPONENTS asn1scc's parser does not read, and which no PER encoding sees (X.691 encodes a REAL
    as its X.690 octets either way)."""
    named: dict[str, str] = {}
    if refine and bounds is not None:
        raise ValueError("a module is refined or bounded, not both")
    refine = refine or {}
    lines = []
    for t in s.structs(root):
        if isinstance(t, s.Enum):
            body = ", ".join(
                f"{asn1_name(v[:1].lower() + v[1:])}({i})" for i, v in enumerate(t.variants)
            )
            lines.append(f"{t.name} ::= ENUMERATED {{ {body} }}")
            continue
        comps = []
        for fname, ftype in t.fields:
            hint = _hint(t.name, fname)
            inner = ftype.of if isinstance(ftype, s.Opt) else ftype
            if bounds is not None:
                typ = _asn1_type(inner, named, hint, bounds)
            else:
                typ = _refined(inner, named, hint, refine, (t.name, fname))
            comps.append(
                f"{asn1_name(fname)} {typ}" + (" OPTIONAL" if isinstance(ftype, s.Opt) else "")
            )
        lines.append(f"{t.name} ::= SEQUENCE {{ {', '.join(comps)} }}")
    extra = [f"{name} ::= {body}" for name, body in named.items()]
    f32, f64 = ("REAL", "REAL") if plain_real else (F32_ASN1, F64_ASN1)
    return (
        f"{module} DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
        f"F32 ::= {f32}\nF64 ::= {f64}\n" + "\n".join(lines + extra) + "\nEND\n"
    )


# --- Protocol Buffers (proto3) --------------------------------------------------------------------

_PROTO_SCALAR = {
    "bool": "bool", "u8": "uint32", "u16": "uint32", "u32": "uint32", "u64": "uint64",
    "i8": "sint32", "i16": "sint32", "i32": "sint32", "i64": "sint64", "f32": "float",
    "f64": "double",
}  # fmt: skip


def proto_enum_value(enum: s.Enum, variant: str) -> str:
    """A proto3 enumerator: the enum's name prefixed, upper case (enumerators share a scope)."""
    return f"{enum.name.upper()}_{variant.upper()}"


def _proto_type(t) -> str:
    if isinstance(t, s.Scalar):
        return _PROTO_SCALAR[t.name]
    if isinstance(t, s.Text):
        return "string"
    if isinstance(t, s.Octets):
        return "bytes"
    if isinstance(t, (s.Struct, s.Enum)):
        return t.name
    raise TypeError(f"no proto3 type for {t!r}")


def proto(package: str, root) -> str:
    """The proto3 file of `root`: a message per struct, an enum per enum, fields numbered in order."""
    out = ['syntax = "proto3";', f"package {package};", ""]
    for t in s.structs(root):
        if isinstance(t, s.Enum):
            body = " ".join(f"{proto_enum_value(t, v)} = {i};" for i, v in enumerate(t.variants))
            out.append(f"enum {t.name} {{ {body} }}")
            continue
        fields = []
        for number, (name, ft) in enumerate(t.fields, 1):
            if isinstance(ft, s.Opt):
                label = "" if isinstance(ft.of, s.Struct) else "optional "
                fields.append(f"  {label}{_proto_type(ft.of)} {name} = {number};")
            elif isinstance(ft, (s.List, s.Array)):
                fields.append(f"  repeated {_proto_type(ft.of)} {name} = {number};")
            else:
                fields.append(f"  {_proto_type(ft)} {name} = {number};")
        out.append(f"message {t.name} {{\n" + "\n".join(fields) + "\n}")
    return "\n".join(out) + "\n"


# --- FlatBuffers ------------------------------------------------------------------------------------

_FBS_SCALAR = {
    "bool": "bool", "u8": "ubyte", "u16": "ushort", "u32": "uint", "u64": "ulong", "i8": "byte",
    "i16": "short", "i32": "int", "i64": "long", "f32": "float", "f64": "double",
}  # fmt: skip


def fbs_fixed(t) -> bool:
    """Whether `t` is fixed-size, so a FlatBuffers `struct` (inline) holds it: scalars, enums,
    fixed arrays of them, and structs of those."""
    if isinstance(t, (s.Scalar, s.Enum)):
        return True
    if isinstance(t, s.Array):
        return isinstance(t.of, (s.Scalar, s.Enum))
    if isinstance(t, s.Struct):
        return all(fbs_fixed(f) for _n, f in t.fields)
    return False


def fbs_array_name(t: s.Array) -> str:
    """The struct a table's fixed array lives in (a table holds no array but inside a struct)."""
    return f"Arr{t.n}{t.of.name.capitalize() if isinstance(t.of, s.Scalar) else t.of.name}"


def _fbs_type(t, arrays: dict) -> str:
    if isinstance(t, s.Scalar):
        return _FBS_SCALAR[t.name]
    if isinstance(t, s.Text):
        return "string"
    if isinstance(t, s.Octets):
        return "[ubyte]"
    if isinstance(t, (s.Struct, s.Enum)):
        return t.name
    if isinstance(t, s.List):
        return f"[{_fbs_type(t.of, arrays)}]"
    if isinstance(t, s.Array):
        name = fbs_array_name(t)
        arrays[name] = f"struct {name} {{ v:[{_fbs_type(t.of, arrays)}:{t.n}]; }}"
        return name
    raise TypeError(f"no FlatBuffers type for {t!r}")


def fbs(namespace: str, root) -> str:
    """The FlatBuffers schema of `root`."""
    arrays: dict[str, str] = {}
    body = []
    for t in s.structs(root):
        if isinstance(t, s.Enum):
            values = ", ".join(f"{v} = {i}" for i, v in enumerate(t.variants))
            body.append(f"enum {t.name} : ubyte {{ {values} }}")
            continue
        fixed = fbs_fixed(t)
        fields = []
        for name, ft in t.fields:
            if fixed and isinstance(ft, s.Array):
                fields.append(f"  {name}:[{_fbs_type(ft.of, arrays)}:{ft.n}];")
            elif isinstance(ft, s.Opt):
                null = " = null" if isinstance(ft.of, (s.Scalar, s.Enum)) else ""
                fields.append(f"  {name}:{_fbs_type(ft.of, arrays)}{null};")
            else:
                fields.append(f"  {name}:{_fbs_type(ft, arrays)};")
        body.append(f"{'struct' if fixed else 'table'} {t.name} {{\n" + "\n".join(fields) + "\n}")
    return (
        f"namespace {namespace};\n\n"
        + "\n".join(arrays.values())
        + ("\n" if arrays else "")
        + "\n".join(body)
        + f"\n\nroot_type {root.name};\n"
    )


# --- Cap'n Proto --------------------------------------------------------------------------------------

_CAPNP_SCALAR = {
    "bool": "Bool", "u8": "UInt8", "u16": "UInt16", "u32": "UInt32", "u64": "UInt64", "i8": "Int8",
    "i16": "Int16", "i32": "Int32", "i64": "Int64", "f32": "Float32", "f64": "Float64",
}  # fmt: skip


def capnp_variant(variant: str) -> str:
    """A Cap'n Proto enumerant: lower camelCase (`ArleighBurke` -> `arleighBurke`, `G5` -> `g5`)."""
    return variant[:1].lower() + variant[1:]


def capnp_pointer(t) -> bool:
    """Whether a value of `t` is a pointer, whose null is its absence."""
    return isinstance(t, (s.Text, s.Octets, s.Struct, s.List, s.Array))


def _capnp_type(t) -> str:
    if isinstance(t, s.Scalar):
        return _CAPNP_SCALAR[t.name]
    if isinstance(t, s.Text):
        return "Text"
    if isinstance(t, s.Octets):
        return "Data"
    if isinstance(t, (s.Struct, s.Enum)):
        return t.name
    if isinstance(t, (s.List, s.Array)):
        return f"List({_capnp_type(t.of)})"
    raise TypeError(f"no Cap'n Proto type for {t!r}")


def capnp(file_id: int, namespace: str, root) -> str:
    """The Cap'n Proto schema of `root` (`file_id` has its top bit set, as the format requires)."""
    out = [f"@0x{file_id | (1 << 63):016x};", 'using Cxx = import "/capnp/c++.capnp";',
           f'$Cxx.namespace("{namespace}");', ""]  # fmt: skip
    for t in s.structs(root):
        if isinstance(t, s.Enum):
            body = " ".join(f"{capnp_variant(v)} @{i};" for i, v in enumerate(t.variants))
            out.append(f"enum {t.name} {{ {body} }}")
            continue
        fields, n = [], 0
        for name, ft in t.fields:
            cname = asn1_name(name)
            if isinstance(ft, s.Opt) and not capnp_pointer(ft.of):
                fields.append(
                    f"  {cname} :union {{ none @{n} :Void; some @{n + 1} :{_capnp_type(ft.of)}; }}"
                )
                n += 2
            else:
                fields.append(
                    f"  {cname} @{n} :{_capnp_type(ft.of if isinstance(ft, s.Opt) else ft)};"
                )
                n += 1
        out.append(f"struct {t.name} {{\n" + "\n".join(fields) + "\n}")
    return "\n".join(out) + "\n"


# --- XDR (RFC 4506), for rpcgen ------------------------------------------------------------------------

_XDR_SCALAR = {
    "bool": "bool", "u8": "unsigned int", "u16": "unsigned int", "u32": "unsigned int",
    "u64": "unsigned hyper", "i8": "int", "i16": "int", "i32": "int", "i64": "hyper",
    "f32": "float", "f64": "double",
}  # fmt: skip


def xdr_enum_value(enum: s.Enum, variant: str) -> str:
    """An XDR enumerator, prefixed with its enum's name: rpcgen's C enumerators share one scope."""
    return f"{enum.name.upper()}_{variant.upper()}"


def _xdr_type(t) -> str:
    if isinstance(t, s.Scalar):
        return _XDR_SCALAR[t.name]
    if isinstance(t, s.Text):
        return "Text"
    if isinstance(t, s.Octets):
        return "Bytes"
    if isinstance(t, (s.Struct, s.Enum)):
        return t.name
    raise TypeError(f"no XDR type for {t!r}")


def xdr(root) -> str:
    """The rpcgen `.x` of `root`. `Text` and `Bytes` are typedefs, since an optional or listed
    string or opaque needs a type name (`string *x<>` is not XDR)."""
    out = ["typedef string Text<>;", "typedef opaque Bytes<>;"]
    for t in s.structs(root):
        if isinstance(t, s.Enum):
            body = ", ".join(f"{xdr_enum_value(t, v)} = {i}" for i, v in enumerate(t.variants))
            out.append(f"enum {t.name} {{ {body} }};")
            continue
        fields = []
        for name, ft in t.fields:
            if isinstance(ft, s.Opt):
                fields.append(f"  {_xdr_type(ft.of)} *{name};")
            elif isinstance(ft, s.List):
                fields.append(f"  {_xdr_type(ft.of)} {name}<>;")
            elif isinstance(ft, s.Array):
                fields.append(f"  {_xdr_type(ft.of)} {name}[{ft.n}];")
            else:
                fields.append(f"  {_xdr_type(ft)} {name};")
        out.append(f"struct {t.name} {{\n" + "\n".join(fields) + "\n};")
    return "\n".join(out) + "\n"
