"""IF-8: each comparator's driver, emitted from the neutral schema.

A driver holds one dataset in one comparator's own types and does four things with it, each a C
or C++ function `tools/compare/driver.h` calls: build that value from a tape, encode it, decode an
encoding (the comparator's whole decode: a FlatBuffers buffer verified, a Protocol Buffers message
parsed, a BCIR codec's arena filled) and consume it -- fold every decoded field into the hash
`schema.fold` defines -- and write a decoded value back as a tape. The fold and the tape are what
make every row "the same work": a comparator that decoded other values reaches another fold, and
its tape differs from the dataset's octet for octet.

Each emitter walks the schema with three recursive operations (`build`, `fold`, `tape`) over the
comparator's accessors; only the accessors differ between comparators.
"""

from __future__ import annotations

from . import idl
from . import schema as s

_C_SCALAR = {
    "bool": "uint8_t", "u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t", "u64": "uint64_t",
    "i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t", "f32": "float",
    "f64": "double",
}  # fmt: skip
_WIDTH = {"bool": 1, "u8": 1, "u16": 2, "u32": 4, "u64": 8, "i8": 1, "i16": 2, "i32": 4, "i64": 8}


def _read_scalar(name: str) -> str:
    return f"dr_{name}(r)"


def _put_scalar(name: str, expr: str) -> str:
    if name == "f32":
        return f"dr_put_f32(o, {expr});\n"
    if name == "f64":
        return f"dr_put_f64(o, {expr});\n"
    return f"dr_put_le(o, (uint64_t)({expr}), {_WIDTH[name]});\n"


def _fold_scalar(name: str, expr: str) -> str:
    if name == "f32":
        return f"h = dr_fold_f32(h, {expr});\n"
    if name == "f64":
        return f"h = dr_fold_f64(h, {expr});\n"
    if name.startswith("i"):
        return f"h = dr_fold(h, (uint64_t)(int64_t)({expr}));\n"
    return f"h = dr_fold(h, (uint64_t)({expr}));\n"


class _Counter:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self, stem: str = "i") -> str:
        self.n += 1
        return f"{stem}{self.n}"


# --- BCIR: the generated codecs of bcir.asn1.cgen ---------------------------------------------------

#: cgen's rules, as the driver's `rule` argument names them.
BCIR_RULES = ("coer", "uper", "aper", "der")


class CStruct:
    """`dataset` as the plain C structs bcir.asn1.cgen generates for its ASN.1 module: the BCIR
    driver's own values, and the native values every comparator without a message object of its
    own (FlatBuffers, Cap'n Proto, the schemaless formats, JSON) builds its encoding from, as the
    Rust benchmark builds each from its Rust structs. `funcs` holds `build_<T>` (a tape into a
    struct), `fold_<T>` and `tape_<T>` (a struct folded, and written back as a tape) for every
    struct the root reaches."""

    def __init__(self, dataset: str, prefix: str = "b_", bounds: dict | None = None):
        from bcir.asn1.cgen import APER, COER, UPER, CModel, generate
        from bcir.asn1.cgen_der import DER
        from bcir.frontends.asn1 import compile_module

        self.dataset, self.P = dataset, prefix
        self.root = s.root(dataset)
        # `bounds`: the bounded twin asn1scc compiles (`idl.asn1_bounds`), whose text is IA5String
        self.module = idl.asn1("RSB", self.root, bounds=bounds)
        types = compile_module(self.module, f"{dataset}.asn1").module.types
        self.out = generate(types, [self.root.name], prefix=prefix, rules=[COER, UPER, APER, DER])
        self.model = CModel(types, [self.root.name], prefix)
        self.top = self.model.root_type(self.root.name)
        self.fresh = _Counter()
        self._funcs: list[str] = []
        self._done: set = set()
        self.ensure(self.root, self.top)
        self.funcs = "".join(self._funcs)

    def member(self, k, name: str):
        """The cgen member of struct `k` that holds the Rust field `name`."""
        return next(m for m in k.members if m.name == idl.asn1_name(name))

    def ctype(self, k) -> str:
        if k.is_struct:
            return f"{self.P}{k.cname}"
        if k.kind in ("octvar", "oid", "str", "time"):
            return f"{self.P}octets"
        return k.ctype

    def ensure(self, t, k) -> None:
        if k.cname in self._done:
            return
        self._done.add(k.cname)
        b, f, w = [], [], []
        for name, ft in t.fields:
            m = self.member(k, name)
            lv = f"x->{m.field}"
            if isinstance(ft, s.Opt):
                b.append(f"  x->has_{m.field} = dr_bool(r);\n  if (x->has_{m.field}) {{\n")
                b.append(_indent(self.build(ft.of, m.kind, lv), 4) + "  }\n")
                f.append(f"  h = dr_fold(h, x->has_{m.field});\n  if (x->has_{m.field}) {{\n")
                f.append(_indent(self.fold(ft.of, m.kind, lv), 4) + "  }\n")
                w.append(f"  dr_put_le(o, x->has_{m.field}, 1);\n  if (x->has_{m.field}) {{\n")
                w.append(_indent(self.tape(ft.of, m.kind, lv), 4) + "  }\n")
            else:
                b.append(self.build(ft, m.kind, lv))
                f.append(self.fold(ft, m.kind, lv))
                w.append(self.tape(ft, m.kind, lv))
        c = f"{self.P}{k.cname}"
        self._funcs.append(
            f"static void build_{k.cname}(dr_in *r, {c} *x) {{\n{''.join(b)}}}\n"
            f"static uint64_t fold_{k.cname}(uint64_t h, const {c} *x) {{\n{''.join(f)}  return h;\n}}\n"
            f"static void tape_{k.cname}(dr_out *o, const {c} *x) {{\n{''.join(w)}}}\n"
        )

    def build(self, t, k, lv: str) -> str:
        if isinstance(t, s.Scalar):
            return f"  {lv} = ({k.ctype}){_read_scalar(t.name)};\n"
        if isinstance(t, s.Enum):
            return f"  {lv} = dr_u32(r);\n"
        if isinstance(t, (s.Text, s.Octets)):
            return f"  {lv}.p = dr_bytes(r, &{lv}.n);\n"
        if isinstance(t, s.Struct):
            self.ensure(t, k)
            return f"  build_{k.cname}(r, &{lv});\n"
        if isinstance(t, (s.List, s.Array)):
            i = self.fresh()
            count = f"{t.n}u" if isinstance(t, s.Array) else "dr_u32(r)"
            inner = self.build(t.of, k.element.kind, f"{lv}.v[{i}]")
            return (
                f"  {lv}.n = {count};\n  {lv}.v = ({self.ctype(k.element.kind)} *)dr_alloc({lv}.n, sizeof *{lv}.v);\n"
                f"  for (size_t {i} = 0; {i} < {lv}.n && !r->bad; {i}++) {{\n{_indent(inner, 4)}  }}\n"
            )
        raise TypeError(t)

    def fold(self, t, k, lv: str) -> str:
        if isinstance(t, s.Scalar):
            return "  " + _fold_scalar(t.name, lv)
        if isinstance(t, s.Enum):
            return f"  h = dr_fold(h, {lv});\n"
        if isinstance(t, (s.Text, s.Octets)):
            return f"  h = dr_fold_bytes(h, {lv}.p, {lv}.n);\n"
        if isinstance(t, s.Struct):
            self.ensure(t, k)
            return f"  h = fold_{k.cname}(h, &{lv});\n"
        if isinstance(t, (s.List, s.Array)):
            i = self.fresh()
            inner = self.fold(t.of, k.element.kind, f"{lv}.v[{i}]")
            head = "" if isinstance(t, s.Array) else f"  h = dr_fold(h, (uint64_t){lv}.n);\n"
            return (
                head + f"  for (size_t {i} = 0; {i} < {lv}.n; {i}++) {{\n{_indent(inner, 4)}  }}\n"
            )
        raise TypeError(t)

    def tape(self, t, k, lv: str) -> str:
        if isinstance(t, s.Scalar):
            return "  " + _put_scalar(t.name, lv)
        if isinstance(t, s.Enum):
            return f"  dr_put_le(o, {lv}, 4);\n"
        if isinstance(t, (s.Text, s.Octets)):
            return f"  dr_put_bytes(o, {lv}.p, {lv}.n);\n"
        if isinstance(t, s.Struct):
            self.ensure(t, k)
            return f"  tape_{k.cname}(o, &{lv});\n"
        if isinstance(t, (s.List, s.Array)):
            i = self.fresh()
            inner = self.tape(t.of, k.element.kind, f"{lv}.v[{i}]")
            head = "" if isinstance(t, s.Array) else f"  dr_put_le(o, {lv}.n, 4);\n"
            return (
                head + f"  for (size_t {i} = 0; {i} < {lv}.n; {i}++) {{\n{_indent(inner, 4)}  }}\n"
            )
        raise TypeError(t)

    def files(self) -> dict:
        """The generated codec's files: its header and source, `{name: text}`."""
        return {self.out.header_name: self.out.header, f"{self.P}codec.c": self.out.source}


def _select(dataset: str, name: str, count: str, element: str, step, bind: str = "") -> str:
    """A driver's `select` (IF-9's selected-field access, `schema.SELECT`): the root list's count,
    then the one scalar of each element, folded as `schema.select_fold` folds them. `count` and
    `element` are the codec's spellings of the list's size and its `i`-th element, `step(e,
    field)` one step down a path, and `bind` a statement before both: the list read once, as a
    reader would (Cap'n Proto charges each read of a list to its traversal limit). A dataset with
    nothing selected has no select (`NULL`)."""
    if dataset not in s.SELECT:
        return ""
    _head, path, scalar = s.selected(dataset)
    expr = element
    for field in path:
        expr = step(expr, field)
    return (
        f"static uint64_t {name}(void) {{\n{bind}  uint64_t h = dr_fold(DR_FOLD_INIT, (uint64_t)({count}));\n"
        f"  for (size_t i = 0; i < (size_t)({count}); i++) {{\n  "
        + _fold_scalar(scalar.name, expr)
        + "  }\n  return h;\n}\n"
    )


def bcir_source(dataset: str, prefix: str = "b_", bounds: dict | None = None) -> tuple[str, dict]:
    """The BCIR driver for `dataset` (all four rules; `BCIR_RULE` picks one at build time) and the
    generated codec's files, `{name: text}`, the driver includes, with `links`: the runtime/c
    units the codec names. With `bounds` the codec is the bounded twin's (`idl.asn1_bounds`), the
    module asn1scc compiles, and its rows are named `bcir-<rule>-bounded`."""
    c = CStruct(dataset, prefix, bounds)
    P, R = prefix, c.top.cname
    sel = ""
    if dataset in s.SELECT:
        head, path, _scalar = s.selected(dataset)
        lm = c.member(c.top, head)
        kinds = [lm.kind.element.kind]

        def down(e, field):
            m = c.member(kinds[-1], field)
            kinds.append(m.kind)
            return f"{e}.{m.field}"

        sel = _select(dataset, "bcir_select", f"D.{lm.field}.n", f"D.{lm.field}.v[i]", down)
    calls = "\n".join(
        f"#if BCIR_RULE == {n}\n#define BCIR_ENC {P}{r}_encode_{R}\n"
        f"#define BCIR_DEC {P}{r}_decode{'_der' if r == 'der' else ''}_{R}\n#endif"
        for n, r in enumerate(BCIR_RULES)
    )
    driver = f"""/* IF-8: BCIR's generated codec on {dataset} -- emitted by bcir.compare.drivers. */
#include "driver.h"
#include "{c.out.header_name}"
#ifndef BCIR_RULE
#error "BCIR_RULE picks the rule: 0 COER, 1 UPER, 2 APER, 3 DER"
#endif
{calls}
static const char *const NAMES[] = {{{", ".join(f'"bcir-{r}{"-bounded" if bounds is not None else ""}"' for r in BCIR_RULES)}}};
static {P}{R} V, D;
static {P}arena A;
{c.funcs}
static int bcir_build(const uint8_t *tape, size_t n) {{
  dr_in r = {{tape, n, 0, 0}};
  build_{R}(&r, &V);
  return r.bad || r.pos != n;
}}
static int bcir_encode(uint8_t *out, size_t cap, size_t *len) {{ return BCIR_ENC(&V, out, cap, len); }}
static int bcir_decode(const uint8_t *in, size_t n) {{
  if (!A.base) {{ /* the arena once, sized from the first input: no allocation is timed after it */
    A.cap = 64 * n + (1u << 20);
    A.base = (uint8_t *)dr_alloc(A.cap, 1);
  }}
  A.used = 0;
  return BCIR_DEC(in, n, &D, &A);
}}
static uint64_t bcir_consume(void) {{ return fold_{R}(DR_FOLD_INIT, &D); }}
static void bcir_tape(dr_out *o) {{ tape_{R}(o, &D); }}
{sel}int main(int argc, char **argv) {{
  dr_codec c = {{NAMES[BCIR_RULE], bcir_build, bcir_encode, bcir_decode, bcir_consume, bcir_tape,
                {"bcir_select" if sel else "NULL"}}};
  return dr_main(argc, argv, &c);
}}
"""
    return driver, {"links": c.out.links, **c.files(), f"{dataset}.asn1": c.module}


def _indent(code: str, n: int) -> str:
    pad = " " * (n - 2)
    return "".join(pad + line if line.strip() else line for line in code.splitlines(True))


# --- Protocol Buffers: the C++ classes protoc generates -------------------------------------------


def protobuf_source(dataset: str, package: str = "rsb") -> tuple[str, dict]:
    """The Protocol Buffers driver for `dataset`, and the `.proto` it is generated against. The
    decode is `ParseFromArray` into one message reused across calls (its storage kept, as a
    server's would be); the encode `SerializeToArray` after `ByteSizeLong`."""
    root = s.root(dataset)
    fresh = _Counter()
    funcs: list[str] = []
    done: set = set()
    ns = package

    def cls(t) -> str:
        return f"{ns}::{t.name}"

    def ensure(t) -> None:
        if t.name in done:
            return
        done.add(t.name)
        b, f, w = [], [], []
        for name, ft in t.fields:
            if isinstance(ft, s.Opt):
                b.append(
                    "  if (dr_bool(r)) {\n" + _indent(set_value(ft.of, "x", name), 4) + "  }\n"
                )
                f.append(
                    f"  h = dr_fold(h, x.has_{name}() ? 1u : 0u);\n  if (x.has_{name}()) {{\n"
                    + _indent(fold_value(ft.of, f"x.{name}()"), 4)
                    + "  }\n"
                )
                w.append(
                    f"  dr_put_le(o, x.has_{name}() ? 1u : 0u, 1);\n  if (x.has_{name}()) {{\n"
                    + _indent(tape_value(ft.of, f"x.{name}()"), 4)
                    + "  }\n"
                )
            elif isinstance(ft, (s.List, s.Array)):
                i = fresh()
                count = f"{ft.n}u" if isinstance(ft, s.Array) else "dr_u32(r)"
                el = ft.of
                if isinstance(el, (s.Struct,)):
                    ensure(el)
                    add = f"    build_{el.name}(r, *x.add_{name}());\n"
                elif isinstance(el, s.Text):
                    add = f"    {{ size_t n; const uint8_t *p = dr_bytes(r, &n); if (p) x.add_{name}()->assign((const char *)p, n); }}\n"
                elif isinstance(el, s.Enum):
                    add = f"    x.add_{name}(static_cast<{cls(el)}>(dr_u32(r)));\n"
                else:
                    add = f"    x.add_{name}({_read_scalar(el.name)});\n"
                reserve = (
                    ""
                    if isinstance(el, (s.Struct, s.Text))
                    else f"  x.mutable_{name}()->Reserve((int){i}n);\n"
                )
                b.append(
                    f"  {{\n  uint32_t {i}n = {count};\n"
                    + reserve
                    + f"  for (uint32_t {i} = 0; {i} < {i}n && !r->bad; {i}++) {{\n{add}  }}\n  }}\n"
                )
                head_f = (
                    ""
                    if isinstance(ft, s.Array)
                    else f"  h = dr_fold(h, (uint64_t)x.{name}_size());\n"
                )
                head_w = (
                    ""
                    if isinstance(ft, s.Array)
                    else f"  dr_put_le(o, (uint64_t)x.{name}_size(), 4);\n"
                )
                f.append(
                    head_f
                    + f"  for (int {i} = 0; {i} < x.{name}_size(); {i}++) {{\n"
                    + _indent(fold_value(el, f"x.{name}({i})"), 4)
                    + "  }\n"
                )
                w.append(
                    head_w
                    + f"  for (int {i} = 0; {i} < x.{name}_size(); {i}++) {{\n"
                    + _indent(tape_value(el, f"x.{name}({i})"), 4)
                    + "  }\n"
                )
            else:
                b.append(set_value(ft, "x", name))
                f.append(fold_value(ft, f"x.{name}()"))
                w.append(tape_value(ft, f"x.{name}()"))
        c = cls(t)
        funcs.append(
            f"static void build_{t.name}(dr_in *r, {c} &x) {{\n{''.join(b)}}}\n"
            f"static uint64_t fold_{t.name}(uint64_t h, const {c} &x) {{\n{''.join(f)}  return h;\n}}\n"
            f"static void tape_{t.name}(dr_out *o, const {c} &x) {{\n{''.join(w)}}}\n"
        )

    def set_value(t, obj: str, name: str) -> str:
        if isinstance(t, s.Scalar):
            return f"  {obj}.set_{name}({_read_scalar(t.name)});\n"
        if isinstance(t, s.Enum):
            return f"  {obj}.set_{name}(static_cast<{cls(t)}>(dr_u32(r)));\n"
        if isinstance(t, (s.Text, s.Octets)):
            return f"  {{ size_t n; const uint8_t *p = dr_bytes(r, &n); if (p) {obj}.mutable_{name}()->assign((const char *)p, n); }}\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  build_{t.name}(r, *{obj}.mutable_{name}());\n"
        raise TypeError(t)

    def fold_value(t, expr: str) -> str:
        if isinstance(t, s.Scalar):
            return "  " + _fold_scalar(t.name, expr)
        if isinstance(t, s.Enum):
            return f"  h = dr_fold(h, (uint64_t){expr});\n"
        if isinstance(t, (s.Text, s.Octets)):
            return f"  {{ const std::string &v = {expr}; h = dr_fold_bytes(h, v.data(), v.size()); }}\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  h = fold_{t.name}(h, {expr});\n"
        raise TypeError(t)

    def tape_value(t, expr: str) -> str:
        if isinstance(t, s.Scalar):
            return "  " + _put_scalar(t.name, expr)
        if isinstance(t, s.Enum):
            return f"  dr_put_le(o, (uint64_t){expr}, 4);\n"
        if isinstance(t, (s.Text, s.Octets)):
            return f"  {{ const std::string &v = {expr}; dr_put_bytes(o, v.data(), v.size()); }}\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  tape_{t.name}(o, {expr});\n"
        raise TypeError(t)

    ensure(root)
    R = root.name
    head = s.SELECT.get(dataset, ("",))[0]
    sel = _select(
        dataset, "pb_select", f"D.{head}_size()", f"D.{head}((int)i)", lambda e, f: f"{e}.{f}()"
    )
    driver = f"""// IF-8: Protocol Buffers (C++) on {dataset} -- emitted by bcir.compare.drivers.
#include "driver.h"
#include "{dataset}.pb.h"
static {cls(root)} V, D;
{"".join(funcs)}
static int pb_build(const uint8_t *tape, size_t n) {{
  dr_in r = {{tape, n, 0, 0}};
  build_{R}(&r, V);
  return r.bad || r.pos != n;
}}
static int pb_encode(uint8_t *out, size_t cap, size_t *len) {{
  size_t size = V.ByteSizeLong();
  if (size > cap || !V.SerializeToArray(out, (int)size)) return 1;
  *len = size;
  return 0;
}}
static int pb_decode(const uint8_t *in, size_t n) {{ return D.ParseFromArray(in, (int)n) ? 0 : 1; }}
static uint64_t pb_consume(void) {{ return fold_{R}(DR_FOLD_INIT, D); }}
static void pb_tape(dr_out *o) {{ tape_{R}(o, D); }}
{sel}int main(int argc, char **argv) {{
  dr_codec c = {{"protobuf", pb_build, pb_encode, pb_decode, pb_consume, pb_tape, {"pb_select" if sel else "NULL"}}};
  return dr_main(argc, argv, &c);
}}
"""
    from . import idl as _idl

    return driver, {f"{dataset}.proto": _idl.proto(package, root)}


# --- FlatBuffers: flatc's C++ (--gen-mutable), built from the plain C structs -----------------------


def flatbuffers_source(dataset: str, ns: str = "rsb") -> tuple[str, dict]:
    """The FlatBuffers driver for `dataset`. The encode builds the buffer from the plain C structs
    (`CStruct`), children before parents as the format requires; the decode is the verification a
    receiver must run before it reads a buffer it did not write (`flatbuffers::Verifier`), and the
    consumption reads every field in place through the generated accessors."""
    from .idl import fbs, fbs_array_name, fbs_fixed

    cs = CStruct(dataset, "b_")
    root = cs.root
    fresh = cs.fresh
    enc_funcs: list[str] = []
    acc_funcs: list[str] = []
    done_enc: set = set()
    done_acc: set = set()

    def fb(t) -> str:
        return f"{ns}::{t.name}"

    def scalar_ct(name: str) -> str:
        return _C_SCALAR[name] if name != "bool" else "bool"

    # -- encode: a fixed struct is a value built field by field; a table a Create call --
    def fixed_value(t, k, lv: str, target: str) -> str:
        """Fill the fixed struct `target` (a flatc struct, mutable) from the C struct at `lv`."""
        out = []
        for name, ft in t.fields:
            m = cs.member(k, name)
            src = f"{lv}.{m.field}"
            if isinstance(ft, s.Scalar):
                out.append(f"  {target}.mutate_{name}(({scalar_ct(ft.name)}){src});\n")
            elif isinstance(ft, s.Enum):
                out.append(f"  {target}.mutate_{name}(static_cast<{fb(ft)}>({src}));\n")
            elif isinstance(ft, s.Array):
                i = fresh()
                out.append(
                    f"  for (size_t {i} = 0; {i} < {ft.n}; {i}++) {target}.mutable_{name}()->Mutate({i}, {src}.v[{i}]);\n"
                )
            elif isinstance(ft, s.Struct):
                out.append(fixed_value(ft, m.kind, src, f"{target}.mutable_{name}()"))
        return "".join(out)

    def enc_table(t, k) -> None:
        if t.name in done_enc:
            return
        done_enc.add(t.name)
        pre, args = [], []
        for name, ft in t.fields:
            m = cs.member(k, name)
            src = f"x->{m.field}"
            opt = isinstance(ft, s.Opt)
            vt = ft.of if opt else ft
            has = f"x->has_{m.field}"
            v = f"a_{name}"
            if isinstance(vt, s.Scalar):
                if opt:
                    pre.append(
                        f"  flatbuffers::Optional<{scalar_ct(vt.name)}> {v} = {has} ? flatbuffers::Optional<{scalar_ct(vt.name)}>(({scalar_ct(vt.name)}){src}) : flatbuffers::nullopt;\n"
                    )
                    args.append(v)
                else:
                    args.append(f"({scalar_ct(vt.name)}){src}")
            elif isinstance(vt, s.Enum):
                if opt:
                    pre.append(
                        f"  flatbuffers::Optional<{fb(vt)}> {v} = {has} ? flatbuffers::Optional<{fb(vt)}>(static_cast<{fb(vt)}>({src})) : flatbuffers::nullopt;\n"
                    )
                    args.append(v)
                else:
                    args.append(f"static_cast<{fb(vt)}>({src})")
            elif isinstance(vt, s.Text):
                make = f"fbb.CreateString((const char *){src}.p, {src}.n)"
                pre.append(
                    f"  flatbuffers::Offset<flatbuffers::String> {v} = {f'{has} ? {make} : 0' if opt else make};\n"
                )
                args.append(v)
            elif isinstance(vt, s.Octets):
                make = f"fbb.CreateVector((const uint8_t *){src}.p, {src}.n)"
                pre.append(f"  auto {v} = {make};\n")
                args.append(v)
            elif isinstance(vt, s.Struct) and fbs_fixed(vt):
                pre.append(f"  {fb(vt)} {v};\n" + fixed_value(vt, m.kind, src, v))
                args.append(f"{has} ? &{v} : nullptr" if opt else f"&{v}")
            elif isinstance(vt, s.Struct):
                enc_table(vt, m.kind)
                make = f"enc_{vt.name}(fbb, &{src})"
                pre.append(
                    f"  flatbuffers::Offset<{fb(vt)}> {v} = {f'{has} ? {make} : 0' if opt else make};\n"
                )
                args.append(v)
            elif isinstance(vt, s.Array):
                arr = f"{ns}::{fbs_array_name(vt)}"
                i = fresh()
                pre.append(
                    f"  {arr} {v};\n  for (size_t {i} = 0; {i} < {vt.n}; {i}++) {v}.mutable_v()->Mutate({i}, {src}.v[{i}]);\n"
                )
                args.append(f"&{v}")
            elif isinstance(vt, s.List):
                el, ek = vt.of, m.kind.element.kind
                i = fresh()
                if isinstance(el, s.Scalar):
                    ct = "uint8_t" if el.name == "bool" else _C_SCALAR[el.name]
                    pre.append(f"  auto {v} = fbb.CreateVector((const {ct} *){src}.v, {src}.n);\n")
                elif isinstance(el, s.Text):
                    pre.append(
                        f"  std::vector<flatbuffers::Offset<flatbuffers::String>> {v}s({src}.n);\n"
                        f"  for (size_t {i} = 0; {i} < {src}.n; {i}++) {v}s[{i}] = fbb.CreateString((const char *){src}.v[{i}].p, {src}.v[{i}].n);\n"
                        f"  auto {v} = fbb.CreateVector({v}s);\n"
                    )
                elif isinstance(el, s.Struct) and fbs_fixed(el):
                    pre.append(
                        f"  std::vector<{fb(el)}> {v}s({src}.n);\n"
                        f"  for (size_t {i} = 0; {i} < {src}.n; {i}++) {{\n"
                        + _indent(fixed_value(el, ek, f"{src}.v[{i}]", f"{v}s[{i}]"), 4)
                        + f"  }}\n  auto {v} = fbb.CreateVectorOfStructs({v}s);\n"
                    )
                elif isinstance(el, s.Struct):
                    enc_table(el, ek)
                    pre.append(
                        f"  std::vector<flatbuffers::Offset<{fb(el)}>> {v}s({src}.n);\n"
                        f"  for (size_t {i} = 0; {i} < {src}.n; {i}++) {v}s[{i}] = enc_{el.name}(fbb, &{src}.v[{i}]);\n"
                        f"  auto {v} = fbb.CreateVector({v}s);\n"
                    )
                else:
                    raise TypeError(el)
                args.append(v)
            else:
                raise TypeError(vt)
        enc_funcs.append(
            f"static flatbuffers::Offset<{fb(t)}> enc_{t.name}(flatbuffers::FlatBufferBuilder &fbb, const b_{k.cname} *x) {{\n"
            + "".join(pre)
            + f"  return {ns}::Create{t.name}(fbb{''.join(', ' + a for a in args)});\n}}\n"
        )

    # -- decode side: fold and tape through the accessors --
    def acc(t, fixed: bool) -> None:
        if t.name in done_acc:
            return
        done_acc.add(t.name)
        f, w = [], []
        ref = f"const {fb(t)} &x" if fixed else f"const {fb(t)} *x"
        dot = "." if fixed else "->"
        for name, ft in t.fields:
            get = f"x{dot}{name}()"
            if isinstance(ft, s.Opt):
                vt = ft.of
                if isinstance(vt, (s.Scalar, s.Enum)):
                    has, val = f"{get}.has_value()", f"{get}.value()"
                else:
                    has, val = f"({get} != nullptr)", get
                f.append(
                    f"  h = dr_fold(h, {has} ? 1u : 0u);\n  if ({has}) {{\n"
                    + _indent(fold_v(vt, val), 4)
                    + "  }\n"
                )
                w.append(
                    f"  dr_put_le(o, {has} ? 1u : 0u, 1);\n  if ({has}) {{\n"
                    + _indent(tape_v(vt, val), 4)
                    + "  }\n"
                )
            else:
                f.append(fold_v(ft, get, fixed=fixed))
                w.append(tape_v(ft, get, fixed=fixed))
        acc_funcs.append(
            f"static uint64_t fold_{t.name}(uint64_t h, {ref}) {{\n{''.join(f)}  return h;\n}}\n"
            f"static void tape_{t.name}(dr_out *o, {ref}) {{\n{''.join(w)}}}\n"
        )

    def fold_v(t, e: str, fixed: bool = False) -> str:
        if isinstance(t, s.Scalar):
            return "  " + _fold_scalar(t.name, e)
        if isinstance(t, s.Enum):
            return f"  h = dr_fold(h, (uint64_t){e});\n"
        if isinstance(t, s.Text):
            v = fresh("v")
            return f"  {{ const flatbuffers::String *{v} = {e}; h = {v} ? dr_fold_bytes(h, {v}->data(), {v}->size()) : dr_fold(h, ~0ULL); }}\n"
        if isinstance(t, s.Octets):
            v = fresh("v")
            return f"  {{ auto {v} = {e}; h = {v} ? dr_fold_bytes(h, {v}->data(), {v}->size()) : dr_fold(h, ~0ULL); }}\n"
        if isinstance(t, s.Struct):
            fx = fbs_fixed(t)
            acc(t, fx)
            if fx:
                return f"  h = fold_{t.name}(h, {'' if fixed else '*'}{e});\n"
            v = fresh("v")
            return f"  {{ auto {v} = {e}; h = {v} ? fold_{t.name}(h, {v}) : dr_fold(h, ~0ULL); }}\n"
        if isinstance(t, s.Array):
            i = fresh()
            arr = f"{e}" if fixed else f"{e}->v()"
            return f"  for (unsigned {i} = 0; {i} < {t.n}; {i}++) h = dr_fold(h, (uint64_t){arr}->Get({i}));\n"
        if isinstance(t, s.List):
            i, v = fresh(), fresh("v")
            inner = fold_v(t.of, f"{v}->Get({i})", fixed=False)
            return (
                f"  {{ auto {v} = {e};\n  if (!{v}) h = dr_fold(h, ~0ULL); else {{\n  h = dr_fold(h, (uint64_t){v}->size());\n"
                f"  for (flatbuffers::uoffset_t {i} = 0; {i} < {v}->size(); {i}++) {{\n{_indent(inner, 4)}  }}\n  }} }}\n"
            )
        raise TypeError(t)

    def tape_v(t, e: str, fixed: bool = False) -> str:
        if isinstance(t, s.Scalar):
            return "  " + _put_scalar(t.name, e)
        if isinstance(t, s.Enum):
            return f"  dr_put_le(o, (uint64_t){e}, 4);\n"
        if isinstance(t, s.Text):
            v = fresh("v")
            return f'  {{ const flatbuffers::String *{v} = {e}; dr_put_bytes(o, {v} ? {v}->data() : "", {v} ? {v}->size() : 0); }}\n'
        if isinstance(t, s.Octets):
            v = fresh("v")
            return f"  {{ auto {v} = {e}; dr_put_bytes(o, {v} ? {v}->data() : nullptr, {v} ? {v}->size() : 0); }}\n"
        if isinstance(t, s.Struct):
            fx = fbs_fixed(t)
            acc(t, fx)
            if fx:
                return f"  tape_{t.name}(o, {'' if fixed else '*'}{e});\n"
            v = fresh("v")
            return f"  {{ auto {v} = {e}; if ({v}) tape_{t.name}(o, {v}); }}\n"
        if isinstance(t, s.Array):
            i = fresh()
            arr = f"{e}" if fixed else f"{e}->v()"
            return f"  for (unsigned {i} = 0; {i} < {t.n}; {i}++) dr_put_le(o, (uint64_t){arr}->Get({i}), {_WIDTH.get(t.of.name, 4) if isinstance(t.of, s.Scalar) else 4});\n"
        if isinstance(t, s.List):
            i, v = fresh(), fresh("v")
            inner = tape_v(t.of, f"{v}->Get({i})", fixed=False)
            return (
                f"  {{ auto {v} = {e};\n  dr_put_le(o, {v} ? {v}->size() : 0, 4);\n"
                f"  if ({v}) for (flatbuffers::uoffset_t {i} = 0; {i} < {v}->size(); {i}++) {{\n{_indent(inner, 4)}  }}\n  }}\n"
            )
        raise TypeError(t)

    enc_table(root, cs.top)
    acc(root, False)
    R = root.name
    head = s.SELECT.get(dataset, ("",))[0]
    sel = _select(
        dataset,
        "fb_select",
        f"(fx_ref(D).{head}() ? fx_ref(D).{head}()->size() : 0u)",
        f"fx_ref(fx_ref(D).{head}()->Get((flatbuffers::uoffset_t)i))",
        lambda e, f: f"fx_ref(fx_ref({e}).{f}())",
    )
    if sel:  # a table's struct field is a pointer, a struct's a reference: one spelling for both
        sel = (
            "template <class T> static inline const T &fx_ref(const T &x) { return x; }\n"
            "template <class T> static inline const T &fx_ref(const T *x) { return *x; }\n" + sel
        )
    driver = f"""// IF-8: FlatBuffers (C++) on {dataset} -- emitted by bcir.compare.drivers.
#include <vector>
#include "driver.h"
#include "{cs.out.header_name}"
#include "{dataset}_generated.h"
static b_{cs.top.cname} V;
static flatbuffers::FlatBufferBuilder FBB(1 << 20);
static const {fb(root)} *D;
{cs.funcs}
{"".join(enc_funcs)}
{"".join(acc_funcs)}
static int fb_build(const uint8_t *tape, size_t n) {{
  dr_in r = {{tape, n, 0, 0}};
  build_{cs.top.cname}(&r, &V);
  return r.bad || r.pos != n;
}}
static int fb_encode(uint8_t *out, size_t cap, size_t *len) {{
  FBB.Clear();
  FBB.Finish(enc_{R}(FBB, &V));
  if (FBB.GetSize() > cap) return 1;
  memcpy(out, FBB.GetBufferPointer(), FBB.GetSize());
  *len = FBB.GetSize();
  return 0;
}}
static int fb_decode(const uint8_t *in, size_t n) {{
  flatbuffers::Verifier::Options opts;
  opts.max_tables = 100000000;
  opts.max_depth = 64;
  flatbuffers::Verifier v(in, n, opts);
  if (!v.VerifyBuffer<{fb(root)}>(nullptr)) return 1;
  D = flatbuffers::GetRoot<{fb(root)}>(in);
  return 0;
}}
static uint64_t fb_consume(void) {{ return fold_{R}(DR_FOLD_INIT, D); }}
static void fb_tape(dr_out *o) {{ tape_{R}(o, D); }}
{sel}int main(int argc, char **argv) {{
  dr_codec c = {{"flatbuffers", fb_build, fb_encode, fb_decode, fb_consume, fb_tape, {"fb_select" if sel else "NULL"}}};
  return dr_main(argc, argv, &c);
}}
"""
    return driver, {f"{dataset}.fbs": fbs(ns, root), **cs.files()}


# --- Cap'n Proto: capnpc-c++, built from the plain C structs ------------------------------------------


def _camel_up(name: str) -> str:
    c = idl.asn1_name(name)
    return c[:1].upper() + c[1:]


def capnp_source(dataset: str, ns: str = "rsb") -> tuple[str, dict]:
    """The Cap'n Proto driver for `dataset`. The encode builds a message from the plain C structs
    and writes it (`writeMessage`); the decode opens the buffer in place (`FlatArrayMessageReader`,
    the format's whole decode), and the consumption reads every field through the accessors."""
    import hashlib

    cs = CStruct(dataset, "b_")
    root = cs.root
    fresh = cs.fresh
    enc_funcs: list[str] = []
    acc_funcs: list[str] = []
    done_enc: set = set()
    done_acc: set = set()

    def cp(t) -> str:
        return f"{ns}::{t.name}"

    def set_into(t, k, src: str, b: str, setter: str, init: str) -> str:
        """Write the C value at `src` (C kind `k`) through builder `b`'s field."""
        if isinstance(t, s.Scalar):
            return f"  {b}.{setter}({src});\n"
        if isinstance(t, s.Enum):
            return f"  {b}.{setter}(static_cast<{cp(t)}>({src}));\n"
        if isinstance(t, s.Text):
            return f"  {{ auto v = {b}.{init}({src}.n); if ({src}.n) memcpy(v.begin(), {src}.p, {src}.n); }}\n"
        if isinstance(t, s.Octets):
            return f"  {b}.{setter}(capnp::Data::Reader({src}.p, {src}.n));\n"
        if isinstance(t, s.Struct):
            enc_struct(t, k)
            return f"  {{ auto v = {b}.{init}(); enc_{t.name}(v, &{src}); }}\n"
        if isinstance(t, (s.List, s.Array)):
            el, ek = t.of, k.element.kind
            i = fresh()
            if isinstance(el, s.Scalar):
                body = f"l.set({i}, {src}.v[{i}]);"
            elif isinstance(el, s.Enum):
                body = f"l.set({i}, static_cast<{cp(el)}>({src}.v[{i}]));"
            elif isinstance(el, s.Text):
                body = f"{{ auto v = l.init({i}, {src}.v[{i}].n); if ({src}.v[{i}].n) memcpy(v.begin(), {src}.v[{i}].p, {src}.v[{i}].n); }}"
            elif isinstance(el, s.Struct):
                enc_struct(el, ek)
                body = f"{{ auto v = l[{i}]; enc_{el.name}(v, &{src}.v[{i}]); }}"
            else:
                raise TypeError(el)
            return (
                f"  {{ auto l = {b}.{init}((unsigned){src}.n);\n"
                f"  for (unsigned {i} = 0; {i} < {src}.n; {i}++) {body}\n  }}\n"
            )
        raise TypeError(t)

    def enc_struct(t, k) -> None:
        if t.name in done_enc:
            return
        done_enc.add(t.name)
        body = []
        for name, ft in t.fields:
            m = cs.member(k, name)
            src, up = f"x->{m.field}", _camel_up(name)
            if isinstance(ft, s.Opt):
                vt = ft.of
                if idl.capnp_pointer(vt):
                    body.append(
                        f"  if (x->has_{m.field}) {{\n"
                        + _indent(set_into(vt, m.kind, src, "b", f"set{up}", f"init{up}"), 4)
                        + "  }\n"
                    )
                else:
                    body.append(
                        f"  if (x->has_{m.field}) {{\n"
                        + _indent(
                            set_into(vt, m.kind, src, f"b.get{up}()", "setSome", "initSome"), 4
                        )
                        + f"  }} else b.get{up}().setNone();\n"
                    )
            else:
                body.append(set_into(ft, m.kind, src, "b", f"set{up}", f"init{up}"))
        enc_funcs.append(
            f"static void enc_{t.name}({cp(t)}::Builder &b, const b_{k.cname} *x) {{\n{''.join(body)}}}\n"
        )

    def acc(t) -> None:
        if t.name in done_acc:
            return
        done_acc.add(t.name)
        f, w = [], []
        for name, ft in t.fields:
            up = _camel_up(name)
            if isinstance(ft, s.Opt):
                vt = ft.of
                if idl.capnp_pointer(vt):
                    has, val = f"x.has{up}()", f"x.get{up}()"
                else:
                    has, val = f"x.get{up}().isSome()", f"x.get{up}().getSome()"
                f.append(
                    f"  h = dr_fold(h, {has} ? 1u : 0u);\n  if ({has}) {{\n"
                    + _indent(fold_v(vt, val), 4)
                    + "  }\n"
                )
                w.append(
                    f"  dr_put_le(o, {has} ? 1u : 0u, 1);\n  if ({has}) {{\n"
                    + _indent(tape_v(vt, val), 4)
                    + "  }\n"
                )
            else:
                f.append(fold_v(ft, f"x.get{up}()"))
                w.append(tape_v(ft, f"x.get{up}()"))
        acc_funcs.append(
            f"static uint64_t fold_{t.name}(uint64_t h, {cp(t)}::Reader x) {{\n{''.join(f)}  return h;\n}}\n"
            f"static void tape_{t.name}(dr_out *o, {cp(t)}::Reader x) {{\n{''.join(w)}}}\n"
        )

    def fold_v(t, e: str) -> str:
        if isinstance(t, s.Scalar):
            return "  " + _fold_scalar(t.name, e)
        if isinstance(t, s.Enum):
            return f"  h = dr_fold(h, (uint64_t){e});\n"
        if isinstance(t, (s.Text, s.Octets)):
            v = fresh("v")
            return f"  {{ auto {v} = {e}; h = dr_fold_bytes(h, {v}.begin(), {v}.size()); }}\n"
        if isinstance(t, s.Struct):
            acc(t)
            return f"  h = fold_{t.name}(h, {e});\n"
        if isinstance(t, (s.List, s.Array)):
            i, v = fresh(), fresh("v")
            head = "" if isinstance(t, s.Array) else f"  h = dr_fold(h, (uint64_t){v}.size());\n"
            return (
                f"  {{ auto {v} = {e};\n{head}"
                f"  for (unsigned {i} = 0; {i} < {v}.size(); {i}++) {{\n{_indent(fold_v(t.of, f'{v}[{i}]'), 4)}  }}\n  }}\n"
            )
        raise TypeError(t)

    def tape_v(t, e: str) -> str:
        if isinstance(t, s.Scalar):
            return "  " + _put_scalar(t.name, e)
        if isinstance(t, s.Enum):
            return f"  dr_put_le(o, (uint64_t){e}, 4);\n"
        if isinstance(t, (s.Text, s.Octets)):
            v = fresh("v")
            return f"  {{ auto {v} = {e}; dr_put_bytes(o, {v}.begin(), {v}.size()); }}\n"
        if isinstance(t, s.Struct):
            acc(t)
            return f"  tape_{t.name}(o, {e});\n"
        if isinstance(t, (s.List, s.Array)):
            i, v = fresh(), fresh("v")
            head = "" if isinstance(t, s.Array) else f"  dr_put_le(o, {v}.size(), 4);\n"
            return (
                f"  {{ auto {v} = {e};\n{head}"
                f"  for (unsigned {i} = 0; {i} < {v}.size(); {i}++) {{\n{_indent(tape_v(t.of, f'{v}[{i}]'), 4)}  }}\n  }}\n"
            )
        raise TypeError(t)

    enc_struct(root, cs.top)
    acc(root)
    R = root.name
    file_id = int.from_bytes(hashlib.sha256(f"bcir-compare-{dataset}".encode()).digest()[:8], "big")
    head = _camel_up(s.SELECT.get(dataset, ("x",))[0])
    sel = _select(
        dataset,
        "cp_select",
        "L.size()",
        "L[(unsigned)i]",
        lambda e, f: f"{e}.get{_camel_up(f)}()",
        bind=f"  auto L = D.get{head}();\n",
    )
    driver = f"""// IF-8: Cap'n Proto (C++) on {dataset} -- emitted by bcir.compare.drivers.
#include <optional>
#include <capnp/message.h>
#include <capnp/serialize.h>
#include <kj/io.h>
#include "driver.h"
#include "{cs.out.header_name}"
#include "{dataset}.capnp.h"
static b_{cs.top.cname} V;
static size_t FIRST_WORDS = 1024;
static std::optional<capnp::FlatArrayMessageReader> READER;
static {cp(root)}::Reader D;
{cs.funcs}
{"".join(enc_funcs)}
{"".join(acc_funcs)}
static int cp_build(const uint8_t *tape, size_t n) {{
  dr_in r = {{tape, n, 0, 0}};
  build_{cs.top.cname}(&r, &V);
  FIRST_WORDS = n / 4 + 1024;
  return r.bad || r.pos != n;
}}
static int cp_encode(uint8_t *out, size_t cap, size_t *len) {{
  capnp::MallocMessageBuilder msg((unsigned)FIRST_WORDS);
  auto b = msg.initRoot<{cp(root)}>();
  enc_{R}(b, &V);
  if (capnp::computeSerializedSizeInWords(msg) * 8 > cap) return 1;
  kj::ArrayOutputStream os(kj::arrayPtr(out, cap));
  capnp::writeMessage(os, msg);
  *len = os.getArray().size();
  return 0;
}}
static int cp_decode(const uint8_t *in, size_t n) {{
  if (n % 8) return 1;
  capnp::ReaderOptions opts;
  opts.traversalLimitInWords = (uint64_t)n;  /* each word read once at most */
  opts.nestingLimit = 64;
  READER.emplace(kj::ArrayPtr<const capnp::word>((const capnp::word *)in, n / 8), opts);
  D = READER->getRoot<{cp(root)}>();
  return 0;
}}
static uint64_t cp_consume(void) {{ return fold_{R}(DR_FOLD_INIT, D); }}
static void cp_tape(dr_out *o) {{ tape_{R}(o, D); }}
{sel}int main(int argc, char **argv) {{
  dr_codec c = {{"capnp", cp_build, cp_encode, cp_decode, cp_consume, cp_tape, {"cp_select" if sel else "NULL"}}};
  return dr_main(argc, argv, &c);
}}
"""
    return driver, {f"{dataset}.capnp": idl.capnp(file_id, ns, root), **cs.files()}


# --- MessagePack (msgpack-c) and CBOR (tinycbor): schemaless, built from the plain C structs ------------
#
# Both carry a struct as an array of its fields in order (rmp-serde's and serde_cbor's packed form: the
# schema names the fields, so the octets need not), an option as nil/null or the value, an enum as its
# index, a list or a fixed array as an array, a list of u8 as a byte string, f32 as the format's 32-bit
# float. A decoded value whose shape is not the schema's poisons the fold (`bad`), so it cannot pass.

_MP_PACK = {
    "u8": "uint8", "u16": "uint16", "u32": "uint32", "u64": "uint64", "i8": "int8", "i16": "int16",
    "i32": "int32", "i64": "int64", "f32": "float", "f64": "double",
}  # fmt: skip


def msgpack_source(dataset: str) -> tuple[str, dict]:
    """The msgpack-c driver for `dataset`: `msgpack_pack_*` straight into the output (a write callback,
    so no second buffer), and `msgpack_unpack_next` into msgpack-c's object tree, consumed from it."""
    cs = CStruct(dataset, "b_")
    root = cs.root
    fresh = cs.fresh
    funcs: list[str] = []
    done: set = set()

    def pack(t, k, lv: str) -> str:
        if isinstance(t, s.Scalar):
            if t.name == "bool":
                return f"  if ({lv}) msgpack_pack_true(pk); else msgpack_pack_false(pk);\n"
            return f"  msgpack_pack_{_MP_PACK[t.name]}(pk, {lv});\n"
        if isinstance(t, s.Enum):
            return f"  msgpack_pack_uint32(pk, {lv});\n"
        if isinstance(t, s.Text):
            return (
                f"  msgpack_pack_str(pk, {lv}.n);\n  msgpack_pack_str_body(pk, {lv}.p, {lv}.n);\n"
            )
        if isinstance(t, s.Octets):
            return (
                f"  msgpack_pack_bin(pk, {lv}.n);\n  msgpack_pack_bin_body(pk, {lv}.p, {lv}.n);\n"
            )
        if isinstance(t, s.Struct):
            ensure(t, k)
            return f"  mp_{k.cname}(pk, &{lv});\n"
        if isinstance(t, (s.List, s.Array)):
            i = fresh()
            return (
                f"  msgpack_pack_array(pk, {lv}.n);\n  for (size_t {i} = 0; {i} < {lv}.n; {i}++) {{\n"
                + _indent(pack(t.of, k.element.kind, f"{lv}.v[{i}]"), 4)
                + "  }\n"
            )
        raise TypeError(t)

    def fold(t, o: str) -> str:
        """Fold the msgpack_object `o` as a value of `t` (and test its shape)."""
        if isinstance(t, s.Scalar):
            if t.name == "bool":
                return f"  if ({o}.type != MSGPACK_OBJECT_BOOLEAN) BAD = 1;\n  h = dr_fold(h, {o}.via.boolean ? 1u : 0u);\n"
            if t.name in ("f32", "f64"):
                want = "MSGPACK_OBJECT_FLOAT32" if t.name == "f32" else "MSGPACK_OBJECT_FLOAT64"
                cast = "(float)" if t.name == "f32" else ""
                return f"  if ({o}.type != {want}) BAD = 1;\n  " + _fold_scalar(
                    t.name, f"{cast}{o}.via.f64"
                )
            if t.name.startswith("u"):
                return f"  if ({o}.type != MSGPACK_OBJECT_POSITIVE_INTEGER) BAD = 1;\n  h = dr_fold(h, {o}.via.u64);\n"
            return (
                f"  if ({o}.type != MSGPACK_OBJECT_POSITIVE_INTEGER && {o}.type != MSGPACK_OBJECT_NEGATIVE_INTEGER) BAD = 1;\n"
                f"  h = dr_fold(h, {o}.type == MSGPACK_OBJECT_POSITIVE_INTEGER ? {o}.via.u64 : (uint64_t){o}.via.i64);\n"
            )
        if isinstance(t, s.Enum):
            return f"  if ({o}.type != MSGPACK_OBJECT_POSITIVE_INTEGER) BAD = 1;\n  h = dr_fold(h, {o}.via.u64);\n"
        if isinstance(t, s.Text):
            return f"  if ({o}.type != MSGPACK_OBJECT_STR) BAD = 1;\n  h = dr_fold_bytes(h, {o}.via.str.ptr, {o}.via.str.size);\n"
        if isinstance(t, s.Octets):
            return f"  if ({o}.type != MSGPACK_OBJECT_BIN) BAD = 1;\n  h = dr_fold_bytes(h, {o}.via.bin.ptr, {o}.via.bin.size);\n"
        if isinstance(t, s.Struct):
            return f"  h = fold_mp_{t.name}(h, &{o});\n"
        if isinstance(t, (s.List, s.Array)):
            i = fresh()
            head = (
                ""
                if isinstance(t, s.Array)
                else f"  h = dr_fold(h, (uint64_t){o}.via.array.size);\n"
            )
            size = (
                f"  if ({o}.type != MSGPACK_OBJECT_ARRAY"
                + (f" || {o}.via.array.size != {t.n}" if isinstance(t, s.Array) else "")
                + ") { BAD = 1; return h; }\n"
            )
            return (
                size
                + head
                + (
                    f"  for (uint32_t {i} = 0; {i} < {o}.via.array.size; {i}++) {{\n"
                    + _indent(fold(t.of, f"{o}.via.array.ptr[{i}]"), 4)
                    + "  }\n"
                )
            )
        raise TypeError(t)

    def tape(t, o: str) -> str:
        if isinstance(t, s.Scalar):
            if t.name == "bool":
                return f"  dr_put_le(o, {o}.via.boolean ? 1u : 0u, 1);\n"
            if t.name in ("f32", "f64"):
                return "  " + _put_scalar(
                    t.name, f"{'(float)' if t.name == 'f32' else ''}{o}.via.f64"
                )
            if t.name.startswith("u"):
                return f"  dr_put_le(o, {o}.via.u64, {_WIDTH[t.name]});\n"
            return f"  dr_put_le(o, {o}.type == MSGPACK_OBJECT_POSITIVE_INTEGER ? {o}.via.u64 : (uint64_t){o}.via.i64, {_WIDTH[t.name]});\n"
        if isinstance(t, s.Enum):
            return f"  dr_put_le(o, {o}.via.u64, 4);\n"
        if isinstance(t, s.Text):
            return f"  dr_put_bytes(o, {o}.via.str.ptr, {o}.via.str.size);\n"
        if isinstance(t, s.Octets):
            return f"  dr_put_bytes(o, {o}.via.bin.ptr, {o}.via.bin.size);\n"
        if isinstance(t, s.Struct):
            return f"  tape_mp_{t.name}(o, &{o});\n"
        if isinstance(t, (s.List, s.Array)):
            i = fresh()
            head = "" if isinstance(t, s.Array) else f"  dr_put_le(o, {o}.via.array.size, 4);\n"
            return head + (
                f"  for (uint32_t {i} = 0; {i} < {o}.via.array.size; {i}++) {{\n"
                + _indent(tape(t.of, f"{o}.via.array.ptr[{i}]"), 4)
                + "  }\n"
            )
        raise TypeError(t)

    def ensure(t, k) -> None:
        if t.name in done:
            return
        done.add(t.name)
        p, f, w = [f"  msgpack_pack_array(pk, {len(t.fields)});\n"], [], []
        f.append(
            f"  if (x->type != MSGPACK_OBJECT_ARRAY || x->via.array.size != {len(t.fields)}) {{ BAD = 1; return h; }}\n"
        )
        for n, (name, ft) in enumerate(t.fields):
            m = cs.member(k, name)
            lv, el = f"x->{m.field}", f"x->via.array.ptr[{n}]"
            if isinstance(ft, s.Opt):
                p.append(
                    f"  if (x->has_{m.field}) {{\n"
                    + _indent(pack(ft.of, m.kind, lv), 4)
                    + "  } else msgpack_pack_nil(pk);\n"
                )
                f.append(
                    f"  h = dr_fold(h, {el}.type != MSGPACK_OBJECT_NIL);\n  if ({el}.type != MSGPACK_OBJECT_NIL) {{\n"
                    + _indent(fold(ft.of, el), 4)
                    + "  }\n"
                )
                w.append(
                    f"  dr_put_le(o, {el}.type != MSGPACK_OBJECT_NIL, 1);\n  if ({el}.type != MSGPACK_OBJECT_NIL) {{\n"
                    + _indent(tape(ft.of, el), 4)
                    + "  }\n"
                )
            else:
                p.append(pack(ft, m.kind, lv))
                f.append(fold(ft, el))
                w.append(tape(ft, el))
        funcs.append(
            f"static void mp_{k.cname}(msgpack_packer *pk, const b_{k.cname} *x) {{\n{''.join(p)}}}\n"
            f"static uint64_t fold_mp_{t.name}(uint64_t h, const msgpack_object *x) {{\n{''.join(f)}  return h;\n}}\n"
            f"static void tape_mp_{t.name}(dr_out *o, const msgpack_object *x) {{\n{''.join(w)}}}\n"
        )

    protos = []
    for t in s.structs(root):
        if isinstance(t, s.Struct):
            protos.append(
                f"static uint64_t fold_mp_{t.name}(uint64_t h, const msgpack_object *x);\n"
                f"static void tape_mp_{t.name}(dr_out *o, const msgpack_object *x);\n"
            )
    ensure(root, cs.top)
    R, C = root.name, cs.top.cname
    driver = f"""/* IF-8: MessagePack (msgpack-c) on {dataset} -- emitted by bcir.compare.drivers. */
#include <msgpack.h>
#include "driver.h"
#include "{cs.out.header_name}"
static b_{C} V;
static int BAD;
typedef struct {{ uint8_t *p; size_t n, cap; }} mp_sink;
static int mp_write(void *data, const char *buf, size_t len) {{
  mp_sink *s = (mp_sink *)data;
  if (len > s->cap - s->n) return -1;
  memcpy(s->p + s->n, buf, len);
  s->n += len;
  return 0;
}}
static msgpack_unpacked U;
static int U_LIVE;
{"".join(protos)}
{cs.funcs}
{"".join(funcs)}
static int mp_build(const uint8_t *tape, size_t n) {{
  dr_in r = {{tape, n, 0, 0}};
  build_{C}(&r, &V);
  return r.bad || r.pos != n;
}}
static int mp_encode(uint8_t *out, size_t cap, size_t *len) {{
  mp_sink s = {{out, 0, cap}};
  msgpack_packer pk;
  msgpack_packer_init(&pk, &s, mp_write);
  mp_{C}(&pk, &V);
  *len = s.n;
  return 0;
}}
static int mp_decode(const uint8_t *in, size_t n) {{
  size_t off = 0;
  if (U_LIVE) msgpack_unpacked_destroy(&U);
  msgpack_unpacked_init(&U);
  U_LIVE = 1;
  if (msgpack_unpack_next(&U, (const char *)in, n, &off) != MSGPACK_UNPACK_SUCCESS || off != n) return 1;
  return 0;
}}
static uint64_t mp_consume(void) {{
  uint64_t h;
  BAD = 0;
  h = fold_mp_{R}(DR_FOLD_INIT, &U.data);
  return BAD ? ~h : h;
}}
static void mp_tape(dr_out *o) {{ tape_mp_{R}(o, &U.data); }}
int main(int argc, char **argv) {{
  dr_codec c = {{"msgpack", mp_build, mp_encode, mp_decode, mp_consume, mp_tape, NULL}};
  return dr_main(argc, argv, &c);
}}
"""
    return driver, cs.files()


def tinycbor_source(dataset: str) -> tuple[str, dict]:
    """The tinycbor driver for `dataset`: `cbor_encode_*` into the output with definite lengths, and
    a parse that is the consumption itself (tinycbor builds no tree: the decode opens the parser, and
    the fold walks every item, as a streaming reader must)."""
    cs = CStruct(dataset, "b_")
    root = cs.root
    fresh = cs.fresh
    funcs: list[str] = []
    done: set = set()

    def enc(t, k, lv: str, e: str) -> str:
        chk = "  if (err) return err;\n"
        if isinstance(t, s.Scalar):
            if t.name == "bool":
                return f"  err |= cbor_encode_boolean({e}, {lv});\n"
            if t.name == "f32":
                return f"  err |= cbor_encode_float({e}, {lv});\n"
            if t.name == "f64":
                return f"  err |= cbor_encode_double({e}, {lv});\n"
            if t.name.startswith("u"):
                return f"  err |= cbor_encode_uint({e}, {lv});\n"
            return f"  err |= cbor_encode_int({e}, {lv});\n"
        if isinstance(t, s.Enum):
            return f"  err |= cbor_encode_uint({e}, {lv});\n"
        if isinstance(t, s.Text):
            return f"  err |= cbor_encode_text_string({e}, (const char *){lv}.p, {lv}.n);\n"
        if isinstance(t, s.Octets):
            return f"  err |= cbor_encode_byte_string({e}, {lv}.p, {lv}.n);\n"
        if isinstance(t, s.Struct):
            ensure(t, k)
            return f"  err |= cb_{k.cname}({e}, &{lv});\n"
        if isinstance(t, (s.List, s.Array)):
            i, a = fresh(), fresh("a")
            return (
                f"  {{ CborEncoder {a};\n  err |= cbor_encoder_create_array({e}, &{a}, {lv}.n);\n"
                f"  for (size_t {i} = 0; {i} < {lv}.n; {i}++) {{\n"
                + _indent(enc(t.of, k.element.kind, f"{lv}.v[{i}]", f"&{a}"), 4)
                + f"  }}\n  err |= cbor_encoder_close_container({e}, &{a}); }}\n"
                + chk
            )
        raise TypeError(t)

    def walk(t, it: str, mode: str) -> str:
        """Read one item at `it` (a CborValue *), fold or tape it, and advance."""
        if isinstance(t, s.Scalar):
            if t.name == "bool":
                get = f"  {{ bool v = 0; if (cbor_value_get_boolean({it}, &v)) BAD = 1;\n"
                use = "h = dr_fold(h, v);" if mode == "f" else "dr_put_le(o, v, 1);"
            elif t.name in ("f32", "f64"):
                ct, fn = (
                    ("float", "cbor_value_get_float")
                    if t.name == "f32"
                    else ("double", "cbor_value_get_double")
                )
                get = f"  {{ {ct} v = 0; if ({fn}({it}, &v)) BAD = 1;\n"
                use = (
                    _fold_scalar(t.name, "v").strip()
                    if mode == "f"
                    else _put_scalar(t.name, "v").strip()
                )
            elif t.name.startswith("u"):
                get = f"  {{ uint64_t v = 0; if (!cbor_value_is_unsigned_integer({it}) || cbor_value_get_uint64({it}, &v)) BAD = 1;\n"
                use = "h = dr_fold(h, v);" if mode == "f" else f"dr_put_le(o, v, {_WIDTH[t.name]});"
            else:
                get = f"  {{ int64_t v = 0; if (cbor_value_get_int64_checked({it}, &v)) BAD = 1;\n"
                use = (
                    "h = dr_fold(h, (uint64_t)v);"
                    if mode == "f"
                    else f"dr_put_le(o, (uint64_t)v, {_WIDTH[t.name]});"
                )
            return get + f"  {use}\n  if (cbor_value_advance_fixed({it})) BAD = 1; }}\n"
        if isinstance(t, s.Enum):
            use = "h = dr_fold(h, v);" if mode == "f" else "dr_put_le(o, v, 4);"
            return f"  {{ uint64_t v = 0; if (!cbor_value_is_unsigned_integer({it}) || cbor_value_get_uint64({it}, &v)) BAD = 1;\n  {use}\n  if (cbor_value_advance_fixed({it})) BAD = 1; }}\n"
        if isinstance(t, (s.Text, s.Octets)):
            is_ = (
                "cbor_value_is_text_string"
                if isinstance(t, s.Text)
                else "cbor_value_is_byte_string"
            )
            use = "h = dr_fold_bytes(h, p, n);" if mode == "f" else "dr_put_bytes(o, p, n);"
            # tinycbor 0.6's chunk iteration: begin, the one chunk a definite string has, and finish,
            # which moves `it` past the string -- no octet copied
            return (
                f"  {{ const void *p = NULL; size_t n = 0;\n"
                f"  if (!{is_}({it}) || !cbor_value_is_length_known({it}) || cbor_value_begin_string_iteration({it})\n"
                f"      || _cbor_value_get_string_chunk({it}, &p, &n, {it}) || cbor_value_finish_string_iteration({it})) {{ BAD = 1; n = 0; }}\n"
                f"  if (p == NULL) n = 0;\n"
                f"  {use} }}\n"
            )
        if isinstance(t, s.Struct):
            return f"  h_or_none(walk_{mode}_{t.name}({'h, ' if mode == 'f' else 'o, '}{it}));\n"
        if isinstance(t, (s.List, s.Array)):
            i, c = fresh(), fresh("c")
            head = ""
            if not isinstance(t, s.Array):
                head = "  h = dr_fold(h, len);\n" if mode == "f" else "  dr_put_le(o, len, 4);\n"
            exact = f" || len != {t.n}" if isinstance(t, s.Array) else ""
            return (
                f"  {{ size_t len = 0; CborValue {c};\n"
                f"  if (!cbor_value_is_array({it}) || cbor_value_get_array_length({it}, &len){exact} || cbor_value_enter_container({it}, &{c})) {{ BAD = 1; return {'h' if mode == 'f' else ''}; }}\n"
                + head
                + f"  for (size_t {i} = 0; {i} < len && !BAD; {i}++) {{\n"
                + _indent(walk(t.of, f"&{c}", mode), 4)
                + f"  }}\n  if (!BAD && cbor_value_leave_container({it}, &{c})) BAD = 1; }}\n"
            )
        raise TypeError(t)

    def ensure(t, k) -> None:
        if t.name in done:
            return
        done.add(t.name)
        body = [
            f"  CborEncoder a;\n  CborError err = cbor_encoder_create_array(e, &a, {len(t.fields)});\n"
        ]
        fw = {}
        for mode in ("f", "t"):
            ret = "h" if mode == "f" else ""
            fw[mode] = [
                f"  size_t len = 0; CborValue c;\n"
                f"  if (!cbor_value_is_array(it) || cbor_value_get_array_length(it, &len) || len != {len(t.fields)} || cbor_value_enter_container(it, &c)) {{ BAD = 1; return {ret}; }}\n"
            ]
        for name, ft in t.fields:
            m = cs.member(k, name)
            lv = f"x->{m.field}"
            if isinstance(ft, s.Opt):
                body.append(
                    f"  if (x->has_{m.field}) {{\n"
                    + _indent(enc(ft.of, m.kind, lv, "&a"), 4)
                    + "  } else err |= cbor_encode_null(&a);\n"
                )
                for mode in ("f", "t"):
                    flag = (
                        "h = dr_fold(h, !cbor_value_is_null(&c));"
                        if mode == "f"
                        else "dr_put_le(o, !cbor_value_is_null(&c), 1);"
                    )
                    fw[mode].append(
                        f"  {flag}\n  if (cbor_value_is_null(&c)) {{ if (cbor_value_advance_fixed(&c)) BAD = 1; }} else {{\n"
                        + _indent(walk(ft.of, "&c", mode), 4)
                        + "  }\n"
                    )
            else:
                body.append(enc(ft, m.kind, lv, "&a"))
                for mode in ("f", "t"):
                    fw[mode].append(walk(ft, "&c", mode))
        body.append("  err |= cbor_encoder_close_container(e, &a);\n  return err;\n")
        funcs.append(
            f"static CborError cb_{k.cname}(CborEncoder *e, const b_{k.cname} *x) {{\n{''.join(body)}}}\n"
        )
        fw["f"].append("  if (!BAD && cbor_value_leave_container(it, &c)) BAD = 1;\n  return h;\n")
        fw["t"].append("  if (!BAD && cbor_value_leave_container(it, &c)) BAD = 1;\n")
        funcs.append(
            f"static uint64_t walk_f_{t.name}(uint64_t h, CborValue *it) {{\n{''.join(fw['f'])}}}\n"
        )
        funcs.append(
            f"static void walk_t_{t.name}(dr_out *o, CborValue *it) {{\n{''.join(fw['t'])}}}\n"
        )

    protos = []
    for t in s.structs(root):
        if isinstance(t, s.Struct):
            protos.append(
                f"static uint64_t walk_f_{t.name}(uint64_t h, CborValue *it);\n"
                f"static void walk_t_{t.name}(dr_out *o, CborValue *it);\n"
            )
    ensure(root, cs.top)
    R, C = root.name, cs.top.cname
    src = "".join(funcs)
    # a nested struct's walk: in fold mode it returns the new hash, in tape mode it writes
    src = src.replace("h_or_none(walk_f_", "h = (walk_f_").replace("h_or_none(walk_t_", "(walk_t_")
    driver = f"""/* IF-8: CBOR (tinycbor) on {dataset} -- emitted by bcir.compare.drivers. */
#include <cbor.h>
#include "driver.h"
#include "{cs.out.header_name}"
static b_{C} V;
static int BAD;
static CborParser PARSER;
static CborValue IT;
static const uint8_t *IN;
static size_t IN_N;
{"".join(protos)}
{cs.funcs}
{src}
static int cb_build(const uint8_t *tape, size_t n) {{
  dr_in r = {{tape, n, 0, 0}};
  build_{C}(&r, &V);
  return r.bad || r.pos != n;
}}
static int cb_encode(uint8_t *out, size_t cap, size_t *len) {{
  CborEncoder e;
  CborError err;
  cbor_encoder_init(&e, out, cap, 0);
  err = cb_{C}(&e, &V);
  if (err) return (int)err;
  *len = cbor_encoder_get_buffer_size(&e, out);
  return 0;
}}
static int cb_decode(const uint8_t *in, size_t n) {{
  IN = in;
  IN_N = n;
  return cbor_parser_init(in, n, 0, &PARSER, &IT) != CborNoError;
}}
static uint64_t cb_consume(void) {{
  CborValue it;
  uint64_t h;
  BAD = 0;
  cbor_parser_init(IN, IN_N, 0, &PARSER, &it);
  h = walk_f_{R}(DR_FOLD_INIT, &it);
  if (!BAD && !cbor_value_at_end(&it)) BAD = 1;
  return BAD ? ~h : h;
}}
static void cb_tape(dr_out *o) {{
  CborValue it;
  cbor_parser_init(IN, IN_N, 0, &PARSER, &it);
  walk_t_{R}(o, &it);
}}
int main(int argc, char **argv) {{
  dr_codec c = {{"cbor", cb_build, cb_encode, cb_decode, cb_consume, cb_tape, NULL}};
  return dr_main(argc, argv, &c);
}}
"""
    return driver, cs.files()


# --- XDR: rpcgen's C types and routines, over libtirpc ---------------------------------------------------

_XDR_CT = {
    "bool": "bool_t", "u8": "u_int", "u16": "u_int", "u32": "u_int", "u64": "u_quad_t", "i8": "int",
    "i16": "int", "i32": "int", "i64": "quad_t", "f32": "float", "f64": "double",
}  # fmt: skip


def xdr_source(dataset: str) -> tuple[str, dict]:
    """The XDR driver for `dataset`. rpcgen's C structs are XDR's own values (as a message object is
    Protocol Buffers'), built from the tape untimed; the encode is `xdr_<Root>` over an `xdrmem`
    stream into the output, and the decode the same over the input, which allocates as rpcgen's
    routines do (the previous decode's value freed first, `xdr_free`, inside the timed call)."""
    root = s.root(dataset)
    fresh = _Counter()
    funcs: list[str] = []
    done: set = set()

    def ct(t) -> str:
        if isinstance(t, s.Scalar):
            return _XDR_CT[t.name]
        if isinstance(t, s.Text):
            return "Text"
        if isinstance(t, s.Octets):
            return "Bytes"
        return t.name

    def build(t, lv: str) -> str:
        if isinstance(t, s.Scalar):
            return f"  {lv} = ({ct(t)}){_read_scalar(t.name)};\n"
        if isinstance(t, s.Enum):
            return f"  {lv} = ({t.name})dr_u32(r);\n"
        if isinstance(t, s.Text):
            return (
                f"  {{ size_t n; const uint8_t *p = dr_bytes(r, &n); char *z = (char *)dr_alloc(n + 1, 1);\n"
                f"  if (p) memcpy(z, p, n); {lv} = z; }}\n"
            )
        if isinstance(t, s.Octets):
            return f"  {{ size_t n; const uint8_t *p = dr_bytes(r, &n); {lv}.Bytes_len = (u_int)n; {lv}.Bytes_val = (char *)p; }}\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  build_{t.name}(r, &{lv});\n"
        raise TypeError(t)

    def fold(t, e: str) -> str:
        if isinstance(t, s.Scalar):
            return "  " + _fold_scalar(t.name, e)
        if isinstance(t, s.Enum):
            return f"  h = dr_fold(h, (uint64_t){e});\n"
        if isinstance(t, s.Text):
            return f"  h = dr_fold_bytes(h, {e}, strlen({e}));\n"
        if isinstance(t, s.Octets):
            return f"  h = dr_fold_bytes(h, {e}.Bytes_val, {e}.Bytes_len);\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  h = fold_{t.name}(h, &{e});\n"
        raise TypeError(t)

    def tape(t, e: str) -> str:
        if isinstance(t, s.Scalar):
            if t.name.startswith("u") or t.name.startswith("i") or t.name == "bool":
                return f"  dr_put_le(o, (uint64_t){e}, {_WIDTH[t.name]});\n"
            return "  " + _put_scalar(t.name, e)
        if isinstance(t, s.Enum):
            return f"  dr_put_le(o, (uint64_t){e}, 4);\n"
        if isinstance(t, s.Text):
            return f"  dr_put_bytes(o, {e}, strlen({e}));\n"
        if isinstance(t, s.Octets):
            return f"  dr_put_bytes(o, {e}.Bytes_val, {e}.Bytes_len);\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  tape_{t.name}(o, &{e});\n"
        raise TypeError(t)

    def ensure(t) -> None:
        if t.name in done:
            return
        done.add(t.name)
        b, f, w = [], [], []
        for name, ft in t.fields:
            lv = f"x->{name}"
            if isinstance(ft, s.Opt):
                b.append(
                    f"  if (dr_bool(r)) {{\n    {lv} = ({ct(ft.of)} *)dr_alloc(1, sizeof *{lv});\n"
                    + _indent(build(ft.of, f"(*{lv})"), 4)
                    + "  }\n"
                )
                f.append(
                    f"  h = dr_fold(h, {lv} != NULL);\n  if ({lv}) {{\n"
                    + _indent(fold(ft.of, f"(*{lv})"), 4)
                    + "  }\n"
                )
                w.append(
                    f"  dr_put_le(o, {lv} != NULL, 1);\n  if ({lv}) {{\n"
                    + _indent(tape(ft.of, f"(*{lv})"), 4)
                    + "  }\n"
                )
            elif isinstance(ft, s.List):
                i = fresh()
                L, Vv = f"{lv}.{name}_len", f"{lv}.{name}_val"
                b.append(
                    f"  {L} = dr_u32(r);\n  {Vv} = ({ct(ft.of)} *)dr_alloc({L}, sizeof *{Vv});\n"
                    f"  for (u_int {i} = 0; {i} < {L} && !r->bad; {i}++) {{\n"
                    + _indent(build(ft.of, f"{Vv}[{i}]"), 4)
                    + "  }\n"
                )
                f.append(
                    f"  h = dr_fold(h, (uint64_t){L});\n  for (u_int {i} = 0; {i} < {L}; {i}++) {{\n"
                    + _indent(fold(ft.of, f"{Vv}[{i}]"), 4)
                    + "  }\n"
                )
                w.append(
                    f"  dr_put_le(o, {L}, 4);\n  for (u_int {i} = 0; {i} < {L}; {i}++) {{\n"
                    + _indent(tape(ft.of, f"{Vv}[{i}]"), 4)
                    + "  }\n"
                )
            elif isinstance(ft, s.Array):
                i = fresh()
                b.append(
                    f"  for (unsigned {i} = 0; {i} < {ft.n}; {i}++) {{\n"
                    + _indent(build(ft.of, f"{lv}[{i}]"), 4)
                    + "  }\n"
                )
                f.append(
                    f"  for (unsigned {i} = 0; {i} < {ft.n}; {i}++) {{\n"
                    + _indent(fold(ft.of, f"{lv}[{i}]"), 4)
                    + "  }\n"
                )
                w.append(
                    f"  for (unsigned {i} = 0; {i} < {ft.n}; {i}++) {{\n"
                    + _indent(tape(ft.of, f"{lv}[{i}]"), 4)
                    + "  }\n"
                )
            else:
                b.append(build(ft, lv))
                f.append(fold(ft, lv))
                w.append(tape(ft, lv))
        funcs.append(
            f"static void build_{t.name}(dr_in *r, {t.name} *x) {{\n{''.join(b)}}}\n"
            f"static uint64_t fold_{t.name}(uint64_t h, const {t.name} *x) {{\n{''.join(f)}  return h;\n}}\n"
            f"static void tape_{t.name}(dr_out *o, const {t.name} *x) {{\n{''.join(w)}}}\n"
        )

    ensure(root)
    R = root.name
    driver = f"""/* IF-8: XDR (rpcgen over libtirpc) on {dataset} -- emitted by bcir.compare.drivers. */
#include <rpc/rpc.h>
#include "driver.h"
#include "{dataset}_xdr.h"
static {R} V, D;
static int D_LIVE;
{"".join(funcs)}
static int x_build(const uint8_t *tape, size_t n) {{
  dr_in r = {{tape, n, 0, 0}};
  build_{R}(&r, &V);
  return r.bad || r.pos != n;
}}
static int x_encode(uint8_t *out, size_t cap, size_t *len) {{
  XDR x;
  xdrmem_create(&x, (char *)out, (u_int)cap, XDR_ENCODE);
  if (!xdr_{R}(&x, &V)) return 1;
  *len = xdr_getpos(&x);
  return 0;
}}
static int x_decode(const uint8_t *in, size_t n) {{
  XDR x;
  if (D_LIVE) xdr_free((xdrproc_t)xdr_{R}, (char *)&D);
  memset(&D, 0, sizeof D);
  D_LIVE = 1;
  xdrmem_create(&x, (char *)in, (u_int)n, XDR_DECODE);
  if (!xdr_{R}(&x, &D)) return 1;
  return xdr_getpos(&x) == n ? 0 : 1;
}}
static uint64_t x_consume(void) {{ return fold_{R}(DR_FOLD_INIT, &D); }}
static void x_tape(dr_out *o) {{ tape_{R}(o, &D); }}
int main(int argc, char **argv) {{
  dr_codec c = {{"xdr", x_build, x_encode, x_decode, x_consume, x_tape, NULL}};
  return dr_main(argc, argv, &c);
}}
"""
    from . import idl as _idl

    return driver, {f"{dataset}_xdr.x": _idl.xdr(root)}


# --- JSON: yyjson (write and read) and simdjson (read), in serde_json's shape ---------------------------
#
# A struct is an object of its Rust field names, a tuple an array, an option null or the value, an enum
# its variant's name, a list or a fixed array an array, a list of u8 an array of numbers, f32 written as
# the shortest decimal that reads back to it (yyjson_mut_float). The fields are looked up by name, as any
# reader of JSON must: an object's members have no order (RFC 8259 4).


def _is_tuple(t) -> bool:
    return isinstance(t, s.Struct) and all(n == f"e{i}" for i, (n, _f) in enumerate(t.fields))


def json_source(dataset: str, reader: str) -> tuple[str, dict]:
    """The JSON driver for `dataset`: yyjson writes from the plain C structs; `reader` ("yyjson" or
    "simdjson") reads into its document and the fold consumes it. simdjson writes nothing, so its
    driver's encode is yyjson's and the harness times simdjson's decode alone."""
    cs = CStruct(dataset, "b_")
    root = cs.root
    fresh = cs.fresh
    wfuncs: list[str] = []
    rfuncs: list[str] = []
    wdone: set = set()
    rdone: set = set()
    simd = reader == "simdjson"

    def wval(t, k, lv: str) -> str:
        """An expression: the yyjson_mut_val of the C value at `lv`."""
        if isinstance(t, s.Scalar):
            if t.name == "bool":
                return f"yyjson_mut_bool(d, {lv})"
            if t.name == "f32":
                return f"yyjson_mut_float(d, {lv})"
            if t.name == "f64":
                return f"yyjson_mut_double(d, {lv})"
            return f"yyjson_mut_{'uint' if t.name.startswith('u') else 'sint'}(d, {lv})"
        if isinstance(t, s.Enum):
            names = ", ".join(f'"{v}"' for v in t.variants)
            return f"yyjson_mut_str(d, (const char *[]){{{names}}}[{lv}])"
        if isinstance(t, s.Text):
            return f"yyjson_mut_strn(d, (const char *){lv}.p, {lv}.n)"
        if isinstance(t, s.Struct):
            wensure(t, k)
            return f"jw_{k.cname}(d, &{lv})"
        if isinstance(t, (s.List, s.Array, s.Octets)):
            return f"jw_list_{wlist(t, k)}(d, &{lv})"
        raise TypeError(t)

    lists: dict = {}

    def wlist(t, k) -> str:
        key = k.cname if not isinstance(t, s.Octets) else "octets"
        if key in lists:
            return lists[key]
        name = f"{len(lists)}"
        lists[key] = name
        if isinstance(t, s.Octets):
            wfuncs.append(
                f"static yyjson_mut_val *jw_list_{name}(yyjson_mut_doc *d, const b_octets *x) {{\n"
                f"  yyjson_mut_val *a = yyjson_mut_arr(d);\n"
                f"  for (size_t i = 0; i < x->n; i++) yyjson_mut_arr_append(a, yyjson_mut_uint(d, x->p[i]));\n  return a;\n}}\n"
            )
        else:
            inner = wval(t.of, k.element.kind, "x->v[i]")
            wfuncs.append(
                f"static yyjson_mut_val *jw_list_{name}(yyjson_mut_doc *d, const b_{k.cname} *x) {{\n"
                f"  yyjson_mut_val *a = yyjson_mut_arr(d);\n"
                f"  for (size_t i = 0; i < x->n; i++) yyjson_mut_arr_append(a, {inner});\n  return a;\n}}\n"
            )
        return name

    def wensure(t, k) -> None:
        if k.cname in wdone:
            return
        wdone.add(k.cname)
        body = []
        tup = _is_tuple(t)
        body.append(f"  yyjson_mut_val *o = yyjson_mut_{'arr' if tup else 'obj'}(d);\n")
        for name, ft in t.fields:
            m = cs.member(k, name)
            lv = f"x->{m.field}"
            v = (
                f"x->has_{m.field} ? {wval(ft.of, m.kind, lv)} : yyjson_mut_null(d)"
                if isinstance(ft, s.Opt)
                else wval(ft, m.kind, lv)
            )
            if tup:
                body.append(f"  yyjson_mut_arr_append(o, {v});\n")
            else:
                body.append(f'  yyjson_mut_obj_add_val(d, o, "{name}", {v});\n')
        wfuncs.append(
            f"static yyjson_mut_val *jw_{k.cname}(yyjson_mut_doc *d, const b_{k.cname} *x) {{\n"
            + "".join(body)
            + "  return o;\n}\n"
        )

    # -- the readers: fold (mode f) and tape (mode t) from the reader's document --
    def rval(t, v: str, mode: str) -> str:
        if simd:
            return rval_simd(t, v, mode)
        if isinstance(t, s.Scalar):
            if t.name == "bool":
                get = f"  if (!yyjson_is_bool({v})) BAD = 1;\n"
                x = f"yyjson_get_bool({v})"
                return get + (
                    "  h = dr_fold(h, " + x + ");\n"
                    if mode == "f"
                    else f"  dr_put_le(o, {x}, 1);\n"
                )
            if t.name in ("f32", "f64"):
                get = f"  if (!yyjson_is_num({v})) BAD = 1;\n"
                x = f"{'(float)' if t.name == 'f32' else ''}yyjson_get_num({v})"
                return get + (
                    "  " + _fold_scalar(t.name, x) if mode == "f" else "  " + _put_scalar(t.name, x)
                )
            if t.name.startswith("u"):
                get = f"  if (!yyjson_is_uint({v})) BAD = 1;\n"
                x = f"yyjson_get_uint({v})"
            else:
                get = f"  if (!yyjson_is_int({v})) BAD = 1;\n"
                x = f"(yyjson_is_sint({v}) ? (uint64_t)yyjson_get_sint({v}) : yyjson_get_uint({v}))"
            return get + (
                f"  h = dr_fold(h, {x});\n"
                if mode == "f"
                else f"  dr_put_le(o, {x}, {_WIDTH[t.name]});\n"
            )
        if isinstance(t, s.Enum):
            names = ", ".join(f'"{n}"' for n in t.variants)
            look = (
                f"  {{ static const char *const N[] = {{{names}}}; uint64_t e = ~0ULL;\n"
                f"  for (unsigned q = 0; q < {len(t.variants)}; q++) if (yyjson_equals_str({v}, N[q])) e = q;\n"
                f"  if (e == ~0ULL) BAD = 1;\n"
            )
            return look + (
                "  h = dr_fold(h, e); }\n" if mode == "f" else "  dr_put_le(o, e, 4); }\n"
            )
        if isinstance(t, s.Text):
            x = f"yyjson_get_str({v}), yyjson_get_len({v})"
            return f"  if (!yyjson_is_str({v})) BAD = 1;\n" + (
                f"  h = dr_fold_bytes(h, {x});\n" if mode == "f" else f"  dr_put_bytes(o, {x});\n"
            )
        if isinstance(t, s.Struct):
            rensure(t)
            return (
                f"  h = jr_f_{t.name}(h, {v});\n" if mode == "f" else f"  jr_t_{t.name}(o, {v});\n"
            )
        if isinstance(t, (s.List, s.Array, s.Octets)):
            el = U8 if isinstance(t, s.Octets) else t.of
            i, it, e = fresh(), fresh("it"), fresh("e")
            head = (
                ""
                if isinstance(t, s.Array)
                else (
                    f"  h = dr_fold(h, (uint64_t)yyjson_arr_size({v}));\n"
                    if mode == "f"
                    else f"  dr_put_le(o, yyjson_arr_size({v}), 4);\n"
                )
            )
            if isinstance(t, s.Octets):
                # a list of u8 is folded and taped as a byte string: gather it first
                return (
                    f"  {{ if (!yyjson_is_arr({v})) {{ BAD = 1; }} else {{\n  size_t n = yyjson_arr_size({v}); uint8_t *b = (uint8_t *)malloc(n ? n : 1);\n"
                    f"  yyjson_arr_iter {it} = yyjson_arr_iter_with({v}); yyjson_val *{e}; size_t {i} = 0;\n"
                    f"  while (({e} = yyjson_arr_iter_next(&{it}))) {{ if (!yyjson_is_uint({e}) || yyjson_get_uint({e}) > 255) BAD = 1; b[{i}++] = (uint8_t)yyjson_get_uint({e}); }}\n"
                    + (
                        "  h = dr_fold_bytes(h, b, n);\n"
                        if mode == "f"
                        else "  dr_put_bytes(o, b, n);\n"
                    )
                    + "  free(b); } }\n"
                )
            exact = f" || yyjson_arr_size({v}) != {t.n}" if isinstance(t, s.Array) else ""
            return (
                f"  if (!yyjson_is_arr({v}){exact}) BAD = 1; else {{\n"
                + head
                + f"  yyjson_arr_iter {it} = yyjson_arr_iter_with({v}); yyjson_val *{e};\n"
                + f"  while (({e} = yyjson_arr_iter_next(&{it}))) {{\n"
                + _indent(rval(el, e, mode), 4)
                + "  }\n  }\n"
            )
        raise TypeError(t)

    def rval_simd(t, v: str, mode: str) -> str:
        """The same over simdjson's DOM (`simdjson::dom::element v`)."""
        if isinstance(t, s.Scalar):
            if t.name == "bool":
                return f"  {{ bool x = false; if ({v}.get_bool().get(x)) BAD = 1;\n" + (
                    "  h = dr_fold(h, x); }\n" if mode == "f" else "  dr_put_le(o, x, 1); }\n"
                )
            if t.name in ("f32", "f64"):
                cast = "(float)" if t.name == "f32" else ""
                return (
                    f"  {{ double x = 0; if ({v}.get_double().get(x)) BAD = 1;\n"
                    + (
                        "  " + _fold_scalar(t.name, f"{cast}x")
                        if mode == "f"
                        else "  " + _put_scalar(t.name, f"{cast}x")
                    )
                    + "  }\n"
                )
            if t.name.startswith("u"):
                return f"  {{ uint64_t x = 0; if ({v}.get_uint64().get(x)) BAD = 1;\n" + (
                    "  h = dr_fold(h, x); }\n"
                    if mode == "f"
                    else f"  dr_put_le(o, x, {_WIDTH[t.name]}); }}\n"
                )
            return f"  {{ int64_t x = 0; if ({v}.get_int64().get(x)) BAD = 1;\n" + (
                "  h = dr_fold(h, (uint64_t)x); }\n"
                if mode == "f"
                else f"  dr_put_le(o, (uint64_t)x, {_WIDTH[t.name]}); }}\n"
            )
        if isinstance(t, s.Enum):
            names = ", ".join(f'"{n}"' for n in t.variants)
            look = (
                f"  {{ static const char *const N[] = {{{names}}}; uint64_t e = ~0ULL; std::string_view sv;\n"
                f"  if ({v}.get_string().get(sv)) BAD = 1;\n"
                f"  for (unsigned q = 0; q < {len(t.variants)}; q++) if (sv == N[q]) e = q;\n  if (e == ~0ULL) BAD = 1;\n"
            )
            return look + (
                "  h = dr_fold(h, e); }\n" if mode == "f" else "  dr_put_le(o, e, 4); }\n"
            )
        if isinstance(t, s.Text):
            return f"  {{ std::string_view sv; if ({v}.get_string().get(sv)) BAD = 1;\n" + (
                "  h = dr_fold_bytes(h, sv.data(), sv.size()); }\n"
                if mode == "f"
                else "  dr_put_bytes(o, sv.data(), sv.size()); }\n"
            )
        if isinstance(t, s.Struct):
            rensure(t)
            return (
                f"  h = jr_f_{t.name}(h, {v});\n" if mode == "f" else f"  jr_t_{t.name}(o, {v});\n"
            )
        if isinstance(t, (s.List, s.Array, s.Octets)):
            el = U8 if isinstance(t, s.Octets) else t.of
            a, e = fresh("a"), fresh("e")
            if isinstance(t, s.Octets):
                return (
                    f"  {{ simdjson::dom::array {a}; if ({v}.get_array().get({a})) {{ BAD = 1; }} else {{\n"
                    f"  std::vector<uint8_t> b; b.reserve({a}.size());\n"
                    f"  for (simdjson::dom::element {e} : {a}) {{ uint64_t x = 0; if ({e}.get_uint64().get(x) || x > 255) BAD = 1; b.push_back((uint8_t)x); }}\n"
                    + (
                        "  h = dr_fold_bytes(h, b.data(), b.size());\n"
                        if mode == "f"
                        else "  dr_put_bytes(o, b.data(), b.size());\n"
                    )
                    + "  } }\n"
                )
            head = (
                ""
                if isinstance(t, s.Array)
                else (
                    f"  h = dr_fold(h, (uint64_t){a}.size());\n"
                    if mode == "f"
                    else f"  dr_put_le(o, {a}.size(), 4);\n"
                )
            )
            exact = f" || {a}.size() != {t.n}" if isinstance(t, s.Array) else ""
            return (
                f"  {{ simdjson::dom::array {a}; if ({v}.get_array().get({a}){exact}) {{ BAD = 1; }} else {{\n"
                + head
                + f"  for (simdjson::dom::element {e} : {a}) {{\n"
                + _indent(rval_simd(el, e, mode), 4)
                + "  }\n  } }\n"
            )
        raise TypeError(t)

    def rensure(t) -> None:
        if t.name in rdone:
            return
        rdone.add(t.name)
        tup = _is_tuple(t)
        out = {}
        for mode in ("f", "t"):
            body = []
            for n, (name, ft) in enumerate(t.fields):
                f = fresh("f")
                if simd:
                    if tup:
                        body.append(
                            f"  simdjson::dom::element {f}; if (x.at({n}).get({f})) {{ BAD = 1; return{' h' if mode == 'f' else ''}; }}\n"
                        )
                    else:
                        body.append(
                            f'  simdjson::dom::element {f}; if (x["{name}"].get({f})) {{ BAD = 1; return{" h" if mode == "f" else ""}; }}\n'
                        )
                    null = f"{f}.is_null()"
                else:
                    get = f"yyjson_arr_get(x, {n})" if tup else f'yyjson_obj_get(x, "{name}")'
                    body.append(
                        f"  yyjson_val *{f} = {get};\n  if (!{f}) {{ BAD = 1; return{' h' if mode == 'f' else ''}; }}\n"
                    )
                    null = f"yyjson_is_null({f})"
                if isinstance(ft, s.Opt):
                    flag = (
                        f"h = dr_fold(h, !{null});" if mode == "f" else f"dr_put_le(o, !{null}, 1);"
                    )
                    body.append(
                        f"  {flag}\n  if (!{null}) {{\n"
                        + _indent(rval(ft.of, f, mode), 4)
                        + "  }\n"
                    )
                else:
                    body.append(rval(ft, f, mode))
            out[mode] = "".join(body)
        arg = "simdjson::dom::element x" if simd else "yyjson_val *x"
        rfuncs.append(
            f"static uint64_t jr_f_{t.name}(uint64_t h, {arg}) {{\n{out['f']}  return h;\n}}\n"
            f"static void jr_t_{t.name}(dr_out *o, {arg}) {{\n{out['t']}}}\n"
        )

    U8 = s.Scalar("u8")
    protos = []
    arg = "simdjson::dom::element x" if simd else "yyjson_val *x"
    for t in s.structs(root):
        if isinstance(t, s.Struct):
            protos.append(
                f"static uint64_t jr_f_{t.name}(uint64_t h, {arg});\nstatic void jr_t_{t.name}(dr_out *o, {arg});\n"
            )
    wensure(root, cs.top)
    rensure(root)
    R, C = root.name, cs.top.cname
    if simd:
        head = '#include <string_view>\n#include <vector>\n#include "simdjson.h"\n'
        state = "static simdjson::dom::parser P;\nstatic simdjson::dom::element D;\n"
        decode = "  if (P.parse(in, n, false).get(D)) return 1;\n  return 0;\n"
        root_arg = "D"
    else:
        head = ""
        state = "static yyjson_doc *DOC;\n"
        decode = (
            "  yyjson_read_err err;\n  if (DOC) yyjson_doc_free(DOC);\n"
            "  DOC = yyjson_read_opts((char *)in, n, 0, NULL, &err);\n  return DOC ? 0 : 1;\n"
        )
        root_arg = "yyjson_doc_get_root(DOC)"
    driver = f"""/* IF-8: JSON ({reader} reading, yyjson writing) on {dataset} -- emitted by bcir.compare.drivers. */
{head}#include "yyjson.h"
#include "driver.h"
#include "{cs.out.header_name}"
static b_{C} V;
static int BAD;
{state}{"".join(protos)}
{cs.funcs}
{"".join(wfuncs)}
{"".join(rfuncs)}
static int j_build(const uint8_t *tape, size_t n) {{
  dr_in r = {{tape, n, 0, 0}};
  build_{C}(&r, &V);
  return r.bad || r.pos != n;
}}
static int j_encode(uint8_t *out, size_t cap, size_t *len) {{
  yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
  size_t n = 0;
  char *text;
  if (!d) return 1;
  yyjson_mut_doc_set_root(d, jw_{C}(d, &V));
  text = yyjson_mut_write(d, 0, &n);
  yyjson_mut_doc_free(d);
  if (!text || n > cap) {{ free(text); return 1; }}
  memcpy(out, text, n);
  free(text);
  *len = n;
  return 0;
}}
static int j_decode(const uint8_t *in, size_t n) {{
{decode}}}
static uint64_t j_consume(void) {{
  uint64_t h;
  BAD = 0;
  h = jr_f_{R}(DR_FOLD_INIT, {root_arg});
  return BAD ? ~h : h;
}}
static void j_tape(dr_out *o) {{ jr_t_{R}(o, {root_arg}); }}
int main(int argc, char **argv) {{
  dr_codec c = {{"{"simdjson" if simd else "yyjson"}", j_build, j_encode, j_decode, j_consume, j_tape, NULL}};
  return dr_main(argc, argv, &c);
}}
"""
    return driver, cs.files()


# --- asn1c: the same ASN.1 module, compiled by another ASN.1 compiler -------------------------------

#: asn1c's transfer syntaxes for the rules BCIR builds, encoding and decoding: each a canonical rule,
#: so asn1c's octets and BCIR's must be equal (the harness compares them).
ASN1C_RULES = (
    ("coer", "ATS_CANONICAL_OER"),
    ("uper", "ATS_UNALIGNED_CANONICAL_PER"),
    ("aper", "ATS_ALIGNED_CANONICAL_PER"),
    ("der", "ATS_DER"),
)
#: The scalars asn1c holds natively (`long`, or `unsigned long` past 2^31): a 64-bit range is its
#: bignum `INTEGER_t`, written and read through asn1c's own conversions.
_ASN1C_WIDE = frozenset({"u64", "i64"})


def asn1c_pointers(gen_dir: str) -> frozenset:
    """The (type, member) pairs asn1c's generated headers hold by pointer: every OPTIONAL member,
    and a mandatory one asn1c chose to reference (`struct Entity *e1`), which it decides by rules
    of its own -- so they are read from what it wrote rather than predicted."""
    import glob
    import os
    import re

    found = set()
    for header in glob.glob(os.path.join(gen_dir, "*.h")):
        text = open(header, encoding="utf-8", errors="replace").read()
        for name, body in re.findall(r"typedef struct (\w+) \{(.*?)\} \1_t;", text, re.S):
            for member in re.findall(r"^\s*(?:struct\s+)?\w+\s*\*\s*(\w+);", body, re.M):
                found.add((name, member))
    return frozenset(found)


def asn1c_source(dataset: str, pointers: frozenset = frozenset()) -> tuple[str, dict]:
    """The asn1c driver for `dataset` over the ASN.1 module BCIR compiles (`ASN1C_RULE` picks the
    rule at build time): its value built from the tape into asn1c's structs, `asn_encode_to_buffer`
    and `asn_decode` (the previous value freed first, inside the timed call, as asn1c allocates).
    `pointers` names the mandatory members asn1c holds by pointer (`asn1c_pointers`)."""
    root = s.root(dataset)
    fresh = _Counter()
    funcs: list[str] = []
    done: set = set()

    def build(t, lv: str) -> str:
        if isinstance(t, s.Scalar):
            if t.name in _ASN1C_WIDE:
                fn = "asn_umax2INTEGER" if t.name.startswith("u") else "asn_imax2INTEGER"
                return f"  if ({fn}(&{lv}, {_read_scalar(t.name)})) r->bad = 1;\n"
            return f"  {lv} = {_read_scalar(t.name)};\n"
        if isinstance(t, s.Enum):
            return f"  {lv} = (long)dr_u32(r);\n"
        if isinstance(t, (s.Text, s.Octets)):
            return f"  {{ size_t n; const uint8_t *p = dr_bytes(r, &n); {lv}.buf = (uint8_t *)p; {lv}.size = n; }}\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  build_{t.name}(r, &{lv});\n"
        if isinstance(t, (s.List, s.Array)):
            i = fresh()
            count = f"{t.n}u" if isinstance(t, s.Array) else "dr_u32(r)"
            return (
                f"  {{ uint32_t {i}n = {count};\n"
                f"  {lv}.list.array = dr_alloc({i}n, sizeof *{lv}.list.array);\n"
                f"  {lv}.list.count = {lv}.list.size = (int){i}n;\n"
                f"  for (uint32_t {i} = 0; {i} < {i}n && !r->bad; {i}++) {{\n"
                f"    {lv}.list.array[{i}] = dr_alloc(1, sizeof *{lv}.list.array[{i}]);\n"
                + _indent(build(t.of, f"(*{lv}.list.array[{i}])"), 4)
                + "  }\n  }\n"
            )
        raise TypeError(t)

    def wide(t, e: str, then: str) -> str:
        """`then` with `v` the 64-bit value of asn1c's INTEGER_t `e`."""
        if t.name.startswith("u"):
            return f"  {{ uintmax_t v = 0; if (asn_INTEGER2umax(&{e}, &v)) BAD = 1; {then} }}\n"
        return f"  {{ intmax_t v = 0; if (asn_INTEGER2imax(&{e}, &v)) BAD = 1; {then} }}\n"

    def fold(t, e: str) -> str:
        if isinstance(t, s.Scalar):
            if t.name in _ASN1C_WIDE:
                return wide(t, e, "h = dr_fold(h, (uint64_t)v);")
            if (
                t.name == "bool"
            ):  # asn1c's BOOLEAN_t is any non-zero for TRUE (OER and DER keep the octet)
                return f"  h = dr_fold(h, {e} != 0);\n"
            return "  " + _fold_scalar(t.name, e)
        if isinstance(t, s.Enum):
            return f"  h = dr_fold(h, (uint64_t){e});\n"
        if isinstance(t, (s.Text, s.Octets)):
            return f"  h = dr_fold_bytes(h, {e}.buf, {e}.size);\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  h = fold_{t.name}(h, &{e});\n"
        if isinstance(t, (s.List, s.Array)):
            i = fresh()
            head = (
                "" if isinstance(t, s.Array) else f"  h = dr_fold(h, (uint64_t){e}.list.count);\n"
            )
            return head + (
                f"  for (int {i} = 0; {i} < {e}.list.count; {i}++) {{\n"
                + _indent(fold(t.of, f"(*{e}.list.array[{i}])"), 4)
                + "  }\n"
            )
        raise TypeError(t)

    def tape(t, e: str) -> str:
        if isinstance(t, s.Scalar):
            if t.name in _ASN1C_WIDE:
                return wide(t, e, "dr_put_le(o, (uint64_t)v, 8);")
            if t.name in ("f32", "f64"):
                return "  " + _put_scalar(t.name, e)
            if t.name == "bool":
                return f"  dr_put_le(o, {e} != 0, 1);\n"
            return f"  dr_put_le(o, (uint64_t){e}, {_WIDTH[t.name]});\n"
        if isinstance(t, s.Enum):
            return f"  dr_put_le(o, (uint64_t){e}, 4);\n"
        if isinstance(t, (s.Text, s.Octets)):
            return f"  dr_put_bytes(o, {e}.buf, {e}.size);\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  tape_{t.name}(o, &{e});\n"
        if isinstance(t, (s.List, s.Array)):
            i = fresh()
            head = (
                "" if isinstance(t, s.Array) else f"  dr_put_le(o, (uint64_t){e}.list.count, 4);\n"
            )
            return head + (
                f"  for (int {i} = 0; {i} < {e}.list.count; {i}++) {{\n"
                + _indent(tape(t.of, f"(*{e}.list.array[{i}])"), 4)
                + "  }\n"
            )
        raise TypeError(t)

    def ensure(t) -> None:
        if t.name in done:
            return
        done.add(t.name)
        b, f, w = [], [], []
        for name, ft in t.fields:
            lv = f"x->{idl.asn1_name(name)}"
            if not isinstance(ft, s.Opt) and (t.name, idl.asn1_name(name)) in pointers:
                b.append(f"  {lv} = dr_alloc(1, sizeof *{lv});\n" + build(ft, f"(*{lv})"))
                f.append(fold(ft, f"(*{lv})"))
                w.append(tape(ft, f"(*{lv})"))
                continue
            if isinstance(ft, s.Opt):
                b.append(
                    f"  if (dr_bool(r)) {{\n    {lv} = dr_alloc(1, sizeof *{lv});\n"
                    + _indent(build(ft.of, f"(*{lv})"), 4)
                    + "  }\n"
                )
                f.append(
                    f"  h = dr_fold(h, {lv} != NULL);\n  if ({lv}) {{\n"
                    + _indent(fold(ft.of, f"(*{lv})"), 4)
                    + "  }\n"
                )
                w.append(
                    f"  dr_put_le(o, {lv} != NULL, 1);\n  if ({lv}) {{\n"
                    + _indent(tape(ft.of, f"(*{lv})"), 4)
                    + "  }\n"
                )
            else:
                b.append(build(ft, lv))
                f.append(fold(ft, lv))
                w.append(tape(ft, lv))
        funcs.append(
            f"static void build_{t.name}(dr_in *r, {t.name}_t *x) {{\n{''.join(b)}}}\n"
            f"static uint64_t fold_{t.name}(uint64_t h, const {t.name}_t *x) {{\n{''.join(f)}  return h;\n}}\n"
            f"static void tape_{t.name}(dr_out *o, const {t.name}_t *x) {{\n{''.join(w)}}}\n"
        )

    protos = [
        f"static uint64_t fold_{t.name}(uint64_t h, const {t.name}_t *x);\n"
        for t in s.structs(root) if isinstance(t, s.Struct)
    ]  # fmt: skip
    ensure(root)
    R = root.name
    rules = "\n".join(
        f'#if ASN1C_RULE == {n}\n#define ASN1C_ATS {ats}\n#define ASN1C_NAME "asn1c-{rule}"\n#endif'
        for n, (rule, ats) in enumerate(ASN1C_RULES)
    )
    includes = "".join(f'#include "{t.name}.h"\n' for t in s.structs(root))
    driver = f"""/* IF-8: asn1c on {dataset} -- emitted by bcir.compare.drivers. */
#include "driver.h"
{includes}#ifndef ASN1C_RULE
#error "ASN1C_RULE picks the rule: 0 COER, 1 UPER, 2 APER, 3 DER"
#endif
{rules}
static {R}_t V;
static {R}_t *D;
static int BAD;
{"".join(protos)}{"".join(funcs)}
static int a_build(const uint8_t *tape, size_t n) {{
  dr_in r = {{tape, n, 0, 0}};
  build_{R}(&r, &V);
  return r.bad || r.pos != n;
}}
static int a_encode(uint8_t *out, size_t cap, size_t *len) {{
  asn_enc_rval_t er = asn_encode_to_buffer(NULL, ASN1C_ATS, &asn_DEF_{R}, &V, out, cap);
  if (er.encoded < 0 || (size_t)er.encoded > cap) return 1;
  *len = (size_t)er.encoded;
  return 0;
}}
static int a_decode(const uint8_t *in, size_t n) {{
  asn_dec_rval_t rv;
  if (D) ASN_STRUCT_FREE(asn_DEF_{R}, D);
  D = NULL;
  rv = asn_decode(NULL, ASN1C_ATS, &asn_DEF_{R}, (void **)&D, in, n);
  return rv.code == RC_OK ? 0 : 1;
}}
static uint64_t a_consume(void) {{
  uint64_t h;
  BAD = 0;
  h = fold_{R}(DR_FOLD_INIT, D);
  return BAD ? ~h : h;
}}
static void a_tape(dr_out *o) {{ tape_{R}(o, D); }}
int main(int argc, char **argv) {{
  dr_codec c = {{ASN1C_NAME, a_build, a_encode, a_decode, a_consume, a_tape, NULL}};
  return dr_main(argc, argv, &c);
}}
"""
    return driver, {f"{dataset}.asn1": idl.asn1("RSB", root)}


# --- asn1scc: ESA's ASN.1 compiler, on the bounded twin -----------------------------------------------

#: The rule asn1scc builds that BCIR builds too: unaligned PER (its others are ACN and XER).
ASN1SCC_RULES = ("uper",)
#: The prefix asn1scc's types take (`-typePrefix`): without one it refuses a component named as a
#: type is (`pos` and `Pos`), which C's case-sensitive names would allow.
ASN1SCC_PREFIX = "A_"
#: The statuses the asn1scc driver's build refuses a tape with, beyond a malformed tape (1): a text
#: IA5String cannot hold (ASCII without NUL, asn1scc holding a text as a NUL-terminated array), and a
#: count past the twin's bound (none on the tape the bounds were measured on).
ASN1SCC_NOT_IA5, ASN1SCC_PAST_BOUND = 2, 3


def asn1scc_source(dataset: str) -> tuple[str, dict]:
    """The asn1scc driver for `dataset` over the bounded twin (`idl.asn1_bounds`): its value built
    from the tape into asn1scc's statically allocated structs (`nCount` and `arr` for a list, a
    NUL-terminated array for a text, `exist` for an OPTIONAL), `_Encode` with its constraint check and
    `_Decode` into a static value. Its sizes are read from asn1scc's own arrays (`sizeof`), so the
    driver does not restate the bounds the module holds."""
    root = s.root(dataset)
    P = ASN1SCC_PREFIX
    fresh = _Counter()
    funcs: list[str] = []
    done: set = set()

    def build(t, lv: str) -> str:
        if isinstance(t, s.Scalar):
            if t.name == "bool":
                return f"  {lv} = dr_bool(r) != 0;\n"
            if t.name in ("f32", "f64"):
                return f"  {lv} = (double){_read_scalar(t.name)};\n"
            return f"  {lv} = {_read_scalar(t.name)};\n"
        if isinstance(t, s.Enum):
            return f"  {lv} = ({P}{t.name})dr_u32(r);\n"
        if isinstance(t, s.Text):
            return f"  text_in(r, {lv}, sizeof {lv});\n"
        if isinstance(t, s.Octets):
            return (
                f"  {{ size_t n; const uint8_t *p = dr_bytes(r, &n);\n"
                f"    if (n > sizeof {lv}.arr) {{ ST = {ASN1SCC_PAST_BOUND}; n = 0; }}\n"
                f"    if (n) memcpy({lv}.arr, p, n);\n    {lv}.nCount = (int)n; }}\n"
            )
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  build_{t.name}(r, &{lv});\n"
        if isinstance(t, (s.List, s.Array)):
            i = fresh()
            cap = f"(sizeof {lv}.arr / sizeof {lv}.arr[0])"
            if isinstance(t, s.Array):
                head = f"  {{ uint32_t {i}n = {t.n}u;\n"
            else:
                head = (
                    f"  {{ uint32_t {i}n = dr_u32(r);\n"
                    f"  if ({i}n > {cap}) {{ ST = {ASN1SCC_PAST_BOUND}; {i}n = 0; }}\n"
                    f"  {lv}.nCount = (int){i}n;\n"
                )
            return (
                head
                + f"  for (uint32_t {i} = 0; {i} < {i}n && !r->bad; {i}++) {{\n"
                + _indent(build(t.of, f"{lv}.arr[{i}]"), 4)
                + "  }\n  }\n"
            )
        raise TypeError(t)

    def count(t, e: str) -> str:
        return f"{t.n}" if isinstance(t, s.Array) else f"{e}.nCount"

    def fold(t, e: str) -> str:
        if isinstance(t, s.Scalar):
            if t.name == "f32":  # asn1scc holds every REAL as a double: a binary32 widened exactly
                return f"  h = dr_fold_f32(h, (float){e});\n"
            if t.name == "bool":
                return f"  h = dr_fold(h, {e} != 0);\n"
            return "  " + _fold_scalar(t.name, e)
        if isinstance(t, s.Enum):
            return f"  h = dr_fold(h, (uint64_t){e});\n"
        if isinstance(t, s.Text):
            return f"  h = dr_fold_bytes(h, (const uint8_t *){e}, strlen({e}));\n"
        if isinstance(t, s.Octets):
            return f"  h = dr_fold_bytes(h, {e}.arr, (size_t){e}.nCount);\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  h = fold_{t.name}(h, &{e});\n"
        if isinstance(t, (s.List, s.Array)):
            i = fresh()
            head = "" if isinstance(t, s.Array) else f"  h = dr_fold(h, (uint64_t){e}.nCount);\n"
            return head + (
                f"  for (int {i} = 0; {i} < {count(t, e)}; {i}++) {{\n"
                + _indent(fold(t.of, f"{e}.arr[{i}]"), 4)
                + "  }\n"
            )
        raise TypeError(t)

    def tape(t, e: str) -> str:
        if isinstance(t, s.Scalar):
            if t.name == "f32":
                return f"  dr_put_f32(o, (float){e});\n"
            if t.name == "bool":
                return f"  dr_put_le(o, {e} != 0, 1);\n"
            return "  " + _put_scalar(t.name, e)
        if isinstance(t, s.Enum):
            return f"  dr_put_le(o, (uint64_t){e}, 4);\n"
        if isinstance(t, s.Text):
            return f"  dr_put_bytes(o, (const uint8_t *){e}, strlen({e}));\n"
        if isinstance(t, s.Octets):
            return f"  dr_put_bytes(o, {e}.arr, (size_t){e}.nCount);\n"
        if isinstance(t, s.Struct):
            ensure(t)
            return f"  tape_{t.name}(o, &{e});\n"
        if isinstance(t, (s.List, s.Array)):
            i = fresh()
            head = "" if isinstance(t, s.Array) else f"  dr_put_le(o, (uint64_t){e}.nCount, 4);\n"
            return head + (
                f"  for (int {i} = 0; {i} < {count(t, e)}; {i}++) {{\n"
                + _indent(tape(t.of, f"{e}.arr[{i}]"), 4)
                + "  }\n"
            )
        raise TypeError(t)

    def ensure(t) -> None:
        if t.name in done:
            return
        done.add(t.name)
        b, f, w = [], [], []
        for name, ft in t.fields:
            field = idl.asn1_name(name)
            lv = f"x->{field}"
            if isinstance(ft, s.Opt):
                b.append(f"  x->exist.{field} = dr_bool(r) != 0;\n  if (x->exist.{field}) {{\n"
                         + _indent(build(ft.of, lv), 4) + "  }\n")  # fmt: skip
                f.append(f"  h = dr_fold(h, x->exist.{field});\n  if (x->exist.{field}) {{\n"
                         + _indent(fold(ft.of, lv), 4) + "  }\n")  # fmt: skip
                w.append(f"  dr_put_le(o, x->exist.{field}, 1);\n  if (x->exist.{field}) {{\n"
                         + _indent(tape(ft.of, lv), 4) + "  }\n")  # fmt: skip
            else:
                b.append(build(ft, lv))
                f.append(fold(ft, lv))
                w.append(tape(ft, lv))
        c = f"{P}{t.name}"
        funcs.append(
            f"static void build_{t.name}(dr_in *r, {c} *x) {{\n{''.join(b)}}}\n"
            f"static uint64_t fold_{t.name}(uint64_t h, const {c} *x) {{\n{''.join(f)}  return h;\n}}\n"
            f"static void tape_{t.name}(dr_out *o, const {c} *x) {{\n{''.join(w)}}}\n"
        )

    protos = [
        f"static uint64_t fold_{t.name}(uint64_t h, const {P}{t.name} *x);\n"
        for t in s.structs(root) if isinstance(t, s.Struct)
    ]  # fmt: skip
    ensure(root)
    R = root.name
    driver = f"""/* IF-8: asn1scc on {dataset}'s bounded twin -- emitted by bcir.compare.drivers. */
#include <string.h>
#include "driver.h"
#include "{dataset}.h"
static {P}{R} V, D; /* static: asn1scc's values hold every list and string at its bound */
static int ST;
static void text_in(dr_in *r, char *dst, size_t cap) {{
  size_t n, i;
  const uint8_t *p = dr_bytes(r, &n);
  if (n >= cap) {{ ST = {ASN1SCC_PAST_BOUND}; n = 0; }}
  for (i = 0; i < n; i++)
    if (p[i] == 0 || p[i] > 127) ST = {ASN1SCC_NOT_IA5};
  if (n) memcpy(dst, p, n);
  dst[n] = 0;
}}
{"".join(protos)}{"".join(funcs)}
static int a_build(const uint8_t *tape, size_t n) {{
  dr_in r = {{tape, n, 0, 0}};
  ST = 0;
  build_{R}(&r, &V);
  return r.bad || r.pos != n ? 1 : ST;
}}
static int a_encode(uint8_t *out, size_t cap, size_t *len) {{
  /* asn1scc's own usage: a buffer of the type's most octets, zeroed by BitStream_Init (its bit writes
     OR into the buffer), so the zeroing is the encode's and the harness's larger buffer is not */
  BitStream bs;
  int err = 0;
  if (cap > {P}{R}_REQUIRED_BYTES_FOR_ENCODING) cap = {P}{R}_REQUIRED_BYTES_FOR_ENCODING;
  BitStream_Init(&bs, out, (long)cap);
  if (!{P}{R}_Encode(&V, &bs, &err, TRUE)) return err ? err : 1;
  *len = (size_t)BitStream_GetLength(&bs);
  return 0;
}}
static int a_decode(const uint8_t *in, size_t n) {{
  BitStream bs;
  int err = 0;
  BitStream_AttachBuffer(&bs, (unsigned char *)in, (long)n); /* Init would zero the input */
  return {P}{R}_Decode(&D, &bs, &err) ? 0 : (err ? err : 1);
}}
static uint64_t a_consume(void) {{ return fold_{R}(DR_FOLD_INIT, &D); }}
static void a_tape(dr_out *o) {{ tape_{R}(o, &D); }}
int main(int argc, char **argv) {{
  dr_codec c = {{"asn1scc-uper", a_build, a_encode, a_decode, a_consume, a_tape, NULL}};
  return dr_main(argc, argv, &c);
}}
"""
    return driver, {}
