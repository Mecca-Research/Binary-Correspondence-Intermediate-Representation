"""IF-6: a generated codec in the artifact path.

`selection.Candidate` is a RULE -- DER, COER, the two CANONICAL-PER variants. Something has to
execute the rule, and BCIR has three things that can: the Python oracle, the plan interpreters
(`runtime/c/bcir_emit.c`, `bcir_oer.c`, `bcir_per_plan.c`, which read a compiled descriptor),
and a codec `cgen` generated for one schema. A **realization** names one of them. When K_BCIR's
encoding selection (phase H, `certified.select_certified`) chooses a rule and the deployment will
run a generated codec for it, the certificate says WHICH codec: a reader must be able to check
that the code that ran is the code the decision was taken for.

**What identifies a generated codec.** cgen's output is a pure function of the schema, the
roots, the prefix, the rule and cgen itself, so the C it writes is identified by its
`source_digest` (SHA-256 over the header, the source and the runtime units it links, each
named). A replay regenerates it and compares: any change to the schema, to cgen, or to the
runtime units the codec links shows as a different digest. An object file is identified too,
when one was built (`object_digest`), but only together with the toolchain that built it --
the same source under another compiler is another object, and a replay on a host without that
toolchain says so (`ReplayVerdict.object is None`) rather than passing or failing it.

**The plan interpreters stay the reference.** A generated codec earns its place in a
certificate by agreeing with them byte for byte; IF-3's cgen differential holds every compiled
corpus type to the oracle and drives `bcir_emit.c` over the same values, comparing the two C
rails directly (`bcir/tests/test_asn1_random_values.py`).

The certificate field is additive: a certificate that names no realization serializes, and
digests, exactly as it did before (`certified.Certificate.serialize`).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass

from .identity import schema_identity
from .tags import Asn1Error

#: Bumped when a realization record's shape changes in a way an older reader would misread, or what a
#: field of it says: 2 has the identities of the types in its schema digest, 1 had their reprs.
REALIZATION_VERSION = 2

#: The selection candidates a generated codec realizes, and cgen's rule for each.
GENERATED_RULES = {
    "DER": "der",
    "COER": "coer",
    "CANONICAL-PER-UNALIGNED": "uper",
    "CANONICAL-PER-ALIGNED": "aper",
}

_RUNTIME_C = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c"))


@dataclass(frozen=True)
class Realization:
    """One generated codec, as a certificate records it. Every field is something a reader can
    check: the schema and source by regenerating, the object by rebuilding with `toolchain`."""

    candidate: str
    rule: str
    prefix: str
    roots: tuple[str, ...]
    schema_digest: str
    source_digest: str
    links: tuple[str, ...] = ()
    object_digest: str | None = None
    toolchain: str | None = None
    kind: str = "generated"
    version: int = REALIZATION_VERSION

    def as_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


@dataclass(frozen=True)
class ReplayVerdict:
    """What a replay established: the schema and the source always; the object only on a host
    with the toolchain that built it (None: not replayable here, which is neither a pass nor a
    failure)."""

    schema: bool
    source: bool
    object: bool | None

    @property
    def holds(self) -> bool:
        return self.schema and self.source and self.object is not False


def schema_digest(types: dict, roots) -> str:
    """The schema's identity: that of each root's type, which a certificate has for one type too
    (`identity.schema_identity`), with the name that the codec has for it, in their order."""
    return hashlib.sha256(
        "\n".join(f"{name}={schema_identity(types[name])}" for name in roots).encode()
    ).hexdigest()


def _source_digest(source) -> str:
    h = hashlib.sha256()
    for name, text in (
        (source.header_name, source.header),
        ("source", source.source),
        *((unit, _read_runtime(unit)) for unit in source.links),
    ):
        h.update(name.encode() + b"\0" + text.encode() + b"\0")
    return h.hexdigest()


def _read_runtime(unit: str) -> str:
    with open(os.path.join(_RUNTIME_C, unit), encoding="utf-8") as f:
        return f.read()


def _generate(types: dict, roots, candidate: str, prefix: str):
    from .cgen import APER, COER, UPER, generate
    from .cgen_der import DER

    rule = GENERATED_RULES.get(candidate)
    if rule is None:
        raise Asn1Error(
            f"no generated codec realizes {candidate!r}; cgen realizes "
            f"{', '.join(sorted(GENERATED_RULES))}"
        )
    cgen_rule = {"der": DER, "coer": COER, "uper": UPER, "aper": APER}[rule]
    return rule, generate(types, list(roots), prefix=prefix, rules=[cgen_rule])


def _toolchain(cc: str) -> str:
    done = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=60)
    first = (done.stdout or done.stderr).splitlines()
    return first[0].strip() if first else cc


def _object_digest(source, cc: str) -> str:
    """The object file the codec compiles to: deterministic for one source, compiler and set of
    flags, which is why the toolchain travels with it."""
    with tempfile.TemporaryDirectory() as tmp:
        # newline="\n": the object is digested, and a host's own line ending would change it
        with open(os.path.join(tmp, source.header_name), "w", encoding="utf-8", newline="\n") as f:
            f.write(source.header)
        path = os.path.join(tmp, "codec.c")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(source.source)
        obj = os.path.join(tmp, "codec.o")
        built = subprocess.run(
            [cc, "-std=c11", "-O2", "-I", tmp, "-I", _RUNTIME_C, "-c", path, "-o", obj],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if built.returncode != 0:
            raise Asn1Error(f"the generated codec does not build: {built.stderr[-500:]}")
        with open(obj, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()


def generated(
    types: dict, roots, candidate: str, *, prefix: str = "bcir_", cc: str | None = None
) -> Realization:
    """The realization of `candidate` by a codec cgen generates for `roots`: its source digest
    always, its object digest and toolchain when `cc` names a compiler to build it with."""
    roots = tuple(roots)
    rule, source = _generate(types, roots, candidate, prefix)
    return Realization(
        candidate=candidate,
        rule=rule,
        prefix=prefix,
        roots=roots,
        schema_digest=schema_digest(types, roots),
        source_digest=_source_digest(source),
        links=tuple(source.links),
        object_digest=_object_digest(source, cc) if cc else None,
        toolchain=_toolchain(cc) if cc else None,
    )


def from_dict(data: dict) -> Realization:
    """A realization read back from a certificate, refused when its version is not this one."""
    if not isinstance(data, dict) or data.get("version") != REALIZATION_VERSION:
        raise Asn1Error(
            f"a realization record of version {data.get('version') if isinstance(data, dict) else '?'}"
            f" is not version {REALIZATION_VERSION}; refusing to read it hopefully"
        )
    if data.get("kind") != "generated":
        raise Asn1Error(f"a realization of kind {data.get('kind')!r} names no generated codec")
    fields = dict(data)
    fields["roots"] = tuple(fields["roots"])
    fields["links"] = tuple(fields.get("links", ()))
    return Realization(**fields)


def replay(realization: Realization, types: dict, *, cc: str | None = None) -> ReplayVerdict:
    """Regenerate the codec a certificate names and check it is the one the decision was taken
    for: the schema it was generated from, the source cgen writes for it now, and -- when `cc`
    is the toolchain that built it -- the object."""
    missing = [name for name in realization.roots if name not in types]
    if missing:
        return ReplayVerdict(schema=False, source=False, object=False)
    schema_ok = schema_digest(types, realization.roots) == realization.schema_digest
    _rule, source = _generate(types, realization.roots, realization.candidate, realization.prefix)
    source_ok = _source_digest(source) == realization.source_digest
    obj: bool | None = None
    if realization.object_digest is not None and cc is not None:
        if _toolchain(cc) == realization.toolchain:
            obj = _object_digest(source, cc) == realization.object_digest
    return ReplayVerdict(schema=schema_ok, source=source_ok, object=obj)


__all__ = [
    "GENERATED_RULES",
    "REALIZATION_VERSION",
    "Realization",
    "ReplayVerdict",
    "from_dict",
    "generated",
    "replay",
    "schema_digest",
]
