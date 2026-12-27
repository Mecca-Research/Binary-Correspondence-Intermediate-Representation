"""SLM-5. Cross-build query, generation, inference and placement witnesses."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import subprocess
import sys
from array import array
from dataclasses import replace
from pathlib import Path

from unicode import envelope, lookup as l, query_projection as qp
from unicode.lookup_checks import refuse, require
from unicode.lookup_examples import example, protected

ROOT = Path(__file__).resolve().parents[3]
C_SOURCE = re.compile(r"\.(?:c|h|inc|cc|cpp|hpp)$")
SYMBOL = re.compile(r"\bbcir_\w*lookup\w*\b|\bbcir_ai_q15_topk\b")


def runtime(root, inventory):
    files = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and C_SOURCE.search(p.name)
    }
    require(files and files == inventory, "runtime inventory is empty or differs from Git")
    for name in sorted(files):
        for symbol in SYMBOL.findall((root / name).read_text(encoding="utf-8")):
            if symbol == "bcir_uc_lookup" and name in ("bcir_unicode.c", "bcir_unicode.h"):
                continue
            if symbol == "bcir_ai_q15_topk" and name in (
                "bcir_ai_kernels.c",
                "bcir_ai_kernels.h",
                "test_ai_kernels.c",
            ):
                continue
            raise ValueError(f"hosted lookup symbol in runtime/c/{name}: {symbol}")


def imports(paths):
    require(paths, "empty lookup path")
    for path in paths:
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif (
                isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
            ):
                if getattr(node.func, "attr", None) == "import_module" or getattr(
                    node.func, "id", None
                ) in ("__import__", "import_module"):
                    names = [str(node.args[0].value)]
            if any(n.split(".")[0] == "torch" for n in names):
                raise ValueError(f"training framework on lookup path in {path.name}")


def placement(directory):
    src = ROOT / "runtime/c"
    listed = (
        subprocess.check_output(["git", "ls-files", "-z", "--", "runtime/c"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    inventory = {n.removeprefix("runtime/c/") for n in listed if C_SOURCE.search(n)}
    runtime(src, inventory)
    fixture = directory / "bad"
    fixture.mkdir()
    refuse(runtime, fixture, set())
    (fixture / "bad.c").write_bytes(b"void bcir_lookup_stub(void) {}\n")
    refuse(runtime, fixture, {"bad.c"})
    refuse(runtime, fixture, {"other.c"})
    tools = ROOT / "training/tools"
    paths = sorted((tools / "unicode").rglob("*.py")) + sorted((tools / "db").rglob("*.py"))
    paths.extend(tools / p for p in ("plan.py", "bcir_native.py", "embed_chunks.py"))
    imports(paths)
    bad = fixture / "lookup.py"
    for stmt in (b"import torch as t", b"from torch.nn import Linear", b"__import__('torch')"):
        bad.write_bytes((tools / "unicode/lookup.py").read_bytes() + b"\n" + stmt + b"\n")
        refuse(imports, [bad])
    require("torch" not in sys.modules, "lookup imported training framework")
    return len(inventory)


def scalar(h, head):
    # Independent dequantization and normalization for the frozen fixture.
    t = head.tensor
    codes = [c if c < 128 else c - 256 for c in t.codes]
    weights = [math.ldexp(c, t.exponents[i // t.group_size]) for i, c in enumerate(codes)]
    values = [
        math.fsum(x * y for x, y in zip(h, weights[i : i + len(h)], strict=True))
        for i in range(0, len(codes), len(h))
    ]
    scale = 32767 / math.sqrt(math.fsum(x * x for x in values))
    return tuple(int(math.copysign(math.floor(abs(x) * scale + 0.5), x)) for x in values)


def learned(directory, a, b):
    """Verify a real L2 export, including its incorrect held-out prediction, without Torch."""
    import fetch
    import generation

    fixtures = ROOT / "training/tools/slm/fixtures"
    witness = json.loads((fixtures / "categories-query.json").read_bytes())
    source = fetch.latin_input()
    snap = generation._publish(directory / "latin", source)
    require(witness["generation"] == snap.digest, "wrong Latin generation")
    categories = ("Lu", "Ll", "Nd", "Po")
    codes = array("h")
    for r in source.characters:
        if r.general_category in categories:
            codes.extend(32767 if k == r.general_category else 0 for k in categories)
        else:
            codes.extend([-16384] * 4)
    space = l.Space(
        "categories",
        ("uc8-category", "1", 4),
        tuple(snap.catalog.ids),
        snap.catalog.manifest["fingerprint"],
        snap.digest,
        codes.tobytes(),
        1024,
        witness["projection"],
    )
    index = l.Index(snap, (space,), snap.digest)
    hidden, policy = witness["hidden"], witness["policy"]
    head = qp.load((fixtures / "categories.q8.json").read_bytes(), space, policy)
    expected = (-5525, -22283, 17325, 15700)
    require(tuple(witness["q15"]) == scalar(hidden, head) == expected, "fixture changed")
    for target in (a, b):
        require(qp.project(hidden, head, build_dir=target).codes == expected, "learned Q15 differs")
    req = qp.from_hidden(index, hidden, policy, ((space.name, head),), 1)
    host = l.Host(frozenset({"both"}), True)
    result, der = envelope.record(index, req, host=host)
    require(
        result.matches[0][0] == 48 and hashlib.sha256(der).hexdigest() == witness["der"],
        "learned lookup differs",
    )
    require(envelope.replay(der, index, req, host=host) == result, "learned replay")


def projection(directory):
    count = placement(directory)
    index, req = example(8, 3, 4)
    s = index.spaces[0]
    policy = "e" * 64
    h = [1.0, -2.0, 3.0, 4.0] * 16
    weights = [[float(i == j) for j in range(64)] for i in range(3)]
    head = qp.freeze(s.generation, policy, s.provider, weights)
    space = replace(s, projection_digest=head.digest)
    loaded = qp.load(head.encode(), space, policy)
    # Release temporary modules explicitly. A loaded DLL locks the build tree on Windows.
    a, b = directory / "a", directory / "b"
    try:
        result = qp.project(h, loaded, build_dir=a)
        second = qp.project(h, loaded, build_dir=b)
        learned(directory, a, b)
    finally:
        for target in (a, b):
            kernel = l.native._CACHE.pop(target, None)
            if kernel is not None:
                kernel.close()
    require(
        result == second and result.codes == scalar(h, head) == (8757, -17515, 26272),
        "cross-build projection mismatch",
    )
    refuse(replace, s, projection_digest="bad")
    refuse(qp.project, h[:-1], head)
    refuse(qp.project, [0.0] * 64, head)
    refuse(qp.project, [float("nan")] * 64, head)
    refuse(qp.freeze, s.generation, policy, s.provider, weights[:-1])
    refuse(qp.load, head.encode() + b" ", space, policy)
    refuse(qp.load, head.encode(), space, "a" * 64)
    refuse(qp.load, head.encode(), replace(space, generation="d" * 64), policy)
    refuse(
        qp.load, head.encode(), replace(space, provider=("A", "v1", 4), packed=bytes(64)), policy
    )
    idx = replace(index, spaces=(space,))
    q = qp.from_hidden(idx, h, policy, (("A", loaded),), req.k)
    require(q == replace(req, q=(("A", result),)), "hosted projection differs")
    refuse(qp.from_hidden, idx, h, "b" * 64, (("A", loaded),), req.k)
    refuse(qp.from_hidden, idx, h, policy, (("B", loaded),), req.k)
    refuse(qp.from_hidden, index, h, policy, (("A", loaded),), req.k)
    host = l.Host(frozenset({"both"}), True)
    hits, raw = envelope.record(idx, q, host=host)
    require(envelope.replay(raw, idx, q, host=host).matches == hits.matches, "projected replay")
    for vector, rule in (
        (replace(result, provider=("A", "v1", 4)), "space:"),
        (replace(result, projection_digest=None), "generation:"),
        (replace(result, projection_digest="1" * 64), "generation:"),
        (replace(result, projection_generation=None), "generation:"),
    ):
        bad = replace(q, q=(("A", vector),))
        require(
            all(
                any(r.startswith(rule) for r in p.refusals)
                for p in l.candidates_for(idx, bad, host=host)
            ),
            rule,
        )
        refuse(envelope.replay, raw, idx, bad, host=host)
    import source_checks

    private, admitted, revision = protected(directory / "registry")
    original = private.spaces[0]
    signed = qp.freeze(original.generation, policy, original.provider, weights[:1])
    restricted = replace(private, spaces=(replace(original, projection_digest=signed.digest),))
    projected = qp.from_hidden(
        restricted, h, policy, (("A", signed),), 1, admission=admitted.admission
    )
    grant, cert = envelope.record(restricted, projected, host=host)
    require(grant.matches == ((0, (32767 - 9) ** 2),), "unauthorized projected hit")
    restricted.authority.registry.apply(
        [dict(source_checks.SAVE, op="revoke", at=10)], base=revision
    )
    refuse(envelope.replay, cert, restricted, projected, host=host)
    print(f"SLM-5 projection passed, {count} runtime files and two independent builds")
