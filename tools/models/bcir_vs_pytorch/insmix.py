"""Instruction mix of functions in a binary (objdump -d), by class: what the compiler actually emitted.

    python3 insmix.py LIB.so func1 func2 ...      # exact symbol names (static functions included)
    python3 insmix.py LIB.so --grep mpk_          # every symbol containing the text
Prints JSON: per function, instruction count by class, vector width, and calls to libm.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter

CLASSES = [
    ("amx_compute", re.compile(r"^tdp(bf16|bssd|bsud|busd|buud|fp16)ps|^tdpb")),
    ("amx_tile_mem", re.compile(r"^tile(loadd|loaddt1|stored|zero|release)|^ldtilecfg|^sttilecfg")),
    ("fma_packed", re.compile(r"^vf(n)?m(add|sub)(sub|add)?\d*p[sdh]")),
    ("fma_scalar", re.compile(r"^vf(n)?m(add|sub)\d*s[sdh]")),
    ("bf16_dot_cvt", re.compile(r"^vdpbf16ps|^vcvtne2ps2bf16|^vcvtneps2bf16")),
    (
        "arith_packed",
        re.compile(r"^v?(add|sub|mul|div|max|min)p[sdh]$|^v(add|sub|mul|div|max|min)p[sdh]"),
    ),
    ("arith_scalar", re.compile(r"^v?(add|sub|mul|div|max|min)s[sdh]$")),
    ("sqrt_div", re.compile(r"^v?(sqrt|rsqrt|rcp)[ps][sdh]|^v?div[ps][sd]|^vrsqrt14|^vrcp14")),
    ("cvt", re.compile(r"^v?cvt")),
    (
        "shuffle_perm",
        re.compile(
            r"^v?(perm|shuf|unpck|insert|extract|broadcast|blend|pshuf|palign|vpermt|vpermi)"
        ),
    ),
    (
        "load_store_vec",
        re.compile(
            r"^v?mov(aps|ups|apd|upd|dqa|dqu|dqa32|dqa64|dqu8|dqu16|dqu32|dqu64|ntps|ntdq)|^vmovs[sd]|^movs[sd]$|^vgather|^vscatter|^vpbroadcast|^vmovd|^vmovq"
        ),
    ),
    ("int_vec", re.compile(r"^vp(add|sub|mul|and|or|xor|cmp|min|max|sll|srl|sra|test|ternlog)")),
    ("call", re.compile(r"^call")),
    ("branch", re.compile(r"^j")),
]


def width(ops: str) -> str:
    if "%zmm" in ops:
        return "zmm512"
    if "%ymm" in ops:
        return "ymm256"
    if "%xmm" in ops:
        return "xmm128"
    if "%tmm" in ops:
        return "tmm"
    return "gpr"


def disasm(lib: str) -> dict[str, list[tuple[str, str, str]]]:
    txt = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", lib], capture_output=True, text=True
    ).stdout
    funcs: dict[str, list] = {}
    cur = None
    for line in txt.splitlines():
        m = re.match(r"^([0-9a-f]+) <(.+)>:$", line)
        if m:
            cur = m.group(2)
            funcs[cur] = []
            continue
        m = re.match(r"^\s+([0-9a-f]+):\s+(\S+)\s*(.*)$", line)
        if m and cur:
            funcs[cur].append((m.group(1), m.group(2), m.group(3)))
    return funcs


def classify(ins: list[tuple[str, str, str]]) -> dict:
    c, w, calls = Counter(), Counter(), Counter()
    for _, mn, ops in ins:
        cls = "other"
        for name, rx in CLASSES:
            if rx.search(mn):
                cls = name
                break
        c[cls] += 1
        if mn.startswith("v") or cls.startswith("amx") or "xmm" in ops:
            w[width(ops)] += 1
        if cls == "call":
            m = re.search(r"<([^>]+)>", ops)
            if m:
                calls[m.group(1).split("@")[0]] += 1
    return {
        "n": len(ins),
        "classes": dict(c.most_common()),
        "vector_width": dict(w.most_common()),
        "calls": dict(calls.most_common(12)),
    }


def main():
    lib = sys.argv[1]
    funcs = disasm(lib)
    names = sys.argv[2:]
    if names and names[0] == "--grep":
        names = sorted(f for f in funcs if any(g in f for g in names[1:]))
    out = {f: classify(funcs[f]) for f in names if f in funcs}
    missing = [f for f in names if f not in funcs]
    if missing:
        out["_missing"] = missing
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
