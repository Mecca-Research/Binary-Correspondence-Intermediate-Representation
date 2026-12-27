"""Symbolize sampler.so output: per function (and per instruction for the hottest) sample counts.

    python3 sym.py PREFIX.PID [--top 40] [--hot 6] [--json out.json]
Anonymous executable mappings (oneDNN's JIT kernels) are reported as [jit anon rwx/r-x] regions.
"""

from __future__ import annotations

import bisect
import json
import re
import subprocess
import sys
from array import array
from collections import Counter, defaultdict
from functools import lru_cache


def maps(path):
    out = []
    for line in open(path):
        p = line.split()
        lo, hi = (int(x, 16) for x in p[0].split("-"))
        perms, off = p[1], int(p[2], 16)
        name = p[5] if len(p) > 5 else "[anon]"
        out.append((lo, hi, perms, off, name))
    return out


@lru_cache(None)
def segments(lib):
    txt = subprocess.run(["readelf", "-lW", lib], capture_output=True, text=True).stdout
    segs = []
    for line in txt.splitlines():
        p = line.split()
        if p and p[0] == "LOAD":
            off, vaddr, fsz = int(p[1], 16), int(p[2], 16), int(p[4], 16)
            segs.append((off, vaddr, fsz))
    return segs


@lru_cache(None)
def symbols(lib):
    txt = subprocess.run(["nm", "--defined-only", "-S", lib], capture_output=True, text=True).stdout
    syms = []
    for line in txt.splitlines():
        p = line.split()
        if len(p) >= 4 and p[2].lower() in ("t", "w"):
            syms.append((int(p[0], 16), int(p[1], 16), p[3]))
    if not syms:  # stripped: use the dynamic table
        txt = subprocess.run(
            ["nm", "-D", "--defined-only", "-S", lib], capture_output=True, text=True
        ).stdout
        for line in txt.splitlines():
            p = line.split()
            if len(p) >= 4 and p[2].lower() in ("t", "w"):
                syms.append((int(p[0], 16), int(p[1], 16), p[3]))
    syms.sort()
    return syms, [s[0] for s in syms]


def lookup(lib, fileoff):
    vaddr = None
    for off, va, fsz in segments(lib):
        if off <= fileoff < off + fsz:
            vaddr = fileoff - off + va
            break
    if vaddr is None:
        return None, None
    syms, starts = symbols(lib)
    i = bisect.bisect_right(starts, vaddr) - 1
    if i >= 0:
        a, sz, name = syms[i]
        if vaddr < a + max(sz, 1) or sz == 0:
            return name, vaddr
    return "?", vaddr


def main():
    pre = sys.argv[1]
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 40
    hot = int(sys.argv[sys.argv.index("--hot") + 1]) if "--hot" in sys.argv else 0
    jout = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    rip = array("Q")
    rip.frombytes(open(pre + ".rip", "rb").read())
    mp = maps(pre + ".maps")
    starts = [m[0] for m in mp]
    fn = Counter()
    lib_of = {}
    ins = defaultdict(Counter)
    for r in rip:
        i = bisect.bisect_right(starts, r) - 1
        if i < 0 or not (mp[i][0] <= r < mp[i][1]):
            fn["[unmapped]"] += 1
            continue
        lo, hi, perms, off, name = mp[i]
        if not name.startswith("/"):
            fn[f"[jit {name} {perms}]"] += 1
            continue
        s, va = lookup(name, r - lo + off)
        key = f"{s} ({name.rsplit('/', 1)[-1]})"
        fn[key] += 1
        lib_of[key] = (name, s)
        if va is not None:
            ins[key][va] += 1
    n = len(rip)
    res = {
        "samples": n,
        "functions": [{"name": k, "samples": v, "share": v / n} for k, v in fn.most_common(top)],
    }
    for k, v in fn.most_common(top):
        print(f"{100 * v / n:6.2f}%  {v:7d}  {k}")
    if hot:
        res["hot_instructions"] = {}
        for k, _ in fn.most_common(hot):
            if k not in lib_of:
                continue
            lib, s = lib_of[k]
            dis = subprocess.run(
                ["objdump", "-d", "--no-show-raw-insn", lib, f"--disassemble={s}"],
                capture_output=True,
                text=True,
            ).stdout
            text = {}
            for line in dis.splitlines():
                m = re.match(r"^\s+([0-9a-f]+):\s+(.*)$", line)
                if m:
                    text[int(m.group(1), 16)] = m.group(2).strip()
            rows = [(a, c, text.get(a, "?")) for a, c in ins[k].most_common(25)]
            res["hot_instructions"][k] = [
                {"addr": hex(a), "samples": c, "ins": t} for a, c, t in rows
            ]
            print(
                f"\n== {k}: hottest instructions (a sample lands on the instruction after the stalled one)"
            )
            for a, c, t in rows[:15]:
                print(f"   {100 * c / fn[k]:5.1f}%  {a:#x}  {t}")
    if jout:
        open(jout, "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
