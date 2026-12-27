#!/usr/bin/env python3
"""Summarize hambench CSV passes into Markdown tables (stdout) and a JSON digest.
Usage: python3 -I summarize.py OUT.json run2.csv run3.csv ... [--over fileA.csv fileB.csv ...]
Groups that appear in the --over files replace the same groups from the main passes (reruns after a fix).
Each CSV row: group,kernel,isa,threads,ws_bytes,param,unit,median,lo,hi,load1.
A value in the tables is the median over passes of each pass's median; [a-b] is the range of pass medians."""

import csv, json, statistics, sys
from collections import defaultdict

args = sys.argv[1:]
out_json = args.pop(0)
over_files = []
if "--over" in args:
    i = args.index("--over")
    over_files = args[i + 1 :]
    args = args[:i]


def load(files, groups_skip=()):
    d = defaultdict(list)
    notes = []
    for f in files:
        for line in open(f):
            if line.startswith("#"):
                notes.append((f, line.strip()))
                continue
            r = next(csv.reader([line]))
            if r[0] == "group" or len(r) < 11:
                continue
            if r[0] in groups_skip:
                continue
            key = (r[0], r[1], r[2], int(r[3]), int(r[4]), r[5], r[6])
            d[key].append(float(r[7]))
    return d, notes


over_groups = set()
for f in over_files:
    for line in open(f):
        if line[:1] not in "#g" and "," in line:
            over_groups.add(line.split(",")[0])
D, NOTES = load(args, groups_skip=tuple(over_groups))
if over_files:
    L, LN = load(over_files)
    D.update(L)
    NOTES += LN


def val(*key):
    v = D.get(tuple(key))
    if not v:
        return None
    return statistics.median(v), min(v), max(v), len(v)


def fmt(v, digits=3, rng=True):
    if v is None:
        return "–"
    m, lo, hi, n = v

    def f(x):
        if x >= 100:
            return f"{x:.0f}"
        if x >= 10:
            return f"{x:.1f}"
        return f"{x:.{digits - 1}f}" if x >= 1 else f"{x:.3f}"

    if not rng or n < 2 or hi - lo < 0.03 * max(abs(m), 1e-9):
        return f(m)
    return f"{f(m)} [{f(lo)}-{f(hi)}]"


def hs(b):
    if b >= 1 << 30:
        return f"{b >> 30} GiB"
    if b >= 1 << 20:
        return f"{b / 1048576:g} MiB"
    return f"{b >> 10} KiB"


ISAS = ["avx512z", "avx512y", "avx2", "sse42", "scalar"]
out = []
P = out.append

# --- noise notes
P("### Port-share probe (512-bit FMA GFLOP/s on core 0 at each group boundary)\n")
probes = defaultdict(list)
for f, n in NOTES:
    if "port_probe_gflops=" in n:
        g = n.split()[2]
        x = float(n.split("port_probe_gflops=")[1].split()[0])
        probes[g].append(x)
P("| group | samples | median | min | max |\n|---|---:|---:|---:|---:|")
for g, xs in probes.items():
    P(f"| {g} | {len(xs)} | {statistics.median(xs):.0f} | {min(xs):.0f} | {max(xs):.0f} |")
P("")

# --- tiers
TS = [32 << 10, 1 << 20, 16 << 20, 64 << 20, 1 << 30]
TN = ["L1 (32 KiB)", "L2 (1 MiB)", "L3 (16 MiB)", "L3 edge (64 MiB)", "RAM (1 GiB)"]
for kern, extra in [
    ("read", []),
    ("write", ["libc_memset", "rep_stosb"]),
    ("copy", ["libc_memcpy", "rep_movsb"]),
    ("triad", []),
    ("dot", []),
    ("ntwrite", []),
    ("ntcopy", []),
]:
    P(f"### {kern}, 1 core, GB/s\n")
    P("| ISA | " + " | ".join(TN) + " |\n|---|" + "---:|" * len(TS))
    for isa in ISAS + extra:
        P(
            f"| {isa} | "
            + " | ".join(
                fmt(
                    val(
                        "tiers",
                        kern,
                        isa,
                        1,
                        s,
                        hs(s).replace(" MiB", "M").replace(" KiB", "K").replace(" GiB", "G"),
                        "GB/s",
                    )
                )
                for s in TS
            )
            + " |"
        )
    P("")

# full sweep for zmm and avx2 read (tier edges)
P("### read, 1 core, full working-set sweep, GB/s\n")
sizes = sorted({k[4] for k in D if k[0] == "tiers" and k[1] == "read"})
P("| size | " + " | ".join(ISAS) + " |\n|---|" + "---:|" * len(ISAS))
for s in sizes:
    lab = hs(s).replace(" MiB", "M").replace(" KiB", "K").replace(" GiB", "G")
    P(
        f"| {hs(s)} | "
        + " | ".join(fmt(val("tiers", "read", isa, 1, s, lab, "GB/s"), rng=False) for isa in ISAS)
        + " |"
    )
P("")

P("### gather (random 4-byte loads), 1 core, G elements/s\n")
P("| ISA | " + " | ".join(TN) + " |\n|---|" + "---:|" * len(TS))
for isa in ISAS:
    P(
        f"| {isa} | "
        + " | ".join(
            fmt(
                val(
                    "tiers",
                    "gather",
                    isa,
                    1,
                    s,
                    hs(s).replace(" MiB", "M").replace(" KiB", "K").replace(" GiB", "G"),
                    "Gelem/s",
                )
            )
            for s in TS
        )
        + " |"
    )
P("")

P("### strided line touches (one vector load per stride), 1 core, GB/s of lines fetched\n")
P("| working set, stride | " + " | ".join(ISAS) + " |\n|---|" + "---:|" * len(ISAS))
for s, lab in [(32 << 10, "32K"), (1 << 20, "1M"), (64 << 20, "64M"), (1 << 30, "1G")]:
    for st in [64, 128, 256, 512, 1024, 4096]:
        P(
            f"| {lab}, {st} B | "
            + " | ".join(
                fmt(
                    val("tiers", "stride_lines", isa, 1, s, f"{lab}_stride{st}", "GB/s(lines*64)"),
                    rng=False,
                )
                for isa in ISAS
            )
            + " |"
        )
P("")

# --- latency
P("### dependent-load latency (random cycle over lines), ns per load\n")
lsz = sorted({k[4] for k in D if k[0] == "lat" and k[1] == "chase"})
P("| size | 2 MiB pages (THP) | 4 KiB pages |\n|---|---:|---:|")
for s in lsz:
    lab = hs(s).replace(" MiB", "M").replace(" KiB", "K").replace(" GiB", "G")
    P(
        f"| {hs(s)} | {fmt(val('lat', 'chase', 'thp', 1, s, lab, 'ns/load'))} | {fmt(val('lat', 'chase', '4k_pages', 1, s, lab, 'ns/load'))} |"
    )
P("")
P("### memory-level parallelism: k independent chains, effective ns per load\n")
P("| chains | 64 MiB THP | 64 MiB 4K | 1 GiB THP | 1 GiB 4K |\n|---:|---:|---:|---:|---:|")
for k in [1, 2, 4, 8, 12, 16, 24, 32]:
    c = []
    for s, lab in [(64 << 20, "64M"), (1 << 30, "1G")]:
        for pg in ["thp", "4k_pages"]:
            c.append(
                fmt(val("lat", "chase_mlp", pg, 1, s, f"{lab}_chains{k}", "ns/load(effective)"))
            )
    P(f"| {k} | {c[0]} | {c[1]} | {c[2]} | {c[3]} |")
P("")

# --- prefetch
for ws, lab in [(64 << 20, "64M"), (512 << 20, "512M")]:
    P(f"### streaming read with software prefetch, {lab}, 1 core, GB/s\n")
    P(
        "| distance | "
        + " | ".join(f"{i} t0" for i in ["avx512z", "avx2", "sse42", "scalar"])
        + " | "
        + " | ".join(f"{i} nta" for i in ["avx512z", "avx2"])
        + " |\n|---:|"
        + "---:|" * 6
    )
    for dist in [0, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
        c = [
            fmt(val("pf", "pfread", i, 1, ws, f"{lab}_t0_dist{dist}", "GB/s"), rng=False)
            for i in ["avx512z", "avx2", "sse42", "scalar"]
        ]
        c += [
            fmt(val("pf", "pfread", i, 1, ws, f"{lab}_nta_dist{dist}", "GB/s"), rng=False)
            if dist
            else "–"
            for i in ["avx512z", "avx2"]
        ]
        P(f"| {dist} B | " + " | ".join(c) + " |")
    P("")
    P(f"### blocks in random order, {lab}, 1 core, GB/s (no prefetch → prefetch next block)\n")
    P(
        "| block | "
        + " | ".join(["avx512z", "avx2", "sse42", "scalar"])
        + " |\n|---:|"
        + "---:|" * 4
    )
    for b in [1024, 4096, 16384, 65536]:
        c = []
        for i in ["avx512z", "avx2", "sse42", "scalar"]:
            a = val("pf", "blockrand", i, 1, ws, f"{lab}_block{b}_nopf", "GB/s")
            p = val("pf", "blockrand", i, 1, ws, f"{lab}_block{b}_swpf", "GB/s")
            c.append(f"{fmt(a, rng=False)} → {fmt(p, rng=False)}")
        P(f"| {b} B | " + " | ".join(c) + " |")
    P("")

# --- KV
P("### KV: reading one head out of H=8, 1 core, GB/s of that head\n")
for ws, lab in [(1 << 20, "1M"), (16 << 20, "16M"), (128 << 20, "128M"), (512 << 20, "512M")]:
    P(f"**cache {lab}**\n")
    P("| layout | " + " | ".join(ISAS) + " |\n|---|" + "---:|" * len(ISAS))
    P(
        "| head-major (contiguous) | "
        + " | ".join(
            fmt(val("kv", "kv_head_read", i, 1, ws, f"{lab}_H8_headmajor", "GB/s"), rng=False)
            for i in ISAS
        )
        + " |"
    )
    for ch in [64, 128, 256, 1024, 4096, 16384]:
        P(
            f"| {ch} B per head per step | "
            + " | ".join(
                fmt(val("kv", "kv_head_read", i, 1, ws, f"{lab}_H8_chunk{ch}", "GB/s"), rng=False)
                for i in ISAS
            )
            + " |"
        )
    P(
        "| all heads, one pass | "
        + " | ".join(
            fmt(val("kv", "kv_all_read", i, 1, ws, f"{lab}_allheads", "GB/s"), rng=False)
            for i in ISAS
        )
        + " |"
    )
    P("")
P("### KV append: one token row written at the end of a 512 MiB cache, ns per token\n")
P(
    "| row | "
    + " | ".join(f"{i}" for i in ["avx512z", "avx2", "sse42", "scalar"])
    + " |\n|---|"
    + "---:|" * 4
)
for row in [256, 512, 1024, 2048, 4096]:
    for v in ["store", "ntstore", "store_readback", "ntstore_readback"]:
        P(
            f"| {row} B, {v} | "
            + " | ".join(
                fmt(val("kv", "kv_append", i, 1, 512 << 20, f"row{row}_{v}", "ns/token"), rng=False)
                for i in ["avx512z", "avx2", "sse42", "scalar"]
            )
            + " |"
        )
P("")

# --- AMX
P("### AMX tile loads (16 rows x 64 B = 1 KiB) from KV layouts, 1 core, GB/s\n")
P(
    "| cache, heads, layout | tileload | tileload + sw prefetch | TDPBF16PS only (ceiling, as GB/s of tiles) | tileload + TDPBF16PS |\n|---|---:|---:|---:|---:|"
)
for ws, lab in [
    (32 << 10, "32K"),
    (1 << 20, "1M"),
    (16 << 20, "16M"),
    (128 << 20, "128M"),
    (512 << 20, "512M"),
]:
    for H in [1, 8, 16, 32]:
        for lay in ["packed16x64", "tokenmajor"]:
            p = f"{lab}_H{H}_{lay}"
            if val("amx", "tileload", "amx", 1, ws, p, "GB/s") is None:
                continue
            P(
                f"| {lab}, H={H}, {lay} | {fmt(val('amx', 'tileload', 'amx', 1, ws, p, 'GB/s'))} | {fmt(val('amx', 'tileload_swpf4', 'amx', 1, ws, p, 'GB/s'))} | {fmt(val('amx', 'tdpbf16_noload', 'amx', 1, ws, p, 'GB/s'))} | {fmt(val('amx', 'tileload+tdpbf16', 'amx', 1, ws, p, 'GB/s'))} |"
            )
P("")

# --- MT
P("### 1, 2 and 4 cores, aggregate GB/s (each thread its own region of the per-thread size)\n")
for kern in ["read", "write", "ntwrite", "copy", "triad"]:
    P(f"**{kern}**\n")
    P("| per thread | ISA | 1 core | 2 cores | 4 cores |\n|---|---|---:|---:|---:|")
    for per, lab in [
        (32 << 10, "32K"),
        (1 << 20, "1M"),
        (8 << 20, "8M"),
        (64 << 20, "64M"),
        (256 << 20, "256M"),
    ]:
        for isa in ["avx512z", "avx2", "sse42", "scalar"]:
            c = [
                fmt(val("mt", kern, isa, n, per * n, f"{lab}_per_thread", "GB/s"), rng=False)
                for n in [1, 2, 4]
            ]
            P(f"| {lab} | {isa} | " + " | ".join(c) + " |")
    P("")

# --- compute
P("### compute, 1 core unless noted\n")
P(
    "| ISA | FMA peak GFLOP/s | FMA peak 4 cores | GEMM micro-tile GFLOP/s (K=128, L1) | K=1024 (B in L2) | K=8192 | tail sum n=1..64, ns/call: scalar remainder → ISA tail |\n|---|---:|---:|---:|---:|---:|---|"
)
for isa in ISAS:
    fp1 = val("compute", "fma_peak", isa, 1, 0, "regs_only", "GFLOP/s")
    fp4 = val("compute", "fma_peak", isa, 4, 0, "regs_only", "GFLOP/s")
    gk = []
    for K in [128, 1024, 8192]:
        ks = [
            k
            for k in D
            if k[0] == "compute" and k[1] == "gemm_microtile" and k[2] == isa and f"_K{K}_" in k[5]
        ]
        gk.append(fmt(val(*ks[0])) if ks else "–")
    tr = val("compute", "tail_sum_n1to64", isa, 1, 0, "scalar_remainder", "ns/call")
    tm = val("compute", "tail_sum_n1to64", isa, 1, 0, "isa_tail(mask)", "ns/call")
    P(
        f"| {isa} | {fmt(fp1)} | {fmt(fp4)} | {gk[0]} | {gk[1]} | {gk[2]} | {fmt(tr, rng=False)} → {fmt(tm, rng=False)} |"
    )
P("")

# --- freq
P("### clock (GHz, from a dependent imul chain)\n")
P("| condition | GHz |\n|---|---:|")
for k in sorted(k for k in D if k[0] == "freq" and k[1] in ("clock_during",)):
    P(f"| {k[2]}, {'1 core' if k[3] == 1 else str(k[3]) + ' cores'} ({k[5]}) | {fmt(val(*k))} |")
for k in sorted(k for k in D if k[0] == "freq" and k[1] == "clock_after"):
    P(f"| after {k[2]} ({k[5]}) | {fmt(val(*k))} |")
for k in sorted(
    k for k in D if k[0] == "freq" and k[1] == "fma_with_neighbours" and "cycle" in k[5]
):
    P(f"| FLOP/cycle on core 0 with 3 neighbours on {k[2]} | {fmt(val(*k))} |")
P("")
P("### warm-up after 20 ms idle: FMA chunk time relative to the final window\n")
P("| ISA | first 10 chunks | chunks 10-100 | chunks 100-1000 |\n|---|---:|---:|---:|")
for isa in ISAS:
    w = []
    for lo, hi in [(0, 10), (10, 100), (100, 1000)]:
        ks = [
            k
            for k in D
            if k[0] == "freq"
            and k[1] == "warmup_chunk_time_vs_final"
            and k[2] == isa
            and f"_chunks{lo}-{hi}_" in k[5]
        ]
        xs = [x for k in ks for x in D[k]]
        w.append(f"{statistics.median(xs):.3f} ({min(xs):.2f}-{max(xs):.2f})" if xs else "–")
    P(f"| {isa} | " + " | ".join(w) + " |")
P("")

# --- dispatch
P("### dispatch cost on small calls, ns per call\n")
names = [
    "direct_call",
    "fnptr_set_once",
    "builtin_cpu_supports_per_call",
    "cpuid_per_call",
    "direct_target_scale",
    "ifunc_target_clones_scale",
]
P("| floats per call | " + " | ".join(names) + " |\n|---:|" + "---:|" * len(names))
for n in [64, 256, 1024, 4096, 16384]:
    P(
        f"| {n} | "
        + " | ".join(
            fmt(val("dispatch", "dispatch", nm, 1, n * 4, f"n{n}", "ns/call"), rng=False)
            for nm in names
        )
        + " |"
    )
P("")

# --- disk
dk = sorted(k for k in D if k[0] == "disk")
if dk:
    P("### block device (virtio, O_DIRECT)\n")
    P("| test | value |\n|---|---:|")
    for k in dk:
        P(f"| {k[1]} {k[5]} ({k[6]}) | {fmt(val(*k))} |")
    P("")

print("\n".join(out))
json.dump(
    {
        "|".join(map(str, k)): {
            "median": statistics.median(v),
            "min": min(v),
            "max": max(v),
            "passes": len(v),
        }
        for k, v in D.items()
    },
    open(out_json, "w", newline="\n"),
    indent=0,
    sort_keys=True,
)
