#!/usr/bin/env python3
"""Draw the three study figures from summary.json (static PNG, light mode).
Usage: python3 -I plot_figures.py summary.json OUTDIR"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

S = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
C = {"avx512z": "#257de0", "avx2": "#f47230", "sse42": "#00b894", "scalar": "#f2a600"}
NAME = {
    "avx512z": "AVX-512 zmm",
    "avx2": "AVX2+FMA",
    "sse42": "SSE4.2",
    "scalar": "scalar",
}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TXT2,
        "xtick.color": TXT2,
        "ytick.color": TXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def g(*k):
    v = S.get("|".join(map(str, k)))
    return None if v is None else v["median"]


def lab(b):
    if b >= 1 << 30:
        return f"{b >> 30}G"
    if b >= 1 << 20:
        return f"{b / 1048576:g}M"
    return f"{b >> 10}K"


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# fig 1: read bandwidth vs working set
sizes = sorted({int(k.split("|")[4]) for k in S if k.startswith("tiers|read|avx512z|1|")})
fig, ax = plt.subplots(figsize=(9, 5))
for isa in ["avx512z", "avx2", "sse42", "scalar"]:
    ys = [g("tiers", "read", isa, 1, s, lab(s), "GB/s") for s in sizes]
    ax.plot(sizes, ys, color=C[isa], linewidth=2, marker="o", markersize=4, label=NAME[isa])
for x, t in [
    (48 << 10, "L1d 48 KiB"),
    (2 << 20, "L2 2 MiB"),
    (64 << 20, "end of L3 band"),
]:
    ax.axvline(x, color=TXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(x, 205, " " + t, color=TXT2, fontsize=9, va="top")
ax.set_xscale("log", base=2)
ax.set_xticks(sizes[::2])
ax.set_xticklabels([lab(s) for s in sizes[::2]])
ax.set_ylim(0, 210)
ax.set_xlim(sizes[0] / 1.3, sizes[-1] * 1.4)
ax.set_xlabel("working set")
ax.set_ylabel("read bandwidth, one core (GB/s)")
ax.set_title("Read bandwidth by ISA level and working set", color=TXT, loc="left")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.86, 0.86))
style(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_read_bandwidth_by_isa_and_tier.png", dpi=150)

# fig 2: latency vs size and memory-level parallelism (two panels, one axis each)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
lz = sorted({int(k.split("|")[4]) for k in S if k.startswith("lat|chase|thp|")})
for pg, col, nm in [
    ("thp", C["avx512z"], "2 MiB pages"),
    ("4k_pages", C["avx2"], "4 KiB pages"),
]:
    ys = [g("lat", "chase", pg, 1, s, lab(s), "ns/load") for s in lz]
    a1.plot(lz, ys, color=col, linewidth=2, marker="o", markersize=4, label=nm)
    a1.annotate(
        nm,
        (lz[-1], ys[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        color=TXT,
        fontsize=9,
    )
a1.set_xscale("log", base=2)
a1.set_yscale("log")
a1.set_xticks(lz[::3])
a1.set_xticklabels([lab(s) for s in lz[::3]])
a1.set_xlim(lz[0] / 1.3, lz[-1] * 6)
a1.set_yticks([2, 5, 10, 20, 50, 100, 200])
a1.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
a1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a1.set_xlabel("working set (random cycle over cache lines)")
a1.set_ylabel("ns per dependent load")
a1.set_title("Load latency", color=TXT, loc="left")
style(a1)
ks = [1, 2, 4, 8, 12, 16, 24, 32]
for pg, col, nm in [
    ("thp", C["avx512z"], "2 MiB pages"),
    ("4k_pages", C["avx2"], "4 KiB pages"),
]:
    ys = [g("lat", "chase_mlp", pg, 1, 1 << 30, f"1G_chains{k}", "ns/load(effective)") for k in ks]
    a2.plot(ks, ys, color=col, linewidth=2, marker="o", markersize=4, label=nm)
    a2.annotate(
        nm,
        (ks[-1], ys[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        color=TXT,
        fontsize=9,
    )
a2.set_xscale("log", base=2)
a2.set_yscale("log")
a2.set_xticks(ks)
a2.set_xticklabels([str(k) for k in ks])
a2.set_xlim(0.8, 70)
a2.set_yticks([5, 10, 20, 50, 100, 200])
a2.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
a2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a2.set_xlabel("independent chains (1 GiB working set)")
a2.set_ylabel("effective ns per load")
a2.set_title("Misses in flight", color=TXT, loc="left")
style(a2)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_latency_and_memory_parallelism.png", dpi=150)

# fig 3: KV one-head read at 512 MiB and AMX tile loads packed vs token-major
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
rows = [
    ("head-major", "512M_H8_headmajor"),
    ("16 KiB blocks", "512M_H8_chunk16384"),
    ("1 KiB blocks (AMX tile)", "512M_H8_chunk1024"),
    ("128 B per token", "512M_H8_chunk128"),
    ("64 B per token", "512M_H8_chunk64"),
]
vals = [g("kv", "kv_head_read", "avx512z", 1, 512 << 20, p, "GB/s") for _, p in rows]
yy = list(range(len(rows)))[::-1]
a1.barh(yy, vals, height=0.55, color=C["avx512z"])
for y, v in zip(yy, vals, strict=True):
    a1.text(v + 0.2, y, f"{v:.1f}", va="center", color=TXT, fontsize=9)
a1.set_yticks(yy)
a1.set_yticklabels([r[0] for r in rows])
a1.set_xlabel("GB/s of one head's data (zmm, one core)")
a1.set_title("Reading one of 8 heads from a 512 MiB cache", color=TXT, loc="left")
a1.set_xlim(0, max(vals) * 1.18)
style(a1)
a1.grid(axis="y", visible=False)
sz = [(1 << 20, "1M"), (16 << 20, "16M"), (128 << 20, "128M"), (512 << 20, "512M")]
xs = range(len(sz))
pk = [g("amx", "tileload", "amx", 1, s, f"{lab_}_H8_packed16x64", "GB/s") for s, lab_ in sz]
tm = [g("amx", "tileload", "amx", 1, s, f"{lab_}_H8_tokenmajor", "GB/s") for s, lab_ in sz]
w = 0.36
a2.bar(
    [x - w / 2 - 0.01 for x in xs],
    pk,
    width=w,
    color=C["avx512z"],
    label="packed 16 x 64 B blocks",
)
a2.bar(
    [x + w / 2 + 0.01 for x in xs],
    tm,
    width=w,
    color=C["avx2"],
    label="token-major rows",
)
for x, p, t in zip(xs, pk, tm, strict=True):
    a2.text(x - w / 2, p + 0.8, f"{p:.0f}", ha="center", color=TXT, fontsize=9)
    a2.text(x + w / 2, t + 0.8, f"{t:.0f}", ha="center", color=TXT, fontsize=9)
a2.set_xticks(list(xs))
a2.set_xticklabels([s[1] + "iB" for s in sz])
a2.set_xlabel("cache size (8 heads, one head read)")
a2.set_ylabel("AMX tile-load GB/s, one core")
a2.set_title("AMX tile loads by KV layout", color=TXT, loc="left")
a2.legend(frameon=False)
style(a2)
a2.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_kv_layouts_and_amx_tiles.png", dpi=150)
print("ok")
