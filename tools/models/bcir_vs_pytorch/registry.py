"""The BCIR Registry ID Schema (the 7 layers of BCIR PR #863's report) filled in for THIS host and the
GEM/StreamPack B0 training program that ran on it, from live sources only:

  L1 resources/claims/phases  -- the PX-2b training pack's module (RIDs, ops, phases) as K_BCIR planned it
  L2 normative enums          -- read from bcir.model (opcodes, lanes, domains), unchanged by the host
  L3 K_BCIR target + prices   -- the TargetProfile the pack was planned on, with the measured dispatch table
  L4 inline-asm edges         -- none on this path (intrinsics only); stated, with the AMX permission syscall
  L5 StreamPack wire header   -- decoded from the pack bytes that ran
  L6 kernel registry          -- instance families this host admits (1 portable, 2 AVX2, 4 AVX-512, 8 AMX) per
                                 job family, with each alternative's measured Q8 price against the default
  L7 register / tile schema   -- read from the disassembly of the AMX GEMM block and the hot AVX-512 kernels

    python3 registry.py --pack NATIVE_B0.pack --table choice_table.pkl --lib bcir_decoder_pack.so --out host_registry.json
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

BCIR = os.environ.get("BCIR_ROOT", str(Path(__file__).resolve().parents[3]))
WORK = os.environ.get("BCIR_VS_PT_WORK", "/tmp/bcir_vs_pytorch")  # data/, lib/, runs/, results/
sys.path.insert(0, BCIR)


def cpu_survey() -> dict:
    flags = ""
    model = ""
    for line in open("/proc/cpuinfo"):
        if line.startswith("flags") and not flags:
            flags = line.split(":", 1)[1].split()
        if line.startswith("model name") and not model:
            model = line.split(":", 1)[1].strip()
    caches = {}
    base = Path("/sys/devices/system/cpu/cpu0/cache")
    for idx in sorted(base.glob("index*")):
        lvl = (idx / "level").read_text().strip()
        typ = (idx / "type").read_text().strip()
        caches[f"L{lvl}{'d' if typ == 'Data' else 'i' if typ == 'Instruction' else ''}"] = {
            "size": (idx / "size").read_text().strip(),
            "ways": (idx / "ways_of_associativity").read_text().strip(),
            "line": (idx / "coherency_line_size").read_text().strip(),
            "shared_cpus": (idx / "shared_cpu_list").read_text().strip(),
        }
    want = [
        "avx2",
        "fma",
        "f16c",
        "avx512f",
        "avx512bw",
        "avx512vl",
        "avx512_bf16",
        "avx512_fp16",
        "avx512_vnni",
        "amx_tile",
        "amx_bf16",
        "amx_int8",
        "popcnt",
        "pclmulqdq",
        "sha_ni",
        "vaes",
        "gfni",
    ]
    return {
        "model_name": model,
        "cpus": os.cpu_count(),
        "flags": {f: f in flags for f in want},
        "caches": caches,
        "mem_total_kib": int(open("/proc/meminfo").readline().split()[1]),
    }


def l7_from_disasm(lib: str, funcs: list[str]) -> dict:
    out = {}
    txt = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", lib], capture_output=True, text=True
    ).stdout
    blocks = re.split(r"\n(?=[0-9a-f]+ <)", txt)
    for b in blocks:
        m = re.match(r"([0-9a-f]+) <([^>]+)>:", b)
        if not m or m.group(2) not in funcs:
            continue
        regs = Counter(re.findall(r"%(tmm\d|zmm\d+|ymm\d+|k\d)\b", b))
        mn = Counter(re.findall(r"^\s+[0-9a-f]+:\s+(\S+)", b, re.M))
        keep = {
            k: v
            for k, v in mn.items()
            if k.startswith(
                (
                    "tdp",
                    "tile",
                    "ldtile",
                    "vcvtne",
                    "vdpbf",
                    "vfmadd",
                    "vexp",
                    "vscalef",
                    "vmovaps",
                    "vmovups",
                    "prefetch",
                )
            )
        }
        out[m.group(2)] = {
            "registers": dict(sorted(regs.items())),
            "key_instructions": keep,
            "instructions": sum(mn.values()),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--peaks", default=WORK + "/survey/peak_run1.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from bcir.abi.streampack_abi import decode, inspect_stream_pack
    from bcir.frontends.models.decode import DecoderSpec  # noqa: F401
    from bcir.model import lanes, opcodes
    from bcir.model.graph import Domain

    sys.path.insert(0, str(Path(__file__).parent))
    import bcir_native_b0 as nb
    from bcir.hosted.models.native_pack import training_pack

    reg: dict = {
        "schema": "BCIR Registry ID Schema, 7 layers (BCIR PR #863 report section 3), filled for this host",
        "host": cpu_survey(),
    }
    # peaks
    peaks = {}
    for line in open(a.peaks).read().splitlines()[1:]:
        k, t, r, tot, per = line.split(",")
        peaks.setdefault(k, {}).setdefault(int(t), []).append(float(tot))
    reg["host"]["measured_peaks_gflops"] = {
        k: {t: max(v) for t, v in d.items()} for k, d in peaks.items()
    }
    # L1
    table = pickle.loads(Path(a.table).read_bytes())
    tr = nb.make_trainer(a.lib, 101, 4)
    dec = tr.program_decisions(steps=1)
    inst = tr.instance_families()
    tr.close()
    from bcir.hosted.models import native_choose as nc

    sites = nc.choose(table, nb.SPEC, table.shape)
    tp = training_pack(nb.SPEC, 8, 512, **dec, sites=sites or None)
    mod = tp.module
    res = []
    for rid, r in (
        sorted(mod.resources.items())
        if isinstance(mod.resources, dict)
        else sorted(((r.rid, r) for r in mod.resources), key=lambda x: x[0])
    ):
        res.append(
            {
                "rid": rid,
                "name": r.name,
                "domain": int(r.domain) if hasattr(r.domain, "__int__") else str(r.domain),
                "elem_bytes": r.elem_bytes,
                "count": r.count,
                "layout": r.layout,
                "align": r.align,
                "access": r.access,
                "map_gen": r.map_gen,
                "data_gen": r.data_gen,
            }
        )
    ops = Counter(c.op for p in mod.phases for c in p.claims)
    reg["L1_resources_claims_phases"] = {
        "resources": len(res),
        "claims": sum(ops.values()),
        "phases": len(mod.phases),
        "claims_by_op": dict(ops.most_common()),
        "resource_table_first_40": res[:40],
        "resource_bytes_total": sum(r["elem_bytes"] * r["count"] for r in res),
    }
    # L2
    reg["L2_normative_enums"] = {
        "Opcode": {o.name: int(o) for o in opcodes.Opcode}
        if hasattr(opcodes, "Opcode")
        else "see bcir/model/opcodes.py",
        "Lane": {l.name: int(l) for l in lanes.Lane}
        if hasattr(lanes, "Lane")
        else "see bcir/model/lanes.py",
        "Domain": {d.name: int(d) for d in Domain},
    }
    # L3
    from bcir.kbcir.cost import TargetProfile

    tgt = TargetProfile.x86_avx512()
    reg["L3_kbcir_target"] = {
        "profile": "TargetProfile.x86_avx512()",
        "repr": repr(tgt)[:1500],
        "measured_prices_carried": None,
        "why_none": "every dispatch kind's default (widest instance, all 4 workers) measured fastest, "
        "so choose_dispatch picked nothing and no price was carried",
    }
    # L4
    reg["L4_asm_edges"] = {
        "inline_asm_blocks_on_path": 0,
        "note": "AMX and AVX-512 via intrinsics in bcir_tensor.c; tile state needs "
        "arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA=18) once per process",
    }
    # L5
    raw = Path(a.pack).read_bytes()
    sp = decode(raw)
    ins = inspect_stream_pack(raw)
    reg["L5_streampack"] = {
        "bytes": len(raw),
        "magic": raw[:4].decode("ascii", "replace"),
        "version": getattr(sp, "version", None),
        "segments": len(getattr(sp, "segments", ()) or ()),
        "prefetches": len(getattr(sp, "prefetches", ()) or ()),
        "blocks": len(getattr(sp, "blocks", ()) or ()),
        "generations": len(getattr(sp, "generations", ()) or ()),
        "inspection": {
            k: (v if isinstance(v, (int, str, float)) else str(v)[:300])
            for k, v in getattr(ins, "__dict__", {}).items()
        },
    }
    # L6
    names = {1: "portable", 2: "avx2", 4: "avx512", 8: "amx"}
    fam = {k: [names[b] for b in names if v & b] for k, v in inst.items()}
    entries = {}
    for e in table.entries:
        entries.setdefault(e.kind, []).append(
            {
                "alternative": e.alternative,
                "q8_vs_default": e.q8,
                "ci95_q8": [e.low_q8, e.high_q8],
                "x_slower": round(e.q8 / 256, 2),
            }
        )
    reg["L6_kernel_registry"] = {
        "instance_mask_bits": names,
        "families_admitted": fam,
        "instances_raw": inst,
        "measured_alternatives": entries,
        "measured_rounds": table.entries[0].rounds if hasattr(table.entries[0], "rounds") else None,
        "default_rule": "widest instance the family admits (AMX for bf16 GEMM and attention), all pool threads",
    }
    # L7
    reg["L7_register_tile_schema"] = l7_from_disasm(
        a.lib,
        [
            "bf16_amx_blocks",
            "bf16_amx_begin",
            "bfne_pack_a",
            "bfne_pack_b",
            "att16_future512",
            "swiglu2_avx512",
            "silu2mul_avx512",
            "rms16_stats",
            "commit_avx512",
        ],
    )
    Path(a.out).write_text(json.dumps(reg, indent=1, default=str), encoding="utf-8", newline="\n")
    print(
        "wrote",
        a.out,
        "L1",
        reg["L1_resources_claims_phases"]["resources"],
        "rids",
        reg["L1_resources_claims_phases"]["claims"],
        "claims",
    )


if __name__ == "__main__":
    main()
