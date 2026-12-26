"""Read pinned Modular-AI records offline. See SLM3_EVIDENCE.md for the archive layout."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

# The study manifests cover inputs as well as outputs. Hash each manifest
# separately so an updated archive cannot silently change the comparison.
STUDIES = {
    243: (
        "bcir-uc8b-slm-vs-opt-study",
        30,
        "3c6f7613cdb6e60edef73e5236f8df70f3ab65935b00d8381e49596e9af5d052",
    ),
    245: (
        "bcir-track1-slm2-5-authorized-lookup-study",
        23,
        "4f657a02d7f7564c371e4d7973833695f87fa5db7f639a62744f28be3ee407fe",
    ),
    256: (
        "bcir-track1b-masked-rag-and-slm5-distill-study",
        22,
        "b88cebefa41c3e13b89314c58100e9fc7226aa6b78718664b5a4aa67c830fddc",
    ),
    257: (
        "bcir-kv-hw-math-codesign-study",
        44,
        "aa35a0779ebca76fd63be2e0944dcdbacac510d504d5a11383b4c0c3cde3d916",
    ),
}
LADDER_DIGEST = "7bdf6e92a5745dab96f9f4bce6ebe31dc045c3b62e644c9b0781e45970f24e46"


def require(ok, name):
    if not ok:
        raise ValueError(f"archive differs at {name}")


def archive(root, pr):
    return root / str(pr) / "BCIR Model Training"


def verified(root, pr):
    study, count, digest = STUDIES[pr]
    folder = archive(root, pr) / study
    raw = (folder / "MANIFEST.json").read_bytes()
    require(sha256(raw).hexdigest() == digest, study)
    seen = set()
    results = {}
    for entry in json.loads(raw)["files"]:
        name = entry["path"]
        path = folder / name
        require(path.resolve().is_relative_to(folder.resolve()) and name not in seen, path)
        seen.add(name)
        data = path.read_bytes()
        require(len(data) == entry["bytes"] and sha256(data).hexdigest() == entry["sha256"], path)
        if pr in (256, 257) and name.startswith("results/") and name.endswith(".json"):
            results[name] = json.loads(data)
    require(len(seen) == count, study)
    print(f"#{pr} verified {count} files")
    return results


def ladder(root):
    base = archive(root, 250) / "size-ladder-2026-12-24" / "runs"
    digest = sha256()
    metrics = (
        "kv2_T256",
        "kv4_T256",
        "mqar16_T256",
        "passkey_T256",
        "ordered_T256",
        "kv1_T1024",
        "ordered_T1024",
        "passkey_T1024",
    )
    print("#250 R1 %", *metrics)
    for stage, arm in (("stage1", "B0"), ("stage1", "MH11"), ("k1", "K1mh11h8"), ("a6", "A6")):
        rows = []
        for seed in (101, 202, 303):
            path = base / stage / "R1/lr0.0005" / f"{arm}_s{seed}.json"
            data = path.read_bytes()
            digest.update(data)
            row = json.loads(data)
            require((row["arm"], row["seed"], row["rung"]) == (arm, seed, "R1"), path)
            rows.append(row["eval"])
        print(arm, *(round(100 * mean(row[m]["acc"] for row in rows), 3) for m in metrics))
    require(digest.hexdigest() == LADDER_DIGEST, base)


def retrieval(files):
    arms = files["results/stage1b_masked_rag_sft.json"]["sft_results"]
    print("#256 exact minus shuffled BPB, raw and calibrated Fact16 flips")
    improved = 0
    for key, arm in arms.items():
        results = arm["eval"]
        delta = results["rag_48q"]["deltas"]
        flips = results["fact_16_h1_h2"]
        require(flips["n_facts"] == 16, key)
        improved += all(delta[p + "exact_vs_shuffled_bpb"] < 0 for p in ("ascii_", "non_ascii_"))
        print(
            key,
            delta["exact_vs_shuffled_bpb"],
            flips["fixed_weight_flip_count"],
            flips["calibrated_fixed_weight_flip_count"],
        )
    print("Both subsets improved", improved, "of", len(arms))
    methods = files["results/stage2b_slm5_relational_distill.json"]["arms"]["R1-HYBRID-H1-UC-SFT"][
        "methods"
    ]
    print("Joint head", methods["joint_relgram_xgram_nce"]["test_229_retrieval"])


def state_bytes(arm, language, width, tokens=4096):
    """Independent payload model for #257. Excludes allocators, weights and temporaries."""
    layers, d = (6, 256) if language else (4, 128)
    wide = arm in ("A2", "A6")
    heads, groups = (d // 64, 1) if wide else (4, 2)
    head = d // heads
    gqa = tokens * width * 2 * groups * head
    latent = width * (d // 2 + max(8, head // 4))
    mpk = heads * 32 * (4 * head + 8)
    wedge = 8 * (22 + 1)
    if arm in ("A1", "A2"):
        return layers * gqa
    if arm in ("A3", "A5"):
        # Pyramid redistribution preserves the total latent width.
        return layers * latent * tokens
    if arm == "A4":
        return layers * latent * ((tokens + 1) // 2)
    if arm == "A6":
        return (layers // 2) * (mpk + gqa)
    require(arm == "A7", arm)
    return (layers // 2) * latent * tokens + ((layers + 3) // 4) * mpk + wedge


def codesign(files):
    groups = {}
    for track, expected, tokens in (("r0", 11, 2662400), ("k6", 2, 1433600), ("l1", 11, 614400)):
        runs = {}
        for name, row in files.items():
            if not name.startswith(f"results/{track}_") or "_runs/" not in name:
                continue
            key = (row["arm"].split("_")[0], row["seed"])
            require(key not in runs and row["tokens"] == tokens and row["nan_inf"] == 0, name)
            language = track == "l1"
            unit, scale, digits = ("mib", 2**20, 3) if language else ("kib", 2**10, 2)
            for precision, width in (("f16", 2), ("fp32", 4)):
                predicted = state_bytes(key[0], language, width) / scale
                recorded = row[f"state_4k_{precision}_{unit}"]
                require(abs(predicted - recorded) <= 0.5 * 10**-digits, (name, precision))
            runs[key] = row
        require(len(runs) == expected, track)
        groups[track] = runs
    r0, l1 = groups["r0"], groups["l1"]
    require(r0.keys() == l1.keys(), "matched arms")
    metrics = ("kv1_T256", "ordered_T256", "kv1_T1024", "ordered_T1024")
    print("#257 R0 %", *metrics, "KiB, synthetic tok/s, L1 dev BPB minus A1 per seed and mean")
    for arm in sorted({a for a, _ in r0}):
        seeds = sorted(s for a, s in r0 if a == arm)
        rows = [r0[arm, s] for s in seeds]
        deltas = [l1[arm, s]["eval_bpb"]["dev"] - l1["A1", s]["eval_bpb"]["dev"] for s in seeds]
        print(
            arm,
            seeds,
            *(round(mean(r["eval_acc_pct"][m] for r in rows), 3) for m in metrics),
            mean(r["state_4k_f16_kib"] for r in rows),
            round(mean(r["cached_decode_tok_s"]["f16c_T4096"] for r in rows), 2),
            [round(d, 5) for d in deltas],
            round(mean(deltas), 6),
        )
    stage = files["results/stage0_haswell_ham_k5_mpk.json"]["k5_decode_600m_layer"]
    shape = stage["geometry"]
    sizes = {
        "GQA_TokenMajor_AVX2_FP32": 2 * shape["H_kv"] * shape["d_h"] * 4,
        "GQA_HeadMajor_AVX2_Online_FP32": 2 * shape["H_kv"] * shape["d_h"] * 4,
        "MLA_Absorbed_L1Pinned_F16C": (shape["d_c"] + shape["d_r"]) * 2,
    }
    times = {}
    for row in stage["rows"]:
        name = row["kernel"]
        if name in sizes:
            require(sizes[name] * row["T"] == row["layer_kv_kib"] * 1024, name)
            if row["T"] == 65536:
                times[name] = row["us_per_layer_2t"]
    print("K5 modeled bytes per token", sizes, "and measured 64K microseconds", times)
    print(
        "Token-major / online head-major",
        round(times["GQA_TokenMajor_AVX2_FP32"] / times["GQA_HeadMajor_AVX2_Online_FP32"], 3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    records = {pr: verified(root, pr) for pr in STUDIES}
    ladder(root)
    retrieval(records[256])
    codesign(records[257])


if __name__ == "__main__":
    main()
