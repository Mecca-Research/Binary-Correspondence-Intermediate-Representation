"""Public research lineage of the Intel driver. Advisory only, never ISA permission."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Study:
    pr: int
    merge: str
    warehouse: tuple[int, ...]
    operations: tuple[str, ...]
    contract: str

    @property
    def sources(self):
        root = "https://github.com/Mecca-Research/"
        return (
            root + f"Binary-Correspondence-Intermediate-Representation/pull/{self.pr}",
            *(root + f"Modular-AI/pull/{n}" for n in self.warehouse),
        )


STUDIES = (
    Study(
        845,
        "1d579eb52679bd564de58e2d1069f213ae4e3906",
        (240,),
        (
            "projection",
            "train",
        ),
        "Haswell-EP ASM-1..6. Preserve the AVX2+FMA 6x16 reduction and explicit FP contraction.",
    ),
    Study(
        848,
        "6d8c16f9a627b0afae3279017eadd6893868566b",
        (242,),
        ("evidence",),
        "Hold the 4.8M backbone and stream fixed across memory arms.",
    ),
    Study(
        849,
        "32d8a41d1b22e089529514dcead04009c940a22a",
        (240,),
        ("train",),
        "Use corrected isolated pre-eval RSS and uncontended decode. Keep fact probes separate.",
    ),
    Study(
        857,
        "a85c76e59b93095f6a675c6b4ebf2a75799ff357",
        (247,),
        ("evidence",),
        "Check relation keys, order permutations, edits and absent evidence under fixed weights.",
    ),
    Study(
        860,
        "a73944079b1d9d23931eb11188d242b138946b38",
        (249,),
        (
            "ham",
            "streampack",
        ),
        "Measure cache-sized streams, dependent loads, layout and dispatch cost independently.",
    ),
    Study(
        861,
        "7d13fbe637e10721de93cb7f426f3fabe1f9b4b9",
        (259,),
        (
            "train",
            "streampack",
        ),
        "Use the documented wedge and Poisson mixer semantics. Preserve strict prefix masking.",
    ),
    Study(
        863,
        "5eb3cadefb3896f520b5699d0d9cbc02fb9a52c7",
        (
            257,
            264,
        ),
        (
            "ham",
            "projection",
        ),
        "KERN_8..12. Respect KV packing, registry identities, scales and logical order.",
    ),
    Study(
        868,
        "5c0f54feab143dcfdf717c5465a5caa6489181e2",
        (
            250,
            262,
        ),
        ("train",),
        "4.4M language ladder. Keep three seeds and separate recall from language.",
    ),
    Study(
        872,
        "b9f31d3fdb2ef0d455c24eacb956efb4f156b426",
        (267,),
        (
            "train",
            "projection",
        ),
        "KERN_13..17. Preserve full loss, adjoint and update trajectories across worker counts.",
    ),
    Study(
        877,
        "f1837a8f8a42dadd560ef1e6811d1b38b1808ea4",
        (272,),
        (
            "streampack",
            "train",
        ),
        "Pilot ABI 6. Require MPK and wedge records 25..30 and compatible update groups.",
    ),
    Study(
        880,
        "1d0883d5baf7731e846f4b22d1e439e9f40c5d7a",
        (275,),
        ("train",),
        "13.3M MGWG vs B0. Keep token budget and parameter scale explicit.",
    ),
    Study(
        883,
        "943b31cc5a3e0b7a619ca3dcb9ee031b24029b32",
        (278,),
        (
            "ham",
            "projection",
        ),
        "KERN_16 v2 and 18. Compare blocked attention and head-major decode separately.",
    ),
    Study(
        886,
        "2dd80f37b474ec41d7aefa1f73ce22e7aa7e1baa",
        (281,),
        (
            "train",
            "projection",
        ),
        "KERN_19..20. Reuse packed B strips, account for pool placement and prepack refresh.",
    ),
    Study(
        902,
        "7421f8029ca6d4a4a8fa222310e1a05dfee9241b",
        (296,),
        (
            "evidence",
            "train",
        ),
        "Preserve sealed traces, multiplicity and calibrated abstention under grouped reads.",
    ),
    Study(
        903,
        "ea28ad9afbb972774593554d1e26008247dddba7",
        (297,),
        (
            "evidence",
            "train",
            "projection",
        ),
        "Keep the two-worker control, exact Q15 distances, verified answers and trajectory hashes.",
    ),
)


def references(operation):
    return tuple(s for s in STUDIES if operation in s.operations)
