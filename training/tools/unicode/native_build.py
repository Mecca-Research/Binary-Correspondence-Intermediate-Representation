#!/usr/bin/env python3
"""Compile an admitted Unicode generation. Only explicit callers load the resulting library."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from array import array
from pathlib import Path

import native_tables as nt
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1.corpus import inventory_digest
from bcir.frontends.cfront import compile_unit
from bcir.hosted.training.unicode_native import NativeUnicode, library, P, U, L

ROOT = nt.fetch.TRAINING.parent
C = ROOT / "runtime/c"
CPP = ROOT / "runtime/cpp"
DEFAULT = ROOT / "build/unicode-native"
SHIFTS = (0, *range(4, 13))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def emit(directory, shift):
    """Specialize the two hot integer operations through CSUB and K_BCIR."""
    shift = shift or 6
    source = f"""uint32_t uc_page(uint32_t point) {{ return point >> {shift}; }}
uint32_t uc_mix(uint32_t key) {{
    uint32_t hash = key * 2654435761u;
    return hash ^ (hash >> 16);
}}"""
    result = compile_unit(source, check_clang=bool(shutil.which("clang")))
    if (
        result.equivalence == "MISMATCH"
        or not result.is_clean
        or set(result.emitted) != {"uc_mix", "uc_page"}
    ):
        raise ValueError(f"Unicode kernel lowering: {result.diagnostics}")
    header = f"#define BCIR_UC_SHIFT {shift}u\n"
    for name in ("uc_page", "uc_mix"):
        header += result.emitted[name].replace("static uint32_t ", "static inline uint32_t ") + "\n"
    (directory / "bcir_uc_specialized.h").write_text(header, encoding="utf-8", newline="\n")
    (directory / "kernels.c").write_text(source + "\n", encoding="utf-8", newline="\n")
    (directory / "kernels.txt").write_text(
        "\n".join(result.explain.values()), encoding="utf-8", newline="\n"
    )
    return result.attestation


def compile_library(directory, shift, opt, *, specialized=True, probe_only=False):
    if shift not in SHIFTS or opt not in ("O2", "O3", "Os"):
        raise ValueError("unknown native configuration")
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    plans = emit(directory, shift) if specialized else {}
    manifest = json.loads((ROOT / "runtime/manifest.json").read_text(encoding="utf-8"))
    cc = os.environ.get("CC", "cc")
    cxx = os.environ.get("CXX", "c++")
    inputs = [(C, name) for name in manifest["libraries"]["bcir_unicode"]["sources"]]
    for unit, name in (("bcir_base", "bcir_sha256.c"), ("bcir_asn1", "bcir_asn1.c")):
        if name not in manifest["libraries"][unit]["sources"]:
            raise ValueError("missing native dependency")
        inputs.append((C, name))
    inputs.extend(
        (CPP, n)
        for n in manifest["seam_libraries"]["bcir_solver"]["sources"]
        if n == "bcir_uc_compiler.cpp" or (not probe_only and n == "bcir_asn1_lower.cpp")
    )
    common = [
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        f"-I{C}",
        f"-I{CPP}",
        f"-I{directory}",
    ]
    objects = []
    for base, name in inputs:
        path = base / name
        obj = directory / (path.stem + ".o")
        objects.append(str(obj))
        if base == CPP:
            argv = [cxx, "-std=c++23", "-fno-rtti"]
        else:
            argv = [cc, "-std=c11", "-ffreestanding"]
            if specialized:
                argv.append("-DBCIR_UC_COMPILED")
        subprocess.run([*argv, *common, "-" + opt, "-c", str(path), "-o", str(obj)], check=True)
    binary = directory / "libbcir_unicode.so"
    subprocess.run([cxx, "-shared", *objects, "-o", str(binary)], check=True)
    lib = library(binary)
    if probe_only:
        return lib, {}
    return lib, {
        "plans": plans,
        "library_sha256": sha(binary.read_bytes()),
        "opt": opt,
        "schema": schema_check(lib),
        "shift": shift,
    }


def schema_check(lib):
    """PORT-9's parser and lowering must agree with the oracle on the actual module."""

    class Module(ct.Structure):
        _fields_ = [("source", P), ("sl", L), ("name", P), ("nl", L), ("text", P), ("tl", L)]

    path = ROOT / "bcir/asn1/BCIR-Unicode.asn1"
    text = path.read_bytes()
    oracle = compile_module(text.decode("utf-8"), path.name)
    name = b"BCIR-Unicode"
    module = Module(
        ct.cast(ct.c_char_p(b"uc"), P),
        2,
        ct.cast(ct.c_char_p(name), P),
        len(name),
        ct.cast(ct.c_char_p(text), P),
        len(text),
    )
    target = ct.create_string_buffer(65536)
    n = L()
    census = lib.bcir_asn1_census
    census.argtypes = [P, L, P, L, U, P, P, L, P]
    if census(ct.byref(module), 1, None, 0, 1, None, target, len(target), ct.byref(n)):
        raise ValueError("native ASN.1 module lowering refused")
    first, *lines = target[: n.value].decode().splitlines()
    # its types, and not what else is said under the row
    types = [line[2:] for line in lines if line.startswith("I ")]
    row = json.loads(first.removeprefix('M "uc/BCIR-Unicode" '))
    expected = inventory_digest(oracle)
    if (
        row.get("status") != "compiled"
        or row.get("digest") != expected
        or sha("\n".join(types).encode()) != expected
    ):
        raise ValueError("PORT-9 type inventories differ")
    return row


def layout(lib, cold, shift):
    if shift not in SHIFTS or cold[4] or cold[5]:
        raise ValueError("expected an unindexed profile and supported page shift")
    if not shift:
        return cold.tobytes()
    count = cold[1]
    starts = cold[50 : 50 + nt.WIDTH * count : nt.WIDTH]
    pages = array("I", [0]) * (nt.LIMIT + (nt.LIMIT >> shift))
    n = L()
    rc = lib.bcir_uc_pages(
        (U * count).from_buffer(starts),
        count,
        nt.LIMIT,
        shift,
        None,
        (U * len(pages)).from_buffer(pages),
        len(pages),
        ct.byref(n),
    )
    if rc:
        raise ValueError(f"native page compiler refusal {rc}")
    result = cold + pages[: n.value]
    result[4], result[5] = shift, n.value
    return result.tobytes()


def attest_driver(stage, work, *, driver=None):
    """Run the native CSUB compiler and compare its output with both input and oracle."""
    if driver is None:
        tree = work / "cmake"
        subprocess.run(
            [
                "cmake",
                "-S",
                str(ROOT),
                "-B",
                str(tree),
                "-DBCIR_BUILD_HARNESSES=OFF",
                "-DBCIR_BUILD_CPP=OFF",
                "-DBCIR_BUILD_MLIR=OFF",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            ["cmake", "--build", str(tree), "--parallel", "2", "--target", "bcir-cc"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        driver = tree / "runtime/c/bcir-cc"
    # Hold all six freestanding units to the same verifier as the CSUB ratchet.
    manifest = json.loads((ROOT / "runtime/manifest.json").read_text(encoding="utf-8"))
    accepted = {}
    for name in manifest["libraries"]["bcir_unicode"]["sources"]:
        unit = C / name
        subprocess.run(
            [str(driver.resolve()), "-I", str(C), "-o", os.devnull, str(unit)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        accepted[name] = sha(unit.read_bytes())
    source = stage / "kernels.c"
    emitted = subprocess.check_output([str(driver.resolve()), "--emit-c", str(source)])
    (stage / "kernels.native.c").write_bytes(emitted)
    harness = work / "compare.c"
    harness.write_text(
        """#include <stdint.h>
#include "kernels.c"
#define bcir_uc_page oracle_page
#define bcir_uc_mix oracle_mix
#include "bcir_uc_specialized.h"
#undef bcir_uc_page
#undef bcir_uc_mix
#include "kernels.native.c"
int main(void) {
    for (uint32_t i = 0; i < 0x110000; i++) {
        uint32_t key = i * 0x9e3779b1u;
        if (bcir_uc_page(i) != uc_page(i) || oracle_page(i) != uc_page(i) ||
            bcir_uc_mix(key) != uc_mix(key) || oracle_mix(key) != uc_mix(key))
            return 1;
    }
    return 0;
}
""",
        encoding="utf-8",
        newline="\n",
    )
    exe = work / "compare"
    subprocess.run(
        [os.environ.get("CC", "cc"), "-std=c11", "-O2", f"-I{stage}", str(harness), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True)
    return {
        "driver_sha256": sha(driver.read_bytes()),
        "verified_units": accepted,
        "emitted_sha256": sha(emitted),
        "input_sha256": sha(source.read_bytes()),
        "test_points": nt.LIMIT,
    }


def build(directory, shift=6, opt="O3", *, driver=None, profile=nt.generation.PROFILE):
    """Publish to a fresh directory only after both native readers accept."""
    directory = directory.resolve()
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp) / "stage"
        lib, meta = compile_library(stage, shift, opt)
        meta["native_cfront"] = attest_driver(stage, Path(temp), driver=driver)
        source = nt.fetch.character_input(profile)
        cold, der = nt.lower(source)
        image = layout(lib, cold, shift)
        backend = NativeUnicode(lib, image, sha(image), der, generation=image[32:64].hex())
        if backend.field(65, 15) != b"LATIN CAPITAL LETTER A":
            raise ValueError("native record projection failed")
        (stage / "unicode.bin").write_bytes(image)
        (stage / "records.der").write_bytes(der)
        (stage / "LICENSE-UNICODE.txt").write_bytes(source.notice)
        meta.update(
            image_sha256=sha(image),
            records_sha256=sha(der),
            words=len(image) // 4,
            generation=image[32:64].hex(),
            break_pins=image[64:96].hex(),
        )
        (stage / "receipt.json").write_text(
            json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        for obj in stage.glob("*.o"):
            obj.unlink()
        stage.rename(directory)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--shift", type=int, choices=SHIFTS, default=6)
    parser.add_argument("--opt", choices=("O2", "O3", "Os"), default="O3")
    parser.add_argument("--bcir-cc", type=Path, help="reuse a trusted local bcir-cc executable")
    parser.add_argument(
        "--profile", choices=nt.generation.records.REPERTOIRES, default=nt.generation.PROFILE
    )
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.out, args.shift, args.opt, driver=args.bcir_cc, profile=args.profile),
            sort_keys=True,
        )
    )
