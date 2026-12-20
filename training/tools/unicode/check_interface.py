#!/usr/bin/env python3
"""Optional cross-PR check. Use a trusted IF-5b+ checkout without adding it to main."""

import argparse
import ctypes as c
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from native_build import ROOT, sha

GENERATE = r"""
from bcir.asn1.cgen import generate
from bcir.frontends.asn1 import compile_module
from pathlib import Path
import sys
source=Path(sys.argv[1])
out=Path(sys.argv[2])
types=compile_module(source.read_text(encoding="utf-8"),source.name).module.types
unit=generate(types,["UnicodeRecords"],prefix="ucx_",rules=["der"])
(out/"ucx_codec.h").write_text(unit.header,encoding="utf-8",newline="\n")
(out/"ucx_codec.c").write_text(unit.source,encoding="utf-8",newline="\n")
"""


class Records(c.Structure):
    _fields_ = [("n", c.c_size_t), ("v", c.c_void_p)]


class Arena(c.Structure):
    _fields_ = [("base", c.c_void_p), ("cap", c.c_size_t), ("used", c.c_size_t)]


def check(tree, records):
    raw = records.read_bytes()
    if sha(raw) != "f3b8819b42e2265fe2dd4ae16fce8694538acdf483df394c00a7a818cf257d8a":
        raise ValueError("expected the UC-8a generation")
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        source = ROOT / "bcir/asn1/BCIR-Unicode.asn1"
        subprocess.run(
            [sys.executable, "-E", "-c", GENERATE, str(source), temp], cwd=tree, check=True
        )
        runtime = tree.resolve() / "runtime/c"
        binary = directory / "codec.so"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O2",
                "-fPIC",
                "-shared",
                f"-I{runtime}",
                "ucx_codec.c",
                str(runtime / "bcir_asn1.c"),
                str(runtime / "bcir_runtime.c"),
                "-o",
                str(binary),
            ],
            cwd=directory,
            check=True,
        )
        lib = c.CDLL(str(binary))
        scratch = c.create_string_buffer(4 << 20)
        value = Records()
        decoder = lib.ucx_der_decode_UnicodeRecords
        strict = lib.ucx_der_decode_der_UnicodeRecords
        encoder = lib.ucx_der_encode_UnicodeRecords
        decoder.argtypes = strict.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p, c.c_void_p]
        encoder.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_void_p]
        encoded = c.create_string_buffer(len(raw))
        size = c.c_size_t()
        ber = b"\x30\x80" + raw[2 + (raw[1] & 127) :] + b"\x00\x00"
        for func, data, ok in (
            (strict, raw, True),
            (decoder, ber, True),
            (strict, ber, False),
            (strict, raw[:-1], False),
            (strict, raw + b"\0", False),
        ):
            arena = Arena(c.addressof(scratch), len(scratch), 0)
            rc = func(data, len(data), c.byref(value), c.byref(arena))
            if (rc == 0) != ok:
                raise ValueError(f"unexpected {func.__name__} verdict {rc} for {len(data)} bytes")
            if ok:
                if value.n != 2285 or encoder(c.byref(value), encoded, len(raw), c.byref(size)):
                    raise ValueError("IF-5b record count or encoding mismatch")
                if size.value != len(raw) or encoded.raw != raw:
                    raise ValueError("IF-5b bytes differ")
        print("IF-5b: 2285 records, strict DER and BER round trips, 3 negative controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    a = parser.parse_args()
    check(a.tree, a.records)
