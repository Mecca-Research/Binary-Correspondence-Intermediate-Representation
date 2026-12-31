"""Exercise the AIS-5 C entry point under ASan and UBSan on a trusted build."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from native_build import C, ROOT


def run(directory):
    image = (directory / "unicode.bin").read_bytes()
    digest = hashlib.sha256(image)
    if digest.hexdigest() != json.loads((directory / "receipt.json").read_bytes())["image_sha256"]:
        raise ValueError("untrusted Unicode image")
    libs = json.loads((ROOT / "runtime/manifest.json").read_bytes())["libraries"]
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "fuzz_text"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-std=c11",
                "-g",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
                "-fno-omit-frame-pointer",
                "-no-pie",
                "-I",
                C,
                Path(__file__).with_suffix(".c"),
                *(C / f for f in libs["bcir_unicode"]["sources"]),
                C / "bcir_asn1.c",
                C / "bcir_sha256.c",
                "-o",
                binary,
            ],
            check=True,
        )
        subprocess.run([binary], input=digest.digest() + image, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--built", type=Path, required=True)
    run(parser.parse_args().built)
