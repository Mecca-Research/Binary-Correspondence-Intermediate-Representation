"""Isolate each database build from process-wide Unicode table caches."""

import argparse
import os
import sys
from pathlib import Path


def run(root, parts, profile=None, *, unicode_server=False, build=False, fit=False):
    here = Path(__file__).resolve().parent
    sources = root / "sources"
    os.environ["BCIR_UNICODE_ROOT"] = str(sources)
    sys.path[:0] = [str(here / "tools/unicode"), str(here / "tools"), str(here.parent)]
    import generation
    from bcir.hosted.training.unicode_profiles import REPERTOIRES

    fetch = generation.fetch
    known = {r.profile: r for r in REPERTOIRES}
    if profile and profile not in known:
        raise ValueError("unknown profile")
    if fit and profile != "hangul-storage-v1":
        raise ValueError("this fit recipe requires hangul-storage-v1")
    for name in parts:
        directory = fetch.ROOTS[name]
        if unicode_server:
            fetch.reproduce(directory, name)
        else:
            if (directory / fetch.MANIFEST).read_bytes() != (
                here / f"pins/{name}.json"
            ).read_bytes():
                raise ValueError(f"{name} source pin drift")
            fetch.verified(profile=name)
    if profile:
        db = root / "catalog"
        if build:
            generation.publish(db, profile=profile)
        shot = generation.open_generation(db, expected_digest=known[profile].generation)
        if shot.profile != profile:
            raise ValueError("wrong profile")
        print(f"{profile} {shot.catalog.rows_total} rows {shot.digest}", file=sys.stderr)
    if fit:
        from slm import rtl_prealign

        rtl_prealign.run(root / "prealign", hangul=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="*")
    p.add_argument("--profile")
    p.add_argument("--unicode-server", action="store_true")
    p.add_argument("--build", action="store_true")
    p.add_argument("--fit", action="store_true")
    run(**vars(p.parse_args()))
