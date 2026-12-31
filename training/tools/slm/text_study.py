"""AIS-5. Check the original B1 split and every transfer profile against scalar execution."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import prepare
import record_profile as rp
import native_build
import native_tables
import verify_native
from bcir.asn1 import unicode_record
from bcir.hosted.training import unicode_native, unicode_segment

B1_DATA = "38167770817cb1c887421ad702cb74e86cb631c0809ab4f9d660bd2132430985"
B1_MODEL = "23b115780b31055a86b015b6f15f4de6a49c1070f9a6e03ebd84a1db25ee1e63"
check = verify_native.check


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path, pin):
    raw = path.read_bytes()
    check(digest(raw) == pin, path)
    return raw


def corpus(profile, engine, folder):
    """Recut the original Git documents and verify the original little-endian IDs."""
    manifest = json.loads(load(folder / "data_manifest.json", B1_DATA))
    model = load(folder / "tokenizer.json", B1_MODEL).decode()
    control = rp.UnicodeRecordInterface.from_json(model, profile.rows)
    check(
        prepare.REV == manifest["revision"] and control.digest == manifest["tokenizer_sha256"],
        "B1 pins",
    )
    run = control.native_pipeline(engine)
    documents = []
    for doc, prior in zip(prepare.documents(profile.rows), manifest["documents"], strict=True):
        raw = doc.pop("text").encode()
        check(all(doc[k] == prior[k] for k in doc), "B1 document split")
        expected = control.encode(raw)
        batch = run(raw[i : i + 4093] for i in range(0, len(raw), 4093))
        check(list(batch.tokens) == expected and len(expected) == prior["tokens"], doc["path"])
        ids = b"".join(i.to_bytes(2, "little") for i in batch.tokens)
        check(digest(ids) == prior["tokens_sha256"], "B1 archived token IDs")
        documents.append(
            {k: prior[k] for k in ("path", "split", "sha256", "tokens", "tokens_sha256")}
        )
    check(len(documents) == 110 and sum(doc["tokens"] for doc in documents) == 2058249, "B1 size")
    return dict(revision=prepare.REV, manifest=B1_DATA, tokenizer=B1_MODEL, documents=documents)


def engine_for(spec, seed, cache):
    engine, image, der = seed
    if spec.generation == engine.generation:
        return engine, der
    if spec.generation in cache:
        # Reuse only data. Validate the complete generation-independent table
        # body against the fresh build. Never load an earlier shared library.
        path = cache[spec.generation]
        raw = (path / "unicode.bin").read_bytes()
        der = load(path / "records.der", spec.records)
        check(raw[:32] == image[:32] and raw[128:] == image[128:], "different Unicode tables")
    else:
        source = native_tables.fetch.character_input(spec.profile)
        cold, der = native_tables.lower(source)
        raw = native_build.layout(engine.lib, cold, engine.view.shift)
    return unicode_native.NativeUnicode(
        engine.lib, raw, digest(raw), der, generation=spec.generation
    ), der


def cuts(text):
    segment = unicode_segment.packaged()
    return tuple(tuple(segment.boundaries([text], kind=k)) for k in ("grapheme", "word"))


def scalar(profile, text):
    normalized = rp.nfc_lf(text)
    return normalized, tuple(profile.encode(text.encode())), *cuts(text), *cuts(normalized)


def execute(run, parts):
    data = run(parts)
    check(data.source == parts, "changed source bytes")
    return (
        data.normalized,
        data.tokens,
        data.source_graphemes,
        data.source_words,
        data.graphemes,
        data.words,
    )


def syllable_cases(profile, engine):
    """One LV family at a time. Every syllable must map to its own atomic ID."""
    from unicode.hangul_checks import syllables

    run = profile.native_pipeline(engine)
    atomic = rp.alphabet(profile.rows)[2]
    receipts = []
    family = []
    for syl, lv, tail in syllables():
        family.append((syl, lv + tail, rp.nfc_lf(lv) + tail))
        if len(family) < 28:
            continue
        composed = "".join(row[0] for row in family)
        ids = tuple(atomic[c] for c in composed)
        for form in zip(*family, strict=True):
            source = "".join(form)
            raw = source.encode()
            reference = scalar(profile, source)
            check(reference[:2] == (composed, ids), "Hangul scalar IDs")
            # Split through all UTF-8 continuation bytes and Jamo boundaries.
            chunks = tuple(raw[i : i + 1] for i in range(len(raw)))
            check(
                execute(run, chunks) == reference == execute(run, (raw,)),
                "Hangul fused IDs or cuts",
            )
            receipts.append(
                (
                    digest(raw),
                    digest(composed.encode()),
                    ids,
                    digest(rp.canonical_json(reference[2:]).encode()),
                )
            )
        family.clear()
    check(not family and len(receipts) == 19 * 21 * 3, "incomplete syllable families")
    return receipts


def profile_case(profile, engine, root, panels):
    run = profile.native_pipeline(engine)
    ledger = []
    stats = []
    for path in sorted(root.glob("*-*-*.tsv")):
        raw = path.read_bytes()
        text = raw.decode()
        parts = tuple(raw[i : i + 31] for i in range(0, len(raw), 31))
        item = dict(file=path.name, source=digest(raw))
        if any(ord(c) not in profile.rows for c in rp.nfc_lf(text)):
            verify_native.refuses(profile.encode, raw)
            verify_native.refuses(run, parts)
            item["outside"] = True
        else:
            reference = scalar(profile, text)
            check(execute(run, parts) == reference, "chunked pipeline")
            check(execute(run, (raw,)) == reference, "whole pipeline")
            # Price matching transformations only, with input bytes and
            # tokenizer already resident, and all four boundary arrays returned.
            times = {}
            calls = (
                ("scalar", lambda raw=raw: scalar(profile, raw.decode())),
                ("native", lambda raw=raw: execute(run, (raw,))),
            )
            for name, fn in calls if len(stats) % 2 == 0 else reversed(calls):
                start = perf_counter_ns()
                value = fn()
                times[name] = perf_counter_ns() - start
                check(value == reference, "timed drift")
            stats.append(dict(file=path.name, bytes=len(raw), **times))
            normalized, ids, *boundaries = reference
            # Source attribution still comes from SLM-1. Require identical
            # payload boundaries and complete coverage, including CRLF.
            aligned = list(profile.aligned(raw))
            check(tuple(x[0] for x in aligned) == ids, "aligned feature IDs")
            spans = sorted({span for _, _, origins, _ in aligned for span in origins})
            check(b"".join(raw[a:b] for a, b in spans) == raw, "lost cited bytes")
            item.update(
                normalized=digest(normalized.encode()),
                ids=ids,
                cuts=digest(rp.canonical_json(boundaries).encode()),
                counts=[len(x) for x in boundaries],
                alignment=digest(rp.canonical_json(aligned).encode()),
            )
        ledger.append(item)
    check(len(ledger) == panels * 6 and stats, "incomplete transfer corpus")
    return ledger, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("built", "results", "b1", "out", "timings"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--cache", type=Path, help="optional directory of trusted earlier native builds"
    )
    args = parser.parse_args()
    seed = verify_native.load(args.built)
    target = rp.pinned(seed[0].generation)
    check(target in (rp.TIBETAN, rp.HANGUL), "wrong final profile")
    cache = {}
    if args.cache:
        for path in args.cache.glob("*-native/receipt.json"):
            meta = json.loads(path.read_bytes())
            if "generation" in meta and "image_sha256" in meta:
                cache[meta["generation"]] = path.parent
    profiles = {}
    timings = {}
    for spec in rp.REPERTOIRES[: rp.REPERTOIRES.index(target) + 1]:
        engine, der = engine_for(spec, seed, cache)
        data = (
            unicode_record.decode_shards(der)
            if spec == rp.HANGUL
            else unicode_record.decode_catalog(der, paged=spec.count > unicode_record.MAX_RECORDS)
        )
        rows = {v["codePoint"]: rp.wire.row_of(v) for v in data}
        root = args.results / spec.profile / "transfer"
        profile = rp.UnicodeRecordInterface.from_json(
            (root / "scalar.json").read_text(encoding="utf-8"), rows
        )
        check(profile.spec == spec and digest(der) == spec.records, "wrong scalar profile")
        if spec != target:
            verify_native.refuses(profile.native_pipeline, seed[0])
        if spec == rp.LATIN:
            b1 = corpus(profile, engine, args.b1)
            print("B1 archived split and all 2,058,249 IDs matched", flush=True)
        entries, samples = profile_case(profile, engine, root, 27 if target == rp.HANGUL else 26)
        profiles[spec.profile] = dict(
            generation=spec.generation,
            records=spec.records,
            tokenizer=profile.digest,
            cases=entries,
        )
        if spec == rp.HANGUL:
            profiles[spec.profile]["syllable_families"] = syllable_cases(profile, engine)
        timings[spec.profile] = samples
        print("AIS-5", spec.count, len(entries), len(samples), "supported", flush=True)
    for name, obj in (
        (args.out, dict(schema="bcir.text.v1", b1=b1, profiles=profiles)),
        (args.timings, timings),
    ):
        name.write_text(rp.canonical_json(obj) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
