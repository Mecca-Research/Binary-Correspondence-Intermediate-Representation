"""Matched direct SLM-7 table fits for uncased scripts. No reader updates."""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from bcir.hosted.models.checkpoint import tensor_mapping_digest
from slm import prealign as study, prealign_data as data, record_profile as rp
from slm.transfer import save
from unicode.lookup_checks import require

PROFILES = ((rp.HEBREW, "Hebr"), (rp.ARABIC, "Arab"), (rp.SYRIAC, "Syrc"))
SEEDS = (101, 202, 303)
MODES = ("off", "shuffled", "true")


def prepare(root, spec, script):
    source = rp.generation.fetch.character_input(spec.profile)
    snapshot = rp.generation._publish(root, source)
    require(snapshot.digest == spec.generation, "unrecognized generation")
    rows = rp.records(root, spec.generation)
    prefix, _, atomic = rp.alphabet(rows)
    profile = rp.UnicodeRecordInterface(rp.learn([], rows, 260 + len(prefix)), rows)
    features, fit, held = data.rtl_inputs(rows, source, script, profile)
    used = {t for pair in fit + held for t in pair.ids}
    mapping = {str(i): f"U+{ord(c):04X}" for c, i in atomic.items() if i in used}
    targets = dict(
        train_count=len(fit),
        pairs=[asdict(p) for p in fit + held],
        scalars=mapping,
        profile=spec._asdict(),
        pins=asdict(data.RTL_PINS[script]),
    )
    return features, study.batch(fit), study.batch(held), targets


def run(
    out,
    *,
    thaana=False,
    nko=False,
    devanagari=False,
    bengali=False,
    gurmukhi=False,
    gujarati=False,
    odia=False,
    tamil=False,
    telugu=False,
    kannada=False,
    malayalam=False,
    sinhala=False,
    thai=False,
    lao=False,
    tibetan=False,
    hangul=False,
):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    summary = []
    with tempfile.TemporaryDirectory() as tmp:
        # Preserve the original 27-run study as the default.
        profiles = PROFILES
        if hangul:
            profiles = ((rp.HANGUL, "Hang"),)
        elif tibetan:
            profiles = ((rp.TIBETAN, "Tibt"),)
        elif lao:
            profiles = ((rp.LAO, "Laoo"),)
        elif thai:
            profiles = ((rp.THAI, "Thai"),)
        elif sinhala:
            profiles = ((rp.SINHALA, "Sinh"),)
        elif malayalam:
            profiles = ((rp.MALAYALAM, "Mlym"),)
        elif kannada:
            profiles = ((rp.KANNADA, "Knda"),)
        elif telugu:
            profiles = ((rp.TELUGU, "Telu"),)
        elif tamil:
            profiles = ((rp.TAMIL, "Taml"),)
        elif odia:
            profiles = ((rp.ODIA, "Orya"),)
        elif gujarati:
            profiles = ((rp.GUJARATI, "Gujr"),)
        elif gurmukhi:
            profiles = ((rp.GURMUKHI, "Guru"),)
        elif bengali:
            profiles = ((rp.BENGALI, "Beng"),)
        elif devanagari:
            profiles = ((rp.DEVANAGARI, "Deva"),)
        elif nko:
            profiles = ((rp.NKO, "Nkoo"),)
        elif thaana:
            profiles = ((rp.THAANA, "Thaa"),)
        for spec, script in profiles:
            dest = out / script
            dest.mkdir()
            rows, train, held, targets = prepare(Path(tmp), spec, script)
            save(dest / "targets.json", targets)
            pins = data.RTL_PINS[script]
            for seed in SEEDS:
                for mode in MODES:
                    tag = f"{seed}-{mode}-direct"
                    result, model = study.fit(
                        rows, train, held, seed, 64, mode, None, None, spec=spec, pins=pins
                    )
                    save(dest / f"{tag}.json", result)
                    path = dest / f"{tag}.safetensors"
                    save_file(model.state_dict(), str(path))
                    restored = study.Alignment(rows, pins.tokenizer, spec.generation)
                    restored.load_state_dict(load_file(path))
                    require(
                        tensor_mapping_digest(restored.state_dict()) == result["model"],
                        "saved model drift",
                    )
                    stats = result["held"]
                    summary.append(
                        dict(
                            script=script,
                            run=tag,
                            correct=stats["route_correct"],
                            n=len(held[0]),
                            record_correct=stats["record_correct"],
                            record_total=stats["record_total"],
                            mae=stats["mean_absolute_error"],
                            resume=True,
                            model=result["model"],
                        )
                    )
                    print(script, tag, stats["route_correct"], "/", len(held[0]), flush=True)
    save(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--thaana", action="store_true", help="run the nine Thaana fits only")
    target.add_argument("--nko", action="store_true", help="run the nine NKo fits only")
    target.add_argument(
        "--devanagari", action="store_true", help="run the nine Devanagari fits only"
    )
    target.add_argument("--bengali", action="store_true", help="run the nine Bengali fits only")
    target.add_argument("--gurmukhi", action="store_true", help="run the nine Gurmukhi fits only")
    target.add_argument("--gujarati", action="store_true", help="run the nine Gujarati fits only")
    target.add_argument("--odia", action="store_true", help="run the nine Odia fits only")
    target.add_argument("--tamil", action="store_true", help="run the nine Tamil fits only")
    target.add_argument("--telugu", action="store_true", help="run the nine Telugu fits only")
    target.add_argument("--kannada", action="store_true", help="run the nine Kannada fits only")
    target.add_argument("--malayalam", action="store_true", help="run the nine Malayalam fits only")
    target.add_argument("--sinhala", action="store_true", help="run the nine Sinhala fits only")
    target.add_argument("--thai", action="store_true", help="run the nine Thai fits only")
    target.add_argument("--lao", action="store_true", help="run the nine Lao fits only")
    target.add_argument("--hangul", action="store_true", help="run the nine Hangul fits only")
    target.add_argument("--tibetan", action="store_true", help="run the nine Tibetan fits only")
    args = parser.parse_args()
    run(
        args.out,
        thaana=args.thaana,
        nko=args.nko,
        devanagari=args.devanagari,
        bengali=args.bengali,
        gurmukhi=args.gurmukhi,
        gujarati=args.gujarati,
        odia=args.odia,
        tamil=args.tamil,
        telugu=args.telugu,
        kannada=args.kannada,
        malayalam=args.malayalam,
        sinhala=args.sinhala,
        thai=args.thai,
        lao=args.lao,
        tibetan=args.tibetan,
        hangul=args.hangul,
    )
