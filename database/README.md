# BCIR database toolkit

BCIR owns the builders, catalog, query planner, generation reader, token execution,
source pins and model code. The [Modular AI warehouse](https://github.com/Mecca-Research/Modular-AI)
owns the source files, coding corpus, model runs and data-backed CI. A normal
checkout builds offline. The compact normalization and break tables shipped with
the Python runtime are required for its existing ABI. They are independent of
these optional installations.

## Choose a local footprint

Run from the BCIR root with Python 3.11 or newer. Each install writes a **new**
directory. Pack sizes are bytes, excluding filesystem overhead, the receipt,
optional archive cache and temporary build space.

| Mode | ZIP transfer | Extracted | Contents |
| --- | ---: | ---: | --- |
| runtime | 2,182,312 | 23,522,656 | 18,291-row cumulative Hangul catalog |
| compact (default) | 4,546,872 | 27,663,842 | Catalog, seed 101 aligned fit, feature tables, scalar map, reader and targets |
| pretrained | 27,866,092 | 82,221,516 | Catalog, 13 inputs, all nine aligned and control fits with ledgers |
| sources | 5,293,646 | 35,025,840 | All sources or only the parts selected |
| custom | 5,293,646 | 35,025,840 plus outputs | Source build with no pretrained weights |

The alignment fits predict routes and record fields on a bounded task. The reader
file records the experiment. These artifacts are for reproduction and evaluation.
See the [storage measurements](https://github.com/Mecca-Research/Modular-AI/tree/main/warehouse)
before choosing lower precision.

```sh
python3 database/warehouse.py profiles
python3 database/warehouse.py plan --mode pretrained
python3 database/warehouse.py install build/korean --cache build/packs
python3 database/warehouse.py install build/offline --cache build/packs --offline
python3 database/warehouse.py verify build/offline
python3 database/warehouse.py install build/latest --latest
python3 database/warehouse.py install build/all --mode pretrained
```

The default reads only the needed Modular AI files at `warehouse.rev`. SHA-256
and sizes are pinned in `release.json`. `--latest` trusts the current official
main index for compatible model updates only. The toolkit pins all source and
catalog hashes. Use `--local /path/to/Modular-AI/warehouse/v1` for removable
media or `--offline --cache DIR` to prohibit network access. Cache hits avoid
the transfer. A cached copy adds the compressed bytes to local disk use.
Verification checks installed file identities against the local receipt and
reopens the pinned generation. Protect the receipt with the installation.

## Rebuild a component or profile

```sh
python3 database/warehouse.py install build/block-input --source unicode --part blocks
BCIR_UNICODE_ROOT="$PWD/build/block-input/sources" PYTHONPATH=.:database/tools \
  python3 database/tools/unicode/blocks.py --out build/block-db --lookup U+AC00
python3 database/warehouse.py install build/props --part scripts --part case
python3 database/warehouse.py install build/ucd --source unicode --mode sources
python3 database/warehouse.py install build/default-db --source unicode
python3 database/warehouse.py install build/custom --mode custom --profile hangul-storage-v1
python3 database/warehouse.py install build/train --mode custom --fit
python3 database/evaluate.py build/korean --pair 가 각
python3 database/evaluate.py build/train --seed 303
```

Each `--part` verifies and parses its own inputs and pulls necessary dependencies.
`--source unicode` uses Unicode.org, enforces the pinned version, restores the
partition boundaries and checks the exact digests. Without a profile the
custom builder uses the established `latin-v5` default. `--fit` explicitly runs
the nine Hangul fits from scratch with the hosted PyTorch and Safetensors
dependencies. It may use considerably more temporary memory and disk than
the source transfer. No pretrained checkpoint is read.

The offline evaluator uses the same hosted dependencies. It reconstructs
the tokenizer and features from the installed catalog, checks the target and
tensor identities, and replays the held-out predictions against the ledger.
An optional pair returns a learned compatibility class and three predicted
collation distances. Use the deterministic catalog for exact comparisons.

In automatic mode a warehouse transport failure retries a source or custom
request through Unicode.org. For a default install it instead rebuilds the
same Hangul catalog with a warning and no weights. An explicitly requested
prebuilt bundle, failed integrity check, offline miss or incompatible release
fails closed. `--source modular` disables fallback. A failed install does not
publish partial data.

The same calls are available in Python. Set `BCIR_UNICODE_ROOT` before importing
the source parsers for a source-backed query or build. A catalog read is offline.

```python
from pathlib import Path
from database import warehouse

print(warehouse.plan("sources", ["blocks"]))
receipt = warehouse.install(Path("build/my-db"), mode="runtime")
warehouse.verify("build/my-db")
```

```sh
PYTHONPATH=.:database/tools python3 database/tools/unicode/generation.py --root build/my-db/catalog --verify
PYTHONPATH=.:database/tools python3 database/tools/unicode/generation.py --help
```

## Python Unicode adapter

```sh
python3.15 database/python_ucd.py --check
python3.15 database/python_ucd.py --table build/python-scalars.jsonl
python3.15 database/python_ucd.py --sources build/ucd/sources --profile hangul-storage-v1 --output build/python-db
```

The opt-in adapter checks `unicodedata.unidata_version` against the BCIR pin.
The standalone projection uses only Python for assigned scalar values. The
full build regenerates literal names, categories, combining classes, bidi
classes, decomposition mappings, decimal and digit values, and mirroring.
It checks every reconstructed field and all source bytes before publication.
Algorithmic Hangul decompositions are checked against NFD before restoring
UnicodeData range syntax. Range markers, exact rational numbers, simple case
maps, historical fields, scripts, segmentation, UCA and the other property
tables still require the pinned sources. Python has no complete API for them.
The runtime never chooses the host UCD implicitly.

## Work with the full coding corpus

```sh
python3 database/warehouse.py folder ../lab-data coding
python3 database/assemble.py ../lab-data/coding
python3 training/tools/verify_langref.py
python3 training/tools/build_chunks.py --help
python3 database/warehouse.py folder ../study "BCIR Model Training/Unicode Language Processing/bcir-uc9-hangul/prealign/Hang"
```

The folder command uses shallow, sparse Git checkout. Only materialize the
lab from a trusted revision. It combines local engine code with Modular AI
files under an ignored `training/` directory, retaining historical builder
IDs and the original layout. The compiler and runtime never import this tree.
For CI use a disposable checkout and follow the [warehouse instructions](https://github.com/Mecca-Research/Modular-AI/tree/main/ci).
The local packaging, transport and drift contracts run with
`python3 -m unittest discover -s database/tests`.

The embedding provider accepts lexical hashing and the supported
sentence-transformers IDs. The learned provider in the [original experiment](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/LEARNED_EMBEDDING_GATE.md)
remains unregistrable. <!-- claim: learned-provider-unregistrable -->

## Portable Unicode execution

For a scalar-only vocabulary the canonical UTF-8 inventory gives exactly one
ID per normalized character. The record interface binds that table once,
decodes strictly and applies pinned NFC and line-ending normalization once.
It still checks membership and reconstructs the bytes from the emitted IDs.
Use `encode_reference(raw)` for an independent byte-merge comparison.
Vocabularies with additional learned merges use that ranked path by default.

For repeated admissions a source registry can reuse one derived journal
state per instance for logs up to 1 MiB. Every read opens and hashes the
current journal. Both paths bound the read by the size of the opened file
and reject size changes, excess length and digest drift. Every admission
still resolves the caller, policy, time, catalog, terms and row mask.
Fetch rechecks the materialized rows. This optimization caches no decisions,
row bytes or access grants. Writers,
explicit verification and historical replay decode a separate state.
Use `Registry(root, reuse_snapshot=False)` for the full-replay baseline
or to avoid retaining state. Larger logs take that path automatically.

The [system trials](../docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md#4-model-selection-and-the-next-handoff)
compare these two changes independently. They leave dispatch, proof formats
and the trained reader unchanged.

## Intel Phase 1

[Placement and exact scans](tools/intel_driver/README.md) are optional.
The default reader and training pool are unchanged. The calibration
hooks take trusted development samples only. No task needs to download
weights to build or test the native code.
