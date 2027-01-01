"""UC-7: the same Unicode contracts in a checkout and an installed package."""

import ast
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from bcir.hosted.training import (
    BytePairTokenizer,
    DataPreparationSpec,
    RawDocument,
    prepare_corpus,
    token_source_from_corpus,
)
from bcir.hosted.training.contracts import canonical_json
from bcir.hosted.training.unicode_normalize import hangul_syllable_name, packaged

_PIN = "NFC+LF@17.0.0:10d1b427d12456d115819fa517b9371471c59f75934946c6c9fbf527bf4840e4"
_RAW = "\U000105d2\u0307\r\ne\u0301"
_CLEAN = "\U000105c9\né"  # Todhri composition absent on Python 3.11 and 3.12.


def _refuse(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted an incompatible contract")


def _fixture():
    doc = RawDocument("doc", _RAW, "fixture", "CC0", "a" * 64)
    return prepare_corpus([doc], DataPreparationSpec(("CC0",), validation_permyriad=0))


def test_algorithmic_hangul_names():
    for syllable, suffix in (("가", "GA"), ("갉", "GALG"), ("아", "A"), ("힣", "HIH")):
        assert hangul_syllable_name(ord(syllable)) == "HANGUL SYLLABLE " + suffix
    for outside in (0xABFF, 0xD7A4, 0x1100, 0x3131):
        assert hangul_syllable_name(outside) is None


def test_pinned_training_bytes():
    """Also run by the wheel jobs from outside the checkout."""
    corpus = _fixture()
    assert corpus.documents[0].text == _CLEAN
    assert corpus.report.normalization == _PIN
    assert (
        corpus.report.policy_sha256
        == "5a1434fb44f416bfa732190a6d446da5ebf7d6d151459efaf4366ba57e09158a"
    )
    assert corpus.digest == "b90e2ac71ea0be3b4b4b525c5482fb3d666d096162c353568c1f53fc4095a52f"
    tok = BytePairTokenizer.train([_RAW], vocab_size=265, min_frequency=1)
    assert tok == BytePairTokenizer.train([_CLEAN], vocab_size=265, min_frequency=1)
    assert tok.schema == "bcir.byte_bpe.v2" and tok.normalization == _PIN and not tok.unversioned
    assert tok.decode(tok.encode(_RAW)) == _CLEAN
    assert BytePairTokenizer.from_json(tok.to_json()) == tok
    manifest = token_source_from_corpus(corpus, tok).manifest
    assert manifest.source_sha256 == corpus.digest
    assert (
        manifest.tokenizer_sha256
        == "14fa4058ff56bb37e98e7696bd38a34bf5dce07eb0df8e00e1a7ece7c0cbf197"
    )
    assert manifest.tokenizer_sha256 == hashlib.sha256((tok.to_json() + "\n").encode()).hexdigest()
    notice = Path(__file__).parents[1] / "hosted/training/LICENSE-UNICODE.txt"
    assert (
        hashlib.sha256(notice.read_bytes()).hexdigest()
        == "e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96"
    )


def test_v1_remains_unversioned_and_mixed_pins_refuse():
    v1 = '{"merges":[[101,102,260]],"normalization":"NFC+LF","schema":"bcir.byte_bpe.v1","special_tokens":["<pad>","<bos>","<eos>","<unk>"]}'
    old = BytePairTokenizer.from_json(v1)
    assert old.unversioned and old.to_json() == v1 and old.decode([260]) == "ab"
    _refuse(old.encode, _RAW)
    _refuse(token_source_from_corpus, _fixture(), old)
    stale = _PIN[:-1] + "0"
    _refuse(replace, _fixture().report, normalization=stale)
    for patch in (
        {"schema": "bcir.byte_bpe.v2"},
        {"normalization": _PIN},
        {"schema": "bcir.byte_bpe.v2", "normalization": stale},
        {"schema": "bcir.byte_bpe.v2", "normalization": _PIN.replace("17.", "16.")},
        {"schema": "bcir.byte_bpe.v2", "normalization": _PIN, "alignment": "scalar"},
        {"merges": None},
        {"schema": "bcir.byte_bpe.v3"},
    ):
        _refuse(BytePairTokenizer.from_json, canonical_json(json.loads(v1) | patch))


def test_pinned_controls_and_whitespace():
    controls = frozenset(map(chr, [*range(32), *range(127, 160)]))
    assert packaged().controls == controls
    text = "\u3000abc\x00\x9f\t \rdef\u00ad\u2002"
    doc = RawDocument("edges", text, "fixture", "CC0", "b" * 64)
    corpus = prepare_corpus([doc], DataPreparationSpec(("CC0",)))
    assert corpus.documents[0].text == "abc\ndef\u00ad"
    reject = DataPreparationSpec(("CC0",), reject_control_characters=True)
    assert prepare_corpus([doc], reject).report.rejected_control == 1
    _refuse(BytePairTokenizer(()).encode, "\ud800")


def test_native_unicode_requires_an_explicit_bound_backend():
    """No fallback or library discovery, including when no compiler is installed."""
    from bcir.hosted.training.unicode_native import NativeUnicode, library

    _refuse(library, "libbcir_unicode.so")
    _refuse(NativeUnicode, None, b"abcd", "0" * 64)
    _refuse(NativeUnicode, None, b"abcd", hashlib.sha256(b"abcd").hexdigest())
    _refuse(prepare_corpus, [], DataPreparationSpec(("CC0",)), native=object())
    _refuse(BytePairTokenizer.train, ["a"], vocab_size=260, native=object())
    _refuse(token_source_from_corpus, _fixture(), BytePairTokenizer(()), native=object())


def test_host_unicode_only_in_differential():
    """No module-level allowance: restrict imports to the rebuild adapter and lab oracle."""
    root = Path(__file__).resolve().parents[2]
    found = []
    for tree in ("bcir/hosted/training", "database", "training/tools"):
        for path in (root / tree).rglob("*.py"):
            module = ast.parse(path.read_bytes(), filename=str(path))
            for node in ast.walk(module):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif (
                    isinstance(node, ast.Call)
                    and getattr(node.func, "id", getattr(node.func, "attr", ""))
                    in ("__import__", "import_module")
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    names = [node.args[0].value]
                else:
                    continue
                if any(name.split(".")[0] == "unicodedata" for name in names):
                    owner = next(
                        (
                            fn.name
                            for fn in module.body
                            if isinstance(fn, ast.FunctionDef) and node in fn.body
                        ),
                        None,
                    )
                    found.append((path.relative_to(root).as_posix(), owner))
    expected = [("database/python_ucd.py", "provider")]
    if (root / "training/tools").is_dir():
        expected.append(("training/tools/unicode/verify_unicode.py", "_host_ucd"))
    assert found == expected, found


def test_packaged_segmentation():
    from bcir.hosted.training.unicode_segment import packaged as breaks

    engine = breaks()
    # A combining mark, flag, ZWJ sequence, Indic conjunct and CRLF.
    text = "e\u0301🇨🇦👩🏽\u200d💻क्\u200dष\r\n"
    data = text.encode()
    expected = [(0, 0), (2, 3), (4, 11), (8, 26), (12, 38), (14, 40)]
    assert list(engine.boundaries(text, kind="grapheme")) == expected
    assert list(engine.utf8_boundaries((bytes([b]) for b in data), kind="grapheme")) == expected
    assert list(engine.boundaries(["can", "'", "t 3.", "14"], kind="word")) == [
        (0, 0),
        (5, 5),
        (6, 6),
        (10, 10),
    ]
    assert list(engine.boundaries(['א"', "ב"], kind="word")) == [(0, 0), (3, 5)]
    # WB3c/d use the adjacent raw class, before WB4 ignores marks and joiners.
    assert list(engine.boundaries(["a", "\u200d", "💻"], kind="word")) == [(0, 0), (3, 8)]
    assert list(engine.boundaries([" ", "\u0308", " "], kind="word")) == [(0, 0), (2, 3), (3, 4)]
    assert list(engine.boundaries(["👩", "\u0308", "\u200d", "💻"], kind="grapheme")) == [
        (0, 0),
        (4, 13),
    ]
    for kind in ("grapheme", "word"):
        assert list(engine.boundaries(["", ""], kind=kind)) == []
        assert list(engine.utf8_boundaries([b"", b""], kind=kind)) == []
        _refuse(list, engine.boundaries(["a", "\ud800"], kind=kind))
        for invalid in (b"\x80", b"\xc0\x80", b"\xed\xa0\x80", b"\xf0\x9f\x91"):
            _refuse(list, engine.utf8_boundaries([invalid], kind=kind))
    _refuse(list, engine.boundaries([], kind="sentence"))


if __name__ == "__main__":
    test_algorithmic_hangul_names()
    test_pinned_training_bytes()
    test_v1_remains_unversioned_and_mixed_pins_refuse()
    test_pinned_controls_and_whitespace()
    test_packaged_segmentation()
    print("UC-7 installed training tables:", _fixture().digest)
