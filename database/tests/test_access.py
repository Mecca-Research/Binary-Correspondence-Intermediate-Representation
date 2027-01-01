"""Empty-checkout tests. Conformance against the corpus lives in Modular AI."""

import copy
import io
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from database import python_ucd as adapter
from database import warehouse as w


def archive(path="model/reader.json", *, link=False):
    # ZipInfo(path) rewrites backslashes on Windows. Preserve the literal
    # member name in both ZIP headers so each platform gets the same input.
    info = zipfile.ZipInfo()
    info.filename = path
    info.create_system = 3
    info.external_attr = (0o120777 if link else 0o100644) << 16
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr(info, b"{}", compress_type=zipfile.ZIP_DEFLATED)
    return stream.getvalue()


class Access(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "install"

    def test_toolkit_owns_no_corpus(self):
        repo = w.HERE.parent
        files = (
            subprocess.check_output(["git", "ls-files", "--", "training", "database"], cwd=repo)
            .decode()
            .splitlines()
        )
        self.assertIn("database/tools/catalog.py", files)
        self.assertFalse(any(p.startswith(("training/", "database/formats/")) for p in files))
        self.assertFalse(any(p.endswith((".safetensors", ".zip", ".weights")) for p in files))

    def test_costs_and_dependencies(self):
        self.assertEqual(len(w.PARTS), 13)
        self.assertEqual(w.plan("custom")["profile"], "latin-v5")
        self.assertEqual(
            set(w.plan("sources", ["scripts", "case", "scripts"])["packs"]),
            {"scripts", "aliases", "characters", "case"},
        )
        self.assertLess(w.plan("runtime")["download"], w.plan("compact")["download"])
        self.assertLess(w.plan("compact")["installed"], w.plan("pretrained")["installed"])
        for key in ("schema", "profile", "generation", "unicode"):
            with self.assertRaises(ValueError):
                w.check_index({**w.LOCK, key: "bad"})
        bad = copy.deepcopy(w.LOCK)
        bad["packs"]["model"]["installed"] = 1 << 40
        with self.assertRaises(ValueError):
            w.check_index(bad)

    def test_profile_gate(self):
        self.assertEqual(w.profiles()[w.LOCK["profile"]], 18291)
        with mock.patch.object(w, "retrieve") as net, self.assertRaises(ValueError):
            w.install(self.dest, mode="custom", profile="unknown")
        net.assert_not_called()

    def test_direct_order(self):
        for selected in (w.plan("custom"), w.plan("sources", ["case", "scripts"])):
            with mock.patch.object(subprocess, "run") as run:
                w.tables(self.dest, selected, server=True)
            command = run.call_args.args[0]
            self.assertLess(command.index("characters"), command.index("case"))
            self.assertLess(command.index("aliases"), command.index("scripts"))

    def test_no_silent_downgrade(self):
        with (
            mock.patch.object(w, "retrieve", return_value=b"wrong"),
            mock.patch.object(w, "tables") as tables,
        ):
            with self.assertRaises(ValueError):
                w.install(self.dest, parts=["blocks"])
            tables.assert_not_called()
            self.assertFalse(self.dest.exists())
        with (
            mock.patch.object(w, "retrieve", side_effect=w.Unavailable),
            mock.patch.object(w, "tables") as tables,
        ):
            with self.assertRaises(w.Unavailable):
                w.install(self.dest, mode="pretrained")
            tables.assert_not_called()
            tables.side_effect = ValueError("simulation")
            with self.assertRaisesRegex(ValueError, "simulation"):
                w.install(self.dest, parts=["blocks"])
            self.assertTrue(tables.call_args.kwargs["server"])
            self.assertFalse(self.dest.exists())

    def test_offline_and_no_overwrite(self):
        with mock.patch.object(w, "retrieve") as net:
            with self.assertRaises(w.Unavailable):
                w.install(self.dest, offline=True)
            with self.assertRaises(ValueError):
                w.install(self.dest, source="unicode", offline=True)
            with self.assertRaises(ValueError):
                w.install(self.dest, mode="compact", source="unicode")
            with self.assertRaises(ValueError):
                w.install(self.dest, mode="pretrained", parts=["core"])
            self.dest.mkdir()
            with self.assertRaises(ValueError):
                w.install(self.dest)
            net.assert_not_called()

    def test_archive_contract(self):
        spec = {"installed": 2, "files": 1}
        for path in (
            "../entry",
            "model//x.json",
            "model/../x.json",
            "model/x.py",
            "model/a\\b.json",
            "catalog/x.json",
            "/root",
            "model/C:/a.json",
        ):
            with self.subTest(member=path):
                raw = archive(path)
                with zipfile.ZipFile(io.BytesIO(raw)) as reader:
                    self.assertEqual(reader.infolist()[0].orig_filename, path)
                with self.assertRaises(ValueError):
                    w.unpack(raw, self.root, "model", spec)
        with self.assertRaises(ValueError):
            w.unpack(archive(link=True), self.root, "model", spec)
        with self.assertRaises(ValueError):
            w.unpack(archive(), self.root, "model", {**spec, "installed": 0})
        w.unpack(archive(), self.root, "model", spec)
        self.assertEqual((self.root / "model/reader.json").read_bytes(), b"{}")

    def test_local_cache_and_drift(self):
        raw = archive()
        spec = dict(download=len(raw), sha256=w.sha(raw))
        with mock.patch.object(w, "retrieve", return_value=raw) as net:
            cache = self.root / "cache"
            for offline in (False, True):
                self.assertEqual(w.payload("model", spec, "main", None, cache, offline), raw)
            net.assert_called_once()
            next(cache.iterdir()).write_bytes(b"X" * len(raw))
            with self.assertRaises(ValueError):
                w.payload("model", spec, "main", None, cache, True)

    def test_folder_scope(self):
        with mock.patch.object(subprocess, "run") as run:
            for bad in ("", "coding/../Notes", "/coding", "coding/*", "coding/\\", "Notes"):
                with self.assertRaises(ValueError):
                    w.folder(self.dest, bad)
            run.assert_not_called()


class PythonTables(unittest.TestCase):
    def test_version_drift(self):
        with mock.patch.dict(
            sys.modules, {"unicodedata": SimpleNamespace(unidata_version="15.0.0")}
        ):
            with self.assertRaisesRegex(ValueError, "version drift"):
                adapter.provider()

    def test_host_and_same_version_drift(self):
        run = subprocess.run(
            [sys.executable, str(w.HERE / "python_ucd.py"), "--check"],
            capture_output=True,
            text=True,
        )
        if run.returncode:
            self.assertIn("version drift", run.stderr)
            self.assertIn(adapter.VERSION, run.stderr)
            return
        db = adapter.provider()
        raw = b"0041;LATIN CAPITAL LETTER A;Lu;0;L;;;;;N;;;;0061;\n"
        self.assertEqual(adapter.regenerate(raw, db), raw)
        with self.assertRaisesRegex(ValueError, r"U\+0041 field 2"):
            adapter.regenerate(raw.replace(b";Lu;", b";Ll;"), db)
        hangul = b"AC00;<Hangul Syllable, First>;Lo;0;L;;;;;N;;;;;\n"
        self.assertEqual(adapter.regenerate(hangul, db), hangul)
