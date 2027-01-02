"""Security-assurance rails: secrets, inventory, campaigns, boundaries, fail-closed review."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.security.audit_dependencies import audit as audit_deps
from tools.security.audit_tool_boundaries import audit_boundaries
from tools.security.independent_review import self_check as review_self_check
from tools.security.run_decoder_campaign import REQUIRED_PYTHON, run_python_campaign
from tools.security.run_malformed_differential import run_differential
from tools.security.scan_secrets import scan_tree


def test_secret_scan_fails_closed_on_a_planted_text_secret() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        planted = "ghp_" + ("ab" * 18)
        aws = "AKIA" + ("A" * 16)
        (root / "leak.py").write_text('token = "' + planted + '"\n', encoding="utf-8")
        (root / "blob.bin").write_bytes(b"\x00\x01\x02\xff" + aws.encode("ascii"))
        subprocess.run(["git", "add", "leak.py", "blob.bin"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert report["text_files"] >= 1
        assert report["binary_files"] >= 1
        rules = {item["rule"] for item in report["findings"]}
        assert "github-token" in rules
        # The raw token must be absent from the ENTIRE serialized report, not
        # just the findings list — every field is a potential echo path.
        assert "ghp_" not in json.dumps(report)


def test_secret_scan_records_archive_path_traversal_without_extracting() -> None:
    import io
    import zipfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("../escape.txt", "nope")
        (root / "payload.zip").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "payload.zip"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["archive_files"] == 1
        assert report["archives"][0]["extracted"] is False
        assert any(item["rule"] == "archive-path-traversal" for item in report["findings"])


def test_secret_scan_of_the_current_tree_is_non_vacuous() -> None:
    report = scan_tree(_ROOT)
    assert report["tracked_files"] > 100
    assert report["text_files"] > 100
    assert report["state"] in {"PASS", "FAIL"}
    assert report["state"] != "INVALID/VACUOUS"
    assert report["state"] == "PASS", report["findings"][:8]


def test_dependency_inventory_must_be_asserted_before_advisories() -> None:
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    # The advisory engine is opportunistic; a host that happens to have
    # pip-audit installed (or PIP_AUDIT naming one) must not turn this unit
    # test into a live network scan whose result decides the verdict.
    with (
        patch.dict(os.environ, {"PIP_AUDIT": ""}),
        patch.object(deps.shutil, "which", return_value=None),
    ):
        report = audit_deps(_ROOT)
    assert report["inventory_asserted"] is True
    assert report["expected_packages"] >= 1
    assert report["declared"]["runtime"] == []
    assert report["mismatches"] == []
    assert report["state"] == "PASS"


def test_dependency_inventory_mismatch_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        expected = Path(tmp) / "expected.json"
        expected.write_text(
            json.dumps(
                {
                    "schema": "bcir-dependency-inventory.v1",
                    "runtime": ["definitely-not-a-bcir-dep==1.0"],
                    "build_system": ["setuptools>=83.0.0"],
                    "optional": {},
                }
            ),
            encoding="utf-8",
        )
        report = audit_deps(_ROOT, expected)
        assert report["state"] == "FAIL"
        assert report["mismatches"]


def test_decoder_campaign_hits_required_python_surfaces() -> None:
    rows = run_python_campaign(mutations=8, seed=7)
    names = {row["surface"] for row in rows}
    assert names == set(REQUIRED_PYTHON)
    assert all(row["mutations"] == 8 for row in rows)
    assert all(row["state"] == "PASS" for row in rows), rows


def test_malformed_differential_runs_required_rails() -> None:
    from unittest.mock import patch

    with patch("tools.security.run_malformed_differential.find_bcir_opt", return_value=None):
        report = run_differential(_ROOT)
    assert report["state"] == "PASS", report.get("error") or report["disagreements"]
    names = {case["name"] for case in report["cases"]}
    assert "clean-vector-add" in names
    assert "oracle-r1.1-duplicate-claim" in names
    assert "compiled-official-r1-duplicate-rid" in names
    assert "paired-official-r5" in names
    r11 = next(case for case in report["cases"] if case["name"] == "oracle-r1.1-duplicate-claim")
    assert r11["python"]["rejected"] is True
    assert "R1.1" in r11["python"]["laws"]
    assert r11["mlir_compiled"]["state"] == "UNAVAILABLE/SKIPPED"
    r5 = next(case for case in report["cases"] if case["name"] == "paired-official-r5")
    assert r5["python"]["rejected"] is True
    assert "R5" in r5["python"]["laws"]
    assert "R6" not in r5["python"]["laws"]


def test_find_bcir_opt_never_returns_stock_mlir_opt() -> None:
    from unittest.mock import patch
    from tools.security.run_malformed_differential import find_bcir_opt

    # Searched under a root with NO build tree: the finder also walks build/mlir-build, and
    # on a host that has built the MLIR rail in-tree it rightly returns that real bcir-opt.
    # The verdict here is about the stock NAME never passing, so it must not depend on
    # what this host has built (laws.md L19).
    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(os.environ, {"BCIR_OPT": str(Path(tmp) / "mlir-opt")}, clear=False):
            with patch(
                "tools.security.run_malformed_differential.shutil.which", return_value="mlir-opt"
            ):
                assert find_bcir_opt(Path(tmp)) is None
    # Version-suffixed stock binaries are stock too; only a bcir-opt passes.
    with tempfile.TemporaryDirectory() as tmp:
        stock = Path(tmp) / "mlir-opt-22"
        stock.write_text("", encoding="utf-8")
        real = Path(tmp) / "bcir-opt"
        real.write_text("", encoding="utf-8")
        with patch("tools.security.run_malformed_differential.shutil.which", return_value=None):
            with patch.dict(os.environ, {"BCIR_OPT": str(stock)}, clear=False):
                assert find_bcir_opt(Path(tmp)) is None
            with patch.dict(os.environ, {"BCIR_OPT": str(real)}, clear=False):
                assert find_bcir_opt(Path(tmp)) == str(real)


def test_r5_witness_matches_official_compiled_fixture() -> None:
    from tools.security.run_malformed_differential import _r5_module
    from bcir.verify import verify

    laws = {diag.law for diag in verify(_r5_module())}
    assert "R5" in laws
    assert "R6" not in laws


def test_tool_boundaries_scan_is_non_vacuous() -> None:
    report = audit_boundaries(_ROOT)
    assert report["scanned_files"] > 50
    assert report["state"] == "PASS", report["findings"][:12]


def test_independent_review_is_fail_closed() -> None:
    """One self_check() run covers every contract case — the harness spawns
    ~10 child processes and a deliberate 1s timeout, so it runs exactly once."""
    report = review_self_check()
    assert report["fail_closed"] is True
    assert report["cases"]["valid-json"] == "PASS"
    for case in (
        "missing-command",
        "unparseable",
        "empty-output",
        "missing-executable",
        "timeout",
        "duplicate-keys",
        "null-summary",
        "non-utf8",
        "depth-bomb",
        "malformed-env-command",
    ):
        assert report["cases"][case] == "FAIL", case
    assert report["state"] == "PASS", report["mismatches"]


def test_placeholder_on_the_line_does_not_hide_a_real_token() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        planted = "ghp_" + ("ab" * 18)
        (root / "leak.py").write_text(
            'token = "' + planted + '"  # example configuration\n',
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "leak.py"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "github-token" for item in report["findings"])


def test_unreadable_archive_fails_the_scan() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (root / "bad.zip").write_bytes(b"not-a-zip")
        subprocess.run(["git", "add", "ok.py", "bad.zip"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-unreadable" for item in report["findings"])


def test_archive_scan_normalizes_windows_separators() -> None:
    import io
    import zipfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("..\\escape.txt", "nope")
            archive.writestr("C:\\drive-escape.txt", "nope")
        (root / "win.zip").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "win.zip"], cwd=root, check=True)
        report = scan_tree(root)
        traversals = [i for i in report["findings"] if i["rule"] == "archive-path-traversal"]
        assert len(traversals) == 2


def test_archive_member_cap_is_enforced() -> None:
    import io
    import zipfile
    from tools.security import scan_secrets as secrets

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("a.txt", "1")
            archive.writestr("b.txt", "2")
        (root / "many.zip").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "many.zip"], cwd=root, check=True)
        old = secrets.ARCHIVE_MEMBER_CAP
        secrets.ARCHIVE_MEMBER_CAP = 1
        try:
            report = scan_tree(root)
        finally:
            secrets.ARCHIVE_MEMBER_CAP = old
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-unreadable" for item in report["findings"])


def test_boundary_audit_ignores_unrelated_run_methods() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "bcir").mkdir()
        (root / "tools").mkdir()
        (root / "bcir" / "job.py").write_text(
            "class Job:\n    def run(self, cmd):\n        return cmd\nJob().run('safe')\n",
            encoding="utf-8",
        )
        report = audit_boundaries(root)
        assert report["findings"] == []


def test_decoder_seed_rejection_is_a_finding() -> None:
    from tools.security.run_decoder_campaign import _probe
    from bcir.abi.streampack_abi import AbiError
    import random

    def reject(_data: bytes) -> None:
        # The surface's DECLARED rejection type: rejecting the valid seed is
        # a finding whichever way the decoder signals it, but only the
        # declared type is a rejection at all (see _DECLARED_REJECTIONS).
        raise AbiError("seed")

    row = _probe("streampack", reject, b"seed", random.Random(0), mutations=2)
    assert row["state"] == "FAIL"
    assert any(item["kind"] == "seed-rejected" for item in row["findings"])


def test_decoder_that_accepts_everything_is_a_finding() -> None:
    """Removing all validation must make the campaign redder, not greener."""
    from tools.security.run_decoder_campaign import _probe
    import random

    def accept_all(_data: bytes) -> str:
        return "decoded"

    row = _probe("streampack", accept_all, b"seed", random.Random(0), mutations=2)
    assert row["state"] == "FAIL"
    assert any(item["kind"] == "invalid-accepted" for item in row["findings"])


def test_unseeded_c_fuzzing_is_recorded_as_unavailable() -> None:
    """The fuzz script exits 0 after 'SKIP BCIRQ8 seed corpus'; that run did
    not exercise the target and must not satisfy --require-c. The POSIX rail
    is simulated so the check exercises the same branch on native Windows,
    where run_c_campaign otherwise short-circuits before the mock."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from tools.security import run_decoder_campaign as campaign
    import io

    class FakeProc:
        pid = 4242
        returncode = 0
        stdout = io.BytesIO(
            b"  SKIP BCIRQ8 seed corpus (could not build a seed artifact); fuzzing unseeded\n"
        )
        stderr = io.BytesIO(b"")

        def wait(self, timeout=None):
            return 0

    posix_os = SimpleNamespace(name="posix", environ=dict(os.environ))
    with patch.object(campaign, "os", posix_os):
        with patch.object(campaign.shutil, "which", return_value="/usr/bin/tool"):
            with patch.object(campaign.subprocess, "Popen", side_effect=lambda *a, **k: FakeProc()):
                report = campaign.run_c_campaign(_ROOT, runs=1, seconds=1)
    assert report["state"] == "UNAVAILABLE/SKIPPED"
    assert "unseeded" in report["reason"]


def test_compiled_verifier_timeout_is_a_structured_failure() -> None:
    if os.name == "nt":
        return  # the fixture verifier is a POSIX shell script
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    with tempfile.TemporaryDirectory() as tmp:
        hang = Path(tmp) / "fake-bcir-opt"
        hang.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
        hang.chmod(0o755)
        with patch.object(differential, "find_bcir_opt", return_value=str(hang)):
            with patch.object(
                differential.subprocess.Popen,
                "wait",
                autospec=True,
                side_effect=[
                    differential.subprocess.TimeoutExpired(cmd="bcir-opt", timeout=20),
                    0,
                ],
            ):
                result = differential._compiled_mlir("bcir.module @m { }", _ROOT)
    assert result["state"] == "FAIL"
    assert "timed out" in result["reason"]


def test_single_file_compression_is_binary_not_archive() -> None:
    """A legitimate tracked .gz or .7z has no inspection path; it must follow
    the binary policy instead of failing the scan as an unreadable archive."""
    import gzip

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (root / "notes.txt.gz").write_bytes(gzip.compress(b"plain payload"))
        (root / "blob.7z").write_bytes(b"7z\xbc\xaf\x27\x1c junk")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "PASS", report["findings"]
        assert report["archive_files"] == 0
        assert report["binary_files"] == 2
        # A real tar.gz archive is still inspected as an archive.
        import io
        import tarfile

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as archive:
            info = tarfile.TarInfo("inner.txt")
            info.size = 2
            archive.addfile(info, io.BytesIO(b"ok"))
        (root / "bundle.tar.gz").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "bundle.tar.gz"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["archive_files"] == 1
        assert report["state"] == "PASS", report["findings"]
        # A gz-wrapped tar WITHOUT a .tar.gz name is still an archive an
        # extractor unpacks — content probing keeps its members inspected.
        evil = io.BytesIO()
        with tarfile.open(fileobj=evil, mode="w:gz") as archive:
            link = tarfile.TarInfo("safe-name")
            link.type = tarfile.SYMTYPE
            link.linkname = "../../escape"
            archive.addfile(link)
        (root / "backup.gz").write_bytes(evil.getvalue())
        subprocess.run(["git", "add", "backup.gz"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-path-traversal" for item in report["findings"])


def test_tar_link_targets_are_checked_for_traversal() -> None:
    import io
    import tarfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as archive:
            link = tarfile.TarInfo("safe-name")
            link.type = tarfile.SYMTYPE
            link.linkname = "../../escape"
            archive.addfile(link)
        (root / "links.tar").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "links.tar"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-path-traversal" for item in report["findings"])


def test_zip_symlink_targets_are_checked_for_traversal() -> None:
    import io
    import zipfile as zf

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with zf.ZipFile(buf, "w") as archive:
            info = zf.ZipInfo("safe-name")
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            archive.writestr(info, "../../escape")
            # Symlink mode bits without the Unix create_system byte are still
            # honored by permissive extractors — the target must be checked.
            other = zf.ZipInfo("other-name")
            other.create_system = 0
            other.external_attr = 0o120777 << 16
            archive.writestr(other, "../../also-escapes")
        (root / "links.zip").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "links.zip"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        traversals = [i for i in report["findings"] if i["rule"] == "archive-path-traversal"]
        assert len(traversals) == 2


def test_tracked_symlinks_are_recorded_not_followed() -> None:
    """A tracked symlink must never be dereferenced (its target may be any
    host file, or an unreadable procfs path that would crash the scan)."""
    if os.name == "nt":
        return  # creating symlinks needs privilege on Windows; POSIX covers it
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        secret_target = root / "outside.txt"
        secret_target.write_text('token = "ghp_' + ("ab" * 18) + '"\n', encoding="utf-8")
        (root / "link.py").symlink_to(secret_target)
        subprocess.run(["git", "add", "ok.py", "link.py"], cwd=root, check=True)
        report = scan_tree(root)
        assert "link.py" in report.get("symlinks", [])
        # The linked-to secret was NOT scanned through the link, and the scan
        # did not crash; only real file content decides the verdict.
        assert all(item["path"] != "link.py" for item in report["findings"])


def test_compressed_tar_aliases_are_inspected() -> None:
    import io
    import tarfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:bz2") as archive:
            link = tarfile.TarInfo("safe-name")
            link.type = tarfile.SYMTYPE
            link.linkname = "../../escape"
            archive.addfile(link)
        (root / "bundle.tbz2").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "bundle.tbz2"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-path-traversal" for item in report["findings"])


def test_python_verifier_crash_is_a_structured_disagreement() -> None:
    """A crashing verify() is the exact failure this campaign diagnoses; it
    must become a recorded disagreement, never an escaping traceback."""
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    with patch.object(differential, "find_bcir_opt", return_value=None):
        with patch("bcir.verify.verify", side_effect=RuntimeError("boom")):
            report = differential.run_differential(_ROOT)
    assert report["state"] == "FAIL"
    assert any("crashed" in item for item in report["disagreements"])


def test_gitleaks_nonzero_fails_the_scan() -> None:
    from unittest.mock import patch
    from tools.security import scan_secrets as secrets

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "ok.py"], cwd=root, check=True)
        fake = {
            "engine": "gitleaks",
            "returncode": 2,
            "stdout_bytes": 10,
            "stderr_tail": "",
            "available": True,
        }
        with patch.object(secrets, "_try_gitleaks", return_value=fake):
            code = secrets.main(["--root", str(root), "--allow-gitleaks"])
        assert code == 1


def test_reviewer_command_keeps_its_own_flags() -> None:
    import io
    from contextlib import redirect_stdout
    from tools.security.independent_review import main as review_main

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.json"
        script = (
            "import argparse, json; p = argparse.ArgumentParser();"
            "p.add_argument('--format'); a = p.parse_args();"
            "print(json.dumps({'passed': True, 'security_concerns': [],"
            " 'logic_errors': [], 'summary': 'flags kept: ' + a.format}))"
        )
        with redirect_stdout(io.StringIO()):
            code = review_main(
                [
                    "--json-out",
                    str(out),
                    "--command",
                    sys.executable,
                    "-c",
                    script,
                    "--format",
                    "json",
                ]
            )
        assert code == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["review"]["summary"] == "flags kept: json"


def test_reviewer_env_command_preserves_quoting() -> None:
    from tools.security.independent_review import env_command

    parsed = env_command('reviewer --note "two words"')
    assert parsed == ["reviewer", "--note", "two words"]
    failed = env_command('reviewer "unterminated')
    assert isinstance(failed, dict)
    assert failed["state"] == "FAIL"
    # Windows rules: backslashed executable paths survive, quotes are shed.
    windows = env_command('C:\\tools\\reviewer.exe --note "two words"', posix=False)
    assert windows == ["C:\\tools\\reviewer.exe", "--note", "two words"]


def test_decoder_campaign_rejects_vacuous_mutation_counts() -> None:
    from tools.security.run_decoder_campaign import run_campaign

    report = run_campaign(_ROOT, mutations=0, seed=1, fuzz_runs=1, fuzz_seconds=1)
    assert report["state"] == "INVALID/VACUOUS"
    report = run_campaign(_ROOT, mutations=-4, seed=1, fuzz_runs=1, fuzz_seconds=1)
    assert report["state"] == "INVALID/VACUOUS"
    # The C rail's iteration budget is bounded by the same rationale.
    report = run_campaign(_ROOT, mutations=1, seed=1, fuzz_runs=0, fuzz_seconds=1)
    assert report["state"] == "INVALID/VACUOUS"
    report = run_campaign(_ROOT, mutations=1, seed=1, fuzz_runs=1, fuzz_seconds=0)
    assert report["state"] == "INVALID/VACUOUS"


def test_decoder_campaign_require_c_fails_when_unavailable() -> None:
    from unittest.mock import patch
    from tools.security import run_decoder_campaign as campaign

    rows = [
        {
            "surface": name,
            "state": "PASS",
            "accepted": 1,
            "rejected": 1,
            "mutations": 1,
            "findings": [],
        }
        for name in campaign.REQUIRED_PYTHON
    ]
    unavailable = {"state": "UNAVAILABLE/SKIPPED", "reason": "clang missing"}
    with patch.object(campaign, "run_python_campaign", return_value=rows):
        with patch.object(campaign, "run_c_campaign", return_value=unavailable):
            relaxed = campaign.run_campaign(_ROOT, 1, 1, 1, 1)
            required = campaign.run_campaign(_ROOT, 1, 1, 1, 1, require_c=True)
    assert relaxed["state"] == "PASS"
    assert required["state"] == "FAIL"


def test_boundary_audit_flags_args_keyword_string_commands() -> None:
    """`args=` is subprocess's public command parameter; a literal string
    there is the same policy violation as the first positional."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "tools").mkdir()
        (root / "tools" / "kw.py").write_text(
            "import subprocess\nsubprocess.run(args='tool --flag')\n",
            encoding="utf-8",
        )
        report = audit_boundaries(root)
        rules = {item["rule"] for item in report["findings"]}
        assert "subprocess-string-command" in rules


def test_non_utf8_text_files_are_still_scanned() -> None:
    """A NUL-free Latin-1 source is text, not binary — an ASCII credential in
    it must not hide behind the binary policy."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        planted = "ghp_" + ("ab" * 18)
        (root / "legacy.py").write_bytes(
            b"# -*- coding: latin-1 -*-\n# caf\xe9\n" + f'token = "{planted}"\n'.encode("latin-1")
        )
        subprocess.run(["git", "add", "legacy.py"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "github-token" for item in report["findings"])


def test_tar_logical_size_cap_is_enforced() -> None:
    import io
    import tarfile
    from tools.security import scan_secrets as secrets

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as archive:
            info = tarfile.TarInfo("big.bin")
            payload = b"\x00" * 4096
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        (root / "bomb.tgz").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "bomb.tgz"], cwd=root, check=True)
        old = secrets.ARCHIVE_LOGICAL_CAP
        secrets.ARCHIVE_LOGICAL_CAP = 1024
        try:
            report = scan_tree(root)
        finally:
            secrets.ARCHIVE_LOGICAL_CAP = old
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-unreadable" for item in report["findings"])


def test_boundary_audit_covers_tracked_claude_scripts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / ".claude").mkdir()
        (root / ".claude" / "helper.py").write_text(
            "import subprocess\nsubprocess.run('echo hi', shell=True)\n",
            encoding="utf-8",
        )
        report = audit_boundaries(root)
        rules = {item["rule"] for item in report["findings"]}
        assert "subprocess-shell-true" in rules


def test_boundary_audit_honors_encoding_declarations() -> None:
    """A valid PEP 263 latin-1 source must be audited, not falsely rejected —
    and an actually unparseable file still fails closed."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "tools").mkdir()
        (root / "tools" / "legacy.py").write_bytes(b"# -*- coding: latin-1 -*-\n# caf\xe9\nx = 1\n")
        report = audit_boundaries(root)
        assert report["findings"] == []
        (root / "tools" / "junk.py").write_bytes(b"\x00\x01 not python")
        report = audit_boundaries(root)
        assert any(item["rule"] == "python-parse-error" for item in report["findings"])


def test_mlir_text_duplicate_checks_are_per_module() -> None:
    """IDs are unique per Module in the oracle; two independent modules
    reusing an ID must not be rejected by the text rail."""
    from tools.security.run_malformed_differential import parse_mlir_text

    two_modules = (
        "bcir.module @a { bcir.claim @c attributes { claim_id = 1 : i32 } { } }\n"
        "bcir.module @b { bcir.claim @c attributes { claim_id = 1 : i32 } { } }\n"
    )
    assert parse_mlir_text(two_modules)["rejected"] is False
    one_module = (
        "bcir.module @a {\n"
        "  bcir.claim @c attributes { claim_id = 1 : i32 } { }\n"
        "  bcir.claim @d attributes { claim_id = 1 : i32 } { }\n"
        "}\n"
    )
    assert parse_mlir_text(one_module)["reason"] == "duplicate-claim-id"


def test_dependency_audit_rejects_dynamic_dependencies() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["setuptools>=83.0.0"]\n'
            '[project]\nname = "x"\nversion = "0.0.1"\ndynamic = ["dependencies"]\n',
            encoding="utf-8",
        )
        report = audit_deps(root)
        assert report["state"] == "FAIL"
        assert report["inventory_asserted"] is False


def test_r5_text_check_is_per_claim() -> None:
    from tools.security.run_malformed_differential import parse_mlir_text

    legal = (
        "bcir.module @ok {\n"
        "  bcir.claim @a attributes { lane = #bcir.lane<a>, "
        "hazard = #bcir.hazard<atomic> } { }\n"
        "  bcir.claim @b attributes { lane = #bcir.lane<u>, "
        "hazard = #bcir.hazard<unique> } { }\n"
        "}\n"
    )
    assert parse_mlir_text(legal)["rejected"] is False
    isolated = (
        "bcir.module @r5 {\n"
        "  bcir.claim @c attributes { lane = #bcir.lane<a>, "
        "hazard = #bcir.hazard<unique> } { }\n"
        "}\n"
    )
    assert parse_mlir_text(isolated)["reason"] == "r5-atomic-unique"


def test_corrupt_zip_symlink_payload_is_unreadable_not_a_crash() -> None:
    """A crafted symlink member whose deflate stream is garbage raises
    zlib.error out of the bounded target read; that is the archive-unreadable
    finding, never an escaping traceback."""
    import io
    import struct
    import zipfile as zf

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with zf.ZipFile(buf, "w") as archive:
            info = zf.ZipInfo("lnk")
            info.external_attr = 0o120777 << 16
            info.compress_type = zf.ZIP_DEFLATED
            archive.writestr(info, "target/path")
        raw = bytearray(buf.getvalue())
        header = raw.find(b"PK\x03\x04")
        name_len, extra_len = struct.unpack("<HH", raw[header + 26 : header + 30])
        payload = header + 30 + name_len + extra_len
        raw[payload : payload + 4] = b"\xff\xff\xff\xff"
        (root / "links.zip").write_bytes(bytes(raw))
        subprocess.run(["git", "add", "links.zip"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-unreadable" for item in report["findings"])


def test_corrupt_tar_xz_payload_is_unreadable_not_a_crash() -> None:
    """tarfile wraps gzip/bz2 corruption into ReadError but lets LZMAError
    escape; iterating a corrupt .tar.xz must fail closed as unreadable."""
    import io
    import tarfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:xz") as archive:
            payload = b"A" * 200000
            first = tarfile.TarInfo("a.txt")
            first.size = len(payload)
            archive.addfile(first, io.BytesIO(payload))
            second = tarfile.TarInfo("b.txt")
            second.size = 10
            archive.addfile(second, io.BytesIO(b"0123456789"))
        raw = bytearray(buf.getvalue())
        middle = len(raw) // 2
        raw[middle : middle + 8] = b"\xff" * 8
        (root / "bundle.tar.xz").write_bytes(bytes(raw))
        subprocess.run(["git", "add", "bundle.tar.xz"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-unreadable" for item in report["findings"])


def test_missing_tracked_file_is_a_finding_not_a_silent_skip() -> None:
    """A tracked path absent from the worktree was not inspected; its indexed
    blob still ships in every clone, so the scan must not PASS around it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        gone = root / "gone.py"
        gone.write_text("y = 2\n", encoding="utf-8")
        subprocess.run(["git", "add", "ok.py", "gone.py"], cwd=root, check=True)
        gone.unlink()
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "file-missing" for item in report["findings"])


def test_suffix_binaries_are_recorded_without_reading() -> None:
    """Bounds are enforced at ingress: a suffix-classified binary (a model or
    dataset blob) is recorded from its name alone, never materialized."""
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (root / "model.safetensors").write_bytes(b"\x00" * 64)
        subprocess.run(["git", "add", "ok.py", "model.safetensors"], cwd=root, check=True)
        real_read = Path.read_bytes
        seen: list[str] = []

        def counting(self: Path) -> bytes:
            seen.append(self.name)
            return real_read(self)

        with patch.object(Path, "read_bytes", counting):
            report = scan_tree(root)
        assert report["state"] == "PASS", report["findings"]
        assert "model.safetensors" in report["binaries"]
        assert "model.safetensors" not in seen


def test_oversized_archive_is_a_finding_not_an_oom() -> None:
    """An archive larger than the inspection budget is refused at ingress —
    a failing finding — instead of being read into memory whole."""
    import io
    import zipfile as zf
    from unittest.mock import patch
    from tools.security import scan_secrets as secrets

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        buf = io.BytesIO()
        with zf.ZipFile(buf, "w") as archive:
            archive.writestr("member.txt", "0" * 2048)
        (root / "big.zip").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "ok.py", "big.zip"], cwd=root, check=True)
        with patch.object(secrets, "ARCHIVE_LOGICAL_CAP", 128):
            report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-oversized" for item in report["findings"])
        assert any(meta.get("status") == "oversized" for meta in report["archives"])


def test_gitleaks_is_invoked_redacted() -> None:
    """The stderr tail the report keeps must never carry raw secret values;
    redaction is part of the opt-in engine's contract, not a preference."""
    if os.name == "nt":
        return  # the gitleaks rail is POSIX-gated
    from unittest.mock import patch
    from tools.security import scan_secrets as secrets

    seen: dict[str, list[str]] = {}

    def capture(cmd, **kwargs):
        seen["cmd"] = cmd
        return {
            "launched": True,
            "timed_out": False,
            "overflow": False,
            "pipes_held": False,
            "returncode": 0,
            "stdout": b"",
            "stderr": b"",
            "error": "",
        }

    with patch.object(secrets, "run_bounded", side_effect=capture):
        with patch("shutil.which", return_value="/usr/bin/gitleaks"):
            result = secrets._try_gitleaks(Path("."))
    assert result is not None and result["available"] is True
    assert "--redact" in seen["cmd"]


def test_depth_bomb_reviewer_output_is_a_structured_failure() -> None:
    """json.loads raises RecursionError on pathologically nested output; the
    reviewer contract turns it into the unparseable FAIL, never a traceback."""
    from tools.security.independent_review import run_reviewer

    with tempfile.TemporaryDirectory() as tmp:
        bomb = Path(tmp) / "bomb.py"
        bomb.write_text("print('[' * 200000)\n", encoding="utf-8")
        report = run_reviewer([sys.executable, str(bomb)], Path(tmp))
    assert report["state"] == "FAIL"
    assert "unparseable" in report["reason"]


def test_c_campaign_survives_non_utf8_fuzzer_output() -> None:
    """Sanitizer and fuzzer binaries write raw bytes; the campaign records
    them replace-decoded instead of dying on a strict decode."""
    if os.name == "nt":
        return  # the fixture fuzz script needs a real POSIX shell
    from unittest.mock import patch
    from tools.security import run_decoder_campaign as campaign

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        script_dir = root / "tools" / "c"
        script_dir.mkdir(parents=True)
        script = script_dir / "fuzz_streampack.sh"
        script.write_text("#!/bin/sh\nprintf 'raw \\377\\376 bytes'\nexit 1\n", encoding="utf-8")
        script.chmod(0o755)
        real_which = campaign.shutil.which

        def fake_which(name):
            return real_which(name) if name == "bash" else "/fake/clang"

        with patch.object(campaign.shutil, "which", side_effect=fake_which):
            report = campaign.run_c_campaign(root, runs=1, seconds=1)
    assert report["state"] == "FAIL"
    assert "raw" in report["stdout_tail"]


def test_compiled_verifier_output_is_never_strict_decoded() -> None:
    """bcir-opt's captured output is diagnostic bytes the differential never
    parses; a crashing build spraying non-UTF-8 must not raise mid-campaign."""
    if os.name == "nt":
        return  # the fixture verifier is a POSIX shell script
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "fake-bcir-opt"
        fake.write_text("#!/bin/sh\nprintf '\\377\\376 diag'\nexit 1\n", encoding="utf-8")
        fake.chmod(0o755)
        with patch.object(differential, "find_bcir_opt", return_value=str(fake)):
            result = differential._compiled_mlir("bcir.module @m { }", _ROOT)
    assert result["state"] == "PASS"
    assert result["rejected"] is True


def test_boundary_audit_skip_dirs_are_relative_to_the_checkout() -> None:
    """A checkout that lives under a directory named build (or dataset, or
    __pycache__) must not have every file skipped into a vacuous report."""
    with tempfile.TemporaryDirectory() as tmp:
        nest = Path(tmp) / "build" / "checkout"
        nest.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=nest, check=True)
        tools = nest / "tools"
        tools.mkdir()
        (tools / "x.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "tools/x.py"], cwd=nest, check=True)
        report = audit_boundaries(nest)
        assert report["scanned_files"] == 1
        assert report["state"] == "PASS", report.get("error")


def test_boundary_audit_records_symlinks_without_following() -> None:
    """A tracked symlink's blob is its target string, not Python source;
    following it would audit arbitrary host content or crash on procfs."""
    if os.name == "nt":
        return  # creating symlinks needs privilege on Windows; POSIX covers it
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        tools = root / "tools"
        tools.mkdir()
        (tools / "real.py").write_text("x = 1\n", encoding="utf-8")
        target = root / "outside.py"
        target.write_text("import os\nos.system('boom')\n", encoding="utf-8")
        (tools / "alias.py").symlink_to(target)
        subprocess.run(["git", "add", "tools/real.py", "tools/alias.py"], cwd=root, check=True)
        report = audit_boundaries(root)
        assert "tools/alias.py" in report.get("symlinks", [])
        assert report["state"] == "PASS", report["findings"]


def test_no_download_names_the_project_to_its_host() -> None:
    """A `User-Agent` is on record at the host with each file asked for: it says what the program does, and
    nothing of whose it is."""
    agents = {}
    for tree in ("bcir", "tools", "training"):
        for path in sorted((_ROOT / tree).rglob("*.py")):
            text = path.read_text(encoding="utf-8", errors="replace")
            for agent in re.findall(r"""["']User-Agent["']\s*[:,]\s*f?["']([^"']*)""", text):
                agents.setdefault(agent, []).append(path.relative_to(_ROOT).as_posix())
    assert "corpus-fetch/1" in agents, agents  # there are some, and this finds them
    assert not [one for one in agents.items() if "bcir" in one[0].lower()], agents


def test_boundary_audit_unreadable_file_is_a_finding() -> None:
    """A tracked file the auditor cannot read was not audited — that is a
    failing finding, never an escaping OSError."""
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        tools = root / "tools"
        tools.mkdir()
        (tools / "x.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "tools/x.py"], cwd=root, check=True)
        # The read is bounded through an opened descriptor (the stat size is
        # not the read bound), so that is where an unreadable file fails.
        with patch.object(Path, "open", side_effect=OSError("denied")):
            report = audit_boundaries(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "file-unreadable" for item in report["findings"])


def test_truncated_compressed_tar_is_unreadable_not_a_crash() -> None:
    """A truncated .tgz still passes is_tarfile's header sniff, then raises
    EOFError mid-iteration; that must be the unreadable finding."""
    import io
    import tarfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as archive:
            payload = b"A" * 200000
            info = tarfile.TarInfo("a.txt")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        whole = buf.getvalue()
        (root / "cut.tgz").write_bytes(whole[: len(whole) // 2])
        subprocess.run(["git", "add", "cut.tgz"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-unreadable" for item in report["findings"])


def test_prefixed_assignment_secrets_are_matched() -> None:
    """A word boundary before the keyword let every prefixed key
    (DB_PASSWORD, AWS_SECRET_ACCESS_KEY, SECRET_KEY) escape the assignment
    rule — the dominant real-world shape must be visible, while identifier
    substrings (tokenizer, passwords_file) must not fire."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        # Concatenation keeps the assembled key = "value" shapes out of this
        # tracked source, exactly like the other planted fixtures above.
        (root / "settings.py").write_text(
            'DB_PASSWORD = "' + "correct-horse-battery" + '"\n'
            'AWS_SECRET_ACCESS_KEY = "' + "d8f7a6s5kjh324kjh9x" + '"\n'
            'SECRET_KEY = "' + "django-insecure-9f8s7d6f5" + '"\n'
            'tokenizer = "hf-internal/llama-tokenizer"\n'
            'passwords_file = "/etc/passwd-list-x"\n',
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "settings.py"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        hits = [i for i in report["findings"] if i["rule"] == "assignment-secret"]
        assert len(hits) == 3, report["findings"]


def test_boundary_audit_flags_shell_helper_calls() -> None:
    """subprocess.getoutput/getstatusoutput ARE shell string-command
    execution; the declared scope covers them like os.system."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        tools = root / "tools"
        tools.mkdir()
        (tools / "x.py").write_text(
            "import subprocess\nsubprocess.getoutput('ls -la')\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "tools/x.py"], cwd=root, check=True)
        report = audit_boundaries(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "subprocess-shell-helper" for item in report["findings"])


def test_malformed_pyproject_fails_structured_on_both_parser_paths() -> None:
    """tomllib's TOMLDecodeError must produce the same structured FAIL the
    3.10 fallback gives — a divergent contract between hosts is a hole."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text(
            "[project\ndependencies = [\n",
            encoding="utf-8",
        )
        report = audit_deps(root)
    assert report["state"] == "FAIL"
    assert report["inventory_asserted"] is False


def test_unquoted_assignment_secrets_are_matched() -> None:
    """.env-style credentials are unquoted; a bounded unquoted value (16+
    chars carrying a digit) is a finding, while an identifier RHS
    (AUTH_TOKEN = DEFAULT_AUTH_TOKEN) stays out of the rule."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        # Concatenation keeps the assembled shapes out of this tracked source.
        (root / "prod.env").write_text(
            "DB_PASSWORD=" + "hunter2hunter2hunter2" + "\n"
            "aws_secret_access_key = " + "abcdef1234567890abcd" + "\n"
            "AUTH_TOKEN = DEFAULT_AUTH_TOKEN\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "prod.env"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        hits = [i for i in report["findings"] if i["rule"] == "assignment-secret"]
        assert len(hits) == 2, report["findings"]


def test_non_utf8_tracked_filename_is_a_finding_not_a_crash() -> None:
    """git ls-files -z hands back raw filename bytes; a non-UTF-8 name must
    not kill the scan with a UnicodeDecodeError before any verdict."""
    if os.name == "nt":
        return  # byte filenames need a POSIX filesystem
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        with open(os.path.join(os.fsencode(tmp), b"caf\xe9.txt"), "wb") as handle:
            handle.write(b"data\n")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "filename-not-utf8" for item in report["findings"])


def test_boundary_audit_missing_tracked_python_is_a_finding() -> None:
    """A tracked developer script absent from the worktree was not audited;
    rglob-based discovery must not silently omit it under PASS."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        tools = root / "tools"
        tools.mkdir()
        (tools / "x.py").write_text("x = 1\n", encoding="utf-8")
        gone = tools / "gone.py"
        gone.write_text("y = 2\n", encoding="utf-8")
        subprocess.run(["git", "add", "tools/x.py", "tools/gone.py"], cwd=root, check=True)
        gone.unlink()
        report = audit_boundaries(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "file-missing" for item in report["findings"])


def test_boundary_audit_survives_non_utf8_tracked_names() -> None:
    """Tracked-file discovery must decode raw git bytes without raising even
    when some tracked filename is not UTF-8."""
    if os.name == "nt":
        return  # byte filenames need a POSIX filesystem
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        tools = root / "tools"
        tools.mkdir()
        (tools / "x.py").write_text("x = 1\n", encoding="utf-8")
        with open(os.path.join(os.fsencode(tmp), b"caf\xe9.txt"), "wb") as handle:
            handle.write(b"data\n")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = audit_boundaries(root)
        assert report["state"] == "PASS", report["findings"]
        assert report["scanned_files"] == 1


def test_hanging_decoder_is_a_structured_finding() -> None:
    """A decoder that stops terminating is the exact regression the campaign
    hunts; it must become a finding, not a hung required job."""
    if os.name == "nt":
        return  # the SIGALRM watchdog is a POSIX rail
    import random
    import time
    from tools.security.run_decoder_campaign import _probe

    report = _probe(
        "sleepy",
        lambda blob: time.sleep(5),
        b"seed",
        random.Random(0),
        mutations=1,
        timeout=0.5,
    )
    assert report["state"] == "FAIL"
    assert any(f["kind"] == "decoder-hang" for f in report["findings"])


def test_campaign_io_failure_is_not_a_graceful_rejection() -> None:
    """A disk-full or permission error in the campaign's own temp-file plumbing
    is environmental, not a decode verdict — it must surface as a finding
    (RuntimeError, outside the graceful set), never count as rejection."""
    from unittest.mock import patch
    from tools.security import run_decoder_campaign as campaign

    with patch.object(
        campaign.tempfile,
        "TemporaryDirectory",
        side_effect=OSError("disk full"),
    ):
        try:
            campaign._decode_q8_bytes(b"\x00")
        except RuntimeError as exc:
            assert "campaign I/O failed" in str(exc)
        else:
            raise AssertionError("expected RuntimeError")


def test_placeholder_suppression_is_value_shaped_not_substring() -> None:
    """A real credential merely CONTAINING a placeholder-ish substring stays
    a finding; only values that ARE placeholders (a leading placeholder word,
    or long filler runs) are suppressed."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "conf.py").write_text(
            'DB_PASSWORD = "' + "this_is_a_fake_but_real_password_123" + '"\n'
            'API_TOKEN = "' + "changeme" + "-please-now" + '"\n'
            'GH = "ghp_' + "abQ" * 8 + "0000" + 'Z"\n',
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "conf.py"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        rules = [i["rule"] for i in report["findings"]]
        assert rules.count("assignment-secret") == 1, report["findings"]
        assert "github-token" in rules


def test_zip_member_cap_fires_before_the_central_directory_is_read() -> None:
    """The declared EOCD size caps members BEFORE ZipFile materializes every
    ZipInfo — a many-entry ZIP is refused without the allocation."""
    import io
    import zipfile as zf
    from unittest.mock import patch
    from tools.security import scan_secrets as secrets

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        buf = io.BytesIO()
        with zf.ZipFile(buf, "w") as archive:
            for index in range(3):
                archive.writestr(f"m{index}.txt", "data")
        (root / "many.zip").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "ok.py", "many.zip"], cwd=root, check=True)

        def bomb(*args, **kwargs):
            raise AssertionError("ZipFile was constructed before the cap check")

        with patch.object(secrets, "ARCHIVE_MEMBER_CAP", 2):
            with patch.object(secrets.zipfile, "ZipFile", side_effect=bomb):
                report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-unreadable" for item in report["findings"])


def test_differential_requires_the_compiled_rail_when_told() -> None:
    """--require-compiled makes a missing bcir-opt fatal (mirroring
    --require-c): the CI job that builds the binary must not pass without it."""
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    with patch.object(differential, "find_bcir_opt", return_value=None):
        report = differential.run_differential(_ROOT, require_compiled=True)
    assert report["state"] == "FAIL"
    assert "bcir-opt" in report["error"]


def test_r1_python_construction_guard_is_paired_in_the_differential() -> None:
    """R1's Python enforcement is the add_resource construction guard; if it
    regresses to silently overwriting a duplicate RID, the differential must
    record a python-rail disagreement, not leave the case python-less."""
    from unittest.mock import patch
    from bcir.model.graph import Module
    from tools.security import run_malformed_differential as differential

    def overwrite(self, resource):
        self.resources[resource.rid] = resource
        return resource

    with patch.object(differential, "find_bcir_opt", return_value=None):
        with patch.object(Module, "add_resource", overwrite):
            report = differential.run_differential(_ROOT)
    assert report["state"] == "FAIL"
    assert any(
        "compiled-official-r1-duplicate-rid/python" in item for item in report["disagreements"]
    ), report["disagreements"]


def test_verbose_reviewer_output_is_bounded() -> None:
    """capture without a byte budget lets a flooding reviewer OOM the job
    before the timeout fires; the budget produces the structured FAIL."""
    from unittest.mock import patch
    from tools.security import independent_review as review

    with tempfile.TemporaryDirectory() as tmp:
        chatty = Path(tmp) / "chatty.py"
        chatty.write_text(
            "import sys\n"
            "block = b'x' * 65536\n"
            "for _ in range(64):\n"
            "    sys.stdout.buffer.write(block)\n",
            encoding="utf-8",
        )
        with patch.object(review, "REVIEW_OUTPUT_CAP", 1 << 16):
            report = review.run_reviewer([sys.executable, str(chatty)], Path(tmp))
    assert report["state"] == "FAIL"
    assert "exceeded" in report["reason"]


def test_unquoted_alphabetic_secrets_are_matched() -> None:
    """An all-letter passphrase value (20+ lowercase, no separators) is not
    an identifier reference; it must match unquoted, while UPPER_SNAKE and
    snake_case RHS identifiers stay out."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "prod.env").write_text(
            "DB_PASSWORD=" + "correcthorsebatterystaple" + "\n"
            "AUTH_TOKEN = DEFAULT_AUTH_TOKEN\n"
            "SESSION_TOKEN = default_session_token\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "prod.env"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        hits = [i for i in report["findings"] if i["rule"] == "assignment-secret"]
        assert len(hits) == 1, report["findings"]


def test_tar_metadata_bomb_is_bounded_before_iteration() -> None:
    """PAX and GNU long-name headers materialize while the iterator advances,
    BEFORE any TarInfo is yielded — the per-member size loop cannot bound
    them. The whole decompressed stream is bounded up front instead."""
    import io
    import tarfile
    from unittest.mock import patch
    from tools.security import scan_secrets as secrets

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as archive:
            for index in range(64):
                info = tarfile.TarInfo("d/" + "n" * 512 + f"/{index}")
                info.size = 0  # all bulk lives in metadata headers
                archive.addfile(info)
        (root / "meta.tar.gz").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "meta.tar.gz"], cwd=root, check=True)
        with patch.object(secrets, "ARCHIVE_LOGICAL_CAP", 4096):
            report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-unreadable" for item in report["findings"])


def test_reviewer_descendants_cannot_hold_the_harness_open() -> None:
    """A reviewer child that inherits the output pipes and outlives its
    parent must not stall the bounded harness; the process session is put
    down and the drains released."""
    if os.name == "nt":
        return  # process-group teardown is a POSIX rail
    import time
    from unittest.mock import patch
    from tools.security import independent_review as review

    with tempfile.TemporaryDirectory() as tmp:
        parent = Path(tmp) / "parent.py"
        parent.write_text(
            "import json, subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'])\n"
            "print(json.dumps({'passed': True, 'security_concerns': [], "
            "'logic_errors': [], 'summary': 'ok'}))\n",
            encoding="utf-8",
        )
        started = time.monotonic()
        with patch.object(review, "REVIEW_PIPE_GRACE", 1.0):
            report = review.run_reviewer([sys.executable, str(parent)], Path(tmp))
        elapsed = time.monotonic() - started
    assert report["state"] == "PASS", report
    assert elapsed < 4.0, elapsed


def test_duplicate_key_detection_is_linear() -> None:
    """One duplicate among tens of thousands of keys sits under the output
    cap; detection must be single-pass, not a per-key list scan that burns
    minutes of CPU after the process timeout already finished."""
    import time
    from tools.security.independent_review import parse_review

    body = ", ".join(f'"k{index}": 1' for index in range(60000))
    text = (
        '{"passed": true, "security_concerns": [], "logic_errors": [], '
        '"summary": "s", ' + body + ', "k0": 2}'
    )
    started = time.monotonic()
    try:
        parse_review(text)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("expected duplicate-key rejection")
    assert time.monotonic() - started < 5.0


def test_zip_magic_under_a_foreign_suffix_is_inspected() -> None:
    """An archive is what an extractor says it is, not what its suffix says:
    a ZIP named payload.dat still gets its members traversal-checked instead
    of hiding behind the binary policy via its NUL bytes."""
    import io
    import zipfile as zf

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with zf.ZipFile(buf, "w") as archive:
            archive.writestr("../../escape", "nope")
        (root / "payload.dat").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "payload.dat"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-path-traversal" for item in report["findings"])


def test_boundary_audit_fails_when_git_discovery_fails() -> None:
    """ls-files failing INSIDE a git checkout (corrupt metadata, missing git)
    is a discovery failure the audit must surface — never a silent downgrade
    to the fixture walk that no longer knows what is tracked."""
    from unittest.mock import patch
    from tools.security import audit_tool_boundaries as atb

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / ".git").mkdir()
        tools = root / "tools"
        tools.mkdir()
        (tools / "x.py").write_text("x = 1\n", encoding="utf-8")
        with patch.object(atb.subprocess, "run", side_effect=OSError("no git")):
            report = audit_boundaries(root)
    assert report["state"] == "FAIL"
    assert any(item["rule"] == "tracked-discovery-failed" for item in report["findings"])


def test_hanging_python_verifier_is_a_structured_disagreement() -> None:
    """A verify() that stops terminating on a malformed witness must become
    a recorded timeout disagreement, not a hung required job — the compiled
    rail already carries its own 20s bound."""
    if os.name == "nt":
        return  # the SIGALRM watchdog is a POSIX rail
    import time
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    with patch.object(differential, "find_bcir_opt", return_value=None):
        with patch.object(differential, "PYTHON_VERIFY_TIMEOUT", 0.5):
            with patch("bcir.verify.verify", side_effect=lambda module: time.sleep(5)):
                report = differential.run_differential(_ROOT)
    assert report["state"] == "FAIL"
    assert any("timed out" in item for item in report["disagreements"])


def test_nonstandard_json_constants_are_rejected() -> None:
    """NaN and Infinity are not JSON; the permissive json.loads default must
    not let them ride under the fail-closed parse contract."""
    from tools.security.independent_review import parse_review

    text = (
        '{"passed": true, "security_concerns": [], "logic_errors": [], '
        '"summary": "ok", "metric": NaN}'
    )
    try:
        parse_review(text)
    except ValueError:
        pass
    else:
        raise AssertionError("expected rejection of NaN")


def test_zip_magic_under_a_binary_suffix_is_inspected() -> None:
    """The no-read ingress shortcut probes a bounded 262 bytes of signature
    first: a ZIP named payload.pdf still has its members traversal-checked
    while true model blobs stay unmaterialized."""
    import io
    import zipfile as zf

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with zf.ZipFile(buf, "w") as archive:
            archive.writestr("../../escape", "nope")
        (root / "payload.pdf").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "payload.pdf"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "archive-path-traversal" for item in report["findings"])


def test_boundary_audit_flags_fstring_commands() -> None:
    """An f-string command is a string command; the JoinedStr expression
    shape must not slip past the literal-string check."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        tools = root / "tools"
        tools.mkdir()
        (tools / "x.py").write_text(
            'import subprocess\nflag = "-l"\nsubprocess.run(f"ls {flag}")\n',
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "tools/x.py"], cwd=root, check=True)
        report = audit_boundaries(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "subprocess-string-command" for item in report["findings"])


def test_compressed_tar_magic_under_foreign_suffixes_is_inspected() -> None:
    """A gzip'd tar renamed to payload.dat (or hidden under a binary suffix
    like payload.pdf) must still have its members traversal-checked; the
    magic table covers the compressed-tar formats _archive_entries parses."""
    import io
    import tarfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as archive:
            link = tarfile.TarInfo("safe-name")
            link.type = tarfile.SYMTYPE
            link.linkname = "../../escape"
            archive.addfile(link)
        (root / "payload.dat").write_bytes(buf.getvalue())
        (root / "payload.pdf").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "payload.dat", "payload.pdf"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        traversals = [
            item for item in report["findings"] if item["rule"] == "archive-path-traversal"
        ]
        assert len(traversals) == 2, report["findings"]


def test_witness_rejected_for_the_wrong_law_is_a_disagreement() -> None:
    """A witness drifting into a different rejection (syntax rot, another
    law) must not keep the differential green; a rail's rejection has to
    name the law the case exists to test."""
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    real = differential.parse_mlir_text

    def wrong_reason(text):
        out = real(text)
        if out.get("reason") == "duplicate-rid":
            return dict(out, reason="unbalanced")
        return out

    with patch.object(differential, "find_bcir_opt", return_value=None):
        with patch.object(differential, "parse_mlir_text", side_effect=wrong_reason):
            report = differential.run_differential(_ROOT)
    assert report["state"] == "FAIL"
    assert any("reason" in item for item in report["disagreements"])


def test_prefixed_zip_under_foreign_suffixes_is_inspected() -> None:
    """zipfile accepts a ZIP with arbitrary bytes before its first local
    header (the self-extracting shape); the probes must be EOCD-aware, not
    offset-zero magic only — under foreign and binary suffixes alike."""
    import io
    import zipfile as zf

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with zf.ZipFile(buf, "w") as archive:
            archive.writestr("../../escape", "nope")
        blob = b"SFX\x00STUB" + buf.getvalue()
        (root / "payload.dat").write_bytes(blob)
        (root / "payload.bin").write_bytes(blob)
        subprocess.run(["git", "add", "payload.dat", "payload.bin"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        traversals = [
            item for item in report["findings"] if item["rule"] == "archive-path-traversal"
        ]
        assert len(traversals) == 2, report["findings"]


def test_oversized_text_candidate_is_refused_at_ingress() -> None:
    """Every materialized read is bounded: a pathological tracked file with
    no recognized suffix cannot OOM the scan out of its verdict."""
    from unittest.mock import patch
    from tools.security import scan_secrets as secrets

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (root / "huge.log").write_text("A" * 4096, encoding="utf-8")
        subprocess.run(["git", "add", "ok.py", "huge.log"], cwd=root, check=True)
        with patch.object(secrets, "ARCHIVE_LOGICAL_CAP", 1024):
            report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "file-oversized" for item in report["findings"])


def test_compiled_diagnostic_marker_survives_long_notes() -> None:
    """MLIR prints the error line FIRST, then a source quote and a 'see
    current operation' note dump that easily overflows a tail window; the
    law marker must be checked against a head-biased diagnostic capture."""
    if os.name == "nt":
        return  # the fixture verifier is a POSIX shell script
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "fake-bcir-opt"
        fake.write_text(
            "#!/bin/sh\n"
            "printf 'case.mlir:4:5: error: R1: duplicate RID 10\\n' >&2\n"
            "printf 'case.mlir:4:5: note: see current operation: %s\\n' "
            "\"$(printf 'x%.0s' $(seq 1 600))\" >&2\n"
            "exit 1\n",
            encoding="utf-8",
        )
        fake.chmod(0o755)
        with patch.object(differential, "find_bcir_opt", return_value=str(fake)):
            result = differential._compiled_mlir("bcir.module @m { }", _ROOT)
    assert result["rejected"] is True
    assert "R1:" in result["diagnostic"]
    assert result["diagnostic"].startswith("case.mlir")


def test_tar_probe_never_parses_compressed_bytes() -> None:
    """is_tarfile advances into the first member and can materialize a PAX
    payload BEFORE any bound; tarfile must only ever see plain bytes that
    already passed the bounded decompression."""
    import io
    import tarfile as tf
    from unittest.mock import patch
    from tools.security import scan_secrets as secrets

    real = tf.is_tarfile

    def guarded(target):
        if hasattr(target, "read"):
            blob = target.read()
            target.seek(0)
        else:
            with open(target, "rb") as handle:
                blob = handle.read()
        assert not blob.startswith(b"\x1f\x8b"), "is_tarfile saw compressed bytes"
        return real(io.BytesIO(blob))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        buf = io.BytesIO()
        with tf.open(fileobj=buf, mode="w:gz") as archive:
            info = tf.TarInfo("member.txt")
            info.size = 4
            archive.addfile(info, io.BytesIO(b"data"))
        (root / "bundle.tar.gz").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "ok.py", "bundle.tar.gz"], cwd=root, check=True)
        with patch.object(secrets.tarfile, "is_tarfile", side_effect=guarded):
            report = scan_tree(root)
        assert report["state"] == "PASS", report["findings"]


def test_q8_read_io_failure_is_not_graceful() -> None:
    """The decoder's open/fstat/read OSError is environmental (its content
    rejections are all ValueError); it must become a campaign failure, not a
    graceful malformed-input rejection."""
    from unittest.mock import patch
    from tools.security import run_decoder_campaign as campaign

    with patch(
        "bcir.frontends.models.weights_io.read_q8_decoder",
        side_effect=OSError("EIO"),
    ):
        try:
            campaign._decode_q8_bytes(b"\x00")
        except RuntimeError as exc:
            assert "campaign I/O" in str(exc)
        else:
            raise AssertionError("expected RuntimeError")


def test_bom_marked_unicode_text_is_scanned() -> None:
    """UTF-16/32 text carries NUL bytes that the binary heuristic would eat;
    a BOM names the real encoding, and the secrets inside must be seen."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        payload = 'DB_PASSWORD="' + "correct-horse-battery-123" + '"\n'
        (root / "secrets.ps1").write_bytes(payload.encode("utf-16"))
        subprocess.run(["git", "add", "secrets.ps1"], cwd=root, check=True)
        report = scan_tree(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "assignment-secret" for item in report["findings"])


def test_c_campaign_runs_in_its_own_session() -> None:
    """The fuzz wrapper backgrounds per-target subshells; only a process-
    group kill can enforce the wall bound on the whole tree, so the wrapper
    must start in its own session."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from tools.security import run_decoder_campaign as campaign

    captured: dict[str, object] = {}

    import io

    class FakeProc:
        pid = 4242
        returncode = 0
        stdout = io.BytesIO(b"ok")
        stderr = io.BytesIO(b"")

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        captured.update(kwargs)
        return FakeProc()

    posix_os = SimpleNamespace(name="posix", environ=dict(os.environ))
    with patch.object(campaign, "os", posix_os):
        with patch.object(campaign.shutil, "which", return_value="/usr/bin/tool"):
            with patch.object(campaign.subprocess, "Popen", side_effect=fake_popen):
                report = campaign.run_c_campaign(_ROOT, runs=1, seconds=1)
    assert report["state"] == "PASS"
    assert captured.get("start_new_session") is True


def test_verbose_compiled_verifier_is_bounded() -> None:
    """A regressed bcir-opt spraying diagnostics must hit a byte budget and
    become a structured failure, not accumulate unbounded for 20 seconds."""
    if os.name == "nt":
        return  # the fixture verifier is a POSIX shell script
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "fake-bcir-opt"
        fake.write_text(
            "#!/bin/sh\n"
            "i=0\n"
            "while [ $i -lt 64 ]; do printf 'x%.0s' $(seq 1 65536); i=$((i+1)); done\n"
            "exit 1\n",
            encoding="utf-8",
        )
        fake.chmod(0o755)
        with patch.object(differential, "VERIFY_OUTPUT_CAP", 1 << 16):
            with patch.object(differential, "find_bcir_opt", return_value=str(fake)):
                result = differential._compiled_mlir("bcir.module @m { }", _ROOT)
    assert result["state"] == "FAIL"
    assert "exceeded" in result["reason"]


def test_oversized_python_source_is_a_finding() -> None:
    """ast.parse builds a tree far larger than the source; a tracked blob
    must be stat-gated into a finding, never an OOM of the audit."""
    from unittest.mock import patch
    from tools.security import audit_tool_boundaries as atb

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        tools = root / "tools"
        tools.mkdir()
        (tools / "x.py").write_text("x = 1\n", encoding="utf-8")
        (tools / "big.py").write_text("y = 2\n" + "# pad\n" * 800, encoding="utf-8")
        subprocess.run(["git", "add", "tools/x.py", "tools/big.py"], cwd=root, check=True)
        with patch.object(atb, "SOURCE_SIZE_CAP", 1024):
            report = audit_boundaries(root)
        assert report["state"] == "FAIL"
        assert any(item["rule"] == "file-oversized" for item in report["findings"])


def test_find_bcir_opt_searches_the_build_tree_layout() -> None:
    """cmake decides where bcir-opt lands (bin/, tools/...); discovery must
    mirror check_passes.sh's find over the build tree, not a fixed path."""
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        nested = root / "build" / "mlir-build" / "tools" / "bcir-opt-target"
        nested.mkdir(parents=True)
        binary = nested / "bcir-opt"
        binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        binary.chmod(0o755)
        with patch.dict(differential.os.environ, {"BCIR_OPT": ""}):
            with patch.object(differential.shutil, "which", return_value=None):
                found = differential.find_bcir_opt(root)
    assert found == str(binary)


def test_c_campaign_timeout_covers_every_target_the_wrapper_runs() -> None:
    """L8: the C rail's wall bound is every registered target at its own time bound, two at a
    time, plus compiling. The fixed 8x bound was sized for 16 targets; the wrapper now runs 20,
    so a campaign whose every target used its bound was killed healthy."""
    from tools.security import run_decoder_campaign as campaign

    script = _ROOT / "tools" / "c" / "fuzz_streampack.sh"
    text = script.read_text(encoding="utf-8")
    targets = sum(1 for line in text.splitlines() if line.startswith("add_target "))
    assert targets >= 20, targets
    bound = campaign.campaign_timeout(script, 8, workers=2)
    assert bound >= 180 + 8 * ((targets + 1) // 2), bound
    assert bound > 180 + 8 * 8, "no better than the fixed bound it replaced"
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "fuzz.sh"
        fake.write_text("add_target() {  # <key>\n}\nadd_target a x\nadd_target b y\n")
        assert campaign.campaign_timeout(fake, 10, workers=2) == 190
        fake.write_text("add_target a x\nadd_target b y\nadd_target c z\n")
        assert campaign.campaign_timeout(fake, 10, workers=2) == 200
        assert campaign.campaign_timeout(Path(tmp) / "missing.sh", 10, workers=2) == 190


def test_c_campaign_timeout_keeps_the_captured_tails() -> None:
    """On TimeoutExpired the captured output is the only evidence of which
    target hung; the structured FAIL must carry it."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from tools.security import run_decoder_campaign as campaign

    import io

    class FakeProc:
        pid = 4242
        returncode = -9
        calls = 0
        stdout = io.BytesIO(b"target seven \xff hung")
        stderr = io.BytesIO(b"asan \xfe tail")

        def wait(self, timeout=None):
            FakeProc.calls += 1
            if FakeProc.calls == 1:
                raise campaign.subprocess.TimeoutExpired(cmd="fuzz", timeout=5)
            return -9

        def kill(self):
            pass

    # The put-down lives in the shared predicate, so simulating POSIX means
    # patching ITS os too: otherwise a Windows host takes the tree-kill
    # branch and shells out mid-test, which is not what this pins.
    from tools.security import proc_bounds

    posix_os = SimpleNamespace(name="posix", environ=dict(os.environ))
    with patch.object(campaign, "os", posix_os):
        with patch.object(proc_bounds, "os", posix_os):
            with patch.object(campaign.shutil, "which", return_value="/usr/bin/tool"):
                with patch.object(
                    campaign.subprocess, "Popen", side_effect=lambda *a, **k: FakeProc()
                ):
                    report = campaign.run_c_campaign(_ROOT, runs=1, seconds=1)
    assert report["state"] == "FAIL"
    assert "hung" in report["stdout_tail"]
    assert "asan" in report["stderr_tail"]


def test_xz_dictionary_memory_is_bounded() -> None:
    """A kilobyte .tar.xz can declare a giant LZMA2 dictionary that the
    decoder allocates BEFORE the first output byte, so the emitted-bytes cap
    alone cannot bound peak memory; the decode must honor an explicit memory
    limit and fail closed exactly like an over-cap stream."""
    import io
    import tarfile as tf
    from unittest.mock import patch
    from tools.security import scan_secrets as secrets

    buf = io.BytesIO()
    with tf.open(fileobj=buf, mode="w:xz") as archive:
        info = tf.TarInfo("member.txt")
        info.size = 4
        archive.addfile(info, io.BytesIO(b"data"))
    blob = buf.getvalue()
    assert secrets._decompress_bounded(blob)  # a sane limit decodes fine
    with patch.object(secrets, "XZ_MEMORY_LIMIT", 1 << 15):
        assert secrets._tar_probe(blob) is True  # fail-closed, not "binary"
        try:
            secrets._decompress_bounded(blob)
        except ValueError as exc:
            assert "archive-logical-cap" in str(exc)
        else:
            raise AssertionError("expected fail-closed ValueError")


def test_flooding_c_campaign_is_bounded() -> None:
    """A concurrent fuzzer spraying output must hit a per-stream byte budget
    that puts the whole process group down, not accumulate in communicate()
    until the runner OOMs or the wall bound fires."""
    if os.name == "nt":
        return  # the fixture wrapper is a POSIX shell script
    from unittest.mock import patch
    from tools.security import run_decoder_campaign as campaign

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        script = root / "tools" / "c" / "fuzz_streampack.sh"
        script.parent.mkdir(parents=True)
        script.write_text(
            "#!/bin/bash\n"
            "i=0\n"
            "while [ $i -lt 16 ]; do printf 'x%.0s' $(seq 1 65536); i=$((i+1)); done\n"
            "sleep 30\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        with patch.object(campaign, "CAMPAIGN_OUTPUT_CAP", 1 << 16):
            with patch.object(
                campaign.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/" + name,
            ):
                report = campaign.run_c_campaign(root, runs=1, seconds=1)
    assert report["state"] == "FAIL"
    assert "exceeded" in report["reason"]


def test_stalled_pip_audit_is_bounded() -> None:
    """The advisory engine resolves against a network index and spawns pip
    children; a stall must expire into the advisory's fail-closed state,
    never hang the inventory gate."""
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    def stalled(cmd, **kwargs):
        return {
            "launched": True,
            "timed_out": True,
            "overflow": False,
            "pipes_held": False,
            "returncode": -9,
            "stdout": b"",
            "stderr": b"",
            "error": "",
        }

    with patch.object(deps.shutil, "which", return_value="/usr/bin/pip-audit"):
        with patch.object(deps, "run_bounded", side_effect=stalled):
            report = audit_deps(_ROOT)
    assert report["state"] == "FAIL"
    assert report["advisory"]["state"] == "FAIL"
    assert "timed out" in report["advisory"]["error"]


def test_oversized_pyproject_is_unasserted() -> None:
    """tomllib and the fallback multiply metadata size in memory; an
    oversized pyproject must stat-gate into the fail-closed inventory
    verdict, never an OOM of the required audit."""
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pyproject.toml"
        path.write_text(
            '[project]\nname = "x"\n' + "#" * 4096 + "\n",
            encoding="utf-8",
        )
        parsed = deps.parse_pyproject(path)
        assert parsed.get("_unasserted", False) is False  # below cap: normal
        with patch.object(deps, "PYPROJECT_SIZE_CAP", 1024):
            gated = deps.parse_pyproject(path)
    assert gated["_unasserted"] is True


def test_temporary_aws_keys_are_findings() -> None:
    """ASIA-prefixed STS keys are real credentials in the same 20-character
    shape as AKIA; an AKIA-only rule passes a standard leak."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        text = "key = " + "ASIA" + "J9K2M4P6Q8R1S3T5" + "\n"
        (root / "creds.txt").write_text(text, encoding="utf-8")
        subprocess.run(["git", "add", "creds.txt"], cwd=root, check=True)
        report = scan_tree(root)
    assert report["state"] == "FAIL"
    assert any(item["rule"] == "aws-access-key-id" for item in report["findings"])


def test_colon_delimited_mappings_are_scanned() -> None:
    """YAML and JSON store credentials behind a colon, not an equals sign;
    template references (${{ ... }}) stay suppressed as pointers."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        payload = (
            "password"
            + ': "'
            + "correct-horse-battery-123"
            + '"\n'
            + "token"
            + ': "${{ secrets.GITHUB_TOKEN }}"\n'
            + '"api_key"'
            + ': "'
            + "correct-horse-battery-456"
            + '"\n'
        )
        (root / "config.yaml").write_text(payload, encoding="utf-8")
        subprocess.run(["git", "add", "config.yaml"], cwd=root, check=True)
        report = scan_tree(root)
    hits = [item for item in report["findings"] if item["rule"] == "assignment-secret"]
    assert report["state"] == "FAIL"
    assert sorted(item["line"] for item in hits) == [1, 3]


def test_symlink_target_text_is_scanned() -> None:
    """The committed blob of a tracked symlink IS its target string; a token
    embedded there must be a finding without the target being followed."""
    if os.name == "nt":
        return  # symlink creation is privilege-gated on Windows
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        os.symlink("creds/" + "ghp_" + "k9J2mQ4pR6sT1vX3zB5dF7hL0nCwEyGa", root / "link")
        subprocess.run(["git", "add", "link"], cwd=root, check=True)
        report = scan_tree(root)
    assert "link" in report["symlinks"]
    assert report["state"] == "FAIL"
    assert any(
        item["rule"] == "github-token" and item["path"] == "link" for item in report["findings"]
    )


def _v7_tar(name: bytes, payload: bytes) -> bytes:
    """A checksum-valid legacy V7 tar: no ustar magic at offset 257."""
    header = bytearray(512)
    header[0 : len(name)] = name
    header[100:108] = b"0000644\x00"
    header[108:116] = b"0000000\x00"
    header[116:124] = b"0000000\x00"
    header[124:136] = ("%011o" % len(payload)).encode("ascii") + b"\x00"
    header[136:148] = b"00000000000\x00"
    header[148:156] = b"        "
    header[156] = 0x30
    header[148:156] = ("%06o" % sum(header)).encode("ascii") + b"\x00 "
    padded = payload + b"\x00" * ((512 - len(payload) % 512) % 512)
    return bytes(header) + padded + b"\x00" * 1024


def test_legacy_v7_tar_members_are_inspected() -> None:
    """A V7 tar under an unrecognized suffix has no ustar marker; only a
    header-checksum probe keeps its member names from hiding behind the NUL
    heuristic's binary policy (the archive contract is names and links)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (root / "payload.dat").write_bytes(_v7_tar(b"../escape", b"owned\n"))
        subprocess.run(["git", "add", "ok.py", "payload.dat"], cwd=root, check=True)
        report = scan_tree(root)
    assert report["archive_files"] >= 1
    assert report["state"] == "FAIL"
    assert any(item["rule"] == "archive-path-traversal" for item in report["findings"])


def test_bounded_runner_expires_and_caps() -> None:
    """The shared runner's two put-down triggers: a stalled group expires at
    the wall bound; a flooding group dies at the byte budget."""
    if os.name == "nt":
        return  # the fixture commands are POSIX shell
    from tools.security.proc_bounds import run_bounded

    bash = "/bin/bash"
    stalled = run_bounded(
        [bash, "-c", "sleep 30"],
        timeout=0.5,
        cap=1 << 16,
    )
    assert stalled["timed_out"] is True
    flooded = run_bounded(
        [
            bash,
            "-c",
            "i=0; while [ $i -lt 16 ]; do printf 'x%.0s' $(seq 1 65536); i=$((i+1)); done; sleep 30",
        ],
        timeout=30.0,
        cap=1 << 16,
    )
    assert flooded["overflow"] is True
    assert flooded["timed_out"] is False
    assert len(flooded["stdout"]) <= (1 << 16)


def test_stalled_gitleaks_is_bounded() -> None:
    """The opted-in engine must come back as a failing structured outcome
    when it stalls or floods, never hang the scan or exit clean."""
    if os.name == "nt":
        return  # the gitleaks rail is POSIX-gated
    from unittest.mock import patch
    from tools.security import scan_secrets as secrets

    def stalled(cmd, **kwargs):
        return {
            "launched": True,
            "timed_out": True,
            "overflow": False,
            "pipes_held": False,
            "returncode": 0,
            "stdout": b"",
            "stderr": b"",
            "error": "",
        }

    with patch.object(secrets, "run_bounded", side_effect=stalled):
        with patch("shutil.which", return_value="/usr/bin/gitleaks"):
            result = secrets._try_gitleaks(Path("."))
    assert result is not None
    assert "timed out" in result["error"]
    assert result["returncode"] != 0


def test_dependency_groups_fail_closed() -> None:
    """PEP 735 [dependency-groups] tables declare real dependencies the
    expected-inventory schema cannot express; the parser must surface them
    and the audit must refuse to assert around them."""
    from tools.security import audit_dependencies as deps

    text = (
        '[project]\nname = "x"\ndependencies = []\n'
        '[build-system]\nrequires = ["setuptools>=83.0.0"]\n'
        '[dependency-groups]\nqa = ["requests==2.32.5"]\n'
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text(text, encoding="utf-8")
        parsed = deps.parse_pyproject(root / "pyproject.toml")
        assert parsed["dependency_groups"] == ["qa"]
        expected = root / "expected.json"
        expected.write_text(
            json.dumps(
                {
                    "schema": "bcir-dependency-inventory.v1",
                    "runtime": [],
                    "build_system": ["setuptools>=83.0.0"],
                    "optional": {},
                }
            ),
            encoding="utf-8",
        )
        report = audit_deps(root, expected)
    assert report["state"] == "FAIL"
    assert "dependency-groups" in report["error"]


def test_unquoted_passphrases_are_findings() -> None:
    """Separator-delimited lowercase passphrases are a standard credential
    shape; requiring a digit or one uninterrupted run passed them clean."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        payload = (
            "password"
            + ": "
            + "correct-horse-battery-staple"
            + "\n"
            + "password"
            + ": "
            + "your-password-here"
            + "\n"
        )
        (root / "config.yaml").write_text(payload, encoding="utf-8")
        subprocess.run(["git", "add", "config.yaml"], cwd=root, check=True)
        report = scan_tree(root)
    hits = [item for item in report["findings"] if item["rule"] == "assignment-secret"]
    assert report["state"] == "FAIL"
    assert [item["line"] for item in hits] == [1]  # the placeholder stays out


def test_uppercase_python_suffix_is_audited() -> None:
    """rglob('*.py') is case-literal on Linux; a tracked check.PY carrying a
    boundary violation must be discovered and flagged, not silently skipped
    while the same tree passes on case-folding hosts."""
    from tools.security.audit_tool_boundaries import audit_boundaries

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        tools = root / "tools"
        tools.mkdir()
        (tools / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (tools / "check.PY").write_text(
            "import os\nos.system(" + '"ls"' + ")\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = audit_boundaries(root)
    assert report["state"] == "FAIL"
    assert any(
        item["rule"] == "os.system-or-popen" and item["path"].endswith("check.PY")
        for item in report["findings"]
    )


def test_scalar_dependency_fields_are_unasserted() -> None:
    """Valid TOML can still carry a nonsense metadata shape; the parser
    must fail closed, never traceback (list(42)) and never silently shred
    a bare string into characters."""
    from tools.security import audit_dependencies as deps

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "pyproject.toml"
        for body in ("dependencies = 42\n", 'dependencies = "requests"\n'):
            path.write_text('[project]\nname = "x"\n' + body, encoding="utf-8")
            parsed = deps.parse_pyproject(path)
            assert parsed["_unasserted"] is True, body
            assert parsed["runtime"] == [], body


def test_reviewer_put_down_kills_the_tree_on_windows() -> None:
    """Windows has no session to kill, so the put-down must terminate the
    process TREE; a descendant holding the pipes would otherwise outlive
    every advertised bound."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from tools.security import proc_bounds

    killed: dict[str, object] = {}

    class FakeProc:
        pid = 4242

        def kill(self):
            killed["direct"] = True

    def capture(cmd, **kwargs):
        killed["cmd"] = cmd
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    with patch.object(proc_bounds, "os", SimpleNamespace(name="nt")):
        with patch.object(proc_bounds.subprocess, "run", side_effect=capture):
            proc_bounds.put_down_group(FakeProc())
    assert killed["cmd"][:3] == ["taskkill", "/F", "/T"]
    assert killed["cmd"][-1] == "4242"
    assert killed.get("direct") is True


def test_credential_shaped_filenames_are_findings() -> None:
    """Git commits tree-entry names like it commits blobs; a token spelled
    into a filename ships in every clone, and the finding must not echo the
    credential back into the report."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        leaked = "ghp_" + "k9J2mQ4pR6sT1vX3zB5dF7hL0nCwEyGa" + ".txt"
        (root / "keys").mkdir()
        (root / "keys" / leaked).write_text("benign\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = scan_tree(root)
    hits = [item for item in report["findings"] if item["rule"] == "filename-secret"]
    assert report["state"] == "FAIL"
    assert len(hits) == 1
    assert hits[0]["path"] == "keys/<redacted>"
    assert "ghp_" not in json.dumps(report)


def test_put_down_never_raises_from_the_tree_terminator() -> None:
    """The put-down runs inside timeout and overflow paths that must still
    return a structured verdict; no failure of the terminator may escape and
    turn a bounded FAIL into a traceback."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from tools.security import proc_bounds

    killed: dict[str, object] = {}

    class FakeProc:
        pid = 4242

        def kill(self):
            killed["direct"] = True

    def exploding(cmd, **kwargs):
        raise TypeError("a wrapped subprocess implementation")

    with patch.object(proc_bounds, "os", SimpleNamespace(name="nt")):
        with patch.object(proc_bounds.subprocess, "run", side_effect=exploding):
            proc_bounds.put_down_group(FakeProc())  # must not raise
    assert killed.get("direct") is True


def test_wrong_shaped_metadata_tables_are_unasserted() -> None:
    """A scalar or list where a metadata TABLE belongs raises on .get (or is
    coerced away by `or {}`); the parser must fail closed instead."""
    from tools.security import audit_dependencies as deps

    bodies = ('project = "x"\n', "project = []\n", "build-system = 42\n")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pyproject.toml"
        for body in bodies:
            path.write_text(body, encoding="utf-8")
            parsed = deps.parse_pyproject(path)
            assert parsed["_unasserted"] is True, body
            assert parsed["runtime"] == [], body


def test_credential_shaped_names_are_redacted_in_every_report_field() -> None:
    """A finding that redacts while the binaries/archives/symlinks lists keep
    the raw name still republishes the credential through --json-out."""
    if os.name == "nt":
        return  # symlink creation is privilege-gated on Windows
    token = "ghp_" + "k9J2mQ4pR6sT1vX3zB5dF7hL0nCwEyGa"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / (token + ".bin")).write_bytes(b"\x00\x01binary\x00")
        (root / (token + ".zip")).write_bytes(
            b"PK\x03\x04" + b"\x00" * 26 + b"PK\x05\x06" + b"\x00" * 18
        )
        os.symlink("elsewhere", root / (token + ".link"))
        (root / (token + ".txt")).write_text("benign\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = scan_tree(root)
    assert report["state"] == "FAIL"
    assert len([f for f in report["findings"] if f["rule"] == "filename-secret"]) == 4
    # The whole serialized report, not just the findings, must be clean.
    assert token not in json.dumps(report)
    assert report["binaries"] == ["<redacted>"]
    assert report["symlinks"] == ["<redacted>"]


def test_secret_bearing_directories_are_redacted() -> None:
    """A credential can name a DIRECTORY; copying the parent through
    verbatim republishes it just as surely as the basename would."""
    token = "ghp_" + "k9J2mQ4pR6sT1vX3zB5dF7hL0nCwEyGa"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / token).mkdir()
        (root / token / "safe.txt").write_text("benign\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = scan_tree(root)
    hits = [f for f in report["findings"] if f["rule"] == "filename-secret"]
    assert report["state"] == "FAIL" and len(hits) == 1
    assert hits[0]["path"] == "<redacted>/safe.txt"  # the safe half survives
    assert token not in json.dumps(report)


def test_schema_prose_is_not_a_secret() -> None:
    """The quoted branch is the only value shape with no structural
    requirement, so prose lands in it. A short whitespace-bearing value is
    a description; a passphrase-length one is still a credential."""
    from tools.security.scan_secrets import _scan_text

    prose = _scan_text("f", '"token_counts": "object or null",')
    assert prose == []
    for line in (
        "password" + ': "' + "correct-horse-battery-123" + '"',
        "password" + ' = "' + "correct horse battery staple" + '"',
    ):
        assert [h["rule"] for h in _scan_text("f", line)] == ["assignment-secret"], line


def test_compiled_verifier_descendants_are_a_structured_failure() -> None:
    """BCIR_OPT may name a wrapper; a helper holding the pipes after the
    direct process exits must be reported, not silently outlive the rail."""
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    def held(cmd, **kwargs):
        return {
            "launched": True,
            "timed_out": False,
            "overflow": False,
            "pipes_held": True,
            "returncode": 0,
            "stdout": b"",
            "stderr": b"",
            "error": "",
        }

    with patch.object(differential, "find_bcir_opt", return_value="/usr/bin/fake"):
        with patch.object(differential, "run_bounded", side_effect=held):
            result = differential._compiled_mlir("bcir.module @m { }", _ROOT)
    assert result["state"] == "FAIL"
    assert "descendants" in result["reason"]


def test_python_witness_paired_to_its_intended_law() -> None:
    """A witness that keeps rejecting under a DIFFERENT law leaves the rail
    green while the law it exists to test has regressed; the Python rail
    needs the same pairing the text and compiled rails carry."""
    from unittest.mock import patch
    from types import SimpleNamespace
    from tools.security import run_malformed_differential as differential

    real = differential._bounded_verify

    def wrong_law(probe):
        diags = real(probe)
        # Simulate the regression: still rejected, but by another law.
        return [SimpleNamespace(law="R99") for _ in diags] if diags else diags

    with patch.object(differential, "_bounded_verify", side_effect=wrong_law):
        report = differential.run_differential(_ROOT)
    assert report["state"] == "FAIL"
    assert any("/python: rejected under laws" in item for item in report["disagreements"]), report[
        "disagreements"
    ]


def test_zip_symlink_under_lzma_is_uninspectable() -> None:
    """LZMA builds its decompressor from member properties BEFORE any byte
    emerges, so a declared dictionary allocates ahead of the read cap; a
    symlink member under that method must fail closed, never be opened."""
    import io
    import zipfile as zf

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        buf = io.BytesIO()
        with zf.ZipFile(buf, "w") as archive:
            info = zf.ZipInfo("link")
            info.create_system = 3
            info.external_attr = 0o120777 << 16  # S_IFLNK
            info.compress_type = 14  # ZIP_LZMA
            archive.writestr(info, "target")
        (root / "bundle.zip").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = scan_tree(root)
    assert report["state"] == "FAIL"
    assert any(item["rule"] == "archive-unreadable" for item in report["findings"])


def test_symlinked_pyproject_is_unasserted() -> None:
    """stat() follows links, so a symlink to /dev/zero reports size 0 and
    then reads without end; the metadata ingress must refuse every
    non-regular file rather than dereference it."""
    if os.name == "nt":
        return  # symlink creation is privilege-gated on Windows
    from tools.security import audit_dependencies as deps

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        link = root / "pyproject.toml"
        os.symlink("/dev/zero", link)
        parsed = deps.parse_pyproject(link)
        assert parsed["_unasserted"] is True
        missing = deps.parse_pyproject(root / "absent.toml")
        assert missing["_unasserted"] is True
        real = root / "real.toml"
        real.write_text('[project]\ndependencies = ["a>=1"]\n', encoding="utf-8")
        assert deps.parse_pyproject(real)["runtime"] == ["a>=1"]


def test_credential_in_non_utf8_filename_is_redacted() -> None:
    """Replacement decoding rewrites only the invalid byte, so an ASCII
    credential survives it intact; the non-UTF-8 branch must redact like
    the UTF-8 one instead of printing the token."""
    if os.name == "nt":
        return  # the raw byte cannot be written into an NT filename
    token = "ghp_" + "k9J2mQ4pR6sT1vX3zB5dF7hL0nCwEyGa"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        raw = (token + "\udcff.txt").encode("utf-8", "surrogateescape")
        (root / os.fsdecode(raw)).write_bytes(b"benign\n")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = scan_tree(root)
    rules = {item["rule"] for item in report["findings"]}
    assert report["state"] == "FAIL"
    assert "filename-not-utf8" in rules and "filename-secret" in rules
    assert token not in json.dumps(report)


def test_nested_build_directories_are_still_audited() -> None:
    """A generated tree is a path PREFIX; as a component-wide name it
    excluded tracked developer scripts under any nested directory so
    called, and the missing-file reconciliation excluded them too."""
    from tools.security.audit_tool_boundaries import audit_boundaries

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        nested = root / "tools" / "build"
        nested.mkdir(parents=True)
        (root / "tools" / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (nested / "release.py").write_text(
            "import os\nos.system(" + '"ls"' + ")\n",
            encoding="utf-8",
        )
        generated = root / "build"
        generated.mkdir()
        (generated / "gen.py").write_text(
            "import os\nos.system(" + '"ls"' + ")\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = audit_boundaries(root)
    flagged = {item["path"] for item in report["findings"]}
    assert report["state"] == "FAIL"
    assert "tools/build/release.py" in flagged  # nested: audited
    assert not any(p.startswith("build/") for p in flagged)  # root: generated


def test_debug_preset_build_is_discovered() -> None:
    """mlir/CMakePresets sends the debug preset to build/mlir-build-debug;
    discovery that searched only the release tree recorded the compiled rail
    unavailable beside a valid official build."""
    from unittest.mock import patch
    from tools.security import run_malformed_differential as differential

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        binary = root / "build" / "mlir-build-debug" / "bin" / "bcir-opt"
        binary.parent.mkdir(parents=True)
        binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        binary.chmod(0o755)
        with patch.dict(differential.os.environ, {"BCIR_OPT": ""}):
            with patch.object(differential.shutil, "which", return_value=None):
                found = differential.find_bcir_opt(root)
    assert found == str(binary)


def test_configured_clang_is_honored() -> None:
    """The wrapper supports CLANG, so a host with only a versioned clang
    must run the campaign rather than skip it and fail --require-c."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from tools.security import run_decoder_campaign as campaign

    seen: dict[str, object] = {}

    def which(name):
        seen.setdefault("asked", []).append(name)  # type: ignore[union-attr]
        return "/usr/bin/" + Path(name).name if "clang" in name or name == "bash" else None

    import io

    class FakeProc:
        pid = 4242
        returncode = 0
        stdout = io.BytesIO(b"ok")
        stderr = io.BytesIO(b"")

        def wait(self, timeout=None):
            return 0

    # Popen is faked: this pins the PREFLIGHT's toolchain resolution, and a
    # real spawn of the resolved path would depend on the host (it does not
    # exist on Windows, where the launch guard would then report FAIL).
    posix_os = SimpleNamespace(
        name="posix",
        environ={**os.environ, "CLANG": "/opt/llvm/bin/clang-19"},
    )
    with patch.object(campaign, "os", posix_os):
        with patch.object(campaign.shutil, "which", side_effect=which):
            with patch.object(campaign.subprocess, "Popen", side_effect=lambda *a, **k: FakeProc()):
                report = campaign.run_c_campaign(_ROOT, runs=1, seconds=1)
    assert "/opt/llvm/bin/clang-19" in seen["asked"]  # type: ignore[operator]
    assert report["state"] == "PASS", report


def test_campaign_launch_failure_is_structured() -> None:
    """`which` can succeed and the exec still fail — a dangling symlink, a
    non-executable wrapper, a path that moved. Every path out of this rail
    is a structured state, never a traceback in place of the verdict."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from tools.security import run_decoder_campaign as campaign

    def exploding(*args, **kwargs):
        raise FileNotFoundError(2, "The system cannot find the file specified")

    posix_os = SimpleNamespace(name="posix", environ=dict(os.environ))
    with patch.object(campaign, "os", posix_os):
        with patch.object(campaign.shutil, "which", return_value="/usr/bin/tool"):
            with patch.object(campaign.subprocess, "Popen", side_effect=exploding):
                report = campaign.run_c_campaign(_ROOT, runs=1, seconds=1)
    assert report["state"] == "FAIL"
    assert "failed to start" in report["reason"]


def test_implementation_errors_are_never_graceful() -> None:
    """A blanket exception tuple counted unchecked indexing as a graceful
    rejection, so a decoder could regress to raising IndexError on every
    mutation and still report PASS. Only the declared type counts."""
    import random
    from tools.security.run_decoder_campaign import _probe

    def index_error(_data: bytes) -> str:
        raise IndexError("unchecked indexing")

    row = _probe("streampack", index_error, b"seed", random.Random(0), mutations=3)
    assert row["state"] == "FAIL"
    kinds = {item["kind"] for item in row["findings"]}
    assert "ungraceful-seed" in kinds and "ungraceful" in kinds
    assert all(item.get("type") == "IndexError" for item in row["findings"])


def test_decoder_watchdog_cannot_be_swallowed() -> None:
    """Decoders wrap broad `except Exception` around inner decodes; an
    Exception-derived watchdog is caught there and re-raised as the
    surface's declared rejection, so the stalled mutation reads as
    graceful and the campaign reports PASS."""
    import random
    from tools.security.run_decoder_campaign import _DecodeHang, _probe
    from bcir.abi.streampack_abi import AbiError

    assert not issubclass(_DecodeHang, Exception)

    def swallowing(_data: bytes):
        # Exactly the shape of artifact_bundle's inner validation.
        try:
            raise _DecodeHang("decode exceeded 10s")
        except Exception as exc:  # noqa: BLE001
            raise AbiError("wrapped") from exc

    row = _probe("streampack", swallowing, b"seed", random.Random(0), mutations=2)
    assert row["state"] == "FAIL"
    assert any(item["kind"] == "decoder-hang" for item in row["findings"])


def test_bomless_utf16_text_is_scanned() -> None:
    """BOM-less UTF-16 carries interleaved NULs; the generic heuristic filed
    it as binary and never looked inside."""
    for encoding in ("utf-16-le", "utf-16-be"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            payload = "password" + ": " + "correct-horse-battery-staple" + "\n"
            (root / "config.yaml").write_bytes(payload.encode(encoding))
            subprocess.run(["git", "add", "-A"], cwd=root, check=True)
            report = scan_tree(root)
        assert report["state"] == "FAIL", encoding
        assert report["text_files"] == 1, encoding
        assert any(item["rule"] == "assignment-secret" for item in report["findings"]), encoding


def test_archive_member_names_are_scanned_for_secrets() -> None:
    """A member name or link target is committed metadata like a tree entry;
    the traversal predicate read those strings but the secret rules did not."""
    import io
    import zipfile as zf

    token = "ghp_" + "k9J2mQ4pR6sT1vX3zB5dF7hL0nCwEyGa"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        buf = io.BytesIO()
        with zf.ZipFile(buf, "w") as archive:
            archive.writestr(token + ".txt", "benign\n")
        (root / "bundle.zip").write_bytes(buf.getvalue())
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = scan_tree(root)
    assert report["state"] == "FAIL"
    assert any(item["rule"] == "archive-metadata-secret" for item in report["findings"])
    assert token not in json.dumps(report)  # the member name is never echoed


def test_yaml_block_scalar_secrets_are_findings() -> None:
    """`password: |-` puts the key and its value on separate lines; neither
    is credential-shaped alone."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        body = (
            "password"
            + ": |-\n  "
            + "correct-horse-battery-staple"
            + "\n"
            + "note"
            + ": |-\n  "
            + "your-password-here"
            + "\n"
        )
        (root / "config.yaml").write_text(body, encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = scan_tree(root)
    hits = [i for i in report["findings"] if i["rule"] == "assignment-secret"]
    assert report["state"] == "FAIL"
    assert [i["line"] for i in hits] == [1]  # the placeholder stays suppressed


def test_non_utf8_archive_member_names_are_findings_not_crashes() -> None:
    """tarfile exposes a member's invalid byte as a surrogate; a strict
    fingerprint encode then tracebacks the required scan in place of its
    archive-path-traversal finding."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (root / "bundle.tar").write_bytes(_v7_tar(b"../bad\xff", b"owned\n"))
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = scan_tree(root)
    assert report["state"] == "FAIL"
    assert any(item["rule"] == "archive-path-traversal" for item in report["findings"])


def test_boundary_findings_survive_strict_stdout() -> None:
    """A finding on a non-UTF-8 path must be printable under a strict
    stdout, exactly like the missing-file branch's printable form — the
    audit's report is its deliverable, not a traceback trigger."""
    if os.name == "nt":
        return  # the raw byte cannot be written into an NT filename
    from tools.security.audit_tool_boundaries import audit_boundaries

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        tools = root / "tools"
        tools.mkdir()
        raw = ("bad\udcff.py").encode("utf-8", "surrogateescape")
        (tools / os.fsdecode(raw)).write_bytes(b"import os\nos.system('ls')\n")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        report = audit_boundaries(root)
    assert report["state"] == "FAIL"
    flagged = [f for f in report["findings"] if f["rule"] == "os.system-or-popen"]
    assert flagged
    for finding in flagged:
        finding["path"].encode("utf-8")  # strict: printable everywhere


def test_json_escaped_credential_keys_are_findings() -> None:
    """JSON resolves ASCII \\uXXXX escapes at runtime, so an escaped key
    names the same credential; the raw-line rule never saw it."""
    from tools.security.scan_secrets import _scan_text

    line = '{"passw' + "\\u006f" + 'rd": "' + "correct-horse-battery-staple" + '"}'
    hits = _scan_text("f", line)
    assert [h["rule"] for h in hits] == ["assignment-secret"]
    benign = '{"c\\u006flor": "blue-green-teal-cyan"}'
    assert _scan_text("f", benign) == []


def test_toml_multiline_string_secrets_are_findings() -> None:
    """A TOML triple-quoted opener puts the key and its value on separate
    lines, exactly like a YAML block scalar; neither line is
    credential-shaped alone."""
    from tools.security.scan_secrets import _scan_text

    basic = '"' * 3
    literal = "'" * 3
    body = (
        "password"
        + " = "
        + basic
        + "\n"
        + "correct-horse-battery-staple"
        + "\n"
        + basic
        + "\n"
        + "token"
        + " = "
        + literal
        + "\n"
        + "example"
        + "\n"
        + literal
        + "\n"
    )
    hits = _scan_text("config.toml", body)
    assert [h["line"] for h in hits] == [1]  # the placeholder stays suppressed


def test_bomless_utf16_with_cjk_preamble_is_scanned() -> None:
    """A CJK preamble carries no NUL in either byte of its code units, so
    the sample's parity vote is silent — but the ASCII credential further
    down still interleaves NULs the whole-file vote can see."""
    from tools.security.scan_secrets import _decode_text, _scan_text, _utf16_bomless

    text = "汉" * 5000 + "\n" + "password" + ": " + "correct-horse-battery-staple" + "\n"
    blob = text.encode("utf-16-le")
    assert _utf16_bomless(blob) == "utf-16-le"
    hits = _scan_text("notes.txt", _decode_text(blob))
    assert [h["rule"] for h in hits] == ["assignment-secret"]
    # An even-length plain-ASCII file must NOT start decoding as UTF-16
    # garbage: valid UTF-8 with no NUL signal is single-byte text.
    assert _utf16_bomless(b"ab" * 4096) is None


def test_staged_secrets_are_scanned() -> None:
    """The index is what the next commit records: a secret staged and then
    overwritten with a benign worktree copy must still be a finding."""
    token = "ghp_" + ("cd" * 18)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        target = root / "config.py"
        target.write_text('token = "' + token + '"\n', encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        target.write_text("token = None\n", encoding="utf-8")
        report = scan_tree(root)
    assert report["state"] == "FAIL"
    staged = [i for i in report["findings"] if i["path"].endswith("(staged)")]
    assert "github-token" in {i["rule"] for i in staged}
    assert token not in json.dumps(report)  # fingerprints only, ever


def test_seed_construction_failure_is_a_structured_campaign_verdict() -> None:
    """An encoder or I/O failure while BUILDING a seed is the campaign
    failing to run — a structured surface FAIL, never a traceback that
    also silences the C rail behind it."""
    from tools.security import run_decoder_campaign as campaign

    def broken() -> bytes:
        raise OSError("disk full")

    original = campaign._q8_seed, campaign._statement_seed
    campaign._q8_seed = campaign._statement_seed = broken
    try:
        results = campaign.run_python_campaign(2, 20260828)
    finally:
        campaign._q8_seed, campaign._statement_seed = original
    by_name = {item["surface"]: item for item in results}
    # Every surface still reports, read from the campaign's own list rather than a mirror of it.
    assert set(by_name) == set(campaign.REQUIRED_PYTHON)
    for broken_surface in ("bcirq8", "statement"):
        assert by_name[broken_surface]["state"] == "FAIL"
        kinds = [f["kind"] for f in by_name[broken_surface]["findings"]]
        assert kinds == ["seed-construction-failed"], (broken_surface, kinds)
    assert by_name["streampack"]["state"] == "PASS"
    assert by_name["store"]["state"] == "PASS"


def test_assignment_matcher_is_linear_time() -> None:
    """A keyword-free separator run made the greedy prefix group retry from
    every word boundary — tens of kilobytes stalled the required scan
    quadratically. The wall bound is generous: the linear rule finishes
    ~1000x inside it, the quadratic one was half a minute outside."""
    import time
    from tools.security.scan_secrets import RULES

    rule = dict(RULES)["assignment-secret"]
    lines = ["a-" * 20000 + "b", ("password" + "_") * 8000 + "x"]
    start = time.perf_counter()
    for line in lines:
        assert rule.search(line) is None
    assert time.perf_counter() - start < 2.0
    # The rewrite keeps the rule's exact reach: separator-joined key
    # shapes still match, substring identifiers still do not.
    assert rule.search("DB_" + "PASSWORD" + ' = "' + "hunter2hunter2007" + '"')
    assert rule.search("client_" + "secret" + ": " + "abc123def456ghi789")
    assert not rule.search("secretariat" + ' = "' + "abcdefghijklmno" + '"')
    assert not rule.search("passwords_file" + ' = "' + "abcdefghijklmno" + '"')


def test_single_line_toml_multiline_secrets_are_findings() -> None:
    """`password = \"\"\"value\"\"\"` opens and closes on one line: the inline
    quoted branch reads one quote then demands 12+ non-quote characters,
    and the delimiter's second quote ends it immediately, so this form
    matched nothing on either path."""
    from tools.security.scan_secrets import _scan_text

    basic = '"' * 3
    literal = "'" * 3
    value = "correct-horse-battery-staple"
    assert [
        h["line"] for h in _scan_text("c.toml", "password" + " = " + basic + value + basic + "\n")
    ] == [1]
    assert [
        h["line"] for h in _scan_text("c.toml", "token" + " = " + literal + value + literal + "\n")
    ] == [1]
    # The value still faces the placeholder rules.
    assert _scan_text("c.toml", "password" + " = " + basic + "your-password-here" + basic) == []


def test_index_flagged_paths_are_staged_scanned() -> None:
    """`--assume-unchanged` and `--skip-worktree` tell git to stop comparing
    an entry, so `git diff` reports no divergence while the staged secret
    still ships. Entries git was told not to check are exactly the ones the
    scan must check itself."""
    token = "ghp_" + ("ef" * 18)
    for flag in ("--skip-worktree", "--assume-unchanged"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            target = root / "x.py"
            target.write_text('token = "' + token + '"\n', encoding="utf-8")
            subprocess.run(["git", "add", "-A"], cwd=root, check=True)
            subprocess.run(["git", "update-index", flag, "x.py"], cwd=root, check=True)
            target.write_text("token = None\n", encoding="utf-8")
            report = scan_tree(root)
        assert report["state"] == "FAIL", flag
        assert "github-token" in {i["rule"] for i in report["findings"]}, flag
        assert token not in json.dumps(report), flag


def test_staged_blobs_are_bounded_before_materializing() -> None:
    """A `git show` into a captured pipe expands the whole object into this
    process first, so a highly compressible staged blob could exhaust the
    runner before any post-hoc length check ran. The cap is asked of the
    OBJECT, before a byte is materialized."""
    from tools.security.git_index import STAGED_OVERSIZED, staged_blob
    from tools.security.scan_secrets import ARCHIVE_LOGICAL_CAP

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        big = root / "big.bin"
        # Compresses to a few hundred bytes in the object store; expands
        # past the ingress cap only when materialized.
        big.write_bytes(b"\0" * (ARCHIVE_LOGICAL_CAP + 4096))
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        big.write_bytes(b"small\n")
        # The witness is that the bytes are never fetched: `git show` is
        # what materializes them, so refusing before it runs IS the bound.
        import tools.security.git_index as scanner

        original = scanner.subprocess.Popen

        def _no_materialize(args: list[str], *rest: object, **kw: object) -> object:
            # `cat-file -s` asks the object's size and is what the bound
            # runs on; `show` is what expands it into this process.
            assert "show" not in args, "staged blob materialized past the cap"
            return original(args, *rest, **kw)

        scanner.subprocess.Popen = _no_materialize  # type: ignore[misc]
        try:
            assert staged_blob(root, "big.bin", cap=ARCHIVE_LOGICAL_CAP) is STAGED_OVERSIZED
        finally:
            scanner.subprocess.Popen = original  # type: ignore[misc]
        report = scan_tree(root)
    assert report["state"] == "FAIL"
    assert "file-oversized" in {i["rule"] for i in report["findings"]}


def test_utf16_probe_survives_a_split_surrogate_pair() -> None:
    """A four-byte multiple is not code-point alignment: an odd number of
    BMP characters ahead of a supplementary one puts its surrogate pair
    astride the sample boundary, and the strict probe decode then rejects a
    file that is in fact valid UTF-16."""
    from tools.security.scan_secrets import (
        _decode_text,
        _kind_for,
        _scan_text,
        _utf16_bomless,
    )

    for encoding in ("utf-16-le", "utf-16-be"):
        text = (
            "A" * 4095
            + "\U0001f600"
            + "\n"
            + "password"
            + ": "
            + "correct-horse-battery-staple"
            + "\n"
        )
        blob = text.encode(encoding)
        assert _utf16_bomless(blob) == encoding
        assert _kind_for("notes.txt", blob) == "text"
        hits = _scan_text("notes.txt", _decode_text(blob))
        assert [h["rule"] for h in hits] == ["assignment-secret"], encoding
    # Trimming a dangling high surrogate must not turn plain text into a
    # UTF-16 claim.
    assert _utf16_bomless(b"ab" * 4096) is None


def test_concatenated_xz_streams_are_bounded() -> None:
    """Concatenated streams are valid xz, but an unbounded COUNT of them is
    its own resource: each costs a decompressor and a pass over the
    remainder, and EMPTY streams advance no output cap at all, so the
    logical-byte budget never fired. Feeding the whole suffix to each new
    decompressor made it quadratic on top of that."""
    import lzma
    import time
    from tools.security.scan_secrets import _xz_bounded

    empty = lzma.compress(b"", format=lzma.FORMAT_XZ)
    start = time.perf_counter()
    try:
        _xz_bounded(empty * 20_000)
        raise AssertionError("a 20,000-stream file must be refused, not decoded")
    except ValueError as exc:
        assert "cap" in str(exc)
    assert time.perf_counter() - start < 5.0
    # Legitimate xz is untouched: single, concatenated, and null-padded.
    plain = b"hello world\n" * 100
    assert _xz_bounded(lzma.compress(plain, format=lzma.FORMAT_XZ)) == plain
    first, second = b"first-part\n", b"second-part\n"
    head = lzma.compress(first, format=lzma.FORMAT_XZ)
    tail = lzma.compress(second, format=lzma.FORMAT_XZ)
    assert _xz_bounded(head + tail) == first + second
    assert _xz_bounded(head + b"\x00" * 8 + tail) == first + second


def test_escaped_toml_delimiters_do_not_end_the_value() -> None:
    """In a TOML basic string a backslash escapes the next character, so an
    escaped quote followed by two literal ones is part of the value. A raw
    find() stopped there and inspected only the prefix, while tomllib reads
    the credential that follows."""
    import tomllib
    from tools.security.scan_secrets import _scan_text

    basic = '"' * 3
    literal = "'" * 3
    value = "correct-horse-battery-staple"
    doc = "password" + " = " + basic + "x\\" + basic + value + basic + "\n"
    # The oracle: tomllib puts the credential inside the value.
    assert value in tomllib.loads(doc)["password"]
    assert [h["line"] for h in _scan_text("c.toml", doc)] == [1]
    # A literal string has no escape character at all, so its scan stays
    # literal — the backslash there is data, not an escape.
    short = "token" + " = " + literal + "a\\" + literal + "\n"
    assert tomllib.loads(short)["token"] == "a\\"
    assert _scan_text("c.toml", short) == []


def test_registered_suite_survives_missing_repo_only_trees() -> None:
    """The wheel ships `bcir.tests.*` but not `tools/`, so a registered test
    module that imports it took the whole suite down during DISCOVERY, before
    a single test ran. A skip is honest only where absence is expected: in a
    source checkout the tree is present, so the same import error stays
    fatal there."""
    from bcir.tests import run_all

    assert run_all._is_source_checkout() is True  # this repo, right now
    sentinel = "bcir.tests._not_a_real_module"
    real_import = run_all.importlib.import_module

    def _fake(name: str):
        if name == sentinel:
            raise ModuleNotFoundError("No module named 'tools'", name="tools")
        return real_import(name)

    original_modules = run_all._MODULES
    original_source = run_all._is_source_checkout
    run_all.importlib.import_module = _fake
    run_all._MODULES = [sentinel]
    try:
        # Installed environment: the module is skipped BY NAME, never silently.
        run_all._is_source_checkout = lambda: False
        pairs, skipped = run_all._collect_tests()
        assert pairs == [] and skipped == [(sentinel, "tools")]
        # Source checkout: the very same failure is fatal.
        run_all._is_source_checkout = lambda: True
        try:
            run_all._collect_tests()
            raise AssertionError("a source checkout must not skip an import error")
        except ModuleNotFoundError:
            pass
    finally:
        run_all.importlib.import_module = real_import
        run_all._MODULES = original_modules
        run_all._is_source_checkout = original_source
    assert run_all._is_source_checkout() is True


def test_staged_python_blobs_are_audited() -> None:
    """The boundary audit read the worktree while the next commit records the
    index — the same defect the secret scan closed, on the other rail. Both
    now reconcile through one shared predicate."""
    from tools.security import audit_tool_boundaries, git_index, scan_secrets
    from tools.security.audit_tool_boundaries import audit_boundaries

    # L14: one predicate, not a second copy.
    assert audit_tool_boundaries.staged_divergent is git_index.staged_divergent
    assert scan_secrets.staged_divergent is git_index.staged_divergent
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "tools").mkdir()
        target = root / "tools" / "release.py"
        target.write_text("import os\nos.system('ls')\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        target.write_text("x = 1\n", encoding="utf-8")
        report = audit_boundaries(root)
    assert report["state"] == "FAIL"
    flagged = [f for f in report["findings"] if f["rule"] == "os.system-or-popen"]
    assert [f["path"] for f in flagged] == ["tools/release.py (staged)"]


def test_yaml_escaped_credential_keys_are_findings() -> None:
    """YAML resolves \\xNN and \\UNNNNNNNN at load time exactly as JSON
    resolves \\uXXXX, so all three spell the same credential key. The
    shadow-line scan only understood the JSON form, and its trigger only
    looked for that form's prefix."""
    from tools.security.scan_secrets import _scan_text

    value = "correct-horse-battery-staple"
    back = chr(92)
    for escape in (back + "x6f", back + "U0000006f", back + "u006f"):
        line = '"passw' + escape + 'rd": "' + value + '"'
        assert [h["rule"] for h in _scan_text("c.yaml", line)] == ["assignment-secret"], escape
    # Decoding must not manufacture findings: a benign escaped key stays
    # benign, and an escaped SPACE does not stitch a keyword together.
    assert _scan_text("c.yaml", '{"c' + back + 'x6flor": "blue-green-teal-cyan"}') == []
    assert _scan_text("c.yaml", 'note = "a' + back + 'x20b"') == []


def test_secret_scan_discovery_failure_is_a_verdict() -> None:
    """A root that is not a checkout (or whose metadata is unreadable) left
    the required scan raising RuntimeError — no verdict, no exit code, no
    --json-out artifact. The boundary audit already answered this shape with
    a finding; both rails now do."""
    from tools.security.scan_secrets import scan_tree

    with tempfile.TemporaryDirectory() as tmp:
        report = scan_tree(Path(tmp))  # no .git anywhere
    assert report["state"] == "FAIL"
    assert [i["rule"] for i in report["findings"]] == ["tracked-discovery-failed"]
    assert report["tracked_files"] == 0
    # The report is still a REPORT: serializable, with every documented key.
    json.dumps(report)
    for key in ("root", "text_files", "binary_files", "archive_files", "engine"):
        assert key in report


def test_configured_bcir_opt_command_name_is_resolved() -> None:
    """`BCIR_OPT` may name a command on PATH — the WSL wrapper executes the
    variable directly — but the gate tested it only as a filesystem path and
    then fell back to the stock name, reporting the compiled rail missing
    beside a runnable binary."""
    import os
    import stat as stat_module
    from tools.security.run_malformed_differential import find_bcir_opt

    with tempfile.TemporaryDirectory() as tmp:
        bindir = Path(tmp)
        exe = bindir / "custom-bcir-opt"
        exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat_module.S_IXUSR)
        old_path, old_opt = os.environ.get("PATH", ""), os.environ.get("BCIR_OPT")
        os.environ["PATH"] = f"{bindir}{os.pathsep}{old_path}"
        os.environ["BCIR_OPT"] = "custom-bcir-opt"
        try:
            resolved = find_bcir_opt(Path(tmp))
        finally:
            os.environ["PATH"] = old_path
            if old_opt is None:
                os.environ.pop("BCIR_OPT", None)
            else:
                os.environ["BCIR_OPT"] = old_opt
    if os.name == "nt":
        return  # a bare .sh stub is not executable through which() on Windows
    assert resolved == str(exe)


def test_repo_only_modules_are_classified_before_import() -> None:
    """Import failure catches only the modules that import a repo-only TREE.
    These import cleanly and fail on the first missing asset, so the packaged
    runner classifies them by declaration — before import, and only outside a
    source checkout."""
    from bcir.tests import run_all

    # Anti-drift: every declared name is a module the runner actually runs.
    registered = set(run_all._MODULES)
    assert run_all._REPO_ONLY_MODULES <= registered, run_all._REPO_ONLY_MODULES - registered
    # The two modules the finding named must be covered by the declaration.
    assert "bcir.tests.test_docs_claims" in run_all._REPO_ONLY_MODULES
    assert "bcir.tests.test_asn1_ecn_law_parity" in run_all._REPO_ONLY_MODULES
    sample = "bcir.tests.test_docs_claims"
    original_modules, original_source = run_all._MODULES, run_all._is_source_checkout
    run_all._MODULES = [sample]
    try:
        run_all._is_source_checkout = lambda: False
        pairs, skipped = run_all._collect_tests()
        assert pairs == [] and skipped == [(sample, "repository assets")]
        # In a source checkout the registry is inert: the module runs.
        run_all._is_source_checkout = lambda: True
        pairs, skipped = run_all._collect_tests()
        assert skipped == [] and pairs, "a checkout must still run repo-only modules"
    finally:
        run_all._MODULES = original_modules
        run_all._is_source_checkout = original_source


def test_ci_exercises_the_declared_python_floor() -> None:
    """`requires-python` is a claim about which interpreters this package
    supports. Every other Python job runs a newer one, so without a cell
    pinned to the floor the claim was asserted by nothing."""
    root = _ROOT
    declared = ""
    for line in (root / "pyproject.toml").read_text(encoding="utf-8").splitlines():
        if line.replace(" ", "").startswith("requires-python="):
            declared = line.split("=", 1)[1].strip().strip('"')
            break
    assert declared, "pyproject.toml must declare requires-python"
    floor = ".".join(declared.lstrip(">=~^ ").split(".")[:2])
    workflow = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "python-floor:" in workflow, "no job pins the declared floor"
    # The floor CI runs must be the floor pyproject declares: raising one
    # without the other fails here rather than shipping an untested claim.
    assert f'python: ["{floor}"]' in workflow, f"no CI cell runs Python {floor}"


def test_wrapped_mapping_values_are_findings() -> None:
    """JSON and YAML both let a value wrap onto the line after its key, and
    line by line neither half is credential-shaped: the key has no value and
    the value has no key. Same split as a block scalar without the marker."""
    from tools.security.scan_secrets import _scan_text

    value = "correct-horse-battery-staple"
    nl = "\n"
    document = "{" + nl + '  "password":' + nl + '    "' + value + '"' + nl + "}"
    assert json.loads(document)["password"] == value  # the oracle
    assert [h["rule"] for h in _scan_text("c.json", document)] == ["assignment-secret"]
    assert [h["rule"] for h in _scan_text("c.yaml", "password:" + nl + "  " + value)] == [
        "assignment-secret"
    ]
    # Negatives: the placeholder rules still apply across the break, a
    # nested mapping is not a value, and neither is the next key.
    assert _scan_text("c.yaml", "password:" + nl + "  your-password-here") == []
    assert _scan_text("c.yaml", "password:" + nl + "  type: string") == []
    assert _scan_text("c.yaml", "password:" + nl + "username: bobby") == []


def test_staged_dependency_metadata_is_audited() -> None:
    """The worktree file is not what the next commit records: a dependency
    staged and then restored to benign worktree content shipped under PASS
    on this rail, after the secret scan and the boundary audit had both
    already learned to reconcile against the index."""
    from tools.security.audit_dependencies import audit

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        metadata = root / "pyproject.toml"
        metadata.write_text(
            '[project]\nname="x"\nversion="1"\ndependencies = ["requests==2.0"]\n', encoding="utf-8"
        )
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        metadata.write_text(
            '[project]\nname="x"\nversion="1"\ndependencies = []\n', encoding="utf-8"
        )
        expected = root / "expected.json"
        expected.write_text(
            json.dumps({"runtime": [], "build_system": [], "optional": {}}), encoding="utf-8"
        )
        report = audit(root, expected)
    assert report["state"] == "FAIL"
    assert any(m["field"] == "staged:runtime" for m in report["mismatches"])


def test_unreadable_expected_inventory_is_a_failing_report() -> None:
    """The committed inventory is INPUT to this gate exactly as
    pyproject.toml is. Absent, malformed or wrong-shaped, it left the
    required audit raising before it built a verdict — no exit-code
    contract, no --json-out artifact."""
    from tools.security.audit_dependencies import audit

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text('[project]\nname="x"\nversion="1"\n', encoding="utf-8")
        cases = {
            "missing.json": None,
            "malformed.json": "{not json",
            "wrong_shape.json": json.dumps({"runtime": "not-a-list"}),
            "not_an_object.json": json.dumps([1, 2, 3]),
        }
        for name, body in cases.items():
            target = root / name
            if body is not None:
                target.write_text(body, encoding="utf-8")
            report = audit(root, target)
            assert report["state"] == "FAIL", name
            assert report["inventory_asserted"] is False, name
            assert "expected inventory could not be read" in report["error"], name
            json.dumps(report)  # still a serializable REPORT


def test_worktree_source_read_is_bounded() -> None:
    """`stat` is not a read bound: a tracked file that grows between the
    size check and the read was materialized whole and then multiplied by
    ast.parse. The staged blob was already read at cap + 1; the worktree
    file now is too."""
    from tools.security.audit_tool_boundaries import SOURCE_SIZE_CAP, audit_boundaries

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "tools").mkdir()
        target = root / "tools" / "big.py"
        target.write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        target.write_bytes(b"# " + b"a" * (SOURCE_SIZE_CAP + 4096) + b"\n")

        # The race itself: stat reports the size the file had a moment ago
        # while the read sees what it has grown to. Injecting the stale
        # answer is the only way to witness the window; without it the
        # pre-existing stat check catches the file and proves nothing.
        real_stat = Path.stat

        class _Stale:
            st_size = 6
            st_mode = target.stat().st_mode

        def _stale_stat(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            if self == target:
                return _Stale()
            return real_stat(self, *args, **kwargs)

        Path.stat = _stale_stat  # type: ignore[method-assign]
        try:
            report = audit_boundaries(root)
        finally:
            Path.stat = real_stat  # type: ignore[method-assign]
    assert report["state"] == "FAIL"
    assert "file-oversized" in {f["rule"] for f in report["findings"]}


def test_staged_symlinks_are_recorded_not_parsed() -> None:
    """A `.py` staged as a SYMLINK carries its target string as the blob.
    Parsing that as Python produced `python-parse-error` locally for a
    commit CI passes, because a clean checkout takes the worktree symlink
    branch and never parses it."""
    from tools.security.audit_tool_boundaries import audit_boundaries
    from tools.security.git_index import staged_mode

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "tools").mkdir()
        (root / "pkg").mkdir()
        (root / "pkg" / "target.py").write_text("x = 1\n", encoding="utf-8")
        link = root / "tools" / "link.py"
        link.symlink_to("../pkg/target.py")  # target is not valid Python
        (root / "tools" / "real.py").write_text("z = 3\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        link.unlink()
        link.write_text("y = 2\n", encoding="utf-8")
        assert staged_mode(root, "tools/link.py") == "120000"
        report = audit_boundaries(root)
    assert report["state"] == "PASS", report["findings"]
    assert "tools/link.py (staged)" in report["symlinks"]


def test_dotted_toml_keys_reach_the_continuation_collectors() -> None:
    """`auth.password = \"\"\"...\"\"\"` is an ordinary dotted TOML key naming
    the same leaf. The inline rule crosses the dot through its \\b, but the
    anchored collectors rejected the prefix outright, and the inline rule
    cannot cross a triple-quote delimiter — so the value was invisible."""
    import tomllib
    from tools.security.scan_secrets import _scan_text

    value = "correct-horse-battery-staple"
    quote = '"' * 3
    # Built by concatenation: written out whole, these fixture lines are
    # themselves credential-shaped and the tree scan flags this file.
    key = "auth." + "password" + " = "
    deep = "a.b." + "password" + " = "
    same_line = key + quote + value + quote + "\n"
    wrapped = key + quote + "\n" + value + "\n" + quote + "\n"
    assert tomllib.loads(same_line)["auth"]["password"] == value  # oracle
    assert tomllib.loads(wrapped)["auth"]["password"].strip() == value
    assert [h["line"] for h in _scan_text("c.toml", same_line)] == [1]
    assert [h["line"] for h in _scan_text("c.toml", wrapped)] == [1]
    assert _scan_text("c.toml", deep + quote + value + quote), "deep dots"
    # The value still faces the placeholder rules through the dotted key.
    assert _scan_text("c.toml", key + quote + "your-password-here" + quote) == []


def test_escaped_keys_reach_the_continuation_collectors() -> None:
    """An escaped key spelling and a wrapped value were each handled, and
    their COMBINATION was not: the decoded shadow fed only the per-line
    rules, where the key and its value are still on different lines."""
    import json
    from tools.security.scan_secrets import _scan_text

    value = "correct-horse-battery-staple"
    back = chr(92)
    document = (
        "{" + "\n" + '  "passw' + back + 'u006frd":' + "\n" + '    "' + value + '"' + "\n" + "}"
    )
    assert json.loads(document)["password"] == value  # oracle
    assert [h["rule"] for h in _scan_text("c.json", document)] == ["assignment-secret"]
    # YAML's \\xNN spelling on the same shape, and a block scalar too.
    assert _scan_text("c.yaml", '"passw' + back + 'x6frd":' + "\n" + "  " + value)
    assert _scan_text("c.yaml", '"passw' + back + 'x6frd": |-' + "\n" + "  " + value)
    # Decoding must not manufacture a finding from a benign escaped key.
    assert _scan_text("c.yaml", '"c' + back + 'x6flor":' + "\n" + "  blue-green-teal") == []


def test_secret_scan_worktree_read_is_bounded() -> None:
    """`stat` answers about the past; the read is where memory is committed.
    A tracked file that grows between the two was materialized whole and
    then classified, decoded and scanned past the ingress cap. The boundary
    audit and the staged blob were already read at cap + 1."""
    from tools.security.scan_secrets import ARCHIVE_LOGICAL_CAP, scan_tree

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        target = root / "notes.txt"
        target.write_text("small\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        target.write_bytes(b"a" * (ARCHIVE_LOGICAL_CAP + 4096))
        real_stat = Path.stat

        class _Stale:
            st_size = 6
            st_mode = target.stat().st_mode

        def _stale_stat(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            if self == target:
                return _Stale()
            return real_stat(self, *args, **kwargs)

        Path.stat = _stale_stat  # type: ignore[method-assign]
        try:
            report = scan_tree(root)
        finally:
            Path.stat = real_stat  # type: ignore[method-assign]
    assert report["state"] == "FAIL"
    assert "file-oversized" in {item["rule"] for item in report["findings"]}


def test_expected_inventory_requires_its_fields() -> None:
    """An ABSENT field is not an empty one. `_string_list(None)` and
    `_table(None)` normalize omissions to empty values — the right reading
    for optional pyproject metadata, the wrong one for the inventory this
    gate asserts against, where it raised KeyError instead."""
    from tools.security.audit_dependencies import audit

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text('[project]\nname="x"\nversion="1"\n', encoding="utf-8")
        for name, body in {
            "empty.json": {},
            "no_runtime.json": {"build_system": [], "optional": {}},
            "no_optional.json": {"runtime": [], "build_system": []},
        }.items():
            target = root / name
            target.write_text(json.dumps(body), encoding="utf-8")
            report = audit(root, target)
            assert report["state"] == "FAIL", name
            assert report["inventory_asserted"] is False, name
            json.dumps(report)


def test_differential_setup_failure_is_a_verdict() -> None:
    """Every fixture this rail compares is built by the oracle it tests, so
    an optimizer or emitter regression made setup raise before any case ran
    and before a report existed — a traceback in place of the verdict, and
    no --json-out artifact."""
    from unittest.mock import patch
    import bcir.kbcir as kbcir
    from tools.security.run_malformed_differential import run_differential

    with patch.object(kbcir, "optimize", side_effect=RuntimeError("regressed")):
        report = run_differential(_ROOT)
    assert report["state"] == "FAIL"
    assert report["cases"] == []
    assert "fixtures could not be built" in report["error"]
    assert "RuntimeError" in report["error"]
    json.dumps(report)


def test_repo_only_registry_covers_the_compiling_tiers() -> None:
    """The quick tier hides host toolchains behind its `which` gate, so the
    C-compiling modules SELF-SKIP there and an installed-wheel run at the
    default tier looks clean. At `--tier c-runtime` the compiler is visible
    and those modules reach for `runtime/c` sources the wheel never ships:
    23 modules, 122 failures. A registry validated only at the tier that
    cannot reach the defect is not validated."""
    from bcir.tests import run_all

    registered = set(run_all._MODULES)
    assert run_all._REPO_ONLY_MODULES <= registered, run_all._REPO_ONLY_MODULES - registered
    # The modules the finding named, plus the rest of the C-compiling set
    # the c-runtime tier exposed.
    for name in (
        "bcir.tests.test_artifact_bundle",
        "bcir.tests.test_c_runtime",
        "bcir.tests.test_native_ai",
        "bcir.tests.test_train_c_kernels",
    ):
        assert name in run_all._REPO_ONLY_MODULES, name


def test_dependency_declarations_are_redacted_in_reports() -> None:
    """A PEP 508 direct reference can CARRY a credential
    (`pkg @ https://user:secret@host/x.whl`). The mismatch report copied
    the declaration verbatim into `declared` and `mismatches`, so
    --json-out republished it — and the scanner's rules do not recognize
    URL userinfo, so nothing else caught the leak."""
    from tools.security.audit_dependencies import audit

    # Named `value`, not `secret`: the scanner's own rule matches a
    # keyword-named variable holding a passphrase, and this file is scanned.
    value = "correct-horse-battery-staple"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dependency = "private @ https://user:" + value + "@example.com/pkg.whl"
        (root / "pyproject.toml").write_text(
            '[project]\nname="x"\nversion="1"\ndependencies = ["' + dependency + '"]\n',
            encoding="utf-8",
        )
        expected = root / "expected.json"
        expected.write_text(
            json.dumps({"runtime": [], "build_system": [], "optional": {}}), encoding="utf-8"
        )
        report = audit(root, expected)
    serialized = json.dumps(report)
    assert report["state"] == "FAIL"
    assert value not in serialized  # the whole report, not just findings
    # Exact, not a substring search: `"example.com" in serialized` reads as
    # a URL host check to a static analyser (CodeQL's
    # py/incomplete-url-substring-sanitization, and fairly — that shape IS
    # unsafe when it gates a redirect). Asserting the redacted declaration
    # itself is both unambiguous and a stronger claim: the credential is
    # gone, the package, host and path survive, and nothing else moved.
    # The whole userinfo goes, not the password half: a token is as often
    # the username as the password, so the redaction is by POSITION.
    assert report["declared"]["runtime"] == ["private @ https://<redacted>@example.com/pkg.whl"]


def test_bomless_utf32_text_is_scanned() -> None:
    """UTF-32 wraps every ASCII character in three NULs, so the generic
    heuristic filed such a file as binary and never scanned it — while
    `json.loads` reads it back normally."""
    from tools.security.scan_secrets import _decode_text, _kind_for, _scan_text

    value = "correct-horse-battery-staple"
    document = '{"' + "password" + '":"' + value + '"}'
    for encoding in ("utf-32-le", "utf-32-be"):
        blob = document.encode(encoding)
        assert json.loads(blob)["password"] == value  # the oracle
        assert _kind_for("c.json", blob) == "text", encoding
        assert [h["rule"] for h in _scan_text("c.json", _decode_text(blob))] == [
            "assignment-secret"
        ], encoding
    # The probe must not reclassify ordinary text or real binary.
    assert _kind_for("a.txt", b"hello world\n") == "text"
    assert _kind_for("a.bin", bytes(range(256)) * 4) == "binary"


def test_quoted_dotted_key_segments_are_matched() -> None:
    """TOML allows a dotted key's segments to be quoted. `tomllib` resolves
    the credential under the same leaf, but the anchored collectors took
    bare segments only, and the inline rule cannot cross a triple quote."""
    import tomllib
    from tools.security.scan_secrets import _scan_text

    value = "correct-horse-battery-staple"
    quote = '"' * 3
    for prefix in ('"auth".' + "password", "auth." + '"password"', "'auth'." + "password"):
        document = prefix + " = " + quote + value + quote + "\n"
        assert tomllib.loads(document)["auth"]["password"] == value, prefix
        assert [h["line"] for h in _scan_text("c.toml", document)] == [1], prefix
    # Placeholder suppression survives the quoted prefix.
    assert (
        _scan_text("c.toml", '"auth".' + "password" + " = " + quote + "your-password-here" + quote)
        == []
    )


def test_staged_symlinks_are_not_classified_by_suffix() -> None:
    """An archive-suffixed path staged as a SYMLINK carries its target
    string as the blob. Classifying that by the `.zip` suffix reported
    `archive-unreadable` — a local FAIL on a commit CI accepts, since a
    clean checkout takes the worktree symlink branch."""
    import io
    import zipfile
    from tools.security.scan_secrets import scan_tree

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("ok.txt", "fine")
        (root / "notes.txt").write_text("hello\n", encoding="utf-8")
        link = root / "link.zip"
        link.symlink_to("../elsewhere/target.zip")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        link.unlink()
        link.write_bytes(buf.getvalue())
        report = scan_tree(root)
    assert report["state"] == "PASS", report["findings"]
    assert "link.zip (staged)" in report["symlinks"]


def test_staged_symlink_targets_are_still_scanned() -> None:
    """Handling the staged symlink must not stop scanning it: the target
    string is committed text and a credential can hide in a path."""
    from tools.security.scan_secrets import scan_tree

    token = "ghp_" + ("ab" * 18)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "notes.txt").write_text("hello\n", encoding="utf-8")
        link = root / "cfg.txt"
        link.symlink_to("../vault/" + token + "/secret.txt")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        link.unlink()
        link.write_text("benign\n", encoding="utf-8")
        report = scan_tree(root)
    assert report["state"] == "FAIL"
    assert "github-token" in {item["rule"] for item in report["findings"]}
    assert token not in json.dumps(report)


def test_expected_inventory_is_bounded_at_ingress() -> None:
    """The gate's own reference data is input: `json.loads` allocates a
    multiple of its text, so a padding-heavy inventory could exhaust the
    job before any shape check ran, even though pyproject.toml is capped."""
    from tools.security.audit_dependencies import INVENTORY_SIZE_CAP, audit

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text('[project]\nname="x"\nversion="1"\n', encoding="utf-8")
        oversized = root / "big.json"
        oversized.write_text(
            '{"runtime":[],"build_system":[],"optional":{},"pad":"'
            + "a" * (INVENTORY_SIZE_CAP + 4096)
            + '"}',
            encoding="utf-8",
        )
        report = audit(root, oversized)
    assert report["state"] == "FAIL"
    assert report["inventory_asserted"] is False
    json.dumps(report)


def test_malformed_verifier_diagnostics_are_a_disagreement() -> None:
    """A verifier that regresses by RETURNING something malformed rather
    than raising escaped every per-case guard at the attribute access, so
    the rail emitted a traceback, wrote no --json-out, and skipped the
    remaining comparisons."""
    from unittest.mock import patch
    import bcir.verify as verifier
    from tools.security.run_malformed_differential import run_differential

    with patch.object(verifier, "verify", return_value=[object()]):
        report = run_differential(_ROOT)
    assert report["state"] == "FAIL"
    assert any("malformed diagnostics" in d for d in report["disagreements"])
    assert report["cases"], "the remaining cases must still be compared"
    json.dumps(report)


def test_staged_archive_spool_failure_is_a_finding() -> None:
    """Probing a staged archive needs a real path, so its bytes are spooled
    to a temporary file — and that write is I/O like any other. A full or
    unavailable temp directory raised outside the archive error handling,
    so the required scan emitted a traceback instead of its verdict and its
    --json-out artifact."""
    import io
    import zipfile
    from unittest.mock import patch
    import tools.security.scan_secrets as scanner
    from tools.security.scan_secrets import scan_tree

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("ok.txt", "fine")
        target = root / "payload.zip"
        target.write_bytes(buf.getvalue())
        (root / "notes.txt").write_text("hello\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        # Divergent, so the staged archive path runs at all.
        second = io.BytesIO()
        with zipfile.ZipFile(second, "w") as archive:
            archive.writestr("other.txt", "different")
        target.write_bytes(second.getvalue())
        with patch.object(scanner.tempfile, "NamedTemporaryFile", side_effect=OSError("no space")):
            report = scan_tree(root)
    assert report["state"] == "FAIL"
    staged = [i for i in report["findings"] if i["path"].endswith("(staged)")]
    assert [i["rule"] for i in staged] == ["archive-unreadable"]
    json.dumps(report)


def test_advisory_output_is_redacted() -> None:
    """pip-audit names the requirement it could not resolve on stderr and the
    package it audited in its JSON report, so the engine's own output carries
    whatever the declaration carried. Redacting `declared` while retaining
    the engine's output verbatim moved the leak rather than closing it. A
    stub engine on PATH, so the FULL spawn path runs (L7, L19)."""
    import os
    import stat as stat_module
    from unittest.mock import patch
    from tools.security.audit_dependencies import audit

    value = "correct-horse-battery-staple"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dependency = "private @ https://user:" + value + "@example.com/pkg.whl"
        expected = _advisory_project(root, dependency)
        # The stub does with the requirement what the engine does: complains
        # about it on stderr and names it in the report it writes.
        bindir = root / "bin"
        bindir.mkdir()
        engine = bindir / "pip-audit"
        engine.write_text(_STUB_ENGINE, encoding="utf-8")
        engine.chmod(engine.stat().st_mode | stat_module.S_IXUSR)
        old_path = os.environ.get("PATH", "")
        os.environ["PATH"] = f"{bindir}{os.pathsep}{old_path}"
        try:
            with patch.dict(os.environ, {"PIP_AUDIT": ""}):
                report = audit(root, expected)
        finally:
            os.environ["PATH"] = old_path
    if os.name == "nt":
        return  # a /bin/sh stub is not executable through which() there
    serialized = json.dumps(report)
    advisory = report["advisory"]
    assert advisory["engine"] == "pip-audit"
    assert report["state"] == "FAIL"
    assert advisory["state"] == "FAIL"
    assert advisory["runs"]["resolved"]["audited"] == 1
    # A URL declaration has no floor to pin, so that run is refused and
    # reported (redacted), and the floor run has nothing to do.
    assert advisory["runs"]["floor"]["state"] == "SKIPPED"
    assert advisory["unattributable"] == ["private @ https://<redacted>@example.com/pkg.whl"]
    assert value not in serialized, "the engine's own output leaked it"
    assert "<redacted>" in advisory["runs"]["resolved"]["stderr_tail"]
    assert "<redacted>" in json.dumps(advisory["vulnerable"])
    assert advisory["vulnerable"][0]["run"] == "resolved"
    assert advisory["vulnerable"][0]["vulns"] == [
        {"id": "GHSA-stub", "aliases": [], "fix_versions": []},
    ]


_STUB_ENGINE = """#!/bin/sh
# A pip-audit stand-in: find the requirements file it was handed, echo its
# content where the real engine would (the resolver's complaint on stderr,
# the package name in the JSON report), and report one finding.
req=""
while [ $# -gt 0 ]; do
  if [ "$1" = "--requirement" ]; then req=$(cat "$2"); fi
  shift
done
printf 'ERROR: could not resolve %s\\n' "$req" >&2
printf '{"dependencies":[{"name":"%s","version":"1","vulns":[{"id":"GHSA-stub","fix_versions":[],"aliases":[]}]}],"fixes":[]}' "$req"
exit 1
"""


def test_staged_expected_inventory_is_audited() -> None:
    """The audit asserts declared metadata AGAINST the inventory, so both
    sides of that comparison are index-sensitive. Reconciling only
    pyproject.toml left the mirror-image hole."""
    from tools.security.audit_dependencies import audit

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "pyproject.toml").write_text('[project]\nname="x"\nversion="1"\n', encoding="utf-8")
        inventory = root / "expected.json"
        inventory.write_text(
            json.dumps({"runtime": ["requests==2.0"], "build_system": [], "optional": {}}),
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        # Staged inventory demands a dependency; worktree copy is benign.
        inventory.write_text(
            json.dumps({"runtime": [], "build_system": [], "optional": {}}), encoding="utf-8"
        )
        report = audit(root, inventory)
    assert report["state"] == "FAIL"
    assert any(m["field"] == "staged-inventory:runtime" for m in report["mismatches"]), report[
        "mismatches"
    ]


def test_escaped_quotes_in_quoted_key_segments() -> None:
    """A quoted TOML key segment may contain an escaped quote. The segment
    pattern stopped at that raw quote, and the inline rule cannot cross a
    triple-quote opener, so the credential was invisible to both."""
    import tomllib
    from tools.security.scan_secrets import _scan_text

    value = "correct-horse-battery-staple"
    quote = '"' * 3
    back = chr(92)
    prefix = '"au' + back + '"th".' + "password"
    document = prefix + " = " + quote + value + quote + "\n"
    assert tomllib.loads(document)['au"th']["password"] == value  # oracle
    assert [h["line"] for h in _scan_text("c.toml", document)] == [1]


def test_multilingual_bomless_utf32_is_scanned() -> None:
    """The UTF-32 probe counted three-NUL groups, which asks "is this mostly
    ASCII?" — so non-ASCII text ahead of a credential sank the vote and the
    file fell through to the binary heuristic. Validity decides now."""
    from tools.security.scan_secrets import _decode_text, _kind_for, _scan_text

    value = "correct-horse-battery-staple"
    document = '{"note":"' + ("漢" * 10) + '","' + "password" + '":"' + value + '"}'
    for encoding in ("utf-32-le", "utf-32-be"):
        blob = document.encode(encoding)
        assert json.loads(blob)["password"] == value  # oracle
        assert _kind_for("c.json", blob) == "text", encoding
        assert [h["rule"] for h in _scan_text("c.json", _decode_text(blob))] == [
            "assignment-secret"
        ], encoding
    # Validity must not admit what is not UTF-32.
    assert _kind_for("a.txt", b"hello world!") == "text"
    assert _kind_for("a.txt", "hello".encode("utf-16-le")) == "text"
    assert _kind_for("a.bin", bytes(range(256)) * 4) == "binary"
    assert _kind_for("a.bin", b"\x00" * 4096) == "binary"


def test_escaped_quotes_inside_inline_values() -> None:
    """`[^'\\"]` knew neither which quote opened the value nor that a
    backslash escapes the next character, so a JSON value containing an
    escaped quote ended at that raw quote and no branch recovered it."""
    from tools.security.scan_secrets import _scan_text

    value = "correct-horse-battery-staple"
    back = chr(92)
    document = '{"' + "password" + '":"x' + back + '"' + value + '"}'
    assert json.loads(document)["password"] == 'x"' + value  # oracle
    assert [h["rule"] for h in _scan_text("c.json", document)] == ["assignment-secret"]
    # Splitting the branches must not weaken either one.
    assert _scan_text("f", "password: '" + value + "'")
    assert _scan_text("f", '{"' + "password" + '":"' + value + '"}')
    assert _scan_text("f", "password: 'your-password-here'") == []
    assert _scan_text("f", "token_counts: 'object or null'") == []


def test_yaml_node_properties_precede_the_credential() -> None:
    """A YAML anchor or tag stands between a key and its scalar without
    changing the scalar: `password: !!str "x"` and `password: &a x` store
    the credential `x`. Every RHS rule stopped at the property and matched
    nothing, so a tracked YAML file holding a real passphrase behind a tag
    scanned clean — inline, wrapped and block-scalar alike."""
    from tools.security.scan_secrets import _scan_text

    # Built by concatenation: this file is itself scanned by the tree pass.
    key = "pass" + "word"
    value = "correct-horse-battery-staple"
    tagged = [
        key + ': !!str "' + value + '"',  # tag, quoted
        key + ": &dbpass " + value,  # anchor, bare
        key + ": !!str " + value,  # tag, bare
        key + ': &dbpass !!str "' + value + '"',  # both, in YAML's order
        key + ": &dbpass\n  " + value,  # property, value wraps
        key + ": !!str |\n  " + value,  # property, block scalar
    ]
    for document in tagged:
        findings = _scan_text("conf.yaml", document)
        assert len(findings) == 1, (document, findings)
        assert findings[0]["rule"].endswith("secret"), findings

    # An ALIAS is a reference to another node, not a value — it stays
    # suppressed exactly as ${VAR} does, and a placeholder behind a tag is
    # still judged by its value shape (L6), not by the property.
    assert _scan_text("conf.yaml", key + ": *dbpass") == []
    assert _scan_text("conf.yaml", key + ': !!str "changeme-please-now"') == []


def test_url_username_only_credentials_are_redacted() -> None:
    """Userinfo is credential material by POSITION. The first redaction
    matched `user:secret@` and kept the username, so a token used as the
    whole username (`https://<token>@host/x.whl`) survived into `declared`,
    and so did a username beside a password."""
    from tools.security.audit_dependencies import audit

    value = "correct-horse-battery-staple"
    shapes = [
        "private @ https://" + value + "@example.com/pkg.whl",
        "private @ https://" + value + ":@example.com/pkg.whl",
        "private @ https://user:" + value + "@example.com/pkg.whl",
    ]
    for dependency in shapes:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text(
                '[project]\nname="x"\nversion="1"\ndependencies = ["' + dependency + '"]\n',
                encoding="utf-8",
            )
            expected = root / "expected.json"
            expected.write_text(
                json.dumps({"runtime": [], "build_system": [], "optional": {}}), encoding="utf-8"
            )
            report = audit(root, expected)
        assert report["state"] == "FAIL"
        assert value not in json.dumps(report), dependency
        assert report["declared"]["runtime"] == [
            "private @ https://<redacted>@example.com/pkg.whl"
        ], dependency

    # A URL with no userinfo is untouched: redaction is not a blanket
    # rewrite of every dependency URL.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text(
            '[project]\nname="x"\nversion="1"\n'
            'dependencies = ["public @ https://example.com/pkg.whl"]\n',
            encoding="utf-8",
        )
        expected = root / "expected.json"
        expected.write_text(
            json.dumps({"runtime": [], "build_system": [], "optional": {}}), encoding="utf-8"
        )
        report = audit(root, expected)
    assert report["declared"]["runtime"] == ["public @ https://example.com/pkg.whl"]


def test_boundary_audit_paths_are_redacted() -> None:
    """A tracked path can BE a credential. The secret scan has redacted
    secret-bearing path components since round 24; the boundary audit
    copied the display path verbatim into every finding and the symlink
    inventory, and prints them to the CI log — the same defect, one rail
    late, so both now share the one predicate (L14)."""
    from tools.security.audit_tool_boundaries import audit_boundaries

    token = "ghp_" + "0a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        tools = root / "tools"
        tools.mkdir()
        (tools / (token + ".py")).write_text("import os\nos.system('ls')\n", encoding="utf-8")
        (tools / "plain.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "user.email=a@b",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "fixture",
            ],
            check=True,
        )
        report = audit_boundaries(root)

    assert report["state"] == "FAIL"
    assert token not in json.dumps(report)
    paths = [finding["path"] for finding in report["findings"]]
    assert paths == ["tools/<redacted>"], report["findings"]
    # The finding still says where to look: the parent component that
    # carries no credential survives, so the report stays actionable.
    assert report["findings"][0]["rule"] == "os.system-or-popen"


def test_yaml_explicit_mapping_keys_are_scanned() -> None:
    """YAML's explicit-key form puts `? key` on one line and `: value` on
    the next. Every rule wanted both on one physical line, so this valid
    spelling of the same mapping scanned clean while a loader resolves it
    to the identical credential."""
    from tools.security.scan_secrets import _scan_text

    key = "pass" + "word"
    value = "correct-horse-battery-staple"
    for document in (
        "? " + key + "\n: " + value + "\n",
        "? " + key + '\n: "' + value + '"\n',
        "? " + key + "\n: !!str " + value + "\n",  # composes with R40
    ):
        findings = _scan_text("conf.yaml", document)
        assert len(findings) == 1, (document, findings)

    # An explicit key whose next node is a different mapping entry has no
    # value here to judge, and a placeholder value is still suppressed.
    assert _scan_text("conf.yaml", "? " + key + "\nother: 1\n") == []
    assert _scan_text("conf.yaml", "? " + key + "\n: changeme-please-now\n") == []


def test_folded_yaml_quoted_scalars_are_scanned() -> None:
    """A YAML double-quoted scalar folds across lines: the break becomes a
    space, and a trailing backslash suppresses even that. Line by line the
    key has no closing quote and the continuation has no key, so neither
    half is credential-shaped and no other collector applies."""
    from tools.security.scan_secrets import _scan_text

    key = "pass" + "word"
    escaped = key + ': "correct-horse-battery-\\\n  staple"\n'
    folded = key + ': "correct horse battery\n  staple pass"\n'
    for document in (escaped, folded):
        findings = _scan_text("conf.yaml", document)
        assert len(findings) == 1, (document, findings)

    # A scalar that closes on its own line is inline territory: exactly one
    # finding, not one from each rule.
    inline = key + ': "correct-horse-battery-staple"\n'
    assert len(_scan_text("conf.yaml", inline)) == 1
    # An unterminated scalar is not a value; refusing to guess is the point.
    assert _scan_text("conf.yaml", key + ': "correct-horse-battery-\n') == []


def test_concatenated_compressed_streams_are_counted() -> None:
    """`GzipFile`/`BZ2File` walk concatenated members transparently, which
    bounds nothing: 50k valid EMPTY members fit in a megabyte and advance
    the logical output cap by zero, so the only budget in the loop never
    moved while the ingress allowance permitted millions."""
    import bz2
    import gzip
    from tools.security import scan_secrets as secrets

    for blob in (
        gzip.compress(b"") * (secrets.STREAM_CAP + 1),
        bz2.compress(b"") * (secrets.STREAM_CAP + 1),
    ):
        try:
            secrets._decompress_bounded(blob)
        except ValueError as exc:
            assert "archive-logical-cap" in str(exc)
        else:  # pragma: no cover - the defect
            raise AssertionError("unbounded concatenated stream count")

    # The bound must not cost correctness: real archives still decode
    # byte-identically, and concatenated members still concatenate.
    payload = b"api" + b"_key = correct-horse-battery-staple\n" * 64
    for compressed in (gzip.compress(payload), bz2.compress(payload)):
        assert secrets._decompress_bounded(compressed) == payload
    assert (
        secrets._decompress_bounded(gzip.compress(b"alpha") + gzip.compress(b"beta"))
        == b"alphabeta"
    )
    assert (
        secrets._decompress_bounded(bz2.compress(b"alpha") + bz2.compress(b"beta")) == b"alphabeta"
    )


def test_verifier_watchdog_cannot_be_swallowed() -> None:
    """The SUBJECT of this bound is a verifier, and a verifier that wraps
    its work in `except Exception` caught the watchdog as ordinary control
    flow and returned a normal verdict. The one-shot timer has already
    fired by then, so a probe that resumes hangs with no bound left."""
    import signal as signal_module
    import time
    from tools.security import run_malformed_differential as differential

    if not hasattr(signal_module, "SIGALRM"):
        return  # POSIX rail, as the tool declares
    previous = differential.PYTHON_VERIFY_TIMEOUT
    differential.PYTHON_VERIFY_TIMEOUT = 0.3
    try:

        def greedy() -> list[str]:
            try:
                time.sleep(5.0)
            except Exception:  # noqa: BLE001 - the defect
                return ["swallowed the bound"]
            return ["never reached"]

        try:
            differential._bounded_verify(greedy)
        except BaseException as exc:  # noqa: BLE001 - must escape
            assert type(exc).__name__ == "_VerifyHang", exc
            assert not isinstance(exc, Exception), "a subject can catch Exception"
        else:  # pragma: no cover - the defect
            raise AssertionError("the probe swallowed its own watchdog")
    finally:
        differential.PYTHON_VERIFY_TIMEOUT = previous


def test_compiled_fixture_io_failure_is_a_verdict() -> None:
    """The upstream guard covers BUILDING the fixture; this is the write
    that commits it to disk. An unavailable or full TMPDIR raised here
    escaped run_differential() entirely — no structured failure, and no
    --json-out artifact for the very run that needed one."""
    from unittest import mock
    from tools.security import run_malformed_differential as differential

    with (
        mock.patch.object(
            differential.tempfile,
            "TemporaryDirectory",
            side_effect=OSError("No space left on device"),
        ),
        mock.patch.object(differential, "find_bcir_opt", return_value="/nonexistent/bcir-opt"),
    ):
        result = differential._compiled_mlir("module {}", differential.ROOT)
    assert result["state"] == "FAIL"
    assert result["rejected"] is False
    assert "No space left on device" in result["reason"]


def _staged_repo(tmp: str, pyproject: str, inventory: bytes) -> tuple[Path, Path]:
    """A committed checkout with pyproject.toml and an expected inventory."""
    root = Path(tmp)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    expected = root / "expected.json"
    expected.write_bytes(inventory)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.email=a@b",
            "-c",
            "user.name=t",
            "commit",
            "-qm",
            "base",
        ],
        check=True,
    )
    return root, expected


def test_staged_symlink_inputs_are_refused_not_dereferenced() -> None:
    """An index entry's blob is its TARGET PATH, not metadata. Parsing it
    audits whatever that path names on this host, and a target whose text
    is valid matching metadata passed here while a clean checkout of the
    same commit takes the non-regular-file branch and fails."""
    from tools.security.audit_dependencies import audit

    pyproject = '[project]\nname="x"\nversion="1"\ndependencies = []\n'
    inventory = json.dumps({"runtime": [], "build_system": [], "optional": {}}).encode("utf-8")

    for target, staged_name, field in (
        ("decoy.toml", "pyproject.toml", "staged-pyproject"),
        ("decoy.json", "expected.json", "staged-inventory"),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root, expected = _staged_repo(tmp, pyproject, inventory)
            body = pyproject if staged_name.endswith(".toml") else inventory.decode()
            (root / target).write_text(body, encoding="utf-8")
            staged = root / staged_name
            staged.unlink()
            staged.symlink_to(target)
            subprocess.run(["git", "-C", str(root), "add", staged_name], check=True)
            staged.unlink()  # restore a benign regular file
            staged.write_text(body, encoding="utf-8")
            report = audit(root, expected)
        assert report["state"] == "FAIL", field
        declared = {m["field"]: m["declared"] for m in report["mismatches"]}
        assert declared.get(field) == "symlink", report["mismatches"]


def test_staged_inventory_decodes_strictly() -> None:
    """The worktree read and the staged pyproject read both decode STRICTLY;
    the staged inventory decoded with `replace`, turning an invalid byte
    into U+FFFD. A staged inventory CI refuses to decode could therefore
    match a worktree copy carrying the replacement character and pass —
    the gate disagreeing with itself across two paths."""
    from tools.security.audit_dependencies import audit

    name = "pkg�"
    pyproject = '[project]\nname="x"\nversion="1"\ndependencies = ["' + name + '"]\n'
    good = json.dumps(
        {"runtime": [name], "build_system": [], "optional": {}}, ensure_ascii=False
    ).encode("utf-8")
    bad = good.replace(name.encode("utf-8"), b"pkg\xff")
    assert bad != good
    with tempfile.TemporaryDirectory() as tmp:
        root, expected = _staged_repo(tmp, pyproject, good)
        expected.write_bytes(bad)
        subprocess.run(["git", "-C", str(root), "add", "expected.json"], check=True)
        expected.write_bytes(good)  # worktree: valid, matches declared
        report = audit(root, expected)
    assert report["state"] == "FAIL"
    declared = {m["field"]: m["declared"] for m in report["mismatches"]}
    assert declared.get("staged-inventory") == "not-utf-8", report["mismatches"]


def test_inventory_depth_bomb_is_a_verdict() -> None:
    """Every token can be valid and the payload still bottom out the
    parser: 20k nested arrays are ~40 KiB, well inside the ingress cap, so
    a size bound is no defence. The RecursionError escaped before any
    report existed, taking --json-out with it."""
    from tools.security.audit_dependencies import audit

    pyproject = '[project]\nname="x"\nversion="1"\ndependencies = []\n'
    inventory = json.dumps({"runtime": [], "build_system": [], "optional": {}}).encode("utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        root, expected = _staged_repo(tmp, pyproject, inventory)
        bomb = ("[" * 20000 + "]" * 20000).encode("utf-8")
        assert len(bomb) < (1 << 20), "the size cap must not be what catches this"
        expected.write_bytes(bomb)
        report = audit(root, expected)  # a verdict, never a traceback
    assert report["state"] == "FAIL"
    assert isinstance(json.dumps(report), str)  # the --json-out artifact exists


def test_packaged_library_data_is_registered_for_shipping() -> None:
    """`bcir/kbcir/tables/*.json` is LIBRARY data: tile_prior, bayescal and
    microbench read it to apply a measured profile, so a wheel without it
    raises `cannot read calibrated profile` from close_loop() itself, not
    only from a test. The packaged runner had classified the whole
    test_calibrator module repo-only for it, hiding six runnable tests."""
    import tomllib
    from bcir.tests.run_all import _REPO_ONLY_MODULES

    root = Path(__file__).resolve().parents[2]
    table = root / "bcir" / "kbcir" / "tables" / "x86_64_reference.json"
    if not table.exists():  # installed tree: nothing to check
        return
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = config["tool"]["setuptools"]["package-data"]
    assert "tables/*.json" in package_data.get("bcir.kbcir", []), package_data
    # And the module is no longer excluded wholesale from the packaged run.
    assert "bcir.tests.test_calibrator" not in _REPO_ONLY_MODULES


def test_reviewer_findings_are_redacted() -> None:
    """A reviewer QUOTES the code it reviews, so its findings are the one
    report field guaranteed to carry whatever secret it just discovered —
    and this rail copied them verbatim into `--json-out`."""
    from tools.security.independent_review import run_reviewer

    value = "correct-horse-battery-staple"
    finding = "hardcoded " + "pass" + "word: " + value
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "reviewer.py"
        script.write_text(
            "import json\n"
            "print(json.dumps({'passed': False,\n"
            "                  'security_concerns': [" + repr(finding) + "],\n"
            "                  'logic_errors': [],\n"
            "                  'summary': " + repr(finding) + "}))\n",
            encoding="utf-8",
        )
        report = run_reviewer([sys.executable, str(script)], Path(tmp))
    serialized = json.dumps(report)
    assert report["state"] == "FAIL"
    assert value not in serialized, serialized
    # The reviewer's prose SURVIVES around the redaction: the field is still
    # a usable finding, and `passed` is still a boolean.
    assert "hardcoded" in serialized
    assert report["review"]["passed"] is False


def test_expected_inventory_rejects_duplicate_keys() -> None:
    """`json.loads` keeps the LAST value for a repeated key, so an inventory
    declaring `"runtime": ["hidden-package==1"]` and later `"runtime": []`
    parses clean and audits clean while saying two different things."""
    from tools.security.audit_dependencies import audit

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        (root / "pyproject.toml").write_text(
            '[project]\nname="x"\nversion="1"\ndependencies = []\n', encoding="utf-8"
        )
        expected = root / "expected.json"
        expected.write_text(
            '{"runtime": ["hidden-package==1"], "build_system": [], "optional": {}, "runtime": []}',
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "user.email=a@b",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "base",
            ],
            check=True,
        )
        report = audit(root, expected)
    assert report["state"] == "FAIL", report
    # An unambiguous inventory of the same shape still passes: the refusal
    # is of the CONTRADICTION, not of the document.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        (root / "pyproject.toml").write_text(
            '[project]\nname="x"\nversion="1"\ndependencies = []\n', encoding="utf-8"
        )
        expected = root / "expected.json"
        expected.write_text(
            json.dumps({"runtime": [], "build_system": [], "optional": {}}), encoding="utf-8"
        )
        subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "user.email=a@b",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "base",
            ],
            check=True,
        )
        assert audit(root, expected)["state"] == "PASS"


def test_require_compiled_demands_the_rail_actually_ran() -> None:
    """`--require-compiled` is a claim that the compiled rail RAN, not that
    it was discoverable at startup. Only `FAIL` became a disagreement, so a
    witness that never executed left the run green while proving nothing."""
    from unittest import mock
    from tools.security import run_malformed_differential as differential

    unavailable = {"state": "UNAVAILABLE/SKIPPED", "reason": "bcir-opt not found"}
    with (
        mock.patch.object(differential, "find_bcir_opt", return_value="/nonexistent/bcir-opt"),
        mock.patch.object(differential, "_compiled_mlir", return_value=unavailable),
    ):
        strict = differential.run_differential(differential.ROOT, require_compiled=True)
        lax = differential.run_differential(differential.ROOT, require_compiled=False)
    assert strict["state"] == "FAIL", strict
    assert any("required rail did not run" in d for d in strict["disagreements"])
    # Without the flag an unavailable compiled rail is still a legitimate skip.
    assert lax["state"] == "PASS", lax

    # And discovery is resolved ONCE: a binary that vanishes after the
    # preflight must not silently downgrade every remaining case.
    calls = {"n": 0}

    def vanishing(_root: Path) -> str | None:
        calls["n"] += 1
        return "/nonexistent/bcir-opt" if calls["n"] == 1 else None

    with mock.patch.object(differential, "find_bcir_opt", side_effect=vanishing):
        report = differential.run_differential(differential.ROOT, require_compiled=True)
    assert calls["n"] == 1, "the executable is resolved once per campaign"
    assert report["state"] == "FAIL", report


def test_packaged_asn1_modules_are_read_from_the_package() -> None:
    """`bcir/asn1/*.asn1` is shipped SOURCE the front end compiles. Opening
    it through a working-directory-relative path worked only when a test
    happened to run from the repository root, and failed inside the very
    wheel that ships the file — so the packaged runner had excluded the
    whole module for it."""
    from bcir.asn1 import ARTIFACT_BUNDLE_MODULE, STREAMPACK_MODULE, module_source
    from bcir.asn1.ecn_plan import FRAME_HEADER, frame_header_codec
    from bcir.tests.run_all import _REPO_ONLY_MODULES

    for name in (STREAMPACK_MODULE, ARTIFACT_BUNDLE_MODULE, FRAME_HEADER[0]):
        text = module_source(name)
        assert text.strip(), name
    # The frame header's codec is made of that text: the ECN reader has no second way to a module.
    assert frame_header_codec().encode(
        {"payloadOctets": 40, "version": 5, "urgent": True}
    ) == bytes.fromhex("aa00")
    # No module reads a packaged resource through the working directory.
    # Checked over the SYNTAX, not the text: a docstring explaining the
    # defect is not the defect, and a textual scan flags its own prose.
    import ast

    root = Path(__file__).resolve().parents[2]
    if (root / "bcir").is_dir():
        prefix = "bcir" + "/"
        offenders = []
        for path in sorted((root / "bcir").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "open"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value.startswith(prefix)
                ):
                    offenders.append(f"{path}:{node.lineno}")
        assert not offenders, offenders
    assert "bcir.tests.test_asn1_constraints" not in _REPO_ONLY_MODULES


# --- the advisory rail -----------------------------------------------------------------
# Every test here fakes the FULL spawn path (L19): `which` for discovery and the bounded
# runner for the engine, or a stub engine on PATH where the spawn itself is the subject;
# a host's real pip-audit (or a PIP_AUDIT it exports) never decides a unit verdict.

_DEP = "definitely-not-a-bcir-dep"


def _advisory_project(root: Path, dependency: str = _DEP + "==1.0") -> Path:
    """A project whose asserted inventory holds one runtime dependency, so the
    advisory rail has a non-empty install set to run over."""
    (root / "pyproject.toml").write_text(
        '[project]\nname="x"\nversion="1"\ndependencies = ["' + dependency + '"]\n',
        encoding="utf-8",
    )
    expected = root / "expected.json"
    expected.write_text(
        json.dumps({"runtime": [dependency], "build_system": [], "optional": {}}), encoding="utf-8"
    )
    return expected


def _engine_report(*dependencies: dict) -> bytes:
    """pip-audit's `--format json` shape."""
    return json.dumps({"dependencies": list(dependencies), "fixes": []}).encode("utf-8")


def _engine_outcome(stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0) -> dict:
    return {
        "launched": True,
        "timed_out": False,
        "overflow": False,
        "pipes_held": False,
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "error": "",
    }


def _clean_outcome(name: str = _DEP, version: str = "1.0") -> dict:
    return _engine_outcome(
        _engine_report({"name": name, "version": version, "vulns": []}),
        b"No known vulnerabilities found\n",
    )


def _audit_with_engine(
    resolved: dict,
    floor: dict | None = None,
    *,
    require: bool = False,
    dependency: str = _DEP + "==1.0",
) -> dict:
    """The audit of a one-dependency project against faked engine outcomes,
    one per run (the floor run is told apart by its `--no-deps`)."""
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    floor = _clean_outcome() if floor is None else floor

    def engine(cmd, **kwargs):
        return floor if "--no-deps" in cmd else resolved

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        expected = _advisory_project(root, dependency)
        with (
            patch.dict(os.environ, {"PIP_AUDIT": ""}),
            patch.object(deps.shutil, "which", return_value="/usr/bin/pip-audit"),
            patch.object(deps, "run_bounded", side_effect=engine),
        ):
            return audit_deps(root, expected, require_advisory=require)


def test_require_advisory_fails_when_the_engine_is_absent() -> None:
    """A `--require-X` flag promises the rail RAN. The job that installs
    pip-audit passes it, so there an absent engine is a FAIL that names what
    was missing; everywhere else the inventory verdict stands and the
    advisory is recorded as skipped, never silently (L2, L10)."""
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    with (
        patch.dict(os.environ, {"PIP_AUDIT": ""}),
        patch.object(deps.shutil, "which", return_value=None),
    ):
        opportunistic = audit_deps(_ROOT)
        required = audit_deps(_ROOT, require_advisory=True)
        exit_code = deps.main(["--require-advisory"])
    assert opportunistic["state"] == "PASS"
    assert opportunistic["advisory"]["state"] == "UNAVAILABLE/SKIPPED"
    assert required["inventory_asserted"] is True  # the inventory half ran first
    assert required["mismatches"] == []
    assert required["state"] == "FAIL"
    assert required["advisory"]["state"] == "FAIL"
    assert "pip-audit" in required["advisory"]["error"]
    assert "PIP_AUDIT" in required["advisory"]["error"]
    assert exit_code == 1


def test_advisory_requirements_are_handed_to_the_engine_as_files() -> None:
    """The rail handed pip-audit `--requirement -`, which the engine refuses
    ("invalid requirements input: -"): the advisory had never run, and the
    first host with an engine would have failed the audit on its own
    argument. Each run now gets a requirements FILE in a private temporary
    directory, gone on every exit path (a declaration can carry a
    credential); the resolved run gets the declaration, the floor run its
    exact lower-bound pins with no resolver; both ask for the engine's JSON
    report, strictly (L2, L7)."""
    import stat as stat_module
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    seen: list = []

    def engine(cmd, **kwargs):
        path = Path(cmd[cmd.index("--requirement") + 1])
        seen.append(
            {
                "cmd": list(cmd),
                "stdin": kwargs.get("stdin_data"),
                "path": path,
                "text": path.read_text(encoding="utf-8"),
                "dir_mode": stat_module.S_IMODE(path.parent.stat().st_mode),
            }
        )
        return _clean_outcome()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        expected = _advisory_project(root, _DEP + ">=1.0")
        with (
            patch.dict(os.environ, {"PIP_AUDIT": ""}),
            patch.object(deps.shutil, "which", return_value="/usr/bin/pip-audit"),
            patch.object(deps, "run_bounded", side_effect=engine),
        ):
            report = audit_deps(root, expected, require_advisory=True)
    assert report["state"] == "PASS"
    advisory = report["advisory"]
    assert advisory["state"] == "PASS"
    assert advisory["audited"] == 2
    assert advisory["covered"] == [_DEP] and advisory["uncovered"] == []
    assert [run["state"] for run in advisory["runs"].values()] == ["PASS", "PASS"]
    resolved, floor = seen
    assert resolved["text"] == _DEP + ">=1.0\n"  # the declaration as written
    assert floor["text"] == _DEP + "==1.0\n"  # pinned at its lower bound
    assert "--no-deps" not in resolved["cmd"]
    assert "--no-deps" in floor["cmd"] and "--disable-pip" in floor["cmd"]
    for call in seen:
        assert call["cmd"][0] == "/usr/bin/pip-audit"
        assert "-" not in call["cmd"]
        assert call["stdin"] is None
        for flag in ("--format", "json", "--strict", "--progress-spinner", "off"):
            assert flag in call["cmd"], flag
        assert not call["path"].exists(), "the requirements file outlived the audit"
        if os.name != "nt":
            assert call["dir_mode"] == 0o700, "the requirements file was not private"


def test_unwritable_requirements_are_a_verdict() -> None:
    """The requirements file is the rail's own resource: a temporary directory
    that cannot be created or a file that cannot be written (a full or
    read-only TMPDIR on the runner) is that run's fail-closed verdict, never
    a traceback out of the required audit (L1)."""
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        expected = _advisory_project(root)
        with (
            patch.dict(os.environ, {"PIP_AUDIT": ""}),
            patch.object(deps.shutil, "which", return_value="/usr/bin/pip-audit"),
            patch.object(deps, "run_bounded", side_effect=AssertionError("must not spawn")),
        ):
            with patch.object(
                deps.tempfile, "NamedTemporaryFile", side_effect=OSError("No space left on device")
            ):
                unwritable = audit_deps(root, expected, require_advisory=True)
            with patch.object(
                deps.tempfile, "mkdtemp", side_effect=OSError("Read-only file system")
            ):
                uncreatable = audit_deps(root, expected, require_advisory=True)
    for report, needle in ((unwritable, "could not write"), (uncreatable, "could not create")):
        assert report["state"] == "FAIL"
        assert report["advisory"]["state"] == "FAIL"
        for run in report["advisory"]["runs"].values():
            assert run["state"] == "FAIL" and run["audited"] == 0
            assert needle in run["error"]
        assert "VACUOUS" in report["advisory"]["error"]


def test_floor_pins_refuse_what_they_cannot_attribute() -> None:
    """The floor grammar is declared in the tool, exactly: the inventory's two
    shapes pin; a URL, a marker, a wildcard, a compound or an
    arbitrary-equality specifier is refused and reported, never approximated
    into a pin the declaration did not make (L4, L18)."""
    from tools.security.audit_dependencies import canonical_name, floor_pins

    pins, names, refused = floor_pins(
        [
            "setuptools>=83.0.0",
            "ruff>=0.6",
            "pre-commit>=3.5",
            "torch==2.13.0",
            "safetensors[numpy]==0.8.0",
            "numpy==2.2.6",
            "Typing_Extensions >= 4.16.0",
        ]
    )
    assert pins == [
        "setuptools==83.0.0",
        "ruff==0.6",
        "pre-commit==3.5",
        "torch==2.13.0",
        "safetensors[numpy]==0.8.0",
        "numpy==2.2.6",
        "Typing_Extensions==4.16.0",
    ]
    assert names == [
        "setuptools",
        "ruff",
        "pre-commit",
        "torch",
        "safetensors",
        "numpy",
        "typing-extensions",
    ]
    assert refused == []
    outside = [
        "private @ https://example.com/pkg.whl",
        'pkg>=1; python_version > "3.8"',
        "pkg==1.*",
        "pkg>=1,<2",
        "pkg===1",
        "pkg~=1.0",
        "pkg",
        "pkg>1",
    ]
    assert floor_pins(outside) == ([], [], outside)
    assert canonical_name("Pre_Commit.Hooks") == "pre-commit-hooks"


def test_advisory_findings_are_structured_and_fail_the_audit() -> None:
    """An engine that ran and found something gates, opportunistic or
    required (L9): the finding is the ID, its aliases and the fix versions,
    copied from the engine's own report and tagged with the run that made it
    -- never its prose, and never the columns rendering the old rail could
    only tail."""
    stdout = _engine_report(
        {
            "name": _DEP,
            "version": "1.0",
            "vulns": [
                {
                    "id": "GHSA-xxxx-xxxx-xxxx",
                    "fix_versions": ["1.1"],
                    "aliases": ["CVE-2026-00001"],
                    "description": "prose the report must not copy",
                }
            ],
        }
    )
    outcome = _engine_outcome(stdout, b"Found 1 known vulnerability in 1 package\n", returncode=1)
    for require in (False, True):
        report = _audit_with_engine(outcome, require=require)
        assert report["state"] == "FAIL", require
        advisory = report["advisory"]
        assert advisory["state"] == "FAIL"
        assert advisory["audited"] == 2 and advisory["uncovered"] == []
        assert advisory["runs"]["resolved"]["state"] == "FAIL"
        assert advisory["runs"]["floor"]["state"] == "PASS"
        assert advisory["vulnerable"] == [
            {
                "run": "resolved",
                "name": _DEP,
                "version": "1.0",
                "vulns": [
                    {
                        "id": "GHSA-xxxx-xxxx-xxxx",
                        "aliases": ["CVE-2026-00001"],
                        "fix_versions": ["1.1"],
                    }
                ],
            }
        ]
        assert "prose the report" not in json.dumps(report)
        assert "1 known vulnerability" in advisory["runs"]["resolved"]["stderr_tail"]
        assert "1 known vulnerability" in advisory["error"]
    # The same finding from the floor run is the same verdict, tagged floor.
    report = _audit_with_engine(_clean_outcome(), outcome)
    assert report["state"] == "FAIL"
    assert report["advisory"]["vulnerable"][0]["run"] == "floor"


def test_advisory_over_zero_dependencies_is_vacuous() -> None:
    """Both runs exited 0 and said "No known vulnerabilities found" over
    NOTHING: the install set was asserted non-empty and the engine collected
    no dependency from it. Green over zero executions is the L2 shape
    exactly, and it is a FAIL in either mode."""
    empty = _engine_outcome(_engine_report(), b"No known vulnerabilities found\n")
    for require in (False, True):
        report = _audit_with_engine(empty, empty, require=require)
        assert report["state"] == "FAIL", require
        advisory = report["advisory"]
        assert advisory["state"] == "FAIL"
        assert advisory["audited"] == 0
        assert advisory["uncovered"] == [_DEP]
        assert "VACUOUS" in advisory["error"]


def test_advisory_coverage_is_reconciled_against_the_declaration() -> None:
    """What the engine audited is checked against what was declared (L15).
    pip-audit's resolver run drops its scratch venv's own setuptools from the
    report, so a build-system floor audited by that run alone is audited by
    nothing and exits 0; the floor run covers it by name. A declared name
    neither run reports is uncovered, and uncovered is a FAIL that says
    which name."""
    # Resolved run audits nothing (setuptools' shape); the floor run covers it.
    report = _audit_with_engine(
        _engine_outcome(_engine_report(), b"No known vulnerabilities found\n"),
        _clean_outcome("setuptools", "83.0.0"),
        dependency="setuptools>=83.0.0",
    )
    assert report["state"] == "PASS"
    assert report["advisory"]["covered"] == ["setuptools"]
    assert report["advisory"]["runs"]["resolved"]["audited"] == 0
    assert report["advisory"]["runs"]["floor"]["audited"] == 1
    # Both runs audited SOMETHING, but not the declared name: uncovered.
    other = _clean_outcome("something-else", "2.0")
    report = _audit_with_engine(other, other)
    assert report["state"] == "FAIL"
    assert report["advisory"]["audited"] == 2
    assert report["advisory"]["uncovered"] == [_DEP]
    assert "never audited: " + _DEP in report["advisory"]["error"]
    assert "VACUOUS" not in report["advisory"]["error"]


def test_advisory_skipped_dependency_is_a_finding() -> None:
    """`--strict` makes the engine fail when it cannot collect a dependency,
    and the parser refuses the same thing independently: a `skip_reason`
    entry is a dependency the audit did not cover, which is coverage lost,
    not a quieter kind of pass (L15)."""
    stdout = _engine_report(
        {"name": _DEP, "version": "1.0", "vulns": []},
        {"name": "private-index-only", "skip_reason": "could not resolve"},
    )
    report = _audit_with_engine(_engine_outcome(stdout))
    assert report["state"] == "FAIL"
    advisory = report["advisory"]
    assert advisory["state"] == "FAIL"
    assert advisory["runs"]["resolved"]["state"] == "FAIL"
    assert advisory["skipped"] == [
        {"run": "resolved", "name": "private-index-only", "reason": "could not resolve"},
    ]
    assert "could not audit" in advisory["error"]


def test_unusable_advisory_output_is_a_verdict() -> None:
    """The engine's report is INPUT: not JSON, JSON that is not the report,
    a duplicate key saying two things, a mis-typed field, or a depth that
    bottoms out the parser under the byte cap -- each is the run's
    fail-closed state with the tail retained for the reader, never a
    traceback (L1, L4)."""
    shapes = {
        "columns": b"Name Version ID Fix Versions\n---- ------- -- ------------\n",
        "not the report": b'{"fixes": []}',
        "wrong shape": b'{"dependencies": "' + _DEP.encode() + b'==1.0"}',
        "duplicate key": (
            b'{"dependencies": [], "dependencies": [{"name": "x", "version": "1", "vulns": []}]}'
        ),
        "entry shape": b'{"dependencies": [{"name": 7}]}',
        "vuln shape": (
            b'{"dependencies": [{"name": "x", "version": "1", "vulns": [{"fix_versions": []}]}]}'
        ),
        "not utf-8": b'{"dependencies": [{"name": "\xff", "version": "1", "vulns": []}]}',
        "depth bomb": b"[" * 20000 + b"]" * 20000,
    }
    for label, stdout in shapes.items():
        report = _audit_with_engine(_engine_outcome(stdout))
        assert report["state"] == "FAIL", label
        run = report["advisory"]["runs"]["resolved"]
        assert run["state"] == "FAIL", label
        assert "unusable" in run["error"], label
        assert "stdout_tail" in run, label
        assert "resolved run: unusable" in report["advisory"]["error"], label


def test_configured_advisory_engine_is_honored() -> None:
    """`PIP_AUDIT` names the engine the way `CLANG` and `BCIR_OPT` name
    theirs: a path or a command NAME, resolved through the same lookup the
    default takes -- and a configured engine that does not resolve is
    reported, never silently replaced by whatever PATH holds (L13)."""
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    calls: list = []
    table = {
        "pip-audit": "/usr/bin/pip-audit",
        "my-audit": "/opt/bin/my-audit",
        "/opt/bin/my-audit": "/opt/bin/my-audit",
    }

    def which(name):
        calls.append(name)
        return table.get(name)

    with patch.object(deps.shutil, "which", side_effect=which):
        with patch.dict(os.environ, {"PIP_AUDIT": ""}):
            assert deps.advisory_engine() == "/usr/bin/pip-audit"
        with patch.dict(os.environ, {"PIP_AUDIT": "my-audit"}):
            assert deps.advisory_engine() == "/opt/bin/my-audit"
        with patch.dict(os.environ, {"PIP_AUDIT": "/opt/bin/my-audit"}):
            assert deps.advisory_engine() == "/opt/bin/my-audit"
        with patch.dict(os.environ, {"PIP_AUDIT": "/nowhere/pip-audit"}):
            assert deps.advisory_engine() is None
            report = audit_deps(_ROOT, require_advisory=True)
    assert calls.count("pip-audit") == 1, "the default is consulted only when nothing is configured"
    assert report["state"] == "FAIL"
    assert "/nowhere/pip-audit" in report["advisory"]["error"]


def test_ci_owns_the_advisory_rail() -> None:
    """A skipped rail needs an owner (L10): exactly one job installs the
    advisory engine, pinned to one exact version, and that job passes
    `--require-advisory`; every other job that runs the audit asserts the
    inventory only, so the engine's absence fails precisely where it is
    unexpected and nowhere else."""
    import re

    workflow = (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    jobs = re.split(r"\n  (?=[a-z][a-z0-9-]*:\n)", workflow)
    owners = [job for job in jobs if "--require-advisory" in job]
    assert len(owners) == 1, "exactly one job owns the advisory rail"
    owner = owners[0]
    assert owner.startswith("security-assurance:")
    assert "audit_dependencies.py --require-advisory" in owner
    pins = re.findall(r"pip-audit==(\d+\.\d+\.\d+)\b", owner)
    assert len(pins) == 1, "the owner installs the engine pinned to one exact version"
    # Two jobs may install the engine, and each must be a job that REQUIRES it: the
    # inventory owner (--require-advisory) and the installed-environment audit
    # (--installed, where the engine is always required). Any other install is an
    # engine nobody's verdict depends on.
    installers = [job for job in jobs if "pip-audit==" in job]
    requirers = [
        job
        for job in jobs
        if "--require-advisory" in job or "audit_dependencies.py --installed" in job
    ]
    assert installers == requirers, "every job that installs the engine requires it, and only those"
    assert len({re.findall(r"pip-audit==(\d+\.\d+\.\d+)", job)[0] for job in installers}) == 1, (
        "one pinned engine version across the jobs that install it"
    )
    audits = [job for job in jobs if "audit_dependencies.py" in job]
    assert len(audits) >= 3, "the inventory half still runs outside the owner"


def test_ci_owns_the_installed_audit() -> None:
    """The hosted model jobs install torch's CPU wheels from an index that is not
    PyPI, so that closure exists only where it is installed. Those jobs -- and
    only those -- install the engine into a scratch venv of their own, hand it
    to the rail as PIP_AUDIT, and audit the interpreter with --installed,
    naming the three distributions the audit must find there (L10, L13)."""
    import re

    workflow = (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    jobs = re.split(r"\n  (?=[a-z][a-z0-9-]*:\n)", workflow)
    owners = [job for job in jobs if "audit_dependencies.py --installed" in job]
    assert len(owners) == 1, "exactly one job runs the installed-environment audit"
    owner = owners[0]
    assert owner.startswith("hosted-model:")
    assert "pip-audit==2.10.1" in owner, "the engine is pinned where it is installed"
    assert "venv.EnvBuilder(with_pip=True).create(root)" in owner, (
        "the engine gets its own environment"
    )
    assert 'env.write("PIP_AUDIT="' in owner, "the engine is handed to the rail through PIP_AUDIT"
    for name in ("torch", "safetensors", "numpy"):
        assert f"--expect {name}" in owner, (
            f"the audit must find {name} in the environment it claims to audit"
        )
    assert "pip==" in owner, "pip is pinned as part of the audited environment"
    # torch's CPU wheel depends on setuptools and the PyTorch index resolves that to a
    # release with open advisories (78.1.0 on the audit's first run): the pin is ours,
    # installed from PyPI before torch so that index never gets to choose it.
    assert "setuptools==" in owner, "setuptools is pinned as part of the audited environment"
    assert owner.index("setuptools==") < owner.index("torch==2."), (
        "setuptools is pinned before torch is installed"
    )
    # torch's `filelock` is unbounded as well, and the audit has found open advisories on both
    # the PyTorch index's choice (3.32.3, 2026-10-23) and a stale pin of ours (4.2.4, 2026-12-05).
    assert "filelock==" in owner, "filelock is pinned as part of the audited environment"
    assert owner.index("filelock==") < owner.index("torch==2."), (
        "filelock is pinned before torch is installed"
    )
    # the audit runs AFTER the environment is installed and BEFORE the gates use it
    install = owner.index("Install pinned hosted-model CPU environment")
    audit = owner.index("audit_dependencies.py --installed")
    gate = owner.index("Hosted model configuration, checkpoint")
    assert install < audit < gate


# --- the installed-environment audit (--installed) ---------------------------------------
# The enumeration of the interpreter is a seam (`_installed_distributions`) the witnesses
# replace, and the engine is the bounded runner faked as above: nothing here reads the host.


def _installed_engine(seen: dict, vulns: dict | None = None):
    """A faked engine for --installed runs: audits exactly the pins it is handed and
    reports the findings `vulns` names (keyed by lower-cased name)."""

    def engine(cmd, **kwargs):
        path = Path(cmd[cmd.index("--requirement") + 1])
        text = path.read_text(encoding="utf-8")
        seen.update({"cmd": list(cmd), "text": text})
        entries = []
        for line in text.splitlines():
            name, _, version = line.partition("==")
            entries.append(
                {"name": name, "version": version, "vulns": (vulns or {}).get(name.lower(), [])}
            )
        found = any(e["vulns"] for e in entries)
        return _engine_outcome(_engine_report(*entries), b"", 1 if found else 0)

    return engine


def _audit_installed(distributions, expect, *, engine=None, which="/usr/bin/pip-audit"):
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    seen: dict = {}
    engine = engine or _installed_engine(seen)
    with (
        patch.dict(os.environ, {"PIP_AUDIT": ""}),
        patch.object(deps, "_installed_distributions", return_value=distributions),
        patch.object(deps.shutil, "which", return_value=which),
        patch.object(deps, "run_bounded", side_effect=engine),
    ):
        return deps.audit_installed(_ROOT, expect), seen


_MODEL_LAB = [
    ("torch", "2.13.0+cpu"),
    ("NumPy", "2.2.6"),
    ("safetensors", "0.8.0"),
    ("bcir", "0.2.0"),
    ("pip", "26.2.1"),
]


def test_installed_mode_audits_the_interpreter_by_exact_public_pin() -> None:
    """What is installed is audited as it is: every distribution the interpreter
    sees, canonical name, pinned at its PUBLIC version (`2.13.0+cpu` is a build of
    the 2.13.0 release, and the advisory database is keyed by release), with no
    resolver and no scratch environment; the repository's own distribution is
    excluded (an unrelated project may own that name on PyPI) and reported."""
    report, seen = _audit_installed(_MODEL_LAB, ["torch", "SafeTensors", "numpy"])
    assert report["state"] == "PASS"
    assert report["mode"] == "installed"
    assert report["installed"] == 4
    assert report["excluded"] == ["bcir==0.2.0"]
    assert report["expected"] == ["numpy", "safetensors", "torch"]
    assert report["missing_expected"] == []
    assert seen["text"].splitlines() == [
        "NumPy==2.2.6",
        "pip==26.2.1",
        "safetensors==0.8.0",
        "torch==2.13.0",
    ]
    assert "--no-deps" in seen["cmd"] and "--disable-pip" in seen["cmd"]
    advisory = report["advisory"]
    assert advisory["state"] == "PASS"
    assert advisory["covered"] == ["numpy", "pip", "safetensors", "torch"]
    assert advisory["uncovered"] == []
    assert advisory["runs"]["installed"]["audited"] == 4


def test_installed_mode_refuses_an_environment_missing_what_it_claims() -> None:
    """A job that claims to audit the model-lab closure but runs in an interpreter
    without torch has audited some other environment: the missing expectation is
    a FAIL that names it, and the engine still ran over what was there (L2)."""
    without_torch = [item for item in _MODEL_LAB if item[0] != "torch"]
    report, seen = _audit_installed(without_torch, ["torch", "numpy"])
    assert report["state"] == "FAIL"
    assert report["missing_expected"] == ["torch"]
    assert "not installed: torch" in report["advisory"]["error"]
    assert report["advisory"]["runs"]["installed"]["audited"] == 3
    assert "torch==" not in seen["text"]


def test_installed_mode_requires_an_engine() -> None:
    """An environment audit with no engine is nothing: absent engine, FAIL, with
    no flag to opt out of it (L2, L10)."""
    report, _ = _audit_installed(_MODEL_LAB, ["torch"], which=None)
    assert report["state"] == "FAIL"
    assert report["installed"] == 4
    assert "pip-audit" in report["advisory"]["error"]
    assert "PIP_AUDIT" in report["advisory"]["error"]


def test_installed_mode_reconciles_coverage_and_findings() -> None:
    """Every installed distribution must come back audited (L15), and a finding
    on any of them fails the audit, tagged with the run that made it."""
    seen: dict = {}

    def dropping_numpy(cmd, **kwargs):
        outcome = _installed_engine(seen)(cmd, **kwargs)
        report = json.loads(outcome["stdout"])
        report["dependencies"] = [d for d in report["dependencies"] if d["name"] != "NumPy"]
        outcome["stdout"] = json.dumps(report).encode("utf-8")
        return outcome

    report, _ = _audit_installed(_MODEL_LAB, ["torch"], engine=dropping_numpy)
    assert report["state"] == "FAIL"
    assert report["advisory"]["uncovered"] == ["numpy"]
    assert "never audited: numpy" in report["advisory"]["error"]

    finding = {"torch": [{"id": "GHSA-test-torch", "fix_versions": ["2.14.0"], "aliases": []}]}
    report, _ = _audit_installed(_MODEL_LAB, ["torch"], engine=_installed_engine({}, finding))
    assert report["state"] == "FAIL"
    assert report["advisory"]["vulnerable"] == [
        {
            "run": "installed",
            "name": "torch",
            "version": "2.13.0",
            "vulns": [{"id": "GHSA-test-torch", "aliases": [], "fix_versions": ["2.14.0"]}],
        }
    ]


def test_console_line_names_the_vulnerable_distributions() -> None:
    """A job log is the only egress the hosted jobs have, and "4 known
    vulnerability(ies) in 1 package(s)" does not say what to bump: the console
    line names each vulnerable distribution with its advisory ids and fix
    versions, ids de-duplicated (the engine reports one advisory under several
    records), bounded to a few distributions (L7)."""
    import contextlib
    import io
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    finding = {
        "torch": [
            {"id": "PYSEC-2099-1", "fix_versions": ["2.14.0"], "aliases": ["CVE-2099-1"]},
            {"id": "PYSEC-2099-1", "fix_versions": ["2.14.0"], "aliases": []},
            {"id": "GHSA-nofx-xxxx-xxxx", "fix_versions": [], "aliases": []},
        ]
    }
    with (
        patch.dict(os.environ, {"PIP_AUDIT": ""}),
        patch.object(deps, "_installed_distributions", return_value=_MODEL_LAB),
        patch.object(deps.shutil, "which", return_value="/usr/bin/pip-audit"),
        patch.object(deps, "run_bounded", side_effect=_installed_engine({}, finding)),
        contextlib.redirect_stdout(io.StringIO()) as out,
    ):
        exit_code = deps.main(["--installed", "--expect", "torch"])
    line = out.getvalue().strip()
    assert exit_code == 1
    assert line.startswith("audit_dependencies: FAIL mode=installed ")
    assert "vulnerable=torch==2.13.0[PYSEC-2099-1 fix 2.14.0; GHSA-nofx-xxxx-xxxx no fix]" in line
    assert line.count("PYSEC-2099-1") == 1
    # bounded: many vulnerable distributions collapse to a count
    many = [
        {
            "name": f"pkg{i}",
            "version": "1.0",
            "vulns": [{"id": f"PYSEC-{i}", "fix_versions": [], "aliases": []}],
        }
        for i in range(11)
    ]
    summary = deps._findings_summary(many)
    assert summary.count("[") == deps._SUMMARY_LIMIT and summary.endswith(", +3 more")


def test_installed_mode_enumeration_failure_is_a_verdict() -> None:
    """Broken distribution metadata makes importlib.metadata raise; in a required
    job that is a structured FAIL with the reason, never a traceback (L1)."""
    from unittest.mock import patch
    from tools.security import audit_dependencies as deps

    with (
        patch.dict(os.environ, {"PIP_AUDIT": ""}),
        patch.object(deps, "_installed_distributions", side_effect=RuntimeError("bad METADATA")),
        patch.object(deps.shutil, "which", return_value="/usr/bin/pip-audit"),
    ):
        report = deps.audit_installed(_ROOT, ["torch"])
        exit_code = deps.main(["--installed", "--expect", "torch"])
    assert report["state"] == "FAIL"
    assert "could not enumerate" in report["error"]
    assert report["advisory"]["state"] == "UNAVAILABLE/SKIPPED"
    assert exit_code == 1
