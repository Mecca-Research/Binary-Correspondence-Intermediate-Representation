"""Plan, install and verify BCIR Unicode data without cloning the warehouse."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "Mecca-Research/Modular-AI"
REVISION = (HERE / "warehouse.rev").read_text().strip()
LOCK = json.loads((HERE / "release.json").read_bytes())
PARTS = sorted(p.stem for p in (HERE / "pins").glob("*.json"))
DEPS = {"core": "aliases", "scripts": "aliases", "proplist": "aliases", "case": "characters"}
MODES = {
    "runtime": ["catalog"],
    "compact": ["catalog", "model"],
    "pretrained": ["catalog", "model", "comparisons", *PARTS],
    "custom": PARTS,
    "sources": PARTS,
}
RECEIPT = "installation.json"


class Unavailable(Exception):
    """Transport unavailable. Corrupt or incompatible data never takes this path."""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def retrieve(revision, name, limit):
    url = f"https://raw.githubusercontent.com/{REPO}/{revision}/warehouse/v1/{name}"
    try:
        with urllib.request.urlopen(url, timeout=45) as response:
            if response.url != url or response.status != 200:
                raise ValueError(f"unexpected response for {name}")
            data = response.read(limit + 1)
    except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
        raise Unavailable(f"{name}: {exc}") from exc
    if len(data) > limit:
        raise ValueError(f"{name} over budget")
    return data


def check_index(index):
    # New compatible fits may be selected explicitly. Only a reviewed BCIR
    # update can change the pinned catalog, normalization or source inputs.
    if not isinstance(index, dict) or index.keys() != LOCK.keys():
        raise ValueError("invalid warehouse index")
    packs = index["packs"]
    if not isinstance(packs, dict) or packs.keys() != LOCK["packs"].keys():
        raise ValueError("invalid pack inventory")
    for key in LOCK.keys() - {"packs"}:
        if index[key] != LOCK[key]:
            raise ValueError(f"incompatible {key}")
    for name, item in packs.items():
        pinned = LOCK["packs"][name]
        if name not in ("model", "comparisons") and item != pinned:
            raise ValueError(f"{name} drift")
        if (
            not isinstance(item, dict)
            or item.keys() != pinned.keys()
            or item["files"] != pinned["files"]
            or any(
                type(item[k]) is not int or not 0 < item[k] <= 64 * 1024 * 1024
                for k in ("download", "installed")
            )
            or not isinstance(item["sha256"], str)
            or not re.fullmatch("[a-f0-9]{64}", item["sha256"])
        ):
            raise ValueError("invalid pack metadata")
    return index


def profiles():
    """Return the admitted cumulative profiles without opening a data source."""
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    from bcir.hosted.training.unicode_profiles import REPERTOIRES

    return {spec.profile: spec.count for spec in REPERTOIRES}


def plan(mode="compact", parts=(), *, index=None, profile=None):
    if mode not in MODES or (parts and mode != "sources") or not set(parts) <= set(PARTS):
        raise ValueError("choose components with sources mode only")
    if profile and mode != "custom":
        raise ValueError("profile is only selectable for a custom build")
    if profile is not None and profile not in profiles():
        raise ValueError("unknown Unicode profile, see the profiles command")
    packs = check_index(index if index is not None else LOCK)["packs"]
    keys = MODES[mode] if not parts else sorted(set(parts) | {DEPS[p] for p in parts if p in DEPS})
    selected = {name: packs[name] for name in keys}
    return {
        "mode": mode,
        "packs": selected,
        "profile": (profile or "latin-v5")
        if mode == "custom"
        else (LOCK["profile"] if "catalog" in keys else None),
        "download": sum(p["download"] for p in selected.values()),
        "installed": sum(p["installed"] for p in selected.values()),
    }


def read_limited(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != limit:
        raise ValueError(f"invalid pack size or type: {path.name}")
    with path.open("rb") as stream:
        return stream.read(limit + 1)


def payload(name, spec, revision, local, cache, offline):
    filename = name + ".zip"
    cached = cache / (spec["sha256"] + ".zip") if cache else None
    if local:
        data = read_limited(local / filename, spec["download"])
    elif cached and cached.exists():
        data = read_limited(cached, spec["download"])
    elif offline:
        raise Unavailable(f"not cached: {name}")
    else:
        data = retrieve(revision, filename, spec["download"])
    if len(data) != spec["download"] or sha(data) != spec["sha256"]:
        raise ValueError(f"{name} digest or length mismatch")
    if cached and not cached.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp) / filename
            stage.write_bytes(data)
            stage.replace(cached)
    return data


def unpack(data, root, name, spec):
    base = "sources" if name in PARTS else ("catalog" if name == "catalog" else "model")
    seen = set()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        items = archive.infolist()
        if len(items) != spec["files"] or sum(i.file_size for i in items) != spec["installed"]:
            raise ValueError("wrong archive inventory")
        for info in items:
            path = info.orig_filename
            segments = path.split("/")
            if (
                segments[0] != base
                or len(segments) < 2
                or path.lower() in seen
                or not stat.S_ISREG(info.external_attr >> 16)
                or info.compress_type != zipfile.ZIP_DEFLATED
                or any(
                    not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", s) or s.endswith(".")
                    for s in segments
                )
                or (base == "model" and not path.endswith((".json", ".safetensors")))
            ):
                raise ValueError(f"unexpected member {path!r}")
            seen.add(path.lower())
            target = root.joinpath(*segments)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as reader, target.open("xb") as out:
                body = reader.read(info.file_size + 1)
                if len(body) != info.file_size:
                    raise ValueError("truncated archive")
                out.write(body)


def tables(root, selection, *, server=False, fit=False):
    parts = sorted(
        set(selection["packs"]) & set(PARTS),
        # Direct downloads parse each component before publishing it.
        # Dependencies must already be present when validation begins.
        key=lambda name: (name in DEPS, name),
    )
    cmd = [sys.executable, str(HERE / "_tables.py"), str(root), *parts]
    if server:
        cmd.append("--unicode-server")
    if selection["profile"]:
        cmd.extend(["--profile", selection["profile"]])
    if selection["mode"] == "custom":
        cmd.append("--build")
    if fit:
        cmd.append("--fit")
    subprocess.run(cmd, check=True)


def inventory(root):
    result = {}
    for file in sorted(root.rglob("*")):
        if file.is_symlink():
            raise ValueError(f"symlink in installation: {file.name}")
        if file.is_file() and file != root / RECEIPT:
            with file.open("rb") as stream:
                result[file.relative_to(root).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return result


def verify(root):
    root = Path(root)
    receipt = json.loads((root / RECEIPT).read_bytes())
    if not receipt["files"] or receipt["files"] != inventory(root):
        raise ValueError("local installation drift")
    selection = receipt["selection"]
    if selection["profile"]:
        tables(root, {"packs": {}, "profile": selection["profile"], "mode": "runtime"})
    return receipt


def install(
    destination,
    mode=None,
    *,
    source="auto",
    parts=(),
    profile=None,
    fit=False,
    local=None,
    cache=None,
    latest=False,
    offline=False,
):
    """Publish a new installation atomically. No corpus or executable code is fetched implicitly."""
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise ValueError("choose a new installation directory")
    if source not in {"auto", "modular", "unicode"}:
        raise ValueError("unknown source")
    if source == "unicode" and (offline or local or latest):
        raise ValueError("Unicode server access requires online source mode")
    if latest and (offline or local):
        raise ValueError("latest requires a live warehouse index")
    default_access = mode is None and not (parts or profile or fit)
    if mode is None:
        mode = (
            "sources"
            if parts
            else ("custom" if source == "unicode" or profile or fit else "compact")
        )
    if source == "unicode" and mode not in {"custom", "sources"}:
        raise ValueError("Unicode servers supply sources, not weights or prebuilt catalogs")
    if fit and mode != "custom":
        raise ValueError("fit is for a custom training run only")
    if fit:
        profile = profile or LOCK["profile"]
        if profile != LOCK["profile"]:
            raise ValueError("fit requires the Hangul profile")
    selection = plan(mode, parts, profile=profile)
    revision = "main" if latest else REVISION
    dest.parent.mkdir(parents=True, exist_ok=True)

    def attempt(server):
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            selected = selection
            origin = "unicode" if server else ("local" if local or offline else "modular")
            if not server:
                if latest:
                    index = json.loads(retrieve(revision, "index.json", 32768))
                    selected = plan(mode, parts, profile=profile, index=index)
                for name, spec in selected["packs"].items():
                    raw = payload(
                        name,
                        spec,
                        revision,
                        Path(local) if local else None,
                        Path(cache) if cache else None,
                        offline,
                    )
                    unpack(raw, root, name, spec)
            tables(root, selected, server=server, fit=fit)
            record = dict(
                source=origin,
                revision=None if server else revision,
                selection=selected,
                fit=fit,
                files=inventory(root),
            )
            if server:
                # These were direct source requests, not ZIP downloads.
                selected["packs"] = sorted(selected["packs"])
                selected["download"] = None
            selected["installed"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
            (root / RECEIPT).write_text(
                json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
            )
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
            root.rename(dest)
            return record

    try:
        return attempt(source == "unicode")
    except Unavailable:
        if source != "auto" or local or offline or latest:
            raise
        if default_access:
            print(
                "Warehouse unavailable. Rebuilding catalog from Unicode without weights.",
                file=sys.stderr,
            )
            selection = plan("custom", profile=LOCK["profile"])
        elif mode not in ("sources", "custom"):
            raise
        return attempt(True)


def folder(destination, path, *, latest=False):
    """Fetch a requested Git subtree without checking out the rest of the warehouse."""
    roots = ("coding", "BCIR Model Training/Unicode Language Processing", "GPT Data/3.5 Data")
    if not any(path == r or path.startswith(r + "/") for r in roots) or any(
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]*", s) or s.endswith((" ", "."))
        for s in path.split("/")
    ):
        raise ValueError(
            "choose a warehouse folder under coding, Unicode Language Processing or 3.5 Data"
        )
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise ValueError("choose a new checkout directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        repo = Path(tmp) / "repo"
        subprocess.run(["git", "init", "-q", str(repo)], check=True)

        def git(*args):
            subprocess.run(["git", *args], cwd=repo, check=True)

        git("remote", "add", "origin", f"https://github.com/{REPO}.git")
        git("config", "remote.origin.promisor", "true")
        git("config", "remote.origin.partialclonefilter", "blob:none")
        git(
            "fetch",
            "--no-tags",
            "--depth=1",
            "--filter=blob:none",
            "origin",
            "main" if latest else REVISION,
        )
        git("sparse-checkout", "set", "--no-cone", "/" + path + "/")
        git("checkout", "-q", "--detach", "FETCH_HEAD")
        if not (repo / path).is_dir():
            raise ValueError("folder missing from warehouse revision")
        repo.rename(dest)
    return dest / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("install", "plan"):
        p = sub.add_parser(action)
        p.add_argument("--mode", choices=MODES)
        p.add_argument("--part", action="append", dest="parts", choices=PARTS, default=[])
        p.add_argument("--profile")
        if action == "install":
            p.add_argument("destination", type=Path)
            p.add_argument("--source", choices=("auto", "modular", "unicode"), default="auto")
            p.add_argument("--local", type=Path, help="directory containing the v1 packs")
            p.add_argument("--cache", type=Path)
            p.add_argument("--offline", action="store_true")
            p.add_argument("--latest", action="store_true")
            p.add_argument("--fit", action="store_true")
    sub.add_parser("profiles")
    sub.add_parser("verify").add_argument("directory", type=Path)
    checkout = sub.add_parser("folder")
    checkout.add_argument("destination", type=Path)
    checkout.add_argument("path")
    checkout.add_argument("--latest", action="store_true")
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action == "folder":
        print(folder(**args))
        return
    if action == "profiles":
        print(json.dumps(profiles(), indent=2))
        return
    if action == "plan":
        args["mode"] = args["mode"] or (
            "sources" if args["parts"] else "custom" if args["profile"] else "compact"
        )
        result = plan(**args)
    else:
        record = verify(args["directory"]) if action == "verify" else install(**args)
        result = {key: value for key, value in record.items() if key != "files"}
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        Unavailable,
        subprocess.CalledProcessError,
        zipfile.BadZipFile,
    ) as exc:
        sys.exit(str(exc))
