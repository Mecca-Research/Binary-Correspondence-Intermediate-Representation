#!/usr/bin/env python3
"""IF-8: the comparator harness (docs/BCIR_INTERFACE_PHASE_ROADMAP.md §4, IF-8).

Independent implementations are built from pinned revisions and run beside BCIR's generated codecs
on the same abstract values; none is ever linked into BCIR. The values are the four datasets of the
Rust serialization benchmark (MIT): `tools/compare/rsb_dump` runs the benchmark's own generator at
its pinned commit and writes each as a value tape (`bcir.compare.schema`), whose size and SHA-256
are pinned here, so every machine measures the same values.

  --fetch   clone each comparator at its pinned commit (libtirpc: a release by its SHA-256)
  --build   build each comparator and the dataset tapes (cargo builds the generator)
  --run     emit, compile and run every driver (`bcir.compare.drivers`) on every dataset

Every row is "the same work" or it is refused: a comparator's decoded value is folded field by field
into the fold `bcir.compare.schema.fold` defines and written back as a tape, and both must equal the
dataset's -- the fold on every timed decode, the tape once. A codec the census below says refuses a
dataset must refuse it, by its own status, and nothing else may refuse.

Each timed row is paired: a round runs BCIR's reference rule (its smallest encoding of the dataset,
or for asn1c the same rule, whose octets are asn1c's, and for asn1scc unaligned PER over the same
bounded twin), the comparator and the reference again (the
A/A control), alternating the order between rounds, and
`bcir.compare.stats` turns the rounds into a geometric-mean ratio with a 95% interval and a verdict.
The decode is timed as a whole process (read the encoding, decode and consume it), the encode inside
the driver; sizes are exact.

Every exit is a verdict (PASS / FAIL / INVALID-VACUOUS / UNAVAILABLE-SKIPPED). `--require-comparators`
(CI) makes a comparator that cannot be fetched or built a failure rather than a skip.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from bcir.compare import certs, drivers, its, jsondocs, schema, stats, telecom  # noqa: E402

#: The pins (`tools/compare/pins.json`, the CI cache's key): the datasets' generator -- the benchmark
#: at a pinned commit (MIT; built, never vendored) -- and each comparator at a pinned revision, its
#: license reviewed before use (a release tarball by its SHA-256 where the project has no git host).
with open(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "pins.json"), encoding="utf-8"
) as _fh:
    _PINS = json.load(_fh)
RSB = _PINS["rsb"]
PINS = _PINS["comparators"]
#: The JSON corpora IF-10's H2 and IF-9's JSON workload read (`bcir.compare.jsondocs`): simdjson-data
#: at a pinned commit, fetched and never vendored (it states no license for them).
DOCS = _PINS["documents"]
#: The certificate workload's corpus: Mozilla's roots as certifi's sdist bundles them, by SHA-256.
CERTS = _PINS["certificates"]
#: Each dataset's tape: its size and SHA-256, as rsb_dump writes it at RSB's commit.
TAPES = {
    "log": (885780, "a2a0cb3848b0ec963c06cddbf1dca1674ed17a3f57ae04e7c23ecd9dd37520d1"),
    "mesh": (6000004, "9e619988e8757630baa8466fa2123446e6e273330ba5dde99a7a88cb14de21eb"),
    "minecraft_savedata": (
        449595,
        "2f37d997e1432326f31164b327d1ab53ac63ad91b581ab6b0876a8f20168cb52",
    ),
    "mk48": (1584734, "8acac08400844b4d5dcda6cbebc404508c201772e86b3ee7094b648b413cb574"),
    # The JSON corpora under their contracts (`jsondocs.tape`), built from the pinned corpora: a
    # contract change that moves one is a deliberate re-pin.
    "twitter": (238624, "01ef6e840b76b46c40f59625d6caebfcefb9cab2dffaf3fde846e5caf75aeaa2"),
    "citm_catalog": (181628, "a4d60fdbcaebfef395257cf877a389c4da63bfdd98bbcbc9af845147db59441b"),
    "canada": (890960, "cd54cad81e77c50f3b898cded642e6325ab87c670109a957f62d5d27cf0c1579"),
}
#: The benchmark's datasets, whose tapes rsb_dump writes.
RSB_SETS = tuple(schema.DATASETS)
#: IF-9's workloads beyond the datasets, and the codecs each runs: S1AP's control plane (TS 36.413),
#: its module and captures read from asn1c's pinned checkout and its tape built by the oracle
#: (`bcir.compare.telecom`). Its tape is pinned like a dataset's: a generator or encoder change that
#: moves it is a deliberate re-pin.
WORKLOADS = {
    "s1ap": ("bcir-aper", "asn1c-aper"),
    "its": ("bcir-coer", "its-v111"),
    "certs": ("bcir-der", "openssl-x509"),
}
#: Each workload tape's pin, by `_workload_tape`'s name: S1AP's one tape, and ITS's one per codec
#: (each codec signs its own encoding, `bcir.compare.its`).
WORKLOAD_TAPES = {
    # Regenerated after IF-3 changed in #838. The IF-9 record of 2026-12-20
    # describes the earlier 179825-octet input. Keep its timings historical.
    "s1ap": (182356, "d9a70d4e2b954cefb38e1efa69d34f257d458015c62e47e81c32948dafe60b3d"),
    "its.bcir-coer": (193754, "5f4278a0b55ff4faf96d6d7e40060bc8ff32c2a8db3e2a377c56ecd0be829eef"),
    "its.its-v111": (199254, "0b0574c5375dc814de96d310888c22ae29ae3fe8566d61952df7d684b6710028"),
    "certs": (120422, "1f4458426c5b9b484c63a1dcd552d089623586df126c11255218958cde6f1c08"),
}
#: What a workload's tape and drivers need beyond the comparators: the ITS workload signs with
#: pyca/cryptography and verifies with the system's libcrypto (`libcrypto` in `build`).
WORKLOAD_NEEDS = {"s1ap": ("asn1c",), "its": ("libcrypto",), "certs": ("libcrypto",)}
#: Every codec a dataset runs through, and the comparator builds it needs.
CODECS = {
    "bcir-coer": (), "bcir-uper": (), "bcir-aper": (), "bcir-der": (),
    "protobuf": ("protobuf",), "flatbuffers": ("flatbuffers",), "capnp": ("capnproto",),
    "msgpack": ("msgpack-c",), "cbor": ("tinycbor",), "xdr": ("rpcsvc-proto", "libtirpc"),
    "yyjson": ("yyjson",), "simdjson": ("simdjson", "yyjson"),
    "asn1c-coer": ("asn1c",), "asn1c-uper": ("asn1c",), "asn1c-aper": ("asn1c",), "asn1c-der": ("asn1c",),
    "bcir-uper-bounded": (), "asn1scc-uper": ("asn1scc",),
    "its-v111": ("libcrypto",), "openssl-x509": ("libcrypto",),
}  # fmt: skip
#: Each codec another ASN.1 compiler builds, and BCIR's codec of the same rule over the same module:
#: their canonical octets must be equal, and the pair is timed against each other. asn1scc allocates
#: statically, so it compiles the bounded twin (`bcir.compare.idl.asn1_bounds`), and BCIR's twin of it
#: is cgen's unaligned PER over that same module.
TWINS = {
    "asn1c-coer": "bcir-coer", "asn1c-uper": "bcir-uper", "asn1c-aper": "bcir-aper",
    "asn1c-der": "bcir-der", "asn1scc-uper": "bcir-uper-bounded",
}  # fmt: skip
#: BCIR's codecs over a twin module rather than the neutral one: never the dataset's reference, and
#: timed only as their comparator's pair.
BOUNDED = frozenset({"bcir-uper-bounded"})
#: Codecs timed only against their twin: asn1scc's module is not the one the other rows encode, so
#: where its twin refuses a dataset its row is the same work, but no ratio is paired.
TWIN_ONLY = frozenset({"asn1scc-uper"})
#: A comparator whose only release runs on one host class, and what that host is: elsewhere its codecs
#: are excluded by name, not reported unavailable, and the floors drop by what they would add.
HOST_ONLY = {"asn1scc": ("x86_64", "Linux")}
#: The codecs IF-9's selected-field access runs (§4.2, `schema.SELECT`): BCIR's rules, which decode
#: before a field is read, against the two that read in place and Protocol Buffers, which parses.
SELECTS = ("bcir-coer", "bcir-uper", "bcir-aper", "bcir-der", "protobuf", "flatbuffers", "capnp")
#: Codecs only a workload runs (the ITS study's binary control, OpenSSL's X.509 parser): no
#: dataset's schema has them.
WORKLOAD_ONLY = frozenset({"its-v111", "openssl-x509"})
#: What a codec refuses, by dataset, and the status it refuses with. A refusal outside this census
#: fails the gate; so does a census entry no codec reaches any more.
_U64_PER = "encode status 1: asn1c's PER encoder refuses INTEGER (0..18446744073709551615), log's u64, a range its PER arithmetic does not hold"
_UPER_DECODE = ("decode status 1: asn1c's unaligned PER decoder refuses its own encoding -- on mk48 octet for octet "
                "BCIR's canonical one; a bisection reads 200 updates and refuses 201, whichever 201")  # fmt: skip
CENSUS = {
    ("log", "asn1c-uper"): _U64_PER,
    ("log", "asn1c-aper"): _U64_PER,
    ("mesh", "asn1c-uper"): _UPER_DECODE,
    ("minecraft_savedata", "asn1c-uper"): _UPER_DECODE,
    ("mk48", "asn1c-uper"): _UPER_DECODE,
    ("citm_catalog", "asn1c-uper"): _UPER_DECODE,
    ("canada", "asn1c-uper"): _UPER_DECODE,
}  # fmt: skip
#: Why a dataset has no bounded twin: asn1scc has no UTF8String, and the twin's text type, IA5String
#: (X.680 41.2), holds ASCII; asn1scc holds it NUL-terminated, so no NUL either.
NO_TWIN = "no bounded twin: the dataset's text is not ASCII, and asn1scc has no UTF8String -- IA5String cannot hold it"
CENSUS.update(
    {
        (ds, c): NO_TWIN
        for ds in ("twitter", "citm_catalog")
        for c in ("bcir-uper-bounded", "asn1scc-uper")
    }
)
#: Where another ASN.1 compiler spells a value otherwise than BCIR on the same rule and module, and
#: why. Such a row must still be the same work both ways the rule allows: the comparator reads BCIR's
#: octets to the dataset's own tape, and BCIR's decoder refuses the comparator's, since the rule spells
#: each value once. A row that differs outside this census fails the gate, and so does an entry whose
#: octets are BCIR's now.
_EVEN_MANTISSA = (
    "a REAL's mantissa is the binary64 significand whole, its trailing zeros kept, where X.691 15.2 "
    "applies X.690 11.3's CER/DER encoding, whose mantissa is 0 or odd and in the fewest octets (11.3.1)"
)
SPELLINGS = {
    (ds, "asn1scc-uper"): _EVEN_MANTISSA for ds in ("mesh", "minecraft_savedata", "mk48", "canada")
}
#: simdjson parses only: its driver writes with yyjson, so no encode time is simdjson's.
DECODE_ONLY = frozenset({"simdjson"})
#: What a run must have examined before PASS means anything (L2).
FLOORS = {
    "datasets": 10,
    "codecs": 20,
    "same-work": 121,
    "refused": 11,
    "timed": 106,
    "selected": 24,
    "octets-equal": 23,
}
#: What a comparator `HOST_ONLY` excludes would have added to each count: on a host it does not run
#: on, the floors are less by this.
FLOOR_SHARE = {
    "asn1scc": {"codecs": 1, "same-work": 5, "refused": 2, "timed": 5, "octets-equal": 1}
}


def excluded_here(host=None) -> frozenset:
    """The comparators `HOST_ONLY` excludes on `host` (`platform.machine()`, `platform.system()`)."""
    machine, system = host or (platform.machine(), platform.system())
    return frozenset(n for n, (m, os_) in HOST_ONLY.items() if (machine, system) != (m, os_))


def floors(excluded=frozenset()) -> dict:
    """`FLOORS`, less what each excluded comparator would have added (`FLOOR_SHARE`)."""
    out = dict(FLOORS)
    for name in excluded:
        for k, v in FLOOR_SHARE[name].items():
            out[k] -= v
    return out


CFLAGS = ["-O2", "-DNDEBUG"]


class Unavailable(Exception):
    """A comparator that cannot be fetched or built on this host."""


class Refused(Exception):
    """A codec no driver can be written for on a dataset, for the reason the census names: a bounded
    twin whose IA5String cannot hold the dataset's text."""


def _run(cmd, cwd=None, env=None, timeout=3600, log=None) -> subprocess.CompletedProcess:
    try:
        done = subprocess.run(
            cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Unavailable(f"{cmd[0]}: {exc}") from exc
    if log is not None:
        with open(log, "a", newline="\n") as fh:
            fh.write(f"$ {' '.join(cmd)}\n{done.stdout}{done.stderr}\n")
    return done


def _check(done: subprocess.CompletedProcess, what: str) -> None:
    if done.returncode:
        tail = (done.stderr or done.stdout)[-1500:]
        raise Unavailable(f"{what} failed (exit {done.returncode}): {tail}")


# --- fetch -------------------------------------------------------------------------------------------


def _git_at(src: str, repo: str, commit: str) -> None:
    if os.path.isdir(os.path.join(src, ".git")):
        head = _run(["git", "-C", src, "rev-parse", "HEAD"])
        if head.stdout.strip() == commit:
            return
        shutil.rmtree(src)
    os.makedirs(src, exist_ok=True)
    _check(_run(["git", "init", "-q", src]), f"git init {src}")
    _check(
        _run(["git", "-C", src, "fetch", "-q", "--depth", "1", repo, commit], timeout=1800),
        f"git fetch {repo}",
    )
    _check(_run(["git", "-C", src, "checkout", "-q", "FETCH_HEAD"]), f"git checkout {commit}")
    head = _run(["git", "-C", src, "rev-parse", "HEAD"]).stdout.strip()
    if head != commit:
        raise Unavailable(f"{repo} checked out at {head}, not the pinned {commit}")


def _tarball(src: str, url: str, sha256: str) -> None:
    import urllib.request

    marker = os.path.join(src, ".sha256")
    if os.path.exists(marker) and open(marker).read().strip() == sha256:
        return
    shutil.rmtree(src, ignore_errors=True)
    os.makedirs(src)
    try:
        with urllib.request.urlopen(url, timeout=300) as r:  # noqa: S310 -- a pinned https URL
            data = r.read(64 << 20)
    except OSError as exc:
        raise Unavailable(f"{url}: {exc}") from exc
    if hashlib.sha256(data).hexdigest() != sha256:
        raise Unavailable(
            f"{url}: SHA-256 {hashlib.sha256(data).hexdigest()}, not the pinned {sha256}"
        )
    path = os.path.join(src, "archive.tar")  # bzip2 or xz: tarfile reads either
    with open(path, "wb") as fh:
        fh.write(data)

    def keep(member, dest):
        # the data filter refuses a link out of the tree; a release's convenience link to the host's
        # automake files (libtirpc's INSTALL) is dropped rather than followed, everything else kept
        if member.issym() and os.path.isabs(member.linkname):
            return None
        return tarfile.data_filter(member, dest)

    try:
        with tarfile.open(path) as tar:
            tar.extractall(src, filter=keep)
    except (tarfile.TarError, OSError) as exc:
        raise Unavailable(f"{url}: {exc}") from exc
    with open(marker, "w", newline="\n") as fh:
        fh.write(sha256 + "\n")


def fetch(work: str, names) -> dict:
    out = {}
    for name in sorted(excluded_here() & set(names)):
        out[name] = f"excluded on this host: {PINS[name]['host']}"
    names = [n for n in names if n not in excluded_here()]
    for name in ["rsb", "documents", "certificates", *(n for n in names if n in PINS)]:
        here = {"documents": "simdjson-data", "certificates": "certifi"}.get(name, name)
        src = os.path.join(work, "src", here)
        try:
            if name == "rsb":
                _git_at(src, RSB["repo"], RSB["commit"])
            elif name == "documents":
                _git_at(src, DOCS["repo"], DOCS["commit"])
            elif name == "certificates":
                _tarball(src, CERTS["url"], CERTS["sha256"])
            elif "url" in PINS[name]:
                _tarball(src, PINS[name]["url"], PINS[name]["sha256"])
            else:
                _git_at(src, PINS[name]["repo"], PINS[name]["commit"])
            out[name] = "fetched"
        except Unavailable as exc:
            out[name] = f"unavailable: {exc}"
    return out


# --- build -------------------------------------------------------------------------------------------


def _jobs() -> str:
    return os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "2")


def _cmake(src: str, build: str, flags: list, targets: list, log: str) -> None:
    _check(
        _run(["cmake", "-S", src, "-B", build, "-DCMAKE_BUILD_TYPE=Release", *flags], log=log),
        f"cmake {src}",
    )
    _check(
        _run(
            ["cmake", "--build", build, "-j", _jobs(), "--target", *targets], timeout=7200, log=log
        ),
        f"cmake --build {build}",
    )


def _libcrypto(work: str, log: str) -> dict:
    """The system's libcrypto and pyca/cryptography, for the ITS workload's signatures: available
    when a program including `openssl/evp.h` links `-lcrypto` and `cryptography` imports."""
    try:
        import cryptography  # noqa: F401
    except ImportError as exc:
        raise Unavailable(f"pyca/cryptography is not installed: {exc}") from None
    d = os.path.join(work, "build", "libcrypto")
    os.makedirs(d, exist_ok=True)
    probe = os.path.join(d, "probe.c")
    with open(probe, "w", newline="\n") as fh:
        fh.write("#include <openssl/evp.h>\nint main(void) { return EVP_sha256() == 0; }\n")
    cmd = [os.environ.get("CC", "cc"), probe, "-lcrypto", "-o", os.path.join(d, "probe")]
    if _run(cmd, log=log).returncode:
        raise Unavailable("no libcrypto to link (the OpenSSL development package)")
    return {"libs": ["-lcrypto"]}


def _build_one(work: str, name: str, log: str) -> dict:
    if name == "libcrypto":
        return _libcrypto(work, log)
    src = os.path.join(work, "src", name)
    b = os.path.join(work, "build", name)
    os.makedirs(b, exist_ok=True)
    if name == "protobuf":
        if not os.path.exists(os.path.join(b, "libprotobuf.a")):
            _cmake(src, b, ["-Dprotobuf_BUILD_TESTS=OFF", "-Dprotobuf_BUILD_CONFORMANCE=OFF",
                            "-Dprotobuf_FORCE_FETCH_DEPENDENCIES=ON", "-Dprotobuf_INSTALL=OFF"],
                   ["libprotobuf", "protoc"], log)  # fmt: skip
        absl = sorted(
            glob.glob(os.path.join(b, "_deps", "absl-build", "**", "libabsl_*.a"), recursive=True)
        )
        utf8 = [
            os.path.join(b, "third_party", "utf8_range", f"lib{n}.a")
            for n in ("utf8_validity", "utf8_range")
        ]
        return {
            "tool": os.path.join(b, "protoc"),
            "inc": [
                os.path.join(src, "src"),
                os.path.join(b, "_deps", "absl-src"),
                os.path.join(src, "third_party", "utf8_range"),
            ],  # fmt: skip
            "libs": [
                os.path.join(b, "libprotobuf.a"),
                "-Wl,--start-group",
                *absl,
                "-Wl,--end-group",
                *utf8,
                "-lpthread",
            ],
        }
    if name == "flatbuffers":
        if not os.path.exists(os.path.join(b, "flatc")):
            _cmake(src, b, ["-DFLATBUFFERS_BUILD_TESTS=OFF", "-DFLATBUFFERS_BUILD_FLATLIB=OFF",
                            "-DFLATBUFFERS_BUILD_FLATHASH=OFF"], ["flatc"], log)  # fmt: skip
        return {"tool": os.path.join(b, "flatc"), "inc": [os.path.join(src, "include")], "libs": []}
    if name == "capnproto":
        if not os.path.exists(os.path.join(b, "src", "capnp", "capnp")):
            _cmake(os.path.join(src, "c++"), b, ["-DBUILD_TESTING=OFF", "-DWITH_OPENSSL=OFF", "-DWITH_ZLIB=OFF"],
                   ["capnp_tool", "capnpc_cpp", "capnp", "kj"], log)  # fmt: skip
        return {
            "tool": os.path.join(b, "src", "capnp", "capnp"),
            "plugin": os.path.join(b, "src", "capnp", "capnpc-c++"),
            "inc": [os.path.join(src, "c++", "src")],
            "libs": [
                os.path.join(b, "src", "capnp", "libcapnp.a"),
                os.path.join(b, "src", "kj", "libkj.a"),
                "-lpthread",
            ],
        }
    if name == "msgpack-c":
        if not glob.glob(os.path.join(b, "libmsgpack-c*.a")):
            _cmake(src, b, ["-DMSGPACK_BUILD_TESTS=OFF", "-DMSGPACK_BUILD_EXAMPLES=OFF", "-DBUILD_SHARED_LIBS=OFF",
                            "-DMSGPACK_ENABLE_SHARED=OFF", "-DMSGPACK_ENABLE_STATIC=ON"], ["msgpack-c-static"]
                   if False else ["all"], log)  # fmt: skip
        lib = sorted(glob.glob(os.path.join(b, "libmsgpack-c*.a")))
        if not lib:
            raise Unavailable("msgpack-c built no static library")
        # zone.h names the generated sysdep.h by itself: its directory is on the path too
        inc = [
            os.path.join(src, "include"),
            os.path.join(b, "include"),
            os.path.join(b, "include", "msgpack"),
        ]
        return {"inc": inc, "libs": [lib[0]]}
    if name == "tinycbor":
        lib = os.path.join(src, "lib", "libtinycbor.a")
        if not os.path.exists(lib):
            _check(
                _run(["make", "-C", src, "-j", _jobs(), "lib/libtinycbor.a"], log=log),
                "make tinycbor",
            )
        return {"inc": [os.path.join(src, "src")], "libs": [lib]}
    if name == "yyjson":
        return {
            "inc": [os.path.join(src, "src")],
            "srcs": [os.path.join(src, "src", "yyjson.c")],
            "libs": [],
        }
    if name == "simdjson":
        obj = os.path.join(b, "simdjson.o")
        if not os.path.exists(obj):
            _check(_run(["c++", *CFLAGS, "-std=c++17", "-c", os.path.join(src, "singleheader", "simdjson.cpp"),
                         "-o", obj], log=log), "build simdjson")  # fmt: skip
        return {"inc": [os.path.join(src, "singleheader")], "libs": [obj]}
    if name == "rpcsvc-proto":
        root = next(iter(glob.glob(os.path.join(src, "rpcsvc-proto-*"))), None)
        if root is None:
            raise Unavailable("no rpcsvc-proto tree")
        tool = os.path.join(root, "rpcgen", "rpcgen")
        if not os.path.exists(tool):
            _check(_run(["./configure"], cwd=root, log=log), "configure rpcsvc-proto")
            _check(_run(["make", "-j", _jobs()], cwd=root, log=log), "make rpcsvc-proto")
        return {"tool": tool, "libs": []}
    if name == "asn1scc":
        tool = os.path.join(src, "asn1scc", "asn1scc")
        done = _run([tool, "--version"], log=log)
        _check(done, "asn1scc --version")
        if PINS["asn1scc"]["version"] not in done.stdout:
            raise Unavailable(
                f"asn1scc reports {done.stdout.strip()[:80]!r}, not the pinned {PINS['asn1scc']['version']}"
            )
        return {"tool": tool}
    if name == "asn1c":
        tool = os.path.join(src, "asn1c", "asn1c")
        if not os.path.exists(tool):
            _check(_run(["autoreconf", "-iv"], cwd=src, log=log), "autoreconf asn1c")
            _check(_run(["./configure"], cwd=src, log=log), "configure asn1c")
            _check(_run(["make", "-j", _jobs()], cwd=src, timeout=7200, log=log), "make asn1c")
        return {"tool": tool, "skeletons": os.path.join(src, "skeletons"), "libs": []}
    if name == "libtirpc":
        root = next(iter(glob.glob(os.path.join(src, "libtirpc-*"))), None)
        if root is None:
            raise Unavailable("no libtirpc tree")
        lib = os.path.join(root, "src", ".libs", "libtirpc.a")
        if not os.path.exists(lib):
            _check(
                _run(["./configure", "--disable-gssapi", "--disable-shared"], cwd=root, log=log),
                "configure libtirpc",
            )
            _check(_run(["make", "-j", _jobs()], cwd=root, log=log), "make libtirpc")
        return {"inc": [os.path.join(root, "tirpc")], "libs": [lib, "-lpthread"]}
    raise Unavailable(f"no build for {name}")


def build(work: str, names, log: str) -> dict:
    out = {}
    for name in names:
        if name in excluded_here():
            out[name] = {"excluded": PINS[name]["host"]}
            continue
        try:
            out[name] = _build_one(work, name, log)
        except Unavailable as exc:
            out[name] = {"unavailable": str(exc)}
    return out


def _workload_tape(tapes: str, dataset: str, codec: str) -> str:
    """A workload tape's path: S1AP's one for both codecs, each ITS codec's own."""
    return os.path.join(tapes, f"{dataset}.{codec}.tape" if dataset == "its" else f"{dataset}.tape")


def _fold_path(tapes: str, dataset: str) -> str:
    return os.path.join(tapes, "its.fold" if dataset == "its" else f"{dataset}.tape.fold")


def _tape_names(dataset: str) -> list:
    """(pin name, codec) of each tape a workload measures: one for S1AP, one per ITS codec."""
    if dataset == "its":
        return [(f"its.{c}", c) for c in WORKLOADS["its"]]
    return [(dataset, WORKLOADS[dataset][0])]


def build_its(work: str) -> None:
    """The ITS workload's tapes, signed with pyca/cryptography (`its.build`), and its fold; kept
    while they are the pinned ones."""
    tapes = os.path.join(work, "tapes")
    paths = {c: _workload_tape(tapes, "its", c) for c in WORKLOADS["its"]}
    if os.path.exists(_fold_path(tapes, "its")) and all(
        os.path.exists(p)
        and _off_pin(f"its.{c}", open(p, "rb").read(), *WORKLOAD_TAPES[f"its.{c}"]) is None
        for c, p in paths.items()
    ):
        return
    try:
        built, fold = its.build()
    except its.ItsError:
        return  # no provider to sign with: check_tapes reports the tapes missing (L2)
    os.makedirs(tapes, exist_ok=True)
    for codec, path in paths.items():
        with open(path, "wb") as fh:
            fh.write(built[codec])
    with open(_fold_path(tapes, "its"), "w", newline="\n") as fh:
        fh.write(fold + "\n")


def build_certs(work: str) -> None:
    """The certificate workload's tape, Mozilla's roots from certifi's pinned sdist, and the fold
    its drivers must reach (`certs.build`); kept while it is the pinned one."""
    tapes = os.path.join(work, "tapes")
    path, fold = _workload_tape(tapes, "certs", "bcir-der"), _fold_path(tapes, "certs")
    if os.path.exists(path) and os.path.exists(fold):
        with open(path, "rb") as fh:
            if _off_pin("certs", fh.read(), *WORKLOAD_TAPES["certs"]) is None:
                return
    bundle = os.path.join(work, "src", "certifi", *CERTS["member"].split("/"))
    if not os.path.exists(bundle) or not certs.available():
        return  # not fetched, or no provider for the reference: check_tapes reports the tape (L2)
    with open(bundle, "rb") as fh:
        data, want = certs.build(fh.read())
    os.makedirs(tapes, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)
    with open(fold, "w", newline="\n") as fh:
        fh.write(want + "\n")


def build_workloads(work: str) -> None:
    """IF-9's workload tapes, where their sources were fetched: S1AP's from asn1c's checkout, and
    beside it the fold the oracle's decode of it gives (`telecom.fold`); ITS's (`build_its`); the
    certificates' (`build_certs`)."""
    build_its(work)
    build_certs(work)
    tapes = os.path.join(work, "tapes")
    asn1c = os.path.join(work, "src", "asn1c")
    path = os.path.join(tapes, "s1ap.tape")
    if not os.path.isdir(asn1c):
        return
    if os.path.exists(path) and os.path.exists(path + ".fold"):
        with open(path, "rb") as fh:
            if _off_pin("s1ap", fh.read(), *WORKLOAD_TAPES["s1ap"]) is None:
                return  # a cached tape is used only while it is the pinned one; else rebuilt
    os.makedirs(tapes, exist_ok=True)
    types = telecom.load(asn1c)
    msgs = telecom.messages(asn1c, types)
    with open(path + ".fold", "w", newline="\n") as fh:
        fh.write(telecom.fold(types, msgs) + "\n")
    with open(path, "wb") as fh:
        fh.write(telecom.tape(msgs))


def build_documents(work: str) -> None:
    """The JSON corpora's tapes under their contracts (`jsondocs.tape`), each kept while it is the
    pinned one and rebuilt from its pinned corpus otherwise; a corpus off its pin builds none."""
    tapes = os.path.join(work, "tapes")
    os.makedirs(tapes, exist_ok=True)
    for name in jsondocs.DATASETS:
        path = os.path.join(tapes, f"{name}.tape")
        if os.path.exists(path):
            with open(path, "rb") as fh:
                if _off_pin(name, fh.read(), *TAPES[name]) is None:
                    continue
        corpus = os.path.join(work, "src", "simdjson-data", "jsonexamples", f"{name}.json")
        try:
            with open(corpus, "rb") as fh:
                text = fh.read()
        except OSError:
            continue  # not fetched: check_tapes reports the tape missing (L2)
        if _off_pin(f"{name}.json", text, *jsondocs.CORPORA[name]) is not None:
            continue  # a corpus off its pin is no corpus: check_tapes reports its tape missing
        with open(path, "wb") as fh:
            fh.write(jsondocs.tape(name, text))


def build_tapes(work: str, log: str) -> dict:
    """The dataset tapes: rsb_dump built against the benchmark (its own Cargo.lock) and run, and
    the JSON corpora's under their contracts."""
    tapes = os.path.join(work, "tapes")
    build_workloads(work)
    build_documents(work)
    if all(os.path.exists(os.path.join(tapes, f"{n}.tape")) for n in RSB_SETS):
        return {"tapes": tapes}
    rsb = os.path.join(work, "src", "rsb")
    crate = os.path.join(work, "rsb_dump")
    os.makedirs(crate, exist_ok=True)
    shutil.copy(
        os.path.join(REPO_ROOT, "tools", "compare", "rsb_dump", "main.rs"),
        os.path.join(crate, "main.rs"),
    )
    shutil.copy(os.path.join(rsb, "Cargo.lock"), os.path.join(crate, "Cargo.lock"))
    with open(os.path.join(crate, "Cargo.toml"), "w", newline="\n") as fh:
        fh.write(
            '[package]\nname = "rsb_dump"\nversion = "0.1.0"\nedition = "2021"\npublish = false\n\n'
            '[[bin]]\nname = "rsb_dump"\npath = "main.rs"\n\n[dependencies]\n'
            f'rust_serialization_benchmark = {{ path = "{rsb}", default-features = false }}\n'
            'rand_pcg = "0.3.1"\nserde = "1"\n\n[workspace]\n'
        )
    _check(
        _run(["cargo", "build", "--release", "-j", _jobs()], cwd=crate, timeout=3600, log=log),
        "cargo build rsb_dump",
    )
    os.makedirs(tapes, exist_ok=True)
    _check(_run([os.path.join(crate, "target", "release", "rsb_dump"), tapes], log=log), "rsb_dump")
    return {"tapes": tapes}


def _off_pin(name: str, data: bytes, size: int, digest: str) -> str | None:
    """A tape's problem when it is not the pinned octets -- every tape's, one predicate -- or None."""
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        got = hashlib.sha256(data).hexdigest()
        return f"{name}: {len(data)} octets, SHA-256 {got}; pinned {size}, {digest}"
    return None


def check_tapes(tapes: str, workloads=()) -> list:
    """Each tape's size and digest against its pin, and its schema read to the last octet; each
    workload's (`workloads`) against its pin, framed to the last octet, with its fold beside it."""
    problems = []
    for name, dataset, codec in [(n, d, c) for d in workloads for n, c in _tape_names(d)]:
        size, digest = WORKLOAD_TAPES[name]
        path = _workload_tape(tapes, dataset, codec)
        try:
            data = open(path, "rb").read()
            fold = open(_fold_path(tapes, dataset), encoding="utf-8").read().strip()
        except OSError as exc:
            problems.append(f"{name}: {exc}")
            continue
        off = _off_pin(name, data, size, digest)
        if off:
            problems.append(off)
            continue
        try:
            telecom.frames(data)
        except telecom.TelecomError as exc:
            problems.append(f"{name}: {exc}")
        if len(fold) != 16:
            problems.append(f"{name}: no fold beside the tape")
    for name, (size, digest) in TAPES.items():
        path = os.path.join(tapes, f"{name}.tape")
        try:
            data = open(path, "rb").read()
        except OSError as exc:
            problems.append(f"{name}: {exc}")
            continue
        off = _off_pin(name, data, size, digest)
        if off:
            problems.append(off)
            continue
        try:
            schema.read(schema.root(name), data)
        except schema.TapeError as exc:
            problems.append(f"{name}: {exc}")
    return problems


# --- drivers -----------------------------------------------------------------------------------------


def _write(d: str, files: dict) -> None:
    os.makedirs(d, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(d, name), "w", newline="\n") as fh:
            fh.write(text)


def compile_driver(work: str, dataset: str, codec: str, built: dict, log: str) -> str:
    """Emit, generate and compile one driver; its executable's path."""
    d = os.path.join(work, "drivers", dataset, codec)
    shutil.rmtree(d, ignore_errors=True)
    inc = ["-I", os.path.join(REPO_ROOT, "tools", "compare"), "-I", d]
    exe = os.path.join(d, "driver")
    cc, cxx = os.environ.get("CC", "cc"), os.environ.get("CXX", "c++")
    if dataset in WORKLOADS:
        return _workload_driver(work, dataset, codec, built, log)
    if codec.startswith("bcir-"):
        bounded = codec in BOUNDED
        rule = drivers.BCIR_RULES.index(codec[5:].removesuffix("-bounded"))
        text, files = drivers.bcir_source(
            dataset, bounds=_bounds(work, dataset) if bounded else None
        )
        links = files.pop("links")
        _write(d, {"driver.c": text, **files})
        runtime = [os.path.join(REPO_ROOT, "runtime", "c", unit) for unit in links]
        cmd = [cc, *CFLAGS, "-std=c11", f"-DBCIR_RULE={rule}", "-D_POSIX_C_SOURCE=200809L", *inc,
               "-I", os.path.join(REPO_ROOT, "runtime", "c"), os.path.join(d, "driver.c"),
               os.path.join(d, "b_codec.c"), *runtime, "-o", exe]  # fmt: skip
        _check(_run(cmd, log=log), f"compile {dataset}/{codec}")
        return exe
    need = [built[n] for n in CODECS[codec]]
    incs = [f"-I{p}" for b in need for p in b.get("inc", [])]
    libs = [p for b in need for p in b.get("libs", [])]
    srcs = [p for b in need for p in b.get("srcs", [])]
    if codec.startswith("asn1c-"):
        return _asn1c_driver(work, dataset, codec, need[0], log)
    if codec == "asn1scc-uper":
        return _asn1scc_driver(work, dataset, need[0], log)
    if codec == "protobuf":
        text, files = drivers.protobuf_source(dataset)
        _write(d, {"driver.cc": text, **files})
        _check(
            _run(
                [need[0]["tool"], f"-I{d}", f"--cpp_out={d}", os.path.join(d, f"{dataset}.proto")],
                log=log,
            ),
            "protoc",
        )
        units = [os.path.join(d, "driver.cc"), os.path.join(d, f"{dataset}.pb.cc")]
    elif codec == "flatbuffers":
        text, files = drivers.flatbuffers_source(dataset)
        _write(d, {"driver.cc": text, **files})
        _check(
            _run(
                [
                    need[0]["tool"],
                    "--cpp",
                    "--gen-mutable",
                    "-o",
                    d,
                    os.path.join(d, f"{dataset}.fbs"),
                ],
                log=log,
            ),
            "flatc",
        )
        units = [os.path.join(d, "driver.cc")]
    elif codec == "capnp":
        text, files = drivers.capnp_source(dataset)
        _write(d, {"driver.cc": text, **files})
        b = need[0]
        _check(_run([b["tool"], "compile", f"-I{b['inc'][0]}", f"-o{b['plugin']}:{d}", f"--src-prefix={d}",
                     os.path.join(d, f"{dataset}.capnp")], log=log), "capnp compile")  # fmt: skip
        units = [os.path.join(d, "driver.cc"), os.path.join(d, f"{dataset}.capnp.c++")]
    elif codec == "xdr":
        text, files = drivers.xdr_source(dataset)
        _write(d, {"driver.c": text, **files})
        x = os.path.join(d, f"{dataset}_xdr.x")
        rpcgen = need[0]["tool"]
        _check(
            _run([rpcgen, "-h", "-o", os.path.join(d, f"{dataset}_xdr.h"), x], cwd=d, log=log),
            "rpcgen -h",
        )
        _check(
            _run([rpcgen, "-c", "-o", os.path.join(d, f"{dataset}_xdr_xdr.c"), x], cwd=d, log=log),
            "rpcgen -c",
        )
        cmd = [cc, *CFLAGS, "-std=gnu11", *inc, *incs, os.path.join(d, "driver.c"),
               os.path.join(d, f"{dataset}_xdr_xdr.c"), *libs, "-o", exe]  # fmt: skip
        _check(_run(cmd, log=log), f"compile {dataset}/{codec}")
        return exe
    elif codec in ("msgpack", "cbor"):
        text, files = (drivers.msgpack_source if codec == "msgpack" else drivers.tinycbor_source)(
            dataset
        )
        _write(d, {"driver.c": text, **files})
        cmd = [
            cc,
            *CFLAGS,
            "-std=gnu11",
            *inc,
            *incs,
            os.path.join(d, "driver.c"),
            *libs,
            "-o",
            exe,
        ]
        _check(_run(cmd, log=log), f"compile {dataset}/{codec}")
        return exe
    elif codec in ("yyjson", "simdjson"):
        text, files = drivers.json_source(dataset, codec)
        if codec == "yyjson":
            _write(d, {"driver.c": text, **files})
            cmd = [
                cc,
                *CFLAGS,
                "-std=gnu11",
                *inc,
                *incs,
                os.path.join(d, "driver.c"),
                *srcs,
                *libs,
                "-o",
                exe,
            ]
            _check(_run(cmd, log=log), f"compile {dataset}/{codec}")
            return exe
        _write(d, {"driver.cc": text, **files})
        yy = os.path.join(d, "yyjson.o")
        _check(_run([cc, *CFLAGS, "-c", *incs, *srcs, "-o", yy], log=log), "compile yyjson")
        units = [os.path.join(d, "driver.cc"), yy]
        libs = [p for p in libs]
    else:
        raise Unavailable(f"no driver for {codec}")
    cmd = [cxx, *CFLAGS, "-std=c++17", *inc, *incs, *units, *libs, "-o", exe]
    _check(_run(cmd, log=log), f"compile {dataset}/{codec}")
    return exe


def _asn1c_driver(work: str, dataset: str, codec: str, b: dict, log: str) -> str:
    """asn1c's driver for one rule: the module compiled by asn1c once per dataset (its generated
    code and skeletons archived), the rule's driver linked against it."""
    lib_dir = os.path.join(work, "drivers", dataset, "asn1c-lib")
    lib = os.path.join(lib_dir, "libasn1c.a")
    files = {f"{dataset}.asn1": drivers.idl.asn1("RSB", drivers.s.root(dataset))}
    cc = os.environ.get("CC", "cc")
    if not os.path.exists(lib):
        shutil.rmtree(lib_dir, ignore_errors=True)
        gen = os.path.join(lib_dir, "gen")
        os.makedirs(gen)
        _write(lib_dir, files)
        _check(_run([b["tool"], "-S", b["skeletons"], "-D", gen, "-fcompound-names", "-no-gen-example",
                     os.path.join(lib_dir, f"{dataset}.asn1")], log=log), f"asn1c {dataset}")  # fmt: skip
        objs = []
        for unit in sorted(glob.glob(os.path.join(gen, "*.c"))):
            obj = unit[:-2] + ".o"
            _check(
                _run([cc, *CFLAGS, "-std=gnu11", "-w", "-I", gen, "-c", unit, "-o", obj], log=log),
                f"compile {unit}",
            )
            objs.append(obj)
        _check(_run(["ar", "rcs", lib, *objs], log=log), "ar asn1c")
    text, _files = drivers.asn1c_source(
        dataset, drivers.asn1c_pointers(os.path.join(lib_dir, "gen"))
    )
    d = os.path.join(work, "drivers", dataset, codec)
    shutil.rmtree(d, ignore_errors=True)
    _write(d, {"driver.c": text})
    rule = [r for r, _ in drivers.ASN1C_RULES].index(codec[6:])
    exe = os.path.join(d, "driver")
    cmd = [cc, *CFLAGS, "-std=gnu11", f"-DASN1C_RULE={rule}", "-I", os.path.join(REPO_ROOT, "tools", "compare"),
           "-I", os.path.join(lib_dir, "gen"), os.path.join(d, "driver.c"), lib, "-lm", "-o", exe]  # fmt: skip
    _check(_run(cmd, log=log), f"compile {dataset}/{codec}")
    return exe


def _bounds(work: str, dataset: str) -> dict:
    """The bounded twin's sizes (`idl.asn1_bounds`), measured on the dataset's pinned tape: BCIR's
    twin and asn1scc's read one module. A dataset whose text IA5String cannot hold has no twin."""
    root = schema.root(dataset)
    with open(os.path.join(work, "tapes", f"{dataset}.tape"), "rb") as fh:
        value = schema.read(root, fh.read())
    if not drivers.idl.ascii_text(root, value):
        raise Refused(NO_TWIN)
    return drivers.idl.asn1_bounds(root, value)


def _asn1scc_driver(work: str, dataset: str, b: dict, log: str) -> str:
    """asn1scc's driver: the bounded twin compiled by asn1scc to C with unaligned PER (the module's
    REALs unconstrained, which no PER encoding sees), its generated units and runtime linked in."""
    d = os.path.join(work, "drivers", dataset, "asn1scc-uper")
    shutil.rmtree(d, ignore_errors=True)
    gen = os.path.join(d, "gen")
    os.makedirs(gen)
    root = schema.root(dataset)
    module = drivers.idl.asn1("RSB", root, bounds=_bounds(work, dataset), plain_real=True)
    _write(d, {f"{dataset}.asn1": module})
    # `-fp AUTO`: a component named as an Ada keyword (canada's `type`) is refused even for C unless
    # conflicting names may be prefixed; no C name the driver reads changes
    _check(_run([b["tool"], "-c", "-uPER", "-typePrefix", drivers.ASN1SCC_PREFIX, "-fp", "AUTO", "-o", gen,
                 os.path.join(d, f"{dataset}.asn1")], log=log), f"asn1scc {dataset}")  # fmt: skip
    text, _files = drivers.asn1scc_source(dataset)
    _write(d, {"driver.c": text})
    cc = os.environ.get("CC", "cc")
    exe = os.path.join(d, "driver")
    units = sorted(glob.glob(os.path.join(gen, "*.c")))
    cmd = [cc, *CFLAGS, "-std=gnu11", "-w", "-I", os.path.join(REPO_ROOT, "tools", "compare"), "-I", gen,
           os.path.join(d, "driver.c"), *units, "-lm", "-o", exe]  # fmt: skip
    _check(_run(cmd, log=log), f"compile {dataset}/asn1scc-uper")
    return exe


def _workload_driver(work: str, dataset: str, codec: str, built: dict, log: str) -> str:
    """S1AP's two drivers: BCIR's APER codec generated by cgen, and asn1c's generated from the same
    module (archived once, its 1300-odd units compiled in parallel), each with the typed handler."""
    d = os.path.join(work, "drivers", dataset, codec)
    shutil.rmtree(d, ignore_errors=True)
    exe = os.path.join(d, "driver")
    cc = os.environ.get("CC", "cc")
    asn1c = os.path.join(work, "src", "asn1c")
    inc = ["-I", os.path.join(REPO_ROOT, "tools", "compare"), "-I", d]
    if dataset in ("its", "certs"):
        text, files = (its if dataset == "its" else certs).driver_source(codec)
        links = files.pop("links")
        _write(d, {"driver.c": text, **files})
        units = [os.path.join(d, n) for n in files if n.endswith(".c")]
        runtime = [os.path.join(REPO_ROOT, "runtime", "c", unit) for unit in links]
        cmd = [cc, *CFLAGS, "-std=c11", "-D_POSIX_C_SOURCE=200809L", *inc, "-I",
               os.path.join(REPO_ROOT, "runtime", "c"), os.path.join(d, "driver.c"), *units,
               *runtime, "-lcrypto", "-o", exe]  # fmt: skip
        _check(_run(cmd, log=log), f"compile {dataset}/{codec}")
        return exe
    if codec == "bcir-aper":
        text, files = telecom.bcir_source(telecom.load(asn1c))
        links = files.pop("links")
        _write(d, {"driver.c": text, **files})
        runtime = [os.path.join(REPO_ROOT, "runtime", "c", unit) for unit in links]
        cmd = [cc, *CFLAGS, "-std=c11", "-D_POSIX_C_SOURCE=200809L", *inc, "-I",
               os.path.join(REPO_ROOT, "runtime", "c"), os.path.join(d, "driver.c"),
               os.path.join(d, "s1_codec.c"), *runtime, "-o", exe]  # fmt: skip
        _check(_run(cmd, log=log), f"compile {dataset}/{codec}")
        return exe
    b = built["asn1c"]
    lib_dir = os.path.join(work, "drivers", dataset, "asn1c-lib")
    lib, gen = os.path.join(lib_dir, "libasn1c.a"), os.path.join(lib_dir, "gen")
    if not os.path.exists(lib):
        shutil.rmtree(lib_dir, ignore_errors=True)
        os.makedirs(gen)
        _check(_run([b["tool"], "-S", b["skeletons"], "-D", gen, "-fcompound-names", "-findirect-choice",
                     "-fno-include-deps", "-no-gen-example", "-pdu=S1AP-PDU", os.path.join(asn1c, telecom.MODULE)], log=log),
               "asn1c s1ap")  # fmt: skip
        units = sorted(glob.glob(os.path.join(gen, "*.c")))
        procs = []
        for unit in units:  # two at a time: the workstation's bound and CI's
            procs.append(subprocess.Popen([cc, *CFLAGS, "-std=gnu11", "-w", "-I", gen, "-c", unit,
                                           "-o", unit[:-2] + ".o"], stdout=subprocess.DEVNULL,
                                          stderr=subprocess.PIPE))  # fmt: skip
            if len(procs) >= int(_jobs()):
                bad = [p for p in procs if p.wait() != 0]
                if bad:
                    raise Unavailable(
                        f"asn1c's S1AP does not compile: {bad[0].stderr.read()[-300:]!r}"
                    )
                procs = []
        if [p for p in procs if p.wait() != 0]:
            raise Unavailable("asn1c's S1AP does not compile")
        _check(_run(["ar", "rcs", lib, *[u[:-2] + ".o" for u in units]], log=log), "ar asn1c s1ap")
    _write(d, {"driver.c": telecom.asn1c_source(gen)})
    cmd = [
        cc,
        *CFLAGS,
        "-std=gnu11",
        *inc,
        "-I",
        gen,
        os.path.join(d, "driver.c"),
        lib,
        "-lm",
        "-o",
        exe,
    ]
    _check(_run(cmd, log=log), f"compile {dataset}/{codec}")
    return exe


def _driver(exe: str, args: list, timeout: int = 1800) -> dict:
    """One driver call's JSON line; `{"error": ...}` for any failure, never a traceback."""
    try:
        done = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"{exc}"}
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    try:
        out = json.loads(lines[-1]) if lines else {"error": done.stderr[-300:] or "no output"}
    except json.JSONDecodeError:
        return {"error": f"undecodable output {done.stdout[-200:]!r}"}
    if done.returncode and "error" not in out:
        out = {"error": f"exit {done.returncode}"}
    return out


def _timed(exe: str, args: list) -> float | None:
    """A whole process's wall time in nanoseconds, or None when it failed."""
    t0 = time.perf_counter_ns()
    try:
        done = subprocess.run([exe, *args], capture_output=True, timeout=1800)
    except (OSError, subprocess.TimeoutExpired):
        return None
    elapsed = time.perf_counter_ns() - t0
    return float(elapsed) if done.returncode == 0 else None


# --- run ---------------------------------------------------------------------------------------------


def codecs_for(dataset: str, codecs: list) -> list:
    """The codecs of `codecs` that run on `dataset`: a workload's own, or every codec a dataset's
    neutral schema has (none that only a workload runs)."""
    if dataset in WORKLOADS:
        return [c for c in codecs if c in WORKLOADS[dataset]]
    return [c for c in codecs if c not in WORKLOAD_ONLY]


def run(
    work: str, built: dict, codecs: list, datasets: list, rounds: int, target_ms: float, log: str
) -> dict:
    rows, refused, unavailable, excluded = [], [], [], []
    tapes = os.path.join(work, "tapes")
    for ds in datasets:
        tape = os.path.join(tapes, f"{ds}.tape")
        runs = codecs_for(ds, codecs)
        if ds in WORKLOADS:
            want = open(_fold_path(tapes, ds), encoding="utf-8").read().strip()
        else:
            tape_bytes = open(tape, "rb").read()
            want = schema.fold(schema.root(ds), schema.read(schema.root(ds), tape_bytes))
        per = {}
        for codec in runs:
            if ds in WORKLOADS:  # each codec's own tape where it signs its own octets (ITS)
                tape = _workload_tape(tapes, ds, codec)
                tape_bytes = open(tape, "rb").read()
            if set(CODECS[codec]) & excluded_here():
                excluded.append({"dataset": ds, "codec": codec,
                                 "host": sorted(set(CODECS[codec]) & excluded_here())})  # fmt: skip
                continue
            missing = [
                n
                for n in CODECS[codec]
                if "unavailable" in built.get(n, {"unavailable": "not built"})
            ]
            if missing:
                unavailable.append({"dataset": ds, "codec": codec, "missing": missing})
                continue
            try:
                exe = compile_driver(work, ds, codec, built, log)
            except Refused as exc:
                refused.append({"dataset": ds, "codec": codec, "reason": f"build: {exc}"})
                continue
            except Unavailable as exc:
                rows.append({"dataset": ds, "codec": codec, "error": f"build: {exc}"[:600]})
                continue
            d = os.path.dirname(exe)
            enc_src = exe
            if codec in DECODE_ONLY:
                enc_src = per.get("yyjson", {}).get("exe", exe)
            enc = _driver(enc_src, ["encode", tape, os.path.join(d, "enc"), "5", "1"])
            if "error" in enc:
                refused.append({"dataset": ds, "codec": codec, "reason": f"encode {enc}"})
                continue
            check = _driver(exe, ["verify", os.path.join(d, "enc"), os.path.join(d, "tape")])
            if "error" in check:
                refused.append({"dataset": ds, "codec": codec, "reason": f"decode {check}"})
                continue
            same = (
                "error" not in check
                and check.get("fold") == want
                and os.path.exists(os.path.join(d, "tape"))
                and open(os.path.join(d, "tape"), "rb").read() == tape_bytes
            )
            dec = _driver(exe, ["decode", os.path.join(d, "enc"), "3", "1"])
            row = {
                "dataset": ds, "codec": codec, "size": enc.get("size"), "same_work": same,
                "fold": check.get("fold"), "encode_ns": None if codec in DECODE_ONLY else min(enc["ns"]),
                "decode_ns": min(dec["ns"]) if "ns" in dec else None,
                "error": dec.get("error") or check.get("error"),
            }  # fmt: skip
            rows.append(row)
            per[codec] = {"exe": exe, "enc": os.path.join(d, "enc"), "row": row, "tape": tape}
        # another ASN.1 compiler's canonical octets are BCIR's, or one of the two is wrong
        for codec, entry in per.items():
            twin = TWINS.get(codec)
            if twin in per:
                entry["row"]["octets_equal"] = (
                    open(entry["enc"], "rb").read() == open(per[twin]["enc"], "rb").read()
                )
                if not entry["row"]["octets_equal"]:
                    entry["row"].update(_cross_read(entry, per[twin], want, tape_bytes))
        # the reference: BCIR's smallest encoding of the dataset, over the neutral module
        bcir = [
            c
            for c in per
            if c.startswith("bcir-") and c not in BOUNDED and per[c]["row"]["same_work"]
        ]
        if not bcir:
            continue
        ref = min(bcir, key=lambda c: (per[c]["row"]["size"], c))
        for codec, entry in per.items():
            # another ASN.1 compiler is timed against BCIR on its own rule and module: the octets are
            # one, so only the code differs; a bounded twin is only its comparator's pair
            twin = TWINS.get(codec)
            if twin in per and per[twin]["row"]["same_work"]:
                pair = twin
            else:
                pair = None if codec in TWIN_ONLY else ref
            entry["row"]["reference"] = codec if codec in BOUNDED else pair
            if pair is None or codec == pair or codec in BOUNDED or not entry["row"]["same_work"]:
                continue
            entry["row"]["timing"] = _pair(
                per[pair], entry, codec in DECODE_ONLY, tape, rounds, target_ms
            )
        if ds in schema.SELECT:  # IF-9's selected-field access, beside the decode it is not
            _select_rows(per, ref, schema.select_fold(ds, schema.read(schema.root(ds), tape_bytes)),
                         rounds, target_ms)  # fmt: skip
    return {"rows": rows, "refused": refused, "unavailable": unavailable, "excluded": excluded}


def _cross_read(comp: dict, ours: dict, want: str, tape: bytes) -> dict:
    """What each of two codecs of one rule makes of the other's octets where they differ: whether the
    comparator reads BCIR's to the dataset's fold and tape (`reads_ours`), and the status BCIR's
    decoder refuses the comparator's with (`refuses_theirs`, None where it reads them)."""
    out = os.path.join(os.path.dirname(comp["exe"]), "cross.tape")
    theirs = _driver(comp["exe"], ["verify", ours["enc"], out])
    reads = theirs.get("fold") == want and os.path.exists(out)
    if reads:
        with open(out, "rb") as fh:
            reads = fh.read() == tape
    back = _driver(
        ours["exe"],
        ["verify", comp["enc"], os.path.join(os.path.dirname(ours["exe"]), "cross.tape")],
    )
    return {"reads_ours": reads, "refuses_theirs": back.get("detail") if "error" in back else None}


def _select_rows(per: dict, ref: str, want: str, rounds: int, target_ms: float) -> None:
    """Each selecting codec's one field of every element, held to `want` (`select_same`), and
    paired against BCIR's reference rule as a whole process (`select_process`)."""
    for codec, entry in per.items():
        if codec in SELECTS and entry["row"]["same_work"]:
            got = _driver(entry["exe"], ["select", entry["enc"], "1"])
            entry["row"]["select_same"] = got.get("fold") == want
    if not per[ref]["row"].get("select_same"):
        return
    for codec, entry in per.items():
        if codec == ref or not entry["row"].get("select_same"):
            continue
        entry["row"].setdefault("timing", {})["select_process"] = _pair_select(
            per[ref], entry, rounds, target_ms
        )


def _pair_select(ref: dict, comp: dict, rounds: int, target_ms: float) -> dict:
    """Selected-field access's paired rounds: decode and one field read, a whole process each,
    the repetitions sized from one timed run so the slower side takes `target_ms`."""
    reps0 = max(
        1, int(target_ms * 1e6 / max(ref["row"]["decode_ns"] or 1, comp["row"]["decode_ns"] or 1))
    )
    probe = [_timed(w["exe"], ["select", w["enc"], str(reps0)]) for w in (ref, comp)]
    if None in probe:
        return {"error": "a timed select failed"}
    reps = max(1, min(reps0 * 1000, int(reps0 * target_ms * 1e6 / max(probe))))
    a, b, c = [], [], []
    for r in range(rounds):
        order = (
            [("a", ref), ("b", comp), ("c", ref)]
            if r % 2 == 0
            else [("b", comp), ("a", ref), ("c", ref)]
        )
        got = {key: _timed(who["exe"], ["select", who["enc"], str(reps)]) for key, who in order}
        if None in got.values():
            return {"error": "a timed select failed"}
        a.append(got["a"])
        b.append(got["b"])
        c.append(got["c"])
    ratio, aa = stats.paired_ratio(b, a), stats.paired_ratio(c, a)
    return {"ratio": [ratio.mean, ratio.low, ratio.high], "aa": [aa.mean, aa.low, aa.high],
            "verdict": stats.verdict(ratio, aa), "reps": reps}  # fmt: skip


def _pair(
    ref: dict, comp: dict, decode_only: bool, tape: str, rounds: int, target_ms: float
) -> dict:
    """The paired rounds of one row: decode as a whole process, encode inside the driver."""
    slow = max(ref["row"]["decode_ns"] or 1, comp["row"]["decode_ns"] or 1)
    reps = max(1, int(target_ms * 1e6 / slow))
    a, b, c = [], [], []
    for r in range(rounds):
        order = (
            [("a", ref), ("b", comp), ("c", ref)]
            if r % 2 == 0
            else [("b", comp), ("a", ref), ("c", ref)]
        )
        got = {}
        for key, who in order:
            got[key] = _timed(who["exe"], ["process", who["enc"], str(reps)])
        if None in got.values():
            return {"error": "a timed decode failed"}
        a.append(got["a"])
        b.append(got["b"])
        c.append(got["c"])
    ratio, aa = stats.paired_ratio(b, a), stats.paired_ratio(c, a)
    out = {
        "reps": reps, "rounds": rounds,
        "decode_process": {"ratio": [ratio.mean, ratio.low, ratio.high], "aa": [aa.mean, aa.low, aa.high],
                           "verdict": stats.verdict(ratio, aa)},
    }  # fmt: skip
    if not decode_only:
        slow = max(ref["row"]["encode_ns"] or 1, comp["row"]["encode_ns"] or 1)
        ereps = max(1, int(target_ms * 1e6 / slow))
        ea, eb, ec = [], [], []
        for r in range(rounds):
            order = (
                [("a", ref), ("b", comp), ("c", ref)]
                if r % 2 == 0
                else [("b", comp), ("a", ref), ("c", ref)]
            )
            got = {}
            for key, who in order:
                res = _driver(
                    who["exe"],
                    ["encode", who.get("tape", tape), who["enc"] + ".t", "1", str(ereps)],
                )
                got[key] = (
                    float(res["ns"][0]) if "ns" in res and res["ns"] and res["ns"][0] > 0 else None
                )
            if None in got.values():
                out["encode"] = {"error": "a timed encode failed"}
                break
            ea.append(got["a"])
            eb.append(got["b"])
            ec.append(got["c"])
        else:
            er, eaa = stats.paired_ratio(eb, ea), stats.paired_ratio(ec, ea)
            out["encode"] = {"ratio": [er.mean, er.low, er.high], "aa": [eaa.mean, eaa.low, eaa.high],
                             "verdict": stats.verdict(er, eaa), "reps": ereps}  # fmt: skip
    return out


# --- the verdict -------------------------------------------------------------------------------------


def _spelling_problems(row: dict) -> list:
    """What `row`'s octets say against `SPELLINGS`: a difference from BCIR's outside the census, one
    inside it that is not only a spelling, or an entry whose octets are BCIR's now."""
    at = f"{row['dataset']}/{row['codec']}"
    known = (row["dataset"], row["codec"]) in SPELLINGS
    equal = row.get("octets_equal")
    if equal is None:
        return []
    if equal:
        return [f"{at}: in the spellings census, but its octets are BCIR's now"] if known else []
    if not known:
        return [f"{at}: its canonical octets differ from BCIR's on the same rule"]
    out = []
    if row.get("reads_ours") is not True:
        out.append(f"{at}: does not read BCIR's octets to the dataset's values")
    if row.get("refuses_theirs") is None:
        out.append(f"{at}: BCIR's decoder reads a second spelling of the dataset's values")
    return out


def verdict(report: dict, require: bool, host=None) -> tuple[str, list]:
    """The run's verdict and what it found, on `host` (`excluded_here`; None, this one)."""
    problems = []
    rows, refused = report["rows"], report["refused"]
    if report["unavailable"]:
        if require:
            problems.append(f"comparators unavailable: {report['unavailable'][:4]}")
        else:
            return "UNAVAILABLE-SKIPPED", [
                f"{len(report['unavailable'])} codec runs had no comparator"
            ]
    seen = {(r["dataset"], r["codec"]) for r in refused}
    for r in refused:
        key = (r["dataset"], r["codec"])
        if key not in CENSUS:
            problems.append(f"{key}: refused outside the census: {r['reason'][:200]}")
    for key in CENSUS:
        if key not in seen and any((x["dataset"], x["codec"]) == key for x in rows):
            problems.append(f"{key}: in the census but no longer refused")
    for row in rows:
        if row.get("error") and not row.get("same_work"):
            problems.append(f"{row['dataset']}/{row['codec']}: {row['error'][:300]}")
        elif not row.get("same_work"):
            problems.append(
                f"{row['dataset']}/{row['codec']}: decoded other values (fold {row.get('fold')})"
            )
        problems += _spelling_problems(row)
        timing = row.get("timing", {})
        if "error" in timing:
            problems.append(f"{row['dataset']}/{row['codec']}: {timing['error']}")
        if row.get("select_same") is False:
            problems.append(
                f"{row['dataset']}/{row['codec']}: selected another field than the schema's"
            )
        if "error" in timing.get("select_process", {}):
            problems.append(f"{row['dataset']}/{row['codec']}: {timing['select_process']['error']}")
    counts = {
        "datasets": len({r["dataset"] for r in rows}),
        "codecs": len({r["codec"] for r in rows} | {r["codec"] for r in refused}),
        "same-work": sum(1 for r in rows if r.get("same_work")),
        "refused": len(refused),
        "timed": sum(1 for r in rows if "decode_process" in r.get("timing", {})),
        "selected": sum(
            1 for r in rows if "ratio" in r.get("timing", {}).get("select_process", {})
        ),
        "octets-equal": sum(1 for r in rows if r.get("octets_equal")),
    }
    # a comparator is left out only on a host its release does not run on: anywhere else it is missing
    excluded = {n for e in report.get("excluded", []) for n in e["host"]}
    if excluded - excluded_here(host):
        problems.append(f"excluded on a host it runs on: {sorted(excluded - excluded_here(host))}")
    counts["excluded"] = len(report.get("excluded", []))
    report["counts"] = counts
    short = {k: (counts[k], v) for k, v in floors(excluded_here(host)).items() if counts[k] < v}
    if problems:
        return "FAIL", problems
    if short:
        return "INVALID-VACUOUS", [
            f"{k}: {got} examined, the floor is {floor}" for k, (got, floor) in short.items()
        ]
    return "PASS", []


def table(report: dict) -> list:
    """The report's rows as lines a CI log keeps: the measurement record IF-9 reads, since a job's
    log is readable where its artifacts may not be."""
    out = []
    for r in report.get("rows", []):
        t = r.get("timing", {})
        line = [f"row {r['dataset']} {r['codec']} size={r.get('size')} same={r.get('same_work')}"]
        if "octets_equal" in r:
            line.append(f"octets_equal={r['octets_equal']}")
        line.append(f"ref={r.get('reference')}")
        if "reads_ours" in r:  # one value, two spellings: how each side reads the other's octets
            line.append(f"reads_ours={r['reads_ours']} refused_with={r['refuses_theirs']}")
        for metric in ("decode_process", "encode", "select_process"):
            m = t.get(metric)
            if m and "ratio" in m:
                mean, low, high = m["ratio"]
                amean, alow, ahigh = m["aa"]
                line.append(
                    f"{metric}={mean:.4f}[{low:.4f},{high:.4f}] aa=[{alow:.4f},{ahigh:.4f}] {m['verdict']}"
                )
        out.append(" ".join(line))
    for r in report.get("refused", []):
        out.append(f"refused {r['dataset']} {r['codec']} {r['reason'][:160]}")
    for r in report.get("excluded", []):
        out.append(f"excluded {r['dataset']} {r['codec']} host-only {','.join(r['host'])}")
    return out


def _host() -> dict:
    model = ""
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
            if line.lower().startswith(("model name", "cpu model", "hardware")):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    machine = platform.machine()
    host_class = (
        "x86-64"
        if machine in ("x86_64", "AMD64")
        else "aarch64"
        if machine in ("aarch64", "arm64")
        else machine
    )
    return {"machine": machine, "class": host_class, "cpu": model, "python": platform.python_version(),
            "cores": os.cpu_count()}  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", default=os.path.join(REPO_ROOT, "build", "compare"))
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--codecs", default=",".join(CODECS))
    ap.add_argument("--datasets", default=",".join([*TAPES, *WORKLOADS]))
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--target-ms", type=float, default=60.0, help="a timed process's work, roughly")
    ap.add_argument("--require-comparators", action="store_true")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)
    try:
        codecs = [c for c in args.codecs.split(",") if c]
        datasets = [d for d in args.datasets.split(",") if d]
        bad = [c for c in codecs if c not in CODECS] + [
            d for d in datasets if d not in TAPES and d not in WORKLOADS
        ]
        if bad or args.rounds < 3:
            print(f"compare: FAIL usage: unknown {bad} or fewer than 3 rounds", file=sys.stderr)
            return 1
        work = os.path.abspath(args.work)
        os.makedirs(work, exist_ok=True)
        log = os.path.join(work, "build.log")
        names = sorted(
            {n for c in codecs for n in CODECS[c]}
            | {n for d in datasets if d in WORKLOADS for n in WORKLOAD_NEEDS[d]}
        )  # S1AP's module and captures are asn1c's checkout's, whichever codec reads them
        report: dict = {
            "pins": PINS,
            "rsb": RSB,
            "host": _host(),
            "codecs": codecs,
            "datasets": datasets,
        }
        if args.fetch:
            report["fetch"] = fetch(work, names)
        built = {}
        if args.build or args.run:
            built = build(work, names, log)
            try:
                build_tapes(work, log)
            except Unavailable as exc:
                report["tapes"] = f"unavailable: {exc}"
        problems = check_tapes(os.path.join(work, "tapes"), [d for d in datasets if d in WORKLOADS])
        if problems:
            result, why = (
                ("UNAVAILABLE-SKIPPED" if not args.require_comparators else "FAIL"),
                problems,
            )
        elif args.run:
            report.update(run(work, built, codecs, datasets, args.rounds, args.target_ms, log))
            result, why = verdict(report, args.require_comparators)
        else:
            result, why = "PASS", ["fetched and built; nothing run"]
        report["verdict"], report["problems"] = result, why
    except Exception as exc:  # L1: every exit a verdict, never a traceback in place of a report
        result, why, report = "FAIL", [f"{type(exc).__name__}: {exc}"], {"verdict": "FAIL"}
    if args.json_out:
        with open(args.json_out, "w", newline="\n") as fh:
            json.dump(report, fh, indent=1, sort_keys=True)
            fh.write("\n")
    counts = report.get("counts", {})
    for line in table(report):
        print(line)
    print(f"compare: {result} " + " ".join(f"{k}={v}" for k, v in counts.items()))
    for line in why[:20]:
        print(f"  {line}")
    return 0 if result in ("PASS", "UNAVAILABLE-SKIPPED") else 1


if __name__ == "__main__":
    sys.exit(main())
