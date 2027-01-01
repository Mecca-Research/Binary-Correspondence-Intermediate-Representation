"""IF-16's gate: Protocol Buffers' own conformance suite, run over `bcir.formats.protobuf`.

    python3 tools/formats/protobuf_conformance.py --build DIR      # fetch and build the pinned runner
    python3 tools/formats/protobuf_conformance.py --run DIR        # run the suite; exit 0 only on PASS
    python3 tools/formats/protobuf_conformance.py --testee SRC     # (the runner starts this itself)
    python3 tools/formats/protobuf_conformance.py --differential DIR  # against upb (pip protobuf)

`--build` clones protobuf at the pinned commit (`PIN`, BSD-3-Clause: built from source, never
vendored) into DIR/src and builds its `conformance_test_runner` (CMake fetches abseil-cpp and
jsoncpp at the tags protobuf pins). `--run` starts the runner with this file's testee, which reads
the suite's `.proto` files from that same checkout -- the test messages are the suite's, not a copy.

**The declared subset.** Binary in, binary out, for the message types of proto2, proto3 and
editions 2023 and 2024 (`TestAllTypesProto2`, `TestAllTypesProto3`, `TestAllTypesEdition2023` and
the editions goldens of the first two). The testee answers `skipped` for a JSON, text-format or
JSPB payload or output, and for a message type outside the subset (edition 2026 and the unstable
edition); every other request is answered from the codec. The verdict is the runner's own
("CONFORMANCE SUITE PASSED", no expected and no unexpected failure), and three more conditions
make it fail closed (docs/security/laws.md L2):

* no binary request of a supported type was skipped (the testee records every skip and its
  reason, and the run reads the record back);
* at least `MIN_BINARY` binary requests were answered;
* the runner's exit status and its summary line agree.

**The differential** (`--differential`, with the `protobuf` package of the same release, upb,
importable): protoc from the same build writes the test messages' descriptor set, upb loads it,
and random valid encodings and their mutations go to both decoders. They agree on every verdict;
where both accept, each reads the other's encoding back to an equal message -- except in the
three corners where C++ and upb themselves differ (`DIVERGENCES`), where this codec follows C++
and the differential holds the verdict alone and counts the cases.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys

PIN = "0ff1aa5eaf4fca1b1c1c6c857182328d02c475b3"  # protobuf v37.0
REPO = "https://github.com/protocolbuffers/protobuf"
TAG = "v37.0"
#: The `protobuf` package (upb) of the same release, for `--differential`.
UPB = "7.37.0"
MIN_BINARY = 1000

#: Where the two reference implementations differ, this codec follows C++ (the runner's own), and
#: the differential compares only the verdict: a map entry holding a field besides its key and
#: value (C++ drops the field, upb keeps the whole entry unknown); a closed enum's unknown value in
#: a map entry (C++ re-writes the key and an int32 value, upb the entry as read); a closed enum's
#: unknown value with bits past 32 (C++ re-encodes the int32, upb the 64-bit value).
DIVERGENCES = ("map-entry-extra", "map-enum-unknown", "enum-wide")

SUPPORTED = {
    "protobuf_test_messages.proto3.TestAllTypesProto3": "google/protobuf/test_messages_proto3.proto",
    "protobuf_test_messages.proto2.TestAllTypesProto2": "google/protobuf/test_messages_proto2.proto",
    "protobuf_test_messages.editions.TestAllTypesEdition2023": "conformance/test_protos/test_messages_edition2023.proto",
    "protobuf_test_messages.editions.proto2.TestAllTypesProto2": "editions/golden/test_messages_proto2_editions.proto",
    "protobuf_test_messages.editions.proto3.TestAllTypesProto3": "editions/golden/test_messages_proto3_editions.proto",
}
_PROTOBUF, _OUT_PROTOBUF = 1, 1


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def testee(src: str, log: str | None) -> int:
    sys.path.insert(0, _repo_root())
    from bcir.formats import protobuf as P

    pool = P.Pool.from_paths([os.path.join(src, "src"), src])
    pool.add("conformance/conformance.proto")
    for path in SUPPORTED.values():
        pool.add(path)
    req_t = "conformance.ConformanceRequest"
    resp_type = pool.message("conformance.ConformanceResponse")
    by = resp_type.by_name
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    record = open(log, "a", encoding="utf-8", newline="\n") if log else None
    try:
        while True:
            head = inp.read(4)
            if not head:
                return 0
            if len(head) != 4:
                raise SystemExit("testee: a truncated length")
            (n,) = struct.unpack("<I", head)
            raw = inp.read(n)
            if len(raw) != n:
                raise SystemExit("testee: a truncated request")
            req = P.decode(pool, req_t, raw)
            resp = P.Value(resp_type)
            kind = req.which(0)  # the payload oneof
            fmt = req.fields.get(3, 0)
            mtype = req.fields.get(4, "")
            if kind != _PROTOBUF or fmt != _OUT_PROTOBUF or mtype not in SUPPORTED:
                why = "message type" if mtype not in SUPPORTED else "format"
                resp.set(by["skipped"], f"outside the declared subset ({why})")
                if record:
                    binary = kind == _PROTOBUF and fmt == _OUT_PROTOBUF
                    record.write(json.dumps({"skip": why, "type": mtype, "binary": binary}) + "\n")
            else:
                try:
                    value = P.decode(pool, mtype, req.fields.get(1, b""))
                except P.ProtoError as exc:
                    resp.set(by["parse_error"], str(exc))
                else:
                    try:
                        resp.set(by["protobuf_payload"], P.encode(pool, value))
                    except P.ProtoError as exc:
                        resp.set(by["serialize_error"], str(exc))
                if record:
                    record.write(json.dumps({"answered": mtype}) + "\n")
            body = P.encode(pool, resp)
            out.write(struct.pack("<I", len(body)) + body)
            out.flush()
    finally:
        if record:
            record.close()


def build(d: str) -> int:
    src = os.path.join(d, "src")
    if not os.path.isdir(os.path.join(src, ".git")):
        r = subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", TAG, REPO, src])
        if r.returncode:
            return r.returncode
    head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.stdout.strip() != PIN:
        print(
            f"protobuf checkout at {head.stdout.strip()!r}, not the pinned {PIN}", file=sys.stderr
        )
        return 1
    b = os.path.join(d, "build")
    cfg = [
        "cmake",
        "-S",
        src,
        "-B",
        b,
        "-DCMAKE_BUILD_TYPE=Release",
        "-Dprotobuf_BUILD_CONFORMANCE=ON",
        "-Dprotobuf_BUILD_TESTS=OFF",
        "-Dprotobuf_FORCE_FETCH_DEPENDENCIES=ON",
        "-Dprotobuf_INSTALL=OFF",
    ]
    if subprocess.run(cfg).returncode:
        return 1
    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "2")
    return subprocess.run(
        ["cmake", "--build", b, "--target", "conformance_test_runner", "-j", jobs]
    ).returncode


def run(d: str) -> int:
    runner = os.path.join(d, "build", "conformance_test_runner")
    src = os.path.join(d, "src")
    if not os.access(runner, os.X_OK):
        print(
            f"FAIL: no conformance_test_runner under {d}/build (run --build first)", file=sys.stderr
        )
        return 1
    log = os.path.join(d, "testee.jsonl")
    if os.path.exists(log):
        os.remove(log)
    wrapper = os.path.join(d, "testee.sh")
    with open(wrapper, "w", newline="\n") as fh:
        fh.write(
            f'#!/bin/sh\nexec "{sys.executable}" "{os.path.abspath(__file__)}" --testee "{src}" --log "{log}"\n'
        )
    os.chmod(wrapper, 0o755)
    empty = os.path.join(d, "failure_list.txt")
    open(empty, "w", newline="\n").close()
    try:
        done = subprocess.run(
            [runner, "--failure_list", empty, "--text_format_failure_list", empty, wrapper],
            capture_output=True,
            timeout=3600,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL: the runner did not complete: {exc}", file=sys.stderr)
        return 1
    text = done.stderr.decode("utf-8", "replace") + done.stdout.decode("utf-8", "replace")
    summaries = re.findall(
        r"CONFORMANCE SUITE (PASSED|FAILED): (\d+) successes, (\d+) skipped, (\d+) expected failures, (\d+) unexpected failures",
        text,
    )
    errors = [ln for ln in text.splitlines() if ln.startswith("ERROR")]
    for ln in errors[:40]:
        print(ln[:400])
    answered = skipped_binary = 0
    if os.path.exists(log):
        with open(log, encoding="utf-8") as fh:
            for ln in fh:
                rec = json.loads(ln)
                answered += "answered" in rec
                skipped_binary += bool(rec.get("binary") and rec.get("skip") != "message type")
    ok = (
        done.returncode == 0
        and summaries
        and all(s[0] == "PASSED" and s[3] == "0" and s[4] == "0" for s in summaries)
        and skipped_binary == 0
        and answered >= MIN_BINARY
    )
    for s in summaries:
        print(
            f"suite: {s[0]}, {s[1]} successes, {s[2]} skipped, {s[3]} expected, {s[4]} unexpected failures"
        )
    print(
        f"binary requests answered by the codec: {answered}; binary requests skipped: {skipped_binary}"
    )
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def differential(d: str, cases: int = 3000) -> int:
    sys.path.insert(0, _repo_root())
    import random

    from bcir.formats import protobuf as P

    try:
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
        from google.protobuf.message import DecodeError
    except ImportError:
        print("FAIL: the protobuf package (upb) is not importable", file=sys.stderr)
        return 1
    src = os.path.join(d, "src")
    protoc = os.path.join(d, "build", "protoc")
    desc = os.path.join(d, "messages.desc")
    files = list(SUPPORTED.values())
    r = subprocess.run(
        [
            protoc,
            f"--proto_path={os.path.join(src, 'src')}",
            f"--proto_path={src}",
            "--include_imports",
            f"--descriptor_set_out={desc}",
            *files,
        ],
        capture_output=True,
    )
    if r.returncode:
        print("FAIL: protoc:", r.stderr.decode("utf-8", "replace"), file=sys.stderr)
        return 1
    fds = descriptor_pb2.FileDescriptorSet()
    with open(desc, "rb") as fh:
        fds.ParseFromString(fh.read())
    upb_pool = descriptor_pool.DescriptorPool()
    for fd in fds.file:
        upb_pool.Add(fd)
    pool = P.Pool.from_paths([os.path.join(src, "src"), src])
    for path in files:
        pool.add(path)
    rng = random.Random(37)
    stats = {"both": 0, "neither": 0}
    for k in range(cases):
        name = rng.choice(sorted(SUPPORTED))
        cls = message_factory.GetMessageClass(upb_pool.FindMessageTypeByName(name))
        seed = _random_upb(cls(), rng, 0)
        raw = bytearray(seed.SerializeToString())
        if raw and rng.random() < 0.7:
            for _ in range(rng.randint(1, 3)):
                i = rng.randrange(len(raw))
                raw[i] = rng.choice([0, 1, 0x7F, 0x80, 0xFF, 0x0B, 0x0C, rng.randrange(256)])
        raw = bytes(raw)
        theirs = cls()
        try:
            theirs.ParseFromString(raw)
            ok_theirs = theirs.IsInitialized()
        except DecodeError:
            ok_theirs = False
        notes: list = []
        try:
            ours = P.decode(pool, name, raw, notes=notes)
            ok_ours = True
        except P.ProtoError as exc:
            ok_ours, why = False, str(exc)
        if ok_theirs != ok_ours:
            print(
                f"FAIL: case {k} {name}: upb {'accepts' if ok_theirs else 'refuses'}, this "
                f"{'accepts' if ok_ours else 'refuses (' + why + ')'}: {raw.hex()}"
            )
            return 1
        if not ok_ours:
            stats["neither"] += 1
            continue
        if notes:
            # a corner where C++ and upb differ (DIVERGENCES): the verdicts agreed; the values
            # follow C++ here, so they are not compared with upb's
            for n in set(notes):
                stats[n] = stats.get(n, 0) + 1
            continue
        back = cls()
        try:
            back.ParseFromString(P.encode(pool, ours))
        except DecodeError:
            print(f"FAIL: case {k} {name}: upb refuses this codec's encoding of: {raw.hex()}")
            return 1
        # compared as upb's deterministic encodings: message equality calls a NaN unequal to itself
        if back.SerializeToString(deterministic=True) != theirs.SerializeToString(
            deterministic=True
        ):
            print(f"FAIL: case {k} {name}: upb reads this encoding differently: {raw.hex()}")
            return 1
        # compared as deterministic encodings: Value equality calls a NaN unequal to itself
        mine = P.encode(pool, ours, deterministic=True)
        again = P.decode(pool, name, theirs.SerializeToString())
        if P.encode(pool, again, deterministic=True) != mine:
            print(f"FAIL: case {k} {name}: this reads upb's encoding differently: {raw.hex()}")
            return 1
        stats["both"] += 1
    print(
        f"differential: {cases} cases, {stats['both']} accepted by both, {stats['neither']} refused by both"
    )
    for n in DIVERGENCES:
        print(f"  declared divergence {n}: {stats.get(n, 0)} cases (verdicts agreed)")
    ok = stats["both"] > cases // 10 and stats["neither"] > cases // 10
    print("PASS" if ok else "FAIL (too few cases on one side)")
    return 0 if ok else 1


def _random_upb(msg, rng, depth: int):
    """A random value of `msg`'s type, filled through upb's own API (so it is a valid one)."""
    d = msg.DESCRIPTOR
    for f in d.fields:
        if rng.random() < 0.6:
            continue
        try:
            _fill(msg, f, rng, depth)
        except (ValueError, TypeError):
            pass
    for f in d.fields:
        if f.is_required and not msg.HasField(f.name):
            _fill(msg, f, rng, depth)
    return msg


def _scalar(f, rng):
    from google.protobuf.descriptor import FieldDescriptor as F

    t = f.type
    if t in (F.TYPE_INT32, F.TYPE_SINT32, F.TYPE_SFIXED32):
        return rng.choice(
            [0, -1, 1, 150, -(1 << 31), (1 << 31) - 1, rng.randint(-(1 << 31), (1 << 31) - 1)]
        )
    if t in (F.TYPE_INT64, F.TYPE_SINT64, F.TYPE_SFIXED64):
        return rng.choice(
            [0, -1, -(1 << 63), (1 << 63) - 1, rng.randint(-(1 << 63), (1 << 63) - 1)]
        )
    if t in (F.TYPE_UINT32, F.TYPE_FIXED32):
        return rng.choice([0, 1, (1 << 32) - 1, rng.randint(0, (1 << 32) - 1)])
    if t in (F.TYPE_UINT64, F.TYPE_FIXED64):
        return rng.choice([0, 1, (1 << 64) - 1, rng.randint(0, (1 << 64) - 1)])
    if t == F.TYPE_BOOL:
        return rng.random() < 0.5
    if t in (F.TYPE_FLOAT, F.TYPE_DOUBLE):
        return rng.choice([0.0, -0.0, 1.5, -2.25, float("inf"), 1e-30])
    if t == F.TYPE_STRING:
        return "".join(rng.choice("ab\u00e9\u6c34") for _ in range(rng.randint(0, 6)))
    if t == F.TYPE_BYTES:
        return bytes(rng.randrange(256) for _ in range(rng.randint(0, 6)))
    if t == F.TYPE_ENUM:
        return rng.choice([v.number for v in f.enum_type.values])
    raise TypeError(t)


def _fill(msg, f, rng, depth: int):
    from google.protobuf.descriptor import FieldDescriptor as F

    is_msg = f.type in (F.TYPE_MESSAGE, F.TYPE_GROUP)
    if f.message_type is not None and f.message_type.GetOptions().map_entry:
        kf, vf = f.message_type.fields_by_name["key"], f.message_type.fields_by_name["value"]
        target = getattr(msg, f.name)
        for _ in range(rng.randint(0, 3)):
            key = _scalar(kf, rng)
            if vf.type == F.TYPE_MESSAGE:
                if depth < 3:
                    _random_upb(target[key], rng, depth + 1)
            else:
                target[key] = _scalar(vf, rng)
        return
    if f.is_repeated:
        target = getattr(msg, f.name)
        for _ in range(rng.randint(0, 3)):
            if is_msg:
                if depth < 3:
                    _random_upb(target.add(), rng, depth + 1)
            else:
                target.append(_scalar(f, rng))
        return
    if is_msg:
        if depth < 3:
            _random_upb(getattr(msg, f.name), rng, depth + 1)
        return
    setattr(msg, f.name, _scalar(f, rng))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", metavar="DIR")
    g.add_argument("--run", metavar="DIR")
    g.add_argument("--testee", metavar="SRC")
    g.add_argument("--differential", metavar="DIR")
    ap.add_argument("--log")
    a = ap.parse_args(argv)
    if a.testee:
        return testee(a.testee, a.log)
    if a.build:
        return build(a.build)
    if a.differential:
        return differential(a.differential)
    return run(a.run)


if __name__ == "__main__":
    sys.exit(main())
