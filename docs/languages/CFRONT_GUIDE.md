# BCIR C Frontend — User Guide (`bcir-cfront`)

`bcir-cfront` is the C-frontend driver: it compiles a useful subset of C23 through the BCIR claim
graph, verifies the result against the R1–R18 laws, emits behaviour-equivalent C, and reports
Clang-style diagnostics. What it cannot yet compile, it cleanly hands off (the LLVM-backend fallback
contract) — so it behaves like a *verified-subset* compiler, not a research toy.

This guide is the practical quickstart + capability/limits reference. For the numbers (test counts,
coverage) see [`STATUS.md`](../STATUS.md); for where it sits in the project, the
[master roadmap](../BCIR_MASTER_ROADMAP.md); for the Clang comparison, [`CLANG_COMPARISON.md`](../research/CLANG_COMPARISON.md).

## Quickstart

```sh
# compile a file (verified C + R1–R18 status to stdout)
python -m bcir.frontends.cfront hello.c

# syntax/semantic check only — Clang-style diagnostics, no output
python -m bcir.frontends.cfront -fsyntax-only hello.c

# machine-readable diagnostics (for editors / CI)
python -m bcir.frontends.cfront --emit-json hello.c

# lay the types out for another target ABI
python -m bcir.frontends.cfront --target x86_64-windows hello.c

# graceful degradation: report a fallback-to-LLVM signal instead of erroring out
python -m bcir.frontends.cfront --fallback hello.c
```

The driver lives in [`bcir/frontends/cfront/__main__.py`](../../bcir/frontends/cfront/__main__.py); the
library entry points are `compile_unit`, `diagnose`, and `compile_with_fallback`.

## Command-line options

| Option | Meaning |
| --- | --- |
| `-I <dir>` | add a `#include` search-path directory (repeatable; the source's own dir is always searched) |
| `-D name[=val]` | predefine an object macro (`val` defaults to 1) |
| `-U name` | undefine a predefined / `-D` macro |
| `-std=<std>` | language standard: `c23`/`c2x` (default), `c17`, `c11` |
| `-E` | preprocess only — print the expanded translation unit |
| `--target <abi>` | the target data model the unit is laid out for (default `x86_64-linux`) |
| `-fsyntax-only` | parse + check only; print diagnostics, emit no compiled output |
| `--emit-json` | print diagnostics as a machine-readable JSON array |
| `--fallback` | report a fallback-to-LLVM signal (exit 2) for unsupported constructs instead of erroring |
| `--r21 <policy>` | how a detected use-after-free / double-free (R21, LangRef §10) gates the compile: `advisory` (default; surfaced, never gates), `fallback` (route the unit to LLVM, exit 2), or `reject` (a hard verify error, exit 1) |
| `-o <file>` | write output to `<file>` instead of stdout |
| `--explain` | also print the per-function plan/explain record |
| `--selfcheck` | print the generated dual-rail self-check harness |

Exit codes: `0` clean, `1` a diagnostic (error), `2` a usage error or a fallback-to-LLVM signal.

## Diagnostics

Errors are reported in the Clang layout — a `file:line:col: severity: message` banner, the source
line, and a `^~~~` caret — with parser **error recovery** (one run reports several errors),
**fix-it** hints for missing punctuation, **`In file included from …`** frames for errors in headers,
and a `--emit-json` machine-readable form. The engine is
[`bcir/frontends/cfront/diagnostics.py`](../../bcir/frontends/cfront/diagnostics.py).

```
hello.c:2:10: error: use of undeclared identifier 'undeclared'
    return undeclared + 1;
           ^
```

## The target ABI matrix

`--target` selects the data model the frontend lays types out for
([`abi.py`](../../bcir/frontends/cfront/abi.py)). The named targets:

| Target | Data model | `long` | pointer | `long double` |
| --- | --- | --- | --- | --- |
| `x86_64-linux`, `aarch64-linux`, `riscv64-linux` | LP64 | 8 | 8 | 16 |
| `x86_64-windows` | LLP64 | 4 | 8 | 8 |
| `i386-linux` | ILP32 | 4 | 4 | 12 |

So `struct { long a; char b; }` is 16 bytes on LP64 and 8 bytes on LLP64 / ILP32. The host target's
output is validated against the host C compiler (behaviour-equivalence); a cross-target layout is not
byte-compatible with the host compiler, so its equivalence check is reported as `skip:cross-target`
(the layout is conformance-checked instead). Float math and calling conventions are delegated to the
backend.

## The LLVM-backend fallback contract

BCIR compiles the supported, fully-verified subset; for anything outside it, `--fallback` (library:
`compile_with_fallback`) returns a result whose `needs_fallback` is set and whose `fallback` names the
rejecting stage + reason — the signal for a driver to route the unit to the LLVM backend rather than
fail. Without `--fallback`, an unsupported construct is a normal diagnostic.

```
fb.c: fallback to LLVM backend: lower: a static initializer is not an integer constant expression
```

## Pointer-bounds policy (LangRef §4)

What the compiler does with every array / pointer indexing, normatively:

- **Recoverable extent → checked.** A local or static array with a known declared shape, and a
  `malloc`/`calloc` pointer whose element count is recoverable (a stable count variable, or a
  side-effect-free count expression snapshotted once into a hidden immutable local at the
  allocation), promote from `assumed_safe` to **`masked`**: the emit carries
  `a[BCIR_CHK(rid, i, N, "<func>:<array>")]`. In-bounds the guard is transparent
  (behaviour-identical to the raw access); out-of-bounds it quarantines — the weak default handler
  records the provenance (site, index, extent) into a ring readable via `bcir_quarantine_report`
  and aborts fail-fast, while a strong override (the debugger / ML-layer seam) may record and
  recover through the decide-audit ring.
- **Not recoverable → `assumed_safe` (trusted).** A pointer parameter without a provable bound, a
  struct-member array (today), and an MMIO register access stay unguarded — zero overhead, trusted
  to land in their allocation.
- **Never fabricated.** BCIR does not invent a bound it cannot recover — there is no silent
  "proof"; an unprovable case stays trusted or routes to the LLVM backend under `--fallback`.

Both rails promote identically (the R13 digest includes the bounds decision, so a one-rail split is
a hard test failure), and `bcir-cc --emit-c` output containing a masked access is self-contained:
it pulls in `bcir_quarantine.h` and compiles + links against `runtime/c/bcir_quarantine.c`.

## Pointer-lifetime policy (R21, LangRef §10)

The frontend stamps lifetime events on `malloc`/`calloc` (alloc) and `free` (free), so the R21 law
catches a use-after-free / double-free a C program would otherwise leave as UB. By default this is
**advisory** — surfaced (e.g. via `--emit-claimgraph` / the oracle's `lifetime_diagnostics`) but never
gating the compile, so the supported corpus and the UB-free fuzzer are undisturbed. The `--r21` policy
promotes it to a verdict:

- `--r21=advisory` (default) — detect + surface only.
- `--r21=fallback` — a detected UAF/double-free routes the unit to the LLVM backend (exit 2), like the
  `--fallback` contract.
- `--r21=reject` — a detected UAF/double-free is a hard verify error (exit 1).

The Python oracle (`bcir-cfront`) and the C twin (`bcir-cc`) draw the **same exit code** for the same
input under the same policy; the cross-rail exit-code parity is gated in `tools/c/check_runtime.sh`.

```
uaf.c: lifetime error: R21 f: use-after-free of RID 102 (freed and not re-allocated)
```

## Timing annotations (R19/R20, PORT-3)

A statement's claims take a timing from the C23 attribute `[[bcir::timing(field = value, ...)]]` (also
`__bcir__` and `__timing__`), which the timing laws R19 (synchronous timing) and R20 (clock-domain crossing) read:
every claim the statement lowers carries it, the claims of a block's statements and of a control statement's
condition, body and step among them. Both rails answer `__has_c_attribute(bcir::timing)` with 1, so a unit Clang
also builds guards it:

```c
#if __has_c_attribute(bcir::timing)
#define TIMED(...) [[bcir::timing(__VA_ARGS__)]]
#else
#define TIMED(...)
#endif

uint32_t g;
uint32_t poll(uint32_t x) {
  TIMED(clock_domain = "rtc", latency_cycles = 2) g = x;
  uint32_t y;
  TIMED(clock_domain = "cpu", sync_type = "mixed") y = g;   /* synchronized: no R20 */
  return y;
}
```

| field | value |
|---|---|
| `clock_domain`, `power_domain`, `sync_type` | one string literal of at most 63 letters, digits, `_`, `.` and `-` |
| `latency_cycles`, `min_throughput_q16`, `clock_frequency_mhz`, `setup_hold_margin` | an integer constant expression of 64 bits |
| `critical_path` | 0 or 1 |

Each field is named at most once; one it does not name keeps the model's default. R19 refuses an unknown
`sync_type`, a negative latency, margin or clock, a synchronous claim with no positive clock, and a margin past a
positive latency. R20 refuses a claim that reads, from another named clock domain, a RID the last claim to write it
wrote, unless it is synchronized (`sync_type = "mixed"`, or a barriered hazard). Both are in the verdict on both
rails: `bcir-cc` refuses the unit, naming the law and the claim in the oracle's words.

```
poll.c: verify error: R20: claim 1001: reads RID 101 from clock domain 'rtc' into 'cpu' without a synchronizer (declare sync_type='mixed' or a barriered hazard) -- an unguarded clock-domain crossing
```

R20 follows the claim graph's resources, function by function, as the oracle defines it: a crossing through a
global between two functions, or through memory a pointer reaches (a device register), is not one it sees. A timing
leads a statement; before a declaration, a function, a member, a label, a `case`, a `default` or a null statement it
is refused (`a timing annotation leads a statement`), and so is one inside a statement another annotates.

## Inline assembly (ASM1)

GNU inline assembly — `asm` / `__asm__`, basic and extended — is modeled as an **ISA-neutral trusted
opaque effect edge**, exactly like the `c.call.libm.void:` external-effect family. It is **not
interpreted**: the assembly *template* is opaque and trusted, and BCIR owns only the **calling side** —
the operand binding, the constraints, the clobber declaration, and the ordering semantics.

```c
asm("nop");                                    // basic — implicitly volatile
asm volatile("" ::: "memory");                 // a compiler ordering barrier
asm("" : "=r"(out) : "r"(in));                 // extended: outputs : inputs : clobbers
asm("" : [o]"=r"(out) : [i]"r"(in) : "cc");    // symbolic names + a clobber
```

- **Verbatim, ISA-neutral pass-through.** The template + per-operand constraints + clobber list are
  re-emitted unchanged as a GNU statement, in the reserved `__asm__` / `__volatile__` spellings so the
  output is valid even under `-std=c11 -pedantic`. The same asm therefore compiles on whatever target the
  C compiler targets — no per-ISA logic in this slice.
- **BCIR owns the calling side.** Each lowers to a `c.asm:` (or `c.asm.volatile:`) claim whose **read**
  operands are the input values (plus any `"+"` read-write output lvalue read) and whose **written**
  operands are the output lvalues — so the alias/effect/verify machinery sees the real footprint. Output
  operands must be scalar local variables in this slice (a member / array / deref / bitfield / MMIO output
  lvalue is a follow-on).
- **Off the legality value-path.** The asm edge computes no verified value and emits no R-law verdict — it
  is a trusted opaque effect, like a `c.call.libm` edge.
- **Side-effect + barrier ordering.** A `volatile` asm (and a *basic* asm, which is implicitly volatile) is
  a side-effecting edge that is **never dead-code-eliminated**, even with unused outputs: the emit walks the
  claim graph in source order and never reorders or drops a claim. A `"memory"`-clobber or `volatile` asm
  additionally carries the `barriered` hazard — an **ordering fence** that is never reordered or fused
  across.
- **Deferred.** `asm goto` (label operands) is parsed for grammar completeness but rejected with an honest
  diagnostic. Kernel interrupt entry does not weaken this rule: the MLIR rail uses the dedicated,
  typed `bcir.interrupt_trampoline` module-assembly op for the normal x86 entry/`iretq` shim, while
  the verified C rail contains only the handler body. Per-ISA *semantic* modeling (port-I/O
  intrinsics, hardware barriers) is **ASM2 / ASM3**, not this slice — here raw inline asm is a
  trusted, re-emitted-verbatim edge.

## Port-mapped I/O (ASM2)

Unlike raw inline asm, port I/O has *known* semantics, so BCIR models the six intrinsics as a **typed
port-access trusted edge** — not an opaque template. Each is an ordinary **CALL expression** (no new
syntax), recognized at lowering like the `<math.h>` family:

```c
unsigned v = inb(0x60);            // read  u8  from an I/O port  -> inw -> u16, inl -> u32
outb(value, 0x60);                 // write u8  to an I/O port    -> outw, outl (u16/u32)
```

- **Six intrinsics.** Reads return the value — `inb`→`u8`, `inw`→`u16`, `inl`→`u32`; writes are `void` —
  `outb`/`outw`/`outl`. The `port` is conceptually a `u16` I/O-port address.
- **The Linux `out*(value, port)` convention.** The written **value is the first argument** and the **port
  is the second** (matching `<asm/io.h>`). Some headers use the reverse order — the convention is pinned
  here and tested, so a reversed call would fail rather than silently miscompile.
- **Typed, isolated, barriered edge.** Each lowers to a `c.portio.in.{b,w,l}:` / `c.portio.out.{b,w,l}:`
  claim carrying the access **width + direction** in the op suffix (the IR records "a width-1 port read",
  not an opaque blob). The access is **isolated** under the I/O address space — it reads/writes a dedicated
  `__ioport` resource in the **MMIO domain**, so a port access can never alias a normal-memory RID — and is
  **`barriered`** (volatile + ordered): two port ops share that resource, so they never reorder, fuse, or
  eliminate. It is **off the legality value-path** (a trusted effect, no R-law verdict), exactly like the
  inline-asm and `c.call.libm` edges.
- **Per-`--target` emit (ISA-neutral IR, per-ISA realization).** Port I/O exists **only on x86** (the
  `in`/`out` instructions). For an **x86 target** (`x86_64-linux` / `i386-linux` / `x86_64-windows`) the
  edge emits the real instruction as a GNU `__asm__ __volatile__`, reusing the ASM1 trusted-edge + barrier
  machinery and the standard `<asm/io.h>` operand constraints (`"=a"`/`"a"` accumulator, `"Nd"`
  immediate-or-`dx` port):

  ```c
  __asm__ __volatile__ ("inb %w1, %b0" : "=a" (v) : "Nd" (port));        // inb (inw %w0, inl %k0)
  __asm__ __volatile__ ("outb %b0, %w1" :  : "a" (value), "Nd" (port));  // outb (outw %w0, outl %k0)
  ```

  For a **non-x86 target** (`aarch64-linux` / `riscv64-linux`) port I/O is genuinely **unsupported** —
  these ISAs have no port I/O, only MMIO — so the emit raises an honest `CLowerError` (*"port-mapped I/O
  (inb) requires an x86 target; aarch64-linux has no port I/O — use MMIO"*) that routes the unit to the
  LLVM fallback (the established honest-depth pattern).
- **Privileged-execution honest boundary (assemble-only).** Executing `in`/`out` from userspace **traps**
  — it needs `iopl`/`ioperm` + ring-0. So the emitted asm is verified by **assembling** it (`gcc -c` /
  `clang -c`, `-std=c11 -pedantic`) — proving it is valid x86 the toolchain accepts — and is **never linked
  or run**. That is the honest seam: the emitted instruction is real and assembles; execution is privileged
  and gated, like the SYCL device path.
- **Deferred.** String/block I/O (`insb`/`outsb` …), the paused `*_p` variants (`inb_p`/`outb_p`), and any
  non-integer port/value are out of this slice (a non-integer port or value is an honest diagnostic).

> **Python-rail-only (C-twin gap).** Inline asm (ASM1) and port-mapped I/O (ASM2) are a **Python-frontend-only**
> feature today: the C twin (`runtime/c/bcir_cfront.c`) does **not** parse inline assembly or port I/O at all.
> So H1's C-twin sanitizer / fuzz sweep — the malformed-input robustness coverage the rest of the C subset gets
> — does **not** reach `_asm_stmt` / `_portio`. That robustness is instead covered on the Python rail by the
> dedicated red-team `bcir/tests/test_cfront_asm_portio_redteam.py`, which feeds malformed / adversarial asm +
> portio snippets through `compile_unit` / `diagnose` and asserts each one either lowers cleanly or raises a
> clean cfront diagnostic (`CParseError` / `CLexError` / `CPPError` / `CLowerError`), never an uncaught internal
> Python exception. (The cfront fuzz corruptor `cfuzz.py` likewise has no asm/portio vocabulary — extending it
> is a follow-up; the red-team is the primary robustness gate for these paths.)

## Hardware barriers (ASM3)

The memory-fence intrinsic was already a recognized `barriered` claim; ASM3 deepens it the same way ASM2
deepened raw asm into typed port I/O — **typed fence kinds** plus **real per-ISA assembly emit behind
`--target`**. Each fence is an ordinary **CALL expression** (no new syntax), recognized at lowering like the
atomic / port-I/O families:

```c
__sync_synchronize();              // full (seq_cst) fence  -> c.fence
atomic_thread_fence(5);            // C11 <stdatomic.h>, full fence -> c.fence
_mm_mfence();                      // x86-conventional full  fence -> c.fence
_mm_lfence();                      //                   load (acquire) fence -> c.fence.acquire
_mm_sfence();                      //                   store (release) fence -> c.fence.release
```

- **Recognized intrinsics + kinds.** `__sync_synchronize`, the GCC/Clang `__atomic_thread_fence`, and the
  C11 `<stdatomic.h>` `atomic_thread_fence` (newly recognized) are **full (seq_cst)** fences; the
  x86-conventional `_mm_mfence` is also full, `_mm_lfence` is the **load (acquire)** fence, and `_mm_sfence`
  is the **store (release)** fence. The kind is read off the intrinsic **name** — no `memory_order` argument
  is parsed (those constants are not part of this subset).
- **Backward-compatible op strings.** The **full** fence keeps the existing op string **`c.fence`** — so the
  existing `__atomic_thread_fence` / `__sync_synchronize` claims, and the Python↔C dual-rail parity digest,
  are **unchanged** (no digest/parity churn). The two lighter kinds get the new op strings **`c.fence.acquire`**
  and **`c.fence.release`**. The edge stays `Opcode.BARRIER`, `lane A`, **`barriered`** (never reordered /
  fused across), and off the legality value-path (a trusted effect, no R-law verdict) — exactly as before.
- **Per-`--target` emit (ISA-neutral IR, per-ISA realization).** The bare portable
  `__atomic_thread_fence(__ATOMIC_SEQ_CST);` is replaced by the real hardware-barrier instruction behind a
  GNU `__asm__ __volatile__ (… ::: "memory")`, keyed off `--target`. The `"memory"` clobber is the
  **required compiler-barrier half** of the fence:

  | kind | x86 | aarch64 | riscv64 |
  |------|-----|---------|---------|
  | full (`c.fence`)            | `mfence` | `dmb ish`   | `fence rw,rw` |
  | acquire (`c.fence.acquire`) | `lfence` | `dmb ishld` | `fence r,rw`  |
  | release (`c.fence.release`) | `sfence` | `dmb ishst` | `fence rw,w`  |

  ```c
  __asm__ __volatile__ ("mfence" ::: "memory");      // x86 full fence (lfence / sfence for acquire / release)
  __asm__ __volatile__ ("dmb ish" ::: "memory");     // aarch64 full fence (dmb ishld / ishst)
  __asm__ __volatile__ ("fence rw,rw" ::: "memory"); // riscv64 full fence (fence r,rw / rw,w)
  ```

  **Unlike port I/O, every ISA has a fence** — so a target *outside* the three families is **not** an
  unsupported diagnostic; it keeps the portable `__atomic_thread_fence(__ATOMIC_SEQ_CST);` as an honest
  default. All five shipping ABIs are covered by the three families, so the default is a safety net only.
- **Per-ISA assemble (host-arch-gated, carried-forward lesson).** Barriers are per-ISA and cannot be
  cross-assembled (the aarch64 CI runner has no x86 sysroot, and vice-versa). So the gate assembles each
  fence for the **host's own native arch** (`gcc -c` / `clang -c`, assemble-only) and asserts the emit
  **text** for non-native targets without assembling — real assembled coverage on every CI lane (x86 lanes
  assemble `mfence`/`lfence`/`sfence`; the aarch64 lane assembles `dmb ish`/`ishld`/`ishst`).
- **Cross-claim ordering enforcement (ASM3b) — done.** ASM3 is a frontend emit/recognition slice (typed
  fence kinds + native emit); **ASM3b** makes `barriered` *forbid* the optimizer from reordering or fusing
  **other** claims across the edge. A `barriered`-hazard claim is now a **first-class ordering edge**:
  - **No reorder across it.** `bundle._conflict` treats a barriered claim as conflicting with *every* other
    claim, so `find_bundles` / `_legal_reorder` never bundle a barriered claim and never move any claim past
    one (a hard reorder fence — independent of any data hazard).
  - **No fusion across it.** `realize.fused_candidates` **skips** the ×0.75 memory deforestation discount
    when the consumer is `barriered` **or** a shared operand was produced by a `barriered` producer — the
    fence forces the intermediate to materialize, so the producer→consumer round-trip is not elided. The
    MLIR cost model (`BCIRCostModel.h::fusedColumns`) mirrors this byte-for-byte for **R13 parity** (the
    FileCheck twin is `mlir/test/passes/cost_model_barrier.mlir`).
  - **Scope: all `barriered` claims** — memory fences (`c.fence*`), MMIO loads/stores (`Domain.MMIO`),
    port-I/O (`c.portio.*`), and volatile/`"memory"`-clobber inline asm — so real MMIO/port-I/O/asm ordering
    is enforced, not just the fence intrinsic.
  - **A structural property, not a verdict R-law.** `verify.verify_barrier_ordering(module, plan)` verifies
    a realized plan never schedules a claim across a barrier — checked **out of** the frontend verdict
    (`CompileResult.is_clean`), exactly like the R21 lifetime advisory; barriers stay off the legality
    value-path. It is a **safe no-op** on any module with no barriered claim (neither guard fires).

## What's supported

- Fixed-width and core integer types, `_Bool`/`char`, `void`, `float`/`double`/`long double`, pointers,
  arrays, `struct`/`union` (Clang-compatible layout, per target), `enum`, `typedef`. An object of an enumerated type
  has the integer type its enumeration is compatible with, as Clang gives it on the target: `unsigned int` when no
  enumerator is negative on the System V targets, `int` otherwise and on the MSVC target; the enumeration constants
  are `int` (C11 6.7.2.2p4, 6.4.4.3).
- Integer constants in every base (`0x`, `0b`, a leading `0` octal, decimal) and with every suffix C spells -- a
  `u` before or after an `l`, `L`, `ll` or `LL` -- each its exact value in its C11 6.4.4.1 type on the target
  (`0xFFFFFFFFFFFFFFFFu` is 2^64 - 1, an `unsigned long` where `long` is 64 bits and an `unsigned long long` where
  it is 32; `017` is 15, in a `#if` too). Any other run of `u`s and `l`s (`1lL`, `1uu`, `1lul`) is refused in
  Clang's words, in code and in a `#if` (`invalid suffix 'lL' on integer constant`).
- Integer constant expressions -- an enumerator's value, a case label, an array dimension (a compound literal's
  `(T[N]){...}` and a row pointer's `(*p)[N]` too), a designator, a bit-field's width, `_BitInt(N)`'s, `aligned(N)`
  and `alignas(N)` -- folded where they are parsed, in C's own types on the target, by the predicate a static's
  initializer folds with: the integer promotions and the usual arithmetic conversions (`~0u > 5` is 1, `-1 < 0u` is
  0, `-1L < 1u` is 1 where `long` is 64 bits and 0 where it is 32), `/` and `%` truncating toward zero (`-7 / 2` is
  -3, `-7 % 2` is -1), shifts, a cast to an integer type (`(uint8_t)300` is 44), `?:` in its arms' common type, and
  an operand C does not evaluate left unevaluated (`0 && 1 / 0` is 0). `sizeof` and `_Alignof` of a type-name fold
  to the target's layout of the unit's types as far as they are defined (`sizeof(struct s)`, `_Alignof(long
  double)`), and `sizeof` of a constant to its type's size (`sizeof(L'a')` is 2 on Windows). A floating constant
  cast to an integer type converts as C converts it: rounded to its own type, then truncated toward zero
  (`(int)2.75` is 2, `(int)16777217.0f` 16777216), `_Bool` whether it is nonzero. A dimension that is an integer
  constant expression (`N * 2`, `2 + 1`) makes a fixed array (C11 6.7.6.2p4) for a local, a member, a typedef, a
  parameter and a global. Case labels are compared in the switch's promoted type -- 255 and -1 are two labels on a
  `uint8_t`, one on a `uint32_t`'s 4294967295u -- and a `_BitInt(N)` is promoted to nothing. Both emits spell a
  negative constant signed (`-3`, not `-3u` or its 64-bit two's complement) and a case label past `LLONG_MAX` with
  `u`. A block that declares a stack VLA is emitted as a scope of its own, so a later `case`, a `continue` or a
  `goto` that the source keeps outside the array's scope stays outside it in the emit (CF-VLASCOPE).
- Character constants as Clang reads them on the target: a plain one an `int` of its byte as the target's plain
  `char` holds it (`'\xff'` is 255 on AArch64, where `char` is unsigned, and -1 elsewhere), a multi-character one
  its last four bytes packed big-endian (`'abcde'` is `'bcde'`); a prefixed one of its prefix's type -- `u8` an
  `unsigned char`, `u` `char16_t`, `U` `char32_t`, `L` the target's `wchar_t` (unsigned on AArch64, 16 bits and
  unsigned on Windows).
- An enumeration declared in a block: its constants and its tag end with the block, each hiding an outer name from
  its declaration on and hidden in turn by a later local (C11 6.2.1p4).
- A local, a parameter, a loop's own declaration or a block's enumerator hides a typedef name of its own to the end of
  its block (C11 6.2.1p4), and a parameter for the parameters after it: there the name starts no declaration, cast or
  `sizeof` type-name -- `T = T * 3u;` assigns, `T * x;` multiplies, `(T) - s` subtracts, `sizeof(T)` sizes the object
  -- and after the block it is the type again.
  The emitted C declares every local at the top of its function, so a local named as a typedef, a global the function
  reads or writes or a function it calls is emitted under another name (`T_2`) -- and so is a parameter or a local named
  as a name the emit spells for itself: a libc routine (`memcpy` spells every member store), `bcir_f` (the emit's name
  for `f`), a standard type name, the twin's store helper `_v`.
- A zero-length array member (`T m[0]`, GNU) or a flexible one (`T m[]`): no bytes of its own, indexed in place;
  `typedef T row[0];` names one.
- Integer + IEEE-754 floating arithmetic and comparisons, casts and the usual arithmetic conversions,
  `sizeof`/`_Alignof`, bitfields, `<math.h>` library calls.
- Functions, the call graph (R18: callee resolution, no recursion), inter-procedural summary reuse,
  function pointers — as a `typedef`'d parameter, a `struct` member (HAL dispatch table), **and as a
  local variable** (`RET (*f)(PARAMS) = fn;`, reassignable, called indirectly, return-type-signed).
  A function-pointer member of a struct-valued member (`s->in.fn(x)`, `s.in.fn(x)`) has no dispatch base of its
  own: both rails read it at its offset and call through the value (CSUB-6a).
  A pointer member steps by its pointee, `j->p++` as `j->p += 1` (CSUB-5g); of a volatile or a device's object the
  step stays refused, as a narrowing step's re-read is.
  A call through a pointer to a `void` function has no value, as a direct void call has none
  (`cb();`, `c ? cb() : (void)0`, `return cb();` in a void function). `c ? f : g` whose arms are
  function designators or function-pointer objects is a pointer to their one function type; arms that
  point to functions of different types are refused. The constant `0` compared with a pointer by `==`
  or `!=`, passed through a function pointer to a pointer parameter, or given to `free` and as
  `realloc`'s pointer is a null pointer of that type.
- Tables of function pointers, typedef'd or spelled inline (`uint32_t (*t[N])(uint32_t)`, up to three
  dimensions), local or file-scope, struct members, pointers to them (`op_t *p`, `uint32_t (**p)(uint32_t)`) and
  parameters of them; their elements read through `t[i]`, `*(t + i)` and `*p` as the function pointers they are, and
  a member read as one. A call takes any expression whose value is a function pointer: `t[i](x)`, `(*t[i])(x)`,
  `p->fn[i](x)`, `(c ? f : g)(x)`, `_Generic(...)(x)`, and `(*fp)(x)`, `(**fp)(x)` or `(*f)(x)`, whose `*` names the
  function again (C11 6.5.3.2p4). Each operator takes only the operand C allows -- a call a function pointer, `*` and
  `[]` a pointer to an object or an array, `.` a struct or union, `->` a pointer to one -- and anything else is refused
  for one reason on both rails (`called object is not a function or function pointer`, `dereference of a
  non-pointer`, `subscripted value is not an array or a pointer to an object`, ...), as is storing to or stepping a
  function (`a function designator is not an lvalue`) and `sizeof` of one.
- The unary operators as C types them, under `sizeof`, `typeof` and `_Generic` too: `+a` is `a` promoted (`sizeof(+c)`
  of a `char` is 4), `-z` and `~z` of a complex are complex, `__real__` and `__imag__` of a complex its element type
  and of a real operand its own, a bit-field operand the type of its value (`int` when narrower), `&x` a pointer to
  `x`'s type. Each takes only the operand C gives it -- `+` and `-` an arithmetic one, `~` an integer one or a complex,
  `!` a scalar -- and anything else is refused (`invalid argument type to unary expression`; a struct or union for
  the reason every operator gives). `if`, `while`, `for`, `do` and `?:` take a scalar, `switch` an integer
  (`statement requires expression of integer type`); `++` and `--` of a struct are refused as any operator's operand;
  `++(x)` is `++x`, and an array compared with 0 is the pointer it decays to. A void expression is used only where C
  discards its value -- an expression statement, `(void)e`, an operand of `,`, an arm of `?:`, a `_Generic`
  association, a statement expression's last statement, `return f();` in a void function -- and its value used
  anywhere else is refused (`the value of a void expression is used`).
- A function returning a function pointer, declared with a typedef for its return type (`op_t pick(uint32_t s);`):
  its call is that function pointer -- held, compared, selected, returned, or called at once (`pick(s)(x)`,
  `(*pick(s))(x)`) -- whether the function is defined, declared by a prototype, or reached through a pointer to it.
  A call through a function pointer returns what the function's type says: a pointer (`T *(*pf)(T *)`, so
  `*h(&v)` and `h(s)->v`), a struct whose member is read (`m(s).a`, `(*m)(s).b`, `o.mk(s).a`), or a function pointer.
  A pointer to a variadic function (`uint32_t (*g)(uint32_t, ...)`, a typedef, a member, a table of them) is declared
  and called, and a variadic function named as an arm of `?:` is a pointer to it.
- A function the unit only prototypes -- another unit defines it -- is a value as a defined one is: passed, held,
  selected, stored in a member or a table, compared, its address taken. `&f` of any function is the same pointer
  as `f`, `*&f` and `&*f` name it again, and `(&f)(x)` is the call `f(x)`. Each emit declares every function it
  names `extern` as its prototype does, a variadic one with its `...`. A function is no object: `f = g`, `f++`,
  `++f` and `f += 1` are refused (`a function designator is not an lvalue`), as `*f = v` is.
- Qualifiers below a type's top level -- what a pointer points to and each `*` under the outermost (`const char *const
  *v`, `char *restrict *`), a `const` pointer typedef (`const str_t *`), and the qualifiers of a function pointer's
  own parameters and return -- are kept: every `extern` declaration and function-pointer type the emit spells is the
  prototype's, and two function types that differ only in a qualifier are two types (`?:` of them is refused). The
  emit spells its own objects without qualifiers, so where C converts none -- `char **` passed to `const char *const
  *`, a `const T *` result -- a call casts.
- Casts to a function-pointer type -- spelled inline (`(uint32_t (*)(uint32_t))f`), through a typedef (`(op_t)f`),
  or a pointer to one (`(uint32_t (**)(uint32_t))p`) -- and `0` cast to any pointer type, the null pointer of that
  type. `_Atomic` starts a type name, and a pointer to an `_Atomic` member at its byte offset,
  `*(_Atomic T *)((char *)p + K)`, reaches the member as one atomic operation, a compound assignment and a step
  included. With the function-pointer store through a pointer to its own type, `*(R (**)(P))((char *)p + K) = f;`
  (a generic `*(void (**)(void))((char *)p + K) = (void (*)(void))f;` reads too), these are the forms each emit
  writes for a member it reaches at its byte offset, so the emit of a unit with a function-pointer or `_Atomic`
  member reads back.
- A typedef of a table of function pointers or of a pointer to one (`typedef uint32_t (*tab_t[2])(uint32_t);`, `pp_t`
  of `uint32_t (**)(uint32_t)`) as a local, a global, a parameter or a member; a compound literal of function
  pointers, called through (`(op_t[2]){f, g}[i](x)`); `__typeof__` of an element or a member that is a function
  pointer (`__typeof__(t[0])`, `__typeof__(o.fn)`); a braced function-pointer initializer (`op_t g = {f};`, `= {}`,
  C11 6.7.9p11). `( E ) = v;` and `( E ) OP= v;` of an lvalue `E`: the parentheses change nothing (6.5.1p5).
- A unit that declares a `<stdint.h>` or `<stddef.h>` name itself (`typedef unsigned long size_t;`), as freestanding
  code does.
- **Array compound literals — the full surface:** 1-D scalar (indexed `(T[]){...}[i]`, sized + zero-fill
  `(T[N]){...}`, signed-element), **multi-dimensional scalar** `(T[A][B]){...}[i][j]` (incl. an inferred
  outer dim `(T[][N]){...}` and a designated outer `{[1]=..,[0]=..}`), **1-D aggregate-element**
  `(struct P[]){...}[i].field`, and **multi-dimensional aggregate-element** `(struct P[A][B]){...}[i][j].field`.
  `sizeof` of a sized one is the array's size (C11 6.5.2.5p4), parenthesized or not (`sizeof (T[3]){...}`). A
  compound literal of a pointer or function-pointer type (`(uint32_t *){&g}`, `&(uint32_t *){&g}`, `(op_t){f}(x)`)
  is an object of its type, and `0` or `{}` in one is a null pointer.
- Local array declarations with initializers, including nested-brace multi-dim (`T a[A][B]={{..},{..}}`),
  inferred-size (`T a[]={..}`), and array-of-structs (`struct P a[N]={{..},{..}}`).
- **Computed goto** — the GNU label-as-value `&&L` (a `void *`) and the indirect `goto *p`.
- The conditional operators as C evaluates them: `?:` evaluates one arm, and `&&`/`||` their right operand
  only when the left one does not decide. An operand that can trap or change state (a division, a
  dereference, a call, a volatile read, an assignment) lowers as a branch, a pure one as a select; a
  conditional whose arms are void (`c ? f() : (void)0`, an `assert`) runs its arm for its effects.
- Members of array elements in every access form (read, store, compound assignment, increment, `&`):
  `a[i].m[j]`, `a[i].m.k`, `a[i].m.arr[j]`, on a local, global or pointer base.
- An object reached through a pointer in every access form (read, store, compound assignment, increment and
  decrement as a statement or a value, an assignment used as a value, `&`): a member through a pointer the lvalue
  loads (`h.next->v`, `n->next->v`, `s->p[i]`), an element of a pointer (`p[i]`), a dereference of any pointer value
  (`*p`, `*(p + i)`, `*&a`, `*(c ? &a : &b)`, `*p++`) and the first element of a member array (`*q->a`). A call
  through a parenthesized callee, `(fp)(x)` or `(o.fn)(x)`, is the call without the parentheses.
- The libc memory routines as external edges, opaque to R18 and linked with no flag: `<stdlib.h>`'s
  `malloc`/`calloc`/`realloc`/`aligned_alloc`/`free` and `<string.h>`'s `memcpy`/`memmove`/`memset`, each string
  routine returning its destination. A unit that defines one of these names -- before its call or after it --
  calls its own function.
- Functions declared by a prototype and defined later, or only prototyped (another unit defines them): a
  prototype may leave its parameters unnamed (`uint32_t g(uint32_t *, uint32_t);`). Each emit declares the unit's
  functions a function calls ahead of it, and a prototyped callee's `extern` declaration keeps a pointer
  parameter's `const` and spells a function-pointer parameter as C does.
- Structs and unions declared without a tag and named by a typedef (`typedef struct { ... } P;`, or only through a
  pointer, `typedef struct { ... } *PP;`), with nested anonymous members: the emit names each as C does -- by the
  typedef's name, `__typeof__(*(PP)0)`, or `__typeof__` of the member whose type it is.
- String/character literals (with prefixes), `static` locals, file-scope globals, `volatile` (MMIO). A string
  literal's element has its prefix's type (`char`, `char16_t`, `char32_t`, the target's `wchar_t`), read by `"ab"[i]`
  and `*("ab" + i)` alike; the pieces of one literal take the one prefix they carry (`"a" L"b"` is a wide literal),
  and pieces of two encodings (`u"a" U"b"`) are refused, as Clang refuses them. A plain `char` element, and
  `(char)v`, are `char` in both emits -- signed or not as the target's `char` is.
- File-scope declarations of several objects (`uint32_t a[3], b[2], *p;`, `static struct t { ... } x, y;`),
  character tables sized by their string literals (`char name[] = "bcir";`, `char name[] = ("bcir");` too), and a
  multi-dimensional global passed to a row-pointer parameter (`T (*p)[N]`, `T m[][N]`). A member of an element of a
  2-D or 3-D file-scope array of structs or unions (`gm[i][j].x`: read, stored, stepped, copied, its address
  taken) and an element of a 2-D table of pointers (`*gp[i][j]`, `gp[i][j][k]`). `*(p + i - j)` is the element
  `p + i - j` points at. A `const` global at any level (`const uint32_t k[3]`, `const char *const names[2]`), which
  both emits name through an lvalue of its unqualified type -- the emit's own objects carry no qualifiers.
- The linkable emit (`--linkable`) of the Python reference: the unit as one standalone translation unit -- its
  struct, union, enum and typedef definitions as the source spells them, in its order; every function declared
  before the globals; each global with its qualifiers and its initializer, a pointer's string literal, `&g[k]`, an
  array and a function among them as the address constants they are; and the headers its own text names (its
  copies' `<string.h>`, `<stdarg.h>`, `<stdatomic.h>`, `<complex.h>`). A global whose type is an untagged
  aggregate no typedef names is refused by name. Every function is declared and defined with the type its source
  gives it: one whose type keeps a qualifier below a parameter's or the return's top level (`const uint8_t *buf`,
  `const char *const *v`) is defined through a wrapper of the same name and type that calls the emitted function,
  `static bcir_NAME`, which spells its objects without them -- so a header declaring the function, another unit, and
  a function pointer of the source's type all meet the function's own type (CF-PARMQUALS). The wrapper's parameters
  keep the emitted function's names, but one the source names as the callee, `bcir_NAME`, which would hide it from
  the call: that one takes the first `bcir_NAME_2`, `bcir_NAME_3`, ... that no other parameter, no name the emit
  spells and no typedef name takes (`emit._wrapper_names`; the twin's `lk_param_name`). A static function is so
  wrapped only where the unit names it as a value (a function pointer, an ops table): one the unit only calls keeps
  the emit's types, since no other unit declares it, and a wrapper of it would be a function nothing names.
- File-scope initializers as a local's: nested braces, brace elision and designators for arrays of structs, rows
  and character tables, an unsized global sized by what its initializer reaches (`struct pt g[] = {1u, 2u, 3u,
  4u};` is two elements).
- `_Thread_local` globals and `static _Thread_local` locals: each thread has its own object, and both emits
  keep the storage class.
- The preprocessor: `#include`/`#embed`, conditionals, object/function-like + variadic macros, the
  predefined macros, `#line`, `_Pragma`, the standard pragmas, and the `__has_*` feature-test operators. A `#include`, `#embed`,
  `__has_include` or `__has_embed` operand written as a header name, `"..."` or `<...>`, is read as it stands, no macro
  replaced inside it; any other operand is macro-expanded and must then be one (C11 6.10.2), so `#include HDR` and
  `#include S(h.h)` read the header they compute (CF-INCLUDEX). `__has_embed` gives C23's three answers: 1 for a
  resource that holds bytes, 2 for an empty one, 0 for one not found. Both rails run one engine,
  C's rescanning rule by Prosser's hide sets (C11 6.10.3.4): a name is not re-expanded inside its own expansion
  (`#define EPERM EPERM`), a macro's result is rescanned once with what follows it and a token once passed is never
  looked at again, an argument is macro-replaced on its own before it is substituted (6.10.3.1) except as an operand
  of `#` or `##`, and an empty `##` operand is a placemarker (6.10.3.3p2). `#` keeps an argument's spacing as Clang
  and GCC keep it: one space where white space came between two tokens, none elsewhere (`S(a + b)` is `"a + b"`,
  6.10.3.2p2). An argument's prescan nests at most 63 deep (`macro expansion nesting too deep`) and one expansion
  does at most 2^22 units of work (`macro expansion is too large`), counted alike on both rails. A unit holds at
  most 65 534 macros at once, the 5 predefined ones and each `-D` included (`too many macros`, alike on both rails:
  the twin's hide sets name a macro by a 16-bit index; it had stopped at 1024, CF-MACROCAP). A
  function-like invocation may run across lines, its `(` included (6.10.3p10): the lines it spans become one, and
  blank lines keep the next line's number. An invocation left open at the end of the unit (`unterminated macro
  argument list`), a directive inside its arguments (`preprocessing directive inside macro arguments`, 6.10.3p11)
  and `__LINE__` on one of its continued lines (`__LINE__ on a continued line of a macro invocation`: neither rail
  tracks a line per token) are refused on both rails (CSUB-1). A backslash-newline keeps the line count: each line
  after a spliced one has its physical number, as Clang gives it (CF-SPLICELINE). A `__LINE__` expanded on a line a
  backslash continues, where the continuation holds it, is refused alike (`__LINE__ on a line a backslash
  continues`: Clang and GCC give one after the splice its own line); one before the splice, or reached through a
  macro named there, is the line the logical line starts on.
- The freestanding headers, built in per target when no `-I` directory supplies one: `<stdint.h>` (the least and
  max-width types; the limits and C23 widths of these and the exact-width types; `SIZE_MAX`, `PTRDIFF_MIN`/`MAX`,
  `INTPTR_*`, `UINTPTR_*`, `WCHAR_*`, `WINT_*` and `SIG_ATOMIC_*`; and the `INTn_C`/`UINTn_C`/`INTMAX_C`/`UINTMAX_C`
  macros), `<stddef.h>` (`NULL`, `offsetof`, `ptrdiff_t` and `max_align_t`; `size_t` and `wchar_t` are the front
  end's own, with or without it), `<stdbool.h>`, `<limits.h>`, `<float.h>`, `<iso646.h>`, `<stdalign.h>`
  and `<math.h>`'s `NAN`, `INFINITY`, `HUGE_VAL`/`HUGE_VALF`/`HUGE_VALL` with `isfinite`, `isnan`, `isinf`,
  `signbit` and `isnormal`. Each macro's value and type is the target's, as Clang's own header gives it (a
  `UINT16_MAX` is an `int`, C's promotion of `uint16_t`; `LONG_MAX` follows the data model; `MB_LEN_MAX` is the
  hosted C library's, 16 on glibc and 5 on MSVC; `FLT_EVAL_METHOD` is 2 on i386, whose target names the x87
  `i686` baseline, so the witnesses ask Clang with `-march=i686`: Clang 23's default for the triple, `pentium4`,
  computes in SSE2 and reports 0). `offsetof(T, m)` folds to the
  member's offset in the target's layout of `T`, a nested member or a constant subscript included
  (`offsetof(struct r, v[2])`); it refuses a type that is not a struct or union, a bit-field, a designator that is
  not a member or a constant subscript, and an incomplete struct or union. `__has_include(<stdint.h>)` is true of
  each. Left out on purpose: the `int_fastN_t` types and their limits (their widths are the C library's choice),
  `FLT_ROUNDS` (the current rounding mode, not a constant), C23's `nullptr_t` and `unreachable()` (CSUB-6), and
  the rest of `<math.h>`, whose functions are the libm edges below.
- `static_assert` and `_Static_assert` at file scope, in a block and in a struct or union's member list (C11
  6.7.10), with or without the message C23 makes optional: the condition is an integer constant expression folded as a dimension is, and a
  false one is refused at its keyword on both rails (`static assertion failed`). `true` and `false` are C23's `bool`
  constants, in code and in a constant expression (`sizeof(true)` is 1).
- `#if` and `#elif` in C's arithmetic (C11 6.10.1p4): every operand an `intmax_t` or a `uintmax_t` (64 bits), an
  integer constant unsigned where its suffix has `u` or its value is past `INTMAX_MAX`, an unsigned operand making
  the operation unsigned, `true` 1 and any other identifier 0; `?:`, the comma operator in an operand C leaves
  unevaluated, and C23's digit separators (`1'000`). A character constant reads by the target's character types,
  as Clang reads one: a plain one sign-extended where `char` is signed and a `uintmax_t` where it is not (AArch64,
  RISC-V), so `#if 'a' - 98 < 0` is false on AArch64; `u8`, `u` and `U` ones unsigned; an `L` one by `wchar_t`. A
  form C leaves undefined in an evaluated operand -- a signed overflow, a division by zero, a shift by a negative
  count or by 64 or more, a negative value shifted left, a comma operator -- is refused, as is a malformed
  expression, a constant no type holds and a character constant outside what both rails read (an escape past its
  code unit, a universal character name, an escape C does not define, a source character past ASCII, more than one
  character behind a prefix); an operand C leaves unevaluated refuses for none of the operators' reasons. A `#if`
  holds at most 512 tokens of at most 63 characters, nested at most 63 deep.
- An array parameter of a function-pointer type -- in a typedef, a member or an inline declarator, `typedef int
  (*fetch_fn)(const uint8_t digest[32], size_t n);` -- is a pointer to its element (C11 6.7.6.3p7), as a definition's
  array parameter is (CSUB-2a).
- `_Alignas(N)` / `alignas(N)` on an object (C11 6.7.5) -- a local, each declarator off one specifier, a block static,
  a file-scope object of any storage class -- with the strictest of several specifiers. Each emit spells it on the
  object's declaration: the function-level emit a block object's, the linkable emit a global's (CSUB-2a).
- A string literal as an entry of a static's image -- `static const char *const names[] = {"ok", "size"};` in a
  block, a pointer member of a static table's records, a scalar static: the address of its array, an address constant
  (C11 6.6p9). Both rails spell each entry by one canonical spelling, every code unit past printable ASCII, and `"`,
  `\` and `?`, an octal escape, so no trigraph reaches a C11 build (CSUB-2b).
- An untagged struct or union a block declaration defines -- `static const struct { uint16_t bit; uint16_t w; } t[]
  = {...};`, automatic or static, several declarators, a `for` declaration's. Each emit opens the function with a
  typedef of it, `typedef struct { ... } __bcir_anonN;`, and names the type by it (CSUB-2b).
- A pointer member of an array element -- `order[i].name`, `d->notes[i].message`, `set->slots[i].name.s` -- as a
  value of its pointer type: compared, passed, subscripted, dereferenced, followed with `->`, stored, and stored and
  stepped through. Its address is a `T **` (CSUB-2c).
- An element of a pointer to structs reached through a loaded pointer -- `&set->slots[j]`, `s->slots[j].id++`,
  `x = (s->slots[j].id += v)`, `&s->slots[j].id`, `s->rows[j].buf[1] = v` -- its address a pointer to the struct
  (CSUB-2e).
- A member through an object's own address, `(&v)->m` -- as a macro writes it over an object, `bcir_kplan.c`'s
  `MS_OP(&v, i)` -- which is `v.m`, of a local, an element, a global's element, a member or a device member; and
  `(&*p)->m`, which is `p->m`. A parenthesized operand of `&` or `*`, `&(x)`, `&(s.m[1])`, `*(p)`, is the operand
  itself, at any depth of parentheses (CSUB-2e).
- A pointer assigned as a value -- a member (`!(t->pieces = alloc(n))`), an element of an array of pointers, of
  function pointers or through a `T **` (`r = (v[1] = x)`), a dereferenced `T **` (`*low = *high = &absent`), a
  function-pointer member -- stored, then reloaded, as a scalar is. A pointer's compound assignment as a value, `(t->p
  += 1)`, stays refused on both rails as a follow-on (CSUB-2e).
- C23's checked arithmetic, `<stdckdint.h>`'s `ckd_add`, `ckd_sub` and `ckd_mul`, as the overflow builtins Clang and
  GCC define them to be: a `bool`, true when the mathematical result does not fit `*r`, which takes it wrapped. A
  result through a pointer to volatile storage is a follow-on (CSUB-3).
- C23's bit utilities, `<stdbit.h>`, one text on both rails for the target:
  - the version and the endian macros;
  - the fourteen typed functions of each standard unsigned type, `static inline` functions over the integer builtins
    (`bit_ceil` of a value whose ceiling the type cannot hold is 0);
  - each type-generic form a `_Generic` of them, so an argument of a signed, `bool`, floating or pointer type names
    no association, as C23 7.18.1p3 leaves it out (CSUB-3).

  A unit that includes the header defines the seventy functions, as glibc's does.
- The hosted profile: `<stdio.h>`, `<stdlib.h>`, `<errno.h>`, `<time.h>` and `<inttypes.h>` as the target's C library
  declares them, each call a typed external edge the host linker resolves. A `FILE` is the library's: only a pointer
  to one. POSIX's `fileno`, `fdopen`, `mkstemp` and `clock_gettime` are declared on Linux alone (CSUB-5).
- POSIX's `<unistd.h>` on Linux (`close`, `fsync`, `read`, `write`, `unlink`, `getpid`, `fork`, `_exit`); on Windows
  it is read as nothing. `<string.h>`'s writes (`strcpy`, `strncpy`, `strcat`, `strncat`, `strtok`) and `<ctype.h>`'s
  functions are libc edges recognized by name; the artifact includes the library's headers for them, since a library
  may define a function as a macro too (CSUB-5c).
- A `for` init's comma expression, and a cast to a pointer type as a base: `((char *)b)[len] = 0`,
  `((struct P *)v)->a` (CSUB-5c).
- C11's atomics API: `<stdatomic.h>`'s lock-free macros, `ATOMIC_FLAG_INIT` and `kill_dependency`; and each generic's
  explicit-order form, of constant memory orders the operation takes (C11 7.17.7), lowered as its implicit form with
  the orders as the claim's immediates. A variable order is a follow-on (CSUB-4).
- `atomic_flag` and its operations, both forms: a one-byte flag the emit names by its typedef, the compiler's own
  (CSUB-5d).
- A call of a function with a prototype passes as many arguments as it has parameters, and at least as many where it
  ends in `...` -- through a definition, a prototype, a function-pointer object, a member, a table element or a
  select alike; any other count is refused in Clang's words (CF-ARGC).
- The `<string.h>` reads -- `memcmp`, `strcmp`, `strncmp`, `memchr`, `strchr`, `strrchr`, `strstr` and `strlen`
  (freestanding since C23) -- as libc edges beside `memcpy`, `memmove` and `memset`: called verbatim, opaque to R18,
  each typed by its declared result; the linkable artifact includes `<string.h>` for them (CSUB-5).
- An object through a loaded pointer, as through a named one: the address of a member of the struct it reaches
  (`&s->t->arena`, `&s->t->name`, `&s->t->arr[i]`, `&s->t->m[i][j]`, a volatile member's a pointer to volatile) and of
  a pointer element (`&s->pp[j]`, a `T **`); a member array's element stored, compound-assigned, assigned as a value
  and stepped (`s->t->arr[i]++`), an `_Atomic` one atomically (CSUB-2e).
- A for-step is a statement, as a block's are: a store to a member, an element or through a pointer (`t->p += 1`,
  `a[i] = 0, i++`, `*pp += 1`), stored once with no reload. `( E ) OP= v` with its redundant parentheses is `E OP= v`
  as a step piece too, and as an unbraced statement after a condition, `else` or `do` (CF-STEP).
- A struct or union member of an array element -- `set->slots[j].name = name`, `width(d->notes[i].span)`, `return
  t[i].sp;`, `&t[i].sp` -- the aggregate value, read, stored, copied, passed, returned and addressed (CSUB-2c).
- A pointer-to-array member `T (*m)[N]` -- `bcir_cir.h`'s `char (*calls)[BCIR_CIR_NAME]` -- a pointer to a row of N
  scalars: `p->m[k][j]` read, stored, stepped and addressed, `sizeof *p->m` the row, and the pointer tested, copied,
  taken from a two-dimensional array and passed to a row-pointer parameter (CSUB-2d).
- A two-dimensional member array of scalars used as a value -- `memcpy(blk, m.params, pl)` of a `char params[16][64]`
  -- the pointer to its first row, the `T (*)[N]` such a member is: cast, compared, copied from, passed and stored;
  and a cast to that type, `(char (*)[64])(void *)blk`, whose value is stored, passed and compared (CSUB-2f).
- A struct or union a prototyped callee returns -- `c = admit(buf, n)`, `mk(x).b`, `sum(mk(x))` -- the aggregate
  value, as a defined callee's is; and `->` or `[]` after a pointer one returns, `mkp(x)->a` (CSUB-2). A prototype
  whose return is qualified at its top level, `const uint32_t g(void);`, keeps the qualifier in the emit's
  declaration, which Clang compares with the source's.
- The pointer an element of a member array of pointers holds, subscripted -- `j->pa[k][i] = v` of `uint16_t *pa[2]`
  (`bcir_tensor.c`), as `v[k][i]` of a local `T *v[N]` is: read, stored, compound-assigned, stepped, assigned as a
  value and addressed, of a two-dimensional member array, through a loaded pointer and of a union. A `T **`
  member's or element's pointer is subscripted in turn (`s.p[0][1]`, `s.pa[k][i][j]`), and `(*q)->m`, `(*q)->a[i]`
  through a dereferenced `T **` are a member of the struct `*q` points at, in every position (CSUB-2).
- A row of scalars used as a value -- `strcmp(keys[i], k)`, `f(p->calls[k])`, `fsub(a, p[1], p[0])` of a `gf p[4]`,
  `s.m[k]`, `a[i].m[j]` -- the pointer to its first element, `&m[k][0]`: passed, assigned, chosen, stepped, compared,
  sized and dereferenced (`*m[k]`, `*(m[k] + i)`); of locals, statics, globals, VLAs, parameters, members and the row a
  pointer-to-array member points at (CSUB-2d).
- An array member of scalars of an array element used as a value -- `strcmp(chs[i].name, chs[j].name)`,
  `f(p[k].w)`, `fixed(f->qcasts[k].type, ...)` -- the pointer to its first element, `&a[i].m[0]`: passed, assigned,
  chosen, stepped, compared, sized and dereferenced; of a named array's element, a pointer parameter's and through a
  loaded pointer member (CSUB-2c). Its type by `typeof` is the member's array (CF-TYPEOFARR). Its address, a member
  array of structs, pointers or two dimensions, and one of an element of a member array (`h->arr[k].m`) stay refused.
- `typeof`, `__typeof__` and `typeof_unqual` of an array object: the array it is (C23 6.7.3.6p4). The operand can be
  a local, a global, or a member array of a value, through a pointer or of an element. It can also be a string
  literal or a compound literal, of one to three dimensions. It works as a declaration (`typeof(a) b`, with an
  initializer too, and `typeof(a) t[2]`, two of them) and as a type name (`sizeof(typeof(a))`). A qualifier may be
  written before `typeof` or after it, and `typeof_unqual` drops the element's qualifiers (CF-TYPEOFARR).

## Known limits

These are reported as diagnostics, or — with `--fallback` — as a fallback-to-LLVM signal:

- Non-constant `static`/global initializers; constructs beyond the L1–L6 statement subset.
- A C23 vendor attribute neither rail knows to be a hint -- `[[gnu::packed]]`, `[[gnu::aligned(8)]]`,
  `[[gnu::section(".x")]]`, `[[clang::likely]]` -- wherever an attribute run is read (`a vendor attribute neither
  rail knows to be a hint is not supported`): neither rail can honor one, and both had dropped it, laying a struct
  out at offsets Clang's are not (CF-VENDORATTR). Write the GNU form, `__attribute__((packed))`, which both rails lay
  out. A standard attribute (`[[maybe_unused]]`, `[[nodiscard]]`, `[[fallthrough]]`) and a GNU or Clang hint
  (`always_inline`, `artificial`, `cold`, `const`, `deprecated`, `flatten`, `format`, `hot`, `leaf`, `malloc`,
  `noinline`, `nonnull`, `noreturn`, `nothrow`, `pure`, `returns_nonnull`, `unused`, `used`, `warn_unused_result`)
  are read over and dropped before a function, an object, a member, a block declaration or a statement.
- A function called, named as a value or used in a `sizeof` operand before any declaration of it -- C99 dropped
  the implicit declaration (C11 6.5.1p2): `call to undeclared function 'g'`, `use of undeclared identifier 'g'`.
  Declare it first with a prototype. A definition that leaves a parameter unnamed is refused as well.
- An integer constant no type in its list can hold: one past `unsigned long long`, and a decimal constant
  without `u` past `long long`, whose type C leaves to the implementation (GCC gives it `__int128`, Clang
  `unsigned long long`). Both rails refuse it (`an integer constant too large for every type its base and suffix
  allow`); write `9223372036854775808u`, or `INT64_MIN` as `-9223372036854775807 - 1`.
- An integer constant expression C requires a diagnostic for, or that is none. An enumerator no `int` holds,
  stated or counted on from `INT_MAX` (C11 6.7.2.2p2; C23 gives one a wider type, which neither rail models):
  `an enumerator value not representable as int`. A division or a remainder by zero, a signed overflow
  (`INT_MAX + 1`, `INT_MIN / -1`), a shift by the width or more, by a negative count, of a negative value or
  past its signed type (`-1 << 1` and `1 << 31`, which Clang folds without a word), and `sizeof` of an
  expression (`sizeof g_x`, which C allows of an object that is no variable-length array -- a recorded follow-up)
  or of an incomplete type, the comma operator, a floating constant cast where its type cannot hold its integral
  part (`(uint8_t)300.7`, C11 6.3.1.4p1) or that is no cast's immediate operand (`(int)-1.5`, which Clang folds as
  an extension), a `long double` one (its format the target's), an object or a pointer in one: `not an integer
  constant expression`. A constant array dimension outside 0..`INT_MAX`: `an array dimension outside 0..INT_MAX`.
  Two case labels equal in the switch's promoted type: `duplicate case value`; a second `default:`: `multiple
  default labels in one switch`. A bit-field's width negative, zero for a named member or past its type's: `invalid
  bit-field width`. Both rails refuse each for that one reason.
- A character constant C does not define or the rails do not read: no character (`''`), an escape C does not define
  (`'\q'`) or past its code unit (`'\x100'`, and `L'\xffffffff'` where `wchar_t` holds 16 bits), a universal
  character name (`'\u0041'`), two characters behind a prefix (`u8'ab'`): `unsupported character constant`. A
  literal whose quote never closes: `unterminated character constant` or `unterminated string literal`.
- An `#include`, `#embed`, `__has_include` or `__has_embed` operand that, expanded, is no header name (`malformed
  #include`), one whose `>` or `"` never comes (`unterminated #include name`), a name past 1023 bytes (`#include name
  too long`), a file not found (`#include h.h not found`, `#embed d.bin not found`), and C23's `#embed` parameters
  (`limit`, `prefix`, `suffix`, `if_empty`; `#embed parameters are not supported`): both rails refuse each alike
  (CF-INCLUDEX).
- A C23 digit separator a constant does not admit, one not between two digits of its part (6.4.4.1, 6.4.4.2): behind a
  base prefix (`0x'1`), beside a `.`, an exponent's letter or a suffix (`1.'5`, `1'e5`, `1'u`, `1.5'f`), or beside
  another `'`: `invalid integer literal` or `invalid floating constant`, the spelling quoted. A `'` is a number's only
  before a digit or a nondigit (6.4.8), so `1'.5` is `1` and an open character constant, and `1'e+5` is `1'e`, `+` and
  `5`, as Clang and GCC read them. Every constant Clang takes reads on both rails, in an exponent too (`1e1'0`,
  `0x1'0p1'0`), its emit spelled without the separator (CF-DIGITSEP).
- A file-scope initializer C refuses (an excess entry, a string too long for its array, a designator outside its
  object) or that overrides a subobject a brace list or a string initialized, and an initialized file-scope array
  of more than three dimensions. A block-scope `_Thread_local` object that is not `static` (C11 6.7.1p3).
- An identifier (a function, parameter, local, global, struct or union tag, member, typedef, enum constant or
  label) or a floating constant longer than 63 characters — C11 5.2.4.1's significant initial characters of an
  internal identifier. Both rails refuse it where it is lexed (`an identifier longer than 63 characters is not
  supported`, `a floating constant longer than 63 characters is not supported`): the C twin's claim graph holds
  63, and would otherwise have to cut the rest. The emitted C itself has no size limit. A macro name never
  reaches a lexer, so both preprocessors bound it where a directive reads it: a name `#define`, `-D` or `#undef`
  names, one `#ifdef`, `#ifndef`, `#elifdef`, `#elifndef` or `defined` tests, or one an evaluated `#if` or `#elif`
  looks up, past 63 characters is refused (`macro name is too long`), and so is a macro parameter (`macro
  parameter is too long`). A directive in a skipped group, or an `#elif` after a group was taken, is read only
  through its name (C11 6.10.1p6).
- A character past ASCII outside a string, a character constant or a comment -- in an identifier, a number, a
  directive's name or the names it reads, a macro parameter, a `#if` operand or between tokens: `non-ASCII character
  outside a literal`, on both rails (an identifier is ASCII; one inside a literal or a comment lowers). A NUL in a
  source or a header is refused before it is read. A source, and its preprocessed text, is at most 64 MiB, and a unit
  lexes to fewer than 65 536 tokens (`input too large`): the bound is the compile's work budget too, and the twin's
  compile is linear in it -- a function's resources are found by halving, its emitted names computed once, the
  canon's writers hashed and R1.1 sorted (CF-NAMECACHE: 6 400 statements updating one local took it 35 s; 0.14 s now,
  8 000 chained locals 0.8 s). A unit's canon -- the digest on every summary line -- numbers each value once: a value
  number is the FNV-1a of its producer's op and its reads' numbers, in 16 hex digits, so the canon is linear in the
  unit (it spelled each value's whole dataflow tree, the square of a chain and 2^n over n doublings). Both preprocessors hold a logical line to 8 190 bytes (`preprocessor line too long`), a macro's
  replacement to 1 023 (`macro replacement is too large`), an invocation to 16 arguments and a function-like macro to
  as many arguments as parameters (`too many` / `too few macro arguments`; C11 6.10.3p4, the variadic part free to be
  empty); a form feed or a vertical tab is white space on both (6.4p3); `#error` is the compile's failure and an
  unknown directive (`#foo`) is refused on both, where `#warning`, `#pragma` and `#` lower; `#line` takes a decimal
  digit sequence in 1..2147483647 or is refused; and a character no C token starts with -- `@`, `$`, a backquote, a
  stray `\\` -- is `unexpected character` on both; a logical line ends at a new-line alone on both, a CRLF end of line
  is a new-line (translation phase 1) and a lone `\r` white space, so a CRLF unit lowers to its LF twin's digest, and a
  `\x1c` or `\x1e` in code is `unexpected character` and a NEL or U+2028 `NONASCII` on both (CF-PPSPLITS). A call
  carries at most 24 arguments on both rails (CF-CALLARGS, CSUB-6a).
- The standard pragmas (CSUB-6b): `#pragma STDC FP_CONTRACT`, `FENV_ACCESS` and `CX_LIMITED_RANGE` with ON, OFF or
  DEFAULT, by the directive or by `_Pragma`, whose operand is replaced first. Each is taken at file scope and at the
  start of a compound statement, and refused anywhere else, in Clang's words. It has no effect on lowering: the rails
  never contract `a * b + c` and assume the default floating-point environment, so FENV_ACCESS ON and C23's
  FENV_ROUND and FENV_DEC_ROUND are refused, as are an unknown name, a missing or macro-written switch and words past
  it. A pragma of any other namespace has no effect. `#embed`'s output is a line of its own on both rails
  (CF-EMBEDLINE).
- C23's `unreachable()` (`<stddef.h>`) and Clang's `__builtin_assume(e)` (CSUB-6c): facts, not calls, each a provenance
  note the digest holds, emitted as `__builtin_unreachable();` and `if (!(e)) __builtin_unreachable();`. An assume's
  operand must change no state -- no increment, assignment, call or volatile read, and nothing the rails would branch on
  -- or it is refused, in Clang's words. GCC's `__attribute__((assume(e)))` is not read.
- `_Float16` and `__bf16` (CSUB-6d): 2-byte floats stored, loaded, passed, returned and converted to and from every
  real and integer type, a store into or out of one a `c.cast`; the `f16` suffix types a `_Float16` constant. No
  operation takes one: anything whose usual arithmetic conversions give a 2-byte float is refused (`arithmetic on
  _Float16 is not supported`) -- convert it to `float` first, which is exact. A sign, another type specifier or
  `_Complex` on one is refused, and i386 Linux has neither.
- An assignment used as a value of a device object -- a `volatile` object, or any member of a struct that holds
  volatile storage reached through a pointer -- and a prefix step of one that narrows (`++*c` of a
  `volatile uint8_t *`): its value would be a second device access. A bitfield of a device region stepped. Both rails
  refuse them. The statement forms (`dev->ctrl = v;`, `dev->ctrl |= m;`) lower, and so do the other steps
  (`(*c)++`, `++dev->count`, `ticks++`), each one read and one write (CSUB-2e).
- A `static` table of function pointers in a block (`static op_t t[2] = {f, g};`): refused on both rails as no integer
  constant expression; a file-scope table holds the same designators. Arithmetic on a function pointer (`fp + 1`,
  `fp++`), which C does not define, lowers today and is a recorded follow-up; `i[p]` (the pointer as the index) is
  refused -- write `p[i]`.
- A function declared to return a function pointer without a typedef (`uint32_t (*pick(uint32_t s))(uint32_t)`):
  refused on both rails (`a function returning a function pointer is not supported without a typedef`); declare
  its return type with a typedef. A function pointer given a function of another type (`op_t g = va;`), which C
  forbids, lowers today and is a recorded follow-up.
- A function declared inside a block (`uint32_t f(uint32_t s) { uint32_t g(uint32_t); ... }`): refused on both
  rails; declare it at file scope.
- A pointer object that is itself `volatile` (`T *volatile p`, `volatile str_t p` of a pointer typedef), whose every
  access C performs as written: refused on both rails (`a volatile-qualified pointer is not supported`); a pointer
  to volatile storage (`volatile T *p`) lowers. A `_Generic` association of a qualified type, which no controlling
  expression's type has: refused (`a \`_Generic\` association of a qualified type is not supported`). A qualifier on a
  `*` past the eighth from the base: refused (`a qualified pointer nested more than 8 deep is not supported`).
- A member access straight through an element that is a pointer (`arr[i]->m`, `pp[i]->m`, `o.p[i]->m`): refused on
  both rails (`unsupported base expression Index`); read the element first (`T *e = arr[i]; e->m`).
- A cast to an array type, which C forbids (6.5.4p2) -- `(uint32_t[2])s`, `(tab_t)f` of a table typedef: refused on
  both rails (`a cast to an array type`). A type name that names an identifier (`(uint32_t (*p)(uint32_t))f`,
  6.7.7p1): refused (`a type name names an identifier`). A compound literal of an `_Atomic` type, an `_Atomic`
  object (`&(_Atomic uint32_t){x}`): refused (`a compound literal of \`_Atomic\` type is not supported`). A cast to an
  `_Atomic` type (`(_Atomic uint32_t)x`, a typedef of one, under `sizeof` or `typeof` too): refused (`a cast to an
  \`_Atomic\` type is not supported`) -- C17 6.5.4p5 gives it the unqualified type, as GCC does, but Clang types it
  `_Atomic` and rejects it as an operand; a cast to a pointer to an `_Atomic` object lowers. A braced
  scalar or function-pointer initializer of more than one expression, or nested braces: refused (`a braced scalar
  initializer holds one expression`).
- `sizeof` of a compound literal its initializer sizes (`sizeof((uint32_t[]){1u, 2u})`, which C sizes as two
  elements): refused on both rails (`sizeof of an incomplete type`) -- a recorded follow-up; give the literal its
  dimension. A call through a function-pointer member of an indexed struct element (`a[i].fn(s)`): refused on both
  rails; take the element first (`struct ops *e = &a[i]; e->fn(s)`). Two splits recorded for follow-up: reading
  that member as a value (`op_t g = a[i].fn;`), and `__typeof__` of a call, of `?:` or of a function designator,
  are refused by the Python reference as not yet supported and lowered by the C twin.
- An `enum` tag used before its enumerator list, or with none -- an object, a cast, `sizeof`, a typedef, a parameter,
  and a pointer to the incomplete type too, which C allows -- is refused on both rails (`an enumerated type with no
  definition`); define the enumeration first.
- In `#if`, a multi-character constant (`'\xff\xff\xff\xff'`) where plain `char` is unsigned reads as Clang reads it,
  by `char`'s signedness; GCC reads it as a signed `int` whatever `char` is.
- A variadic function whose type keeps a qualifier below a parameter's top level (`int log(const char *fmt, ...)`)
  is defined in the linkable artifact with the emit's parameter types (`char *fmt`): a wrapper cannot pass its `...`
  on. The artifact builds; a unit that declares the function as its source does declares another type. Both rails
  (`bcir-cfront --linkable` and `bcir-cc --linkable`, which define the same types, functions and globals,
  CF-LINKTWIN), pinned as `_LINKABLE_VARIADIC_OPEN` (CF-PARMQUALS).
- A subscript of a pointer member of an element of an array of structs (`gt[i].name[1]`), a pointer to an array of
  structs (`struct pt (*q)[3] = gm;`), a member through the address of an element (`(&gm[0][1])->y`), a bit-field
  of a 2-D array of structs and an element of a string literal plus an offset (`("ab" + 1)[i]`): refused on both
  rails; read the element, or the member, into a local first.
- 64-bit-integer **results** of a few `<math.h>` functions and pointer out-params are supported, but a
  general 64-bit *value* model and Windows/ILP32 *code generation* (vs. layout) are not.
- `_Decimal32`/`_Decimal64`/`_Decimal128` are **blocked, not unsupported in principle**: Clang 18
  cannot compile `_Decimal`, so the form is un-validatable under the Clang-equivalence methodology and
  is gated out until a `_Decimal`-capable reference compiler is available.
- Cross-target builds are layout-only here; running them needs a cross toolchain.
- An alignment specifier the subset does not take, refused on both rails for one reason (CSUB-2a):
  - an alignment that is no power of two (`requested alignment is not a power of 2`), or is past 4096;
  - one weaker than its type (`requested alignment is less than the minimum alignment of its type`, C11 6.7.5p4);
  - the type-name form `_Alignas(T)`;
  - one on anything but the declaration of an object -- a typedef, a parameter, a function, a cast, `sizeof`;
  - one on a variable-length array, or on a declaration that defines the struct or union it aligns.

  A function-pointer parameter declared as an array of arrays, or as a variable-length array, is refused as well.
- A string literal in a static's image anywhere but a pointer to plain `char` (`a string literal in a static's
  initializer initializes only a pointer to plain char`), from a literal with a prefix, or an entry that only
  evaluates to one -- `"ab" + 1`, a cast, `?:`, `("a", "b")`, which is no constant expression (CSUB-2b).
- A struct or union defined with a tag in a block (`a struct or union with a tag defined in a block is not
  supported`), and one defined anywhere but a declaration of objects -- a cast, `sizeof`, a parameter, a compound
  literal, `typeof` (`a struct or union defined outside a declaration of objects is not supported`; CSUB-2b).
- An array element's pointer member stepped itself (`t[i].p++`), as a plain struct's (`s->p++`) is; a
  function-pointer or bit-field member of an element (`array-of-structs non-scalar element field`); and a struct
  member of one assigned as a value, `x = (t[i].sp = v)` (`this lvalue form's assignment as a value is a follow-on`;
  CSUB-2c).
- `->` of a struct element, `a[i]->m` where `a[i]` is the struct itself (``member access `->` through a value that
  is not a pointer to a struct or union``, C11 6.5.2.3p2; CSUB-2e).
- A member through a pointer element, `s.pp[i]->m` of a `struct T **pp`, as `pp[i]->m` and `a[i]->m` are
  (`unsupported base expression Index`, CF-IDXARROW); an address no fold reduces to its object, `(&**q)->m`
  (`unsupported base expression Unary`); a subscript of a scalar element, `s.p[1][0]` (`a subscript of an element
  that is not a pointer`); and a pointer to an array as a block object, `T (*row)[N]`, which a member or a parameter
  is (`a local pointer to an array is not supported`; CSUB-2).
- The row `*` designates -- `*p->m` of a pointer-to-array member, `*rows` of a row-pointer parameter, `*t` of a
  two-dimensional array -- `typeof` of a row, and a row of rows, structs or pointers (`partial indexing of a
  multi-dimensional array (a row used as a value) is not yet supported`); a row's address, `&t[1]` (`the address of a
  row of a multi-dimensional array is not supported`); and arithmetic on a pointer to an array, or `?:` of one (``a
  multi-dimensional array operand of `?:` is not yet supported``). A subscript of a cast to one, `((T (*)[N])p)[k]`
  (`a subscript of a cast to a pointer to an array is not supported`), a member array of three dimensions or of rows
  of no scalar used as a value. A pointer to an array of no scalar (`void` and `va_list` among them), of a qualified or
  `_BitInt` scalar, of two dimensions, or longer than 65535 (`a pointer to an array is supported only as a pointer to
  one row of at most 65535 scalars`); and one at file scope, in a typedef (`a pointer to an array is supported only as
  a parameter or a member`) or as a block object (CSUB-2d).
- A prototype whose return type is qualified at its top level (`const uint32_t g(void);`): both emits declare it
  without the qualifier, which Clang refuses beside the source (CSUB-2).
- `typeof` of an expression where no function's scope types it -- a member's type, a global's, a typedef's or a
  function's return type: refused on both rails (`typeof of an expression in a member or a file-scope declaration is
  not supported`). `typeof` of a type name works there. Also refused alike (CF-TYPEOFARR):
  - `typeof` of an array of no constant size, a VLA or an `extern T a[]` (`typeof of an array of unknown or variable
    length is not supported`), or of more than three dimensions;
  - a pointer to a typeof'd array (`typeof(a) *p`, `a pointer to a typeof'd array is not supported`);
  - `volatile` on a typeof'd pointer, before `typeof` or after it -- the volatile pointer object `T *volatile` is,
    refused as that is (`a volatile-qualified pointer is not supported`).

When in doubt, run `-fsyntax-only` (or `--fallback`) — the frontend names exactly what it can't do.

**Measured against the runtime's own C.** [`../research/BCIR_C_SUBSET_AUDIT_2026-11-10.md`](../research/BCIR_C_SUBSET_AUDIT_2026-11-10.md)
ran this compiler over the runtime's units. Its first rung, CSUB-1 (2026-11-11), closed the three gaps that blocked
most of them: multi-line macro invocations, static assertions and the standard headers above. `bcir-cc` now
compiled 21 of the runtime's 58 production units with R1-R18 clean, where it had compiled 4; CSUB-2a (2026-11-14)
brought it to 22, CSUB-2b's string tables (2026-11-15) to 25, and CSUB-2c's pointer members of array elements to 27.
The ratchet gate `tools/c/csub_ratchet.py` (the `csub_ratchet` section of `tools/c/check_runtime.sh`) holds each unit
`runtime/c/MEMORY_CLASSIFICATION.txt` lists to its record in `runtime/c/csub_ratchet.json`: clean, or blocked with
its first refusal, the construct it is about and the rung that lifts it. A unit added to the runtime is added to the
record, or the gate fails. The audit's later rungs close the table idioms (CSUB-2) and the hosted profile (CSUB-5)
that block most of the rest.
