# The security-regression corpus

One directory per defect that once reached a C decoder, in asn1scc's shape
(`v4Tests/security-regression`): what was wrong, the input that showed it, and a check that the
fix still holds. A conformance test says what a codec does; a case here says *this input was once
a defect, here are the octets*, so a reader auditing the codecs years later can tell the two apart.

Each `<case>/case.json` names:

- `unit` -- the manifest unit that runs it (`runtime/manifest.json`); the runner builds that unit's
  own closure, so a case links exactly what the gate links;
- `stdin` -- the driver lines that carry the input;
- `expect` -- today's answer: exact `stdout` lines or lines it must contain (`stdout_has`), the exit
  status, and always a clean ASan/UBSan run (every case is built with both);
- `pre_fix` -- the defect, re-expressed against today's source as one `old` -> `new` edit.

**The gate** (`python3 tools/c/security_regression.py`, and `bcir/tests/test_asn1_if7.py`): every
case passes on today's code, and **fails on its pre-fix code** -- the evidence that it still tests
the defect it records. A case whose `pre_fix` no longer applies to the source is itself a finding.

| Case | Class | Fixed in | Unit |
|---|---|---|---|
| [`per-plan-mid-octet-offset`](per-plan-mid-octet-offset/README.md) | silent corruption | `7cbfc5cc` | `bcir_per_plan.c` |
| [`per-plan-aligned-short-string`](per-plan-aligned-short-string/README.md) | false rejection | `7cbfc5cc` | `bcir_per_plan.c` |
| [`per-plan-64k-length`](per-plan-64k-length/README.md) | false rejection | `7cbfc5cc` | `bcir_per_plan.c` |
| [`bench-fields-hex-overflow`](bench-fields-hex-overflow/README.md) | memory safety | `7cbfc5cc` | `bcir_asn1_bench.c` |

The four are the defects the August 2026 bug-and-vulnerability sweep fixed
(`docs/BCIR_ASN1_COMPILER_COMPARISON.md` §5.3).
