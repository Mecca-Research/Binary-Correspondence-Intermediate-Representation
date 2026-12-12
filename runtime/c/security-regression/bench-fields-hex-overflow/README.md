# A write past the end of `fields_hex`

**Class:** memory safety. **Unit:** `runtime/c/bcir_asn1_bench.c` (the `dircase` arm). **Fixed in:**
`7cbfc5cc`.

**The defect.** `fields_hex` was sized `MAX_PLAN_MEMBERS * 16 + 2` for the OER record form's 16 hex
digits per field, and the `per-d` arms were later routed through it carrying a TEXT plan whose
field spells two signed 64-bit bounds -- about 45 characters. An unbounded `%s` then wrote past the
static buffer: ASan reports a global-buffer-overflow. Reachable from a plan a caller could
reasonably write, not only from hostile input.

**The input.** A `dircase ... per-d` line whose plan names 120 fields, each with two 19-digit bounds
(5,520 characters against the old 4,098-octet buffer), and the 15 zero octets they decode from.

**What holds now.** The buffer matches `MAX_LINE` and every `%s` carries an explicit width; the
case decodes and the bench reports `done 1`, sanitizer-clean.
