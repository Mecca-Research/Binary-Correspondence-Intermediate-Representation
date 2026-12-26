# The length determinant did not switch form at 64K

**Class:** false rejection. **Unit:** `runtime/c/bcir_per_plan.c` (`per_octets`). **Fixed in:**
`7cbfc5cc`.

**The defect.** `per_octets` passed `has_ub = (fixed_len != 0)` to `bcir_per_length`, but X.691
11.9.3.3's constrained length form applies only when `ub` is BELOW 64K; at or above it 11.9.1 makes
the unconstrained forms apply. Every OCTET STRING with a SIZE upper bound of 64K or more was refused.

**The input.** `R ::= SEQUENCE { s OCTET STRING (SIZE (0..70000)) }`, value `{s "abcd"}`,
UNALIGNED: `04 61 62 63 64` (a one-octet length determinant), read as TRUNCATED.

**What holds now.** The four octets are read at bit 8.
