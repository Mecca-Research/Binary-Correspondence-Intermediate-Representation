# A mid-octet string reported at the octet containing it

**Class:** silent corruption. **Unit:** `runtime/c/bcir_per_plan.c` (`per_octets`). **Fixed in:**
`7cbfc5cc`.

**The defect.** `per_octets` set `out->offset = here / 8u`, rounding the bit position DOWN. In
UNALIGNED PER a string is usually not octet-aligned -- X.691 15's BOOLEAN is one bit -- so a caller
slicing on `offset`/`length` got neighbouring bytes rather than the string, with nothing to say so.

**The input.** `R ::= SEQUENCE { flag BOOLEAN, s OCTET STRING (SIZE (3)) }`, value
`{flag TRUE, s "abc"}`, UNALIGNED: `b0 b1 31 80`, the string at bit 1. The decoder reported octet 0,
and `data[0..3]` is `b0 b1 31`, not `abc`.

**What holds now.** A string that does not start on an octet boundary has no octet index
(`BCIR_PER_NO_OFFSET`, printed `-1`); its exact `bit_offset` (1) locates it.
