# 16.6's short string refused in ALIGNED PER

**Class:** false rejection. **Unit:** `runtime/c/bcir_per_plan.c` (`per_octets`). **Fixed in:**
`7cbfc5cc`.

**The defect.** The decoder refused any string starting mid-octet as MALFORMED in the ALIGNED
variant, but X.691 16.6 places a string of two octets or fewer in a bit-field with NO alignment in
both variants -- so it refused an encoding BCIR's own encoder had just written.

**The input.** `R ::= SEQUENCE { flag BOOLEAN, s OCTET STRING (SIZE (2)) }`, value
`{flag TRUE, s "hi"}`, ALIGNED: `b4 34 80`.

**What holds now.** The string is read at bit 1, two octets long.
