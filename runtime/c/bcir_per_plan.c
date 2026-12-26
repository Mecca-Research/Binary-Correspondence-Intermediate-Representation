/* bcir_per_plan.c -- see bcir_per_plan.h for why a PER decoder must be plan-driven. */
#include "bcir_per_plan.h"

/* 18.2's preamble is BIT-aligned, unlike 16.2's OER one: "a bit-map, consisting of a single
 * bit for each of the optional or default components", with no padding to an octet. So it is
 * read one bit at a time and the reader is left wherever it lands. */
static bcir_per_status per_preamble(bcir_per_reader *r, const bcir_per_field *fields,
                                    size_t count, bcir_per_value *out) {
  size_t i;
  for (i = 0; i < count; ++i) {
    out[i].present = 1;
    out[i].integer = 0;
    out[i].offset = BCIR_PER_NO_OFFSET;
    out[i].length = 0;
    out[i].bit_offset = 0;
  }
  for (i = 0; i < count; ++i) {
    unsigned bit;
    bcir_per_status st;
    if (!fields[i].optional) continue;
    st = bcir_per_get_bit(r, &bit);
    if (st != BCIR_PER_OK) return st;
    out[i].present = (int)bit;
  }
  return BCIR_PER_OK;
}

/* 13.2's three shapes. Which applies is a fact about the type's constraint and comes from the
 * plan; 6.2 forbids inferring it from the octets, and this never tries. */
static bcir_per_status per_integer(bcir_per_reader *r, const bcir_per_field *f, int64_t *out) {
  switch (f->bounds) {
    case BCIR_PER_B_CONSTRAINED:
      return bcir_per_constrained(r, f->lb, f->ub, out);
    case BCIR_PER_B_SEMI:
      return bcir_per_semi_constrained(r, f->lb, out);
    case BCIR_PER_B_UNCONSTRAINED:
      return bcir_per_unconstrained(r, out);
    default:
      return BCIR_PER_INVALID;
  }
}

/* 17's octet string. `fixed_len` names the SIZE-fixed count for the fixed form and the SIZE
 * upper bound for the variable one; zero there means an unbounded length determinant.
 *
 * ALIGNMENT. 17.6/17.7 align a SIZE-fixed string of more than two octets to an octet
 * boundary in ALIGNED PER, 17.8 aligns every non-empty length-determined one, and UNALIGNED
 * aligns neither -- which is the whole of the difference between the two variants at this
 * point in the walk, so it is one branch on the call's flag, not a second decoder. */
static bcir_per_status per_octets(bcir_per_reader *r, const bcir_per_field *f, int aligned,
                                  size_t base_bit, bcir_per_value *out) {
  uint64_t octets;
  bcir_per_status st;
  int more = 0;

  if (f->kind == BCIR_PER_K_FIXED_OCTETS) {
    octets = f->fixed_len;
  } else {
    /* 11.9.3.3's constrained length form applies only when `ub` is BELOW 64K; at or above it,
     * 11.9.1 says the upper bound stops being usable as a constraint and the unconstrained
     * forms of 11.9.3.6 to 11.9.3.8 apply instead. The test belongs here rather than inside
     * bcir_per_length, which takes `has_ub` at face value -- per.py applies it at its call
     * sites for the same reason. Without it a SIZE bound of 64K or more made this read a
     * constrained whole number where the encoder had written a single-octet determinant, and
     * every such string was refused: a decode failure on conforming input. */
    int has_ub = (f->fixed_len != 0u && f->fixed_len < 65536u);
    /* `lb` is the SIZE lower bound: 11.9.3.3 encodes the length as a constrained whole number
     * OFFSET from it, so SIZE(2..10) writes `n - 2`. Passing zero (as this did) read every
     * such length two too long. bcir_per_length ignores `lb` when `has_ub` is clear, which is
     * where 11.9.1 makes the bounds stop mattering. */
    st = bcir_per_length(r, f->lb, (int64_t)f->fixed_len, has_ub, &octets, &more);
    if (st != BCIR_PER_OK) return st;
    /* 11.9.3.8's fragmentation moves in 16K blocks. A plan-driven fast path is for the
     * bounded fields a driver reads, so a fragmented string is refused by name rather than
     * half-assembled -- the caller can fall back to the general decoder. */
    if (more) return BCIR_PER_MALFORMED;
    /* The SIZE holds at every length, where 11.9's range carries it only below 64K: a count
     * below `lb`, or past the SIZE's own upper bound (`ub`, under BCIR_PER_B_CONSTRAINED), is a
     * value outside the type on the unconstrained form too -- as per.py's `_size_verdict`
     * refuses it. This read `SIZE (5..MAX)` and `SIZE (5..70000)` strings of three octets. */
    if (f->lb < 0 || octets < (uint64_t)f->lb) return BCIR_PER_RANGE;
    if (f->bounds == BCIR_PER_B_CONSTRAINED && (f->ub < f->lb || octets > (uint64_t)f->ub))
      return BCIR_PER_RANGE;
  }
  /* 17.6/17.7 align a SIZE-fixed string only when it is longer than two octets; 17.8 puts a
   * length-determined string's octets in "a bit-field (octet-aligned in the ALIGNED variant)"
   * whatever their count. This used to apply the fixed rule to both, so a SIZE(2..10) string
   * holding one or two octets was read from the bits before the alignment padding -- found
   * when the bench's field builder first declared a SIZE range. An empty string has no octets
   * and so nothing to align, which is also where per.py's emitter stops. */
  if (aligned && (f->kind == BCIR_PER_K_FIXED_OCTETS ? octets > 2 : octets > 0)) {
    st = bcir_per_align(r);
    if (st != BCIR_PER_OK) return st;
  }
  {
    size_t here = base_bit - bcir_per_bits_left(r);
    uint64_t bits = octets * 8u;
    if (bits > bcir_per_bits_left(r)) return BCIR_PER_TRUNCATED;
    /* A string that does not start on an octet boundary is ORDINARY here, not a fault: 16.6
     * leaves one of two octets or fewer unaligned even in the ALIGNED variant, and UNALIGNED
     * never aligns one at all. So it is reported rather than refused -- and reported so that
     * it cannot be mistaken for a slice, since rounding `here` down to the octet containing it
     * would name plausible-looking bytes that are off by `here % 8` bits. See the header. */
    out->bit_offset = here;
    out->offset = (here % 8u == 0u) ? here / 8u : BCIR_PER_NO_OFFSET;
    out->length = (size_t)octets;
    /* Skip the body without copying it: the caller owns the buffer, and a decoder that copied
     * would be choosing an allocation policy on its behalf. Nor does it READ it: the body was
     * read 64 bits at a time and thrown away, which made a string's cost proportional to its
     * length for no value -- the bound above is the only fact about it this decoder needs. */
    st = bcir_per_skip(r, bits);
    if (st != BCIR_PER_OK) return st;
  }
  return BCIR_PER_OK;
}

bcir_per_status bcir_per_decode_sequence(const uint8_t *data, size_t len,
                                         const bcir_per_field *fields, size_t count,
                                         int aligned, int extensible,
                                         bcir_per_value *out, size_t *end_bit) {
  bcir_per_reader reader;
  bcir_per_status st;
  size_t base_bit;
  size_t i;

  if (data == 0 || fields == 0 || out == 0) return BCIR_PER_INVALID;

  st = bcir_per_reader_init(&reader, data, len, aligned);
  if (st != BCIR_PER_OK) return st;
  base_bit = bcir_per_bits_left(&reader);

  /* 18.1: "a single bit shall be added to the field-list in a bit-field of length one" when
   * the type is extensible. Zero says the value is from the root. */
  if (extensible) {
    unsigned bit;
    st = bcir_per_get_bit(&reader, &bit);
    if (st != BCIR_PER_OK) return st;
    if (bit) return BCIR_PER_MALFORMED;  /* see the header: 18.8's skip needs what a plan lacks */
  }

  st = per_preamble(&reader, fields, count, out);
  if (st != BCIR_PER_OK) return st;

  for (i = 0; i < count; ++i) {
    const bcir_per_field *f = &fields[i];
    if (!out[i].present) continue;
    switch (f->kind) {
      case BCIR_PER_K_INTEGER:
        st = per_integer(&reader, f, &out[i].integer);
        break;
      case BCIR_PER_K_BOOLEAN: {
        /* X.691 15: one bit, and no alignment in either variant. Initialised because the
         * assignment below runs before `st` is tested, and reading an indeterminate value is
         * undefined behaviour even where the result is then thrown away. */
        unsigned bit = 0u;
        st = bcir_per_get_bit(&reader, &bit);
        out[i].integer = (int64_t)bit;
        break;
      }
      case BCIR_PER_K_NULL:
        /* X.691 19: "shall not contribute to the field-list". No bits, no action. */
        st = BCIR_PER_OK;
        break;
      case BCIR_PER_K_FIXED_OCTETS:
      case BCIR_PER_K_VAR_OCTETS:
        st = per_octets(&reader, f, aligned, base_bit, &out[i]);
        break;
      default:
        st = BCIR_PER_INVALID;
        break;
    }
    if (st != BCIR_PER_OK) return st;
  }

  if (end_bit != 0) *end_bit = base_bit - bcir_per_bits_left(&reader);
  return BCIR_PER_OK;
}
