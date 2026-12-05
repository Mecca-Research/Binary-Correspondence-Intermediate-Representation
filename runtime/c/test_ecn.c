/*===- test_ecn.c - the contracts of the ECN encoders' runtime (N3, bcir_ecn.h) -----------------------------------===
 *
 * What `bcir/asn1/cgen_ecn.py`'s generated encoders stand on, checked without them: the section 6 gate's frame header
 * written by hand from the runtime's own calls (0xAA 0x00, as `BCIR-FrameHeader.ecn` encodes it), the auxiliary fields
 * reserved and patched once, the reference scopes, the containers and the claims on their ends, clause 24's
 * transforms (division toward zero, Table 6's reversibility), value padding and justification, bit reversal,
 * identification handles, and every refusal of the runtime's own: an output too small, a scratch too small, nesting
 * past BCIR_ECN_MAX_DEPTH, an integer past 64 bits, a NULL. bcir/tests/test_cgen_ecn.py holds the generated encoders
 * to the oracle; this holds the runtime to the statuses it declares, on every host the C gate runs.
 *===----------------------------------------------------------------------===*/
#include <stdio.h>
#include <string.h>

#include "bcir_ecn.h"

static int failures = 0;
#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      failures++;                                                       \
      fprintf(stderr, "test_ecn: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    }                                                                   \
  } while (0)

static uint8_t out[256];
static unsigned char scratch[1 << 16];

enum { OUTER = 0, N_PAYLOAD, N_VERSION, N_URGENT, N_RESERVED, N_AUX, N_AUX2, N_BOX, N_NAMES };

static bcir_ecn_writer begin(void) {
  bcir_ecn_writer w;
  bcir_ecn_status s = bcir_ecn_begin(&w, out, sizeof out, scratch, sizeof scratch, N_NAMES, OUTER);
  CHECK(s == BCIR_ECN_OK);
  return w;
}

static bcir_ecn_value int_value(int64_t i) {
  bcir_ecn_value v;
  memset(&v, 0, sizeof v);
  v.kind = BCIR_ECN_V_INT;
  v.i = i;
  return v;
}

static const bcir_ecn_pad kZero = {BCIR_ECN_PAD_ZERO, 0, {NULL, 0}};
static const bcir_ecn_reversal kNoReversal = {BCIR_ECN_REV_NONE, 1, 1};
#define NO_HANDLE {BCIR_ECN_HANDLE_NONE, NULL, 0, NULL, 0}

static size_t finish(bcir_ecn_writer *w, bcir_ecn_status want) {
  size_t len = 0;
  bcir_ecn_status s = bcir_ecn_finish(w, 1, 8, &kZero, &kNoReversal, &len);
  CHECK(s == want);
  return len;
}

/* `ecn_user.legacy_frame_objects()`: payloadOctets/4 in 4 bits, version in 3, urgent active low, 2 reserved bits */
static void test_the_frame_header(void) {
  static const bcir_ecn_transform divide4[] = {{BCIR_ECN_T_INT_TO_INT, BCIR_ECN_OP_DIVIDE, 0, 0, 0, 0, 4, -1, 1, NULL,
                                                0, NULL, 0, NULL, 0, NULL, NULL, 0, {NULL, 0}, {NULL, 0}, 0, 0}};
  static const bcir_ecn_chain units = {divide4, 1};
  const bcir_ecn_int payload = {4, BCIR_ECN_FORM_POSITIVE, &units, NULL, NULL, NULL, NULL, {BCIR_ECN_REV_NONE, 1, 1},
                                NO_HANDLE};
  const bcir_ecn_int version = {3, BCIR_ECN_FORM_POSITIVE, NULL, NULL, NULL, NULL, NULL, {BCIR_ECN_REV_NONE, 1, 1},
                                NO_HANDLE};
  const bcir_ecn_bool urgent = {1, 0, 1, NULL, NULL, NULL, {BCIR_ECN_REV_NONE, 1, 1}, NO_HANDLE};
  bcir_ecn_writer w = begin();
  bcir_ecn_value p = int_value(40), v = int_value(5), u = int_value(1);
  u.kind = BCIR_ECN_V_BOOL;
  CHECK(bcir_ecn_mark_start(&w, N_PAYLOAD) == BCIR_ECN_OK);
  CHECK(bcir_ecn_record_value(&w, N_PAYLOAD, &p) == BCIR_ECN_OK);
  CHECK(bcir_ecn_write_int(&w, &payload, &p) == BCIR_ECN_OK);
  CHECK(bcir_ecn_write_int(&w, &version, &v) == BCIR_ECN_OK);
  CHECK(bcir_ecn_write_bool(&w, &urgent, &u) == BCIR_ECN_OK);
  CHECK(bcir_ecn_pad_bits(&w, &kZero, 2) == BCIR_ECN_OK);
  CHECK(finish(&w, BCIR_ECN_OK) == 2);
  CHECK(out[0] == 0xAA && out[1] == 0x00);
  /* 61 octets is 15 units: past the 4-bit space once divided, as the oracle refuses it */
  bcir_ecn_writer w2 = begin();
  bcir_ecn_value big = int_value(64);
  CHECK(bcir_ecn_write_int(&w2, &payload, &big) == BCIR_ECN_REFUSED && w2.reason == BCIR_ECN_WHY_FIT);
}

static void test_auxiliary_fields(void) {
  bcir_ecn_writer w = begin();
  CHECK(bcir_ecn_reserve(&w, N_AUX, 4, BCIR_ECN_FORM_POSITIVE) == BCIR_ECN_OK);
  CHECK(bcir_ecn_reserve(&w, N_AUX, 4, BCIR_ECN_FORM_POSITIVE) == BCIR_ECN_REFUSED); /* reserved twice */
  CHECK(bcir_ecn_patch_int(&w, N_AUX2, 1) == BCIR_ECN_REFUSED && w.reason == BCIR_ECN_WHY_NOT_RESERVED);
  CHECK(bcir_ecn_patch_int(&w, N_AUX, 16) == BCIR_ECN_REFUSED && w.reason == BCIR_ECN_WHY_FIT);
  CHECK(bcir_ecn_patch_int(&w, N_AUX, -1) == BCIR_ECN_REFUSED);
  CHECK(bcir_ecn_patch_int(&w, N_AUX, 9) == BCIR_ECN_OK);
  CHECK(bcir_ecn_patch_int(&w, N_AUX, 9) == BCIR_ECN_REFUSED && w.reason == BCIR_ECN_WHY_SET_TWICE);
  CHECK(bcir_ecn_reserve(&w, N_AUX2, 4, BCIR_ECN_FORM_TWOS) == BCIR_ECN_OK);
  CHECK(bcir_ecn_patch_int(&w, N_AUX2, -9) == BCIR_ECN_REFUSED);
  CHECK(bcir_ecn_patch_int(&w, N_AUX2, 8) == BCIR_ECN_REFUSED); /* 4 bits of two's complement end at 7 */
  CHECK(bcir_ecn_patch_int(&w, N_AUX2, -8) == BCIR_ECN_OK);
  CHECK(finish(&w, BCIR_ECN_OK) == 1 && out[0] == 0x98); /* 1001 then 1000 */
  bcir_ecn_writer w2 = begin(); /* a field reserved and never set is no zero: the encoding is refused */
  CHECK(bcir_ecn_reserve(&w2, N_AUX, 8, BCIR_ECN_FORM_POSITIVE) == BCIR_ECN_OK);
  CHECK(finish(&w2, BCIR_ECN_REFUSED) == 0 && w2.reason == BCIR_ECN_WHY_UNPATCHED);
}

static void test_scopes_containers_and_claims(void) {
  bcir_ecn_writer w = begin();
  bcir_ecn_name *saved = NULL;
  CHECK(bcir_ecn_reserve(&w, N_AUX, 8, BCIR_ECN_FORM_POSITIVE) == BCIR_ECN_OK);
  CHECK(bcir_ecn_push_scope(&w, &saved) == BCIR_ECN_OK);
  CHECK(bcir_ecn_patch_int(&w, N_AUX, 1) == BCIR_ECN_REFUSED); /* the outer field is not this scope's */
  CHECK(bcir_ecn_reserve(&w, N_AUX, 8, BCIR_ECN_FORM_POSITIVE) == BCIR_ECN_OK);
  CHECK(bcir_ecn_pop_scope(&w, saved) == BCIR_ECN_REFUSED && w.reason == BCIR_ECN_WHY_UNPATCHED);
  CHECK(bcir_ecn_patch_int(&w, N_AUX, 7) == BCIR_ECN_OK);
  CHECK(bcir_ecn_pop_scope(&w, saved) == BCIR_ECN_OK);
  CHECK(bcir_ecn_patch_int(&w, N_AUX, 3) == BCIR_ECN_OK); /* restored: the outer field, still unset */

  CHECK(bcir_ecn_open_container(&w, N_BOX, 1, 0) == BCIR_ECN_OK);
  CHECK(bcir_ecn_open_container(&w, N_BOX, 1, 0) == BCIR_ECN_REFUSED); /* a container inside itself */
  CHECK(bcir_ecn_claim_end(&w, N_BOX) == BCIR_ECN_OK);
  CHECK(bcir_ecn_claim_end(&w, OUTER) == BCIR_ECN_REFUSED); /* the PDU's end, inside a container that is not it */
  CHECK(bcir_ecn_put_bit(&w, 1) == BCIR_ECN_OK);
  size_t size = 0;
  CHECK(bcir_ecn_close_container(&w, N_BOX, &size) == BCIR_ECN_REFUSED && w.reason == BCIR_ECN_WHY_CLAIM);

  bcir_ecn_writer w2 = begin();
  CHECK(bcir_ecn_open_container(&w2, N_BOX, 0, 0) == BCIR_ECN_OK);
  CHECK(bcir_ecn_claim_end(&w2, N_BOX) == BCIR_ECN_REFUSED); /* a container no length locates */
  CHECK(bcir_ecn_close_container(&w2, N_AUX, NULL) == BCIR_ECN_REFUSED); /* not the innermost */
  CHECK(bcir_ecn_put_bit(&w2, 1) == BCIR_ECN_OK);
  CHECK(bcir_ecn_close_container(&w2, N_BOX, &size) == BCIR_ECN_OK && size == 1);
  bcir_ecn_writer w3 = begin();
  CHECK(bcir_ecn_open_container(&w3, N_BOX, 1, 0) == BCIR_ECN_OK);
  CHECK(finish(&w3, BCIR_ECN_REFUSED) == 0 && w3.reason == BCIR_ECN_WHY_CONTAINER); /* never closed */
}

static int64_t applied(const bcir_ecn_transform *t, int64_t x, bcir_ecn_status want) {
  bcir_ecn_writer w = begin();
  bcir_ecn_chain chain = {t, 1};
  bcir_ecn_value v = int_value(x);
  const bcir_ecn_value *r = NULL;
  bcir_ecn_status s = bcir_ecn_transform_apply(&w, &chain, &v, &r);
  CHECK(s == want);
  return s == BCIR_ECN_OK && r && (r->kind == BCIR_ECN_V_INT || r->kind == BCIR_ECN_V_BOOL) ? r->i : 0;
}

static void test_transforms(void) {
  bcir_ecn_transform t;
  memset(&t, 0, sizeof t);
  t.kind = BCIR_ECN_T_INT_TO_INT;
  t.width = -1;
  t.reversible = 1;
  t.op = BCIR_ECN_OP_DIVIDE;
  t.operand = 2;
  CHECK(applied(&t, -7, BCIR_ECN_OK) == -3); /* 24.3.7: toward zero, where Python's // gives -4 */
  t.op = BCIR_ECN_OP_MODULO;
  CHECK(applied(&t, -7, BCIR_ECN_OK) == -1);
  t.op = BCIR_ECN_OP_NEGATE;
  CHECK(applied(&t, INT64_MIN, BCIR_ECN_RANGE) == 0); /* past 64 bits: the declared boundary */
  t.op = BCIR_ECN_OP_MULTIPLY;
  t.operand = 4;
  CHECK(applied(&t, INT64_MAX / 2, BCIR_ECN_RANGE) == 0);

  /* Table 6: divide:n is reversible exactly for a multiple of n, so a determinant of 7 through divide:2 is refused */
  t.op = BCIR_ECN_OP_DIVIDE;
  t.operand = 2;
  bcir_ecn_chain chain = {&t, 1};
  bcir_ecn_writer w = begin();
  bcir_ecn_value seven = int_value(7), eight = int_value(8);
  const bcir_ecn_value *r = NULL;
  CHECK(bcir_ecn_determinant(&w, &chain, &seven, &r) == BCIR_ECN_REFUSED && w.reason == BCIR_ECN_WHY_REVERSIBLE);
  CHECK(bcir_ecn_determinant(&w, &chain, &eight, &r) == BCIR_ECN_OK && r->i == 4);

  bcir_ecn_transform bits;
  memset(&bits, 0, sizeof bits);
  bits.kind = BCIR_ECN_T_INT_TO_BITS;
  bits.form = BCIR_ECN_FORM_TWOS;
  bits.width = 6;
  bcir_ecn_chain to_bits = {&bits, 1};
  bcir_ecn_value minus3 = int_value(-3);
  CHECK(bcir_ecn_transform_apply(&w, &to_bits, &minus3, &r) == BCIR_ECN_OK);
  CHECK(r->kind == BCIR_ECN_V_LIST && r->n == 6);
  if (r->kind == BCIR_ECN_V_LIST && r->n == 6) { /* 111101: -3 in three bits, sign-filled to six */
    static const int want[6] = {1, 1, 1, 1, 0, 1};
    for (int k = 0; k < 6; ++k) CHECK(r->items[k].i == want[k]);
  }
  bcir_ecn_transform back;
  memset(&back, 0, sizeof back);
  back.kind = BCIR_ECN_T_BITS_TO_INT;
  back.form = BCIR_ECN_FORM_TWOS;
  bcir_ecn_chain from_bits = {&back, 1};
  const bcir_ecn_value *again = NULL;
  CHECK(bcir_ecn_transform_apply(&w, &from_bits, r, &again) == BCIR_ECN_OK && again->i == -3);

  bcir_ecn_transform chars;
  memset(&chars, 0, sizeof chars);
  chars.kind = BCIR_ECN_T_INT_TO_CHARS;
  chars.flag = 1;  /* plus sign */
  chars.flag2 = 1; /* padded with spaces */
  chars.width = 5;
  bcir_ecn_chain to_chars = {&chars, 1};
  bcir_ecn_value twelve = int_value(12);
  CHECK(bcir_ecn_transform_apply(&w, &to_chars, &twelve, &r) == BCIR_ECN_OK);
  CHECK(r->kind == BCIR_ECN_V_STR && r->n == 5 && r->str[0] == ' ' && r->str[1] == ' ' && r->str[2] == '+' &&
        r->str[3] == '1' && r->str[4] == '2');
  chars.width = 2;
  CHECK(bcir_ecn_transform_apply(&w, &to_chars, &twelve, &r) == BCIR_ECN_REFUSED); /* "+12" in 2 characters */
}

static uint8_t one_octet(const bcir_ecn_int *d, int64_t value) {
  bcir_ecn_writer w = begin();
  bcir_ecn_value v = int_value(value);
  CHECK(bcir_ecn_write_int(&w, d, &v) == BCIR_ECN_OK);
  CHECK(finish(&w, BCIR_ECN_OK) == 1);
  return out[0];
}

static void test_reversal_padding_and_handles(void) {
  bcir_ecn_int d = {8, BCIR_ECN_FORM_POSITIVE, NULL, NULL, NULL, NULL, NULL, {BCIR_ECN_REV_BITS_IN_UNITS, 8, 1},
                    NO_HANDLE};
  CHECK(one_octet(&d, 0x12) == 0x48);
  d.reversal.kind = BCIR_ECN_REV_HALF_UNITS;
  CHECK(one_octet(&d, 0x12) == 0x21);
  d.reversal.kind = BCIR_ECN_REV_BITS_IN_HALF_UNITS;
  CHECK(one_octet(&d, 0x12) == 0x84);

  static const uint8_t ten[] = {1, 0};
  bcir_ecn_value_pad right = {1, 0, {BCIR_ECN_PAD_ONE, 0, {NULL, 0}}, {BCIR_ECN_PAD_ZERO, 0, {NULL, 0}}, NULL};
  bcir_ecn_value_pad left = {0, 1, {BCIR_ECN_PAD_ZERO, 0, {NULL, 0}}, {BCIR_ECN_PAD_PATTERN, 1, {ten, 2}}, NULL};
  bcir_ecn_int padded = {8, BCIR_ECN_FORM_POSITIVE, NULL, NULL, &right, NULL, NULL, {BCIR_ECN_REV_NONE, 1, 1},
                         NO_HANDLE};
  CHECK(one_octet(&padded, 5) == 0xFD); /* 11111 101: right-justified, pre-padded with ones */
  padded.padding = &left;
  CHECK(one_octet(&padded, 5) == 0x5A); /* 0 101 1010: left:1, post-padded with the pattern from its start */

  static const uint32_t positions[] = {0, 1};
  static const int64_t two[] = {2, 2}, low[] = {0, 1};
  bcir_ecn_int handled = {8, BCIR_ECN_FORM_POSITIVE, NULL, NULL, NULL, NULL, NULL, {BCIR_ECN_REV_NONE, 1, 1},
                          {BCIR_ECN_HANDLE_CHECK, positions, 2, two, 1}};
  CHECK(one_octet(&handled, 0xA5) == 0xA5); /* bits 0 and 1 are 10: the handle's 2 */
  handled.handle.ranges = low;
  bcir_ecn_writer w = begin();
  bcir_ecn_value v = int_value(0xA5);
  CHECK(bcir_ecn_write_int(&w, &handled, &v) == BCIR_ECN_REFUSED && w.reason == BCIR_ECN_WHY_HANDLE);
  /* the handle's positions count from the start of its own space, not the encoding's: three bits before it */
  handled.handle.ranges = two;
  bcir_ecn_writer w2 = begin();
  for (int k = 0; k < 3; ++k) CHECK(bcir_ecn_put_bit(&w2, 0) == BCIR_ECN_OK);
  CHECK(bcir_ecn_write_int(&w2, &handled, &v) == BCIR_ECN_OK);
}

/* Python's truth, iteration and unpacking, as the oracle's `write` methods meet them */
static void test_values_as_python_reads_them(void) {
  bcir_ecn_writer w = begin();
  static const uint32_t ab[] = {'a', 'b'};
  bcir_ecn_value none, zero = int_value(0), one = int_value(1), str, empty, list, dict, composite, keys[2], items[2];
  memset(&none, 0, sizeof none);
  memset(&str, 0, sizeof str);
  str.kind = BCIR_ECN_V_STR;
  str.str = ab;
  str.n = 2;
  empty = str;
  empty.n = 0;
  memset(&list, 0, sizeof list);
  list.kind = BCIR_ECN_V_LIST;
  list.items = items;
  list.n = 2;
  items[0] = one;
  items[1] = zero;
  keys[0] = str;
  keys[0].n = 1;
  keys[1] = keys[0];
  keys[1].str = ab + 1;
  dict = list;
  dict.kind = BCIR_ECN_V_DICT;
  dict.keys = keys;
  memset(&composite, 0, sizeof composite);
  composite.kind = BCIR_ECN_V_COMPOSITE;
  composite.unit = 4;
  CHECK(!bcir_ecn_truthy(&none) && !bcir_ecn_truthy(&zero) && bcir_ecn_truthy(&one) && bcir_ecn_truthy(&str));
  CHECK(!bcir_ecn_truthy(&empty) && bcir_ecn_truthy(&list) && bcir_ecn_truthy(&dict));
  CHECK(bcir_ecn_truthy(&composite)); /* a dataclass, even of no elements */
  bcir_ecn_value *got = NULL;
  size_t n = 0;
  CHECK(bcir_ecn_iterate(&w, &dict, &got, &n) == BCIR_ECN_OK && n == 2); /* a dict iterates its keys */
  CHECK(n == 2 && bcir_ecn_str_is(&got[0], "a") && bcir_ecn_str_is(&got[1], "b"));
  CHECK(bcir_ecn_iterate(&w, &composite, &got, &n) == BCIR_ECN_REFUSED); /* no iteration of a Composite */
  CHECK(bcir_ecn_elements(&w, &composite, &got, &n) == BCIR_ECN_OK && n == 0); /* but a string takes its elements */
  const bcir_ecn_value *name = NULL, *chosen = NULL;
  CHECK(bcir_ecn_alternative(&w, &dict, &name, &chosen) == BCIR_ECN_REFUSED); /* two alternatives at once */
  dict.n = 1;
  CHECK(bcir_ecn_alternative(&w, &dict, &name, &chosen) == BCIR_ECN_OK && bcir_ecn_str_is(name, "a") && chosen->i == 1);
  CHECK(bcir_ecn_alternative(&w, &str, &name, &chosen) == BCIR_ECN_OK && bcir_ecn_str_is(name, "a")); /* `n, c = "ab"` */
  CHECK(bcir_ecn_alternative(&w, &one, &name, &chosen) == BCIR_ECN_REFUSED);

  bcir_ecn_transform to_octets; /* 24.19.1: only a composite of 8-bit elements becomes octets */
  memset(&to_octets, 0, sizeof to_octets);
  to_octets.kind = BCIR_ECN_T_COMPOSITE_TO_OCTETS;
  bcir_ecn_chain chain = {&to_octets, 1};
  const bcir_ecn_value *r = NULL;
  CHECK(bcir_ecn_transform_apply(&w, &chain, &composite, &r) == BCIR_ECN_REFUSED && w.reason == BCIR_ECN_WHY_UNIT);
  composite.unit = 8;
  CHECK(bcir_ecn_transform_apply(&w, &chain, &composite, &r) == BCIR_ECN_OK && r->kind == BCIR_ECN_V_BYTES);

  const bcir_ecn_bool wide = {1, 2, 0, NULL, NULL, NULL, {BCIR_ECN_REV_NONE, 1, 1}, NO_HANDLE};
  CHECK(bcir_ecn_write_bool(&w, &wide, &one) == BCIR_ECN_REFUSED && w.reason == BCIR_ECN_WHY_FIT); /* 2 in 1 bit */
}

static void test_the_runtimes_own_refusals(void) {
  bcir_ecn_writer w;
  uint8_t small[1];
  CHECK(bcir_ecn_begin(&w, small, sizeof small, scratch, sizeof scratch, N_NAMES, OUTER) == BCIR_ECN_OK);
  for (int k = 0; k < 8; ++k) CHECK(bcir_ecn_put_bit(&w, 1) == BCIR_ECN_OK);
  CHECK(bcir_ecn_put_bit(&w, 1) == BCIR_ECN_CAPACITY); /* never a short encoding */
  CHECK(bcir_ecn_begin(&w, out, sizeof out, scratch, 16, N_NAMES, OUTER) == BCIR_ECN_SCRATCH);
  CHECK(bcir_ecn_begin(&w, NULL, 4, scratch, sizeof scratch, N_NAMES, OUTER) == BCIR_ECN_ARG);
  CHECK(bcir_ecn_begin(&w, out, sizeof out, scratch, sizeof scratch, N_NAMES, N_NAMES) == BCIR_ECN_ARG);
  w = begin();
  int deep = 0;
  while (bcir_ecn_enter(&w) == BCIR_ECN_OK) ++deep;
  CHECK(deep == BCIR_ECN_MAX_DEPTH);
  bcir_ecn_writer w2 = begin(); /* seven bits, and no #OUTER to complete the octet */
  for (int k = 0; k < 7; ++k) CHECK(bcir_ecn_put_bit(&w2, 0) == BCIR_ECN_OK);
  size_t len = 0;
  CHECK(bcir_ecn_finish(&w2, 0, 0, &kZero, &kNoReversal, &len) == BCIR_ECN_REFUSED && w2.reason == BCIR_ECN_WHY_OCTETS);
}

int main(void) {
  test_the_frame_header();
  test_auxiliary_fields();
  test_scopes_containers_and_claims();
  test_transforms();
  test_reversal_padding_and_handles();
  test_values_as_python_reads_them();
  test_the_runtimes_own_refusals();
  if (failures) {
    printf("test_ecn: %d failures\n", failures);
    return 1;
  }
  printf("test_ecn: OK\n");
  return 0;
}
