/*===- fuzz_ecn_codec.c - libFuzzer entry for the codecs of X.692 from tables (bcir_ecn_codec.h) ----------------===
 *
 * The first octet picks one of the codecs of ecn_fixture_codec.c, which together have all that a table can have; the
 * next two say how much scratch memory there is at first, in units of eight octets; what is left is a message.
 *
 * - The answer is a verdict on the message, never that the caller has asked for something wrong, and there is a value
 *   exactly where the message has one.
 * - With less scratch memory there is the same answer, or that the memory is too small. With as much as the runtime
 *   tells ahead of the call it is never too small, for a message as for a value that is written.
 * - Within a bound that a caller sets on the elements that take no bits, which the two octets of the scratch memory
 *   say as well, there is the same answer, or that the message is beyond the bound; the scratch memory that is told
 *   for the bound is enough, and no more than is told without one.
 * - What was read can be written without what the decoder marks, which nobody has to give. Not each message is one that
 *   an encoder writes, so it may refuse; but what it writes is read as the same value, and is written the same way
 *   again. An output that is too small is told with the size that is needed.
 *
 * bcir/tests/test_cgen_ecn_codec.py holds the answers themselves to the oracle's.
 *===----------------------------------------------------------------------===*/
#include "ecn_codec_text.h"
#include "ecn_fixture_codec.c" /* a unit of the harness, whose tables a fuzzer has as text: a source has one unit */

#define ECN_CODEC(codec) &ecn_fixture_##codec,
#define ECN_WRITES(codec, bits, octets, value, read)
#define ECN_NO_ENCODING(codec, value, where)
#define ECN_REFUSES(codec, octets, where)
static const bcir_ecn_codec *const kCodecs[] = {
#include "ecn_fixture_cases.inc"
};

enum { HEAD = 3, SCRATCH = 1 << 16, MOST = 1 << 26 };

static void hold(int cond, const char *said) {
  if (cond) return;
  fprintf(stderr, "fuzz_ecn_codec: %s\n", said);
  abort();
}

/* The text of a value, by its own memory until `ecn_clean`. */
static const char *shown(const bcir_ecn_value *value, int how) {
  ecn_text t = {NULL, 0, 0};
  char *out;
  ecn_show_value(&t, value, how);
  out = (char *)ecn_room(t.held + 1u);
  memcpy(out, t.of, t.held + 1u);
  free(t.of);
  return out;
}

static bcir_ecn_status read_message(const bcir_ecn_codec *codec, const uint8_t *data, size_t size, size_t scratch,
                                    const bcir_ecn_value **value, uint64_t *bits) {
  bcir_ecn_why why;
  bcir_ecn_status got;
  uint8_t *given = (uint8_t *)ecn_room(size);
  if (size) memcpy(given, data, size);
  got = bcir_ecn_decode(codec, given, size, value, bits, ecn_room(scratch), scratch, &why);
  hold(got != BCIR_ECN_ARG && got != BCIR_ECN_CAPACITY, "a decoder says that it was asked for something wrong");
  hold((got == BCIR_ECN_OK) == (*value != NULL), "a value without a message that has it, or the other way round");
  hold((got == BCIR_ECN_OK) == (why.what == NULL), "a cause without a refusal, or the other way round");
  hold(got != BCIR_ECN_OK || *bits <= 8u * (uint64_t)size, "more bits than there are");
  return got;
}

/* How many values a value is made of, itself among them. */
static size_t values_of(const bcir_ecn_value *value) {
  size_t parts = value->form == BCIR_ECN_CHOSEN ? 1u : value->form >= BCIR_ECN_LIST ? value->count : 0u, i, count = 1;
  const bcir_ecn_value *at = parts ? value->of.first : NULL;
  for (i = 0; i < parts && at != NULL; i++, at = at->next) count += values_of(at);
  return count;
}

/* Writes what was read, but for what nobody has to give. */
static bcir_ecn_status write_again(const bcir_ecn_codec *codec, const bcir_ecn_value *value, uint8_t **out,
                                   uint64_t *bits) {
  bcir_ecn_value given;
  bcir_ecn_status got;
  uint64_t same = 0;
  size_t size, told;
  const char *text = shown(value, ECN_NEEDED);
  ecn_read_value(&text, &given);
  got = bcir_ecn_encode(codec, &given, NULL, 0, bits, ecn_room(SCRATCH), SCRATCH, NULL);
  hold(got != BCIR_ECN_ARG, "an encoder says that it was asked for something wrong");
  if (got != BCIR_ECN_CAPACITY && got != BCIR_ECN_OK) return got;
  size = (size_t)((*bits + 7u) / 8u);
  hold((got == BCIR_ECN_OK) == (size == 0u), "an output of no octets is too small for any");
  *out = (uint8_t *)ecn_room(size);
  got = bcir_ecn_encode(codec, &given, *out, size, &same, ecn_room(SCRATCH), SCRATCH, NULL);
  hold(got == BCIR_ECN_OK && same == *bits, "an output of the size that was told is not enough");
  told = bcir_ecn_encode_scratch(codec, values_of(&given), size);
  hold(told != 0u, "no scratch memory is told for a value");
  if (told <= MOST) {
    uint8_t *again = (uint8_t *)ecn_room(size);
    got = bcir_ecn_encode(codec, &given, again, size, &same, ecn_room(told), told, NULL);
    hold(got == BCIR_ECN_OK && same == *bits, "the scratch memory that is told for a value is too small");
    hold(size == 0u || memcmp(again, *out, size) == 0, "another encoding with the scratch memory that is told");
  }
  return got;
}

/* Whether two values are the same one, but for what an encoder may set otherwise than another one has. */
static int is_same(const bcir_ecn_value *one, const bcir_ecn_value *other) {
  size_t i, parts = one->count, size = one->count;
  const bcir_ecn_value *a = one->of.first, *b = other->of.first;
  if (one->mark == BCIR_ECN_SET_BY_ENCODER || other->mark == BCIR_ECN_SET_BY_ENCODER) return 1;
  if (one->form != other->form) return 0;
  if (one->form == BCIR_ECN_INTEGER || one->form == BCIR_ECN_BOOLEAN) return one->of.number == other->of.number;
  if (one->form < BCIR_ECN_BITS) return 1;
  if (one->count != other->count) return 0;
  if (one->form == BCIR_ECN_BITS) size = (one->count + 7u) / 8u;
  if (one->form == BCIR_ECN_BITS || one->form == BCIR_ECN_OCTETS)
    return size == 0u || memcmp(one->of.octets, other->of.octets, size) == 0;
  if (one->form == BCIR_ECN_TEXT)
    return size == 0u || memcmp(one->of.text, other->of.text, size * sizeof *one->of.text) == 0;
  if (one->form == BCIR_ECN_CHOSEN) parts = 1;
  for (i = 0; i < parts; i++, a = a->next, b = b->next)
    if (!is_same(a, b)) return 0;
  return 1;
}

/* Within a caller's bound: the answer that there is without one, `got` with `value` and `bits`, or that the message is
 * beyond the bound, by the scratch memory that is told for the bound. `told` is what is told without one. */
static void within_a_bound(const bcir_ecn_codec *codec, uint32_t most, const uint8_t *data, size_t size,
                           bcir_ecn_status got, const bcir_ecn_value *value, uint64_t bits, size_t told) {
  const bcir_ecn_value *read = NULL;
  bcir_ecn_bounds bounds;
  bcir_ecn_status status;
  bcir_ecn_why why;
  uint64_t used = 0;
  uint8_t *given = (uint8_t *)ecn_room(size);
  size_t room;
  bounds.empty = 1u << 20;
  hold(bcir_ecn_decode_scratch_within(codec, &bounds, size) == told, "the runtime's own bound is told another amount");
  hold(bcir_ecn_decode_scratch_within(codec, NULL, size) == told, "no bounds are told another amount");
  bounds.empty = most;
  room = bcir_ecn_decode_scratch_within(codec, &bounds, size);
  hold(room != 0u && room <= told, "more scratch memory is told within a bound than without one");
  if (room > MOST) return;
  if (size) memcpy(given, data, size);
  status = bcir_ecn_decode_within(codec, &bounds, given, size, &read, &used, ecn_room(room), room, &why);
  hold(status != BCIR_ECN_ARG && status != BCIR_ECN_CAPACITY, "a decoder within a bound says that it was asked wrong");
  hold(status != BCIR_ECN_SCRATCH, "the scratch memory that is told within a bound is too small");
  hold((status == BCIR_ECN_OK) == (read != NULL), "a value within a bound without a message that has it");
  hold((status == BCIR_ECN_OK) == (why.what == NULL), "a cause within a bound without a refusal");
  if (got == BCIR_ECN_SCRATCH) return;
  hold(status == got || status == BCIR_ECN_BOUND, "another answer within a bound than without one, or the bound");
  if (status != BCIR_ECN_OK) return;
  hold(used == bits && strcmp(shown(read, ECN_MARKED), shown(value, ECN_MARKED)) == 0, "another value within a bound");
}

static void one_message(const bcir_ecn_codec *codec, size_t least, uint32_t most, const uint8_t *data, size_t size) {
  const bcir_ecn_value *value = NULL, *less = NULL, *back = NULL, *enough = NULL;
  uint64_t bits = 0, few = 0, written = 0, used = 0, again = 0, all = 0;
  uint8_t *out = NULL, *more = NULL;
  const size_t told = bcir_ecn_decode_scratch(codec, size);
  bcir_ecn_status first = read_message(codec, data, size, least, &less, &few);
  bcir_ecn_status got = read_message(codec, data, size, SCRATCH, &value, &bits);
  if (first != BCIR_ECN_SCRATCH) {
    hold(first == got && few == bits, "another answer with less scratch memory");
    hold(got != BCIR_ECN_OK || strcmp(shown(less, ECN_MARKED), shown(value, ECN_MARKED)) == 0,
         "another value with less scratch memory");
  }
  hold(told != 0u, "no scratch memory is told for a message");
  if (told <= MOST) {
    first = read_message(codec, data, size, told, &enough, &all);
    hold(first != BCIR_ECN_SCRATCH, "the scratch memory that is told for a message is too small");
    hold(got == BCIR_ECN_SCRATCH || (first == got && all == bits),
         "another answer with the scratch memory that is told");
  }
  within_a_bound(codec, most, data, size, got, value, bits, told);
  if (got != BCIR_ECN_OK || write_again(codec, value, &out, &written) != BCIR_ECN_OK) return;
  got = read_message(codec, out, (size_t)((written + 7u) / 8u), SCRATCH, &back, &used);
  if (got == BCIR_ECN_SCRATCH) return;
  /* where nothing fills an octet, a decoder may take the zeros behind the last bit for something */
  if (written % 8u != 0u && (got != BCIR_ECN_OK || used != written)) return;
  hold(got == BCIR_ECN_OK && used == written, "what an encoder has written is no encoding");
  hold(is_same(value, back), "what an encoder has written has another value");
  got = write_again(codec, back, &more, &again);
  hold(got == BCIR_ECN_OK && again == written, "a value is written in two ways");
  hold(written == 0u || memcmp(out, more, (size_t)((written + 7u) / 8u)) == 0, "a value is written in two ways");
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const size_t codecs = sizeof kCodecs / sizeof kCodecs[0];
  if (size < HEAD) return 0;
  one_message(kCodecs[data[0] % codecs], 8u * (data[1] * 256u + data[2]) % (SCRATCH + 8u),
              (uint32_t)(data[1] ^ data[2]) % 24u, data + HEAD, size - HEAD);
  ecn_clean();
  return 0;
}
