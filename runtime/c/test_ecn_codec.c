/*===- test_ecn_codec.c - the codecs of X.692 from tables, by what they answer (bcir_ecn_codec.h) ---------------===
 *
 * The tables are `ecn_fixture_codec.c`'s, which bcir/asn1/cgen_ecn_codec.py writes for the specifications of
 * bcir/tests/ecn_codec_fixtures.py, and together they have all that a table can have. `ecn_fixture_cases.inc` has what
 * bcir/asn1/ecn_codec.py says of some values and octets of each. This holds the runtime to them, and to what its header
 * says beside: which components a decoder marks, and that these need not be given to write the same again; an output or
 * a scratch memory that is too small by anything, one that stands anywhere, and arguments that are missing.
 *
 *   test_ecn_codec            prints `test_ecn_codec: OK`, or what does not hold
 *   test_ecn_codec --answers  prints the answer to each encoding with any one bit of it turned, or cut at any octet:
 *                             <codec> <octets> <status> <bits> <the value, or where something is wrong>
 *
 * The answers have to be the same however the runtime is compiled (tools/c/sections/ecn_codec.sh), and those of the
 * Python rail (bcir/tests/test_cgen_ecn_codec.py, which also has the random specifications).
 *===----------------------------------------------------------------------===*/
#include "ecn_codec_text.h"
#include "ecn_fixture_codec.h"

static int failures = 0;
#define CHECK(cond, said)                                                                        \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      failures++;                                                                                \
      fprintf(stderr, "test_ecn_codec: %s:%d: %s: %s\n", __FILE__, __LINE__, #cond, said);       \
    }                                                                                            \
  } while (0)

/* What a case is about, and what it says: `octets` as hex digits, values as `ecn_codec_text.h` has them. */
typedef struct sample {
  const char *name;
  const bcir_ecn_codec *codec;
  uint64_t bits;
  const char *octets, *value, *read, *where;
} sample;

#define ECN_CODEC(codec)
#define ECN_WRITES(codec, bits, octets, value, read) {#codec, &ecn_fixture_##codec, bits, octets, value, read, NULL},
#define ECN_NO_ENCODING(codec, value, where)
#define ECN_REFUSES(codec, octets, where)
static const sample kWritten[] = {
#include "ecn_fixture_cases.inc"
};
#undef ECN_WRITES
#undef ECN_NO_ENCODING
#define ECN_WRITES(codec, bits, octets, value, read)
#define ECN_NO_ENCODING(codec, value, where) {#codec, &ecn_fixture_##codec, 0, NULL, value, NULL, where},
static const sample kUnwritten[] = {
#include "ecn_fixture_cases.inc"
};
#undef ECN_NO_ENCODING
#undef ECN_REFUSES
#define ECN_NO_ENCODING(codec, value, where)
#define ECN_REFUSES(codec, octets, where) {#codec, &ecn_fixture_##codec, 0, octets, NULL, NULL, where},
static const sample kUnread[] = {
#include "ecn_fixture_cases.inc"
};
#define COUNT(table) (sizeof(table) / sizeof(table)[0])

enum { SCRATCH = 1 << 16 };

/* The answer to one question: the status, and what comes with it. */
typedef struct answer {
  bcir_ecn_status status;
  uint64_t bits;
  bcir_ecn_why why;
  const bcir_ecn_value *value; /* what a decoder read */
  uint8_t *octets;             /* what an encoder wrote */
} answer;

static answer decode(const bcir_ecn_codec *codec, const uint8_t *octets, size_t size, size_t scratch) {
  answer a;
  memset(&a, 0, sizeof a);
  a.status = bcir_ecn_decode(codec, octets, size, &a.value, &a.bits, ecn_room(scratch), scratch, &a.why);
  return a;
}

static answer encode(const bcir_ecn_codec *codec, const bcir_ecn_value *value, size_t capacity, size_t scratch) {
  answer a;
  memset(&a, 0, sizeof a);
  a.octets = (uint8_t *)ecn_room(capacity);
  a.status = bcir_ecn_encode(codec, value, a.octets, capacity, &a.bits, ecn_room(scratch), scratch, &a.why);
  return a;
}

static const bcir_ecn_value *value_of(const char *text) {
  bcir_ecn_value *made = (bcir_ecn_value *)ecn_room(sizeof *made);
  ecn_read_value(&text, made);
  return made;
}

/* The octets that hex digits stand for. */
static const uint8_t *octets_of(const char *digits, size_t *size) {
  *size = strlen(digits) / 2u;
  return ecn_read_octets(&digits, *size);
}

/* A value as text, by its own memory until `ecn_clean`. */
static const char *shown(const bcir_ecn_value *value, int how) {
  ecn_text t = {NULL, 0, 0};
  char *out;
  ecn_show_value(&t, value, how);
  out = (char *)ecn_room(t.held + 1u);
  memcpy(out, t.of, t.held + 1u);
  free(t.of);
  return out;
}

static int reads(const bcir_ecn_value *value, const char *text) {
  const char *got = shown(value, ECN_MARKED);
  if (strcmp(got, text) == 0) return 1;
  fprintf(stderr, "test_ecn_codec: %s\n  is not %s\n", got, text);
  return 0;
}

/* Whether an encoder's answer is this encoding, with zeros behind it up to the octet. */
static int wrote(const answer *a, const sample *of) {
  size_t size;
  const uint8_t *octets = octets_of(of->octets, &size);
  return a->status == BCIR_ECN_OK && a->bits == of->bits && size == (of->bits + 7u) / 8u &&
         memcmp(a->octets, octets, size) == 0;
}

/* --- what the oracle says ----------------------------------------------------------------------------------------- */

static void test_each_value_has_its_encoding_and_comes_back(void) {
  size_t i;
  for (i = 0; i < COUNT(kWritten); i++, ecn_clean()) {
    const sample *of = &kWritten[i];
    size_t size;
    const uint8_t *octets = octets_of(of->octets, &size);
    answer a = encode(of->codec, value_of(of->value), size, SCRATCH), b;
    CHECK(wrote(&a, of), of->name);
    a = decode(of->codec, octets, size, SCRATCH);
    CHECK(a.status == BCIR_ECN_OK && a.bits == of->bits && a.why.where == NULL && a.why.what == NULL, of->name);
    if (a.status != BCIR_ECN_OK) continue;
    CHECK(reads(a.value, of->read), of->name);
    /* without what is marked it is written the same way, and as it is it can be written: it is the same value */
    b = encode(of->codec, value_of(shown(a.value, ECN_NEEDED)), size, SCRATCH);
    CHECK(wrote(&b, of), of->name);
    b = encode(of->codec, a.value, 256, SCRATCH);
    CHECK(b.status == BCIR_ECN_OK, of->name);
    b = decode(of->codec, b.octets, (size_t)((b.bits + 7u) / 8u), SCRATCH);
    CHECK(b.status == BCIR_ECN_OK && strcmp(shown(b.value, ECN_ALONE), shown(a.value, ECN_ALONE)) == 0, of->name);
  }
}

/* Whether an answer is a refusal, at the place that the oracle names or within it: that has PER encode a type as one,
 * whose components the tables have. */
static int refused(const answer *a, const char *where) {
  return a->status == BCIR_ECN_REFUSED && a->value == NULL && a->why.where != NULL && a->why.what != NULL &&
         strncmp(a->why.where, where, strlen(where)) == 0;
}

static void test_what_is_no_value_and_what_is_no_encoding(void) {
  size_t i, size;
  for (i = 0; i < COUNT(kUnwritten); i++, ecn_clean()) {
    answer a = encode(kUnwritten[i].codec, value_of(kUnwritten[i].value), 256, SCRATCH);
    CHECK(refused(&a, kUnwritten[i].where), kUnwritten[i].name);
  }
  for (i = 0; i < COUNT(kUnread); i++, ecn_clean()) {
    const uint8_t *octets = octets_of(kUnread[i].octets, &size);
    answer a = decode(kUnread[i].codec, octets, size, SCRATCH);
    CHECK(refused(&a, kUnread[i].where), kUnread[i].name);
  }
}

/* --- what the header says ----------------------------------------------------------------------------------------- */

/* An output that is too small has no octet written behind it, and the number of bits is told all the same. */
static void test_an_output_that_is_too_small(void) {
  size_t i, capacity, at;
  for (i = 0; i < COUNT(kWritten); i++, ecn_clean()) {
    const sample *of = &kWritten[i];
    const bcir_ecn_value *value = value_of(of->value);
    size_t size = strlen(of->octets) / 2u;
    unsigned char *scratch = (unsigned char *)ecn_room(SCRATCH);
    uint64_t bits = 0;
    CHECK(bcir_ecn_encode(of->codec, value, NULL, 0, &bits, scratch, SCRATCH, NULL) == BCIR_ECN_CAPACITY &&
              bits == of->bits,
          of->name);
    for (capacity = 0; capacity < size; capacity++) {
      uint8_t out[64];
      memset(out, 0xa5, sizeof out);
      CHECK(bcir_ecn_encode(of->codec, value, out, capacity, &bits, scratch, SCRATCH, NULL) == BCIR_ECN_CAPACITY &&
                bits == of->bits,
            of->name);
      for (at = capacity; at < sizeof out; at++) CHECK(out[at] == 0xa5, of->name);
    }
  }
}

/* With less scratch memory than some size there is no answer but that, and from this size on none but the right one,
 * wherever the memory begins. */
static void test_a_scratch_memory_of_any_size_and_place(void) {
  size_t i, size, room, off;
  for (i = 0; i < COUNT(kWritten); i++) {
    const sample *of = &kWritten[i];
    size_t least[2] = {0, 0};
    for (room = 0; room <= SCRATCH && !(least[0] && least[1]); room += 8, ecn_clean()) {
      const uint8_t *octets = octets_of(of->octets, &size);
      answer read = decode(of->codec, octets, size, room), made = encode(of->codec, value_of(of->value), size, room);
      if (!least[0] && read.status != BCIR_ECN_SCRATCH) {
        least[0] = room;
        CHECK(read.status == BCIR_ECN_OK && reads(read.value, of->read), of->name);
      }
      if (!least[1] && made.status != BCIR_ECN_SCRATCH) {
        least[1] = room;
        CHECK(wrote(&made, of), of->name);
      }
    }
    CHECK(least[0] > 0 && least[1] > 0, of->name);
    for (off = 1; off < 16; off++, ecn_clean()) {
      const uint8_t *octets = octets_of(of->octets, &size);
      unsigned char *memory = (unsigned char *)ecn_room(SCRATCH + 16u);
      const bcir_ecn_value *value = NULL;
      answer a;
      memset(&a, 0, sizeof a);
      a.status = bcir_ecn_decode(of->codec, octets, size, &value, &a.bits, memory + off, SCRATCH, &a.why);
      CHECK(a.status == BCIR_ECN_OK && reads(value, of->read), of->name);
      a.octets = (uint8_t *)ecn_room(size);
      memory = (unsigned char *)ecn_room(SCRATCH + 16u);
      a.status =
          bcir_ecn_encode(of->codec, value_of(of->value), a.octets, size, &a.bits, memory + off, SCRATCH, &a.why);
      CHECK(wrote(&a, of), of->name);
    }
  }
}

static void test_arguments_that_are_missing(void) {
  const bcir_ecn_codec *codec = &ecn_fixture_listed;
  const char *text = "g3:114,101,100, ";
  const bcir_ecn_value *value = value_of(text), *read = value;
  unsigned char *scratch = (unsigned char *)ecn_room(SCRATCH);
  uint8_t out[1] = {0};
  uint64_t bits = 9;
  bcir_ecn_why why = {"before", "before"};
  CHECK(bcir_ecn_encode(NULL, value, out, 1, &bits, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no codec");
  CHECK(bits == 0 && why.where == NULL && why.what == NULL, "what an answer without a cause has");
  CHECK(bcir_ecn_encode(codec, NULL, out, 1, &bits, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no value");
  CHECK(bcir_ecn_encode(codec, value, out, 1, NULL, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no bits");
  CHECK(bcir_ecn_encode(codec, value, out, 1, &bits, NULL, 0, &why) == BCIR_ECN_ARG, "no scratch memory");
  CHECK(bcir_ecn_encode(codec, value, NULL, 1, &bits, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no output");
  CHECK(bcir_ecn_encode(codec, value, out, 1, &bits, scratch, SCRATCH, NULL) == BCIR_ECN_OK && out[0] == 0x2a, text);
  CHECK(bcir_ecn_decode(NULL, out, 1, &read, &bits, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no codec");
  CHECK(bits == 0 && read == NULL, "what an answer without a value has");
  CHECK(bcir_ecn_decode(codec, NULL, 1, &read, &bits, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no octets");
  CHECK(bcir_ecn_decode(codec, out, 1, NULL, &bits, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no place for the value");
  CHECK(bcir_ecn_decode(codec, out, 1, &read, NULL, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no bits");
  CHECK(bcir_ecn_decode(codec, out, 1, &read, &bits, NULL, 0, &why) == BCIR_ECN_ARG, "no scratch memory");
  CHECK(bcir_ecn_decode(codec, NULL, 0, &read, &bits, scratch, SCRATCH, &why) == BCIR_ECN_REFUSED && read == NULL,
        "no octets are an encoding that is cut");
  CHECK(bcir_ecn_decode(codec, out, 1, &read, &bits, scratch, SCRATCH, NULL) == BCIR_ECN_OK && reads(read, text), text);
  ecn_clean();
}

/* The names that the tables' header has for components and alternatives: a value put together by them, and read. */
static void test_a_value_by_the_names_of_its_components(void) {
  static const uint8_t body[2] = {'o', 'k'};
  static const uint32_t mark[4] = {'T', 'I', 'D', 'E'};
  enum { TABLE = ecn_fixture_table_rest + 1, REST = ecn_fixture_table_rest_body + 1 };
  bcir_ecn_value table[TABLE], rest[REST], whole;
  const bcir_ecn_value *read, *inner;
  answer a;
  size_t i;
  memset(table, 0, sizeof table);
  memset(rest, 0, sizeof rest);
  memset(&whole, 0, sizeof whole);
  for (i = 1; i < COUNT(table); i++) table[i - 1u].next = &table[i];
  for (i = 1; i < COUNT(rest); i++) rest[i - 1u].next = &rest[i];
  whole.form = table[ecn_fixture_table_rest].form = BCIR_ECN_PARTS;
  whole.count = COUNT(table);
  whole.of.first = table;
  table[ecn_fixture_table_mark].form = BCIR_ECN_TEXT;
  table[ecn_fixture_table_mark].count = 4;
  table[ecn_fixture_table_mark].of.text = mark;
  table[ecn_fixture_table_rest].count = COUNT(rest);
  table[ecn_fixture_table_rest].of.first = rest;
  rest[ecn_fixture_table_rest_revision].form = BCIR_ECN_INTEGER;
  rest[ecn_fixture_table_rest_revision].of.number = 3;
  rest[ecn_fixture_table_rest_body].form = BCIR_ECN_OCTETS;
  rest[ecn_fixture_table_rest_body].count = sizeof body;
  rest[ecn_fixture_table_rest_body].of.octets = body;
  a = encode(&ecn_fixture_table, &whole, 64, SCRATCH);
  CHECK(a.status == BCIR_ECN_OK && a.bits == 96, "a table of twelve octets");
  a = decode(&ecn_fixture_table, a.octets, 12, SCRATCH);
  CHECK(a.status == BCIR_ECN_OK, "a table");
  if (a.status != BCIR_ECN_OK) return;
  read = bcir_ecn_part(a.value, ecn_fixture_table_length);
  CHECK(read->form == BCIR_ECN_INTEGER && read->of.number == 12 && read->mark == BCIR_ECN_SET_BY_ENCODER, "length");
  read = bcir_ecn_part(a.value, ecn_fixture_table_rest);
  CHECK(read->form == BCIR_ECN_PARTS && read->mark == 0, "rest");
  inner = bcir_ecn_part(read, ecn_fixture_table_rest_body);
  CHECK(inner->form == BCIR_ECN_OCTETS && inner->count == 2 && memcmp(inner->of.octets, body, 2) == 0, "body");
  CHECK(bcir_ecn_part(read, REST) == NULL && bcir_ecn_part(inner, 0) == NULL && bcir_ecn_part(NULL, 0) == NULL,
        "what is no part");
  a = decode(&ecn_fixture_chain, (const uint8_t *)"\x72", 1, SCRATCH);
  read = a.status == BCIR_ECN_OK ? bcir_ecn_part(bcir_ecn_part(a.value, 0), ecn_fixture_chain_what) : NULL;
  CHECK(read != NULL && read->form == BCIR_ECN_CHOSEN && read->count == ecn_fixture_chain_what_small, "an alternative");
  read = read == NULL ? NULL : read->of.first;
  CHECK(read != NULL && read->form == BCIR_ECN_INTEGER && read->of.number == 9, "its value");
  ecn_clean();
}

/* --- all that is near --------------------------------------------------------------------------------------------- */

static void say(const sample *of, const uint8_t *octets, size_t size) {
  uint8_t *given = (uint8_t *)ecn_room(size);
  ecn_text line = {NULL, 0, 0};
  answer a;
  if (size) memcpy(given, octets, size);
  a = decode(of->codec, given, size, SCRATCH);
  ecn_put(&line, "%s ", of->name);
  ecn_put_octets(&line, given, size);
  ecn_put(&line, " %d %" PRIu64 " ", (int)a.status, a.bits);
  if (a.status == BCIR_ECN_OK)
    ecn_show_value(&line, a.value, ECN_MARKED);
  else
    ecn_put(&line, "%s: %s", a.why.where ? a.why.where : "?", a.why.what ? a.why.what : "?");
  puts(line.of);
  free(line.of);
}

static void all_answers(void) {
  size_t i, at, size;
  for (i = 0; i < COUNT(kWritten); i++, ecn_clean()) {
    const sample *of = &kWritten[i];
    const uint8_t *right = octets_of(of->octets, &size);
    uint8_t *octets = (uint8_t *)ecn_room(size);
    memcpy(octets, right, size);
    for (at = 0; at < size; at++) say(of, octets, at);
    for (at = 0; at < 8u * size; at++) {
      octets[at / 8u] ^= (uint8_t)(0x80u >> (at % 8u));
      say(of, octets, size);
      octets[at / 8u] ^= (uint8_t)(0x80u >> (at % 8u));
    }
  }
}

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--answers") == 0) {
    all_answers();
    return 0;
  }
  if (argc != 1) {
    fprintf(stderr, "usage: test_ecn_codec [--answers]\n");
    return 2;
  }
  test_each_value_has_its_encoding_and_comes_back();
  test_what_is_no_value_and_what_is_no_encoding();
  test_an_output_that_is_too_small();
  test_a_scratch_memory_of_any_size_and_place();
  test_arguments_that_are_missing();
  test_a_value_by_the_names_of_its_components();
  if (failures) {
    fprintf(stderr, "test_ecn_codec: %d failure(s)\n", failures);
    return 1;
  }
  printf("test_ecn_codec: OK\n");
  return 0;
}
