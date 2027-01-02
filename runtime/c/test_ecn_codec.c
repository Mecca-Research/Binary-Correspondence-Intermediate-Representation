/*===- test_ecn_codec.c - the codecs of X.692 from tables, by what they answer (bcir_ecn_codec.h) ---------------===
 *
 * The tables are `ecn_fixture_codec.c`'s, which bcir/asn1/cgen_ecn_codec.py writes for the specifications of
 * bcir/tests/ecn_codec_fixtures.py, and together they have all that a table can have. `ecn_fixture_cases.inc` has what
 * bcir/asn1/ecn_codec.py says of some values and octets of each. This holds the runtime to them, and to what its header
 * says beside: which components a decoder marks, and that these need not be given to write the same again; an output or
 * a scratch memory that is too small by anything, one that stands anywhere, one of just the size that the runtime tells
 * ahead, and arguments that are missing. Values that are put together wrong, a set that says more elements than the
 * memory holds, and tables that nothing generates, have an answer too.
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

/* A cause belongs to each answer but OK, whatever stood where it goes. */
static void has_a_cause(const answer *a) {
  CHECK(a->status == BCIR_ECN_OK ? a->why.where == NULL && a->why.what == NULL : a->why.what != NULL, "a cause");
}

static answer decode(const bcir_ecn_codec *codec, const uint8_t *octets, size_t size, size_t scratch) {
  answer a;
  memset(&a, 0, sizeof a);
  a.why.where = a.why.what = "";
  a.status = bcir_ecn_decode(codec, octets, size, &a.value, &a.bits, ecn_room(scratch), scratch, &a.why);
  has_a_cause(&a);
  return a;
}

/* The same within a caller's bound on the elements that take no bits. */
static answer decode_within(const bcir_ecn_codec *codec, uint32_t empty, const uint8_t *octets, size_t size,
                            size_t scratch) {
  bcir_ecn_bounds bounds;
  answer a;
  memset(&a, 0, sizeof a);
  bounds.empty = empty;
  a.why.where = a.why.what = "";
  a.status = bcir_ecn_decode_within(codec, &bounds, octets, size, &a.value, &a.bits, ecn_room(scratch), scratch, &a.why);
  has_a_cause(&a);
  return a;
}

static answer encode(const bcir_ecn_codec *codec, const bcir_ecn_value *value, size_t capacity, size_t scratch) {
  answer a;
  memset(&a, 0, sizeof a);
  a.why.where = a.why.what = "";
  a.octets = (uint8_t *)ecn_room(capacity);
  a.status = bcir_ecn_encode(codec, value, a.octets, capacity, &a.bits, ecn_room(scratch), scratch, &a.why);
  has_a_cause(&a);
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
  const bcir_ecn_bounds few = {0};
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
  /* within bounds: the same, and no bounds are the runtime's own */
  bits = 9;
  CHECK(bcir_ecn_decode_within(NULL, &few, out, 1, &read, &bits, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no codec");
  CHECK(bits == 0 && read == NULL && why.where == NULL && why.what == NULL, "what such an answer has");
  CHECK(bcir_ecn_decode_within(codec, &few, NULL, 1, &read, &bits, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no octets");
  CHECK(bcir_ecn_decode_within(codec, &few, out, 1, NULL, &bits, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no place");
  CHECK(bcir_ecn_decode_within(codec, &few, out, 1, &read, NULL, scratch, SCRATCH, &why) == BCIR_ECN_ARG, "no bits");
  CHECK(bcir_ecn_decode_within(codec, &few, out, 1, &read, &bits, NULL, 0, &why) == BCIR_ECN_ARG, "no scratch memory");
  CHECK(bcir_ecn_decode_within(codec, NULL, out, 1, &read, &bits, scratch, SCRATCH, NULL) == BCIR_ECN_OK &&
            reads(read, text),
        "no bounds");
  CHECK(bcir_ecn_decode_within(codec, &few, out, 1, &read, &bits, scratch, SCRATCH, NULL) == BCIR_ECN_OK &&
            reads(read, text),
        "a bound that the message is within");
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
  rest[ecn_fixture_table_rest_sum] = rest[ecn_fixture_table_rest_revision];
  rest[ecn_fixture_table_rest_sum].next = &rest[ecn_fixture_table_rest_sum + 1];
  CHECK(encode(&ecn_fixture_table, &whole, 64, SCRATCH).status == BCIR_ECN_REFUSED, "a value for a checksum");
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

/* The last part of each list, structure and choice in a value leads nowhere, so that one part more than there are is
 * one that is lacking. */
static void end_parts(bcir_ecn_value *value) {
  size_t left = value->form == BCIR_ECN_CHOSEN ? 1u : value->count;
  bcir_ecn_value *at = NULL;
  if (value->form != BCIR_ECN_LIST && value->form != BCIR_ECN_PARTS && value->form != BCIR_ECN_CHOSEN) return;
  for (; left > 0u; left--) {
    at = (bcir_ecn_value *)(at == NULL ? value->of.first : at->next);
    end_parts(at);
  }
  if (at != NULL) at->next = NULL;
}

/* The part number `n` of all that are in a value, itself being the first, or NULL where there are fewer. */
static bcir_ecn_value *any_part(bcir_ecn_value *value, size_t *n) {
  const bcir_ecn_value *at;
  bcir_ecn_value *found = NULL;
  if ((*n)-- == 0u) return value;
  if (value->form != BCIR_ECN_LIST && value->form != BCIR_ECN_PARTS && value->form != BCIR_ECN_CHOSEN) return NULL;
  for (at = value->of.first; at != NULL && found == NULL; at = at->next) found = any_part((bcir_ecn_value *)at, n);
  return found;
}

/* Parts of no form or of one that nothing at their place has, and fewer parts than a value says: an answer, and for a
 * list or one part more than there are always a refusal. What a structure or a choice lacks is NOTHING. */
static void test_a_value_that_is_put_together_wrong(void) {
  static const uint8_t forms[] = {BCIR_ECN_NOTHING, BCIR_ECN_NULL, BCIR_ECN_BOOLEAN, BCIR_ECN_CHOSEN + 1, 255};
  size_t i, at, way, tried = 0;
  for (i = 0; i < COUNT(kWritten); i++) {
    const sample *of = &kWritten[i];
    int there = 1;
    for (at = 0; there; at++) {
      for (way = 0; way < COUNT(forms) + 8u; way++, ecn_clean()) {
        const char *text = of->value;
        bcir_ecn_value value, *part;
        size_t n = at;
        int wrong;
        answer a;
        ecn_read_value(&text, &value);
        end_parts(&value);
        part = any_part(&value, &n);
        there = part != NULL;
        if (!there) break;
        if (way < COUNT(forms)) {
          part->form = forms[way];
          part->of.number = 0;
          wrong = forms[way] > BCIR_ECN_CHOSEN;
        } else {
          const bcir_ecn_value **from = &part->of.first;
          size_t left = way - COUNT(forms);
          wrong = part->form == BCIR_ECN_LIST || (part->form == BCIR_ECN_PARTS && left == 0u);
          if (part->form != BCIR_ECN_LIST && part->form != BCIR_ECN_PARTS && part->form != BCIR_ECN_CHOSEN) break;
          if (left == 0u) {
            part->count++;
          } else {
            for (; left > 1u && *from != NULL; left--) from = &((bcir_ecn_value *)*from)->next;
            if (*from == NULL) break;
            *from = NULL;
          }
        }
        tried++;
        a = encode(of->codec, &value, 256, SCRATCH);
        CHECK(a.status == BCIR_ECN_REFUSED || (!wrong && a.status == BCIR_ECN_OK), of->name);
      }
    }
    ecn_clean();
  }
  CHECK(tried > 500, "values that are put together wrong");
}

/* Tables with another operation in the place of a component's, or of the outermost one. */
typedef struct patched {
  bcir_ecn_codec codec;
  bcir_ecn_whole whole;
  bcir_ecn_op op, component;
  bcir_ecn_parts parts;
  bcir_ecn_member member[8];
} patched;

static void patch(patched *p, const bcir_ecn_codec *codec, uint32_t component) {
  p->codec = *codec;
  p->whole = *codec->whole;
  p->op = *p->whole.op;
  p->parts = *p->op.of.parts;
  memcpy(p->member, p->parts.member, p->parts.members * sizeof p->member[0]);
  p->component = *p->member[component].op;
  p->member[component].op = &p->component;
  p->parts.member = p->member;
  p->op.of.parts = &p->parts;
  p->whole.op = &p->op;
  p->codec.whole = &p->whole;
}

/* X.691 22.1: each element of a set in the order of its elements' encodings is kept by itself, so a set that says more
 * of them than the memory has room for is told so before one is looked at: also where what all of them take is a
 * number that begins anew, as it does for this many on a machine of 64 bits. */
static void test_a_set_that_says_more_elements_than_the_memory_holds(void) {
  const char *text = "i3 h2 j0 d1 j0 d0 a a ";
  const size_t many[] = {SCRATCH, (size_t)-1 / 24u + 2u, (size_t)-1};
  bcir_ecn_value value;
  size_t i;
  ecn_read_value(&text, &value);
  CHECK(encode(&ecn_fixture_manifest, &value, 64, SCRATCH).status == BCIR_ECN_OK, "a set of two");
  for (i = 0; i < COUNT(many); i++) {
    ((bcir_ecn_value *)value.of.first)->count = many[i];
    CHECK(encode(&ecn_fixture_manifest, &value, 64, SCRATCH).status == BCIR_ECN_SCRATCH, "a set of too many");
  }
  ecn_clean();
}

/* How many values a value is made of, itself among them. */
static size_t values_in(const bcir_ecn_value *value) {
  size_t parts = value->form == BCIR_ECN_CHOSEN ? 1u : value->form >= BCIR_ECN_LIST ? value->count : 0u, i, count = 1;
  const bcir_ecn_value *at = parts ? value->of.first : NULL;
  for (i = 0; i < parts && at != NULL; i++, at = at->next) count += values_in(at);
  return count;
}

/* The scratch memory that the runtime tells ahead of a call: with just that much each value has its encoding, each
 * encoding its value, and what is refused is refused for what it is. A longer message is told no less. Nothing is told
 * without a codec or for tables without their needs, and more than a machine can address is SIZE_MAX. */
static void test_the_scratch_memory_that_is_told(void) {
  static const uint32_t kMost[] = {0u, 1u, 7u, 65535u, (1u << 20) - 1u, 1u << 20, (1u << 20) + 1u, UINT32_MAX};
  bcir_ecn_needs needs = *ecn_fixture_tree.needs;
  patched p;
  size_t i, size, told;
  for (i = 0; i < COUNT(kWritten); i++, ecn_clean()) {
    const sample *of = &kWritten[i];
    const uint8_t *octets = octets_of(of->octets, &size);
    const bcir_ecn_value *value = value_of(of->value);
    answer a;
    told = bcir_ecn_encode_scratch(of->codec, values_in(value), size);
    a = encode(of->codec, value, size, told);
    CHECK(told > 0u && wrote(&a, of), of->name);
    CHECK(bcir_ecn_encode_scratch(of->codec, values_in(value) + 1u, size) >= told, "one value more");
    CHECK(bcir_ecn_encode_scratch(of->codec, values_in(value), size + 1u) >= told, "one octet more");
    told = bcir_ecn_decode_scratch(of->codec, size);
    a = decode(of->codec, octets, size, told);
    CHECK(told > 0u && a.status == BCIR_ECN_OK && a.bits == of->bits && reads(a.value, of->read), of->name);
    CHECK(bcir_ecn_decode_scratch(of->codec, size + 1u) >= told, "one octet more");
  }
  for (i = 0; i < COUNT(kUnwritten); i++, ecn_clean()) {
    const bcir_ecn_value *value = value_of(kUnwritten[i].value);
    const bcir_ecn_codec *codec = kUnwritten[i].codec;
    answer a = encode(codec, value, 256, bcir_ecn_encode_scratch(codec, values_in(value), 256));
    CHECK(refused(&a, kUnwritten[i].where), kUnwritten[i].name);
  }
  for (i = 0; i < COUNT(kUnread); i++, ecn_clean()) {
    const uint8_t *octets = octets_of(kUnread[i].octets, &size);
    answer a = decode(kUnread[i].codec, octets, size, bcir_ecn_decode_scratch(kUnread[i].codec, size));
    CHECK(refused(&a, kUnread[i].where), kUnread[i].name);
  }
  CHECK(bcir_ecn_decode_scratch(NULL, 8) == 0u && bcir_ecn_encode_scratch(NULL, 1, 8) == 0u, "no codec");
  patch(&p, &ecn_fixture_tree, 0);
  p.codec.needs = NULL;
  CHECK(bcir_ecn_decode_scratch(&p.codec, 8) == 0u && bcir_ecn_encode_scratch(&p.codec, 1, 8) == 0u, "no needs");
  p.codec.needs = &needs;
  CHECK(bcir_ecn_decode_scratch(&p.codec, 8) == bcir_ecn_decode_scratch(&ecn_fixture_tree, 8), "the same needs");
  /* each number of the needs by itself, over what a call takes whatever they are */
  memset(&needs, 0, sizeof needs);
  told = bcir_ecn_decode_scratch(&p.codec, 9);
  CHECK(told > 0u && told == bcir_ecn_encode_scratch(&p.codec, 9, 9), "the machine alone");
  needs.deep = 7;
  CHECK(bcir_ecn_decode_scratch(&p.codec, 9) == told + 7u && bcir_ecn_encode_scratch(&p.codec, 9, 9) == told + 7u,
        "what is at work at once");
  needs.deep = 0;
  needs.again = 1000; /* a structure within itself: once, and once more for each level that the bits can pay for */
  needs.lap = 8;
  CHECK(bcir_ecn_decode_scratch(&p.codec, 0) == told + 1000u && bcir_ecn_decode_scratch(&p.codec, 1) == told + 2000u &&
            bcir_ecn_decode_scratch(&p.codec, 2) == told + 3000u,
        "a level for each octet");
  needs.lap = 9;
  CHECK(bcir_ecn_decode_scratch(&p.codec, 1) == told + 1000u && bcir_ecn_decode_scratch(&p.codec, 9) == told + 9000u,
        "a level for each nine bits");
  needs.lap = 1;
  CHECK(bcir_ecn_decode_scratch(&p.codec, 1) == told + 9000u && bcir_ecn_decode_scratch(&p.codec, 8) == told + 65000u &&
            bcir_ecn_decode_scratch(&p.codec, 4096) == told + 65000u,
        "64 levels at the most");
  needs.lap = 0; /* one that may take no bit is as deep as it may be for any message */
  CHECK(bcir_ecn_decode_scratch(&p.codec, 0) == told + 65000u, "no bit for a level");
  CHECK(bcir_ecn_encode_scratch(&p.codec, 0, 9) == told + 1000u &&
            bcir_ecn_encode_scratch(&p.codec, 1, 9) == told + 2000u &&
            bcir_ecn_encode_scratch(&p.codec, 64, 9) == told + 65000u &&
            bcir_ecn_encode_scratch(&p.codec, 65, 9) == told + 65000u,
        "a level for each value");
  needs.again = 0;
  needs.read = 11;
  needs.read_each = 13;
  needs.write = 17;
  needs.write_each = 19;
  needs.write_octet = 23;
  CHECK(bcir_ecn_decode_scratch(&p.codec, 2) == told + 11u + 2u * 13u, "what a decoder keeps");
  CHECK(bcir_ecn_encode_scratch(&p.codec, 2, 3) == told + 17u + 2u * 19u + 3u * 23u, "what an encoder keeps");
  needs.read_empty = 40; /* elements without bits: as many as a message may have, and the one that is one too many */
  CHECK(bcir_ecn_decode_scratch(&p.codec, 2) == told + 11u + 2u * 13u + 40u * (((size_t)1 << 20) + 1u),
        "elements without bits");
  /* within a caller's bound as many as that lets a message have: no bounds, and a bound beyond the runtime's, are the
   * runtime's own */
  for (i = 0; i < COUNT(kMost); i++) {
    bcir_ecn_bounds bounds;
    size_t most = kMost[i] > ((size_t)1 << 20) ? (size_t)1 << 20 : kMost[i];
    bounds.empty = kMost[i];
    CHECK(bcir_ecn_decode_scratch_within(&p.codec, &bounds, 2) == told + 11u + 2u * 13u + 40u * (most + 1u),
          "elements without bits within a bound");
  }
  CHECK(bcir_ecn_decode_scratch_within(&p.codec, NULL, 2) == bcir_ecn_decode_scratch(&p.codec, 2), "no bounds");
  CHECK(bcir_ecn_decode_scratch_within(NULL, NULL, 2) == 0u, "no codec and no bounds");
  CHECK(bcir_ecn_encode_scratch(&p.codec, 2, 3) == told + 17u + 2u * 19u + 3u * 23u, "which an encoder has values for");
  needs.read_each = UINT64_MAX / 2u; /* more than any memory */
  CHECK(bcir_ecn_decode_scratch(&p.codec, 2) == SIZE_MAX && bcir_ecn_decode_scratch(&p.codec, 3) == SIZE_MAX, "more");
  needs.read_each = 1;
  needs.read_empty = UINT64_MAX / 3u;
  CHECK(bcir_ecn_decode_scratch(&p.codec, 2) == SIZE_MAX, "more of what is empty");
  needs.write_octet = UINT64_MAX;
  CHECK(bcir_ecn_encode_scratch(&p.codec, 2, 2) == SIZE_MAX && bcir_ecn_encode_scratch(&p.codec, 2, 1) == SIZE_MAX,
        "more octets");
  needs.write_octet = 0;
  needs.write_each = UINT64_MAX - 1u;
  CHECK(bcir_ecn_encode_scratch(&p.codec, 2, 0) == SIZE_MAX && bcir_ecn_encode_scratch(&p.codec, 1, 0) == SIZE_MAX,
        "more values");
  needs.write_each = 0;
  needs.again = UINT64_MAX / 4u;
  CHECK(bcir_ecn_encode_scratch(&p.codec, 9, 0) == SIZE_MAX && bcir_ecn_decode_scratch(&p.codec, 0) == SIZE_MAX,
        "more levels");
  ecn_clean();
}

/* A caller's bound on the elements that take no bits (`bcir_ecn_bounds`): each encoding of the cases has a least bound
 * within which it is read. Within that and any greater one it is read as without a bound, with the scratch memory that
 * is told for the bound, which is no more than is told without one and no less than for a smaller bound; within any
 * smaller one it is refused for the bound, and for nothing else. What is refused without a bound is refused within
 * one. */
static void test_a_bound_that_a_caller_sets(void) {
  enum { MOST = 12 };
  size_t i, size, counted = 0;
  uint32_t most;
  for (i = 0; i < COUNT(kWritten); i++, ecn_clean()) {
    const sample *of = &kWritten[i];
    const uint8_t *octets = octets_of(of->octets, &size);
    const size_t all = bcir_ecn_decode_scratch(of->codec, size);
    size_t before = 0;
    uint32_t least = MOST + 1u;
    for (most = 0; most <= MOST; most++) {
      bcir_ecn_bounds bounds;
      size_t told;
      answer a;
      bounds.empty = most;
      told = bcir_ecn_decode_scratch_within(of->codec, &bounds, size);
      a = decode_within(of->codec, most, octets, size, told);
      CHECK(told > 0u && told >= before && told <= all, "what is told within a bound");
      before = told;
      if (a.status == BCIR_ECN_OK && least > MOST) least = most;
      if (most < least) {
        CHECK(a.status == BCIR_ECN_BOUND && a.value == NULL && a.bits == 0u, of->name);
      } else {
        CHECK(a.status == BCIR_ECN_OK && a.bits == of->bits && reads(a.value, of->read), of->name);
      }
    }
    CHECK(least <= MOST, of->name);
    counted += least;
    for (most = 1u << 20; most != 0u; most = most == UINT32_MAX ? 0u : UINT32_MAX) {
      bcir_ecn_bounds bounds;
      answer a;
      bounds.empty = most;
      CHECK(bcir_ecn_decode_scratch_within(of->codec, &bounds, size) == all, "the runtime's own bound");
      a = decode_within(of->codec, most, octets, size, all);
      CHECK(a.status == BCIR_ECN_OK && a.bits == of->bits && reads(a.value, of->read), of->name);
    }
  }
  CHECK(counted > 0u, "no case has an element without bits");
  for (i = 0; i < COUNT(kUnread); i++, ecn_clean()) {
    const uint8_t *octets = octets_of(kUnread[i].octets, &size);
    for (most = 0; most <= MOST; most += 3u) {
      answer a = decode_within(kUnread[i].codec, most, octets, size, SCRATCH);
      CHECK(a.status == BCIR_ECN_BOUND || refused(&a, kUnread[i].where), kUnread[i].name);
    }
  }
}

/* What bcir/asn1/cgen_ecn_codec.py does not write: an operation that there is not, and nothing kept of a component that
 * something asks for, that a determinant sets, that contains an encoding, or whose elements are put in order. */
static void test_tables_that_nothing_generates(void) {
  static const struct {
    const bcir_ecn_codec *codec;
    const char *value, *what;
    uint32_t component;
  } unkept[] = {
      {&ecn_fixture_frame, "i3 a h1 c1 a ", "the tables keep nothing of what something refers to", 0},
      {&ecn_fixture_parcel, "i2 c2 i2 c300 d1 ", "the tables keep nothing of what a string contains", 1},
      {&ecn_fixture_manifest, "i3 h2 j0 d1 j0 d0 a a ",
       "the tables keep nothing of a list that is in the order of its elements", 0},
  };
  patched p;
  size_t i;
  answer a;
  patch(&p, &ecn_fixture_parcel, 1);
  a = encode(&p.codec, value_of(unkept[1].value), 64, SCRATCH);
  CHECK(a.status == BCIR_ECN_OK && a.bits == 24, "the same tables in another place");
  p.component.kind = BCIR_ECN_OP_CONTAINING + 1;
  a = encode(&p.codec, value_of(unkept[1].value), 64, SCRATCH);
  CHECK(a.status == BCIR_ECN_ARG && strcmp(a.why.what, "the tables have an operation that there is not") == 0, "write");
  a = decode(&p.codec, (const uint8_t *)"\x29\x66\x00", 3, SCRATCH);
  CHECK(a.status == BCIR_ECN_ARG && strcmp(a.why.what, "the tables have an operation that there is not") == 0, "read");
  for (i = 0; i < COUNT(unkept); i++) {
    patch(&p, unkept[i].codec, unkept[i].component);
    p.component.noted = 0;
    a = encode(&p.codec, value_of(unkept[i].value), 64, SCRATCH);
    CHECK(a.status == BCIR_ECN_ARG && strcmp(a.why.what, unkept[i].what) == 0, unkept[i].what);
  }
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
  test_a_value_that_is_put_together_wrong();
  test_a_set_that_says_more_elements_than_the_memory_holds();
  test_the_scratch_memory_that_is_told();
  test_a_bound_that_a_caller_sets();
  test_tables_that_nothing_generates();
  if (failures) {
    fprintf(stderr, "test_ecn_codec: %d failure(s)\n", failures);
    return 1;
  }
  printf("test_ecn_codec: OK\n");
  return 0;
}
