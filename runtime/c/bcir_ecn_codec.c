/*===- bcir_ecn_codec.c - encoders and decoders by X.692, from tables that a generator writes -----------------===
 *
 * See bcir_ecn_codec.h for the contract, and `bcir/asn1/ecn_codec.py` for the reasons: this is the same algorithm, and
 * the clauses that a comment names are those of X.692 (02/2021).
 *
 * An operation writes a value at a position or reads one from there. Nothing calls itself: what is at work, one thing
 * within another, stands on a stack of frames at the upper end of the scratch memory, and `go` takes one step of the
 * topmost one after the other. What lasts stands at the lower end: of an encoder what it has found out about an element
 * from one time over the value to the next, of a decoder the values.
 *===----------------------------------------------------------------------===*/
#include "bcir_ecn_codec.h"

#define MAX_LEVELS 64u                 /* `schema.MAX_RECURSION` */
#define MAX_TURNS 100u                 /* `ecn_codec.MAX_TURNS` */
#define MAX_EMPTY ((uint32_t)1 << 20)  /* `schema.MAX_EMPTY_ELEMENTS` */
#define MAX_ITEMS 64u                  /* the elements that a list of transforms works on: this runtime's own */
#define MAX_POSITION ((uint64_t)1 << 62)
#define MAX_LOOKED 4096u               /* `ecn_codec.MAX_LOOKED` */
#define MAX_ASKED ((uint64_t)1 << 24)  /* `ecn_defined.MAX_BITS` */
#define FRAGMENT 16384u                /* X.691 11.9.3.8: a block of elements */
#define NO_PART 0xFFFFFFFFu
#define NEVER 0xFFFFu
/* A mark of this runtime's own, beside those of the header, on a list that an encoder reads back: its elements are in
 * the order of their encodings (X.691 22.1), and not in the one in which they were given. */
#define IN_ORDER 4u

typedef bcir_ecn_value value_t;
typedef bcir_ecn_op op_t;

/* The value of a field as a determinant has it: a number, a truth, or up to 64 bits or characters. */
typedef struct scalar {
  uint8_t form;
  uint8_t size;
  uint8_t wide; /* of more than 64 */
  uint64_t number;
  const uint32_t *text;
} scalar;

typedef struct node node;

/* An element of a list whose elements stand in the order of their encodings (X.691 22.1), encoded by itself: its bits
 * with zeros behind them up to an octet, and how many of them stand before the first octet that PER aligned in it, all
 * of them where it aligned none. Wherever the element stands it has those bits, zeros up to an octet, and the rest. */
typedef struct alone {
  const uint8_t *octets;
  uint64_t bits, loose;
} alone;

/* The same of an element that a decoder has read, as it stands in the message: from `start` to `end`, and the zeros
 * before that octet from `loose` to `lined`. */
typedef struct span {
  uint64_t start, loose, lined, end;
} span;

/* An element in one encoding, which something may refer to: where it starts behind its alignment, and its value. Of a
 * container, `end` is where its value ends, `bounded` whether a reader knows that while it is inside, and `closed` that
 * its end has ended something, when so many elements had begun and at `closed_at`. One that is `done` contains nothing
 * that is still to come. `cell` is where a decoder puts the value, if an encoder may be the one that sets it. */
typedef struct spot {
  uint64_t start, end, closed_count, closed_at;
  node *node;
  value_t *cell;
  const op_t *op; /* what encodes it, for an encoder */
  uint8_t bounded, closed, done;
  scalar value;
} spot;

/* What an encoder knows of an element, the same one in each time over the value: what the field was said to be, and in
 * which time; how many bits stood before a value that leans to the right; what a string contains, once that is there;
 * and the elements of a list in the order of their encodings, once they are in it. */
struct node {
  node *child, *next;
  scalar said;
  uint64_t shift, made_bits;
  uint32_t said_in, shifted_in, given_in;
  uint8_t is_made;
  const uint8_t *made;
  const alone *sorted;
  uint32_t *spelled; /* room for the characters that it is told, once there is need of it */
  spot spot;
};

/* The elements of one structure that are there, by the slots of what is asked for. A reader has them here as well. */
typedef struct slot {
  spot *at;
  spot own;
} slot;

typedef struct way way;
struct way { /* what is asked for of the place at hand, by the structures around it, the innermost first */
  way *next;
  slot *there;
  const bcir_ecn_want *want;
};

typedef struct sum sum;
struct sum { /* a checksum, and where it stands */
  sum *next;
  const op_t *op;
  uint64_t at;
};

typedef struct closing closing;
struct closing { /* a container whose end ended an element that may turn out to be none */
  closing *next;
  spot *of;
};

typedef struct note {
  const char *where, *what;
} note;

typedef struct standing standing;
struct standing { /* what lasts of a determinant that has told a field something that this cannot say */
  standing *next;
  const bcir_ecn_told *told;
  uint32_t lost_in; /* the time over the value in which its pointer could say no place */
  uint8_t looked;   /* whether a value was looked for that the field can have, */
  scalar value;     /* and which one that is, or nothing */
};

typedef struct frame frame;

/* Bits of a message: those from the position `base` on, up to `have`. */
typedef struct view {
  const uint8_t *bits;
  uint64_t base, have;
} view;

/* One complete encoding (25.1.3), as it is written or read. */
typedef struct run {
  const bcir_ecn_whole *whole;
  slot **env;     /* the elements of each structure around */
  uint64_t count; /* how many elements have begun */
  spot outer;     /* the whole encoding */
  spot *here;     /* the element at work */
  sum *sums, *last;
  /* A writer: its octets, NULL where only the number of bits is asked for, and how many bits there is room for. */
  uint8_t *out;
  uint64_t room;
  node **link; /* where the next element within the one at work is noted */
  node *root;
  uint32_t turn;
  uint64_t said, said_before;
  standing *standing;
  uint8_t changed, doubt;
  note wrong, unset, other;
  /* A reader: the bits at hand, and whether an encoder reads what it wrote itself (17.6). */
  view in;
  uint8_t mirror;
  frame *trying;
  closing *closings;
  sum *spare; /* of a writer: the checksums of the time before, whose memory this time takes */
  /* What PER aligns (X.691 11.1.4): of a writer, whether it has done so in this time over the value, and where first;
   * of a reader, the innermost list at work whose elements are held to the order of their encodings. */
  uint8_t lined;
  uint64_t loose;
  frame *sorting;
} run;

enum {
  W_ELEMENT = 1, W_HANDLE, W_TAGGED, W_CONTENTS, W_PARTS, W_CHOSEN, W_LIST, W_WHOLE,
  R_ELEMENT, R_TAGGED, R_REPLACED, R_MAPPED, R_CONTENTS, R_STRING, R_PARTS, R_CHOSEN, R_LIST, R_PRESENT, R_WHOLE
};

struct frame {
  frame *below;
  size_t high; /* the upper end of the free memory before it */
  uint8_t kind, stage;
  uint8_t catches; /* whether a refusal within it is something to go on from */
  uint8_t known, bounded; /* whether `stop` and `last` are there */
  uint8_t opened, turned;
  uint8_t more, small; /* whether another length follows, and whether the last one was of fewer than four blocks */
  uint8_t lined;       /* of a list in order: whether PER has aligned something in the element at hand */
  uint8_t uncounted;   /* of a part of a type that PER encodes as one: it is not counted where it takes no bits */
  uint16_t was, entered;
  uint32_t level;
  const op_t *op;
  const value_t *value; /* what a writer has to write */
  way *way;
  /* An element begins at `pos`, and its space at `at`; the value in that from `first` to `last`, the space to `stop`,
   * and nothing in it goes beyond `end`. */
  uint64_t pos, at, first, end, stop, last;
  uint64_t index, count, left;
  uint32_t part;
  const bcir_ecn_member *member;
  const value_t *item;
  const value_t **given;
  uint64_t *starts;
  uint8_t *there;
  value_t *made, *last_made, *cell; /* the values of its parts, the last one there is, and where the next one goes */
  value_t own;
  uint8_t octets[8];
  spot *here, spot;
  node **link;
  node *node;
  slot **held;
  run *saved;
  frame *tried;
  /* What there was before, which a reader comes back to behind an element that is none, or behind bits that it has in
   * another order. */
  closing *closings;
  sum *sums;
  size_t low;
  view in;
  const bcir_ecn_whole *whole;
  /* Of a list in the order of its elements' encodings (X.691 22.1): a writer has each element by itself; a reader the
   * element before and the one at hand, and in `tried` the list around this one that is held to its order too. */
  union {
    alone *alone;
    span *span;
  } sorted;
  /* Where something is wrong with what a reader has read so far, which is said once all of it is read: the component
   * whose DEFAULT is written (X.691 19.5), or the list that is not in order (22.1). */
  const char *late;
};

/* What a list of transforms works on: elements, all of them numbers, truths, characters, or bits of one `size`. */
typedef struct many {
  uint8_t form;
  uint32_t size, count;
  uint64_t item[MAX_ITEMS];
} many;

typedef struct machine {
  int status;
  const char *where, *what;
  unsigned char *arena;
  size_t low, high; /* what is free lies between */
  frame *top;
  run run;
  uint64_t pos;     /* where the next bit is written or read */
  uint64_t begun;   /* where the last element began, behind its alignment */
  value_t result;   /* what an operation has read */
  uint8_t there;    /* whether an element was there */
  uint32_t level;
  uint32_t empties; /* the elements without bits of the whole message, */
  uint32_t most;    /* and how many of them it may have: the bound, or the caller's below it */
  uint16_t keys;
  uint16_t *open;   /* for each constructor that may stand within itself, the level it was entered at last, plus 1 */
  const uint8_t *made; /* the complete encoding that was written last within another one, */
  uint64_t made_bits;  /* its bits, and how many of them stand before the first octet that PER aligned */
  uint64_t made_loose;
  many one, two, three, four, five; /* what transforms are at, and what they hold it against */
  uint32_t spelled[MAX_ITEMS];      /* the characters that a field was told last */
} machine;

/* --- what is wrong ------------------------------------------------------------------------------------------------ */

static int fail(machine *m, int status, const char *where, const char *what) {
  m->status = status;
  m->where = where;
  m->what = what;
  return 0;
}

static int refuse(machine *m, const char *where, const char *what) {
  return fail(m, BCIR_ECN_REFUSED, where, what);
}

static int out_of_range(machine *m, const char *where) {
  return fail(m, BCIR_ECN_RANGE, where, "a number of more than 64 bits, or more than 64 elements for a transform");
}

/* What is wrong as things are counts only in the last time over a value. */
static void complain(machine *m, const char *where, const char *what) {
  if (m->run.wrong.what == NULL) {
    m->run.wrong.where = where;
    m->run.wrong.what = what;
  }
}

/* A refusal that is only a complaint: 1 where it was one. */
static int complained(machine *m) {
  if (m->status != BCIR_ECN_REFUSED) return 0;
  complain(m, m->where, m->what);
  m->status = BCIR_ECN_OK;
  return 1;
}

/* --- memory ------------------------------------------------------------------------------------------------------- */

static int room_for(machine *m, size_t size, size_t *need) {
  size_t rest = m->high - m->low;
  if (size > rest) return fail(m, BCIR_ECN_SCRATCH, NULL, "the scratch memory is too small");
  *need = (size + 7u) & ~(size_t)7u;
  if (*need > rest) return fail(m, BCIR_ECN_SCRATCH, NULL, "the scratch memory is too small");
  return 1;
}

static void *lasting(machine *m, size_t size) {
  size_t need;
  void *out;
  if (!room_for(m, size, &need)) return NULL;
  out = m->arena + m->low;
  m->low += need;
  return out;
}

static void *passing(machine *m, size_t size) {
  size_t need;
  if (!room_for(m, size, &need)) return NULL;
  m->high -= need;
  return m->arena + m->high;
}

/* `many` things of a size, of the memory that a value stands in: a reader's lasts. */
static void *several(machine *m, uint64_t count, size_t size) {
  if (count > (uint64_t)((m->high - m->low) / size)) {
    fail(m, BCIR_ECN_SCRATCH, NULL, "the scratch memory is too small");
    return NULL;
  }
  return m->run.turn ? passing(m, (size_t)count * size) : lasting(m, (size_t)count * size);
}

static void clear(void *at, size_t size) {
  unsigned char *octets = (unsigned char *)at;
  size_t i;
  for (i = 0; i < size; i++) octets[i] = 0;
}

static frame *push(machine *m, uint8_t kind, const op_t *op) {
  size_t high = m->high;
  frame *f = (frame *)passing(m, sizeof *f);
  if (f == NULL) return NULL;
  f->below = m->top;
  f->high = high;
  f->kind = kind;
  f->stage = 0;
  f->catches = 0;
  f->opened = 0;
  f->turned = 0;
  f->uncounted = 0;
  f->entered = 0;
  f->op = op;
  f->sorted.span = NULL;
  f->late = NULL;
  m->top = f;
  return f;
}

static void pop(machine *m) {
  frame *f = m->top;
  m->top = f->below;
  m->high = f->high;
}

/* --- bits --------------------------------------------------------------------------------------------------------- */

/* The bits that lead from a position to the next multiple of a unit. */
static uint64_t lead(uint64_t pos, uint32_t unit) {
  uint64_t rest = pos % unit;
  return rest ? unit - rest : 0;
}

static uint64_t units_of(uint64_t bits, uint32_t unit) {
  return bits / unit + (bits % unit ? 1u : 0u);
}

/* `size` bits of the number, 64 at most, from a position on. Those that there is no room for are only counted. */
static void put(run *r, uint64_t pos, uint64_t number, unsigned size) {
  if (r->out == NULL || pos >= r->room) return;
  if (size > r->room - pos) {
    number >>= size - (unsigned)(r->room - pos);
    size = (unsigned)(r->room - pos);
  }
  while (size) {
    unsigned in = (unsigned)(pos % 8u), some = 8u - in, shift;
    uint8_t *at = &r->out[(size_t)(pos / 8u)];
    uint8_t mask;
    if (size < 8u && some > size) some = size; /* fewer are left than the octet has room for */
    shift = 8u - in - some;
    mask = (uint8_t)(((1u << some) - 1u) << shift);
    *at = (uint8_t)((*at & (uint8_t)~mask) | ((uint8_t)((number >> (size - some)) << shift) & mask));
    pos += some;
    size -= some;
  }
}

static unsigned bit_of(const uint8_t *octets, uint64_t at) {
  return (unsigned)(octets[(size_t)(at / 8u)] >> (7u - (unsigned)(at % 8u))) & 1u;
}

/* The bits of a pattern, repeated, from its first one on, between two positions (22.2.3.3). */
static void put_repeated(run *r, uint64_t from, uint64_t to, const bcir_ecn_bits *pattern) {
  uint64_t pos, i = 0;
  if (r->out == NULL) return;
  if (to > r->room) to = r->room;
  for (pos = from; pos < to; pos++) {
    put(r, pos, bit_of(pattern->octets, i), 1u);
    if (++i == pattern->size) i = 0;
  }
}

static void put_zeros(run *r, uint64_t from, uint64_t to) {
  if (r->out == NULL) return;
  if (to > r->room) to = r->room;
  while (from < to) {
    unsigned some = to - from > 64u ? 64u : (unsigned)(to - from);
    put(r, from, 0u, some);
    from += some;
  }
}

/* The first `size` bits of a pattern. */
static void put_bits(run *r, uint64_t pos, const uint8_t *octets, uint64_t size) {
  uint64_t i = 0;
  while (size - i >= 8u) {
    put(r, pos + i, octets[(size_t)(i / 8u)], 8u);
    i += 8u;
  }
  if (i < size) {
    unsigned left = (unsigned)(size - i);
    put(r, pos + i, (uint64_t)octets[(size_t)(i / 8u)] >> (8u - left), left);
  }
}

/* Whether a writer has all bits before a position at hand. */
static int at_hand(const run *r, uint64_t to) {
  return r->out != NULL && to <= r->room;
}

/* `size` bits, 64 at most, from the bit `at` of some octets. */
static uint64_t bits_at(const uint8_t *octets, uint64_t at, unsigned size) {
  uint64_t out = 0;
  while (size) {
    unsigned in = (unsigned)(at % 8u), some = 8u - in;
    if (some > size) some = size;
    out = (out << some) | ((unsigned)(octets[(size_t)(at / 8u)] >> (8u - in - some)) & ((1u << some) - 1u));
    at += some;
    size -= some;
  }
  return out;
}

/* The same of a message. A caller has seen to it that they are there; what is not is zeros and no reading. */
static uint64_t take(const run *r, uint64_t pos, unsigned size) {
  if (pos < r->in.base || pos > r->in.have || size > r->in.have - pos) return 0;
  return bits_at(r->in.bits, pos - r->in.base, size);
}

/* Whether the bits of a message between two positions are those of the pattern, repeated. */
static int is_repeated(const run *r, uint64_t from, uint64_t to, const bcir_ecn_bits *pattern) {
  uint64_t pos, i = 0;
  for (pos = from; pos < to; pos++) {
    if (take(r, pos, 1u) != bit_of(pattern->octets, i)) return 0;
    if (++i == pattern->size) i = 0;
  }
  return 1;
}

/* X.691 11.1.4: zeros up to where the next octet begins, before what the ALIGNED variant has there. The first place at
 * which an encoding is aligned is kept: up to it the bits are the same wherever the encoding stands, and from the octet
 * on they are the same again. */
static uint64_t put_lined(run *r, uint64_t pos) {
  uint64_t at = pos + lead(pos, 8u);
  if (!r->lined) {
    r->lined = 1;
    r->loose = pos;
  }
  put_zeros(r, pos, at);
  return at;
}

/* The same for a reader, which refuses other bits than zeros there. Each list at work that is held to the order of its
 * elements' encodings learns where its element was aligned first: a list around one that knows it knows it too. */
static int take_lined(machine *m, uint64_t end, const char *name) {
  uint64_t at = m->pos + lead(m->pos, 8u);
  frame *f;
  if (at > end) return refuse(m, name, "the encoding ends before the octet that it is aligned to");
  if (take(&m->run, m->pos, (unsigned)(at - m->pos)))
    return refuse(m, name, "a bit before the octet that it is aligned to is no zero (X.691 11.1.4)");
  for (f = m->run.sorting; f != NULL && !f->lined; f = f->tried) {
    f->lined = 1;
    f->sorted.span[1].loose = m->pos;
    f->sorted.span[1].lined = at;
  }
  m->pos = at;
  return 1;
}

static void set_bit(uint8_t *octets, uint64_t at, unsigned bit) {
  uint8_t mask = (uint8_t)(0x80u >> (unsigned)(at % 8u));
  uint8_t *octet = &octets[(size_t)(at / 8u)];
  *octet = (uint8_t)(bit ? *octet | mask : *octet & (uint8_t)~mask);
}

static void reverse(uint8_t *octets, uint64_t from, uint64_t to) {
  while (from + 1u < to) {
    unsigned one = bit_of(octets, from), other = bit_of(octets, to - 1u);
    set_bit(octets, from, other);
    set_bit(octets, to - 1u, one);
    from++;
    to--;
  }
}

/* 22.12.3: the order of the units of some bits changed, or for the unit 0 of all of them. The same again gives them
 * back. */
static void turn_over(uint8_t *octets, uint64_t from, uint64_t size, uint64_t unit, uint8_t how) {
  uint64_t at;
  if (how == BCIR_ECN_NO_REVERSAL || size == 0u) return;
  if (unit == 0u) unit = size;
  if (size % unit) return; /* more bits than a space has, which nobody gets to see */
  for (at = from; at < from + size; at += unit) {
    if (how != BCIR_ECN_BITS_IN_UNITS) {
      reverse(octets, at, at + unit / 2u);
      reverse(octets, at + unit / 2u, at + unit);
    }
    if (how != BCIR_ECN_BITS_IN_HALF_UNITS) reverse(octets, at, at + unit);
  }
}

/* --- numbers ------------------------------------------------------------------------------------------------------ */

static unsigned length_of(uint64_t number) {
  unsigned size = 0;
  while (number) {
    size++;
    number >>= 1;
  }
  return size;
}

/* How many bits the shortest bitstring has that is the number (24.8.11). */
static unsigned least_bits(int64_t number, int is_signed) {
  unsigned size = length_of(number < 0 ? ~(uint64_t)number : (uint64_t)number);
  if (is_signed) return size + 1u;
  return size ? size : 1u;
}

static uint64_t low_bits(uint64_t number, unsigned size) {
  return size >= 64u ? number : number & (((uint64_t)1 << size) - 1u);
}

/* A number in `size` bits, or in the opposite order of these. */
static void put_number(run *r, uint64_t pos, int64_t number, uint64_t size, int backwards) {
  uint64_t bits = (uint64_t)number, sign = number < 0 ? ~(uint64_t)0 : 0u;
  uint64_t end = pos + size;
  if (r->out == NULL) return;
  if (backwards) {
    uint64_t i;
    for (i = 0; i < size && pos + i < r->room; i++) put(r, pos + i, i < 64u ? (bits >> i) & 1u : sign & 1u, 1u);
    return;
  }
  while (end - pos > 64u && pos < r->room) {
    unsigned some = end - pos - 64u > 64u ? 64u : (unsigned)(end - pos - 64u);
    put(r, pos, sign, some);
    pos += some;
  }
  if (end - pos <= 64u) put(r, pos, low_bits(bits, (unsigned)(end - pos)), (unsigned)(end - pos));
}

/* The number that a message has between two positions, at least one bit: 1, or 0 where it has more than 64 bits, with
 * `number` saying by its sign to which side. */
static int read_number(const run *r, uint64_t from, uint64_t to, int is_signed, int backwards, int64_t *number) {
  uint64_t size = to - from, bits = 0, i;
  unsigned some = size > 64u ? 64u : (unsigned)size, sign;
  if (backwards) {
    for (i = some; i > 0u; i--) bits = (bits << 1) | take(r, from + i - 1u, 1u);
  } else {
    bits = take(r, to - some, some);
  }
  sign = is_signed ? (unsigned)take(r, backwards ? to - 1u : from, 1u) : 0u;
  *number = sign ? -1 : 1;
  for (i = 64u; i < size; i++)
    if (take(r, backwards ? from + i : to - 1u - i, 1u) != sign) return 0;
  if (some == 64u) {
    if ((unsigned)(bits >> 63) != sign) return 0;
  } else if (sign) {
    bits |= ~(uint64_t)0 << some;
  }
  *number = (int64_t)bits;
  return 1;
}

static int add_to(int64_t a, int64_t b, int64_t *out) {
  if (b > 0 ? a > INT64_MAX - b : a < INT64_MIN - b) return 0;
  *out = a + b;
  return 1;
}

static int take_from(int64_t a, int64_t b, int64_t *out) {
  if (b > 0 ? a < INT64_MIN + b : a > INT64_MAX + b) return 0;
  *out = a - b;
  return 1;
}

/* `times` is 1 or more. */
static int multiply(int64_t a, int64_t times, int64_t *out) {
  if (a > INT64_MAX / times || a < INT64_MIN / times) return 0;
  *out = a * times;
  return 1;
}

/* --- values ------------------------------------------------------------------------------------------------------- */

static int is_nothing(const value_t *value) {
  return value == NULL || value->form == BCIR_ECN_NOTHING;
}

static value_t number_value(uint8_t form, int64_t number) {
  value_t out;
  out.form = form;
  out.mark = 0;
  out.count = 0;
  out.of.number = number;
  out.next = NULL;
  return out;
}

static value_t octets_value(uint8_t form, const uint8_t *octets, size_t count) {
  value_t out = number_value(form, 0);
  out.count = count;
  out.of.octets = octets;
  return out;
}

static value_t text_value(const uint32_t *text, size_t count) {
  value_t out = number_value(BCIR_ECN_TEXT, 0);
  out.count = count;
  out.of.text = text;
  return out;
}

/* A value in a place of its own, which keeps what comes behind it. */
static void store(value_t *at, const value_t *value) {
  at->form = value->form;
  at->mark = value->mark;
  at->count = value->count;
  at->of = value->of;
}

const value_t *bcir_ecn_part(const value_t *value, size_t i) {
  const value_t *at;
  if (value == NULL || (value->form != BCIR_ECN_LIST && value->form != BCIR_ECN_PARTS)) return NULL;
  if (i >= value->count) return NULL;
  for (at = value->of.first; at != NULL && i > 0u; i--) at = at->next;
  return at;
}

static scalar scalar_of(const value_t *value) {
  scalar out;
  out.form = is_nothing(value) ? BCIR_ECN_NOTHING : value->form;
  out.size = 0;
  out.wide = 0;
  out.number = 0;
  out.text = NULL;
  if (out.form == BCIR_ECN_INTEGER || out.form == BCIR_ECN_BOOLEAN) {
    out.number = (uint64_t)value->of.number;
  } else if (out.form == BCIR_ECN_BITS || out.form == BCIR_ECN_TEXT) {
    out.wide = value->count > 64u;
    if (out.wide) return out;
    out.size = (uint8_t)value->count;
    if (out.form == BCIR_ECN_TEXT) {
      out.text = value->of.text;
    } else {
      out.number = bits_at(value->of.octets, 0u, out.size);
    }
  }
  return out;
}

/* And the value that it is, whose bits stand in eight `octets`. */
static value_t value_of(const scalar *what, uint8_t *octets) {
  unsigned i;
  if (what->form == BCIR_ECN_TEXT) return text_value(what->text, what->size);
  if (what->form != BCIR_ECN_BITS) return number_value(what->form, (int64_t)what->number);
  for (i = 0; i < 8u; i++) octets[i] = 0;
  for (i = 0; i < what->size; i++) set_bit(octets, i, (unsigned)(what->number >> (what->size - 1u - i)) & 1u);
  return octets_value(BCIR_ECN_BITS, octets, what->size);
}

static int same_scalar(const scalar *a, const scalar *b) {
  unsigned i;
  if (a->form != b->form || a->size != b->size || a->wide != b->wide || a->number != b->number) return 0;
  for (i = 0; a->form == BCIR_ECN_TEXT && i < a->size; i++)
    if (a->text[i] != b->text[i]) return 0;
  return 1;
}

static scalar plain(uint8_t form, uint64_t number) {
  scalar out;
  out.form = form;
  out.size = 0;
  out.wide = 0;
  out.number = number;
  out.text = NULL;
  return out;
}

static int is_letter(const bcir_ecn_letters *letters, uint32_t character) {
  uint32_t low = 0, high;
  if (letters == NULL) return 1;
  high = letters->ranges;
  while (low < high) {
    uint32_t i = low + (high - low) / 2u;
    if ((int64_t)character < letters->range[i].low) {
      high = i;
    } else if ((int64_t)character > letters->range[i].high) {
      low = i + 1u;
    } else {
      return 1;
    }
  }
  return 0;
}

static int is_among(const int64_t *number, uint32_t numbers, int64_t value) {
  uint32_t low = 0, high = numbers;
  while (low < high) {
    uint32_t i = low + (high - low) / 2u;
    if (value < number[i]) {
      high = i;
    } else if (value > number[i]) {
      low = i + 1u;
    } else {
      return 1;
    }
  }
  return 0;
}

/* That a value is one of a class: of its form, within its bounds or its size, and with its characters. */
static int hold(machine *m, const bcir_ecn_limits *limits, const value_t *value, const char *name) {
  int64_t number;
  size_t i;
  if (is_nothing(value) || value->form != limits->form) return refuse(m, name, "a value of another kind is needed");
  if (value->form == BCIR_ECN_NULL || value->form == BCIR_ECN_BOOLEAN) return 1;
  number = value->form == BCIR_ECN_INTEGER ? value->of.number
           : value->count > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)value->count;
  if ((limits->least && number < limits->low) || (limits->most && number > limits->high))
    return refuse(m, name, "it is outside the bounds of its class");
  if (limits->numbers && !is_among(limits->number, limits->numbers, number))
    return refuse(m, name, "it is no value of its type");
  if (value->form == BCIR_ECN_TEXT && limits->letters != NULL)
    for (i = 0; i < value->count; i++)
      if (!is_letter(limits->letters, value->of.text[i]))
        return refuse(m, name, "it has a character that its class has not");
  return 1;
}

typedef struct pair pair;
struct pair { /* two lists of values that are compared one by one, and how many are left */
  pair *below;
  const value_t *one, *other;
  size_t left, high;
  /* Where the other list is in the order of its elements' encodings (X.691 22.1), each value of the one is looked for
   * among those that no value before it was: which of the `count` these are, the first of them, the one that is
   * tried, and whether one is. */
  uint8_t *taken;
  const value_t *free, *tried;
  size_t count, from, at;
  uint8_t busy;
};

/* What a decoder has marked a value with, of the marks that the header has. */
static unsigned mark_of(const value_t *value) {
  return value->mark & 3u;
}

/* Whether a value that somebody gives is one that a decoder read, or a DEFAULT: 1 or 0, and -1 where there is no memory
 * for the question. Where nobody gives one, a null is right, what the other one marks, and a structure of nothing else:
 * within another one it has to be marked itself, as one that may be absent is not. */
static int same_value(machine *m, const value_t *one, const value_t *other) {
  size_t high = m->high, i;
  pair *top = NULL;
  int same = 1;
  for (;;) {
    size_t parts = 0;
    if (is_nothing(one)) {
      if (other->form == BCIR_ECN_PARTS && (top == NULL || mark_of(other) == BCIR_ECN_SET_BY_ENCODER)) {
        parts = other->count;
      } else if (other->form != BCIR_ECN_NOTHING && (top == NULL ? other->form != BCIR_ECN_NULL : !mark_of(other))) {
        same = 0;
      }
    } else if (other->form != one->form) {
      same = 0;
    } else if (one->form == BCIR_ECN_INTEGER || one->form == BCIR_ECN_BOOLEAN) {
      same = one->of.number == other->of.number;
    } else if (one->form != BCIR_ECN_NULL) {
      same = one->count == other->count;
      if (same && one->form == BCIR_ECN_OCTETS) {
        for (i = 0; i < one->count && same; i++) same = one->of.octets[i] == other->of.octets[i];
      } else if (same && one->form == BCIR_ECN_BITS) {
        for (i = 0; i < one->count && same; i++) same = bit_of(one->of.octets, i) == bit_of(other->of.octets, i);
      } else if (same && one->form == BCIR_ECN_TEXT) {
        for (i = 0; i < one->count && same; i++) same = one->of.text[i] == other->of.text[i];
      } else if (same) {
        parts = one->form == BCIR_ECN_CHOSEN ? 1u : one->count;
      }
    }
    if (same && parts) {
      pair *next = (pair *)passing(m, sizeof *next);
      if (next == NULL) return -1;
      next->below = top;
      next->one = is_nothing(one) ? NULL : one->of.first;
      next->other = other->of.first;
      next->left = parts;
      next->taken = NULL;
      next->busy = 0;
      if (parts > 1u && other->form == BCIR_ECN_LIST && (other->mark & IN_ORDER)) {
        next->taken = (uint8_t *)passing(m, parts);
        if (next->taken == NULL) return -1;
        clear(next->taken, parts);
        next->free = next->other;
        next->count = parts;
        next->from = 0;
      }
      next->high = m->high;
      top = next;
    }
    for (;;) { /* the two that are compared next */
      if (!same) { /* of a list in order another value may be the one */
        while (top != NULL && !top->busy) top = top->below;
        if (top == NULL) break;
        do { /* the next one that no value before it was */
          if (++top->at == top->count) break;
          top->tried = top->tried->next;
        } while (top->taken[top->at]);
        same = top->at < top->count;
        if (same) break;
        top->busy = 0;
        continue;
      }
      if (top == NULL) break;
      if (top->busy) { /* the value that was tried is the one */
        top->taken[top->at] = 1;
        top->busy = 0;
        top->left--;
        if (top->one != NULL) top->one = top->one->next;
      }
      if (top->left == 0u) {
        top = top->below;
        continue;
      }
      if (top->taken == NULL) {
        one = top->one;
        other = top->other;
        top->left--;
        if (one != NULL) top->one = one->next;
        top->other = other->next;
        break;
      }
      while (top->taken[top->from]) {
        top->free = top->free->next;
        top->from++;
      }
      top->tried = top->free;
      top->at = top->from;
      top->busy = 1;
      break;
    }
    if (top == NULL) break;
    m->high = top->high; /* what was compared within it is done with */
    if (top->taken != NULL) {
      one = top->one;
      other = top->tried;
    }
  }
  m->high = high;
  return same;
}

/* --- transforms (24) ---------------------------------------------------------------------------------------------- */

static void copy_many(many *to, const many *from) {
  uint32_t i;
  to->form = from->form;
  to->size = from->size;
  to->count = from->count;
  for (i = 0; i < from->count; i++) to->item[i] = from->item[i];
}

static int same_many(const many *a, const many *b) {
  uint32_t i;
  if (a->form != b->form || a->count != b->count || (a->count && a->size != b->size)) return 0;
  for (i = 0; i < a->count; i++)
    if (a->item[i] != b->item[i]) return 0;
  return 1;
}

static int add_digits(machine *m, const bcir_ecn_step *s, many *v, const char *name) {
  int64_t number = (int64_t)v->item[0];
  uint64_t rest = number < 0 ? (uint64_t)0 - (uint64_t)number : (uint64_t)number;
  uint32_t digits = 1, size, at;
  uint64_t of = rest;
  while (of >= 10u) {
    digits++;
    of /= 10u;
  }
  size = digits + ((number < 0 || (s->flag && number > 0)) ? 1u : 0u);
  if (s->size && size > s->size) return refuse(m, name, "it does not fit into the characters (X.692 24.7.12)");
  if (s->size > MAX_ITEMS) return out_of_range(m, name);
  v->form = BCIR_ECN_TEXT;
  v->count = s->size ? s->size : size;
  for (at = 0; at < v->count - size; at++) v->item[at] = s->pad;
  if (size > digits) v->item[at] = number < 0 ? '-' : '+';
  for (at = v->count; digits > 0u; digits--) {
    v->item[--at] = '0' + rest % 10u;
    rest /= 10u;
  }
  return 1;
}

/* The number that is written so: the padding stands before the sign (24.7.13). */
static int from_digits(machine *m, const bcir_ecn_step *s, many *v, const char *name) {
  uint32_t at = 0;
  int64_t number = 0;
  int minus = 0;
  if (v->form != BCIR_ECN_TEXT) return refuse(m, name, "characters are needed");
  while (s->size && at < v->count && v->item[at] == s->pad) at++;
  if (at < v->count && (v->item[at] == '-' || v->item[at] == '+')) {
    minus = v->item[at] == '-';
    at++;
    if (at == v->count) return refuse(m, name, "it is no number that INT-TO-CHARS writes");
  }
  for (; at < v->count; at++) {
    int64_t digit;
    if (v->item[at] < '0' || v->item[at] > '9') return refuse(m, name, "it is no number that INT-TO-CHARS writes");
    digit = (int64_t)(v->item[at] - '0');
    if (!multiply(number, 10, &number) || !add_to(number, minus ? -digit : digit, &number))
      return out_of_range(m, name);
  }
  v->form = BCIR_ECN_INTEGER;
  v->count = 1;
  v->item[0] = (uint64_t)number;
  return 1;
}

static int is_in(const bcir_ecn_pair *pair, int64_t number) {
  return pair->low <= number && number <= pair->high;
}

/* One transform of one element, and `back` from its result to a source that gives it, which `chain_back` sees to.
 * `size` is the number of bits of the element, and of what is made of it. */
static int step_one(machine *m, const bcir_ecn_step *s, int back, uint64_t *item, uint32_t *size, const char *name) {
  int64_t number = (int64_t)*item, out = 0;
  uint32_t i, bits;
  switch (s->op) {
  case BCIR_ECN_T_ADD:
    if (back ? !take_from(number, s->number, &out) : !add_to(number, s->number, &out))
      return out_of_range(m, name);
    break;
  case BCIR_ECN_T_MULTIPLY:
    if (back) {
      out = number / s->number;
    } else if (!multiply(number, s->number, &out)) {
      return out_of_range(m, name);
    }
    break;
  case BCIR_ECN_T_DIVIDE:
    if (!back) {
      out = number / s->number;
    } else if (!multiply(number, s->number, &out)) {
      return out_of_range(m, name);
    }
    break;
  case BCIR_ECN_T_NEGATE:
    if (number == INT64_MIN) return out_of_range(m, name);
    out = -number;
    break;
  case BCIR_ECN_T_MODULO:
    out = number % s->number;
    break;
  case BCIR_ECN_T_MAP:
    for (i = 0; i < s->count; i++)
      if (back ? (int64_t)s->pair[i].to == number : is_in(&s->pair[i], number)) break;
    if (i == s->count) return refuse(m, name, "it is in no source of the mapping (X.692 24.3.10)");
    out = back ? s->pair[i].low : (int64_t)s->pair[i].to;
    break;
  case BCIR_ECN_T_NOT:
    out = !number;
    break;
  case BCIR_ECN_T_TRUTH_TO_INT:
    out = back ? number == s->number : number ? s->number : 1 - s->number;
    break;
  case BCIR_ECN_T_INT_TO_TRUTH:
    if (back) {
      for (i = 0; i < s->count && (int64_t)s->pair[i].to != number; i++) {}
      if (i == s->count) return refuse(m, name, "nothing is mapped to it (X.692 24.6.8)");
      out = s->pair[i].low;
      break;
    }
    for (i = 0; i < s->count && !is_in(&s->pair[i], number); i++) {}
    if (i < s->count) {
      out = (int64_t)s->pair[i].to;
    } else if (s->flag == 3u) {
      return refuse(m, name, "it is neither true nor false (X.692 24.6.8)");
    } else {
      out = (s->flag & 1u) == 0u;
    }
    break;
  case BCIR_ECN_T_INT_TO_BITS:
  case BCIR_ECN_T_BITS_TO_INT:
    if (back == (s->op == BCIR_ECN_T_BITS_TO_INT)) { /* a number for bits */
      if (number < 0 && !s->flag) return refuse(m, name, "it is negative, and a positive-int is to be made of it");
      bits = least_bits(number, s->flag);
      if (s->size && bits > s->size) return refuse(m, name, "it does not fit into the bits (X.692 24.8.16)");
      *size = s->size ? s->size : bits;
      *item = low_bits((uint64_t)number, *size);
      return 1;
    }
    if (*size == 0u) return refuse(m, name, "no bits are no number");
    if (*size < 64u && s->flag && (*item >> (*size - 1u)) & 1u) *item |= ~(uint64_t)0 << *size;
    if (*size == 64u && !s->flag && *item >> 63) return out_of_range(m, name);
    *size = 0;
    return 1;
  case BCIR_ECN_T_LISTED:
    for (i = 0; i < s->count; i++)
      if (back ? s->pair[i].to == *item && s->pair[i].to_size == *size
               : (uint64_t)s->pair[i].low == *item && s->pair[i].size == *size)
        break;
    if (i == s->count) return refuse(m, name, "it is not in the list (X.692 24.10.10, 24.11.6, 24.12, 24.13.8)");
    *size = back ? s->pair[i].size : s->pair[i].to_size;
    *item = back ? (uint64_t)s->pair[i].low : s->pair[i].to;
    return 1;
  case BCIR_ECN_T_CHAR_TO_BITS:
  case BCIR_ECN_T_BITS_TO_CHAR:
    if (back == (s->op == BCIR_ECN_T_BITS_TO_CHAR)) { /* a character for bits */
      if (number > s->number) return refuse(m, name, "it is not among the characters here (X.692 24.10.11.3)");
      bits = least_bits(number, 0);
      if (s->size && bits > s->size) return refuse(m, name, "it does not fit into the bits (X.692 24.8.16)");
      *size = s->size ? s->size : bits;
      return 1;
    }
    if (*size == 0u) return refuse(m, name, "no bits are no number");
    if (*item > (uint64_t)s->number)
      return refuse(m, name, "it is no number of a character here (X.692 24.10.11.3, 24.11.5)");
    *size = 0;
    return 1;
  default:
    return refuse(m, name, "it is no transform");
  }
  *item = (uint64_t)out;
  return 1;
}

/* What the result of a transform is, or of a source for `back`. */
static uint8_t step_form(const bcir_ecn_step *s, int back) {
  switch (s->op) {
  case BCIR_ECN_T_NOT:
    return BCIR_ECN_BOOLEAN;
  case BCIR_ECN_T_TRUTH_TO_INT:
    return back ? BCIR_ECN_BOOLEAN : BCIR_ECN_INTEGER;
  case BCIR_ECN_T_INT_TO_TRUTH:
    return back ? BCIR_ECN_INTEGER : BCIR_ECN_BOOLEAN;
  case BCIR_ECN_T_INT_TO_BITS:
    return back ? BCIR_ECN_INTEGER : BCIR_ECN_BITS;
  case BCIR_ECN_T_BITS_TO_INT:
    return back ? BCIR_ECN_BITS : BCIR_ECN_INTEGER;
  case BCIR_ECN_T_CHAR_TO_BITS:
    return back ? BCIR_ECN_TEXT : BCIR_ECN_BITS;
  case BCIR_ECN_T_BITS_TO_CHAR:
    return back ? BCIR_ECN_BITS : BCIR_ECN_TEXT;
  case BCIR_ECN_T_LISTED:
    return (back ? s->flag : s->text) ? BCIR_ECN_TEXT : BCIR_ECN_BITS;
  default:
    return BCIR_ECN_INTEGER;
  }
}

static int apply_step(machine *m, const bcir_ecn_step *s, int back, many *v, const char *name) {
  uint32_t i, size = v->size;
  if (s->op == BCIR_ECN_T_INT_TO_TEXT) return back ? from_digits(m, s, v, name) : add_digits(m, s, v, name);
  if (s->op == BCIR_ECN_T_SPLIT || s->op == BCIR_ECN_T_JOIN) {
    uint64_t bits = 0;
    if (back == (s->op == BCIR_ECN_T_JOIN)) { /* the elements of some bits */
      if (v->size % s->size) return refuse(m, name, "it is no multiple of the unit (X.692 24.15.6)");
      bits = v->item[0];
      v->count = v->size / s->size;
      for (i = 0; i < v->count; i++) v->item[i] = low_bits(bits >> (v->size - (i + 1u) * s->size), s->size);
      v->size = s->size;
      return 1;
    }
    if (v->count * v->size > 64u) return out_of_range(m, name);
    for (i = 0; i < v->count; i++) bits = v->size == 64u ? v->item[i] : (bits << v->size) | v->item[i];
    v->size = v->count * v->size;
    v->count = 1;
    v->item[0] = bits;
    return 1;
  }
  for (i = 0; i < v->count; i++) {
    size = v->size;
    if (!step_one(m, s, back, &v->item[i], &size, name)) return 0;
  }
  v->size = size;
  v->form = step_form(s, back);
  return 1;
}

/* The source that gives a result (24.2.8). One that none gives is an error of the encoding. */
static int chain_back(machine *m, const bcir_ecn_chain *c, many *v, const char *name) {
  uint32_t i;
  for (i = c->count; i > 0u; i--) {
    copy_many(&m->two, v);
    if (!apply_step(m, &c->step[i - 1u], 1, v, name)) return 0;
    copy_many(&m->three, v);
    if (!apply_step(m, &c->step[i - 1u], 0, &m->three, name)) return 0;
    if (!same_many(&m->two, &m->three)) return refuse(m, name, "it is no result of the transform (X.692 24.2.8)");
  }
  return 1;
}

static int chain_apply(machine *m, const bcir_ecn_chain *c, many *v, const char *name) {
  uint32_t i;
  if (c->reversible) copy_many(&m->four, v);
  for (i = 0; i < c->count; i++)
    if (!apply_step(m, &c->step[i], 0, v, name)) return 0;
  if (c->reversible) {
    copy_many(&m->five, v);
    if (!chain_back(m, c, &m->five, name)) return 0;
    if (!same_many(&m->four, &m->five))
      return refuse(m, name, "it does not come back from its transform (X.692 24.2.8)");
  }
  return 1;
}

/* A value as transforms have it: octets and characters are elements, the bits of a bitstring one. */
static int gathered(machine *m, const value_t *value, const char *name) {
  many *v = &m->one;
  size_t i;
  v->form = value->form;
  v->count = 1;
  v->size = 0;
  if (value->form == BCIR_ECN_INTEGER || value->form == BCIR_ECN_BOOLEAN) {
    v->item[0] = (uint64_t)value->of.number;
    return 1;
  }
  if (value->count > MAX_ITEMS) return out_of_range(m, name);
  if (value->form == BCIR_ECN_BITS) {
    v->size = (uint32_t)value->count;
    v->item[0] = bits_at(value->of.octets, 0u, v->size);
    return 1;
  }
  v->form = value->form == BCIR_ECN_OCTETS ? BCIR_ECN_BITS : value->form;
  v->size = value->form == BCIR_ECN_OCTETS ? 8u : 0u;
  v->count = (uint32_t)value->count;
  for (i = 0; i < value->count; i++)
    v->item[i] = value->form == BCIR_ECN_OCTETS ? value->of.octets[i] : value->of.text[i];
  return 1;
}

/* What transforms make of a field's value. The characters of the result are there until the next one. */
static int transformed(machine *m, const bcir_ecn_chain *c, int back, scalar *value, const char *name) {
  many *v = &m->one;
  uint8_t octets[8];
  value_t whole;
  uint32_t i;
  if (c == NULL) return 1;
  if (value->wide) return out_of_range(m, name);
  whole = value_of(value, octets);
  if (!gathered(m, &whole, name)) return 0;
  if (!(back ? chain_back(m, c, v, name) : chain_apply(m, c, v, name))) return 0;
  *value = plain(v->form, 0u);
  if (v->form == BCIR_ECN_TEXT) {
    for (i = 0; i < v->count; i++) m->spelled[i] = (uint32_t)v->item[i];
    value->size = (uint8_t)v->count;
    value->text = m->spelled;
    return 1;
  }
  if (v->count != 1u) return refuse(m, name, "the transforms make no single value of it (X.692 24.2.8)");
  value->size = (uint8_t)v->size;
  value->number = v->item[0];
  return 1;
}

/* And a value of the form `form`, in memory of its own. */
static int scattered(machine *m, uint8_t form, value_t *out) {
  const many *v = &m->one;
  uint32_t i;
  if (form == BCIR_ECN_INTEGER || form == BCIR_ECN_BOOLEAN) {
    *out = number_value(form, (int64_t)v->item[0]);
    return 1;
  }
  if (form == BCIR_ECN_TEXT) {
    uint32_t *text = (uint32_t *)several(m, v->count, sizeof *text);
    if (text == NULL) return 0;
    for (i = 0; i < v->count; i++) text[i] = (uint32_t)v->item[i];
    *out = text_value(text, v->count);
    return 1;
  } else {
    uint32_t octets = form == BCIR_ECN_OCTETS ? v->count : (v->size + 7u) / 8u;
    uint8_t *made = (uint8_t *)several(m, octets, 1u);
    if (made == NULL) return 0;
    if (form == BCIR_ECN_OCTETS) {
      for (i = 0; i < octets; i++) made[i] = (uint8_t)v->item[i];
      *out = octets_value(form, made, octets);
      return 1;
    }
    clear(made, octets);
    for (i = 0; i < v->size; i++) set_bit(made, i, (unsigned)(v->item[0] >> (v->size - 1u - i)) & 1u);
    *out = octets_value(form, made, v->size);
    return 1;
  }
}

/* --- what determinants refer to (21.3 to 21.7) -------------------------------------------------------------------- */

static void begin_spot(spot *s, uint64_t pos) {
  s->start = pos;
  s->end = 0;
  s->closed_count = 0;
  s->closed_at = 0;
  s->node = NULL;
  s->cell = NULL;
  s->op = NULL;
  s->bounded = 0;
  s->closed = 0;
  s->done = 0;
  s->value = plain(BCIR_ECN_NOTHING, 0u);
}

/* What is asked for of the part `part` of a place, as that place's own way says it. */
static int further(machine *m, way *of, uint32_t part, way **out) {
  way **tail = out;
  uint32_t i;
  *out = NULL;
  for (; of != NULL; of = of->next)
    for (i = 0; i < of->want->ways; i++)
      if (of->want->way[i].part == part) {
        way *one = (way *)passing(m, sizeof *one);
        if (one == NULL) return 0;
        one->next = NULL;
        one->there = of->there;
        one->want = of->want->way[i].want;
        *tail = one;
        tail = &one->next;
      }
  return 1;
}

/* The elements beneath a part are those of an earlier repetition, or of none. */
static void forget(way *of, uint32_t part) {
  uint32_t i, j;
  for (; of != NULL; of = of->next)
    for (i = 0; i < of->want->ways; i++)
      if (of->want->way[i].part == part) {
        const bcir_ecn_want *want = of->want->way[i].want;
        for (j = 0; j < want->slots; j++) of->there[want->first + j].at = NULL;
      }
}

static spot *spot_of(machine *m, const bcir_ecn_told *t, const char *name) {
  slot *there;
  if (t->key == 0u) return &m->run.outer;
  there = m->run.env[t->key - 1u];
  if (there == NULL || there[t->slot].at == NULL) {
    refuse(m, name, "what tells it does not stand before it (X.692 22.4.2.6)");
    return NULL;
  }
  return there[t->slot].at;
}

static int is_outer(const bcir_ecn_told *t) {
  return t != NULL && t->by == BCIR_ECN_BY_CONTAINER && t->key == 0u;
}

/* What a field says that an encoder uses: 1, or 0 as long as it has no value, and -1 where this cannot go on. */
static int asked(machine *m, const bcir_ecn_told *t, const char *name, scalar *out) {
  const spot *s = spot_of(m, t, name);
  if (s == NULL) return -1;
  *out = s->value;
  if (out->form == BCIR_ECN_NOTHING) return 0;
  if (transformed(m, t->chain, 0, out, name)) return 1;
  return complained(m) ? 0 : -1;
}

static int takes(machine *m, const op_t *op, const value_t *value);

/* Whether a field can have a value, as far as that alone says so: 1, or 0 with what is wrong. */
static int can_have(machine *m, const spot *s, const scalar *what) {
  uint8_t octets[8];
  value_t value = value_of(what, octets);
  return takes(m, s->op, &value);
}

/* Whether a field can say a number, and the value that does so: 1 or 0, and -1 where this cannot go on. */
static int can_say(machine *m, const bcir_ecn_told *t, const spot *s, uint64_t number, scalar *out, const char *name) {
  *out = plain(BCIR_ECN_INTEGER, number);
  if (transformed(m, t->chain, 0, out, name) && can_have(m, s, out)) return 1;
  if (m->status != BCIR_ECN_REFUSED) return -1;
  m->status = BCIR_ECN_OK;
  return 0;
}

/* A value that a field can have: a number around this one, a small one, or the value that says such a number. */
static int any_value(machine *m, const bcir_ecn_told *t, const spot *s, uint64_t near, scalar *out, const char *name) {
  uint64_t less = near < MAX_LOOKED ? near : MAX_LOOKED - 1u, i;
  for (i = 1u; i < 2u * MAX_LOOKED + less; i++) {
    uint64_t one = near + i;
    int can;
    if (i >= MAX_LOOKED) one = i < MAX_LOOKED + less ? near - (i - MAX_LOOKED + 1u) : i - MAX_LOOKED - less;
    if (t->form == BCIR_ECN_INTEGER) {
      *out = plain(BCIR_ECN_INTEGER, one);
      if (can_have(m, s, out)) return 1;
      if (m->status != BCIR_ECN_REFUSED) return 0;
      m->status = BCIR_ECN_OK;
    }
    can = can_say(m, t, s, one, out, name);
    if (can) return can > 0;
  }
  *out = plain(BCIR_ECN_NOTHING, 0u);
  return 1;
}

/* What a field is told, with its characters in memory that lasts. */
static int keep(machine *m, scalar *what) {
  uint32_t *text;
  unsigned i;
  if (what->form != BCIR_ECN_TEXT) return 1;
  text = (uint32_t *)lasting(m, what->size * sizeof *text);
  if (text == NULL) return 0;
  for (i = 0; i < what->size; i++) text[i] = what->text[i];
  what->text = text;
  return 1;
}

/* What lasts of a determinant. */
static standing *standing_of(machine *m, const bcir_ecn_told *t) {
  standing *one;
  for (one = m->run.standing; one != NULL; one = one->next)
    if (one->told == t) return one;
  one = (standing *)lasting(m, sizeof *one);
  if (one == NULL) return NULL;
  one->next = m->run.standing;
  one->told = t;
  one->lost_in = 0;
  one->looked = 0;
  one->value = plain(BCIR_ECN_NOTHING, 0u);
  m->run.standing = one;
  return one;
}

/* What `t` is to tell: the field gets it or, where the encoder uses the field, has to say it (21.3.4). A number may be
 * another one once all fields have their bits. So a field that cannot say this one has to have its own bits: with what
 * it said the time before, or with any value that it can have. */
static int say(machine *m, const bcir_ecn_told *t, scalar what, const char *name) {
  run *r = &m->run;
  const uint64_t near = what.number;
  const uint8_t form = what.form;
  scalar got;
  node *n;
  spot *s;
  if (t->by == BCIR_ECN_BY_FIELD_USED) {
    int found = asked(m, t, name, &got);
    if (found < 0) return 0;
    if (found && !same_scalar(&got, &what)) complain(m, name, "what tells it says something else (X.692 21.3.5)");
    return 1;
  }
  s = spot_of(m, t, name);
  if (s == NULL) return 0;
  n = s->node;
  if (n == NULL) return fail(m, BCIR_ECN_ARG, name, "the tables keep nothing of a field that is set");
  if (!transformed(m, t->chain, 0, &what, name) || !can_have(m, s, &what)) {
    if (!complained(m)) return 0;
    if (n->said_in == r->turn) return 1;
    if (n->said_in != 0u && n->said_in + 1u == r->turn) {
      what = n->said;
    } else if (form == BCIR_ECN_BOOLEAN) {
      return 1;
    } else {
      standing *one = standing_of(m, t);
      if (one == NULL) return 0;
      if (!one->looked && (!any_value(m, t, s, near, &one->value, name) || !keep(m, &one->value))) return 0;
      one->looked = 1;
      if (one->value.form == BCIR_ECN_NOTHING) return 1;
      what = one->value;
    }
  }
  if (n->said_in == r->turn) {
    if (!same_scalar(&n->said, &what)) complain(m, name, "one field is set to two values (X.692 21.3.4)");
    return 1;
  }
  if (n->said_in + 1u != r->turn || n->said_in == 0u || !same_scalar(&n->said, &what)) r->changed = 1;
  if (n->given_in == r->turn && !same_scalar(&s->value, &what) && r->other.what == NULL) {
    r->other.where = name;
    r->other.what = "the value given is not what it tells (X.692 21.3.4)";
  }
  if (!same_scalar(&n->said, &what)) { /* its characters in room of its own, which it has for all times */
    if (what.form == BCIR_ECN_TEXT) {
      unsigned i;
      if (n->spelled == NULL) n->spelled = (uint32_t *)lasting(m, MAX_ITEMS * sizeof *n->spelled);
      if (n->spelled == NULL) return 0;
      for (i = 0; i < what.size; i++) n->spelled[i] = what.text[i];
      what.text = n->spelled;
    }
    n->said = what;
  }
  n->said_in = r->turn;
  r->said++;
  return 1;
}

static int say_number(machine *m, const bcir_ecn_told *t, uint64_t number, const char *name) {
  return say(m, t, plain(BCIR_ECN_INTEGER, number), name);
}

static int say_truth(machine *m, const bcir_ecn_told *t, int truth, const char *name) {
  return say(m, t, plain(BCIR_ECN_BOOLEAN, truth ? 1u : 0u), name);
}

/* Whether the field that tells something is there, and stands before what is at work. */
static int is_before(const run *r, const bcir_ecn_told *t) {
  const slot *there = t->key == 0u ? NULL : r->env[t->key - 1u];
  return there != NULL && there[t->slot].at != NULL;
}

/* What a determinant tells a decoder. The value of a field that an encoder sets for it is marked. */
static int heard(machine *m, const bcir_ecn_told *t, const char *name, scalar *out) {
  const spot *s = spot_of(m, t, name);
  if (s == NULL) return 0;
  *out = s->value;
  if (out->form == BCIR_ECN_NOTHING) return refuse(m, name, "what tells it does not stand before it (X.692 22.4.2.6)");
  if (t->sets && s->cell != NULL) s->cell->mark = BCIR_ECN_SET_BY_ENCODER;
  return transformed(m, t->chain, t->by != BCIR_ECN_BY_FIELD_USED, out, name);
}

/* The same of a number that is not negative. */
static int number_of(machine *m, const bcir_ecn_told *t, const char *name, uint64_t *out) {
  scalar got;
  if (!heard(m, t, name, &got)) return 0;
  if ((int64_t)got.number < 0) return refuse(m, name, "what tells its size is a negative number");
  *out = got.number;
  return 1;
}

/* A container whose end is to tell something, and that a reader knows while it is inside (21.3.6). */
static spot *container(machine *m, const bcir_ecn_told *t, const char *name) {
  spot *s = spot_of(m, t, name);
  if (s == NULL) return NULL;
  if (s->done || !s->bounded) {
    refuse(m, name, "the container that ends it is not around it, or nothing tells its own end "
                    "(X.692 21.3.6, 22.4.2.7)");
    return NULL;
  }
  return s;
}

/* The end of the container ends an element at `pos`, or says that one is absent: nothing may follow, no bit and no
 * element (22.4.2.7, 22.5.2.10, 22.7.2.8). */
static int close_by(machine *m, const bcir_ecn_told *t, const char *name, uint64_t pos) {
  run *r = &m->run;
  spot *s = container(m, t, name);
  if (s == NULL) return 0;
  if (s->closed && (s->closed_count != r->count || s->closed_at != pos))
    return refuse(m, name, "it stands behind what the end of its container ends (X.692 22.4.2.7)");
  if (r->trying != NULL && !s->closed) {
    closing *one = (closing *)lasting(m, sizeof *one);
    if (one == NULL) return 0;
    one->next = r->closings;
    one->of = s;
    r->closings = one;
  }
  s->closed = 1;
  s->closed_count = r->count;
  s->closed_at = pos;
  return 1;
}

/* The value of a container ends at `pos`. */
static int ended(machine *m, const spot *s, const char *name, uint64_t pos) {
  if (s != NULL && s->closed && (s->closed_count != m->run.count || s->closed_at != pos))
    return refuse(m, name, "something stands behind what its end ends (X.692 22.4.2.7)");
  return 1;
}

/* Whether the bits from a position on may be what #OUTER added to fill its last unit (25.3.4). */
static int is_padding(const machine *m, const bcir_ecn_told *t, uint64_t pos, uint64_t end) {
  return is_outer(t) && (end < pos || end - pos < m->run.whole->unit);
}

/* --- a constructor at work ---------------------------------------------------------------------------------------- */

/* The level of nesting that a constructor is within itself, and room for the elements of the structures that are there
 * while it is at work. */
static int enter_within(machine *m, frame *f, way *of) {
  const op_t *op = f->op;
  run *r = &m->run;
  uint32_t i, j;
  f->level = m->level;
  f->way = of;
  f->opened = 1;
  f->was = 0;
  if (op->within) {
    f->was = m->open[op->within - 1u];
    if (f->was == m->level + 1u) {
      if (m->level >= MAX_LEVELS)
        return fail(m, BCIR_ECN_BOUND, op->name, "it is within itself deeper than the bound on recursive types");
      m->level++;
    }
    m->open[op->within - 1u] = (uint16_t)(m->level + 1u);
  }
  if (op->frames == 0u) return 1;
  f->held = (slot **)passing(m, op->frames * sizeof *f->held);
  if (f->held == NULL) return 0;
  for (i = 0; i < op->frames; i++) {
    const bcir_ecn_frame *one = &op->frame[i];
    slot *there = (slot *)passing(m, one->slots * sizeof *there);
    if (there == NULL) return 0;
    for (j = 0; j < one->slots; j++) there[j].at = NULL;
    f->held[i] = r->env[one->key - 1u];
    r->env[one->key - 1u] = there;
    f->entered++;
    if (one->want != NULL) {
      way *cell = (way *)passing(m, sizeof *cell);
      if (cell == NULL) return 0;
      if (one->want->used) there[one->want->first].at = r->here;
      cell->next = f->way;
      cell->there = there;
      cell->want = one->want;
      f->way = cell;
    }
  }
  return 1;
}

static void leave_within(machine *m, frame *f) {
  if (!f->opened) return;
  f->opened = 0;
  while (f->entered > 0u) {
    f->entered--;
    m->run.env[f->op->frame[f->entered].key - 1u] = f->held[f->entered];
  }
  if (f->op->within) m->open[f->op->within - 1u] = f->was;
  m->level = f->level;
}

/* Where a component or an element may begin (22.10.3.5). */
static uint64_t after(const bcir_ecn_align *each, uint64_t pos) {
  return each == NULL ? pos : pos + lead(pos, each->unit);
}

/* What stands in a structure for the element that it replaces, for a flag in it (22.7.2.7). */
static int way_of_flag(machine *m, const op_t *op, way **out) {
  const bcir_ecn_replaced *of = op->of.replaced;
  way *one;
  *out = NULL;
  if (of->key == 0u) return 1;
  one = (way *)passing(m, sizeof *one);
  if (one == NULL) return 0;
  one->next = NULL;
  one->there = m->run.env[of->key - 1u];
  one->want = of->want;
  if (one->there == NULL) return refuse(m, op->name, "its flag has no structure to stand in");
  *out = one;
  return 1;
}

/* --- checksums, BCIR's own ---------------------------------------------------------------------------------------- */

static int note_sum(machine *m, const op_t *op, uint64_t pos) {
  run *r = &m->run;
  sum *one = r->spare;
  if (one != NULL) {
    r->spare = one->next;
  } else {
    one = (sum *)lasting(m, sizeof *one);
    if (one == NULL) return 0;
  }
  one->next = NULL;
  one->op = op;
  one->at = pos;
  if (r->last != NULL) {
    r->last->next = one;
  } else {
    r->sums = one;
  }
  r->last = one;
  return 1;
}

/* One octet more, the `at`th, of those that a sum is over. */
static uint32_t summed(uint8_t how, uint32_t total, uint64_t at, uint8_t octet) {
  unsigned i;
  if (how == BCIR_ECN_SUM_ZERO) return total + octet;
  if (how == BCIR_ECN_SUM_INTERNET) {
    total += at % 2u ? octet : (uint32_t)octet << 8;
    return (total & 0xFFFFu) + (total >> 16);
  }
  total ^= octet;
  for (i = 0; i < 8u; i++) total = total & 1u ? (total >> 1) ^ 0xEDB88320u : total >> 1;
  return total;
}

static uint32_t sum_begun(uint8_t how) {
  return how == BCIR_ECN_SUM_CRC32 ? 0xFFFFFFFFu : 0u;
}

/* What stands in the message for a sum: the last octets of this, as many as it has. */
static uint32_t sum_done(uint8_t how, uint32_t total) {
  return how == BCIR_ECN_SUM_ZERO ? 0u - total : ~total;
}

/* The checksums of a complete encoding of `size` bits, one behind another: a writer sets them, a reader holds the
 * encoding to them. One that covers the whole counts its own octets as zeros, and is the last. */
static int sums_of(machine *m, const uint8_t *octets, uint8_t *into, uint64_t size) {
  uint32_t total[4] = {0u, 0u, 0u, 0u};
  uint64_t upto[4] = {0u, 0u, 0u, 0u}, i;
  const sum *one;
  for (one = m->run.sums; one != NULL; one = one->next)
    if (one->op->of.checksum->whole && one->next != NULL)
      return refuse(m, m->run.whole->op->name,
                    "a checksum covers the whole encoding, and another one behind it covers that checksum");
  for (one = m->run.sums; one != NULL; one = one->next) {
    const bcir_ecn_checksum *c = one->op->of.checksum;
    uint64_t first = one->at / 8u;
    uint32_t value;
    if (one->at % 8u) return refuse(m, one->op->name, "a checksum stands where no octet begins");
    if (c->whole && size % 8u)
      return refuse(m, one->op->name, "a checksum covers whole octets, and the encoding has none");
    if (octets == NULL) continue;
    if (c->whole) {
      value = sum_begun(c->how);
      for (i = 0; i < size / 8u; i++)
        value = summed(c->how, value, i, i >= first && i < first + c->octets ? 0u : octets[(size_t)i]);
    } else {
      if (upto[c->how] == 0u) total[c->how] = sum_begun(c->how);
      for (i = upto[c->how]; i < first; i++) total[c->how] = summed(c->how, total[c->how], i, octets[(size_t)i]);
      upto[c->how] = first;
      value = total[c->how];
    }
    value = sum_done(c->how, value);
    for (i = 0; i < c->octets; i++) {
      uint8_t octet = (uint8_t)(value >> (8u * (c->octets - 1u - (unsigned)i)));
      if (into != NULL) {
        into[(size_t)(first + i)] = octet;
      } else if (octets[(size_t)(first + i)] != octet) {
        return refuse(m, one->op->name, "it is not the checksum of the octets that it covers");
      }
    }
  }
  return 1;
}

/* That no checksum was noted since `last`: none stands in bits whose order is reversed. */
static int none_turned(machine *m, const sum *last) {
  if (m->run.last != last)
    return refuse(m, m->run.last->op->name, "BCIR has no checksum within bits whose order is reversed");
  return 1;
}

/* --- an encoder: where an element stands, and its space ----------------------------------------------------------- */

/* What makes 1 of a number by multiplication, where numbers go on with 0 behind the one before `n`. The two have no
 * common divisor. */
static uint64_t inverse(uint64_t number, uint64_t n) {
  uint64_t over = n, rest = number;
  int64_t x = 0, next = 1;
  while (rest) {
    uint64_t times = over / rest, left = over % rest;
    int64_t then = x - (int64_t)times * next;
    over = rest;
    rest = left;
    x = next;
    next = then;
  }
  return (uint64_t)(x < 0 ? x + (int64_t)n : x);
}

/* 22.2.3.2, for ALIGNED TO ANY: the first place from `*at` on, in steps of so many bits, that the pointer can say, and
 * without one the first that is a whole number of its units behind it. */
static int leap(machine *m, const bcir_ecn_pointer *start, const spot *from, uint32_t step, uint64_t *at,
                const char *name) {
  uint64_t away = *at - from->start, both = start->unit, rest = step % both, units, by, i;
  standing *one;
  while (rest) {
    uint64_t over = both % rest;
    both = rest;
    rest = over;
  }
  if (away % both) return 1;
  units = start->unit / both;
  away += (units - away / both % units) % units * inverse(step / both % units, units) % units * step;
  by = units * step;
  one = standing_of(m, &start->told);
  if (one == NULL) return 0;
  *at = from->start + away;
  if (one->lost_in == m->run.turn) return 1;
  for (i = 0; i < MAX_LOOKED; i++) {
    scalar what;
    int can = can_say(m, &start->told, from, (away + i * by) / start->unit, &what, name);
    if (can < 0) return 0;
    if (can) {
      *at += i * by;
      return 1;
    }
  }
  one->lost_in = m->run.turn;
  return 1;
}

/* 22.2.3, 22.3.3: where an element starts that would start at `pos`; its pointer says so. ALIGNED TO ANY takes the
 * fewest bits that the pointer can say. */
static int put_start(machine *m, const bcir_ecn_align *align, const bcir_ecn_pointer *start, uint64_t pos,
                     const char *name, uint64_t *out) {
  uint64_t at = align == NULL ? pos : pos + lead(pos, align->unit);
  if (start != NULL) {
    const spot *from = spot_of(m, &start->told, name);
    uint64_t units;
    if (from == NULL || (align != NULL && align->any && !leap(m, start, from, align->unit, &at, name))) return 0;
    units = (at - from->start) / start->unit;
    if (units == 0u || (at - from->start) % start->unit)
      complain(m, name, "no number of units leads from its pointer to it (X.692 22.3.3.1, 22.3.4.2)");
    if (!say_number(m, &start->told, units ? units : 1u, name)) return 0; /* 0 may take no bits in the field */
  }
  if (align != NULL) put_repeated(&m->run, pos, at, &align->fill);
  *out = at;
  return 1;
}

/* 22.3.3.1: a component is absent, and what points to it, or would point to what encodes it, says so. */
static int put_gone(machine *m, const bcir_ecn_member *one) {
  const bcir_ecn_presence *how = one->optional;
  uint32_t i;
  if (how != NULL && how->start != NULL && !say_number(m, &how->start->told, 0u, how->name)) return 0;
  for (i = 0; i < one->gones; i++) {
    const bcir_ecn_gone *g = &one->gone[i];
    if (g->side != BCIR_ECN_DECODERS && is_before(&m->run, &g->start->told) &&
        !say_number(m, &g->start->told, 0u, g->name))
      return 0;
  }
  return 1;
}

/* 22.9.3.1: that the handle of an element from `at` to `end` is one of the numbers that the object says. Nobody knows
 * that of bits which nobody has. */
static void exhibits(machine *m, const op_t *op, uint64_t at, uint64_t end) {
  const bcir_ecn_handle *handle = op->place == NULL ? NULL : op->place->handle;
  uint64_t number = 0;
  uint32_t i;
  if (handle == NULL) return;
  if (handle->position[handle->positions - 1u] >= end - at) {
    complain(m, op->name, "its encoding has no bit at a position of its handle (X.692 22.9.3.1)");
    return;
  }
  if (handle->spans == 0u || !at_hand(&m->run, end)) return;
  for (i = 0; i < handle->positions; i++)
    number = (number << 1) | bit_of(m->run.out, at + handle->position[i]);
  for (i = 0; i < handle->spans; i++)
    if (handle->span[i].low <= number && number <= handle->span[i].high) return;
  complain(m, op->name, "its handle is none of its values (X.692 22.9.3.1)");
}

/* The bits of the space for a value that has so many (22.4.3). */
static int space(machine *m, const op_t *op, uint64_t needed, uint64_t at, uint64_t *total) {
  const bcir_ecn_box *box = op->box;
  uint64_t units;
  *total = needed;
  if (box == NULL) return 1;
  if (box->unit == 0u) { /* the elements of a repetition are its space */
    if (box->told != NULL && box->told->by == BCIR_ECN_BY_CONTAINER)
      return close_by(m, box->told, op->name, at + needed);
    return 1;
  }
  if (box->fixed) {
    if (needed > box->size) {
      complain(m, op->name, "it does not fit into its space (X.692 22.4.3.2)");
    } else {
      *total = box->size;
    }
    return 1;
  }
  units = units_of(needed, box->unit);
  *total = units * box->unit;
  if (box->told == NULL) return 1;
  if (box->told->by == BCIR_ECN_BY_CONTAINER) {
    /* A number that the whole encoding ends takes the units that #OUTER would fill as well, and so does what may have
     * more of them than it needs: a reader takes as many. */
    if ((op->kind == BCIR_ECN_OP_NUMBER || box->option) && is_outer(box->told))
      *total += lead(at + *total, m->run.whole->unit) / box->unit * box->unit;
    return close_by(m, box->told, op->name, at + *total);
  }
  if (box->option && box->told->by == BCIR_ECN_BY_FIELD_USED) { /* 22.4.3.4: that of who fills the field */
    scalar more;
    int found = asked(m, box->told, op->name, &more);
    if (found < 0) return 0;
    if (found && (int64_t)more.number > 0 && more.number > units) {
      if (more.number > MAX_ASKED / box->unit)
        return fail(m, BCIR_ECN_BOUND, op->name, "a field asks for more bits of its space than the bound on them");
      units = more.number;
      *total = units * box->unit;
    }
  }
  return say_number(m, box->told, units, op->name);
}

/* How many bits stand before a value that leans to the right, for the next time over it. */
static void moved(machine *m, uint64_t before) {
  run *r = &m->run;
  node *n = r->here == NULL ? NULL : r->here->node;
  if (n == NULL) return;
  if (n->shifted_in == 0u || n->shifted_in + 1u != r->turn || n->shift != before) r->changed = 1;
  n->shift = before;
  n->shifted_in = r->turn;
  r->said++;
}

/* The space of a value that has `needed` bits, and how many stand before these (22.4.3, 22.8.3). */
static int filled(machine *m, const op_t *op, uint64_t at, uint64_t needed, uint64_t *before, uint64_t *total) {
  const bcir_ecn_pads *pads = op->box == NULL ? NULL : op->box->pads;
  uint64_t unused, aside;
  *before = 0;
  if (!space(m, op, needed, at, total)) return 0;
  unused = *total - needed;
  if (pads == NULL) {
    if (unused) complain(m, op->name, "bits of its space are unused, and no VALUE-PADDING says how (X.692 22.8)");
    return 1;
  }
  aside = pads->aside;
  if (unused < aside) {
    complain(m, op->name, "JUSTIFIED sets more bits aside than are unused (X.692 22.8.2.1)");
    aside = unused;
  }
  *before = pads->left ? aside : unused - aside;
  moved(m, *before);
  return pads->unused == NULL || say_number(m, pads->unused, unused, op->name);
}

/* What is in a space beside the bits of its value, their order, and the handle that they show. */
static void put_space(machine *m, const op_t *op, uint64_t at, uint64_t before, uint64_t needed, uint64_t total) {
  const bcir_ecn_box *box = op->box;
  run *r = &m->run;
  uint64_t behind = at + before + needed, end = at + total;
  if (end > MAX_POSITION) {
    m->pos = end;
    fail(m, BCIR_ECN_CAPACITY, op->name, "it ends behind the last place that there can be");
    return;
  }
  if (box != NULL) {
    if (box->pads != NULL) {
      put_repeated(r, at, at + before, &box->pads->before);
      put_repeated(r, behind, end, &box->pads->behind);
    }
    if (box->reversal && at_hand(r, end)) turn_over(r->out, at, total, box->unit, box->reversal);
  }
  m->pos = end;
  exhibits(m, op, at, end);
}

/* --- an encoder: numbers, blanks, truths and checksums ------------------------------------------------------------ */

/* The number whose bits stand there for a value, and how many it has at least with those that JUSTIFIED sets aside. */
static int sent(machine *m, const op_t *op, const value_t *value, int64_t *number, uint64_t *needed) {
  const bcir_ecn_number *n = op->of.number;
  *number = n->number;
  if (!n->tag) {
    if (!hold(m, &n->limits, value, op->name)) return 0;
    *number = value->of.number;
    if (n->chain != NULL) {
      if (!gathered(m, value, op->name) || !chain_apply(m, n->chain, &m->one, op->name)) return 0;
      *number = (int64_t)m->one.item[0];
    }
  }
  if (*number < 0 && !n->is_signed)
    return refuse(m, op->name, "it is negative, and a positive-int is to be made of it");
  *needed = least_bits(*number, n->is_signed) + (op->box->pads == NULL ? 0u : (uint64_t)op->box->pads->aside);
  return 1;
}

/* 23.7.3.7: every bit of the space is the number's but for those that JUSTIFIED sets aside. */
static void write_number(machine *m, const op_t *op, const value_t *value, uint64_t at) {
  const bcir_ecn_number *n = op->of.number;
  const bcir_ecn_pads *pads = op->box->pads;
  uint64_t aside = pads == NULL ? 0u : pads->aside, before = pads != NULL && pads->left ? aside : 0u, needed, total;
  int64_t number;
  if (!sent(m, op, value, &number, &needed) || !space(m, op, needed, at, &total)) return;
  put_number(&m->run, at + before, number, total - aside, n->backwards);
  if (pads != NULL && pads->unused != NULL && !say_number(m, pads->unused, aside, op->name)) return;
  put_space(m, op, at, before, total - aside, total);
}

/* A null (23.8), or a pad whose pattern fills its space (23.12). */
static void write_blank(machine *m, const op_t *op, const value_t *value, uint64_t at) {
  const bcir_ecn_blank *b = op->of.blank;
  uint64_t before = 0, total;
  if (!is_nothing(value) && (b->filled || value->form != BCIR_ECN_NULL)) {
    refuse(m, op->name, "a value is given, and it has none");
    return;
  }
  if (!b->filled) {
    if (!filled(m, op, at, b->pattern.size, &before, &total)) return;
    put_bits(&m->run, at + before, b->pattern.octets, b->pattern.size);
    put_space(m, op, at, before, b->pattern.size, total);
    return;
  }
  if (op->box->fixed) {
    total = op->box->size; /* 23.12.3.2: the first bits of a pattern that is longer */
  } else if (!space(m, op, b->pattern.size, at, &total)) {
    return;
  }
  put_repeated(&m->run, at, at + total, &b->pattern);
  if (op->box->reversal && at_hand(&m->run, at + total))
    turn_over(m->run.out, at, total, op->box->unit, op->box->reversal);
  m->pos = at + total;
  exhibits(m, op, at, m->pos);
}

static void write_truth(machine *m, const op_t *op, const value_t *value, uint64_t at) {
  const bcir_ecn_pattern *mine;
  uint64_t before, total;
  if (is_nothing(value) || value->form != BCIR_ECN_BOOLEAN) {
    refuse(m, op->name, "a boolean is needed");
    return;
  }
  mine = value->of.number ? &op->of.truth->yes : &op->of.truth->no;
  if (!filled(m, op, at, mine->bits.size, &before, &total)) return;
  put_bits(&m->run, at + before, mine->bits.octets, mine->bits.size);
  put_space(m, op, at, before, mine->bits.size, total);
}

static void write_checksum(machine *m, const op_t *op, const value_t *value, uint64_t pos) {
  if (!is_nothing(value)) {
    refuse(m, op->name, "a value is given, and only the encoding gives a checksum");
    return;
  }
  if (!note_sum(m, op, pos)) return;
  m->pos = pos + 8u * (uint64_t)op->of.checksum->octets;
  put_zeros(&m->run, pos, m->pos);
}

/* --- an encoder: strings ------------------------------------------------------------------------------------------ */

static int hold_count(machine *m, const bcir_ecn_list *l, uint64_t count, const char *name) {
  if (count < l->low || (l->most && count > l->high))
    return refuse(m, name, "the number of its elements is outside the bounds of its class");
  if (l->known && count != l->count)
    return refuse(m, name, "the number of its elements is not the one that there always is (X.692 22.7.3.2)");
  return 1;
}

/* The `i`th bit, octet or character of a string. */
static uint64_t item_of(const value_t *value, size_t i) {
  if (value->form == BCIR_ECN_BITS) return bit_of(value->of.octets, i);
  return value->form == BCIR_ECN_OCTETS ? value->of.octets[i] : value->of.text[i];
}

/* The bits of an element, by its number. */
static int code_of(machine *m, const bcir_ecn_string *s, uint64_t item, const char *name, bcir_ecn_code *out) {
  uint32_t low = 0, high = s->codes;
  if (s->code == NULL) {
    if (s->width < 64u && item >> s->width)
      return refuse(m, name, "a character does not fit into its bits (X.692 24.8.16)");
    out->bits = item;
    out->size = s->width;
    return 1;
  }
  while (low < high) {
    uint32_t i = low + (high - low) / 2u;
    if (item < s->code[i].value) {
      high = i;
    } else if (item > s->code[i].value) {
      low = i + 1u;
    } else {
      *out = s->code[i];
      return 1;
    }
  }
  return refuse(m, name, "it has an element that no list has (X.692 24.10.10, 24.11.6, 24.12, 24.13.8)");
}

/* The elements of a string from `pos` on, written or only counted, and where they end. */
static int put_items(machine *m, const op_t *op, const value_t *value, uint64_t pos, int write, uint64_t *end) {
  const bcir_ecn_string *s = op->of.string;
  size_t i;
  if (s->code == NULL && s->list.each == NULL && !s->turned && value->form != BCIR_ECN_TEXT) {
    uint64_t size = value->form == BCIR_ECN_BITS ? value->count : 8u * (uint64_t)value->count;
    if (write) put_bits(&m->run, pos, value->of.octets, size);
    *end = pos + size;
    return 1;
  }
  for (i = 0; i < value->count; i++) {
    uint64_t at = after(s->list.each, pos);
    bcir_ecn_code code;
    if (!code_of(m, s, item_of(value, s->turned ? value->count - 1u - i : i), op->name, &code)) return 0;
    if (write) {
      if (s->list.each != NULL) put_repeated(&m->run, pos, at, &s->list.each->fill);
      put(&m->run, at, code.bits, code.size);
    } else if (at + code.size == pos && s->list.ends == BCIR_ECN_ENDS_BY_SPACE) {
      complain(m, op->name, "the end of its space does not tell elements of no bits");
    }
    pos = at + code.size;
  }
  *end = pos;
  return 1;
}

/* Whether the pattern that ends a repetition stands at `pos` of what is written. */
static int stands_at(const run *r, const bcir_ecn_bits *pattern, uint64_t pos) {
  uint32_t i;
  for (i = 0; i < pattern->size; i++)
    if (bit_of(r->out, pos + i) != bit_of(pattern->octets, i)) return 0;
  return 1;
}

static void no_beginning(machine *m, const op_t *op) {
  complain(m, op->name, "the pattern that ends it stands where an element begins (X.692 22.7.3.12)");
}

/* That a string is one of its class. */
static int hold_string(machine *m, const op_t *op, const value_t *value) {
  const bcir_ecn_string *s = op->of.string;
  size_t i;
  if (is_nothing(value) || value->form != s->form) return refuse(m, op->name, "a value of another kind is needed");
  if (s->form == BCIR_ECN_TEXT)
    for (i = 0; i < value->count; i++)
      if (!is_letter(s->letters, value->of.text[i]))
        return refuse(m, op->name, "it has a character that its class has not");
  return hold_count(m, &s->list, value->count, op->name);
}

static void write_string(machine *m, const op_t *op, const value_t *value, uint64_t at) {
  const bcir_ecn_string *s = op->of.string;
  const bcir_ecn_told *told = op->box->told;
  const node *n = m->run.here == NULL ? NULL : m->run.here->node;
  uint64_t first = at, before, total, end;
  size_t i;
  if (!hold_string(m, op, value)) return;
  if (op->box->unit == 0u && told != NULL && told->by != BCIR_ECN_BY_CONTAINER &&
      !say_number(m, told, value->count, op->name))
    return;
  if (n != NULL && n->shifted_in && n->shifted_in + 1u == m->run.turn) first += n->shift;
  if (!put_items(m, op, value, first, 0, &end)) return;
  if (!filled(m, op, at, end + s->list.pattern.size - first, &before, &total)) return;
  if (!put_items(m, op, value, at + before, 1, &end)) return;
  if (s->list.pattern.size) {
    put_bits(&m->run, end, s->list.pattern.octets, s->list.pattern.size);
    end += s->list.pattern.size;
    if (at_hand(&m->run, end)) {
      uint64_t pos = at + before;
      for (i = 0; i < value->count; i++) {
        bcir_ecn_code code;
        if (stands_at(&m->run, &s->list.pattern, pos)) no_beginning(m, op);
        if (!code_of(m, s, item_of(value, s->turned ? value->count - 1u - i : i), op->name, &code)) return;
        pos = after(s->list.each, pos) + code.size;
      }
    }
  }
  put_space(m, op, at, before, end - at - before, total);
}

/* --- an encoder: what PER writes itself --------------------------------------------------------------------------- */

/* X.691 11.5: a number from 0 to `most`, in the bits that tell such numbers apart. The ALIGNED variant has it in an
 * octet where `most` is 255, in two up to 64K, and beyond that in as few octets as hold it, behind the number of those
 * (11.5.7, and 13.2.6 a for that number, as every rail of BCIR has it wherever 11.5.7.4 is asked for). */
static uint64_t put_ranged(run *r, int aligned, uint64_t pos, uint64_t number, uint64_t most) {
  unsigned size = length_of(most), octets;
  if (!aligned || most < 255u) {
    put(r, pos, number, size);
    return pos + size;
  }
  if (most < 65536u) {
    size = most == 255u ? 8u : 16u;
    pos = put_lined(r, pos);
    put(r, pos, number, size);
    return pos + size;
  }
  octets = (length_of(number) + 7u) / 8u;
  if (octets == 0u) octets = 1u;
  size = length_of((size + 7u) / 8u - 1u);
  put(r, pos, octets - 1u, size);
  pos = put_lined(r, pos + size);
  put(r, pos, number, 8u * octets);
  return pos + 8u * octets;
}

/* X.691 11.9: the length of what has `left` elements, by its bounds where there is a greatest one below 64K, and of how
 * many of them: of the blocks of a fragment, behind which another length follows. */
static uint64_t put_length(run *r, int aligned, uint64_t pos, uint64_t small, uint64_t great, int bounded,
                           uint64_t left, uint64_t *some, uint8_t *more) {
  *some = left;
  *more = 0;
  if (bounded) return put_ranged(r, aligned, pos, left - small, great - small);
  if (aligned) pos = put_lined(r, pos);
  if (left < 128u) {
    put(r, pos, left, 8u);
    return pos + 8u;
  }
  if (left < FRAGMENT) {
    put(r, pos, 0x8000u | left, 16u);
    return pos + 16u;
  }
  left /= FRAGMENT;
  if (left > 4u) left = 4u;
  put(r, pos, 0xC0u | left, 8u);
  *some = left * FRAGMENT;
  *more = 1;
  return pos + 8u;
}

static int is_short(int most, uint64_t great) {
  return most && great < 65536u;
}

/* How many octets a character has in UTF-8. */
static unsigned utf8_size(uint32_t character) {
  return character < 0x80u ? 1u : character < 0x800u ? 2u : character < 0x10000u ? 3u : 4u;
}

static uint8_t utf8_octet(uint32_t character, unsigned size, unsigned i) {
  uint32_t rest;
#ifdef __clang_analyzer__
  /* `put_run`, the one caller, counts the octets of a character from none and begins anew at its size, so `i` is
   * less than `size`. clang --analyze sees a call on its own and cannot know that: the analyzer alone is told. */
  if (i >= size) return 0u;
#endif
  rest = character >> (6u * (size - 1u - i));
  if (i > 0u) return (uint8_t)(0x80u | (rest & 0x3Fu));
  return (uint8_t)(size == 1u ? rest : (0xF00u >> size & 0xFFu) | rest);
}

/* X.691 30.5.4: the bits of a character. */
static int letter_code(machine *m, const bcir_ecn_per *p, uint32_t character, const char *name, uint64_t *out) {
  uint32_t low = 0, high = p->codes;
  *out = character;
  if (!is_letter(p->letters, character))
    return refuse(m, name, "it has a character outside the effective permitted alphabet (X.691 30.5.4)");
  if (p->letter == NULL) return 1;
  while (low < high) {
    uint32_t i = low + (high - low) / 2u;
    if (character < p->letter[i]) {
      high = i;
    } else if (character > p->letter[i]) {
      low = i + 1u;
    } else {
      *out = i;
      return 1;
    }
  }
  return refuse(m, name, "it has a character outside the effective permitted alphabet (X.691 30.5.4)");
}

/* The octets of a whole number, `count` of them, behind their number (X.691 11.7, 11.8). */
static uint64_t put_whole(run *r, uint64_t pos, uint64_t number, unsigned count) {
  put(r, pos, count, 8u);
  put(r, pos + 8u, low_bits(number, 8u * count), 8u * count);
  return pos + 8u + 8u * (uint64_t)count;
}

static uint64_t put_integer(run *r, const bcir_ecn_per *p, int64_t number, uint64_t pos) {
  if (p->least && p->most)
    return put_ranged(r, p->aligned, pos, (uint64_t)number - (uint64_t)p->low, (uint64_t)p->high - (uint64_t)p->low);
  if (p->aligned) pos = put_lined(r, pos);
  if (p->least) {
    uint64_t offset = (uint64_t)number - (uint64_t)p->low;
    unsigned size = (length_of(offset) + 7u) / 8u;
    return put_whole(r, pos, offset, size ? size : 1u);
  }
  return put_whole(r, pos, (uint64_t)number, (least_bits(number, 1) + 7u) / 8u);
}

/* The bits, octets or characters of a string from the `from`th on, `count` of them. Those of UTF-8 are octets. */
static int put_run(machine *m, const bcir_ecn_per *p, const value_t *value, uint64_t from, uint64_t count,
                   uint64_t *pos, size_t *character, unsigned *octet, const char *name) {
  uint64_t i;
  if (p->form == BCIR_ECN_BITS) {
    for (i = 0; i < count; i += 8u) {
      unsigned some = count - i < 8u ? (unsigned)(count - i) : 8u;
      put(&m->run, *pos, bits_at(value->of.octets, from + i, some), some);
      *pos += some;
    }
    return 1;
  }
  for (i = from; i < from + count; i++) {
    uint64_t code;
    unsigned size = 8u;
    if (p->form == BCIR_ECN_OCTETS) {
      code = value->of.octets[(size_t)i];
    } else if (p->octets) {
      uint32_t one = value->of.text[*character];
      code = utf8_octet(one, utf8_size(one), *octet);
      if (++*octet == utf8_size(one)) {
        *octet = 0;
        ++*character;
      }
    } else {
      if (!letter_code(m, p, value->of.text[(size_t)i], name, &code)) return 0;
      size = p->bits;
    }
    put(&m->run, *pos, code, size);
    *pos += size;
  }
  return 1;
}

static void write_per(machine *m, const op_t *op, const value_t *value, uint64_t pos) {
  const bcir_ecn_per *p = op->of.per;
  run *r = &m->run;
  uint64_t count, done = 0, some;
  size_t character = 0;
  unsigned octet = 0;
  uint8_t more = 1;
  if (p->form == BCIR_ECN_NULL && is_nothing(value)) {
    m->pos = pos;
    return;
  }
  if (is_nothing(value) || value->form != p->form) {
    refuse(m, op->name, "a value of another kind is needed");
    return;
  }
  if (p->form == BCIR_ECN_BOOLEAN) put(r, pos++, value->of.number ? 1u : 0u, 1u);
  if (p->form == BCIR_ECN_INTEGER) {
    if (p->numbers) {
      uint32_t i;
      for (i = 0; i < p->numbers && p->number[i] != value->of.number; i++) {}
      if (i == p->numbers) {
        refuse(m, op->name, "it is no value of its enumeration (X.691 14)");
        return;
      }
      pos = put_ranged(r, p->aligned, pos, i, p->numbers - 1u);
    } else {
      if ((p->least && value->of.number < p->low) || (p->least && p->most && value->of.number > p->high)) {
        refuse(m, op->name, "it is outside the bounds of its type (X.691 13)");
        return;
      }
      pos = put_integer(r, p, value->of.number, pos);
    }
  }
  if (p->form == BCIR_ECN_BITS || p->form == BCIR_ECN_OCTETS || p->form == BCIR_ECN_TEXT) {
    count = value->count;
    if (p->octets) {
      size_t i;
      for (count = 0, i = 0; i < value->count; i++) {
        if (!is_letter(p->letters, value->of.text[i])) {
          refuse(m, op->name, "it has a character that its type has not");
          return;
        }
        count += utf8_size(value->of.text[i]);
      }
    } else if (count < p->small || (p->most && count > p->great)) {
      refuse(m, op->name, "its size is outside the bounds of its type (X.691 11.9)");
      return;
    }
    while (more) {
      pos = put_length(r, p->aligned, pos, p->small, p->great, is_short(p->most, p->great), count - done, &some,
                       &more);
      if (some && p->on_octet) pos = put_lined(r, pos);
      if (!put_run(m, p, value, done, some, &pos, &character, &octet, op->name)) return;
      done += some;
    }
  }
  if (p->limits != NULL && !hold(m, p->limits, value, op->name)) return;
  m->pos = pos;
}

/* --- values of one structure for those of another (17.4, 19, 22.1) ------------------------------------------------ */

/* The components of a structure, with what `others` have. */
static value_t *new_parts(machine *m, const value_t *others, uint32_t parts) {
  value_t *made = (value_t *)several(m, parts, sizeof *made);
  uint32_t i;
  if (made == NULL) return NULL;
  for (i = 0; i < parts; i++) {
    made[i] = number_value(BCIR_ECN_NOTHING, 0);
    if (others != NULL) store(&made[i], &others[i]);
    made[i].next = i + 1u < parts ? &made[i + 1u] : NULL;
  }
  return made;
}

static value_t group(uint8_t form, size_t count, const value_t *first) {
  value_t out = number_value(form, 0);
  out.count = count;
  out.of.first = first;
  return out;
}

/* A structure that has `value` for the component `at`. */
static int wrap_part(machine *m, const value_t *others, uint32_t parts, uint32_t at, value_t *value) {
  value_t *made = new_parts(m, others, parts);
  if (made == NULL) return 0;
  store(&made[at], value);
  *value = group(BCIR_ECN_PARTS, parts, made);
  return 1;
}

/* 22.1: the value of the structure in the place of an element, that has this one for it. */
static int around_value(machine *m, const op_t *op, value_t *value) {
  const bcir_ecn_replaced *rp = op->of.replaced;
  uint32_t i = rp->layers;
  if (is_nothing(value)) {
    value_t *made;
    if (rp->whole && rp->absent == NEVER)
      return refuse(m, op->name,
                    "it is absent, and the structure in its place always has it (X.692 22.1.3.3, 22.1.3.4)");
    if (i == 0u) return 1;
    i = rp->whole ? rp->absent : i - 1u;
    made = new_parts(m, rp->layer[i].others, rp->layer[i].parts);
    if (made == NULL) return 0;
    *value = group(BCIR_ECN_PARTS, rp->layer[i].parts, made);
  }
  while (i > 0u) {
    i--;
    if (!wrap_part(m, rp->layer[i].others, rp->layer[i].parts, rp->layer[i].at, value)) return 0;
  }
  return 1;
}

/* That a value which was read has nothing where nobody gives a value, and no encoder writes one (19.3.13, 22.1.2.6). */
static int no_strays(machine *m, const value_t *value, const uint32_t *stray, uint32_t strays, const char *name) {
  uint32_t i;
  for (i = 0; i < strays; i++)
    if (!is_nothing(bcir_ecn_part(value, stray[i])))
      return refuse(m, name, "a field is there, and nothing gives it a value (X.692 19.3.13, 22.1.2.6)");
  return 1;
}

/* And the element in it. */
static int inner_value(machine *m, const op_t *op, value_t *value) {
  const bcir_ecn_replaced *rp = op->of.replaced;
  uint32_t i;
  for (i = 0; i < rp->layers && !is_nothing(value); i++) {
    const value_t *one;
    if (!no_strays(m, value, rp->layer[i].stray, rp->layer[i].strays, op->name)) return 0;
    one = bcir_ecn_part(value, rp->layer[i].at);
    *value = one == NULL ? number_value(BCIR_ECN_NOTHING, 0) : *one;
  }
  if (is_nothing(value) && op->carries)
    return refuse(m, op->name, "the structure in its place has no value for it (X.692 22.1.4)");
  return 1;
}

/* The part of an order in which the value of a rank stands. */
static uint32_t part_of(const bcir_ecn_order *o, uint64_t rank) {
  uint32_t low = 0, high = o->parts;
  while (high - low > 1u) {
    uint32_t i = low + (high - low) / 2u;
    if (rank < o->start[i]) {
      high = i;
    } else {
      low = i;
    }
  }
  return low;
}

/* 19.5: the place of a value in an order: 1, or 0 where it has none. */
static int rank_of(machine *m, const bcir_ecn_order *o, const value_t *value, uint64_t *rank, const char *name) {
  static const value_t null = {BCIR_ECN_NULL, 0, 0, {0}, NULL};
  uint32_t i;
  *rank = 0;
  for (;;) {
    if (is_nothing(value)) value = &null; /* a null needs no value */
    if (o->how == BCIR_ECN_O_SINGLE) {
      if (value->form != BCIR_ECN_PARTS || value->count != 1u) return 0;
      value = value->of.first;
      o = o->order[0];
    } else if (o->how == BCIR_ECN_O_CHOSEN) {
      if (value->form != BCIR_ECN_CHOSEN || value->count >= o->parts) return 0;
      *rank += o->start[value->count];
      o = o->order[value->count];
      value = value->of.first;
    } else if (o->how == BCIR_ECN_O_ROW) {
      for (i = 0; i < o->parts; i++) {
        int same = same_value(m, value, &o->value[i]);
        if (same < 0) return fail(m, BCIR_ECN_SCRATCH, name, "the scratch memory is too small");
        if (same) break;
      }
      *rank += i;
      return i < o->parts;
    } else {
      uint64_t offset;
      if (value->form != BCIR_ECN_INTEGER) return 0;
      for (i = 0; i < o->parts && value->of.number > o->range[i].high; i++) {}
      if (i == o->parts || value->of.number < o->range[i].low) return 0;
      offset = (uint64_t)value->of.number - (uint64_t)o->range[i].low;
      if (offset > ~(uint64_t)0 - *rank - o->start[i]) return out_of_range(m, name);
      *rank += o->start[i] + offset;
      return 1;
    }
  }
}

/* The value of a rank. */
static int ranked(machine *m, const bcir_ecn_order *o, uint64_t rank, value_t *out, const char *name) {
  value_t *cell = out;
  for (;;) {
    uint32_t i = 0;
    value_t *inner;
    if (o->how == BCIR_ECN_O_ROW) {
      store(cell, &o->value[(size_t)rank]);
      return 1;
    }
    if (o->how != BCIR_ECN_O_SINGLE) {
      i = part_of(o, rank);
      rank -= o->start[i];
    }
    if (o->how == BCIR_ECN_O_NUMBERS) {
      if (rank > (uint64_t)INT64_MAX - (uint64_t)o->range[i].low) return out_of_range(m, name);
      cell->form = BCIR_ECN_INTEGER;
      cell->of.number = (int64_t)((uint64_t)o->range[i].low + rank);
      return 1;
    }
    inner = (value_t *)several(m, 1u, sizeof *inner);
    if (inner == NULL) return 0;
    *inner = number_value(BCIR_ECN_NOTHING, 0);
    cell->form = o->how == BCIR_ECN_O_SINGLE ? BCIR_ECN_PARTS : BCIR_ECN_CHOSEN;
    cell->count = o->how == BCIR_ECN_O_SINGLE ? 1u : i;
    cell->of.first = inner;
    cell = inner;
    o = o->order[i];
  }
}

static int reordered(machine *m, const bcir_ecn_order *from, const bcir_ecn_order *to, value_t *value,
                     const char *name) {
  uint64_t rank;
  if (!rank_of(m, from, value, &rank, name))
    return m->status == BCIR_ECN_OK ? refuse(m, name, "it is no value of the order (X.692 19.5.6)") : 0;
  if (!to->endless && rank >= to->count)
    return refuse(m, name, "the other order has no value in its place (X.692 19.5.11, 19.5.12)");
  *value = number_value(BCIR_ECN_NOTHING, 0);
  return ranked(m, to, rank, value, name);
}

/* 19.6: the field that a number goes to, `parts` where there is none. */
static uint32_t field_of(const bcir_ecn_mapping *p, int64_t number) {
  uint32_t i;
  for (i = 0; i < p->count; i++)
    if (p->share[i].low <= number && number <= p->share[i].high) return p->share[i].part;
  return p->rest;
}

static int is_field(const bcir_ecn_mapping *p, size_t part) {
  uint32_t i;
  if (p->rest < p->parts && part == p->rest) return 1;
  for (i = 0; i < p->count; i++)
    if (part == p->share[i].part) return 1;
  return 0;
}

typedef struct within within;
struct within { /* a structure or a list, whose parts are held to their limits */
  within *below;
  const bcir_ecn_held *held;
  const value_t *value; /* the next part, */
  size_t at, left;      /* the number that it has, and how many are left with it */
  uint32_t i;
  uint8_t each;
};

/* 17.4.7, 19.3.13: that a value of the source's class has what the source has in every place. */
static int hold_within(machine *m, const bcir_ecn_held *held, const value_t *value, const char *name) {
  size_t high = m->high;
  within *top = NULL;
  int fine = 1;
  while (fine && held != NULL) {
    if (held->limits != NULL && !hold(m, held->limits, value, name)) {
      fine = 0;
    } else if (held->parts) {
      within *in = NULL;
      if (is_nothing(value) || value->form < BCIR_ECN_LIST) {
        refuse(m, name, "a value of another kind is needed");
      } else {
        in = (within *)passing(m, sizeof *in);
      }
      fine = in != NULL;
      if (fine) {
        in->below = top;
        in->held = held;
        in->value = value->of.first;
        in->at = value->form == BCIR_ECN_CHOSEN ? value->count : 0u;
        in->left = value->form == BCIR_ECN_CHOSEN ? 1u : value->count;
        in->i = 0;
        in->each = value->form == BCIR_ECN_LIST;
        top = in;
      }
    }
    held = NULL;
    while (fine && held == NULL && top != NULL) {
      const bcir_ecn_held *of = top->held;
      if (top->left == 0u || top->value == NULL) {
        top = top->below;
        continue;
      }
      value = top->value;
      while (!top->each && top->i < of->parts && of->part[top->i].at < top->at) top->i++;
      if (!is_nothing(value) && top->i < of->parts && (top->each || of->part[top->i].at == top->at))
        held = &of->part[top->i];
      top->value = value->next;
      top->at++;
      top->left--;
    }
  }
  m->high = high;
  return fine;
}

/* 19.3: the values of the source's components in those of the target, beside what the others have; those of each
 * element of a list in a structure of their own. */
static int to_fields(machine *m, const bcir_ecn_mapping *p, value_t *value, const char *name) {
  const value_t *from;
  value_t *made;
  size_t i;
  if (value->form != (p->each ? BCIR_ECN_LIST : BCIR_ECN_PARTS) || (!p->each && value->count != p->given))
    return refuse(m, name, "a value of another kind is needed");
  if (p->held != NULL && !hold_within(m, p->held, value, name)) return 0;
  from = value->of.first;
  if (!p->each) {
    made = new_parts(m, p->others, p->parts);
    if (made == NULL) return 0;
    for (i = 0; i < p->given && from != NULL; i++, from = from->next) store(&made[p->at[i]], from);
    *value = group(BCIR_ECN_PARTS, p->parts, made);
    return 1;
  }
  made = (value_t *)several(m, value->count, sizeof *made);
  if (made == NULL) return 0;
  for (i = 0; i < value->count && from != NULL; i++, from = from->next) {
    store(&made[i], from);
    if (!wrap_part(m, p->others, p->parts, p->at[0], &made[i])) return 0;
    made[i].next = i + 1u < value->count ? &made[i + 1u] : NULL;
  }
  *value = group(BCIR_ECN_LIST, value->count, made);
  return 1;
}

static int from_fields(machine *m, const bcir_ecn_mapping *p, value_t *value, const char *name) {
  value_t *made;
  const value_t *one = value->of.first;
  size_t i, count = p->each ? value->count : p->given;
  if (!p->each && !no_strays(m, value, p->stray, p->strays, name)) return 0;
  made = (value_t *)several(m, count, sizeof *made);
  if (made == NULL) return 0;
  for (i = 0; i < count; i++) {
    const value_t *from = bcir_ecn_part(p->each ? one : value, p->at[p->each ? 0u : i]);
    if (p->each) {
      if (!no_strays(m, one, p->stray, p->strays, name)) return 0;
      one = one->next;
    }
    made[i] = from == NULL ? number_value(BCIR_ECN_NOTHING, 0) : *from;
    made[i].next = i + 1u < count ? &made[i + 1u] : NULL;
  }
  i = value->mark & IN_ORDER;
  *value = group(p->each ? BCIR_ECN_LIST : BCIR_ECN_PARTS, count, made);
  value->mark = (uint8_t)i;
  return p->held == NULL || hold_within(m, p->held, value, name);
}

/* 19.7: a number for some bits. */
static int to_bits(machine *m, const bcir_ecn_mapping *p, value_t *value, const char *name) {
  uint32_t i;
  for (i = 0; i < p->count; i++)
    if (p->row[i].low <= value->of.number && value->of.number <= p->row[i].high) {
      m->one.size = p->row[i].size;
      m->one.item[0] = p->row[i].start + ((uint64_t)value->of.number - (uint64_t)p->row[i].low);
      return scattered(m, BCIR_ECN_BITS, value);
    }
  return refuse(m, name, "it is mapped to no bitstring (X.692 19.7.9)");
}

static int from_bits(machine *m, const bcir_ecn_mapping *p, value_t *value, const char *name) {
  uint64_t bits;
  uint32_t i;
  if (value->form == BCIR_ECN_BITS && value->count <= 64u) {
    bits = bits_at(value->of.octets, 0u, (unsigned)value->count);
    for (i = 0; i < p->count; i++) {
      const bcir_ecn_row *row = &p->row[i];
      if (row->size == value->count && bits >= row->start &&
          bits - row->start <= (uint64_t)row->high - (uint64_t)row->low) {
        *value = number_value(BCIR_ECN_INTEGER, (int64_t)((uint64_t)row->low + (bits - row->start)));
        return 1;
      }
    }
  }
  return refuse(m, name, "no integer is mapped to its bits (X.692 19.7.9)");
}

/* 19.2: the value that the text has for another one. */
static int listed(machine *m, const value_t *from, const value_t *to, uint32_t count, value_t *value,
                  const char *name) {
  uint32_t i;
  for (i = 0; i < count; i++) {
    int same = same_value(m, value, &from[i]);
    if (same < 0) return fail(m, BCIR_ECN_SCRATCH, name, "the scratch memory is too small");
    if (same) {
      store(value, &to[i]);
      return 1;
    }
  }
  return refuse(m, name, "it is mapped to nothing (X.692 19.2.6)");
}

/* What a mapping has for a value, in the place of that. */
static int mapped_there(machine *m, const op_t *op, value_t *value) {
  const bcir_ecn_mapping *p = op->of.mapping;
  uint32_t i;
  if (is_nothing(value) && p->empty != NULL) store(value, p->empty);
  if (p->how != BCIR_ECN_M_FIELDS && p->how != BCIR_ECN_M_ORDERED && !hold(m, &p->limits, value, op->name)) return 0;
  switch (p->how) {
  case BCIR_ECN_M_FIELDS:
    return to_fields(m, p, value, op->name);
  case BCIR_ECN_M_VALUES:
    return listed(m, p->from, p->into, p->count, value, op->name);
  case BCIR_ECN_M_TRANSFORMS:
    return gathered(m, value, op->name) && chain_apply(m, p->chain, &m->one, op->name) && scattered(m, p->to, value);
  case BCIR_ECN_M_ORDERED:
    return reordered(m, p->source, p->target, value, op->name);
  case BCIR_ECN_M_SAME:
    for (i = p->count; i > 0u; i--) {
      value_t *inner = (value_t *)several(m, 1u, sizeof *inner);
      if (inner == NULL) return 0;
      *inner = number_value(BCIR_ECN_NOTHING, 0);
      store(inner, value);
      *value = p->link[i - 1u].chosen ? group(BCIR_ECN_CHOSEN, 0u, inner) : group(BCIR_ECN_PARTS, 1u, inner);
    }
    return 1;
  case BCIR_ECN_M_DISTRIBUTION:
    i = field_of(p, value->of.number);
    if (i >= p->parts) return refuse(m, op->name, "it is mapped to no field (X.692 19.6.9)");
    if (p->chosen) {
      value_t *inner = (value_t *)several(m, 1u, sizeof *inner);
      if (inner == NULL) return 0;
      *inner = *value;
      inner->next = NULL;
      *value = group(BCIR_ECN_CHOSEN, i, inner);
      return 1;
    }
    return wrap_part(m, NULL, p->parts, i, value);
  default:
    return to_bits(m, p, value, op->name);
  }
}

/* And the value that it has another one for. */
static int mapped_back(machine *m, const op_t *op, value_t *value) {
  const bcir_ecn_mapping *p = op->of.mapping;
  const value_t *one;
  uint32_t i, field;
  switch (p->how) {
  case BCIR_ECN_M_FIELDS:
    return from_fields(m, p, value, op->name);
  case BCIR_ECN_M_ORDERED:
    return reordered(m, p->target, p->source, value, op->name);
  case BCIR_ECN_M_VALUES:
    if (!listed(m, p->into, p->from, p->count, value, op->name)) return 0;
    break;
  case BCIR_ECN_M_TRANSFORMS:
    if (!gathered(m, value, op->name) || !chain_back(m, p->chain, &m->one, op->name)) return 0;
    if (p->limits.form == BCIR_ECN_OCTETS && m->one.count > 0u && m->one.size != 8u)
      return refuse(m, op->name, "what its elements stand for are no octets (X.692 24.16)");
    if (!scattered(m, p->limits.form, value)) return 0;
    break;
  case BCIR_ECN_M_SAME:
    for (i = 0; i < p->count; i++) *value = *value->of.first;
    break;
  case BCIR_ECN_M_DISTRIBUTION:
    field = p->parts;
    if (p->chosen) {
      field = is_field(p, value->count) ? (uint32_t)value->count : p->parts;
      one = value->of.first;
    } else {
      const value_t *at = value->of.first;
      uint32_t there = 0;
      one = NULL;
      for (i = 0; at != NULL; i++, at = at->next)
        if (!is_nothing(at) && is_field(p, i)) {
          there++;
          field = i;
          one = at;
        }
      if (there != 1u) field = p->parts;
    }
    if (field == p->parts || is_nothing(one))
      return refuse(m, op->name, "not one field is there that values are mapped to (X.692 19.6.13)");
    if (field_of(p, one->of.number) != field)
      return refuse(m, op->name, "a number stands in a field that it is not mapped to (X.692 19.6.11)");
    *value = *one;
    break;
  default:
    if (!from_bits(m, p, value, op->name)) return 0;
    break;
  }
  return hold(m, &p->limits, value, op->name);
}

/* --- an encoder: the values that a field can have ----------------------------------------------------------------- */

typedef struct inside inside;
struct inside { /* a structure in the place of a field, whose parts are gone through */
  inside *below;
  const bcir_ecn_member *member; /* the next one, */
  const value_t *value;          /* its value, */
  uint32_t left;                 /* and how many are left with it */
};

/* The same of what PER writes itself, which nobody gets to see. */
static int takes_per(machine *m, const op_t *op, const value_t *value) {
  uint8_t *out = m->run.out;
  uint64_t pos = m->pos;
  m->run.out = NULL;
  write_per(m, op, value, 0u);
  m->run.out = out;
  m->pos = pos;
  return m->status == BCIR_ECN_OK;
}

/* Whether a field has an encoding for a value that something tells it, as far as the value alone says so: 1, or 0 with
 * what is wrong with it. */
static int takes(machine *m, const op_t *op, const value_t *value) {
  size_t high = m->high;
  inside *top = NULL;
  int fine = 1;
  while (op != NULL) {
    const op_t *next = NULL;
    inside *in;
    value_t *made;
    int64_t number;
    uint64_t needed;
    switch (op->kind) {
    case BCIR_ECN_OP_NUMBER:
      fine = sent(m, op, value, &number, &needed);
      if (fine && op->box->fixed && needed > op->box->size)
        fine = refuse(m, op->name, "it does not fit into its space (X.692 22.4.3.2)");
      break;
    case BCIR_ECN_OP_STRING:
      fine = hold_string(m, op, value);
      break;
    case BCIR_ECN_OP_PER:
      fine = takes_per(m, op, value);
      break;
    case BCIR_ECN_OP_PARTS:
      if (is_nothing(value) || value->form != BCIR_ECN_PARTS) break;
      in = (inside *)passing(m, sizeof *in);
      fine = in != NULL;
      if (!fine) break;
      in->below = top;
      in->member = op->of.parts->member;
      in->value = value->of.first;
      in->left = op->of.parts->members;
      top = in;
      break;
    case BCIR_ECN_OP_TAGGED:
    case BCIR_ECN_OP_HELD:
    case BCIR_ECN_OP_BOTH:
      next = op->op;
      break;
    case BCIR_ECN_OP_REPLACED:
    case BCIR_ECN_OP_MAPPED:
      made = (value_t *)passing(m, sizeof *made);
      fine = made != NULL;
      if (!fine) break;
      *made = number_value(BCIR_ECN_NOTHING, 0);
      if (value != NULL) store(made, value);
      fine = op->kind == BCIR_ECN_OP_MAPPED ? mapped_there(m, op, made) : around_value(m, op, made);
      value = made;
      next = op->op;
      break;
    default: /* nothing is said of others before they have their bits */
      break;
    }
    if (!fine) break;
    while (next == NULL && top != NULL) {
      if (top->left == 0u || top->value == NULL) {
        top = top->below;
        continue;
      }
      if (!is_nothing(top->value)) {
        next = top->member->op;
        value = top->value;
      }
      top->member++;
      top->value = top->value->next;
      top->left--;
    }
    op = next;
  }
  m->high = high;
  return fine;
}

/* --- an encoder: what is made of elements ------------------------------------------------------------------------- */

/* Whether a reader knows where the value in a space ends before it has read that. */
static int is_bounded(const bcir_ecn_box *box) {
  if (box != NULL && box->sure) return 1;
  if (box == NULL || (!box->fixed && box->told == NULL)) return 0;
  return box->pads == NULL || box->pads->unused != NULL;
}

/* A constructor's space begins at `at`, and its value behind what stood before it the time before. */
static int begin_put(machine *m, frame *f) {
  spot *here = m->run.here;
  f->first = f->at;
  if (here != NULL) {
    const node *n = here->node;
    here->bounded = (uint8_t)is_bounded(f->op->box);
    if (n->shifted_in && n->shifted_in + 1u == m->run.turn) f->first += n->shift;
  }
  return enter_within(m, f, f->way);
}

static void finish_put(machine *m, frame *f) {
  uint64_t needed = m->pos - f->first, before, total;
  leave_within(m, f);
  if (!ended(m, m->run.here, f->op->name, m->pos)) return;
  if (!filled(m, f->op, f->at, needed, &before, &total)) return;
  put_space(m, f->op, f->at, before, needed, total);
  pop(m);
}

/* An element that is to be written at `at`; the caller says by which way it is asked for. */
static frame *to_write(machine *m, const op_t *op, const value_t *value, uint64_t at) {
  frame *f = push(m, W_ELEMENT, op);
  if (f == NULL) return NULL;
  f->value = value;
  f->pos = at;
  f->way = NULL;
  f->here = m->run.here;
  f->link = m->run.link;
  return f;
}

/* Which components the bitmap of PER has a bit for, and whether they are there (X.691 19.2, 19.5). */
static int put_bitmap(machine *m, frame *f) {
  const bcir_ecn_parts *p = f->op->of.parts;
  uint32_t i;
  f->there = (uint8_t *)passing(m, p->members);
  if (f->there == NULL) return 0;
  for (i = 0; i < p->members; i++) {
    const bcir_ecn_member *one = &p->member[p->order == NULL ? i : p->order[i]];
    const value_t *value = f->given[one - p->member];
    int there = 1;
    if (one->mapped) {
      there = !is_nothing(value);
      if (there && !one->eager && one->otherwise != NULL) {
        there = same_value(m, value, one->otherwise);
        if (there < 0) return fail(m, BCIR_ECN_SCRATCH, NULL, "the scratch memory is too small");
        there = !there;
      }
      put(&m->run, m->pos, there ? 1u : 0u, 1u);
      m->pos++;
    }
    f->there[one - p->member] = (uint8_t)there;
  }
  return 1;
}

/* 23.11.3: an optional component from `pos` on: 1 where it is there, and is to be written at `*start`, 0 where it is
 * not, and -1 where this cannot go on. */
static int put_optional(machine *m, const bcir_ecn_parts *p, const bcir_ecn_member *one, const value_t **value,
                        uint64_t pos, uint64_t *start) {
  const bcir_ecn_presence *how = one->optional;
  uint64_t at = pos;
  int there;
  if (is_nothing(*value) && one->otherwise != NULL && how->by.by == BCIR_ECN_BY_FIELD_USED) {
    scalar got;
    int found = asked(m, &how->by, how->name, &got);
    if (found < 0) return -1;
    if (found && got.number) *value = one->otherwise; /* the field that tells it says that it stands there */
  }
  there = !is_nothing(*value);
  if (there) {
    at = after(p->each, pos);
    if (p->each != NULL) put_repeated(&m->run, pos, at, &p->each->fill);
    if (!put_start(m, how->align, how->start, at, how->name, start)) return -1;
  } else {
    *start = pos;
    if (how->align != NULL && !how->align->any) {
      *start += lead(pos, how->align->unit);
      put_repeated(&m->run, pos, *start, &how->align->fill);
    }
    if (!put_gone(m, one)) return -1;
  }
  if (how->by.by == BCIR_ECN_BY_FIELD_SET || how->by.by == BCIR_ECN_BY_FIELD_USED) {
    if (!say_truth(m, &how->by, there, how->name)) return -1;
  } else if (!there && how->by.by == BCIR_ECN_BY_CONTAINER) {
    if (!close_by(m, &how->by, how->name, *start)) return -1;
  } else if (!there && how->by.by == BCIR_ECN_BY_HANDLE) {
    m->run.doubt = 1;
  }
  return there;
}

/* 23.5, X.691 19 and 21: the components, one behind the other. */
static void write_parts(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_parts *p = op->of.parts;
  uint32_t i;
  if (f->stage == 0u) {
    const value_t *value = f->value, *at = NULL;
    if (!is_nothing(value) && (value->form != BCIR_ECN_PARTS || value->count != p->members)) {
      refuse(m, op->name, "a value of another kind is needed");
      return;
    }
    if (!begin_put(m, f)) return;
    f->given = (const value_t **)passing(m, p->members * sizeof *f->given);
    if (f->given == NULL) return;
    if (!is_nothing(value)) at = value->of.first;
    for (i = 0; i < p->members; i++) {
      f->given[i] = at;
      if (at != NULL) at = at->next;
    }
    f->index = 0;
    m->pos = f->first;
    if (p->bitmap && !put_bitmap(m, f)) return;
  } else if (f->member->optional != NULL && f->member->optional->by.by == BCIR_ECN_BY_CONTAINER) {
    if (container(m, &f->member->optional->by, f->member->optional->name) == NULL) return;
    if (m->pos == f->pos) complain(m, f->member->op->name, "no bits do not tell that it is there (X.692 22.5.2.11)");
  }
  f->stage = 1;
  while (f->index < (uint64_t)p->heads + p->members) {
    const bcir_ecn_member *one;
    const bcir_ecn_head *head = NULL;
    const value_t *value = NULL;
    uint64_t start;
    frame *made;
    if (f->index < p->heads) {
      head = &p->head[f->index];
      one = &head->member;
      i = NO_PART;
    } else {
      i = (uint32_t)(f->index - p->heads);
      if (p->order != NULL) i = p->order[i];
      one = &p->member[i];
      value = f->given[i];
    }
    f->index++;
    if (p->bitmap && !f->there[i]) {
      if (!put_gone(m, one)) return;
      continue;
    }
    if (!is_nothing(value) && (one->optional != NULL || one->whole) && one->otherwise != NULL) {
      int same = same_value(m, value, one->otherwise);
      if (same < 0) {
        fail(m, BCIR_ECN_SCRATCH, one->op->name, "the scratch memory is too small");
        return;
      }
      if (same) value = NULL;
    }
    if (one->optional != NULL) {
      int there = put_optional(m, p, one, &value, m->pos, &start);
      if (there < 0) return;
      if (!there) {
        m->pos = start;
        continue;
      }
    } else {
      if (is_nothing(value) && one->given && !one->whole) {
        refuse(m, one->op->name, "it is missing");
        return;
      }
      start = after(p->each, m->pos);
      if (p->each != NULL) put_repeated(&m->run, m->pos, start, &p->each->fill);
    }
    f->member = one;
    f->pos = start;
    made = to_write(m, one->op, value, start);
    if (made == NULL) return;
    if (head == NULL) {
      further(m, f->way, i, &made->way);
    } else {
      made->way = (way *)passing(m, sizeof *made->way);
      if (made->way == NULL) return;
      made->way->next = NULL;
      made->way->there = m->run.env[head->key - 1u];
      made->way->want = head->want;
    }
    return;
  }
  finish_put(m, f);
}

/* 23.1, X.691 23: the number of the alternative, and the value of that. */
static void write_chosen(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_chosen *c = op->of.chosen;
  if (f->stage == 0u) {
    const value_t *value = f->value;
    frame *made;
    uint32_t i;
    if (is_nothing(value) || value->form != BCIR_ECN_CHOSEN || value->count >= c->parts.members) {
      refuse(m, op->name, "an alternative is needed");
      return;
    }
    i = (uint32_t)value->count;
    m->pos = f->at;
    if (c->by.by == 0u) {
      m->pos = put_ranged(&m->run, c->aligned, m->pos, c->parts.member[i].number, c->parts.members - 1u);
    } else if (c->by.by == BCIR_ECN_BY_HANDLE) {
      m->run.doubt |= c->led;
    } else if (!say_number(m, &c->by, c->parts.member[i].number, op->name)) {
      return;
    }
    if (!enter_within(m, f, f->way)) return;
    f->stage = 1;
    made = to_write(m, c->parts.member[i].op, value->of.first, m->pos);
    if (made != NULL) further(m, f->way, i, &made->way);
    return;
  }
  leave_within(m, f);
  exhibits(m, op, f->at, m->pos);
  pop(m);
}

/* Whether an element by itself stands behind another one in the order of X.691 22.1: as octets, the shorter one with
 * zeros behind it, so that the shorter of two that begin alike is not behind the other. */
static int is_behind(const alone *one, const alone *other) {
  uint64_t i, mine = units_of(one->bits, 8u), its = units_of(other->bits, 8u), both = mine < its ? mine : its;
  for (i = 0; i < both; i++)
    if (one->octets[(size_t)i] != other->octets[(size_t)i]) return one->octets[(size_t)i] > other->octets[(size_t)i];
  return mine > its;
}

/* The elements in that order. Nothing calls itself: the greatest is taken from a heap, again and again. */
static void sort_alone(alone *of, uint64_t count) {
  uint64_t first = count / 2u, last = count, at, next;
  alone held;
  while (last > 1u) {
    if (first > 0u) {
      held = of[(size_t)--first];
    } else {
      held = of[(size_t)--last];
      of[(size_t)last] = of[0];
    }
    for (at = first; (next = 2u * at + 1u) < last; at = next) {
      if (next + 1u < last && is_behind(&of[(size_t)(next + 1u)], &of[(size_t)next])) next++;
      if (!is_behind(&of[(size_t)next], &held)) break;
      of[(size_t)at] = of[(size_t)next];
    }
    of[(size_t)at] = held;
  }
}

/* An element that was encoded by itself, where it stands: what PER aligned in it is aligned here. */
static void put_alone(machine *m, const alone *one) {
  run *r = &m->run;
  uint64_t lined = one->loose + lead(one->loose, 8u);
  put_bits(r, m->pos, one->octets, one->loose);
  m->pos += one->loose;
  if (lined < one->bits) {
    m->pos = put_lined(r, m->pos);
    put_bits(r, m->pos, one->octets + (size_t)(lined / 8u), one->bits - lined);
    m->pos += one->bits - lined;
  }
}

static frame *to_write_whole(machine *m, const bcir_ecn_whole *whole, const value_t *value, uint8_t *out,
                             uint64_t room);

/* X.691 22.1: the elements in the order of their encodings. Each is encoded by itself, once for all times over the
 * value, as what a string contains is; then they are put in order, and stand here one behind another. */
static void write_sorted(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_list *l = op->of.list;
  node *n = m->run.here == NULL ? NULL : m->run.here->node;
  if (n == NULL) {
    fail(m, BCIR_ECN_ARG, op->name, "the tables keep nothing of a list that is in the order of its elements");
    return;
  }
  if (!n->is_made) {
    if (f->stage == 1u) {
      if (f->count > (uint64_t)((m->high - m->low) / sizeof *f->sorted.alone)) {
        fail(m, BCIR_ECN_SCRATCH, NULL, "the scratch memory is too small");
        return;
      }
      f->sorted.alone = (alone *)lasting(m, (size_t)f->count * sizeof *f->sorted.alone);
      if (f->sorted.alone == NULL) return;
      f->stage = 2;
    } else {
      alone *one = &f->sorted.alone[(size_t)f->index++];
      one->octets = m->made;
      one->bits = m->made_bits;
      one->loose = m->made_loose;
      f->item = f->item->next;
    }
    if (f->index < f->count) {
      if (f->item == NULL) {
        refuse(m, op->name, "it has fewer elements than it says");
        return;
      }
      to_write_whole(m, l->alone, f->item, NULL, 0u);
      return;
    }
    sort_alone(f->sorted.alone, f->count);
    n->sorted = f->sorted.alone;
    n->is_made = 1;
    f->index = 0;
  }
  m->pos = f->first;
  for (;;) {
    while (f->left == 0u && f->more)
      m->pos = put_length(&m->run, l->aligned, m->pos, l->low, l->high, is_short(l->most, l->high),
                          f->count - f->index, &f->left, &f->more);
    if (f->left == 0u) break;
    put_alone(m, &n->sorted[(size_t)f->index++]);
    f->left--;
  }
  finish_put(m, f);
}

/* 23.14, X.691 20: the elements, one behind the other, by PER behind their number. */
static void write_list(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_list *l = op->of.list;
  const bcir_ecn_told *told = op->box == NULL ? NULL : op->box->told;
  frame *made;
  if (l->sorted && f->stage != 0u) {
    write_sorted(m, f);
    return;
  }
  if (f->stage == 0u) {
    const value_t *value = f->value;
    if (is_nothing(value) || value->form != BCIR_ECN_LIST) {
      refuse(m, op->name, "a list is needed");
      return;
    }
    f->count = value->count;
    if (!begin_put(m, f) || !hold_count(m, l, f->count, op->name)) return;
    if (told != NULL && op->box->unit == 0u && told->by != BCIR_ECN_BY_CONTAINER &&
        !say_number(m, told, f->count, op->name))
      return;
    if (l->flag != NULL && f->count == 0u) {
      refuse(m, op->name, "there is no element with a flag that ends it (X.692 21.7.7)");
      return;
    }
    if (l->ends == BCIR_ECN_ENDS_BY_HANDLE) m->run.doubt = 1;
    if (l->pattern.size) {
      f->starts = (uint64_t *)several(m, f->count, sizeof *f->starts);
      if (f->starts == NULL) return;
    }
    f->item = value->of.first;
    f->index = 0;
    f->more = l->ends == BCIR_ECN_ENDS_BY_PER;
    f->left = f->more ? 0u : f->count;
    f->stage = 1;
    m->pos = f->first;
    if (l->sorted) {
      write_sorted(m, f);
      return;
    }
  } else {
    if (l->flag != NULL && !say_truth(m, l->flag, f->index < f->count, op->name)) return;
    if (l->ends == BCIR_ECN_ENDS_BY_SPACE && m->pos == f->pos)
      complain(m, op->name, "the end of its space does not tell elements of no bits");
  }
  while (f->left == 0u && f->more)
    m->pos = put_length(&m->run, l->aligned, m->pos, l->low, l->high, is_short(l->most, l->high),
                        f->count - f->index, &f->left, &f->more);
  if (f->left > 0u) {
    uint64_t at = after(l->each, m->pos);
    if (f->item == NULL) {
      refuse(m, op->name, "it has fewer elements than it says");
      return;
    }
    if (l->each != NULL) put_repeated(&m->run, m->pos, at, &l->each->fill);
    if (l->pattern.size) f->starts[f->index] = m->pos;
    forget(f->way, 0u);
    f->pos = m->pos;
    f->index++;
    f->left--;
    made = to_write(m, op->op, f->item, at);
    if (made == NULL) return;
    f->item = f->item->next;
    further(m, f->way, 0u, &made->way);
    return;
  }
  if (l->pattern.size) {
    put_bits(&m->run, m->pos, l->pattern.octets, l->pattern.size);
    m->pos += l->pattern.size;
    if (at_hand(&m->run, m->pos))
      for (f->index = 0; f->index < f->count; f->index++)
        if (stands_at(&m->run, &l->pattern, f->starts[f->index])) no_beginning(m, op);
  }
  finish_put(m, f);
}

/* --- an encoder: elements, and one operation around another ------------------------------------------------------- */

/* The value by an operation, for the element at work, which begins where the last operation for it does. What is made
 * of elements, and what comes behind something else, is left to frames. */
static void write_op(machine *m, const op_t *op, const value_t *value, uint64_t pos, way *of) {
  for (;;) {
    spot *here = m->run.here;
    uint64_t at = pos;
    value_t *made;
    frame *f;
    if (op->place != NULL && !put_start(m, op->place->align, op->place->start, pos, op->name, &at)) return;
    m->begun = at;
    if (here != NULL) here->start = at;
    switch (op->kind) {
    case BCIR_ECN_OP_NUMBER:
      write_number(m, op, value, at);
      return;
    case BCIR_ECN_OP_BLANK:
      write_blank(m, op, value, at);
      return;
    case BCIR_ECN_OP_TRUTH:
      write_truth(m, op, value, at);
      return;
    case BCIR_ECN_OP_CHECKSUM:
      write_checksum(m, op, value, at);
      return;
    case BCIR_ECN_OP_STRING:
      write_string(m, op, value, at);
      return;
    case BCIR_ECN_OP_PER:
      write_per(m, op, value, at);
      return;
    case BCIR_ECN_OP_PARTS:
    case BCIR_ECN_OP_CHOSEN:
    case BCIR_ECN_OP_LIST:
      f = push(m, op->kind == BCIR_ECN_OP_PARTS ? W_PARTS : op->kind == BCIR_ECN_OP_LIST ? W_LIST : W_CHOSEN, op);
      if (f == NULL) return;
      f->value = value;
      f->way = of;
      f->at = at;
      return;
    case BCIR_ECN_OP_TAGGED:
      f = push(m, W_TAGGED, op);
      if (f == NULL) return;
      f->value = value;
      f->way = of;
      f->pos = pos;
      return;
    case BCIR_ECN_OP_HELD:
      if (op->place != NULL && op->place->handle != NULL) {
        f = push(m, W_HANDLE, op);
        if (f == NULL) return;
        f->at = at;
      }
      pos = at;
      op = op->op;
      break;
    case BCIR_ECN_OP_BOTH:
      op = op->op;
      break;
    case BCIR_ECN_OP_REPLACED:
    case BCIR_ECN_OP_MAPPED:
      made = (value_t *)passing(m, sizeof *made);
      if (made == NULL) return;
      *made = number_value(BCIR_ECN_NOTHING, 0);
      if (value != NULL) store(made, value);
      value = made;
      if (op->kind == BCIR_ECN_OP_MAPPED) {
        if (!mapped_there(m, op, made)) return;
        of = NULL;
      } else if (!around_value(m, op, made) || !way_of_flag(m, op, &of)) {
        return;
      }
      op = op->op;
      break;
    case BCIR_ECN_OP_CONTAINING:
      f = push(m, W_CONTENTS, op);
      if (f == NULL) return;
      f->value = value;
      f->way = of;
      f->pos = pos;
      return;
    default:
      fail(m, BCIR_ECN_ARG, op->name, "the tables have an operation that there is not");
      return;
    }
  }
}

static void write_element(machine *m, frame *f) {
  run *r = &m->run;
  const op_t *op = f->op;
  node *n;
  const way *w;
  int wanted = 0;
  if (f->stage != 0u) {
    n = f->node;
    r->here = f->here;
    if (n != NULL) {
      n->spot.done = 1;
      r->link = &n->next;
    }
    pop(m);
    return;
  }
  f->stage = 1;
  f->node = NULL;
  r->count++;
  if (op->noted) {
    n = *r->link;
    if (n == NULL) {
      n = (node *)lasting(m, sizeof *n);
      if (n == NULL) return;
      n->child = NULL;
      n->next = NULL;
      n->said = plain(BCIR_ECN_NOTHING, 0u);
      n->shift = 0;
      n->made_bits = 0;
      n->said_in = 0;
      n->shifted_in = 0;
      n->given_in = 0;
      n->is_made = 0;
      n->made = NULL;
      n->spelled = NULL;
      *r->link = n;
    }
    begin_spot(&n->spot, f->pos);
    n->spot.node = n;
    n->spot.op = op;
    f->node = n;
    r->link = &n->child;
  }
  n = f->node;
  r->here = n == NULL ? NULL : &n->spot;
  for (w = f->way; w != NULL; w = w->next)
    if (w->want->used) {
      if (n == NULL) {
        fail(m, BCIR_ECN_ARG, op->name, "the tables keep nothing of what something refers to");
        return;
      }
      w->there[w->want->first].at = &n->spot;
      wanted = 1;
    }
  if (!is_nothing(f->value) || !op->carries) {
    if (n != NULL) {
      n->given_in = r->turn;
      n->spot.value = scalar_of(f->value);
    }
    write_op(m, op, f->value, f->pos, f->way);
    return;
  }
  if (!wanted) {
    refuse(m, op->name, "no value is given for it, and nothing sets it (X.692 21.3)");
    return;
  }
  if (n->said_in == 0u || n->said_in + 1u != r->turn) { /* it takes no bits as yet */
    if (r->unset.what == NULL) {
      r->unset.where = op->name;
      r->unset.what = "no value is given for it, and nothing sets it (X.692 21.3)";
    }
    m->pos = f->pos;
    return;
  }
  n->spot.value = n->said;
  f->own = value_of(&n->said, f->octets);
  f->catches = 1;
  write_op(m, op, &f->own, f->pos, f->way);
}

/* A tag and what stands behind it. The two are the encoding of a component, so the units of a pointer that is one count
 * from its tag on (17.5.16, 17.5.18, 22.3.3.1). */
static void write_tagged(machine *m, frame *f) {
  if (f->stage == 0u) {
    f->stage = 1;
    to_write(m, f->op->with, NULL, f->pos);
    return;
  }
  if (f->stage == 1u) {
    f->stage = 2;
    f->at = m->begun;
    write_op(m, f->op->op, f->value, m->pos, f->way);
    return;
  }
  if (m->run.here != NULL) m->run.here->start = f->at;
  pop(m);
}

/* --- an encoder: a complete encoding (25) ------------------------------------------------------------------------- */

static frame *to_write_whole(machine *m, const bcir_ecn_whole *whole, const value_t *value, uint8_t *out,
                             uint64_t room) {
  frame *f = push(m, W_WHOLE, whole->op);
  uint16_t i;
  if (f == NULL) return NULL;
  f->whole = whole;
  f->value = value;
  f->low = m->low;
  f->saved = (run *)passing(m, sizeof *f->saved);
  if (f->saved == NULL) return NULL;
  *f->saved = m->run;
  f->entered = 1;
  m->run.env = (slot **)passing(m, m->keys * sizeof *m->run.env);
  if (m->run.env == NULL) return NULL;
  for (i = 0; i < m->keys; i++) m->run.env[i] = NULL;
  m->run.whole = whole;
  m->run.last = NULL;
  m->run.spare = NULL;
  m->run.out = out;
  m->run.room = room;
  m->run.root = NULL;
  m->run.standing = NULL;
  m->run.turn = 0;
  m->run.said = 0;
  m->run.trying = NULL;
  m->run.closings = NULL;
  m->run.mirror = 0;
  return f;
}

static void leave_run(machine *m, frame *f) {
  if (f->entered) m->run = *f->saved;
}

/* One time more over the value. */
static void begin_time(machine *m, frame *f) {
  run *r = &m->run;
  r->turn++;
  r->count = 0;
  r->said_before = r->said;
  r->said = 0;
  r->changed = 0;
  r->doubt = 0;
  r->wrong.what = NULL;
  r->unset.what = NULL;
  r->other.what = NULL;
  if (r->last != NULL) {
    r->last->next = r->spare;
    r->spare = r->sums;
  }
  r->sums = NULL;
  r->last = NULL;
  begin_spot(&r->outer, 0u);
  r->outer.bounded = 1;
  r->here = NULL;
  r->link = &r->root;
  r->lined = 0;
  to_write(m, f->whole->op, f->value, 0u);
}

static uint64_t whole_size(const bcir_ecn_whole *whole, uint64_t bits) {
  if (whole->strict && bits == 0u) return whole->unit;
  return bits + lead(bits, whole->unit);
}

static frame *to_read_whole(machine *m, const bcir_ecn_whole *whole, const uint8_t *bits, uint64_t have,
                            uint8_t mirror);

/* What counts in the last time (22.4.3): what is wrong still, fields without a value, and with another one than they
 * were to have. Then the encoding gets what #OUTER adds, and is read where it could be taken for something else. */
static void complete(machine *m, frame *f) {
  run *r = &m->run;
  const bcir_ecn_whole *whole = f->whole;
  uint64_t size = m->pos, total = whole_size(whole, size);
  const note *said = r->wrong.what != NULL ? &r->wrong : r->unset.what != NULL ? &r->unset : &r->other;
  if (said->what != NULL) {
    refuse(m, said->where, said->what);
    return;
  }
  if (r->sums != NULL && !sums_of(m, at_hand(r, size) ? r->out : NULL, at_hand(r, size) ? r->out : NULL, size)) return;
  put_repeated(r, size, total, &whole->fill);
  if (whole->reversal && at_hand(r, total)) turn_over(r->out, 0u, total, whole->unit, whole->reversal);
  put_zeros(r, total, total + lead(total, 8u));
  f->count = total;
  if (total > r->room) {
    m->pos = total;
    fail(m, BCIR_ECN_CAPACITY, NULL, "there is no room for the encoding");
    return;
  }
  if (!(whole->strict && size == 0u) && (r->doubt || r->sums != NULL || (total > size && r->outer.closed))) {
    f->stage = 3;
    f->index = m->low;
    to_read_whole(m, whole, r->out, total, 1);
    return;
  }
  f->stage = 4;
}

static void write_whole(machine *m, frame *f) {
  run *r = &m->run;
  if (f->stage == 0u) {
    f->stage = 1;
    begin_time(m, f);
    return;
  }
  if (f->stage <= 2u) {
    if (!ended(m, &r->outer, f->op->name, m->pos)) return;
    if (r->changed || r->said != r->said_before) {
      if (r->turn >= MAX_TURNS) {
        refuse(m, f->op->name, "the lengths in it do not settle, as one changes another");
        return;
      }
      begin_time(m, f);
      return;
    }
    if (r->out == NULL && f->saved->turn) { /* what a string contains: now it is known how much room it needs */
      uint64_t octets = units_of(whole_size(f->whole, m->pos), 8u);
      if (octets > (uint64_t)(m->high - m->low)) {
        fail(m, BCIR_ECN_SCRATCH, NULL, "the scratch memory is too small");
        return;
      }
      r->out = (uint8_t *)lasting(m, (size_t)octets);
      if (r->out == NULL) return;
      r->room = 8u * octets;
      begin_time(m, f);
      return;
    }
    complete(m, f);
    return;
  }
  if (f->stage == 3u) { /* it has been read */
    int same = same_value(m, f->value, &m->result);
    if (same < 0) {
      fail(m, BCIR_ECN_SCRATCH, NULL, "the scratch memory is too small");
      return;
    }
    if (!same) {
      refuse(m, f->op->name, "the encoding does not tell the value from another one");
      return;
    }
    m->low = (size_t)f->index;
  }
  m->pos = f->count;
  if (f->saved->turn) { /* only what is contained lasts */
    size_t octets = (size_t)units_of(f->count, 8u), i;
    const uint8_t *from = r->out;
    uint8_t *to = m->arena + f->low;
    for (i = 0; i < octets; i++) to[i] = from[i];
    m->low = f->low;
    m->made = (const uint8_t *)lasting(m, octets);
    m->made_bits = f->count;
    m->made_loose = r->lined ? r->loose : f->count;
  }
  leave_run(m, f);
  pop(m);
}

/* 13.2.10.6: what a string contains is a complete encoding, the same one each time over the value around it. */
static void write_contents(machine *m, frame *f) {
  const op_t *op = f->op;
  node *n = m->run.here == NULL ? NULL : m->run.here->node;
  way *of = f->way;
  uint64_t pos = f->pos;
  value_t *made;
  if (n == NULL) {
    fail(m, BCIR_ECN_ARG, op->name, "the tables keep nothing of what a string contains");
    return;
  }
  if (!n->is_made && f->stage == 0u) {
    f->stage = 1;
    to_write_whole(m, op->of.contents->whole, f->value, NULL, 0u);
    return;
  }
  if (!n->is_made) {
    n->is_made = 1;
    n->made = m->made;
    n->made_bits = m->made_bits;
  }
  if (op->of.contents->octets && n->made_bits % 8u) {
    refuse(m, op->name, "the bits of what it contains are no whole octets (X.692 25.2.4)");
    return;
  }
  pop(m);
  made = (value_t *)passing(m, sizeof *made);
  if (made == NULL) return;
  *made = op->of.contents->octets ? octets_value(BCIR_ECN_OCTETS, n->made, (size_t)(n->made_bits / 8u))
                                  : octets_value(BCIR_ECN_BITS, n->made, (size_t)n->made_bits);
  write_op(m, op->op, made, pos, of);
}

/* --- a decoder: where an element stands, and its space ------------------------------------------------------------ */

/* 22.2.4, 22.3.4: where an element starts for a decoder that is at `pos`, whatever the bits before it are. */
static int find_start(machine *m, const bcir_ecn_align *align, const bcir_ecn_pointer *start, uint64_t pos,
                      uint64_t end, const char *name, uint64_t *out) {
  uint64_t at = align == NULL || align->any ? pos : pos + lead(pos, align->unit);
  if (start != NULL) {
    uint64_t units, to;
    const spot *from;
    if (!number_of(m, &start->told, name, &units)) return 0;
    if (units == 0u) return refuse(m, name, "its pointer says that it is absent (X.692 22.3.4.2)");
    from = spot_of(m, &start->told, name);
    if (from == NULL) return 0;
    if (units > MAX_POSITION / start->unit) return refuse(m, name, "the encoding ends before it");
    to = from->start + units * start->unit;
    if (to < at) return refuse(m, name, "its pointer leads backwards (X.692 22.3.4.3)");
    at = to;
  }
  if (at > end) return refuse(m, name, "the encoding ends before it");
  *out = at;
  return 1;
}

/* The end of the container that ends an element (22.4.4.3). That is `end`, where what the element stands in ends, if
 * nothing is behind it but what #OUTER added. */
static int end_of(machine *m, const bcir_ecn_told *t, const char *name, uint64_t end, uint64_t *stop) {
  const spot *around = container(m, t, name);
  if (around == NULL) return 0;
  *stop = is_padding(m, t, end, around->end) ? end : around->end;
  return 1;
}

/* The bits of the smallest space that varies and holds a value of so many. */
static uint64_t fewest(const bcir_ecn_box *box, uint64_t bits) {
  return box->unit ? units_of(bits, box->unit) * box->unit : bits;
}

/* Where the space ends that starts at `at` (22.4.4): 1, or 0 where only the value tells, and -1 where it has no end. Of
 * a value that is known to have `*size` bits, which is NULL for others, it is the smallest one where nothing else tells
 * it, and where #OUTER has added what is behind. */
static int extent(machine *m, const op_t *op, uint64_t at, uint64_t end, const uint64_t *size, uint64_t *stop) {
  const bcir_ecn_box *box = op->box;
  uint64_t total, need = 0;
  if (box == NULL) return 0;
  if (size != NULL) need = fewest(box, *size);
  if (box->fixed) {
    total = box->size;
  } else if (box->told == NULL || (box->unit == 0u && box->told->by != BCIR_ECN_BY_CONTAINER)) {
    if (size == NULL) return 0;
    total = need;
  } else if (box->told->by != BCIR_ECN_BY_CONTAINER) {
    if (!number_of(m, box->told, op->name, &total)) return -1;
    total = total > MAX_POSITION / box->unit ? MAX_POSITION : total * box->unit;
  } else {
    uint64_t rest;
    if (!end_of(m, box->told, op->name, end, &total)) return -1;
    total -= at;
    rest = box->unit ? total % box->unit : 0u;
    if (size != NULL && need <= total && !box->option && is_padding(m, box->told, at + need, at + total))
      rest = total - need;
    if (rest && !is_padding(m, box->told, at + total - rest, at + total)) {
      refuse(m, op->name, "its container ends within a unit of its space");
      return -1;
    }
    total -= rest;
  }
  if (at > end || total > end - at) {
    refuse(m, op->name, "its space is longer than the encoding");
    return -1;
  }
  *stop = at + total;
  return 1;
}

/* That JUSTIFIED has its bits among so many unused ones. */
static int leaves(machine *m, const op_t *op, uint64_t unused) {
  if (unused < op->box->pads->aside)
    return refuse(m, op->name, "fewer bits are unused than JUSTIFIED sets aside (X.692 22.8.2.1)");
  return 1;
}

/* How many bits of the space are padding, as something tells: 1, 0 where only the value does, -1 where it cannot be. */
static int unused_of(machine *m, const op_t *op, uint64_t *unused) {
  const bcir_ecn_pads *pads = op->box->pads;
  if (pads->unused == NULL) return 0;
  return number_of(m, pads->unused, op->name, unused) && leaves(m, op, *unused) ? 1 : -1;
}

/* So many bits of the space are unused, as its value has told. */
static int spare(machine *m, const op_t *op, uint64_t unused) {
  uint64_t told;
  int how;
  if (op->box == NULL || op->box->pads == NULL) {
    if (unused) return refuse(m, op->name, "bits of its space belong to nothing in it");
    return 1;
  }
  if (!leaves(m, op, unused)) return 0;
  how = unused_of(m, op, &told);
  if (how > 0 && told != unused) return refuse(m, op->name, "not as many bits of its space are unused as is told");
  return how >= 0;
}

/* Whether an encoder makes this space for a value which has so many bits of it: one that varies has the fewest units
 * that hold it (23.3.3.2, 23.5.3.2, 23.7.3.9, 23.14.3.4), and behind them is only what #OUTER adds. That is none of the
 * space, whose end is `stop` then. */
static int is_least(const machine *m, const op_t *op, uint64_t bits, uint64_t at, uint64_t *stop) {
  const bcir_ecn_box *box = op->box;
  uint64_t last;
  if (box == NULL || box->told == NULL || box->option) return 1;
  last = at + fewest(box, bits);
  if (last != *stop && !is_padding(m, box->told, last, *stop)) return 0;
  *stop = last;
  return 1;
}

static int least(machine *m, const op_t *op, uint64_t bits, uint64_t at, uint64_t *stop) {
  if (!is_least(m, op, bits, at, stop)) return refuse(m, op->name, "its space has more units than hold its value");
  return 1;
}

/* An element is read up to where the reader is, whose space the end of a container may end. */
static int close_space(machine *m, const op_t *op) {
  const bcir_ecn_told *told = op->box == NULL ? NULL : op->box->told;
  if (told == NULL || told->by != BCIR_ECN_BY_CONTAINER) return 1;
  return close_by(m, told, op->name, m->pos);
}

/* The bits between two positions in the order that they had before their reversal (22.12.3), which are all that there
 * is until the caller puts back what it had. */
static int turn(machine *m, uint32_t unit, uint8_t how, uint64_t at, uint64_t stop) {
  run *r = &m->run;
  uint64_t size = stop - at, i;
  uint8_t *copy;
  if (units_of(size, 8u) > (uint64_t)(m->high - m->low))
    return fail(m, BCIR_ECN_SCRATCH, NULL, "the scratch memory is too small");
  copy = (uint8_t *)passing(m, (size_t)units_of(size, 8u));
  if (copy == NULL) return 0;
  for (i = 0; i < size; i += 8u) {
    unsigned some = size - i < 8u ? (unsigned)(size - i) : 8u;
    copy[(size_t)(i / 8u)] = (uint8_t)(take(r, at + i, some) << (8u - some));
  }
  turn_over(copy, 0u, size, unit, how);
  r->in.bits = copy;
  r->in.base = at;
  r->in.have = stop;
  return 1;
}

/* Whether a string's elements stand one behind another, each of the same number of bits. */
static int is_plain(const bcir_ecn_string *s) {
  return s->width > 0u && s->list.each == NULL && s->list.pattern.size == 0u && s->list.ends != BCIR_ECN_ENDS_BY_VALUE;
}

/* How many elements there are, where a field says so or their number is fixed. */
static int counted(machine *m, const op_t *op, const bcir_ecn_list *l, uint64_t *count) {
  const bcir_ecn_box *box = op->box;
  *count = l->count;
  if (box != NULL && box->unit == 0u && box->told != NULL && box->told->by != BCIR_ECN_BY_CONTAINER &&
      !number_of(m, box->told, op->name, count))
    return 0;
  return hold_count(m, l, *count, op->name);
}

/* How many bits the value has that is made of elements: 1, 0 where nothing but the value tells, and -1 where it cannot
 * be. */
static int sure_of(machine *m, const op_t *op, uint64_t *size) {
  const bcir_ecn_box *box = op->box;
  uint64_t count = 1;
  if (box == NULL || !box->sure) return 0;
  if (op->kind != BCIR_ECN_OP_PARTS &&
      !counted(m, op, op->kind == BCIR_ECN_OP_LIST ? op->of.list : &op->of.string->list, &count))
    return -1;
  *size = box->bits && count > MAX_POSITION / box->bits ? MAX_POSITION : count * box->bits;
  return 1;
}

/* What is in a space: where the value begins and, if anything but itself tells that, where it ends. */
static int begin_take(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_box *box = op->box;
  const bcir_ecn_pads *pads = box == NULL ? NULL : box->pads;
  run *r = &m->run;
  uint64_t unused = 0, before, size = 0;
  int told, sure = sure_of(m, op, &size);
  if (sure < 0) return 0;
  f->stop = f->end;
  told = extent(m, op, f->at, f->end, sure ? &size : NULL, &f->stop);
  if (told < 0) return 0;
  f->known = (uint8_t)told;
  f->bounded = (uint8_t)told;
  f->first = f->at;
  f->last = f->stop;
  if (told) f->end = f->stop;
  if (told && box != NULL && box->reversal) {
    f->in = r->in;
    f->sums = r->last;
    if (!turn(m, box->unit, box->reversal, f->at, f->stop)) return 0;
    f->turned = 1;
  }
  if (pads != NULL) { /* where nothing tells how many are unused, a value that leans to the right has none before it */
    int says = told || !pads->left ? unused_of(m, op, &unused) : 0;
    if (says < 0) return 0;
    if (told && !says && sure) {
      if (size > f->stop - f->at) return refuse(m, op->name, "its space does not hold its value");
      unused = f->stop - f->at - size;
      if (!leaves(m, op, unused)) return 0;
      says = 1;
    }
    before = says && !pads->left ? unused - pads->aside : told || pads->left ? pads->aside : 0u;
    f->first = f->at + before;
    if (told && !says) f->bounded = 0;
    if (told && says) {
      if (unused > f->stop - f->at) return refuse(m, op->name, "more bits are unused than its space has");
      f->last = f->stop - (unused - before);
      f->end = f->last;
    }
  }
  if (r->here != NULL) {
    r->here->bounded = f->bounded;
    r->here->end = f->bounded ? f->last : 0u;
  }
  m->pos = f->first;
  return op->frames == 0u && op->within == 0u ? 1 : enter_within(m, f, f->way);
}

/* The value ends at `m->pos`, and with it the space. */
static void finish_take(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_told *told = op->box == NULL ? NULL : op->box->told;
  uint64_t size = m->pos - f->first;
  leave_within(m, f);
  if (!ended(m, m->run.here, op->name, m->pos)) return;
  if (f->bounded && m->pos != f->last && !is_padding(m, told, m->pos, f->last)) {
    refuse(m, op->name, "bits of its space belong to nothing in it");
    return;
  }
  if (f->turned) {
    m->run.in = f->in;
    if (!none_turned(m, f->sums)) return;
  }
  if (f->known) {
    if (!least(m, op, size, f->at, &f->stop)) return;
  } else {
    uint32_t unit = op->box == NULL || op->box->unit == 0u ? 1u : op->box->unit;
    f->stop = f->at + units_of(size, unit) * unit;
    if (f->stop > f->end) {
      refuse(m, op->name, "the encoding ends within its space");
      return;
    }
    if (!spare(m, op, f->stop - f->at - size)) return;
  }
  m->pos = f->stop;
  if (close_space(m, op)) pop(m);
}

/* --- a decoder: numbers, blanks, truths and checksums ------------------------------------------------------------- */

static void read_number_op(machine *m, const op_t *op, uint64_t at, uint64_t end) {
  const bcir_ecn_number *n = op->of.number;
  const bcir_ecn_pads *pads = op->box->pads;
  uint64_t aside = pads == NULL ? 0u : pads->aside, before = pads != NULL && pads->left ? aside : 0u;
  uint64_t stop, last, unused;
  view held = m->run.in;
  size_t high = m->high;
  int64_t number;
  int fits, told = extent(m, op, at, end, NULL, &stop);
  if (told < 0) return;
  if (told == 0) {
    refuse(m, op->name, "nothing tells where it ends");
    return;
  }
  if (pads != NULL) {
    told = unused_of(m, op, &unused);
    if (told < 0) return;
    if (told && unused != aside) {
      refuse(m, op->name, "not as many bits are unused as JUSTIFIED leaves (X.692 23.7.3.7)");
      return;
    }
  }
  if (stop - at <= aside) {
    refuse(m, op->name, "a number stands in no bits");
    return;
  }
  if (op->box->reversal && !turn(m, op->box->unit, op->box->reversal, at, stop)) return;
  fits = read_number(&m->run, at + before, stop - (aside - before), n->is_signed, n->backwards, &number);
  m->run.in = held;
  m->high = high;
  if (!fits) { /* of more than 64 bits */
    if (n->tag || n->limits.numbers || (n->chain == NULL && (number > 0 ? n->limits.most : n->limits.least))) {
      refuse(m, op->name, "it is outside the bounds of its class");
    } else {
      out_of_range(m, op->name);
    }
    return;
  }
  last = stop; /* the number has all the bits up to there, also where fewer would hold it */
  if (!least(m, op, least_bits(number, n->is_signed) + aside, at, &last)) return;
  if (n->tag) {
    if (number != n->number) {
      refuse(m, op->name, "another tag stands where it is");
      return;
    }
    m->result = number_value(BCIR_ECN_NOTHING, 0);
  } else {
    if (n->chain != NULL) {
      m->one.form = BCIR_ECN_INTEGER;
      m->one.size = 0;
      m->one.count = 1;
      m->one.item[0] = (uint64_t)number;
      if (!chain_back(m, n->chain, &m->one, op->name)) return;
      number = (int64_t)m->one.item[0];
    }
    m->result = number_value(BCIR_ECN_INTEGER, number);
    if (!hold(m, &n->limits, &m->result, op->name)) return;
  }
  m->pos = stop;
  close_space(m, op);
}

static void read_blank(machine *m, const op_t *op, uint64_t at, uint64_t end) {
  const bcir_ecn_blank *b = op->of.blank;
  uint64_t size = b->pattern.size, stop, last;
  if (extent(m, op, at, end, &size, &stop) < 0) return;
  if (stop - at < size && !(b->filled && op->box->fixed)) {
    refuse(m, op->name, "its space does not hold its pattern");
    return;
  }
  last = stop; /* the space stays as long as it is, and what the pattern leaves of it belongs to nothing */
  if (!least(m, op, size, at, &last)) return;
  if (!b->filled && !spare(m, op, stop - at - size)) return;
  m->result = number_value(b->filled ? BCIR_ECN_NOTHING : BCIR_ECN_NULL, 0);
  m->pos = stop;
  close_space(m, op);
}

/* Whether the bits of a space may be those of TRUE, or of FALSE: 1 or 0, and -1 where that cannot be said. */
static int has_truth(machine *m, const op_t *op, int truth, uint64_t at, uint64_t last) {
  const bcir_ecn_truth *t = op->of.truth;
  const bcir_ecn_pattern *mine = truth ? &t->yes : &t->no, *other = truth ? &t->no : &t->yes;
  const bcir_ecn_pads *pads = op->box->pads;
  uint64_t size = mine->bits.size, unused = last - at, before = 0, told;
  view held = m->run.in;
  size_t high = m->high;
  int is = 1;
  if (unused < size) return 0;
  unused -= size;
  if (pads == NULL) {
    if (unused) return 0;
  } else {
    if (unused < pads->aside) return 0;
    is = unused_of(m, op, &told);
    if (is < 0) return -1;
    if (is && told != unused) return 0;
    before = pads->left ? pads->aside : unused - pads->aside;
  }
  if (op->box->reversal && !turn(m, op->box->unit, op->box->reversal, at, last)) return -1;
  if (mine->other) {
    is = !is_repeated(&m->run, at + before, at + before + size, &other->bits);
  } else {
    is = mine->any || is_repeated(&m->run, at + before, at + before + size, &mine->bits);
  }
  m->run.in = held;
  m->high = high;
  return is;
}

/* 23.3.4.2: the value whose pattern stands in a space that an encoder makes for it. */
static void read_truth(machine *m, const op_t *op, uint64_t at, uint64_t end) {
  uint64_t last, behind = 0;
  int told = op->box->fixed || op->box->told != NULL, fits = 0, truth, found = 0;
  for (truth = 1; truth >= 0; truth--) {
    uint64_t size = truth ? op->of.truth->yes.bits.size : op->of.truth->no.bits.size;
    int is;
    if (!told && at + fewest(op->box, size) > end) continue;
    if (extent(m, op, at, end, &size, &last) < 0) return;
    is = has_truth(m, op, truth, at, last);
    if (is < 0) return;
    if (is && is_least(m, op, size, at, &last)) {
      fits++;
      found = truth;
      behind = last;
    }
  }
  if (fits != 1) {
    refuse(m, op->name, fits ? "its bits can be TRUE and FALSE" : "its bits are neither TRUE nor FALSE");
    return;
  }
  m->result = number_value(BCIR_ECN_BOOLEAN, found);
  m->pos = behind;
  close_space(m, op);
}

static void read_checksum(machine *m, const op_t *op, uint64_t pos, uint64_t end) {
  uint64_t size = 8u * (uint64_t)op->of.checksum->octets;
  if (size > end - pos) {
    refuse(m, op->name, "the encoding ends within it");
    return;
  }
  if (!note_sum(m, op, pos)) return;
  m->result = number_value(BCIR_ECN_NOTHING, 0);
  m->pos = pos + size;
}

/* --- a decoder: strings ------------------------------------------------------------------------------------------- */

/* A string that grows at the lower end of the memory. */
typedef struct growing {
  uint8_t form;
  unsigned char *at;
  size_t count;
} growing;

static growing begin_growing(const machine *m, uint8_t form) {
  growing g;
  g.form = form;
  g.at = m->arena + m->low;
  g.count = 0;
  return g;
}

static int grow(machine *m, growing *g, uint64_t item) {
  size_t rest = m->high - m->low;
  if (g->form == BCIR_ECN_TEXT) {
    if (g->count >= rest / sizeof(uint32_t)) return fail(m, BCIR_ECN_SCRATCH, NULL, "the scratch memory is too small");
    ((uint32_t *)g->at)[g->count] = (uint32_t)item;
  } else {
    size_t at = g->form == BCIR_ECN_BITS ? g->count / 8u : g->count;
    if (at >= rest) return fail(m, BCIR_ECN_SCRATCH, NULL, "the scratch memory is too small");
    if (g->form == BCIR_ECN_OCTETS) {
      g->at[at] = (uint8_t)item;
    } else {
      if (g->count % 8u == 0u) g->at[at] = 0;
      if (item) g->at[at] = (uint8_t)(g->at[at] | (0x80u >> (g->count % 8u)));
    }
  }
  g->count++;
  return 1;
}

/* The string that has grown, in the opposite order where it stands so. */
static int grown(machine *m, const growing *g, int turned) {
  size_t size = g->count, i;
  if (g->form == BCIR_ECN_BITS) size = (g->count + 7u) / 8u;
  if (g->form == BCIR_ECN_TEXT) size = g->count * sizeof(uint32_t);
  if (lasting(m, size) == NULL) return 0;
  if (turned && g->form == BCIR_ECN_BITS) reverse(g->at, 0u, g->count);
  if (turned && g->form != BCIR_ECN_BITS)
    for (i = 0; i < g->count / 2u; i++) {
      size_t j = g->count - 1u - i;
      if (g->form == BCIR_ECN_TEXT) {
        uint32_t *text = (uint32_t *)g->at, one = text[i];
        text[i] = text[j];
        text[j] = one;
      } else {
        unsigned char one = g->at[i];
        g->at[i] = g->at[j];
        g->at[j] = one;
      }
    }
  m->result = octets_value(g->form, g->at, g->count);
  if (g->form == BCIR_ECN_TEXT) m->result.of.text = (const uint32_t *)g->at;
  return 1;
}

/* The bits that stand for an element or a string from `pos` on, by the table that is in their order; none of them
 * begins another one. NULL where none does. */
static const bcir_ecn_code *code_at(const run *r, const bcir_ecn_string *s, uint64_t pos, uint64_t end) {
  unsigned some = end - pos > 64u ? 64u : (unsigned)(end - pos), size;
  uint64_t here = some ? take(r, pos, some) << (64u - some) : 0u;
  uint32_t low = 0, high = s->backs;
  while (low < high) { /* the last one that is not behind these bits */
    uint32_t i = low + (high - low) / 2u;
    size = s->back[i].size;
    if (size && s->back[i].bits << (64u - size) > here) {
      high = i;
    } else {
      low = i + 1u;
    }
  }
  if (low == 0u) return NULL;
  size = s->back[low - 1u].size;
  if (size > some || (size && here >> (64u - size) != s->back[low - 1u].bits)) return NULL;
  return &s->back[low - 1u];
}

static int take_item(machine *m, const op_t *op, growing *g, uint64_t *pos, uint64_t end) {
  const bcir_ecn_string *s = op->of.string;
  uint64_t item;
  if (s->list.most && g->count == s->list.high)
    return refuse(m, op->name, "more elements than the bounds of its class have");
  if (*pos > end || (s->width && s->width > end - *pos)) return refuse(m, op->name, "the encoding ends within it");
  if (s->code == NULL) {
    item = take(&m->run, *pos, s->width);
    *pos += s->width;
  } else {
    const bcir_ecn_code *code = code_at(&m->run, s, *pos, end);
    if (code == NULL) return refuse(m, op->name, "no bit, octet or character has the code that stands here");
    item = code->value;
    *pos += code->size;
  }
  if (s->form == BCIR_ECN_TEXT && (item > 0x10FFFFu || !is_letter(s->letters, (uint32_t)item)))
    return refuse(m, op->name, "it has a character that its class has not");
  return grow(m, g, item);
}

/* An element that takes no bits is counted for the whole message: each one that is read, but within a type that PER
 * encodes as one the elements of lists and the characters of strings alone, which is what the Python rail counts there
 * (`schema.empty_element`). A part of such a type is `uncounted`. */
static int count_empty(machine *m, uint64_t many, const char *name) {
  if (many > m->most || m->empties > m->most - (uint32_t)many)
    return fail(m, BCIR_ECN_BOUND, name, "the message has more elements that take no bits than the bound on them");
  m->empties += (uint32_t)many;
  return 1;
}

/* 23.2.4: the elements up to the one behind which the string ends. */
static void read_items(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_string *s = op->of.string;
  const bcir_ecn_list *l = &s->list;
  growing g = begin_growing(m, s->form);
  uint64_t pos = f->first, count = 0;
  if (l->ends == BCIR_ECN_ENDS_BY_VALUE) {
    const bcir_ecn_code *code = pos > f->end ? NULL : code_at(&m->run, s, pos, f->end);
    unsigned size = s->form == BCIR_ECN_BITS ? 1u : 8u, i;
    if (code == NULL) {
      refuse(m, op->name, "none of its values begins here (X.692 23.2.3.9)");
      return;
    }
    for (i = code->count; i > 0u; i--)
      if (!grow(m, &g, low_bits(code->value >> (size * (i - 1u)), size))) return;
    m->pos = pos + code->size;
    if (grown(m, &g, 0)) finish_take(m, f);
    return;
  }
  if (l->ends == BCIR_ECN_ENDS_BY_COUNT && !counted(m, op, l, &count)) return;
  if (is_plain(s) && (pos > f->end || count > (f->end - pos) / s->width)) {
    refuse(m, op->name, "the encoding ends within it");
    return;
  }
  while (l->ends != BCIR_ECN_ENDS_BY_COUNT || g.count < count) {
    uint64_t at = pos, start = after(l->each, pos);
    int catches;
    if (l->ends == BCIR_ECN_ENDS_BY_SPACE && (at >= f->last || (is_plain(s) && f->last - at < s->width))) break;
    if (l->pattern.size && l->pattern.size <= f->end - at && at <= f->end &&
        is_repeated(&m->run, at, at + l->pattern.size, &l->pattern)) {
      pos = at + l->pattern.size;
      break;
    }
    catches = is_padding(m, op->box->told, at, f->end);
    if (catches && m->run.outer.closed) break;
    pos = start;
    if (!take_item(m, op, &g, &pos, f->end)) {
      /* What cannot be an element may be what #OUTER added behind the last one. */
      if (m->status != BCIR_ECN_REFUSED || !catches || !is_repeated(&m->run, at, f->end, &m->run.whole->fill)) return;
      m->status = BCIR_ECN_OK;
      pos = at;
      break;
    }
    if (pos == start && !count_empty(m, 1u, op->name)) return;
    if (l->ends == BCIR_ECN_ENDS_BY_SPACE && pos == at) {
      refuse(m, op->name, "the end of its space does not tell elements of no bits");
      return;
    }
  }
  if (!hold_count(m, l, g.count, op->name)) return;
  m->pos = pos;
  if (grown(m, &g, s->turned)) finish_take(m, f);
}

/* --- a decoder: what PER writes itself ---------------------------------------------------------------------------- */

/* X.691 11.5: a number from 0 to `most` as `put_ranged` writes it: 1 and the number, which may be one beyond `most`
 * where its bits can say more, or 0. */
static int take_ranged(machine *m, int aligned, uint64_t end, uint64_t most, uint64_t *number, const char *name) {
  const run *r = &m->run;
  unsigned size = length_of(most);
  if (aligned && most >= 65536u) { /* 11.5.7.4: as few octets as hold it, behind the number of those */
    unsigned octets = (size + 7u) / 8u, count;
    size = length_of(octets - 1u);
    if (size > end - m->pos) return refuse(m, name, "the encoding ends within it");
    count = (unsigned)take(r, m->pos, size) + 1u; /* 8 at the most; more than the bounds have is beyond them */
    m->pos += size;
    if (!take_lined(m, end, name)) return 0;
    size = 8u * count;
    if (size <= end - m->pos && count > 1u && take(r, m->pos, 8u) == 0u)
      return refuse(m, name, "it stands in more than the minimum number of octets (X.691 11.5.7.4)");
  } else if (aligned && most >= 255u) {
    size = most == 255u ? 8u : 16u;
    if (!take_lined(m, end, name)) return 0;
  }
  if (size > end - m->pos) return refuse(m, name, "the encoding ends within it");
  *number = take(r, m->pos, size);
  m->pos += size;
  return 1;
}

/* X.691 11.9: a length, and of how many elements it is. `small` says that the one before was of fewer blocks than there
 * can be, behind which no other fragment stands. */
static int take_length(machine *m, int aligned, uint64_t end, uint64_t low, uint64_t high, int bounded,
                       uint64_t *some, uint8_t *more, uint8_t *few, const char *name) {
  run *r = &m->run;
  uint64_t first;
  *more = 0;
  if (bounded) {
    if (!take_ranged(m, aligned, end, high - low, &first, name)) return 0;
    *some = low + first;
    if (*some > high) return refuse(m, name, "its length is outside the bounds of its type (X.691 11.9)");
    return 1;
  }
  if (aligned && !take_lined(m, end, name)) return 0;
  if (end - m->pos < 8u) return refuse(m, name, "the encoding ends within its length");
  first = take(r, m->pos, 8u);
  m->pos += 8u;
  *some = first;
  if (first < 128u) return 1;
  if (first < 192u) {
    if (end - m->pos < 8u) return refuse(m, name, "the encoding ends within its length");
    *some = (first & 0x3Fu) << 8 | take(r, m->pos, 8u);
    m->pos += 8u;
    if (*some < 128u) return refuse(m, name, "its length takes the form of one octet (X.691 11.9.3.6)");
    return 1;
  }
  first &= 0x3Fu;
  if (first < 1u || first > 4u || *few)
    return refuse(m, name, "a fragment has one to four blocks, and none follows one of fewer than four "
                           "(X.691 11.9.3.8)");
  *few = first < 4u;
  *more = 1;
  *some = first * FRAGMENT;
  return 1;
}

typedef struct utf8 { /* a character of which some octets are there */
  uint32_t code, least;
  unsigned need;
} utf8;

static int take_utf8(machine *m, const bcir_ecn_per *p, growing *g, utf8 *u, uint32_t octet, const char *name) {
  if (u->need == 0u) {
    u->need = octet < 0x80u ? 0u : octet < 0xE0u ? 1u : octet < 0xF0u ? 2u : 3u;
    u->least = octet < 0x80u ? 0u : octet < 0xE0u ? 0x80u : octet < 0xF0u ? 0x800u : 0x10000u;
    u->code = octet < 0x80u ? octet : octet & (0x3Fu >> u->need);
    if (octet >= 0xF8u || (octet >= 0x80u && octet < 0xC0u)) return refuse(m, name, "its octets are no UTF-8");
  } else {
    if ((octet & 0xC0u) != 0x80u) return refuse(m, name, "its octets are no UTF-8");
    u->code = u->code << 6 | (octet & 0x3Fu);
    u->need--;
  }
  if (u->need) return 1;
  if (u->code < u->least || u->code > 0x10FFFFu || (u->code >= 0xD800u && u->code < 0xE000u))
    return refuse(m, name, "its octets are no UTF-8");
  if (!is_letter(p->letters, u->code)) return refuse(m, name, "it has a character that its type has not");
  return grow(m, g, u->code);
}

static void read_per_string(machine *m, const op_t *op, uint64_t end) {
  const bcir_ecn_per *p = op->of.per;
  const char *name = op->name;
  growing g = begin_growing(m, p->form);
  utf8 u = {0u, 0u, 0u};
  uint64_t some = 0, i, size = p->form == BCIR_ECN_BITS ? 1u : p->form == BCIR_ECN_OCTETS || p->octets ? 8u : p->bits;
  uint8_t more = 1, few = 0;
  while (more) {
    if (!take_length(m, p->aligned, end, p->small, p->great, is_short(p->most, p->great), &some, &more, &few, name))
      return;
    if (size == 0u && !count_empty(m, some, name)) return;
    if (some && p->on_octet && !take_lined(m, end, name)) return;
    if (size && some > (end - m->pos) / size) {
      refuse(m, name, "the encoding ends within it");
      return;
    }
    for (i = 0; i < some; i++) {
      uint64_t item = take(&m->run, m->pos, (unsigned)size);
      m->pos += size;
      if (p->octets) {
        if (!take_utf8(m, p, &g, &u, (uint32_t)item, name)) return;
        continue;
      }
      if (p->form == BCIR_ECN_TEXT) {
        if (p->letter != NULL && item < p->codes) item = p->letter[item];
        else if (p->letter != NULL) item = 0x110000u;
        if (item > 0x10FFFFu || !is_letter(p->letters, (uint32_t)item)) {
          refuse(m, name, "a code names no character of the effective permitted alphabet (X.691 30.5.4)");
          return;
        }
      }
      if (!grow(m, &g, item)) return;
    }
  }
  if (u.need) {
    refuse(m, name, "its octets are no UTF-8");
    return;
  }
  if (!p->octets && (g.count < p->small || (p->most && g.count > p->great))) {
    refuse(m, name, "its size is outside the bounds of its type (X.691 11.9)");
    return;
  }
  grown(m, &g, 0);
}

/* X.691 13: a whole number, by its bounds or behind the number of its octets, which are as few as hold it. */
static void read_per_integer(machine *m, const op_t *op, uint64_t end) {
  const bcir_ecn_per *p = op->of.per;
  const run *r = &m->run;
  const char *name = op->name;
  uint64_t number, some;
  uint8_t more, few = 0;
  if (p->numbers || (p->least && p->most)) {
    uint64_t width = p->numbers ? p->numbers - 1u : (uint64_t)p->high - (uint64_t)p->low;
    if (!take_ranged(m, p->aligned, end, width, &number, name)) return;
    if (number > width) {
      refuse(m, name, "it is outside the bounds of its type (X.691 11.5)");
      return;
    }
    m->result = number_value(BCIR_ECN_INTEGER,
                             p->numbers ? p->number[number] : (int64_t)((uint64_t)p->low + number));
    return;
  }
  if (!take_length(m, p->aligned, end, 0u, 0u, 0, &some, &more, &few, name)) return;
  if (some == 0u || some > (end - m->pos) / 8u) {
    refuse(m, name, some ? "the encoding ends within it" : "a number stands in no octets (X.691 11.7.4, 11.8.2)");
    return;
  }
  number = take(r, m->pos, 8u);
  if (some > 1u && (number == 0u || (!p->least && number == 0xFFu))) {
    uint64_t next = take(r, m->pos + 8u, 8u);
    if (p->least || (next >= 0x80u) == (number == 0xFFu)) {
      refuse(m, name, "it stands in more than the minimum number of octets (X.691 11.7.4, 11.8.2)");
      return;
    }
  }
  if (some > 8u) {
    out_of_range(m, name);
    return;
  }
  number = take(r, m->pos, (unsigned)(8u * some));
  m->pos += 8u * some;
  if (p->least) {
    if (number > (uint64_t)INT64_MAX - (uint64_t)p->low) {
      out_of_range(m, name);
      return;
    }
    number += (uint64_t)p->low;
  } else if (some < 8u && (number >> (8u * some - 1u)) & 1u) {
    number |= ~(uint64_t)0 << (8u * some);
  }
  m->result = number_value(BCIR_ECN_INTEGER, (int64_t)number);
}

static void read_per(machine *m, const op_t *op, uint64_t pos, uint64_t end) {
  const bcir_ecn_per *p = op->of.per;
  m->pos = pos;
  if (p->form == BCIR_ECN_NULL) {
    m->result = number_value(BCIR_ECN_NULL, 0);
  } else if (p->form == BCIR_ECN_BOOLEAN) {
    if (pos >= end) {
      refuse(m, op->name, "the encoding ends before it");
      return;
    }
    m->result = number_value(BCIR_ECN_BOOLEAN, (int64_t)take(&m->run, pos, 1u));
    m->pos++;
  } else if (p->form == BCIR_ECN_INTEGER) {
    read_per_integer(m, op, end);
  } else {
    read_per_string(m, op, end);
  }
  if (m->status == BCIR_ECN_OK && p->limits != NULL) hold(m, p->limits, &m->result, op->name);
}

/* --- a decoder: what is made of elements -------------------------------------------------------------------------- */

/* An element that is to be read at `pos`; the caller says by which way it is asked for. */
static frame *to_read(machine *m, const op_t *op, uint64_t pos, uint64_t end) {
  frame *f = push(m, R_ELEMENT, op);
  if (f == NULL) return NULL;
  f->pos = pos;
  f->end = end;
  f->way = NULL;
  f->cell = NULL;
  f->here = m->run.here;
  return f;
}

/* Whether an element that shows the handle is there for a reader at `pos`: behind its alignment, or where its pointer
 * leads. The positions of the handle's bits count from there (22.9.1.5). 1 or 0, and -1 where nobody can say so. */
static int shows(machine *m, const bcir_ecn_handle *h, uint64_t pos, uint64_t end, const char *name) {
  const run *r = &m->run;
  uint64_t number = 0;
  uint32_t i;
  if (h == NULL) return 0;
  if (r->mirror && h->own != NULL) h = h->own;
  pos += lead(pos, h->unit);
  if (h->start != NULL) {
    const spot *from;
    uint64_t units, to;
    if (!number_of(m, &h->start->told, name, &units)) {
      /* Its field is not there, or says what no encoder of the element does. */
      if (m->status != BCIR_ECN_REFUSED) return -1;
      m->status = BCIR_ECN_OK;
      return 0;
    }
    from = spot_of(m, &h->start->told, name);
    if (from == NULL) return -1;
    if (units == 0u || units > MAX_POSITION / h->start->unit) return 0;
    to = from->start + units * h->start->unit;
    if (to < pos) return 0;
    pos = to;
  }
  if (pos >= end || h->position[h->positions - 1u] >= end - pos) return 0;
  for (i = 0; i < h->positions; i++) number = (number << 1) | take(r, pos + h->position[i], 1u);
  for (i = 0; i < h->spans; i++)
    if (h->span[i].low <= number && number <= h->span[i].high) return 1;
  return h->spans == 0u;
}

/* An element that is to be there, with `f->catches` one for which there may be too few bits: then it is none where
 * these are the ones that #OUTER adds, and any others are an element that is damaged. `f->index` is its number. */
static frame *to_try(machine *m, const op_t *op, const bcir_ecn_member *member, uint64_t from, uint64_t pos,
                     uint64_t end, int catches) {
  run *r = &m->run;
  const frame *other;
  frame *f;
  if (catches)
    for (other = r->trying; other != NULL; other = other->tried)
      if (other->op == op && other->pos == pos && other->end == end) {
        refuse(m, op->name, "it is within itself, and no bit stands between");
        return NULL;
      }
  f = push(m, R_PRESENT, op);
  if (f == NULL) return NULL;
  f->member = member;
  f->at = from;
  f->pos = pos;
  f->end = end;
  f->low = m->low;
  f->closings = r->closings;
  f->sums = r->last;
  f->catches = (uint8_t)catches;
  f->tried = r->trying;
  if (catches) r->trying = f;
  return f;
}

static void read_present(machine *m, frame *f) {
  const bcir_ecn_presence *how = f->member == NULL ? NULL : f->member->optional;
  if (f->stage == 0u) {
    frame *made;
    f->stage = 1;
    if (how != NULL && !find_start(m, how->align, how->start, f->at, f->end, how->name, &f->at)) return;
    made = to_read(m, f->member == NULL ? f->op->op : f->op, f->at, f->end);
    if (made != NULL) made->way = f->way;
    return;
  }
  if (how != NULL && how->by.by == BCIR_ECN_BY_CONTAINER && m->pos == f->at) {
    refuse(m, f->op->name, "no bits do not tell that it is there (X.692 22.5.2.11)");
    return;
  }
  m->run.trying = f->tried;
  pop(m);
}

/* What a reader comes back to behind an element that is none: 1 where that is what a refusal means. */
static int is_none(machine *m, frame *f) {
  run *r = &m->run;
  if (!f->catches) return 0;
  r->trying = f->tried;
  if (m->status != BCIR_ECN_REFUSED || !is_repeated(r, f->pos, f->end, &r->whole->fill)) return 0;
  while (r->closings != f->closings) {
    closing *one = r->closings;
    one->of->closed = 0;
    r->closings = one->next;
  }
  r->last = f->sums;
  if (r->last != NULL) {
    r->last->next = NULL;
  } else {
    r->sums = NULL;
  }
  m->low = f->low;
  m->status = BCIR_ECN_OK;
  m->there = 0;
  return 1;
}

/* 23.11.4: whether an optional component is there, and where decoding goes on if it is not: 1 or 0, -1 for neither. */
static int is_there(machine *m, const bcir_ecn_presence *how, const bcir_ecn_align *each, uint64_t pos, uint64_t end,
                    uint64_t *absent) {
  uint64_t units = 1, at = pos;
  int there;
  *absent = pos;
  if (how->align != NULL && !how->align->any) *absent += lead(pos, how->align->unit);
  if (how->start != NULL && !number_of(m, &how->start->told, how->name, &units)) return -1;
  if (how->by.by == BCIR_ECN_BY_POINTER) {
    there = units != 0u;
  } else if (how->by.by == BCIR_ECN_BY_CONTAINER) {
    uint64_t stop;
    if (!end_of(m, &how->by, how->name, end, &stop)) return -1;
    there = *absent < stop;
    if (!there) *absent = stop;
  } else if (how->by.by == BCIR_ECN_BY_HANDLE) {
    there = units != 0u;
    if (there) {
      at = after(each, pos);
      if (how->align != NULL && !how->align->any) at += lead(at, how->align->unit);
      if (how->start != NULL && !find_start(m, how->align, how->start, after(each, pos), end, how->name, &at))
        return -1;
      there = shows(m, how->shown, at, end, how->name);
      if (there < 0) return -1;
    }
  } else {
    scalar got;
    if (!heard(m, &how->by, how->name, &got)) return -1;
    there = got.number != 0u;
  }
  if (*absent > end) {
    refuse(m, how->name, "the encoding ends before it");
    return -1;
  }
  return there;
}

static int leads_nowhere(machine *m, const bcir_ecn_pointer *start, const char *name) {
  uint64_t units;
  if (!number_of(m, &start->told, name, &units)) return 0;
  if (units) return refuse(m, name, "it is absent, and its pointer leads somewhere (X.692 22.3.3.1)");
  return 1;
}

/* A component is absent, behind which the reader goes on at `pos`: the end of the container that tells it ends what is
 * around it, and what points to it, or would point to what encodes it, leads nowhere. */
static int is_absent(machine *m, const bcir_ecn_member *one, uint64_t pos) {
  const bcir_ecn_presence *how = one->optional;
  uint8_t others = m->run.mirror ? BCIR_ECN_DECODERS : BCIR_ECN_ENCODERS;
  uint32_t i;
  if (how != NULL) {
    if (how->by.by == BCIR_ECN_BY_CONTAINER && !close_by(m, &how->by, how->name, pos)) return 0;
    if (how->start != NULL && !leads_nowhere(m, how->start, how->name)) return 0;
  }
  for (i = 0; i < one->gones; i++) {
    const bcir_ecn_gone *g = &one->gone[i];
    if (g->side != others && is_before(&m->run, &g->start->told) && !leads_nowhere(m, g->start, g->name)) return 0;
  }
  return 1;
}

/* Whether an encoder may be the one that sets a component: one of a structure that ECN defines, which is always
 * there. */
static int is_auxiliary(const bcir_ecn_member *one) {
  return !one->given && one->optional == NULL && !one->whole && !one->mapped;
}

/* The mark of a value, until a determinant is found that sets it. An encoder that reads back what it wrote compares it
 * with what it was given, and asks no more than whether that `may` be nothing: it has refused what nothing sets. */
static uint8_t first_mark(const machine *m, int may) {
  return m->run.mirror && may ? BCIR_ECN_SET_BY_ENCODER : 0;
}

/* What is wrong with what a reader has read: CANONICAL-PER has a list in no other order, and no DEFAULT. */
static int too_late(machine *m, const frame *f) {
  return refuse(m, f->late, f->kind == R_LIST ? "its elements are not in the order of their encodings (X.691 22.1)"
                                              : "its DEFAULT is written (X.691 19.5)");
}

/* The value of a component, and what is to be said of it. CANONICAL-PER never writes one that is at its DEFAULT
 * (X.691 19.5): where its bit says that it is there, that is wrong, at once or when all components are read. */
static int put_part(machine *m, frame *f, value_t *made, const bcir_ecn_member *one, int there) {
  const uint8_t canonical = one->mapped ? f->op->of.parts->canonical : 0u;
  int same;
  if (!there || (is_nothing(&m->result) && one->otherwise != NULL)) {
    if (one->otherwise == NULL) return 1;
    store(made, one->otherwise);
    made->mark = BCIR_ECN_BY_DEFAULT;
    return 1;
  }
  store(made, &m->result);
  made->mark = (uint8_t)(first_mark(m, is_auxiliary(one)) | (made->mark & IN_ORDER));
  if (one->otherwise != NULL && (canonical || (m->run.mirror && !mark_of(made)))) {
    same = same_value(m, made, one->otherwise);
    if (same < 0) return fail(m, BCIR_ECN_SCRATCH, one->op->name, "the scratch memory is too small");
    if (same && canonical) f->late = one->op->name;
    if (same && canonical == BCIR_ECN_AT_ONCE) return too_late(m, f);
    if (same && m->run.mirror && !mark_of(made)) made->mark = BCIR_ECN_BY_DEFAULT;
  }
  return 1;
}

/* The bits of PER that say which components are there (X.691 19.2). */
static int take_bitmap(machine *m, frame *f) {
  const bcir_ecn_parts *p = f->op->of.parts;
  uint32_t i;
  f->there = (uint8_t *)passing(m, p->members);
  if (f->there == NULL) return 0;
  for (i = 0; i < p->members; i++) {
    uint32_t part = p->order == NULL ? i : p->order[i];
    f->there[part] = 1;
    if (!p->member[part].mapped) continue;
    if (m->pos >= f->end) return refuse(m, f->op->name, "the encoding ends within its bitmap");
    f->there[part] = (uint8_t)take(&m->run, m->pos, 1u);
    m->pos++;
  }
  return 1;
}

static void read_parts(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_parts *p = op->of.parts;
  if (f->stage == 0u) {
    if (!begin_take(m, f)) return;
    f->made = new_parts(m, NULL, p->members);
    if (f->made == NULL || (p->bitmap && !take_bitmap(m, f))) return;
    f->index = 0;
    f->stage = 1;
  } else {
    int there = m->there;
    if (!there) {
      forget(f->way, f->part);
      if (!is_absent(m, f->member, f->pos)) return;
      m->pos = f->pos;
    }
    if (f->part != NO_PART && !put_part(m, f, &f->made[f->part], f->member, there)) return;
  }
  while (f->index < (uint64_t)p->heads + p->members) {
    const bcir_ecn_head *head = f->index < p->heads ? &p->head[f->index] : NULL;
    const bcir_ecn_member *one;
    uint64_t start = after(p->each, m->pos);
    frame *made = NULL;
    f->part = NO_PART;
    if (head == NULL) {
      f->part = (uint32_t)(f->index - p->heads);
      if (p->order != NULL) f->part = p->order[f->part];
    }
    one = head == NULL ? &p->member[f->part] : &head->member;
    f->member = one;
    f->index++;
    if (p->bitmap && head == NULL && !f->there[f->part]) {
      if (!is_absent(m, one, m->pos) || !put_part(m, f, &f->made[f->part], one, 0)) return;
      continue;
    }
    if (one->optional == NULL) {
      if (start > f->end) {
        refuse(m, one->op->name, "the encoding ends before it");
        return;
      }
      made = to_read(m, one->op, start, f->end);
      if (made != NULL && head == NULL && is_auxiliary(one)) made->cell = &f->made[f->part];
      if (made != NULL) made->uncounted = p->as_one;
    } else {
      int there = is_there(m, one->optional, p->each, m->pos, f->end, &f->pos), catches;
      if (there < 0) return;
      catches = is_padding(m, &one->optional->by, f->pos, f->end);
      if (there && catches && m->run.outer.closed) {
        there = 0;
        forget(f->way, f->part);
      }
      if (!there) {
        if (!is_absent(m, one, f->pos) || !put_part(m, f, &f->made[f->part], one, 0)) return;
        m->pos = f->pos;
        continue;
      }
      made = to_try(m, one->op, one, start, f->pos, f->end, catches);
    }
    if (made == NULL) return;
    if (head == NULL) {
      further(m, f->way, f->part, &made->way);
    } else {
      made->way = (way *)passing(m, sizeof *made->way);
      if (made->way == NULL) return;
      made->way->next = NULL;
      made->way->there = m->run.env[head->key - 1u];
      made->way->want = head->want;
    }
    return;
  }
  if (f->late != NULL) {
    too_late(m, f);
    return;
  }
  m->result = group(BCIR_ECN_PARTS, p->members, f->made);
  finish_take(m, f);
}

/* 23.1, X.691 23: which alternative is there, and the value of that. */
static void read_chosen(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_chosen *c = op->of.chosen;
  if (f->stage == 0u) {
    uint64_t number = 0, pos = f->at;
    uint32_t i = 0;
    frame *made;
    if (c->by.by == BCIR_ECN_BY_HANDLE) {
      uint32_t here = 0, one;
      for (one = 0; one < c->parts.members; one++) {
        int is = shows(m, c->parts.member[one].shown, pos, f->end, op->name);
        if (is < 0) return;
        if (is) {
          here++;
          i = one;
        }
      }
      if (here != 1u) {
        refuse(m, op->name, here ? "more than one handle tells its alternative (X.692 21.6.7, 22.6.4.4)"
                                 : "no handle tells its alternative (X.692 21.6.7, 22.6.4.4)");
        return;
      }
    } else {
      if (c->by.by == 0u) {
        m->pos = pos;
        if (pos > f->end || !take_ranged(m, c->aligned, f->end, c->parts.members - 1u, &number, op->name)) {
          if (m->status == BCIR_ECN_OK) refuse(m, op->name, "the encoding ends within it");
          return;
        }
        pos = m->pos;
      } else if (!number_of(m, &c->by, op->name, &number)) {
        return;
      }
      if (number >= c->parts.members) {
        refuse(m, op->name, "there is no alternative with its number");
        return;
      }
      i = c->parts.order == NULL ? (uint32_t)number : c->parts.order[(size_t)number];
    }
    f->part = i;
    f->stage = 1;
    f->cell = (value_t *)several(m, 1u, sizeof *f->cell);
    if (f->cell == NULL || !enter_within(m, f, f->way)) return;
    made = to_read(m, c->parts.member[i].op, pos, f->end);
    if (made == NULL) return;
    made->cell = f->cell;
    made->uncounted = c->parts.as_one;
    further(m, f->way, i, &made->way);
    return;
  }
  leave_within(m, f);
  *f->cell = m->result;
  f->cell->mark = (uint8_t)(first_mark(m, 1) | (f->cell->mark & IN_ORDER));
  f->cell->next = NULL;
  m->result = group(BCIR_ECN_CHOSEN, f->part, f->cell);
  pop(m);
}

/* Up to 32 bits of an element by itself, from the `i`th on: those before the first octet that PER aligned in it, zeros
 * up to an octet, the others, and zeros behind the last. */
static uint64_t span_bits(const run *r, const span *s, uint64_t i, unsigned size) {
  uint64_t head = s->loose - s->start, body = head + lead(head, 8u), out = 0;
  while (size) {
    uint64_t left = size, at = 0;
    unsigned some;
    int there = 0;
    if (i < head) {
      left = head - i;
      at = s->start + i;
      there = 1;
    } else if (i < body) {
      left = body - i;
    } else if (i - body < s->end - s->lined) {
      left = s->end - s->lined - (i - body);
      at = s->lined + (i - body);
      there = 1;
    }
    some = left < size ? (unsigned)left : size;
    out = (out << some) | (there ? take(r, at, some) : 0u);
    i += some;
    size -= some;
  }
  return out;
}

/* Whether an element stands behind another one in the order of X.691 22.1, as `is_behind` says it of a writer's. */
static int span_behind(const run *r, const span *one, const span *other) {
  uint64_t head = one->loose - one->start, size = head + lead(head, 8u) + (one->end - one->lined), i;
  for (i = 0; i < size; i += 32u) {
    uint64_t mine = span_bits(r, one, i, 32u), its = span_bits(r, other, i, 32u);
    if (mine != its) return mine > its;
  }
  return 0;
}

/* 23.14, X.691 20: the elements up to the one behind which the list ends. */
static void read_list(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_list *l = op->of.list;
  int more = 1;
  if (f->stage == 0u) {
    if (!begin_take(m, f)) return;
    if (l->ends == BCIR_ECN_ENDS_BY_COUNT && !counted(m, op, l, &f->count)) return;
    f->index = 0;
    f->left = 0;
    f->small = 0;
    f->more = l->ends == BCIR_ECN_ENDS_BY_PER;
    f->made = NULL;
    f->stage = 1;
    if (l->sorted) {
      f->sorted.span = (span *)passing(m, 2u * sizeof *f->sorted.span);
      if (f->sorted.span == NULL) return;
      f->lined = 0;
      f->tried = m->run.sorting;
      m->run.sorting = f;
    }
  } else if (!m->there) {
    m->pos = f->pos;
    more = 0;
  } else {
    if (l->ends == BCIR_ECN_ENDS_BY_SPACE && m->pos == f->pos) {
      refuse(m, op->name, "the end of its space does not tell elements of no bits");
      return;
    }
    *f->cell = m->result;
    f->cell->mark = (uint8_t)(first_mark(m, 1) | (f->cell->mark & IN_ORDER));
    f->cell->next = NULL;
    if (f->made == NULL) {
      f->made = f->cell;
    } else {
      f->last_made->next = f->cell;
    }
    f->last_made = f->cell;
    if (l->sorted) { /* X.691 22.1, which is said once all of them are read, as the Python rail says it */
      span *here = &f->sorted.span[1];
      here->end = m->pos;
      if (!f->lined) here->loose = here->lined = here->end;
      if (f->index > 0u && span_behind(&m->run, &f->sorted.span[0], here)) f->late = op->name;
      f->sorted.span[0] = *here;
    }
    f->index++;
    f->left--;
    if (l->flag != NULL) {
      scalar got;
      if (!heard(m, l->flag, op->name, &got)) return;
      more = got.number != 0u;
    }
  }
  while (f->left == 0u && f->more)
    if (!take_length(m, l->aligned, f->end, l->low, l->high, is_short(l->most, l->high), &f->left, &f->more,
                     &f->small, op->name))
      return;
  if (l->ends == BCIR_ECN_ENDS_BY_COUNT) f->left = f->count - f->index;
  if (l->ends != BCIR_ECN_ENDS_BY_COUNT && l->ends != BCIR_ECN_ENDS_BY_PER) f->left = 1;
  if (more && f->left > 0u) {
    uint64_t at = m->pos, start = after(l->each, at);
    int another = l->ends != BCIR_ECN_ENDS_BY_SPACE || at < f->last;
    if (l->ends == BCIR_ECN_ENDS_BY_HANDLE) another = shows(m, l->shown, start, f->end, op->name);
    if (another < 0) return;
    if (l->pattern.size && at <= f->end && l->pattern.size <= f->end - at &&
        is_repeated(&m->run, at, at + l->pattern.size, &l->pattern)) {
      m->pos = at + l->pattern.size;
    } else if (another) {
      int catches = is_padding(m, op->box == NULL ? NULL : op->box->told, at, f->end), none;
      const char *wrong = NULL;
      if (start > f->end) wrong = "the encoding ends within it";
      if (l->ends != BCIR_ECN_ENDS_BY_PER && l->most && f->index == l->high)
        wrong = "more elements than the bounds of its class have";
      none = catches && (m->run.outer.closed ||
                         (wrong != NULL && is_repeated(&m->run, at, f->end, &m->run.whole->fill)));
      forget(f->way, 0u);
      f->pos = at;
      if (!none) {
        frame *made;
        if (wrong != NULL) {
          refuse(m, op->name, wrong);
          return;
        }
        f->cell = (value_t *)several(m, 1u, sizeof *f->cell);
        if (f->cell == NULL) return;
        if (l->sorted) {
          f->sorted.span[1].start = at;
          f->lined = 0;
        }
        made = catches ? to_try(m, op, NULL, start, at, f->end, 1) : to_read(m, op->op, start, f->end);
        if (made == NULL) return;
        made->cell = f->cell;
        further(m, f->way, 0u, &made->way);
        return;
      }
    }
  }
  if (!hold_count(m, l, f->index, op->name)) return;
  if (f->late != NULL) {
    too_late(m, f);
    return;
  }
  m->result = group(BCIR_ECN_LIST, (size_t)f->index, f->made);
  if (l->sorted) {
    m->run.sorting = f->tried;
    if (m->run.mirror) m->result.mark = IN_ORDER;
  }
  finish_take(m, f);
}

/* --- a decoder: elements, and one operation around another -------------------------------------------------------- */

/* What an operation has for a value at `pos`, for the element at work. What is made of elements, and what is done with
 * the value afterwards, is left to frames. */
static void read_op(machine *m, const op_t *op, uint64_t pos, uint64_t end, way *of) {
  for (;;) {
    uint64_t at = pos;
    uint8_t kind = 0;
    frame *f;
    if (op->place != NULL && !find_start(m, op->place->align, op->place->start, pos, end, op->name, &at)) return;
    m->run.here->start = at;
    switch (op->kind) {
    case BCIR_ECN_OP_NUMBER:
      read_number_op(m, op, at, end);
      return;
    case BCIR_ECN_OP_BLANK:
      read_blank(m, op, at, end);
      return;
    case BCIR_ECN_OP_TRUTH:
      read_truth(m, op, at, end);
      return;
    case BCIR_ECN_OP_CHECKSUM:
      read_checksum(m, op, at, end);
      return;
    case BCIR_ECN_OP_PER:
      read_per(m, op, at, end);
      return;
    case BCIR_ECN_OP_HELD:
      pos = at;
      op = op->op;
      break;
    case BCIR_ECN_OP_BOTH:
      op = m->run.mirror ? op->op : op->with;
      break;
    case BCIR_ECN_OP_STRING:
      kind = R_STRING;
      break;
    case BCIR_ECN_OP_PARTS:
      kind = R_PARTS;
      break;
    case BCIR_ECN_OP_CHOSEN:
      kind = R_CHOSEN;
      break;
    case BCIR_ECN_OP_LIST:
      kind = R_LIST;
      break;
    case BCIR_ECN_OP_TAGGED:
      kind = R_TAGGED;
      break;
    case BCIR_ECN_OP_REPLACED:
      kind = R_REPLACED;
      break;
    case BCIR_ECN_OP_MAPPED:
      kind = R_MAPPED;
      break;
    case BCIR_ECN_OP_CONTAINING:
      kind = R_CONTENTS;
      break;
    default:
      fail(m, BCIR_ECN_ARG, op->name, "the tables have an operation that there is not");
      return;
    }
    if (kind == 0u) continue;
    f = push(m, kind, op);
    if (f == NULL) return;
    f->way = of;
    f->pos = pos;
    f->at = at;
    f->end = end;
    return;
  }
}

static void read_element(machine *m, frame *f) {
  run *r = &m->run;
  spot *here = &f->spot;
  const way *w;
  if (f->stage != 0u) {
    r->here->value = scalar_of(&m->result);
    r->here->done = 1;
    m->begun = r->here->start;
    r->here = f->here;
    if (m->pos == f->pos && !f->uncounted && !count_empty(m, 1u, f->op->name)) return;
    m->there = 1;
    pop(m);
    return;
  }
  f->stage = 1;
  r->count++;
  /* What the outermost structure that asks for it has room for lasts as long as anybody does. */
  for (w = f->way; w != NULL; w = w->next)
    if (w->want->used) here = &w->there[w->want->first].own;
  begin_spot(here, f->pos);
  here->cell = f->cell;
  for (w = f->way; w != NULL; w = w->next)
    if (w->want->used) w->there[w->want->first].at = here;
  r->here = here;
  read_op(m, f->op, f->pos, f->end, f->way);
}

static void read_tagged(machine *m, frame *f) {
  if (f->stage == 0u) {
    f->stage = 1;
    to_read(m, f->op->with, f->pos, f->end);
    return;
  }
  if (f->stage == 1u) {
    f->stage = 2;
    f->at = m->begun;
    read_op(m, f->op->op, m->pos, f->end, f->way);
    return;
  }
  m->run.here->start = f->at;
  pop(m);
}

/* What stands in the place of an element, and then this. */
static void read_replaced(machine *m, frame *f) {
  if (f->stage == 0u) {
    way *of;
    f->stage = 1;
    if (way_of_flag(m, f->op, &of)) read_op(m, f->op->op, f->pos, f->end, of);
    return;
  }
  if (inner_value(m, f->op, &m->result)) pop(m);
}

static void read_mapped(machine *m, frame *f) {
  if (f->stage == 0u) {
    f->stage = 1;
    read_op(m, f->op->op, f->pos, f->end, NULL);
    return;
  }
  if (mapped_back(m, f->op, &m->result)) pop(m);
}

/* --- a decoder: a complete encoding (25) -------------------------------------------------------------------------- */

static frame *to_read_whole(machine *m, const bcir_ecn_whole *whole, const uint8_t *bits, uint64_t have,
                            uint8_t mirror) {
  frame *f = push(m, R_WHOLE, whole->op);
  run *r = &m->run;
  uint16_t i;
  if (f == NULL) return NULL;
  f->whole = whole;
  f->saved = (run *)passing(m, sizeof *f->saved);
  if (f->saved == NULL) return NULL;
  *f->saved = *r;
  f->entered = 1;
  r->env = (slot **)passing(m, m->keys * sizeof *r->env);
  if (r->env == NULL) return NULL;
  for (i = 0; i < m->keys; i++) r->env[i] = NULL;
  r->whole = whole;
  r->count = 0;
  begin_spot(&r->outer, 0u);
  r->outer.bounded = 1;
  r->outer.end = have;
  r->here = NULL;
  r->sums = NULL;
  r->last = NULL;
  r->spare = NULL;
  r->out = NULL;
  r->room = 0;
  r->turn = 0;
  r->in.bits = bits;
  r->in.base = 0;
  r->in.have = have;
  r->mirror = mirror;
  r->trying = NULL;
  r->closings = NULL;
  r->sorting = NULL;
  return f;
}

static void read_whole(machine *m, frame *f) {
  const bcir_ecn_whole *whole = f->whole;
  run *r = &m->run;
  uint64_t used, filled;
  frame *made;
  if (f->stage == 0u) {
    f->stage = 1;
    if (whole->reversal) {
      if (r->in.have % whole->unit) {
        refuse(m, f->op->name, "its bits are no whole number of units (X.692 22.12.3.1)");
        return;
      }
      if (!turn(m, whole->unit, whole->reversal, 0u, r->in.have)) return;
    }
    made = to_read(m, whole->op, 0u, r->in.have);
    if (made != NULL) made->uncounted = f->uncounted;
    return;
  }
  used = m->pos;
  if (!ended(m, &r->outer, f->op->name, used)) return;
  if (r->sums != NULL && ((whole->reversal && !none_turned(m, NULL)) || !sums_of(m, r->in.bits, NULL, used))) return;
  filled = whole_size(whole, used);
  if (filled > r->in.have) {
    refuse(m, f->op->name, "the encoding ends within its padding (X.692 25.2.3)");
    return;
  }
  if (whole->strict)
    for (; used < filled; used++)
      if (take(r, used, 1u)) {
        refuse(m, f->op->name, "its padding has a bit that is no zero (X.691 11.1)");
        return;
      }
  m->pos = filled;
  leave_run(m, f);
  pop(m);
}

/* 22.11: a string, and then what it contains. */
static void read_contents(machine *m, frame *f) {
  const op_t *op = f->op;
  const bcir_ecn_contents *c = op->of.contents;
  frame *made;
  if (f->stage == 0u) {
    f->stage = 1;
    read_op(m, op->op, f->pos, f->end, f->way);
    return;
  }
  if (f->stage == 1u) {
    f->stage = 2;
    f->at = m->pos;
    f->count = c->octets ? 8u * (uint64_t)m->result.count : m->result.count;
    made = to_read_whole(m, c->whole, m->result.of.octets, f->count, m->run.mirror);
    if (made != NULL) made->uncounted = c->as_one;
    return;
  }
  if (m->pos < f->count && !c->whole->ignore) {
    refuse(m, op->name, "bits stand behind what it contains (X.692 25.3.5)");
    return;
  }
  m->pos = f->at;
  pop(m);
}

/* --- one step after the other ------------------------------------------------------------------------------------- */

static void step(machine *m, frame *f) {
  switch (f->kind) {
  case W_ELEMENT:
    write_element(m, f);
    break;
  case W_HANDLE:
    exhibits(m, f->op, f->at, m->pos);
    pop(m);
    break;
  case W_TAGGED:
    write_tagged(m, f);
    break;
  case W_CONTENTS:
    write_contents(m, f);
    break;
  case W_PARTS:
    write_parts(m, f);
    break;
  case W_CHOSEN:
    write_chosen(m, f);
    break;
  case W_LIST:
    write_list(m, f);
    break;
  case W_WHOLE:
    write_whole(m, f);
    break;
  case R_ELEMENT:
    read_element(m, f);
    break;
  case R_TAGGED:
    read_tagged(m, f);
    break;
  case R_REPLACED:
    read_replaced(m, f);
    break;
  case R_MAPPED:
    read_mapped(m, f);
    break;
  case R_CONTENTS:
    read_contents(m, f);
    break;
  case R_STRING:
    if (begin_take(m, f)) read_items(m, f);
    break;
  case R_PARTS:
    read_parts(m, f);
    break;
  case R_CHOSEN:
    read_chosen(m, f);
    break;
  case R_LIST:
    read_list(m, f);
    break;
  case R_PRESENT:
    read_present(m, f);
    break;
  default:
    read_whole(m, f);
    break;
  }
}

/* The topmost frame ends as something in it is wrong, unless this is an answer to it. */
static void undo(machine *m, frame *f) {
  run *r = &m->run;
  leave_within(m, f);
  if (f->turned) r->in = f->in;
  if (f->kind == W_WHOLE || f->kind == R_WHOLE) leave_run(m, f);
  if (f->kind == R_LIST && f->sorted.span != NULL) r->sorting = f->tried;
  /* What was wrong before a number of more than 64 bits is wrong all the same. */
  if (f->late != NULL && m->status == BCIR_ECN_RANGE) too_late(m, f);
  if (f->kind == R_ELEMENT && f->stage) r->here = f->here;
  if (f->kind == W_ELEMENT && f->catches && complained(m)) { /* it takes no bits as yet */
    m->pos = f->pos;
    return;
  }
  if (f->kind == R_PRESENT) is_none(m, f);
  pop(m);
}

static int go(machine *m) {
  while (m->top != NULL) {
    if (m->status != BCIR_ECN_OK) {
      undo(m, m->top);
    } else {
      step(m, m->top);
    }
  }
  return m->status;
}

/* --- the two ways ------------------------------------------------------------------------------------------------- */

/* The machine stands at the beginning of the memory that it works in. */
static machine *begin(const bcir_ecn_codec *codec, void *scratch, size_t size) {
  unsigned char *at = (unsigned char *)scratch;
  size_t skip = (8u - (size_t)((uintptr_t)scratch % 8u)) % 8u;
  machine *m;
  uint16_t i;
  if (size < skip || size - skip < sizeof *m) return NULL;
  m = (machine *)(void *)(at + skip);
  clear(m, sizeof *m);
  m->arena = at + skip;
  m->high = (size - skip) & ~(size_t)7u;
  m->low = (sizeof *m + 7u) & ~(size_t)7u;
  if (m->low > m->high) return NULL;
  m->keys = codec->keys;
  m->most = MAX_EMPTY;
  m->open = (uint16_t *)lasting(m, codec->withins * sizeof *m->open);
  if (m->open == NULL) return NULL;
  for (i = 0; i < codec->withins; i++) m->open[i] = 0;
  return m;
}

static uint64_t bits_of(size_t octets) {
  return octets > (size_t)(MAX_POSITION / 8u) ? MAX_POSITION : 8u * (uint64_t)octets;
}

/* How it ended, the machine being NULL where the memory has no room for it. */
static bcir_ecn_status say_why(const machine *m, bcir_ecn_why *why) {
  if (why != NULL && (m == NULL || m->status != BCIR_ECN_OK)) {
    why->where = m == NULL ? NULL : m->where;
    why->what = m == NULL ? "the scratch memory is too small" : m->what;
  }
  return m == NULL ? BCIR_ECN_SCRATCH : (bcir_ecn_status)m->status;
}

/* --- how much scratch memory is enough ---------------------------------------------------------------------------- */

/* The generator counts what the tables make this runtime take (`cgen_ecn_codec._Needs`), with these sizes for its
 * records. None is greater here, whatever the machine: a greater one does not compile. */
typedef char frame_is_counted[sizeof(frame) <= 456u ? 1 : -1];
typedef char value_is_counted[sizeof(value_t) <= 32u ? 1 : -1];
typedef char run_is_counted[sizeof(run) <= 336u ? 1 : -1];
typedef char node_is_counted[sizeof(node) <= 184u ? 1 : -1];
typedef char slot_is_counted[sizeof(slot) <= 96u ? 1 : -1];
typedef char way_is_counted[sizeof(way) <= 24u ? 1 : -1];
typedef char pointer_is_counted[sizeof(void *) <= 8u ? 1 : -1];
typedef char others_are_counted[sizeof(pair) <= 96u && sizeof(within) <= 96u && sizeof(inside) <= 96u &&
                                sizeof(standing) <= 96u && sizeof(closing) <= 96u && sizeof(sum) <= 96u &&
                                sizeof(alone) <= 96u && 2u * sizeof(span) <= 96u ? 1 : -1];

/* A sum and a product that stop at the greatest number. */
static uint64_t and_more(uint64_t a, uint64_t b) {
  return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

static uint64_t times(uint64_t a, uint64_t b) {
  return a != 0u && b > UINT64_MAX / a ? UINT64_MAX : a * b;
}

/* What every call takes: this machine where the memory begins an octet of eight, the levels of what may stand within
 * itself, and what is at work at once where a structure stands within itself `levels` times. */
static uint64_t at_once(const bcir_ecn_codec *codec, uint64_t levels) {
  const bcir_ecn_needs *n = codec->needs;
  uint64_t fixed = ((sizeof(machine) + 7u) & ~(size_t)7u) + 16u;
  fixed += (codec->withins * sizeof(uint16_t) + 7u) & ~(size_t)7u;
  return and_more(and_more(fixed, n->deep), times(n->again, levels + 1u));
}

static size_t told(uint64_t octets) {
  return octets > SIZE_MAX ? SIZE_MAX : (size_t)octets;
}

/* How many elements without bits a message may have by a caller's bounds: never more than by the runtime's. */
static uint32_t most_empty(const bcir_ecn_bounds *bounds) {
  return bounds == NULL || bounds->empty > MAX_EMPTY ? MAX_EMPTY : bounds->empty;
}

size_t bcir_ecn_decode_scratch_within(const bcir_ecn_codec *codec, const bcir_ecn_bounds *bounds, size_t size) {
  const bcir_ecn_needs *n = codec == NULL ? NULL : codec->needs;
  uint64_t levels = MAX_LEVELS, total;
  if (n == NULL) return 0;
  if (n->lap != 0u && bits_of(size) / n->lap < levels) levels = bits_of(size) / n->lap;
  total = and_more(at_once(codec, levels), and_more(n->read, times(n->read_each, size)));
  return told(and_more(total, times(n->read_empty, (uint64_t)most_empty(bounds) + 1u)));
}

size_t bcir_ecn_decode_scratch(const bcir_ecn_codec *codec, size_t size) {
  return bcir_ecn_decode_scratch_within(codec, NULL, size);
}

size_t bcir_ecn_encode_scratch(const bcir_ecn_codec *codec, size_t values, size_t capacity) {
  const bcir_ecn_needs *n = codec == NULL ? NULL : codec->needs;
  uint64_t total;
  if (n == NULL) return 0;
  total = and_more(at_once(codec, values < MAX_LEVELS ? values : MAX_LEVELS), n->write);
  return told(and_more(total, and_more(times(n->write_each, values), times(n->write_octet, capacity))));
}

bcir_ecn_status bcir_ecn_encode(const bcir_ecn_codec *codec, const bcir_ecn_value *value, uint8_t *out,
                                size_t capacity, uint64_t *bits, void *scratch, size_t size, bcir_ecn_why *why) {
  machine *m;
  if (why != NULL) {
    why->where = NULL;
    why->what = NULL;
  }
  if (bits != NULL) *bits = 0;
  if (codec == NULL || value == NULL || bits == NULL || scratch == NULL || (out == NULL && capacity > 0u))
    return BCIR_ECN_ARG;
  m = begin(codec, scratch, size);
  if (m == NULL) return say_why(m, why);
  to_write_whole(m, codec->whole, value, capacity > 0u ? out : NULL, bits_of(capacity));
  if (go(m) == BCIR_ECN_OK || m->status == BCIR_ECN_CAPACITY) *bits = m->pos;
  return say_why(m, why);
}

bcir_ecn_status bcir_ecn_decode(const bcir_ecn_codec *codec, const uint8_t *data, size_t size,
                                const bcir_ecn_value **value, uint64_t *bits, void *scratch, size_t room,
                                bcir_ecn_why *why) {
  return bcir_ecn_decode_within(codec, NULL, data, size, value, bits, scratch, room, why);
}

bcir_ecn_status bcir_ecn_decode_within(const bcir_ecn_codec *codec, const bcir_ecn_bounds *bounds, const uint8_t *data,
                                       size_t size, const bcir_ecn_value **value, uint64_t *bits, void *scratch,
                                       size_t room, bcir_ecn_why *why) {
  machine *m;
  value_t *made;
  if (why != NULL) {
    why->where = NULL;
    why->what = NULL;
  }
  if (bits != NULL) *bits = 0;
  if (value != NULL) *value = NULL;
  if (codec == NULL || value == NULL || bits == NULL || scratch == NULL || (data == NULL && size > 0u))
    return BCIR_ECN_ARG;
  m = begin(codec, scratch, room);
  if (m == NULL) return say_why(m, why);
  m->most = most_empty(bounds);
  to_read_whole(m, codec->whole, data, bits_of(size), 0);
  if (go(m) == BCIR_ECN_OK) {
    made = (value_t *)lasting(m, sizeof *made);
    if (made != NULL) {
      *made = m->result;
      made->next = NULL;
      *value = made;
      *bits = m->pos;
    }
  }
  return say_why(m, why);
}
