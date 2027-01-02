/*===- bcir_ecn_codec.h - encoders and decoders by X.692, from tables that a generator writes ------------------===
 *
 * What `bcir/asn1/ecn_codec.py` does with the plan of a specification (Rec. ITU-T X.692 (02/2021)), for the plans that
 * `bcir/asn1/cgen_ecn_codec.py` can write as tables: one `bcir_ecn_codec` for a structure and the objects that encode
 * it. The tables hold all that the specification alone decides; the two functions below go through them with a value or
 * with the bits of a message, by the same rules as the Python one, clause by clause.
 *
 * Freestanding: <stddef.h> and <stdint.h> only. Nothing is allocated, and nothing calls itself: what is at work stands
 * in the caller's scratch memory, what lasts at its lower end and what passes at its upper one, and the two ends never
 * cross (BCIR_ECN_SCRATCH). How much of it is enough, `bcir_ecn_decode_scratch` and `bcir_ecn_encode_scratch` tell
 * ahead of a call. A message can cost only what `ecn_codec.py` says: no size, count or pointer in it is believed
 * beyond its last bit; what takes no bits is counted for the whole message; structures stand within themselves only
 * as deep as every rail of BCIR has it; and a field that says how many units an encoder's option is to have gets no
 * more than 2^24 bits (BCIR_ECN_BOUND for all three).
 *
 * Two boundaries are the runtime's own. Integers have 64 bits here, and those of the clauses have no end: a number
 * beyond them is BCIR_ECN_RANGE, never a wrong one, and so is a value of more than 64 bits, octets or characters that a
 * list of transforms is to work on. And what a string contains (X.682 11) is given and told as its own value, where the
 * Python rail has the octets of its encoding.
 *
 * The four sets of PER (X.691) are in the tables by their variant and their rules. Where the ALIGNED variant has an
 * octet begin, an encoder writes zeros up to it, and a decoder takes no other bit there (11.1.4). By CANONICAL-PER the
 * elements of a SET OF stand in the order of their encodings (22.1): an encoder makes each of them by itself in the
 * scratch memory and puts them in order, and a decoder refuses another order. No component is there at its DEFAULT
 * (19.5), which a decoder refuses too. A set is told in the order in which it was read.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_ECN_CODEC_H
#define BCIR_ECN_CODEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_ecn_status {
  BCIR_ECN_OK = 0,
  BCIR_ECN_REFUSED = 1,  /* the value has no encoding, or the bits are none: `where` and `what` say why */
  BCIR_ECN_CAPACITY = 2, /* the encoding is longer than the octets that there is room for; how long, `bits` says */
  BCIR_ECN_SCRATCH = 3,  /* the scratch memory is too small */
  BCIR_ECN_BOUND = 4,    /* a bound of BCIR's own on what one message may cost */
  BCIR_ECN_RANGE = 5,    /* a number of more than 64 bits, or more than 64 elements for a transform */
  BCIR_ECN_ARG = 6       /* no codec, no value, or no memory where there has to be some */
} bcir_ecn_status;

/* --- values ------------------------------------------------------------------------------------------------------- */

enum {
  BCIR_ECN_NOTHING = 0, /* no value: of a component that is absent, or that the encoder has to set */
  BCIR_ECN_NULL = 1,
  BCIR_ECN_INTEGER = 2, /* `number`; the number of an item of an enumeration as well */
  BCIR_ECN_BOOLEAN = 3, /* `number`, 0 or 1 */
  BCIR_ECN_BITS = 4,    /* `count` bits, the first one the most significant of the first of `octets` */
  BCIR_ECN_OCTETS = 5,  /* `count` octets */
  BCIR_ECN_TEXT = 6,    /* `count` characters by their numbers in ISO/IEC 10646 */
  BCIR_ECN_LIST = 7,    /* `count` elements from `first` on, each leading to the `next` one */
  BCIR_ECN_PARTS = 8,   /* the components of a structure, one value for each in the order of the text, NOTHING too */
  BCIR_ECN_CHOSEN = 9   /* the alternative number `count` in the order of the text, whose value is `first` */
};

/* What a decoder says of a component beside its value: that the encoding did not have it, whose DEFAULT it is, or that
 * nobody has to give it one, as an encoder of the same message sets it. */
enum { BCIR_ECN_BY_DEFAULT = 1, BCIR_ECN_SET_BY_ENCODER = 2 };

typedef struct bcir_ecn_value bcir_ecn_value;
struct bcir_ecn_value {
  uint8_t form;
  uint8_t mark;
  size_t count;
  union {
    int64_t number;
    const uint8_t *octets;
    const uint32_t *text;
    const bcir_ecn_value *first;
  } of;
  const bcir_ecn_value *next; /* the next one of `count` in its list or structure; that of the last is not looked at */
};

/* --- the tables -------------------------------------------------------------------------------------------------- *
 *
 * A generator writes them, and nobody else needs to know them. What stands for nothing is NULL, or 0 of a number. */

typedef struct bcir_ecn_bits { /* bits, the first one the most significant of the first octet */
  const uint8_t *octets;
  uint32_t size;
} bcir_ecn_bits;

typedef struct bcir_ecn_range {
  int64_t low, high;
} bcir_ecn_range;

typedef struct bcir_ecn_span {
  uint64_t low, high;
} bcir_ecn_span;

/* Transforms (24). A pair is what a mapping has: the number, the character or the bits that it is from, `size` of them,
 * and what it is to. For TRUE-IS and FALSE-IS, `to` is 1 or 0. */
typedef struct bcir_ecn_pair {
  int64_t low, high;
  uint64_t to;
  uint8_t size, to_size;
} bcir_ecn_pair;

enum {
  BCIR_ECN_T_ADD = 0,
  BCIR_ECN_T_MULTIPLY,
  BCIR_ECN_T_DIVIDE, /* towards zero */
  BCIR_ECN_T_NEGATE,
  BCIR_ECN_T_MODULO,
  BCIR_ECN_T_MAP,          /* a number by the first pair that has it */
  BCIR_ECN_T_NOT,
  BCIR_ECN_T_TRUTH_TO_INT, /* TRUE is `number`, 0 or 1, and FALSE is the other one of these */
  BCIR_ECN_T_INT_TO_TRUTH,
  BCIR_ECN_T_INT_TO_TEXT,  /* decimal digits, `size` characters at least by the character `pad` before them */
  BCIR_ECN_T_INT_TO_BITS,  /* `size` bits, the fewest for 0; `flag` for two's complement */
  BCIR_ECN_T_BITS_TO_INT,
  BCIR_ECN_T_LISTED,       /* a character, a bit or some bits by the pair that has them */
  BCIR_ECN_T_CHAR_TO_BITS, /* the number of a character that is no more than `number` */
  BCIR_ECN_T_BITS_TO_CHAR,
  BCIR_ECN_T_SPLIT,        /* bits into elements of `size` of them */
  BCIR_ECN_T_JOIN          /* and elements into the bits of all */
};

typedef struct bcir_ecn_step {
  uint8_t op;
  uint8_t flag; /* two's complement; "+" before a number; which of TRUE (1) and FALSE (2) have pairs; for a list,
                 * whether it is one of characters, */
  uint8_t text; /* and whether what they are mapped to are characters */
  uint32_t pad, size, count;
  int64_t number;
  const bcir_ecn_pair *pair;
} bcir_ecn_step;

typedef struct bcir_ecn_chain {
  const bcir_ecn_step *step;
  uint8_t count;
  uint8_t reversible;
} bcir_ecn_chain;

/* What tells an end, a presence, an alternative or a number of unused bits (21.3 to 21.7), and where: `key` is the
 * number of the structure whose component it is, `slot` the one of that component among those that something asks for;
 * `key` 0 is the whole encoding. */
enum {
  BCIR_ECN_BY_FIELD_SET = 1,
  BCIR_ECN_BY_FIELD_USED,
  BCIR_ECN_BY_CONTAINER,
  BCIR_ECN_BY_HANDLE,
  BCIR_ECN_BY_POINTER
};

typedef struct bcir_ecn_told {
  uint8_t by;
  uint8_t form; /* that of the field's values: INTEGER, BOOLEAN, BITS or TEXT */
  uint8_t sets; /* whether an encoder gives the field its value for this */
  uint16_t key, slot;
  const bcir_ecn_chain *chain;
} bcir_ecn_told;

/* The components of a structure that something asks for, as the numbers of the parts lead to them. Those beneath one,
 * itself among them, have the slots from `first` on, `slots` of them. */
typedef struct bcir_ecn_want bcir_ecn_want;
typedef struct bcir_ecn_way {
  uint32_t part;
  const bcir_ecn_want *want;
} bcir_ecn_way;
struct bcir_ecn_want {
  uint16_t first, slots;
  uint8_t used; /* whether the slot `first` is its own */
  uint16_t ways;
  const bcir_ecn_way *way;
};

/* A structure that is there while a constructor is at work: `want` is NULL where it does not begin with that. */
typedef struct bcir_ecn_frame {
  uint16_t key, slots;
  const bcir_ecn_want *want;
} bcir_ecn_frame;

typedef struct bcir_ecn_align { /* 22.2 */
  uint32_t unit;
  uint8_t any;
  bcir_ecn_bits fill;
} bcir_ecn_align;

typedef struct bcir_ecn_pointer { /* 22.3 */
  bcir_ecn_told told;
  uint32_t unit;
} bcir_ecn_pointer;

/* 22.9: the positions of a handle's bits, and the numbers that they make; without spans any (`tag:any`). Where
 * something is told by it, the element that shows it stands behind an alignment to `unit`, or where the pointer `start`
 * leads; `own` is where an encoder has it that reads what it wrote, if a decoder is to look for it elsewhere (17.6). */
typedef struct bcir_ecn_handle bcir_ecn_handle;
struct bcir_ecn_handle {
  const uint32_t *position;
  const bcir_ecn_span *span;
  uint32_t positions, spans, unit;
  const bcir_ecn_pointer *start;
  const bcir_ecn_handle *own;
};

typedef struct bcir_ecn_place {
  const bcir_ecn_align *align;
  const bcir_ecn_pointer *start;
  const bcir_ecn_handle *handle;
} bcir_ecn_place;

typedef struct bcir_ecn_pads { /* 22.8 */
  uint8_t left;
  uint32_t aside;
  bcir_ecn_bits before, behind;
  const bcir_ecn_told *unused;
} bcir_ecn_pads;

enum { /* 22.12 */
  BCIR_ECN_NO_REVERSAL = 0,
  BCIR_ECN_BITS_IN_UNITS,
  BCIR_ECN_HALF_UNITS,
  BCIR_ECN_BITS_IN_HALF_UNITS
};

/* 22.4: a space of `size` bits where that is `fixed`, else of as many units as the value takes or as is `told`. The
 * unit 0 counts the elements of a repetition. */
typedef struct bcir_ecn_box {
  uint8_t fixed;
  uint8_t option; /* whether an encoder may take more units than the fewest */
  uint8_t reversal;
  uint8_t sure; /* whether what is made of elements always has so many `bits`, or each of a list or a string (21.4.6) */
  uint32_t unit;
  uint64_t size, bits;
  const bcir_ecn_told *told;
  const bcir_ecn_pads *pads;
} bcir_ecn_box;

/* Characters by their numbers, as ranges that rise. */
typedef struct bcir_ecn_letters {
  const bcir_ecn_range *range;
  uint32_t ranges;
} bcir_ecn_letters;

/* What a value has to be: of a `form`, a number or a size within bounds, a number among some, characters of a type. */
typedef struct bcir_ecn_limits {
  uint8_t form;
  uint8_t least, most; /* whether there is a `low` and a `high` */
  int64_t low, high;
  const int64_t *number;
  uint32_t numbers;
  const bcir_ecn_letters *letters;
} bcir_ecn_limits;

typedef struct bcir_ecn_number { /* 23.7, and 23.15 where it is the number of a `tag` */
  uint8_t is_signed, backwards, tag;
  int64_t number;
  bcir_ecn_limits limits;
  const bcir_ecn_chain *chain;
} bcir_ecn_number;

typedef struct bcir_ecn_blank { /* 23.8; 23.12, whose pattern fills the space */
  uint8_t filled;
  bcir_ecn_bits pattern;
} bcir_ecn_blank;

/* 21.10: what an encoder writes, for a decoder `any` bits, or `other` ones than the pattern beside it has */
typedef struct bcir_ecn_pattern {
  uint8_t any, other;
  bcir_ecn_bits bits;
} bcir_ecn_pattern;

typedef struct bcir_ecn_truth { /* 23.3 */
  bcir_ecn_pattern yes, no;
} bcir_ecn_truth;

enum { /* BCIR's own: #BCIR-CHECKSUM */
  BCIR_ECN_SUM_INTERNET = 1, /* 16 bits, RFC 1071 */
  BCIR_ECN_SUM_CRC32 = 2,    /* 32 bits, ISO-HDLC */
  BCIR_ECN_SUM_ZERO = 3      /* 8 bits that make the sum of all octets zero */
};

typedef struct bcir_ecn_checksum {
  uint8_t how, whole, octets;
} bcir_ecn_checksum;

enum { /* 21.7: what tells the last element of a repetition, or of a string */
  BCIR_ECN_ENDS_BY_COUNT = 1,
  BCIR_ECN_ENDS_BY_SPACE,
  BCIR_ECN_ENDS_BY_FLAG,
  BCIR_ECN_ENDS_BY_PATTERN,
  BCIR_ECN_ENDS_BY_HANDLE,
  BCIR_ECN_ENDS_BY_VALUE, /* 23.2.3.9 */
  BCIR_ECN_ENDS_BY_PER    /* X.691 11.9 */
};

typedef struct bcir_ecn_whole bcir_ecn_whole;

/* 23.14, and X.691 20 and 22 where PER has it. Of PER, `aligned` says that the number of the elements begins an octet
 * where it takes one or more (11.9), and `sorted` that the elements stand in the order of their encodings (22.1), each
 * of which is what `alone` makes of it. */
typedef struct bcir_ecn_list {
  uint8_t ends;
  uint8_t known; /* whether there are always `count` */
  uint8_t most;  /* whether there is a `high` */
  uint8_t aligned, sorted;
  uint64_t low, high, count;
  const bcir_ecn_align *each;
  const bcir_ecn_told *flag;
  bcir_ecn_bits pattern;
  const bcir_ecn_handle *shown;
  const bcir_ecn_whole *alone;
} bcir_ecn_list;

/* The `size` bits that stand for an element of a string, by its number, or for the whole string: that of `count`
 * elements whose bits, one behind another, are `value`. */
typedef struct bcir_ecn_code {
  uint64_t bits, value;
  uint8_t size, count;
} bcir_ecn_code;

/* 23.2, 23.4, 23.9: `turned` has the elements in the opposite order. Each of them has `width` bits, 0 where they
 * differ. These are its number, or what `code` says, in the order of the elements; `back` has the same in the order of
 * the bits or, where the value of the string tells its end, the bits of each string. */
typedef struct bcir_ecn_string {
  bcir_ecn_list list;
  uint8_t form, turned, width;
  const bcir_ecn_letters *letters;
  const bcir_ecn_code *code, *back;
  uint32_t codes, backs;
} bcir_ecn_string;

typedef struct bcir_ecn_op bcir_ecn_op;

typedef struct bcir_ecn_presence { /* 23.11 */
  const char *name;
  bcir_ecn_told by;
  const bcir_ecn_align *align;
  const bcir_ecn_pointer *start;
  const bcir_ecn_handle *shown;
} bcir_ecn_presence;

/* A pointer by the object of a component itself, which leads nowhere where that is absent (22.3.3.1). Of two objects
 * for the two sides (17.6) each has its own. */
enum { BCIR_ECN_BOTH_SIDES = 0, BCIR_ECN_ENCODERS, BCIR_ECN_DECODERS };
typedef struct bcir_ecn_gone {
  const bcir_ecn_pointer *start;
  const char *name;
  uint8_t side;
} bcir_ecn_gone;

typedef struct bcir_ecn_member {
  const bcir_ecn_op *op;
  const bcir_ecn_presence *optional;
  const bcir_ecn_value *otherwise; /* its DEFAULT */
  const bcir_ecn_handle *shown;
  uint8_t given;  /* whether it is a component of an ASN.1 type, which has a value */
  uint8_t whole;  /* whether its operation has a value for its absence, too (22.1.3.3) */
  uint8_t mapped; /* whether the bitmap of PER tells its presence */
  uint8_t eager;  /* whether PER writes it at its DEFAULT as well: BASIC-PER, and a type with parts (X.691 19.5) */
  uint32_t number; /* of an alternative (22.6.3.4) */
  uint32_t gones;
  const bcir_ecn_gone *gone;
} bcir_ecn_member;

typedef struct bcir_ecn_head { /* 22.1.3.6 */
  uint16_t key;
  const bcir_ecn_want *want;
  bcir_ecn_member member;
} bcir_ecn_head;

/* X.691 19.5: CANONICAL-PER never has a component that is at its DEFAULT. A decoder says so of one that is there as
 * soon as it has read it, or once it has read all components of the structure: the Python rail does the second where
 * PER encodes a type as one, and a bound of BCIR's own on what stands behind comes first there. */
enum { BCIR_ECN_AT_ONCE = 1, BCIR_ECN_AT_THE_END };

/* 23.5, and X.691 19 where PER has it. `order` has the numbers of the members in the order of their encodings. Of
 * alternatives (23.1, X.691 23) it has them in the order of their numbers. */
typedef struct bcir_ecn_parts {
  const bcir_ecn_member *member;
  const uint32_t *order;
  uint32_t members, heads;
  const bcir_ecn_head *head;
  const bcir_ecn_align *each;
  uint8_t bitmap;
  uint8_t canonical; /* 0 for the rules that leave a DEFAULT to the sender */
  /* Whether PER encodes the type as one, with all that is in it. What takes no bits is counted for the whole message
   * (BCIR_ECN_BOUND): each element that is read, and within such a type the elements of lists and the characters of
   * strings alone, as the Python rail counts them there. */
  uint8_t as_one;
} bcir_ecn_parts;

typedef struct bcir_ecn_chosen { /* 22.6 */
  bcir_ecn_parts parts;
  bcir_ecn_told by; /* 0 for PER, which has the number of the alternative itself (X.691 23.6) */
  uint8_t aligned; /* whether that begins an octet where it takes one or more (X.691 11.5.7) */
  uint8_t led; /* whether pointers lead to handles, so that more than one place may show one */
} bcir_ecn_chosen;

/* 22.1: on the way to the element that a structure stands for, one for each component that leads there: which one it is
 * of how many, what the others have (19.3.13, 22.1.2.6), and which of these nobody may find there. */
typedef struct bcir_ecn_layer {
  uint32_t at, parts, strays;
  const bcir_ecn_value *others;
  const uint32_t *stray;
} bcir_ecn_layer;

typedef struct bcir_ecn_replaced {
  const bcir_ecn_layer *layer;
  uint16_t layers;
  uint16_t absent; /* how many of them lead to what may lack the element, 0xFFFF for none */
  uint8_t whole;
  uint16_t key; /* the structure for a flag in it, and what is asked of it (22.7.2.7) */
  const bcir_ecn_want *want;
} bcir_ecn_replaced;

/* 19.5: values in their order. */
enum { BCIR_ECN_O_NUMBERS = 1, BCIR_ECN_O_ROW, BCIR_ECN_O_CHOSEN, BCIR_ECN_O_SINGLE };

typedef struct bcir_ecn_order bcir_ecn_order;
struct bcir_ecn_order {
  uint8_t how;
  uint8_t endless;
  uint32_t parts; /* ranges, values, alternatives or components */
  uint64_t count;
  const uint64_t *start; /* how many values stand before each part */
  const bcir_ecn_range *range;
  const bcir_ecn_value *value;
  const bcir_ecn_order *const *order;
};

typedef struct bcir_ecn_link { /* 19.5.13: one step to the only thing that a structure has */
  uint8_t chosen;
} bcir_ecn_link;

typedef struct bcir_ecn_share { /* 19.6: the numbers of a range, and the field that they stand in */
  int64_t low, high;
  uint32_t part;
} bcir_ecn_share;

typedef struct bcir_ecn_row { /* 19.7: integers from `low` to `high` for bits from `start` on, `size` of them */
  int64_t low, high;
  uint64_t start;
  uint8_t size;
} bcir_ecn_row;

enum { /* 17.4 */
  BCIR_ECN_M_FIELDS = 1,
  BCIR_ECN_M_VALUES,
  BCIR_ECN_M_TRANSFORMS,
  BCIR_ECN_M_ORDERED,
  BCIR_ECN_M_SAME,
  BCIR_ECN_M_DISTRIBUTION,
  BCIR_ECN_M_BITS
};

/* 17.4.7, 19.3.13: what the source of fields has for values where their target takes others too: `limits`, if a place
 * has some of its own, and the same of what stands `at` a component or an alternative of it, which rise, or of the
 * elements of a list in the only one of `parts`. */
typedef struct bcir_ecn_held bcir_ecn_held;
struct bcir_ecn_held {
  uint32_t at, parts;
  const bcir_ecn_limits *limits;
  const bcir_ecn_held *part;
};

typedef struct bcir_ecn_mapping {
  uint8_t how;
  uint8_t to;     /* the form of what transforms make */
  uint8_t chosen; /* whether a distribution goes to alternatives */
  uint8_t each;   /* whether fields are those of each element of a list */
  uint32_t count; /* of what the arrays below have */
  uint32_t parts; /* how many components the structure has that values go to */
  uint32_t given; /* and the one that they come from */
  uint32_t rest;  /* the field of a distribution for what no share has, or `parts` */
  uint32_t strays;
  const bcir_ecn_value *empty; /* for a value that nobody gives */
  bcir_ecn_limits limits;
  const bcir_ecn_value *from, *into; /* pairs of values */
  const bcir_ecn_chain *chain;
  const bcir_ecn_order *source, *target;
  const bcir_ecn_link *link;
  const bcir_ecn_share *share;
  const bcir_ecn_row *row;
  const bcir_ecn_value *others; /* what the components have that nothing goes to */
  const uint32_t *at;           /* which component each of those that are given goes to */
  const uint32_t *stray;
  const bcir_ecn_held *held;
} bcir_ecn_mapping;

struct bcir_ecn_whole { /* 25 */
  const bcir_ecn_op *op;
  uint32_t unit;
  bcir_ecn_bits fill;
  uint8_t reversal;
  uint8_t ignore; /* whether bits behind it in the string that contains it are passed over (25.3.5 b, c) */
  uint8_t strict; /* whether X.691 11.1 says how it is filled */
};

typedef struct bcir_ecn_contents { /* 22.11: a string of bits, or of `octets`, contains a complete encoding */
  const bcir_ecn_whole *whole;
  uint8_t octets;
  uint8_t as_one; /* whether PER encodes the string as one with what it contains, as `bcir_ecn_parts` has it */
} bcir_ecn_contents;

typedef struct bcir_ecn_per { /* what a set of PER encodes itself */
  uint8_t form;
  uint8_t least, most;   /* whether there is a `low` and a `high`, or a greatest size */
  uint8_t bits;          /* of each character */
  uint8_t octets;        /* whether characters stand as the octets of UTF-8 */
  uint8_t aligned;       /* the ALIGNED variant: a number or a length of an octet or more begins one (X.691 11.5.7, */
  uint8_t on_octet;      /* 11.9), and so do the elements of a string (16.10, 16.11, 17.7, 17.8, 30.5.6, 30.5.7) */
  int64_t low, high;
  uint64_t small, great; /* the bounds of a size */
  const int64_t *number; /* of the items of an enumeration, in their order */
  uint32_t numbers;
  const bcir_ecn_letters *letters;
  const uint32_t *letter; /* the characters in the order of their codes, where these are not their numbers */
  uint32_t codes;
  const bcir_ecn_limits *limits; /* what the classes say besides, where PER does not see it */
} bcir_ecn_per;

enum {
  BCIR_ECN_OP_NUMBER = 1,
  BCIR_ECN_OP_BLANK,
  BCIR_ECN_OP_TRUTH,
  BCIR_ECN_OP_CHECKSUM,
  BCIR_ECN_OP_STRING,
  BCIR_ECN_OP_PER,
  BCIR_ECN_OP_PARTS,
  BCIR_ECN_OP_CHOSEN,
  BCIR_ECN_OP_LIST,
  BCIR_ECN_OP_TAGGED,     /* `with` is the tag, and `op` stands behind it */
  BCIR_ECN_OP_HELD,       /* `op` at a place of its own */
  BCIR_ECN_OP_REPLACED,
  BCIR_ECN_OP_BOTH,       /* 17.6: `op` for encoders, and `with` for what decoders take them to have done */
  BCIR_ECN_OP_MAPPED,
  BCIR_ECN_OP_CONTAINING  /* the string `op`, and what it contains */
};

struct bcir_ecn_op {
  uint8_t kind;
  uint8_t carries; /* whether it has a value of its own, which has to be given or to be set */
  uint8_t noted;   /* whether something is kept of it, or of what is in it, from one time over a value to the next */
  uint8_t frames;
  uint16_t within; /* the number of a constructor that may stand within itself */
  const char *name;
  const bcir_ecn_frame *frame;
  const bcir_ecn_place *place;
  const bcir_ecn_box *box;
  const bcir_ecn_op *op, *with;
  union {
    const bcir_ecn_number *number;
    const bcir_ecn_blank *blank;
    const bcir_ecn_truth *truth;
    const bcir_ecn_checksum *checksum;
    const bcir_ecn_string *string;
    const bcir_ecn_per *per;
    const bcir_ecn_parts *parts;
    const bcir_ecn_chosen *chosen;
    const bcir_ecn_list *list;
    const bcir_ecn_replaced *replaced;
    const bcir_ecn_mapping *mapping;
    const bcir_ecn_contents *contents;
  } of;
};

/* How much scratch memory a call takes at the most, in octets, as the generator works it out of the plan
 * (`bcir_ecn_decode_scratch`, `bcir_ecn_encode_scratch`). What is at work at once is given back: `deep` is the most of
 * it where no structure stands within itself, and `again` what each time adds that one does, which takes `lap` bits or
 * more. The rest lasts until the call ends: something for any message or value, something for each octet, value or
 * element without bits. */
typedef struct bcir_ecn_needs {
  uint64_t deep, again;
  uint32_t lap;         /* 0 where a structure may stand within itself without a bit */
  uint64_t read;        /* what a decoder keeps of any message, */
  uint64_t read_each;   /* of each octet of it, */
  uint64_t read_empty;  /* and of each element without bits: 0 where the tables have none that is counted so */
  uint64_t write;       /* what an encoder keeps of any value, */
  uint64_t write_each;  /* of each value in it, */
  uint64_t write_octet; /* and of each octet of its encoding */
} bcir_ecn_needs;

typedef struct bcir_ecn_codec {
  const bcir_ecn_whole *whole;
  uint16_t keys;    /* the structures whose components something asks for */
  uint16_t withins; /* the constructors that may stand within themselves */
  const bcir_ecn_needs *needs; /* NULL where the plan does not tell them */
} bcir_ecn_codec;

/* --- the two ways ------------------------------------------------------------------------------------------------- */

/* Where something is wrong, by the name of the component if it is one's, and what; both are NULL where nothing is. */
typedef struct bcir_ecn_why {
  const char *where, *what;
} bcir_ecn_why;

/* The encoding of `value` into the `capacity` octets at `out`; `bits` has how many bits it has, and the last octet has
 * zeros behind them. With a `capacity` of 0, `out` may be NULL: that asks for the number alone (BCIR_ECN_CAPACITY). */
bcir_ecn_status bcir_ecn_encode(const bcir_ecn_codec *codec, const bcir_ecn_value *value, uint8_t *out,
                                size_t capacity, uint64_t *bits, void *scratch, size_t size, bcir_ecn_why *why);

/* The value that the `size` octets at `data` begin with, and how many of their bits are its encoding: what may follow
 * it is the caller's to say (25.3.5). The value and all that it leads to stand in the scratch memory. */
bcir_ecn_status bcir_ecn_decode(const bcir_ecn_codec *codec, const uint8_t *data, size_t size,
                                const bcir_ecn_value **value, uint64_t *bits, void *scratch, size_t room,
                                bcir_ecn_why *why);

/* The `i`th element or component of a value, NULL where there is none. */
const bcir_ecn_value *bcir_ecn_part(const bcir_ecn_value *value, size_t i);

/* --- how much scratch memory is enough ---------------------------------------------------------------------------- *
 *
 * Both answers are numbers of octets, worked out of the tables alone: the generator has counted what each operation of
 * the plan takes, and these two add it up for a message or a value of a size. Neither looks at a message or a value,
 * and neither needs memory. With scratch memory of the size that is told, at any address, `bcir_ecn_decode` never
 * answers BCIR_ECN_SCRATCH, and `bcir_ecn_encode` only for a value that is longer than it was told for.
 *
 * 0 says that nothing is told: there is no codec, or its tables have no `needs`, which is so where a plan leads back
 * into itself in a way that nothing counts. An amount that `size_t` cannot hold is SIZE_MAX, which no memory has.
 *
 * What is told is enough for every message or value of the size that is given, so it is more than most of them take:
 * about two to four times for one whose size is fixed or bounded. Three things make it more than that. A structure
 * that stands within itself is counted as deep as the bits of the message, or the values of the value, let it go, up
 * to the 64 levels that every rail has: of a message the bits that stand before the next level, since one that is cut
 * has nothing of what stands behind. An element of a list counts by the fewest bits that it can have. And where the
 * tables have elements that take no bits, a decoder is told what 2^20 of them take, which is how many a message may
 * have (BCIR_ECN_BOUND beyond them): no smaller amount is enough for every message, whatever its size. A caller that
 * takes fewer of them says so with its own bounds, below, and is told what is enough for the messages that it takes. */

/* For `bcir_ecn_decode` of a message of `size` octets. */
size_t bcir_ecn_decode_scratch(const bcir_ecn_codec *codec, size_t size);

/* --- bounds that a caller sets ------------------------------------------------------------------------------------ *
 *
 * A bound of this runtime is for any message of any specification, so it is wide: 2^20 elements that take no bits.
 * A caller that knows its messages to have fewer of them sets its own. A message beyond it is answered as one beyond
 * the runtime's bound is, with BCIR_ECN_BOUND, and `bcir_ecn_decode_scratch_within` tells what is enough for every
 * message of a size that is within it, which for tables with such elements is far less than for any message. A
 * message within the bound is read as it is without one.
 *
 * What is counted is what the runtime counts for its own bound, and what the Python rail counts (`ecn_codec.Bounds`):
 * each element that is read in no bits, the message itself among them, and each character of a string of PER that
 * takes none. Within a type that PER encodes as one, with all that is in it, these are the elements of its lists and
 * such characters alone: no component, no alternative and not what a string contains. Where an object of the
 * specification encodes a part, each component and alternative that takes no bits counts as well. No message has
 * more of them than it has values and characters, so a caller that knows how many those are at the most has a bound.
 *
 * A bound is made tighter and never wider: one above the runtime's is the runtime's. Bounds that are NULL are the
 * runtime's, and a call with them is the call without. */
typedef struct bcir_ecn_bounds {
  uint32_t empty; /* the most elements that take no bits, and characters that take none, that one message may have */
} bcir_ecn_bounds;

/* `bcir_ecn_decode` of a message within `bounds`. */
bcir_ecn_status bcir_ecn_decode_within(const bcir_ecn_codec *codec, const bcir_ecn_bounds *bounds, const uint8_t *data,
                                       size_t size, const bcir_ecn_value **value, uint64_t *bits, void *scratch,
                                       size_t room, bcir_ecn_why *why);

/* For `bcir_ecn_decode_within` of a message of `size` octets within the same `bounds`: no more than
 * `bcir_ecn_decode_scratch` tells, and no more for tighter bounds than for wider ones. */
size_t bcir_ecn_decode_scratch_within(const bcir_ecn_codec *codec, const bcir_ecn_bounds *bounds, size_t size);

/* For `bcir_ecn_encode` of a value that is made of `values` values in all, itself and each element, alternative and
 * component among them, a component whether it is there or not, into `capacity` octets. A value whose encoding is
 * longer than that, or in which a string contains an encoding that is, may take more: the answer to it is
 * BCIR_ECN_CAPACITY or BCIR_ECN_SCRATCH. */
size_t bcir_ecn_encode_scratch(const bcir_ecn_codec *codec, size_t values, size_t capacity);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_ECN_CODEC_H */
