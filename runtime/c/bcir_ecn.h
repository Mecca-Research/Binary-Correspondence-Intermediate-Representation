/*===- bcir_ecn.h - the runtime of the ECN encoders cgen generates (N3 of the native port audit, IF-5) ----------===
 *
 * X.692's user-defined encodings, executed natively. cgen's ECN backend (`cgen_ecn`) compiles an encoding object set
 * -- the objects `bcir/asn1/ecn_user.py` writes with, as `ecn_syntax.parse_module` reads them from an ECN module or as
 * a caller assembles them -- to C: one function per encoding object reached from the PDU's class, its structure
 * (concatenation, optionality, alternatives, repetition, containment, tags) as control flow and every property the
 * object states (widths, forms, transforms, alignment, padding patterns, justification, determinants, start pointers,
 * identification handles, bit reversal, #OUTER) as constants. This is what those functions call: the writer
 * (`ecn_user.BitWriter`: bits most significant first, the auxiliary fields reserved and patched, the start positions
 * and abstract values a REFERENCE reads, the open containers and the claims on their ends, the reference scopes),
 * the value model, the transforms of clause 24 (`bcir/asn1/ecn_transform.py`), the property groups
 * (`bcir/asn1/ecn_props.py`) and the leaf encoders, each the oracle's `write` step for step in X.692 23.3.3.1's
 * order.
 *
 * Freestanding: <stddef.h> and <stdint.h> only. Nothing allocates: the octets go to the caller's buffer and every
 * transient (a transformed value, a reference scope saved, an encoding space being placed) to the caller's scratch
 * arena, released as each object's write returns. Every path returns a status.
 *
 * Three boundaries are declared. The oracle's integers are unbounded and these are 64-bit: a value or an intermediate
 * result past int64 is BCIR_ECN_RANGE, never a wrong octet (and so is a two's-complement field wider than 63 bits, or
 * a handle wider than 62, wherever the generator meets one). Objects nest at most BCIR_ECN_MAX_DEPTH deep, a bound of
 * this runtime's own below the oracle's, which is Python's stack: deeper is BCIR_ECN_DEPTH where the oracle may still
 * encode. And a value of a Python type the clause does not name for it (a string where an integer is encoded) is
 * refused, where Python's operators may give it a meaning of their own; the parity corpus encodes the types each
 * clause names.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_ECN_H
#define BCIR_ECN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum bcir_ecn_status {
  BCIR_ECN_OK = 0,
  BCIR_ECN_REFUSED = 1,  /* the oracle raises: an ECN specification or application error (`reason` says which) */
  BCIR_ECN_CAPACITY = 2, /* the output buffer is too small for the encoding */
  BCIR_ECN_SCRATCH = 3,  /* the scratch arena is too small */
  BCIR_ECN_DEPTH = 4,    /* objects nested past BCIR_ECN_MAX_DEPTH (the oracle's bound is Python's stack) */
  BCIR_ECN_RANGE = 5,    /* an integer past the 64-bit model (a declared boundary) */
  BCIR_ECN_ARG = 6       /* a NULL where something is needed */
} bcir_ecn_status;

#define BCIR_ECN_MAX_DEPTH 64 /* objects written within one another, containers open, scopes pushed */

/* the generated code's early return: every status but OK ends the encoding */
#define BCIR_ECN_TRY(x)                        \
  do {                                         \
    bcir_ecn_status bcir_ecn_s_ = (x);         \
    if (bcir_ecn_s_ != BCIR_ECN_OK) return bcir_ecn_s_; \
  } while (0)

/* --- the value model: Python's values, as `encode_with_user` is handed them ------------------------------------- */

typedef enum bcir_ecn_kind {
  BCIR_ECN_V_NONE = 0,  /* None: an absent optional component */
  BCIR_ECN_V_INT = 1,   /* int */
  BCIR_ECN_V_BOOL = 2,  /* bool (an int too, as in Python) */
  BCIR_ECN_V_STR = 3,   /* str: `n` code points */
  BCIR_ECN_V_BYTES = 4, /* bytes: `n` octets */
  BCIR_ECN_V_LIST = 5,  /* list or tuple (a bitstring is a tuple of 0s and 1s): `n` items */
  BCIR_ECN_V_DICT = 6,  /* dict: `n` keys and `n` items */
  BCIR_ECN_V_COMPOSITE = 7 /* ecn_transform.Composite: `n` elements in `items`, its `unit` */
} bcir_ecn_kind;

typedef struct bcir_ecn_value {
  uint32_t kind; /* bcir_ecn_kind */
  uint32_t unit; /* COMPOSITE */
  int64_t i;     /* INT, BOOL (0 or 1) */
  size_t n;
  const uint32_t *str;                 /* STR */
  const uint8_t *bytes;                /* BYTES */
  const struct bcir_ecn_value *items;  /* LIST, DICT values, COMPOSITE elements */
  const struct bcir_ecn_value *keys;   /* DICT keys */
} bcir_ecn_value;

/* --- the constants the generated code states --------------------------------------------------------------------- */

typedef struct bcir_ecn_bits { /* a bitstring constant: one octet per bit, 0 or 1 */
  const uint8_t *b;
  uint32_t n;
} bcir_ecn_bits;

enum { BCIR_ECN_PAD_ZERO = 0, BCIR_ECN_PAD_ONE = 1, BCIR_ECN_PAD_PATTERN = 2, BCIR_ECN_PAD_OPTION = 3 };
typedef struct bcir_ecn_pad { /* `_padding_bits(padding, pattern, count, where)` */
  uint8_t padding;   /* BCIR_ECN_PAD_* */
  uint8_t fillable;  /* PATTERN only: the pattern can fill (not absent, not null, not any-of-length or different) */
  bcir_ecn_bits pattern;
} bcir_ecn_pad;

typedef struct bcir_ecn_prealign { /* `PreAlignment` (22.2) */
  uint32_t unit;
  bcir_ecn_pad pad;
} bcir_ecn_prealign;

enum { /* the transforms of clause 24 */
  BCIR_ECN_T_INT_TO_INT = 1, BCIR_ECN_T_INT_TO_BITS, BCIR_ECN_T_BOOL_TO_BOOL, BCIR_ECN_T_BOOL_TO_INT,
  BCIR_ECN_T_INT_TO_BOOL, BCIR_ECN_T_INT_TO_CHARS, BCIR_ECN_T_BITS_TO_INT, BCIR_ECN_T_CHAR_TO_BITS,
  BCIR_ECN_T_BITS_TO_CHAR, BCIR_ECN_T_BIT_TO_BITS, BCIR_ECN_T_BITS_TO_BITS, BCIR_ECN_T_CHARS_TO_COMPOSITE,
  BCIR_ECN_T_BITS_TO_COMPOSITE, BCIR_ECN_T_OCTETS_TO_COMPOSITE, BCIR_ECN_T_COMPOSITE_TO_CHARS,
  BCIR_ECN_T_COMPOSITE_TO_BITS, BCIR_ECN_T_COMPOSITE_TO_OCTETS, BCIR_ECN_T_UNKNOWN
};
enum { /* IntToInt's operations (24.3) */
  BCIR_ECN_OP_INCREMENT = 0, BCIR_ECN_OP_DECREMENT, BCIR_ECN_OP_MULTIPLY, BCIR_ECN_OP_DIVIDE, BCIR_ECN_OP_NEGATE,
  BCIR_ECN_OP_MODULO, BCIR_ECN_OP_SUBTRACT
};
enum { BCIR_ECN_FORM_POSITIVE = 0, BCIR_ECN_FORM_TWOS = 1 };
enum { BCIR_ECN_CHARS_COMPACT = 0, BCIR_ECN_CHARS_ISO10646 = 1, BCIR_ECN_CHARS_MAPPED = 2 };

typedef struct bcir_ecn_transform {
  uint32_t kind;     /* BCIR_ECN_T_* */
  uint32_t op;       /* INT_TO_INT: BCIR_ECN_OP_*; CHAR_TO_BITS, BITS_TO_CHAR: BCIR_ECN_CHARS_* */
  uint32_t form;     /* INT_TO_BITS, BITS_TO_INT: BCIR_ECN_FORM_* */
  uint32_t flag;     /* BOOL_TO_INT true-zero, INT_TO_BOOL zero-true, INT_TO_CHARS plus-sign */
  uint32_t flag2;    /* INT_TO_CHARS pad with spaces; INT_TO_BOOL: 1 TRUE-IS given, 2 FALSE-IS given (or'ed) */
  uint32_t unit;     /* BITS_TO_COMPOSITE */
  int64_t operand;   /* INT_TO_INT */
  int64_t width;     /* INT_TO_BITS, INT_TO_CHARS, CHAR_TO_BITS: the result width; -1 variable */
  uint32_t reversible; /* CHAR_TO_BITS mapped, BITS_TO_BITS: the bitstrings distinct (Table 6) */
  const int64_t *true_is;  /* INT_TO_BOOL */
  uint32_t n_true;
  const int64_t *false_is;
  uint32_t n_false;
  const uint32_t *chars;   /* CHAR_TO_BITS: the mapped CHAR-LIST, or compact's sorted alphabet; BITS_TO_CHAR mapped */
  uint32_t n_chars;
  const bcir_ecn_bits *from; /* BITS_TO_BITS SOURCE-LIST; CHAR_TO_BITS, BITS_TO_CHAR mapped BITS-LIST */
  const bcir_ecn_bits *to;   /* BITS_TO_BITS RESULT-LIST */
  uint32_t n_bits;
  bcir_ecn_bits zero, one;   /* BIT_TO_BITS; `fillable` below says whether each is a bit sequence */
  uint32_t zero_ok, one_ok;
} bcir_ecn_transform;

typedef struct bcir_ecn_chain {
  const bcir_ecn_transform *t;
  uint32_t n;
} bcir_ecn_chain;

typedef struct bcir_ecn_start_pointer { /* `StartPointer` (22.3) */
  uint32_t ref; /* a name */
  uint32_t unit;
  const bcir_ecn_chain *enc;
} bcir_ecn_start_pointer;

enum { BCIR_ECN_DET_SET = 0, BCIR_ECN_DET_USED = 1, BCIR_ECN_DET_CONTAINER = 2, BCIR_ECN_DET_NONE = 3 };
typedef struct bcir_ecn_space_det { /* `SpaceDeterminant` (21.3, 22.4) */
  uint32_t det; /* BCIR_ECN_DET_SET, _USED or _CONTAINER */
  uint32_t ref;
  uint32_t unit;
  const bcir_ecn_chain *enc, *dec;
} bcir_ecn_space_det;

typedef struct bcir_ecn_unused { /* `UnusedBits` (22.8) */
  uint32_t det; /* BCIR_ECN_DET_SET, _USED or _NONE */
  uint32_t ref;
  const bcir_ecn_chain *enc, *dec;
} bcir_ecn_unused;

typedef struct bcir_ecn_value_pad { /* `ValuePadding` (22.8) */
  uint32_t right;  /* the justification: 1 right, 0 left */
  uint32_t offset;
  bcir_ecn_pad pre, post;
  const bcir_ecn_unused *unused;
} bcir_ecn_value_pad;

enum { BCIR_ECN_REV_NONE = 0, BCIR_ECN_REV_BITS_IN_UNITS, BCIR_ECN_REV_HALF_UNITS, BCIR_ECN_REV_BITS_IN_HALF_UNITS };
typedef struct bcir_ecn_reversal { /* `ReversalSpecification` over a unit (21.14, 22.12) */
  uint32_t kind;
  uint32_t unit;
  uint32_t unit_ok; /* `check_unit` passes */
} bcir_ecn_reversal;

enum { BCIR_ECN_HANDLE_NONE = 0, BCIR_ECN_HANDLE_CHECK = 1, BCIR_ECN_HANDLE_REFUSE = 2, BCIR_ECN_HANDLE_RANGE = 3 };
typedef struct bcir_ecn_handle { /* an identification handle exhibited (22.9): its positions and admitted ranges */
  uint32_t state;              /* BCIR_ECN_HANDLE_*: REFUSE where `_exhibited` or `ranges_over` raises, RANGE where
                                * the handle is wider than the 64-bit model */
  const uint32_t *positions;   /* sorted */
  uint32_t n_positions;
  const int64_t *ranges;       /* (low, high) pairs */
  uint32_t n_ranges;
} bcir_ecn_handle;

typedef struct bcir_ecn_int { /* `IntSpec` */
  uint32_t width;
  uint32_t form;
  const bcir_ecn_chain *transform;
  const bcir_ecn_prealign *pre;
  const bcir_ecn_value_pad *padding;
  const bcir_ecn_start_pointer *start;
  const bcir_ecn_space_det *space;
  bcir_ecn_reversal reversal;
  bcir_ecn_handle handle;
} bcir_ecn_int;

typedef struct bcir_ecn_bool { /* `BoolSpec` */
  uint32_t width;
  int64_t true_value, false_value;
  const bcir_ecn_prealign *pre;
  const bcir_ecn_start_pointer *start;
  const bcir_ecn_space_det *space;
  bcir_ecn_reversal reversal;
  bcir_ecn_handle handle;
} bcir_ecn_bool;

/* --- the writer --------------------------------------------------------------------------------------------------- */

typedef struct bcir_ecn_name { /* one name's entries in the current reference scope */
  size_t slot_at, start;
  int64_t value;
  uint32_t slot_width;
  uint8_t slot_form, reserved, patched, has_start, has_value, pad_[3];
} bcir_ecn_name;

typedef struct bcir_ecn_container {
  uint32_t name;
  uint32_t locatable, is_pdu;
  size_t at;
} bcir_ecn_container;

typedef struct bcir_ecn_claim {
  size_t offset;
  uint32_t set;
} bcir_ecn_claim;

typedef struct bcir_ecn_writer {
  uint8_t *out;
  size_t cap_bits, len; /* bits */
  uint8_t *scratch;
  size_t scratch_cap, scratch_used;
  uint32_t n_names, outer_name;
  bcir_ecn_name *names;   /* the current scope's */
  bcir_ecn_claim *claims; /* by container name, across scopes */
  bcir_ecn_container containers[BCIR_ECN_MAX_DEPTH];
  uint32_t n_containers;
  uint32_t depth;
  uint32_t reason; /* the refusal's clause, for a reader: BCIR_ECN_WHY_* */
} bcir_ecn_writer;

enum { /* why a refusal: the oracle's message, by its clause */
  BCIR_ECN_WHY_NONE = 0, BCIR_ECN_WHY_FIT, BCIR_ECN_WHY_NEGATIVE, BCIR_ECN_WHY_TYPE, BCIR_ECN_WHY_PATTERN,
  BCIR_ECN_WHY_RESERVED_TWICE, BCIR_ECN_WHY_NOT_RESERVED, BCIR_ECN_WHY_SET_TWICE, BCIR_ECN_WHY_NO_START,
  BCIR_ECN_WHY_NO_VALUE, BCIR_ECN_WHY_DISAGREES, BCIR_ECN_WHY_UNIT, BCIR_ECN_WHY_REVERSIBLE, BCIR_ECN_WHY_JUSTIFY,
  BCIR_ECN_WHY_HANDLE, BCIR_ECN_WHY_CONTAINER, BCIR_ECN_WHY_CLAIM, BCIR_ECN_WHY_UNPATCHED, BCIR_ECN_WHY_ABSENT,
  BCIR_ECN_WHY_ALTERNATIVE, BCIR_ECN_WHY_WIDTH, BCIR_ECN_WHY_TRANSFORM, BCIR_ECN_WHY_OCTETS, BCIR_ECN_WHY_STATIC
};

/* The writer over the caller's output (`cap` octets) and scratch; `n_names` is the generated module's name count,
 * `outer_name` the one it gave `#OUTER`. The name tables and the claims are taken from the scratch. */
bcir_ecn_status bcir_ecn_begin(bcir_ecn_writer *w, uint8_t *out, size_t cap, void *scratch, size_t scratch_cap,
                               uint32_t n_names, uint32_t outer_name);
/* `encode_with_user`'s close: no container open, the #OUTER claim met, every auxiliary field set, then #OUTER (when
 * `outer`) and the octets. `*out_len` is the octet count. */
bcir_ecn_status bcir_ecn_finish(bcir_ecn_writer *w, int outer, uint32_t boundary, const bcir_ecn_pad *outer_pad,
                                const bcir_ecn_reversal *outer_reversal, size_t *out_len);

/* every function below returns a status; a refusal also sets `w->reason` */
bcir_ecn_status bcir_ecn_refuse(bcir_ecn_writer *w, uint32_t why);
bcir_ecn_status bcir_ecn_enter(bcir_ecn_writer *w); /* one object deeper; DEPTH past the bound */
void bcir_ecn_leave(bcir_ecn_writer *w);

bcir_ecn_status bcir_ecn_put_bit(bcir_ecn_writer *w, int bit);
bcir_ecn_status bcir_ecn_pad_bits(bcir_ecn_writer *w, const bcir_ecn_pad *pad, int64_t count);
bcir_ecn_status bcir_ecn_prealign_apply(bcir_ecn_writer *w, const bcir_ecn_prealign *pre);
bcir_ecn_status bcir_ecn_mark_start(bcir_ecn_writer *w, uint32_t name);
bcir_ecn_status bcir_ecn_record_value(bcir_ecn_writer *w, uint32_t name, const bcir_ecn_value *v);
bcir_ecn_status bcir_ecn_reserve(bcir_ecn_writer *w, uint32_t name, uint32_t width, uint32_t form);
bcir_ecn_status bcir_ecn_patch(bcir_ecn_writer *w, uint32_t name, const bcir_ecn_value *v);
bcir_ecn_status bcir_ecn_patch_int(bcir_ecn_writer *w, uint32_t name, int64_t v);
bcir_ecn_status bcir_ecn_start_record(bcir_ecn_writer *w, const bcir_ecn_start_pointer *sp);
bcir_ecn_status bcir_ecn_space_record(bcir_ecn_writer *w, const bcir_ecn_space_det *d, size_t space_bits);
bcir_ecn_status bcir_ecn_exhibit(bcir_ecn_writer *w, const bcir_ecn_handle *h, size_t start);

bcir_ecn_status bcir_ecn_open_container(bcir_ecn_writer *w, uint32_t name, int locatable, int is_pdu);
bcir_ecn_status bcir_ecn_close_container(bcir_ecn_writer *w, uint32_t name, size_t *size);
bcir_ecn_status bcir_ecn_claim_end(bcir_ecn_writer *w, uint32_t name);
/* `push_reference_scope` / `pop_reference_scope`: the saved tables live in the scratch until the pop */
bcir_ecn_status bcir_ecn_push_scope(bcir_ecn_writer *w, bcir_ecn_name **saved);
bcir_ecn_status bcir_ecn_pop_scope(bcir_ecn_writer *w, bcir_ecn_name *saved);

/* Optionality.record, AlternativeSelection.record, RepetitionSpace.flag/record: `det` is BCIR_ECN_DET_* */
bcir_ecn_status bcir_ecn_presence(bcir_ecn_writer *w, uint32_t det, uint32_t ref, const bcir_ecn_chain *enc,
                                  const bcir_ecn_chain *dec, int present);
bcir_ecn_status bcir_ecn_selection(bcir_ecn_writer *w, uint32_t det, uint32_t ref, const bcir_ecn_chain *enc,
                                   const bcir_ecn_chain *dec, int64_t index);
bcir_ecn_status bcir_ecn_repetition_flag(bcir_ecn_writer *w, uint32_t det, uint32_t ref, const bcir_ecn_chain *enc,
                                         const bcir_ecn_chain *dec, int more);
bcir_ecn_status bcir_ecn_repetition_record(bcir_ecn_writer *w, uint32_t det, uint32_t ref, uint32_t unit,
                                           const bcir_ecn_chain *enc, const bcir_ecn_chain *dec, size_t repetitions,
                                           size_t space_bits);

/* --- values --------------------------------------------------------------------------------------------------- */

void *bcir_ecn_alloc(bcir_ecn_writer *w, size_t size); /* NULL: SCRATCH */
int bcir_ecn_truthy(const bcir_ecn_value *v);
/* `value.get(name)` (absent or not a dict: NULL), with `*is_dict` telling which */
const bcir_ecn_value *bcir_ecn_get(const bcir_ecn_value *v, const char *name, int *is_dict);
/* `list(value)`: a value's elements (a str's characters, a bytes' octets, a list's items, a dict's keys); REFUSED
 * where Python cannot iterate it. `bcir_ecn_elements` also takes a Composite's elements, as `StringSpec.write`
 * does. Both copy into the scratch. */
bcir_ecn_status bcir_ecn_iterate(bcir_ecn_writer *w, const bcir_ecn_value *v, bcir_ecn_value **items, size_t *n);
bcir_ecn_status bcir_ecn_elements(bcir_ecn_writer *w, const bcir_ecn_value *v, bcir_ecn_value **items, size_t *n);
bcir_ecn_status bcir_ecn_transform_apply(bcir_ecn_writer *w, const bcir_ecn_chain *chain, const bcir_ecn_value *v,
                                         const bcir_ecn_value **out);
/* `_determinant_value(chain, value)`: refused where a transform is not reversible for the value */
bcir_ecn_status bcir_ecn_determinant(bcir_ecn_writer *w, const bcir_ecn_chain *chain, const bcir_ecn_value *v,
                                     const bcir_ecn_value **out);
/* an alternatives value: a one-entry dict, or a (name, value) pair */
bcir_ecn_status bcir_ecn_alternative(bcir_ecn_writer *w, const bcir_ecn_value *v, const bcir_ecn_value **name,
                                     const bcir_ecn_value **chosen);
int bcir_ecn_str_is(const bcir_ecn_value *v, const char *name);

/* --- the leaf encoders ---------------------------------------------------------------------------------------- */

bcir_ecn_status bcir_ecn_write_int(bcir_ecn_writer *w, const bcir_ecn_int *d, const bcir_ecn_value *v);
bcir_ecn_status bcir_ecn_write_int_number(bcir_ecn_writer *w, const bcir_ecn_int *d, int64_t number);
bcir_ecn_status bcir_ecn_write_bool(bcir_ecn_writer *w, const bcir_ecn_bool *d, const bcir_ecn_value *v);
bcir_ecn_status bcir_ecn_write_bitfield(bcir_ecn_writer *w, uint32_t width, const bcir_ecn_value *v);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_ECN_H */
