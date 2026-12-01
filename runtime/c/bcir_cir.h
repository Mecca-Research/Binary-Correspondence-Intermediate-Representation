/*===- bcir_cir.h - BCIR claim-graph IR (the C twin of bcir/model) ---------===
 *
 * The in-memory BCIR intermediate representation the C frontend (bcir_cfront.c)
 * produces: resources, claims, and phases -- the exact model bcir/model/ defines
 * in the Python oracle (enum values match bcir/model/{opcodes,lanes,graph}.py and
 * bcir_streampack.h's bcir_lane). This is the production substrate for the
 * plug-in C compiler: C source -> this IR -> verify -> emit / lower to a
 * StreamPack the freestanding runtime (bcir_runtime.c / bcir_exec.c) executes.
 *
 * Freestanding-safe (only <stdint.h>/<stddef.h>): the IR links into a driver. The
 * *frontend* that builds it (bcir_cfront.c) is a host compiler tool and may use
 * libc; the IR it emits does not.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_CIR_H
#define BCIR_CIR_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_streampack.h"   /* bcir_lane (shared enum) */

#ifdef __cplusplus
extern "C" {
#endif

/* opcode / domain / stride-class enums -- values MUST match bcir/model. */
typedef enum bcir_opcode {
  BCIR_OP_NOP = 0, BCIR_OP_LOAD = 1, BCIR_OP_STORE = 2, BCIR_OP_ADD = 3, BCIR_OP_SUB = 4,
  BCIR_OP_MUL = 5, BCIR_OP_ATOMIC_ADD = 6, BCIR_OP_ATOMIC_SUB = 7, BCIR_OP_ATOMIC_XOR = 8,
  BCIR_OP_CMPXCHG = 9, BCIR_OP_BARRIER = 10, BCIR_OP_PHASE_ENTER = 11, BCIR_OP_PHASE_LEAVE = 12,
  BCIR_OP_GGG_LOAD = 13, BCIR_OP_GGG_STORE = 14, BCIR_OP_T_MACC = 15, BCIR_OP_GEM_DISPATCH = 16,
  BCIR_OP_PROV_NOTE = 17
} bcir_opcode;

typedef enum bcir_domain {
  BCIR_DOM_RAM = 0, BCIR_DOM_VRAM = 1, BCIR_DOM_NVM = 2, BCIR_DOM_MMIO = 3,
  BCIR_DOM_CXL = 4, BCIR_DOM_HBM = 5
} bcir_domain;

typedef enum bcir_stride {
  BCIR_STRIDE_SCALAR = 0, BCIR_STRIDE_UNIT = 1, BCIR_STRIDE_STRIDED = 2,
  BCIR_STRIDE_CACHELINE = 3, BCIR_STRIDE_TILE = 4, BCIR_STRIDE_RANDOM = 5
} bcir_stride;

/* hazard / bounds contracts (R5 / R7) -- string-free, matched to verify/__init__.py. */
typedef enum bcir_hazard { BCIR_HZ_UNIQUE = 0, BCIR_HZ_ATOMIC = 1, BCIR_HZ_BARRIERED = 2 } bcir_hazard;
typedef enum bcir_bounds { BCIR_BND_STRICT = 0, BCIR_BND_MASKED = 1, BCIR_BND_ASSUMED = 2 } bcir_bounds;

/* The arguments a call carries, on both rails (the oracle's `lower.MAX_CALL_ARGS`): a twenty-fifth is refused alike,
 * where the twin once kept six and dropped the rest (CF-CALLARGS). Sixteen until the tensor kernels' calls of eighteen
 * (CSUB-6a). A claim reads a callee value or an object base and then the arguments, so its reads are one more. */
#define BCIR_CALL_MAX_ARGS 24
#define BCIR_CLAIM_MAX_RD (BCIR_CALL_MAX_ARGS + 1)
#define BCIR_CLAIM_MAX_WR 2
#define BCIR_CLAIM_MAX_IMM 4   /* off, size, flag, stride -- the array-of-structs `arr[i].field` store */
/* Names in the graph are bounded (CF-BUF). An identifier -- a function, parameter, local, global, struct or
 * union tag, member, typedef, enum constant, label -- and a floating constant's spelling are at most
 * BCIR_CIR_IDENT_MAX characters: C11 5.2.4.1's 63 significant initial characters of an internal identifier.
 * The frontend refuses a longer one on both rails (the oracle has no buffer; it refuses what this graph could
 * only truncate), so every name, tag, op and alias below holds whatever the frontend accepts. */
#define BCIR_CIR_IDENT_MAX 63
#define BCIR_CIR_NAME (BCIR_CIR_IDENT_MAX + 1)   /* an identifier and its NUL */
#define BCIR_CIR_AGG (BCIR_CIR_NAME + 8)         /* `struct ` or `union ` and a tag, or a function-pointer alias */
#define BCIR_CIR_OP (2 * BCIR_CIR_NAME)          /* an op: a prefix and a name (`c.call.libm.void:` + 63), a floating
                                                  * constant (`c.fconst:` + 63), a pointer cast's type (`c.cast:volatile
                                                  * union <tag> ` and 16 `*`s: 102 characters) */

/* `is_float`'s value for bfloat16, `__bf16` (CSUB-6d); 1 is an IEEE binary format, `_Float16` at 2 bytes. */
#define BCIR_FLOAT_BF16 2

/* shape kind of a resource (drives how the emitter takes its address). */
typedef enum bcir_rkind { BCIR_RK_SCALAR = 0, BCIR_RK_AGGREGATE = 1, BCIR_RK_POINTER = 2 } bcir_rkind;

typedef struct bcir_resource {
  uint32_t rid;
  bcir_domain domain;
  uint32_t elem_bytes;
  uint32_t count;            /* element count (product of shape) */
  uint8_t  is_volatile;      /* MMIO/volatile access */
  uint8_t  read_only;
  uint8_t  kind;             /* bcir_rkind */
  uint8_t  is_float;         /* a floating value (emit float/double, not uint32_t) -- complex sets this too. Its value
                              * is the format: 1 IEEE binary (float, double, long double, `_Float16`), BCIR_FLOAT_BF16
                              * bfloat16 (`__bf16`) -- the two 2-byte floats are two types of one width (CSUB-6d) */
  uint8_t  is_complex;       /* a C99 `_Complex` value (a pair of floats): emit `<elem> _Complex`, native
                              * operators; the element float width is elem_bytes/2 (so 16-byte = double) */
  uint8_t  is_signed;        /* a signed integer value (drives signed C emit + the usual arith conv) */
  uint8_t  is_bool;          /* a _Bool/bool object: emit `_Bool` so a store normalizes to 0/1 (§6.3.1.2) */
  uint8_t  is_plain_char;    /* a plain `char` (not signed/unsigned char): emit `char`, whose signedness
                              * is implementation-defined -- NOT int8_t (always signed -> wrong on ARM) */
  uint8_t  zinit;            /* an aggregate local declared with the `= {}` zero baseline (§6.7.10) */
  uint8_t  ptr_depth;        /* pointer indirection depth (POINTER kind): 1 `T*`, 2 `T**`, ...; 0 == 1 */
  uint8_t  is_valist;        /* a `va_list` object (variadic): emit `va_list`, opaque to load/store */
  uint8_t  is_voidptr;       /* a `void *` pointer (a `&&L` label address / void-pointee local): emit `void *`,
                              * not a width-derived `uintN *` (the pointee has no width/sign to render) */
  uint8_t  is_funcptr;       /* a function-pointer value (a named function decayed, or a funcptr param):
                              * stored to a member by a DIRECT `memcpy(&fn, ...)`, not via a `uintN _v` temp
                              * (which would be an invalid pointer->integer conversion) */
  int      bit_width;        /* a C23 `_BitInt(N)` value's EXACT width N (0 == a normal type; >0 == `_BitInt(N)`).
                              * A distinct, NON-promoting integer type: the emit spells `_BitInt(N)` /
                              * `unsigned _BitInt(N)` (signed by is_signed) so Clang applies the N-bit semantics
                              * in both rails; it is kept OUT of the power-of-two width canonicalization. */
  uint8_t  is_vla;           /* a 1-D stack VLA `T a[n]`: NAMED but NOT declared up front (its runtime size
                              * isn't known until execution reaches the decl) -- the `c.vladecl` claim emits
                              * `<elem> a[<ext_var>];` IN-BODY; `a[i]` masks against ext_var via ptr_extent */
  uint32_t ext_var;          /* the snapshot extent rid (`__bcir_extK`) sizing a VLA (is_vla); else 0 */
  uint8_t  vla_ndims;        /* a MULTI-dim stack VLA `T a[d0][d1]...`: the dim count (2..3); 0 == not a
                              * multi-dim VLA. The array is a FLAT `T a[__ext_total];` (is_vla also set), but
                              * `a[i][j]` Horner-flattens with RUNTIME strides (no c.const) -- see vla_strides */
  uint32_t vla_strides[3];   /* the per-dim snapshot rids (`__bcir_extK`), the runtime Horner multipliers:
                              * `a[i][j]` -> i*vla_strides[1] + j (dim d's snapshot is the step-d multiplier) */
  uint8_t  is_array;         /* a declared ARRAY object -- a local, global or compound-literal array of any
                              * length, one included (a VLA sets is_vla instead): used as a value it is its own
                              * address (the decay). Read by the escape analysis (bcir_cfront_escape); a decayed
                              * array PARAMETER is a pointer, not this. */
  uint8_t  is_pointer;       /* a declared POINTER variable whose resource kind does not say so: a file-scope
                              * `T *g`, whose slot is modelled as a scalar. A load or store through it touches
                              * what it holds, not the slot. Read by the escape analysis only. */
  uint32_t ptee_bytes;       /* an ARRAY of pointers `T *a[N]` -- a SCALAR array whose elem_bytes is the pointer
                              * width: the pointee's width, with its sign, float and plain-char flags below, so
                              * the declaration spells `T *a[N]` (0 == not one; a struct pointee rides in `agg`) */
  uint8_t  ptee_signed, ptee_float, ptee_plain_char;
  char     name[BCIR_CIR_NAME];
  char     agg[BCIR_CIR_AGG]; /* `struct T` / `union T` (aggregate resources and pointees, for emission), or a
                               * function pointer's alias; else "" */
  uint8_t  is_atomic;        /* `_Atomic` storage, as `bcir_ctype.is_atomic` reads it: a named object (or an array's
                              * elements) is `_Atomic T`, and a POINTER's pointee is -- so a declaration spells it and
                              * an access through it is an atomic one (CF-ATOMIC). A value temp is never atomic. */
  uint8_t  is_void;          /* the value of a void expression -- a call to a void function, `(void)e`, a statement
                              * expression ending in a statement: a placeholder no claim writes and nothing reads, so
                              * `c ? f() : g()` is known to have no value (CF-TERNARY; the oracle's `_VOID_RID`) */
  uint8_t  ptee_funcptr;     /* a POINTER whose pointee is a function pointer (`op_t *p`), or an ARRAY of function
                              * pointers (`op_t ops[3]`), whose `agg` is the function pointer's alias (CF-FPTAB): the
                              * declaration spells `op_t *p` / `op_t ops[3]`, and an element read is a function-pointer
                              * value, never an integer of its width. Not `is_funcptr`: the object is no function */
  uint8_t  ndims;            /* a file-scope array's dimensions, when it has more than one; else 0. It is declared nested,
                              * as the source declares it, so a call passes it as its first element's address,
                              * `&m[0][0]` -- the flat `T *` an emitted parameter is (CF-GARRAY). Emit-only: the claim
                              * graph and its digest do not read it. */
  uint8_t  typedef_named;    /* a named local whose name is one of the unit's typedef names, which the emitted function
                              * may spell: its hoisted declaration may not take the name (CF-TYPEDEFSCOPE; the oracle's
                              * `_uniq`). Emit-only. */
  uint16_t row_n;            /* a POINTER to a row, loaded from a member `T (*m)[N]` (CSUB-2d): N, the row's scalars (0:
                              * not one). It is declared flat, as a `T m[][N]` parameter is, so arithmetic on it, which
                              * would step by the row, is refused, as a parameter's is (`rid_multidim`), and `typeof` of
                              * it is the row pointer (`p_typeof_expr`). In the padding before `align` */
  uint16_t align;            /* a local's or a static's `_Alignas(N)` (CSUB-2), spelled on its declaration; 0 -- none.
                              * Emit-only, as a declared type is: the claim graph and its digest do not read it. */
} bcir_resource;

/* a C type descriptor (for signatures + faithful emission). */
typedef struct bcir_ctype {
  uint8_t  kind;             /* 0 scalar, 1 struct-by-value, 2 pointer, 3 function-pointer */
  uint8_t  is_const;         /* `const`-qualified: a pointer's pointee (`const T *`), which a prototype's `extern`
                              * declaration keeps -- a parameter of a pointer to const is a different type. It sits
                              * in the padding after `kind`: a ctype is no larger */
  uint8_t  ptr_to_fp;        /* a pointer (kind 2) whose pointee is a function pointer, `op_t *p` (CF-FPTAB): `tag`,
                              * `fp_sig` and the `fp_ret_*` fields describe the pointee, so a read through it is a
                              * function-pointer value and the emit spells `op_t *`. In the same padding */
  uint8_t  ptr_const;        /* the `*`s that are `const` (kind 2): bit k-1 for the k-th from the base, `char *const *`
                              * bit 0 (CF-QUALS). A function type spells and compares those below a parameter's or the
                              * return's top level; a qualified `*` past the eighth is refused. In the same padding */
  int      size;             /* scalar size, pointee size for a pointer, or 8 for a funcptr */
  int      signd;
  uint8_t  is_volatile;      /* volatile-qualified (MMIO) */
  uint8_t  is_atomic;        /* _Atomic-qualified (C11/C23 atomics) */
  uint8_t  ptr_to_struct;    /* a pointer whose pointee is a struct */
  uint8_t  ptr_depth;        /* pointer indirection depth: 1 `T*`, 2 `T**`, ... (kind 2); 0 == 1 */
  uint8_t  is_union;         /* the aggregate is a union (emit `union` not `struct`) */
  uint8_t  is_float;         /* a floating type (float/double) -- a _Complex type sets this too; its format, as
                              * bcir_resource's (1, or BCIR_FLOAT_BF16 for `__bf16`) */
  uint8_t  is_complex;       /* a C99 `_Complex` type (size is 2x the element float; element-aligned) */
  uint8_t  is_bool;          /* a _Bool/bool type: emit `_Bool` so conversions normalize to 0/1 (§6.3.1.2) */
  uint8_t  is_plain_char;    /* a plain `char` (vs signed/unsigned char): emit `char` (impl-defined sign) */
  uint8_t  is_valist;        /* the `va_list` type (variadic argument cursor) -- emit `va_list` */
  uint16_t fp_sig;           /* kind-3 funcptr: its function type -- return and parameter types -- as 1 + the index of
                              * the front end's record of it (0: not captured). A null pointer constant passed through
                              * the pointer takes its parameter's type; the arms of `?:` compare by it (CF-FNSEL) */
  int      bit_width;        /* a C23 `_BitInt(N)` type's exact width N (0 == a normal type; >0 == `_BitInt(N)`),
                              * carried on signatures so a param/return spells `_BitInt(N)` faithfully */
  char     tag[BCIR_CIR_NAME]; /* struct/union tag (kind 1/ptr_to_struct), or funcptr alias (kind 3) */
  int      fp_ret_size;      /* kind-3 funcptr: the captured RETURN type (sign/width/float), used to type a
                              * c.call.indirect / c.call.imember result temp; ZERO if the return wasn't captured */
  uint8_t  fp_ret_signd;
  uint8_t  fp_ret_float;
  uint8_t  fp_ret_void;      /* kind-3 funcptr: the function returns `void` -- a call through it has no value
                              * and writes no result (CF-VOIDCB). Set where the return type is captured; a zero
                              * fp_ret_size alone cannot tell `void` from a return that was not captured. It and
                              * fp_sig sit in padding: a ctype is no larger, and every parser frame holds several */
  uint8_t  ptr_restrict;     /* the `*`s that are `restrict`, as `ptr_const` (CF-QUALS). In padding too */
  int      fp_ret_agg;       /* kind-3 funcptr: a struct/union RETURN, as 1 + the front end's index of its
                              * definition (0: not one) -- the call's result is that aggregate value */
  int      adims[3];         /* decayed multi-dim array-param shape (outer-first), for m[i][j] */
  int      nadims;           /* number of array dims (0 == not an array parameter) */
  uint8_t  c_long;           /* an integer's `long`s as the source spells them: 1 `long`, 2 `long long`, else 0. The
                              * emit spells an integer by its width (`int64_t`); a declaration of a function the C
                              * library or another unit defines spells it as C does, which the library's own agrees
                              * with -- `long long strtoll(...)`, not `int64_t`, which is `long` on LP64 (CSUB-5) */
} bcir_ctype;

typedef struct bcir_param { char name[BCIR_CIR_NAME]; uint32_t rid; bcir_ctype type; } bcir_param;

typedef struct bcir_claim {
  uint32_t id;
  bcir_opcode opcode;
  uint8_t  lane;             /* bcir_lane */
  bcir_stride stride;
  uint32_t count;
  uint32_t rd[BCIR_CLAIM_MAX_RD]; uint8_t n_rd;
  uint32_t wr[BCIR_CLAIM_MAX_WR]; uint8_t n_wr;
  int64_t  imm[BCIR_CLAIM_MAX_IMM]; uint8_t n_imm;
  bcir_domain domain;
  bcir_hazard hazard;
  bcir_bounds bounds;
  uint8_t  lifetime;          /* R21 pointer-lifetime event (§5.12): 0 none/use, 1 alloc, 2 free.
                               * OPTIONAL annotation -- excluded from the R13 provenance digest (it does
                               * not change the claim-graph identity); default 0 via new_claim's memset. */
  uint8_t  truncated;         /* a call whose operands did not all fit rd[]: the extras were evaluated, but
                               * they are not operands. OPTIONAL annotation, digest-excluded, default 0; the
                               * escape analysis refuses a unit holding one (it cannot see those operands). */
  uint8_t  is_volatile;       /* a volatile ACCESS: the lvalue it reads or writes is volatile -- the pointee of a
                               * pointer to volatile, a volatile member or a member of a volatile aggregate, an
                               * element of a volatile array, a volatile named object. The emit performs it
                               * through a volatile lvalue of exactly the accessed type. A claim that only moves
                               * a pointer to volatile storage is device-domain (R3) without it. OPTIONAL
                               * annotation, digest-excluded, default 0; the oracle's `Claim.volatile`. */
  char     op[BCIR_CIR_OP]; /* semantic label, e.g. "c.bin.add" / "c.load" / "c.bf.get" / "c.call:<callee>" */
  uint32_t qcast;             /* a call whose operands or result the emit casts (CF-QUALS): 1 + the index in its
                               * function's `qcasts` of the first of its casts, which follow one another; 0 for
                               * none. Held on the claim so that a lowering rolled back takes its casts with it.
                               * OPTIONAL annotation, digest-excluded, default 0. In the struct's tail padding. */
  uint32_t timing;            /* the timing the timing laws R19/R20 read (PORT-3): 1 + the index in its function's
                               * `timings` of the one a `[[bcir::timing(...)]]` statement gave it; 0 for none (the
                               * oracle's `Claim.timing is None`). OPTIONAL annotation, excluded from the R13
                               * provenance digest as the oracle excludes it; the cross-rail canon holds it. */
} bcir_claim;

/* A statement's timing (PORT-3): the oracle's `bcir.model.Timing`, field for field, as the law rail's `#bcir.timing`
 * holds it -- three names of at most 63 letters, digits, `_`, `.` and `-` (the front ends refuse any other), four
 * signed 64-bit counts and a flag. */
#define BCIR_TIMING_TEXT 64
typedef struct bcir_timing {
  char     clock_domain[BCIR_TIMING_TEXT];   /* the clock net ("" = the implicit default) */
  int64_t  latency_cycles;                   /* the stage's latency in cycles (0 = unspecified) */
  int64_t  min_throughput_q16;               /* items per cycle, Q16 (0 = unspecified) */
  uint8_t  critical_path;                    /* on the longest timing path */
  char     power_domain[BCIR_TIMING_TEXT];   /* the power or voltage domain ("" = the implicit default) */
  char     sync_type[BCIR_TIMING_TEXT];      /* "" | "synchronous" | "asynchronous" | "mixed"; R19 refuses others */
  int64_t  clock_frequency_mhz;              /* the target clock (0 = unspecified) */
  int64_t  setup_hold_margin;                /* extra setup/hold margin in cycles */
} bcir_timing;

/* A cast the emit puts on an operand of a call, or on its result (CF-QUALS): the callee's function type keeps a
 * qualifier below a parameter's top level, or below its return's, that the emit's own objects -- spelled without
 * qualifiers -- lack, where C converts neither way by itself (`char **` to `const char *const *`). An OPTIONAL emit
 * annotation: it adds no claim and the digest does not read it; the oracle casts in its emit alike. */
#define BCIR_QCAST_TYPE 256
typedef struct bcir_qcast {
  uint32_t claim_id;          /* the call's claim, whose `qcast` names its first */
  int      operand;           /* the operand, an index of its rd[]; -1 for the result */
  char     type[BCIR_QCAST_TYPE];   /* the operand's cast, spelled; "" for the result, cast to its own type */
} bcir_qcast;

/* A file-scope object whose type is `const` at some level -- `const uint32_t k[3]`, `const char *tab[2]`, `char *const
 * p` -- as the emit names it (CF-LINKEMIT): an lvalue of its type with no qualifier, `(*(char * (*)[2])&tab)`, which the
 * emit's own objects, spelled without qualifiers, meet as a call meets a qualified parameter. An OPTIONAL emit
 * annotation: it adds no claim and the digest does not read it; the oracle names such a global alike. */
#define BCIR_QGLOBAL_SPELL 384
typedef struct bcir_qglobal {
  uint32_t rid;               /* the function's resource of the global */
  char     spelling[BCIR_QGLOBAL_SPELL];   /* the whole lvalue, spelled */
} bcir_qglobal;

/* A static-local variable (static storage duration: a once-only constant init). */
typedef struct bcir_static {
  char name[BCIR_CIR_NAME];
  char *text;                 /* its initializer as the declaration spells it -- the rendered constant image
                               * (CF-STATICTAB); NULL when it is zero. Owned by the containing hosted cfront
                               * result, like a host literal's spelling. */
  uint32_t rid;               /* its resource (the escape analysis names it `function.name`) */
  uint8_t thread_storage;     /* 1: thread storage duration, declared `static _Thread_local` -- each thread's
                               * own object (CF-TLS); its canon line is kept whatever its image */
} bcir_static;

/* Hosted-frontend metadata retained only so verified-C emission and diagnostics can
 * reproduce source spellings and recovered dynamic bounds. The freestanding core
 * never allocates or consumes these arrays; bcir_cfront_result owns them. */
typedef struct bcir_host_literal {
  uint32_t rid;
  char *spelling;             /* owned by the containing hosted cfront result */
} bcir_host_literal;

typedef struct bcir_ptr_extent {
  uint32_t ptr_rid;
  uint32_t count_rid;
} bcir_ptr_extent;

/* A function lowered to a single phase of claims over its resources. Every variable-length member
 * grows on demand (geometric realloc) -- the IR has no fixed BCIR_MAX_* ceilings, so a real
 * translation unit (any number of functions / params / calls / resources / claims) lowers. */
typedef struct bcir_func {
  char name[BCIR_CIR_NAME];
  bcir_resource *res; size_t n_res, cap_res;
  bcir_claim    *claims; size_t n_claims, cap_claims;
  bcir_param    *params; int n_params, cap_params;
  bcir_ctype  ret;
  uint8_t  variadic;          /* the function is variadic: a trailing `...` after its named params */
  uint8_t  reproducible;      /* a C23 `[[reproducible]]`/`[[unsequenced]]` hint is on the definition --
                               * a fusion-legality signal. The hint is value-neutral, so the emit drops it
                               * (it is never re-spelled); recorded only for the dual-rail repro= summary. */
  uint8_t  static_fn;         /* source `static` on the definition (internal linkage). The default emit
                               * is static regardless; --linkable keeps `static` only when this is set
                               * (source-static honoring, the oracle's LoweredFunc.static_fn twin). */
  uint8_t  addr_in_init;      /* a file-scope initializer names this function (an ops table `{ handler }`):
                               * its address is taken, so callers the unit cannot see may reach it (the
                               * oracle's LoweredUnit.init_refs twin; read by the escape analysis) */
  uint32_t return_rid; uint8_t has_return;
  uint8_t  named_calls;       /* a claim calls a function by name, `c.call<kind>:X` -- a libc routine, a function another
                               * unit defines, as well as one in `calls`: the emit's naming reads the claims for the
                               * names they spell only then (CF-TYPEDEFSCOPE, `spelled_scan`). Emit-only. */
  char (*calls)[BCIR_CIR_NAME]; int n_calls, cap_calls;   /* callee names (R18 call graph) */
  bcir_static *statics; int n_statics, cap_statics;       /* static locals */
  bcir_host_literal *host_literals; int n_host_literals, cap_host_literals;
  bcir_ptr_extent *ptr_extents; int n_ptr_extents, cap_ptr_extents;
  bcir_qcast *qcasts; int n_qcasts, cap_qcasts;           /* the casts its calls' operands take (CF-QUALS) */
  bcir_qglobal *qglobals; int n_qglobals, cap_qglobals;   /* its qualified globals, as the emit names them
                                                           * (CF-LINKEMIT) */
  bcir_timing *timings; int n_timings, cap_timings;       /* the timings its statements carry, which its claims'
                                                           * `timing` index (PORT-3) */
  struct bcir_emit_names *emit_names;                     /* the names its objects emit as, built once per emission
                                                           * and read by every reference (CF-NAMECACHE); NULL
                                                           * otherwise. Emit-only; owned by the lowering's allocator. */
  char *block_types;                                      /* the untagged aggregates its block declarations define,
                                                           * `struct { ... } t[]`, as the typedef lines the emit opens
                                                           * the function with, `typedef <their tokens> __bcir_anonN;`
                                                           * (CSUB-2); NULL when none. Emit-only; owned by the
                                                           * lowering's allocator. */
} bcir_func;

/* A translation unit: a growable list of functions sharing struct definitions + a call graph. */
typedef struct bcir_unit {
  bcir_func *funcs; int n_funcs, cap_funcs;
} bcir_unit;

/* opcode name (for emission / diagnostics). */
const char *bcir_opcode_name(bcir_opcode op);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_CIR_H */
