/*===- bcir_serve.h - the serving loop's control plane: the paged KV page table and the token schema -------===
 *
 * N10 of the native port audit (docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md), the part of serving a native
 * server runs beside the decoder's numerics, which stay bcir_decode.c's and bcir_llama.c's:
 *
 *   - The page table of bcir/frontends/models/paged_kv.py's PagedKV. Construction is allocation: each page is a
 *     strided view, (page_size, row_elems) f32 elements at page * page_bytes, admitted against its bank by
 *     bcir_dma_admit (D-R4) before any token flows, the first page refused naming the page and the admission's
 *     bits. A row written past the capacity is refused (gem.kv_cache's law, pos <= capacity); each row written
 *     bumps the data_gen of the page that owns it (R11's currency); eviction, refused while the session is live
 *     (attention is full-context, so every page is still read), bumps the page's map_gen and frees its view.
 *     bcir_kv_append is the accounting of one row, called after the decoder has written it.
 *   - The output schema of bcir/frontends/models/serve.py's TokenDFA: a token-level DFA checked as
 *     check_token_dfa checks it, refusals as bits, one per kind of message the oracle writes; and one
 *     constrained step, _masked_argmax and the state's edge -- the admitted token whose logit is greatest, ties
 *     to the lowest id, a NaN never displacing the token before it -- with a state that admits no token refused
 *     as a deadlock rather than an id emitted off the schema.
 *
 * The DFA's one spelling: per state its entries (token, successor) in a run of `tokens` and `next`, the runs
 * delimited by `offsets` (n_states + 1, from 0, never falling), each run's tokens ascending. A token repeated in
 * a run is the oracle's duplicate (its edge map keeps the first entry, as this reader does); a run that falls is
 * refused (BCIR_DFA_BAD_ORDER), and so are offsets that do not delimit runs (BCIR_DFA_BAD_LAYOUT), neither of
 * which the oracle's tuples can spell.
 *
 *   - The generation session as the planner reads it (2026-12-03): decode_session_module's module written as the
 *     BKPI record planner_abi.encode_input writes for it, byte for byte, and certify_session's split certificate --
 *     both prefill arms planned by the native planner (bcir_kplan.h) and the prefill claims' realized costs summed.
 *
 * Freestanding: <stddef.h> and <stdint.h> (and bcir_dma.h; the session's record and certificate, bcir_kplan.h), no
 * heap, no libc, no recursion. The caller owns every array; a page table's page records are the caller's, n_pages
 * of them, and a certificate's scratch is the caller's.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_SERVE_H
#define BCIR_SERVE_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_dma.h"
#include "bcir_kplan.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BCIR_KV_MAX_CONTEXT (1u << 20) /* decode._MAX_REFERENCE_CONTEXT */
#define BCIR_KV_MAX_PAGES (1u << 16)   /* paged_kv._MAX_PAGES */
#define BCIR_KV_MIN_RID 5u             /* RIDs below 5 are the registry's own */

enum {
  BCIR_KV_OK = 0,
  BCIR_KV_ERR_ARG = 1,       /* a NULL (C only) */
  BCIR_KV_ERR_CAPACITY = 2,  /* capacity outside [1, BCIR_KV_MAX_CONTEXT] */
  BCIR_KV_ERR_PAGE_SIZE = 3, /* page_size outside [1, capacity] */
  BCIR_KV_ERR_RID = 4,       /* base_rid below BCIR_KV_MIN_RID */
  BCIR_KV_ERR_BANK = 5,      /* no such bank */
  BCIR_KV_ERR_PAGES = 6,     /* more pages than BCIR_KV_MAX_PAGES */
  BCIR_KV_ERR_RID_RANGE = 7, /* the page RIDs run past 2**32 - 1 */
  BCIR_KV_ERR_SPACE = 8,     /* fewer page records than pages (C only; *bad_page says how many it needs) */
  BCIR_KV_ERR_VIEW = 9,      /* a page's view refused: the page in *bad_page, bcir_dma_admit's bits in *bad_bits */
  BCIR_KV_ERR_FULL = 10,     /* a row past the capacity: the paging lie */
  BCIR_KV_ERR_FREED = 11,    /* a row into an evicted page: the use-after-free shape */
  BCIR_KV_ERR_POS = 12,      /* a position outside [0, capacity) */
  BCIR_KV_ERR_NO_PAGE = 13,  /* no such page */
  BCIR_KV_ERR_LIVE = 14,     /* eviction before the session completes: a numerics lie */
  BCIR_KV_ERR_EVICTED = 15   /* a page evicted twice: the double-free shape */
};

typedef struct bcir_kv_page {
  uint32_t rid;
  uint32_t map_gen;  /* bumped by the page's eviction */
  uint32_t data_gen; /* bumped by each row written into the page */
  uint32_t live;     /* 1 while the page holds its view, 0 once evicted */
} bcir_kv_page;

typedef struct bcir_kv_table {
  uint32_t capacity, page_size, n_pages, pos; /* pos: the rows written */
  uint32_t bank;
  uint64_t row_elems;  /* f32 elements a position holds: 2 * max(1, n_layers * kv_dim) */
  uint64_t page_bytes; /* page_size * row_elems * 4 */
  bcir_kv_page *pages;
} bcir_kv_table;

/* Allocate the page table: every check in the oracle's order, then each page's view admitted in turn; *t and
 * pages[0 .. n_pages) are written only when every page is admitted. *bad_page and *bad_bits (either may be NULL)
 * say which page was refused and why; on BCIR_KV_ERR_SPACE *bad_page is the page count the table needs. */
int bcir_kv_init(bcir_kv_table *t, uint32_t n_layers, uint32_t kv_dim, uint32_t capacity, uint32_t page_size,
                 const bcir_dma_bank *banks, uint32_t n_banks, uint32_t bank, uint32_t base_rid,
                 bcir_kv_page *pages, size_t max_pages, uint32_t *bad_page, unsigned *bad_bits);

/* The view page `p` holds (whether or not it is still live). */
int bcir_kv_view(const bcir_kv_table *t, uint32_t p, bcir_dma_view *view);

/* The page that owns position `pos`. */
int bcir_kv_page_of(const bcir_kv_table *t, uint64_t pos, uint32_t *page);

/* One row written: the capacity law, then the owning page's view, then its data_gen and the position. */
int bcir_kv_append(bcir_kv_table *t);

/* Evict page `p` once the session is complete: its map_gen bumps and its view, returned in *freed (may be
 * NULL), is free. */
int bcir_kv_evict(bcir_kv_table *t, uint32_t p, bcir_dma_view *freed);

#define BCIR_DFA_MAX_STATES (1u << 16)      /* serve._MAX_DFA_STATES */
#define BCIR_DFA_MAX_TRANSITIONS (1u << 20) /* serve._MAX_DFA_TRANSITIONS */

/* check refusals: the first three alone, the rest accumulating */
#define BCIR_DFA_BAD_VOCAB 0x001u       /* vocab_size below 1 */
#define BCIR_DFA_BAD_EMPTY 0x002u       /* no state */
#define BCIR_DFA_BAD_STATES 0x004u      /* more states than BCIR_DFA_MAX_STATES */
#define BCIR_DFA_BAD_START 0x008u       /* the start state is not a state */
#define BCIR_DFA_BAD_TRANSITIONS 0x010u /* more transitions than BCIR_DFA_MAX_TRANSITIONS: the walk stops there */
#define BCIR_DFA_BAD_TOKEN 0x020u       /* a token outside the vocab */
#define BCIR_DFA_BAD_DUPLICATE 0x040u   /* a token a state admits twice */
#define BCIR_DFA_BAD_TARGET 0x080u      /* an edge to a state that does not exist */
#define BCIR_DFA_BAD_ORDER 0x100u       /* a run of tokens that falls (C only) */
#define BCIR_DFA_BAD_LAYOUT 0x200u      /* a NULL, or offsets that do not delimit runs (C only, alone) */

enum {
  BCIR_DFA_OK = 0,
  BCIR_DFA_ERR_ARG = 1,     /* a NULL, a state that is not one, a token outside the logits */
  BCIR_DFA_ERR_DEADLOCK = 2 /* the state admits no token */
};

typedef struct bcir_token_dfa {
  uint32_t n_states, start;
  const uint32_t *offsets; /* n_states + 1 */
  const uint32_t *tokens;  /* offsets[n_states] */
  const uint32_t *next;    /* the successor of each entry */
} bcir_token_dfa;

/* check_token_dfa's verdict: 0, or the refusal bits. */
unsigned bcir_dfa_check(const bcir_token_dfa *dfa, uint32_t vocab_size);

/* One constrained step from `state` over logits[0 .. vocab): the admitted token in *token, its successor in
 * *next. `dfa` is one bcir_dfa_check admitted for this vocab. */
int bcir_dfa_step(const bcir_token_dfa *dfa, uint32_t state, const float *logits, uint32_t vocab, uint32_t *token,
                  uint32_t *next);

/* ---- the generation session as the planner reads it (N10) -----------------------------------------------------
 *
 * decode_session_module's module: four resources (TOK, WTS, KV, LOGITS: RIDs 1..4, every one declared in RAM, flat),
 * phase 0 the prefill -- one batched tile claim (id 1, op "gem.prefill", count max(1, prompt_len * n_layers),
 * reading TOK and WTS, writing KV), or, in the sequential arm, prompt_len decode-shaped claims -- then one decode
 * phase per generated token (ids 100 + t, op "gem.decode_step", count n_layers, reading TOK, WTS and KV, writing KV,
 * LOGITS and TOK), each phase depending on the one before. The sequential arm's prefill ids are 1..prompt_len, or,
 * from a prompt of 100 tokens, 100 + max_new onwards, so they never alias a decode claim.
 *
 * The record is the one planner_abi.encode_input writes for that module under the scope: resources indexed in
 * first-reference order (a session with no decode claim never names LOGITS), the ops sorted, and the measured
 * entries the module's claims read -- an entry whose op is not in the module, or whose count is not that op's claim
 * count, is left out, as the oracle leaves it out; version 1 when one is left in. The writer applies the decoder to
 * its own output, as the oracle's encoder does, so a record the planner would refuse is never written.
 *
 * The certificate is certify_session's: each arm planned by bcir_kp_plan, batched first, and the costs of its
 * prefill claims' steps summed. The oracle prices the module without the record; a scope the record cannot carry (a
 * constant past BCIR_KP_PARAM_MAX, a claim count past 2**32 - 1) or a plan whose score passes 2**63 - 1 is refused
 * here -- the declared domain, where the two agree exactly. */
#define BCIR_SESSION_PREFILL_ID 1u
#define BCIR_SESSION_DECODE_BASE 100u /* the decode claims' first id */

enum { BCIR_SESSION_OP_DECODE = 0, BCIR_SESSION_OP_PREFILL = 1 }; /* the ops' sorted order */

enum {
  BCIR_SESSION_OK = 0,
  BCIR_SESSION_ERR_ARG = 1,    /* a NULL, or a measured entry naming neither session op (C only) */
  BCIR_SESSION_ERR_SHAPE = 2,  /* decode_session_module's ValueError: n_layers or prompt_len below 1, or a context
                                * past BCIR_KV_MAX_CONTEXT */
  BCIR_SESSION_ERR_SPACE = 3,  /* the output or the scratch is short (C only): *need is what it takes */
  BCIR_SESSION_ERR_RECORD = 4, /* the record refused (encode_input's PlannerAbiError): its status in *why */
  BCIR_SESSION_ERR_PLAN = 5    /* the planner refused an arm (bcir_kp_plan): its status in *why */
};

typedef struct bcir_session_scope {
  uint32_t target[8];   /* cacheline, elem_bytes, gather_penalty, mem_unit, base_overhead, thermal_density,
                         * power_density, per_op_heat */
  uint32_t tiers[7][2]; /* (bw_factor, lat_factor) per MemTier */
  uint32_t theta[8];    /* Theta's fields in declaration order */
  uint32_t policy[12];  /* the policy's base weights */
  uint32_t n_widths;    /* 1 .. BCIR_KP_WIDTHS_MAX */
  uint32_t widths[BCIR_KP_WIDTHS_MAX];
} bcir_session_scope;

typedef struct bcir_session_measured {
  uint32_t op;    /* BCIR_SESSION_OP_DECODE or BCIR_SESSION_OP_PREFILL */
  uint32_t count; /* the claim count it was measured at */
  uint16_t code;  /* planner_abi.measured_code of its alternative */
  uint16_t q8;    /* its price, 1 .. 255 */
} bcir_session_measured;

/* The session's BKPI record into out[0 .. cap). BCIR_SESSION_ERR_SPACE (out may then be NULL) with *len the record's
 * size; on any other refusal *len is 0 and out[0 .. cap) is zeroed. *why is BCIR_OK unless the record or the plan
 * was refused. `batched` is 1 for the batched prefill, 0 for the sequential arm. */
int bcir_session_input(uint32_t n_layers, uint32_t prompt_len, uint32_t max_new, int batched,
                       const bcir_session_scope *scope, const bcir_session_measured *measured, size_t n_measured,
                       uint8_t *out, size_t cap, size_t *len, bcir_status *why);

typedef struct bcir_session_certificate {
  uint64_t prefill_batched;    /* the batched prefill claim's realized cost */
  uint64_t prefill_sequential; /* the sequential arm's prefill claims' realized costs, summed */
} bcir_session_certificate;

/* certify_session: both arms written into scratch[0 .. scratch_len) (any alignment), planned and priced. On
 * BCIR_SESSION_ERR_SPACE *need is what the arm that did not fit takes -- its record alone when even that did not
 * fit, and once one fits never less than the larger arm's record -- so a caller calling again with *need bytes
 * settles within four calls (the batched record, its plan, the sequential arm's plan). *cert is zeroed on a
 * refusal. */
int bcir_session_certify(uint32_t n_layers, uint32_t prompt_len, uint32_t max_new, const bcir_session_scope *scope,
                         const bcir_session_measured *measured, size_t n_measured, void *scratch,
                         size_t scratch_len, size_t *need, bcir_session_certificate *cert, bcir_status *why);

/* SessionCertificate.admitted: batching wins or ties, and the batched prefill costs something. */
int bcir_session_admitted(const bcir_session_certificate *cert);

#ifdef __cplusplus
}
#endif

#endif
