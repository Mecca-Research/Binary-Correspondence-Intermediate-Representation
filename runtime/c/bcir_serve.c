/*===- bcir_serve.c - the serving loop's control plane: the paged KV page table and the token schema -------===
 *
 * See bcir_serve.h. The checks run in the oracle's order (PagedKV.__init__, step_row, page_of, evict;
 * check_token_dfa), so an input wrong in several ways is refused for the same first reason on both rails.
 *===----------------------------------------------------------------------===*/
#include "bcir_serve.h"

/* a * b, or 0 with *bad set when it leaves 64 bits */
static uint64_t mul64(uint64_t a, uint64_t b, int *bad) {
  if (b && a > UINT64_MAX / b) {
    *bad = 1;
    return 0;
  }
  return a * b;
}

static void page_view(const bcir_kv_table *t, uint64_t offset, bcir_dma_view *v) {
  uint8_t *z = (uint8_t *)v;
  for (size_t k = 0; k < sizeof *v; k++) z[k] = 0;
  v->bank = t->bank;
  v->offset = offset;
  v->elem_bytes = 4;
  v->ndim = v->nstrides = 2;
  v->shape[0] = t->page_size;
  v->shape[1] = t->row_elems;
  v->strides[0] = t->row_elems;
  v->strides[1] = 1;
}

int bcir_kv_init(bcir_kv_table *t, uint32_t n_layers, uint32_t kv_dim, uint32_t capacity, uint32_t page_size,
                 const bcir_dma_bank *banks, uint32_t n_banks, uint32_t bank, uint32_t base_rid,
                 bcir_kv_page *pages, size_t max_pages, uint32_t *bad_page, unsigned *bad_bits) {
  if (bad_page) *bad_page = 0;
  if (bad_bits) *bad_bits = 0;
  if (!t || !banks || (max_pages && !pages)) return BCIR_KV_ERR_ARG;
  if (capacity < 1u || capacity > BCIR_KV_MAX_CONTEXT) return BCIR_KV_ERR_CAPACITY;
  if (page_size < 1u || page_size > capacity) return BCIR_KV_ERR_PAGE_SIZE;
  if (base_rid < BCIR_KV_MIN_RID) return BCIR_KV_ERR_RID;
  if (bank >= n_banks) return BCIR_KV_ERR_BANK;
  uint32_t n_pages = capacity / page_size + (capacity % page_size != 0u);
  if (n_pages > BCIR_KV_MAX_PAGES) return BCIR_KV_ERR_PAGES;
  if (base_rid > UINT32_MAX - (n_pages - 1u)) return BCIR_KV_ERR_RID_RANGE;
  if (max_pages < n_pages) {
    if (bad_page) *bad_page = n_pages;
    return BCIR_KV_ERR_SPACE;
  }
  /* one position: a K row and a V row per layer per kv head */
  uint64_t elems = (uint64_t)n_layers * kv_dim;
  bcir_kv_table nt;
  nt.capacity = capacity;
  nt.page_size = page_size;
  nt.n_pages = n_pages;
  nt.pos = 0;
  nt.bank = bank;
  nt.pages = pages;
  int bad = elems > UINT64_MAX / 2u;
  nt.row_elems = bad ? 0 : 2u * (elems ? elems : 1u);
  nt.page_bytes = mul64(mul64(page_size, nt.row_elems, &bad), 4u, &bad);
  for (uint32_t p = 0; p < n_pages; p++) {
    uint64_t offset = mul64(p, nt.page_bytes, &bad);
    unsigned bits = BCIR_DMA_BAD_OVERFLOW;
    if (!bad) {
      bcir_dma_view v;
      page_view(&nt, offset, &v);
      bits = bcir_dma_admit(&v, banks, n_banks);
    }
    if (bits) { /* D-R4, live: no view, no memory */
      if (bad_page) *bad_page = p;
      if (bad_bits) *bad_bits = bits;
      return BCIR_KV_ERR_VIEW;
    }
  }
  /* committed only after every page has passed */
  for (uint32_t p = 0; p < n_pages; p++) {
    pages[p].rid = base_rid + p;
    pages[p].map_gen = 0;
    pages[p].data_gen = 0;
    pages[p].live = 1;
  }
  *t = nt;
  return BCIR_KV_OK;
}

int bcir_kv_view(const bcir_kv_table *t, uint32_t p, bcir_dma_view *view) {
  if (!t || !t->pages || !view) return BCIR_KV_ERR_ARG;
  if (p >= t->n_pages) return BCIR_KV_ERR_NO_PAGE;
  page_view(t, (uint64_t)p * t->page_bytes, view); /* admitted at init: no wrap */
  return BCIR_KV_OK;
}

int bcir_kv_page_of(const bcir_kv_table *t, uint64_t pos, uint32_t *page) {
  if (!t || !t->pages || !page) return BCIR_KV_ERR_ARG;
  if (pos >= t->capacity) return BCIR_KV_ERR_POS;
  *page = (uint32_t)(pos / t->page_size);
  return BCIR_KV_OK;
}

int bcir_kv_append(bcir_kv_table *t) {
  if (!t || !t->pages) return BCIR_KV_ERR_ARG;
  if (t->pos >= t->capacity) return BCIR_KV_ERR_FULL;
  bcir_kv_page *pg = &t->pages[t->pos / t->page_size];
  if (!pg->live) return BCIR_KV_ERR_FREED;
  pg->data_gen++;
  t->pos++;
  return BCIR_KV_OK;
}

int bcir_kv_evict(bcir_kv_table *t, uint32_t p, bcir_dma_view *freed) {
  if (!t || !t->pages) return BCIR_KV_ERR_ARG;
  if (p >= t->n_pages) return BCIR_KV_ERR_NO_PAGE;
  if (t->pos < t->capacity) return BCIR_KV_ERR_LIVE;
  bcir_kv_page *pg = &t->pages[p];
  if (!pg->live) return BCIR_KV_ERR_EVICTED;
  pg->live = 0;
  pg->map_gen++;
  if (freed) page_view(t, (uint64_t)p * t->page_bytes, freed);
  return BCIR_KV_OK;
}

unsigned bcir_dfa_check(const bcir_token_dfa *d, uint32_t vocab_size) {
  if (!d) return BCIR_DFA_BAD_LAYOUT;
  if (vocab_size < 1u) return BCIR_DFA_BAD_VOCAB;
  uint32_t n = d->n_states;
  if (n < 1u) return BCIR_DFA_BAD_EMPTY;
  if (n > BCIR_DFA_MAX_STATES) return BCIR_DFA_BAD_STATES;
  /* the layout first: offsets from 0, never falling, and arrays behind every entry */
  if (!d->offsets || d->offsets[0] != 0u) return BCIR_DFA_BAD_LAYOUT;
  for (uint32_t s = 0; s < n; s++)
    if (d->offsets[s + 1u] < d->offsets[s]) return BCIR_DFA_BAD_LAYOUT;
  if (d->offsets[n] && (!d->tokens || !d->next)) return BCIR_DFA_BAD_LAYOUT;
  unsigned bits = 0;
  if (d->start >= n) bits |= BCIR_DFA_BAD_START;
  uint64_t transitions = 0;
  for (uint32_t s = 0; s < n; s++) {
    uint32_t lo = d->offsets[s], hi = d->offsets[s + 1u];
    /* the oracle counts a state's edges -- its distinct tokens -- before it reads the state */
    for (uint32_t e = lo; e < hi; e++)
      if (e == lo || d->tokens[e] != d->tokens[e - 1u]) transitions++;
    if (transitions > BCIR_DFA_MAX_TRANSITIONS) {
      bits |= BCIR_DFA_BAD_TRANSITIONS;
      break;
    }
    for (uint32_t e = lo; e < hi; e++) {
      uint32_t tok = d->tokens[e];
      if (e > lo && tok < d->tokens[e - 1u]) {
        bits |= BCIR_DFA_BAD_ORDER;
        continue;
      }
      if (e > lo && tok == d->tokens[e - 1u]) { /* the edge map keeps the first entry */
        if (tok < vocab_size) bits |= BCIR_DFA_BAD_DUPLICATE;
        continue;
      }
      if (tok >= vocab_size) bits |= BCIR_DFA_BAD_TOKEN;
      if (d->next[e] >= n) bits |= BCIR_DFA_BAD_TARGET;
    }
  }
  return bits;
}

int bcir_dfa_step(const bcir_token_dfa *d, uint32_t state, const float *logits, uint32_t vocab, uint32_t *token,
                  uint32_t *next) {
  if (!d || !d->offsets || !logits || !token || !next || state >= d->n_states) return BCIR_DFA_ERR_ARG;
  uint32_t lo = d->offsets[state], hi = d->offsets[state + 1u];
  if (lo == hi) return BCIR_DFA_ERR_DEADLOCK; /* refuse rather than emit off the schema */
  uint32_t best = lo;
  for (uint32_t e = lo; e < hi; e++) {
    if (d->tokens[e] >= vocab) return BCIR_DFA_ERR_ARG;
    /* ascending, a strict >: ties keep the lowest id, and a NaN displaces nothing */
    if (logits[d->tokens[e]] > logits[d->tokens[best]]) best = e;
  }
  *token = d->tokens[best];
  *next = d->next[best];
  return BCIR_DFA_OK;
}

/* ---- the generation session as the planner reads it (N10) ------------------------------------------------------ */

#define SS_TOK 0u /* resource indices, first-reference order */
#define SS_WTS 1u
#define SS_KV 2u
#define SS_LOGITS 3u

static const uint8_t ss_decode_op[] = "gem.decode_step";
static const uint8_t ss_prefill_op[] = "gem.prefill";
#define SS_DECODE_LEN (sizeof ss_decode_op - 1u)
#define SS_PREFILL_LEN (sizeof ss_prefill_op - 1u)

/* The module's shape: which ops it holds, at which index and claim count, and its section counts. */
typedef struct ss_shape {
  uint32_t n_phases, n_claims, n_refs, n_resources, n_ops, op_bytes, n_measured;
  uint32_t prefill_count;      /* the batched claim's count */
  uint32_t first_id;           /* the sequential arm's first prefill id */
  int has_prefill, has_decode; /* the ops present */
  uint32_t decode_index, prefill_index;
  uint64_t size;
} ss_shape;

static void ss_zero(void *p, size_t n) {
  uint8_t *z = (uint8_t *)p;
  for (size_t k = 0; k < n; k++) z[k] = 0;
}

/* the measured entry the module reads: its op present, at that op's claim count */
static int ss_reads(const ss_shape *sh, uint32_t n_layers, const bcir_session_measured *e) {
  if (e->op == BCIR_SESSION_OP_PREFILL) return sh->has_prefill && e->count == sh->prefill_count;
  return sh->has_decode && e->count == n_layers;
}

/* decode_session_module's checks, then the shape; BCIR_SESSION_ERR_RECORD with *why for a count no record holds */
static int ss_shape_of(uint32_t n_layers, uint32_t prompt_len, uint32_t max_new, int batched,
                       const bcir_session_scope *scope, const bcir_session_measured *measured, size_t n_measured,
                       ss_shape *sh, bcir_status *why) {
  ss_zero(sh, sizeof *sh);
  if (n_layers < 1u || prompt_len < 1u || prompt_len > BCIR_KV_MAX_CONTEXT ||
      max_new > BCIR_KV_MAX_CONTEXT - prompt_len)
    return BCIR_SESSION_ERR_SHAPE;
  uint32_t n_prefill = batched ? 1u : prompt_len; /* the prefill phase's claims */
  sh->n_phases = sh->n_claims = n_prefill + max_new;
  sh->has_prefill = batched != 0;
  sh->has_decode = !batched || max_new > 0u;
  sh->n_refs = batched ? 3u + 6u * max_new : 6u * (prompt_len + max_new);
  sh->n_resources = sh->has_decode ? 4u : 3u; /* LOGITS is named by a decode claim only */
  sh->n_ops = (uint32_t)sh->has_prefill + (uint32_t)sh->has_decode;
  sh->op_bytes = (sh->has_prefill ? (uint32_t)SS_PREFILL_LEN : 0u) + (sh->has_decode ? (uint32_t)SS_DECODE_LEN : 0u);
  sh->decode_index = 0u;
  sh->prefill_index = sh->has_decode ? 1u : 0u;
  sh->first_id = prompt_len < BCIR_SESSION_DECODE_BASE ? 1u : BCIR_SESSION_DECODE_BASE + max_new;
  uint64_t rows = (uint64_t)prompt_len * n_layers; /* max(1, rows * n_layers): both at least 1 */
  if (batched && rows > 0xFFFFFFFFull) { /* _pack_input: "a claim count ... is outside 0..2**32-1" */
    *why = BCIR_ERR_PLANNER;
    return BCIR_SESSION_ERR_RECORD;
  }
  sh->prefill_count = batched ? (uint32_t)rows : 0u;
  for (size_t k = 0; k < n_measured; k++) {
    if (measured[k].op != BCIR_SESSION_OP_DECODE && measured[k].op != BCIR_SESSION_OP_PREFILL)
      return BCIR_SESSION_ERR_ARG;
    if (ss_reads(sh, n_layers, &measured[k])) sh->n_measured++;
  }
  uint32_t nw = scope->n_widths <= BCIR_KP_WIDTHS_MAX ? scope->n_widths : BCIR_KP_WIDTHS_MAX;
  sh->size = (uint64_t)BCIR_KP_INPUT_HEADER_SIZE + BCIR_KP_SCOPE_SIZE + 4u * (uint64_t)nw +
             12u * (uint64_t)sh->n_phases + 4u * (uint64_t)(sh->n_phases - 1u) +
             (uint64_t)BCIR_KP_CLAIM_SIZE * sh->n_claims + 4u * (uint64_t)sh->n_refs +
             (uint64_t)BCIR_KP_RESOURCE_SIZE * sh->n_resources + 2u * (uint64_t)sh->n_ops + sh->op_bytes +
             (uint64_t)BCIR_KP_MEASURED_SIZE * sh->n_measured + BCIR_KP_CRC_SIZE;
  return BCIR_SESSION_OK;
}

typedef struct ss_w {
  uint8_t *p;
  size_t n;
} ss_w;

static void ss_put(ss_w *w, uint64_t v, unsigned bytes) {
  for (unsigned k = 0; k < bytes; k++) w->p[w->n++] = (uint8_t)(v >> (8u * k));
}

static void ss_claim(ss_w *w, uint32_t id, uint32_t count, uint32_t op, int decode) {
  ss_put(w, id, 4);
  ss_put(w, 15u, 1); /* Opcode.T_MACC */
  ss_put(w, 2u, 1);  /* Lane.T */
  ss_put(w, 4u, 1);  /* StrideClass.TILE */
  ss_put(w, 0u, 1);  /* Domain.RAM */
  ss_put(w, 0u, 1);  /* hazard: unique */
  ss_put(w, 1u, 1);  /* verify: bounds */
  ss_put(w, 0u, 2);  /* flags, flags2 */
  ss_put(w, count, 4);
  ss_put(w, op, 4);
  ss_put(w, decode ? 3u : 2u, 2); /* reads */
  ss_put(w, decode ? 3u : 1u, 2); /* writes */
  ss_put(w, 1u, 8);               /* stride_k */
  ss_put(w, 0u, 8);               /* offset */
  ss_put(w, BCIR_KP_NO_RESOURCE, 4); /* it reads: no primary index */
  ss_put(w, 0u, 4);
}

int bcir_session_input(uint32_t n_layers, uint32_t prompt_len, uint32_t max_new, int batched,
                       const bcir_session_scope *scope, const bcir_session_measured *measured, size_t n_measured,
                       uint8_t *out, size_t cap, size_t *len, bcir_status *why) {
  if (!len || !why) return BCIR_SESSION_ERR_ARG;
  *len = 0;
  *why = BCIR_OK;
  if (out) ss_zero(out, cap);
  if (!scope || (n_measured && !measured)) return BCIR_SESSION_ERR_ARG;
  ss_shape sh;
  int st = ss_shape_of(n_layers, prompt_len, max_new, batched, scope, measured, n_measured, &sh, why);
  if (st != BCIR_SESSION_OK) return st;
  if (sh.size > (uint64_t)SIZE_MAX) { /* past a 32-bit address space */
    *why = BCIR_ERR_OVERFLOW;
    return BCIR_SESSION_ERR_RECORD;
  }
  if (!out || cap < (size_t)sh.size) {
    *len = (size_t)sh.size;
    return BCIR_SESSION_ERR_SPACE;
  }
  if (scope->n_widths > BCIR_KP_WIDTHS_MAX) { /* more widths than the record holds: the decoder's PLANNER */
    *why = BCIR_ERR_PLANNER;
    return BCIR_SESSION_ERR_RECORD;
  }
  ss_w w = {out, 0};
  ss_put(&w, 0x49504B42u, 4); /* "BKPI" */
  ss_put(&w, sh.n_measured ? BCIR_KP_VERSION_MEASURED : BCIR_KP_VERSION, 2);
  ss_put(&w, 0u, 2);
  ss_put(&w, sh.n_phases, 4);
  ss_put(&w, sh.n_phases - 1u, 4); /* every phase but the first depends on the one before */
  ss_put(&w, sh.n_claims, 4);
  ss_put(&w, sh.n_refs, 4);
  ss_put(&w, sh.n_resources, 4);
  ss_put(&w, sh.n_ops, 4);
  ss_put(&w, sh.op_bytes, 4);
  ss_put(&w, scope->n_widths, 4);
  ss_put(&w, sh.n_measured, 4); /* version 0: the reserved word, zero */
  w.n += 20u;                   /* reserved, zeroed above */
  for (unsigned k = 0; k < 8u; k++) ss_put(&w, scope->target[k], 4);
  for (unsigned k = 0; k < 7u; k++) {
    ss_put(&w, scope->tiers[k][0], 4);
    ss_put(&w, scope->tiers[k][1], 4);
  }
  for (unsigned k = 0; k < 8u; k++) ss_put(&w, scope->theta[k], 4);
  for (unsigned k = 0; k < 12u; k++) ss_put(&w, scope->policy[k], 4);
  for (uint32_t k = 0; k < scope->n_widths; k++) ss_put(&w, scope->widths[k], 4);
  for (uint32_t p = 0; p < sh.n_phases; p++) {
    ss_put(&w, p, 4);
    ss_put(&w, p ? 1u : 0u, 4);
    ss_put(&w, 1u, 4);
  }
  for (uint32_t p = 1; p < sh.n_phases; p++) ss_put(&w, p - 1u, 4);
  uint32_t n_prefill = batched ? 1u : prompt_len;
  if (batched)
    ss_claim(&w, BCIR_SESSION_PREFILL_ID, sh.prefill_count, sh.prefill_index, 0);
  else
    for (uint32_t i = 0; i < prompt_len; i++) ss_claim(&w, sh.first_id + i, n_layers, sh.decode_index, 1);
  for (uint32_t t = 0; t < max_new; t++) ss_claim(&w, BCIR_SESSION_DECODE_BASE + t, n_layers, sh.decode_index, 1);
  for (uint32_t c = 0; c < sh.n_claims; c++) {
    if (batched && c < n_prefill) { /* reads TOK, WTS; writes KV */
      ss_put(&w, SS_TOK, 4);
      ss_put(&w, SS_WTS, 4);
      ss_put(&w, SS_KV, 4);
    } else { /* reads TOK, WTS, KV; writes KV, LOGITS, TOK */
      ss_put(&w, SS_TOK, 4);
      ss_put(&w, SS_WTS, 4);
      ss_put(&w, SS_KV, 4);
      ss_put(&w, SS_KV, 4);
      ss_put(&w, SS_LOGITS, 4);
      ss_put(&w, SS_TOK, 4);
    }
  }
  for (uint32_t r = 0; r < sh.n_resources; r++) ss_put(&w, 1u, 4); /* declared, RAM, flat, 0 */
  if (sh.has_decode) ss_put(&w, SS_DECODE_LEN, 2);
  if (sh.has_prefill) ss_put(&w, SS_PREFILL_LEN, 2);
  if (sh.has_decode)
    for (size_t k = 0; k < SS_DECODE_LEN; k++) ss_put(&w, ss_decode_op[k], 1);
  if (sh.has_prefill)
    for (size_t k = 0; k < SS_PREFILL_LEN; k++) ss_put(&w, ss_prefill_op[k], 1);
  for (size_t k = 0; k < n_measured; k++) {
    if (!ss_reads(&sh, n_layers, &measured[k])) continue;
    ss_put(&w, measured[k].op == BCIR_SESSION_OP_PREFILL ? sh.prefill_index : sh.decode_index, 4);
    ss_put(&w, measured[k].count, 4);
    ss_put(&w, measured[k].code, 2);
    ss_put(&w, measured[k].q8, 2);
  }
  ss_put(&w, bcir_crc32(out, w.n), 4);
  bcir_kp_input in;
  bcir_status ds = bcir_kp_decode_input(out, w.n, &in); /* the encoder refuses what the decoder refuses */
  if (ds != BCIR_OK) {
    ss_zero(out, cap);
    *why = ds;
    return BCIR_SESSION_ERR_RECORD;
  }
  *len = w.n;
  return BCIR_SESSION_OK;
}

/* One arm: its record, plan and prefill cost; *need what it takes when the scratch is short -- never less than
 * `floor`, the larger record, so a caller's second call holds either arm's record. */
static int ss_arm(uint32_t n_layers, uint32_t prompt_len, uint32_t max_new, int batched,
                  const bcir_session_scope *scope, const bcir_session_measured *measured, size_t n_measured,
                  uint8_t *scratch, size_t scratch_len, size_t floor, size_t *need, uint64_t *cost,
                  bcir_status *why) {
  size_t rec = 0;
  int st = bcir_session_input(n_layers, prompt_len, max_new, batched, scope, measured, n_measured, scratch,
                              scratch_len, &rec, why);
  if (st == BCIR_SESSION_ERR_SPACE) {
    *need = rec > floor ? rec : floor;
    return st;
  }
  if (st != BCIR_SESSION_OK) return st;
  bcir_kp_input in;
  bcir_status ps = bcir_kp_decode_input(scratch, rec, &in);
  size_t plan_bytes = 0, real_bytes = 0;
  if (ps == BCIR_OK) ps = bcir_kp_scratch_size(&in, &plan_bytes);
  if (ps == BCIR_OK) ps = bcir_kp_realization_size(&in, &real_bytes);
  if (ps == BCIR_OK && (plan_bytes > SIZE_MAX - rec || real_bytes > SIZE_MAX - rec - plan_bytes))
    ps = BCIR_ERR_OVERFLOW;
  if (ps != BCIR_OK) {
    *why = ps;
    return BCIR_SESSION_ERR_PLAN;
  }
  if (scratch_len - rec < plan_bytes + real_bytes) {
    *need = rec + plan_bytes + real_bytes > floor ? rec + plan_bytes + real_bytes : floor;
    return BCIR_SESSION_ERR_SPACE;
  }
  uint8_t *real = scratch + rec + plan_bytes;
  size_t real_len = 0;
  ps = bcir_kp_plan(&in, scratch + rec, plan_bytes, real, real_bytes, &real_len);
  if (ps != BCIR_OK) {
    *why = ps;
    return BCIR_SESSION_ERR_PLAN;
  }
  uint32_t lo = batched ? BCIR_SESSION_PREFILL_ID : (prompt_len < BCIR_SESSION_DECODE_BASE ? 1u
                                                     : BCIR_SESSION_DECODE_BASE + max_new);
  uint32_t n = batched ? 1u : prompt_len;
  uint64_t sum = 0; /* at most the score, which the planner holds under 2**63 */
  for (uint32_t s = 0; s < in.n_claims; s++) {
    const uint8_t *step = real + BCIR_KP_REALIZATION_HEADER_SIZE + (size_t)BCIR_KP_STEP_SIZE * s;
    uint32_t id = (uint32_t)step[0] | (uint32_t)step[1] << 8 | (uint32_t)step[2] << 16 | (uint32_t)step[3] << 24;
    if (id - lo >= n) continue; /* not a prefill claim */
    uint64_t c = 0;
    for (unsigned k = 0; k < 8u; k++) c |= (uint64_t)step[16u + k] << (8u * k);
    sum += c;
  }
  *cost = sum;
  return BCIR_SESSION_OK;
}

int bcir_session_certify(uint32_t n_layers, uint32_t prompt_len, uint32_t max_new, const bcir_session_scope *scope,
                         const bcir_session_measured *measured, size_t n_measured, void *scratch,
                         size_t scratch_len, size_t *need, bcir_session_certificate *cert, bcir_status *why) {
  if (!cert || !need || !why) return BCIR_SESSION_ERR_ARG;
  ss_zero(cert, sizeof *cert);
  *need = 0;
  *why = BCIR_OK;
  if (!scope || (n_measured && !measured) || (scratch_len && !scratch)) return BCIR_SESSION_ERR_ARG;
  /* the records' sizes first (a size query refuses only what the shape or a count refuses, batched first) */
  size_t sizes[2] = {0, 0};
  for (int arm = 0; arm < 2; arm++) {
    int st = bcir_session_input(n_layers, prompt_len, max_new, arm == 0, scope, measured, n_measured, NULL, 0,
                                &sizes[arm], why);
    if (st != BCIR_SESSION_ERR_SPACE) return st;
  }
  size_t floor = sizes[0] > sizes[1] ? sizes[0] : sizes[1];
  uint64_t batched = 0, sequential = 0;
  int st = ss_arm(n_layers, prompt_len, max_new, 1, scope, measured, n_measured, (uint8_t *)scratch, scratch_len,
                  floor, need, &batched, why);
  if (st == BCIR_SESSION_OK)
    st = ss_arm(n_layers, prompt_len, max_new, 0, scope, measured, n_measured, (uint8_t *)scratch, scratch_len,
                floor, need, &sequential, why);
  if (st != BCIR_SESSION_OK) return st;
  cert->prefill_batched = batched;
  cert->prefill_sequential = sequential;
  return BCIR_SESSION_OK;
}

int bcir_session_admitted(const bcir_session_certificate *cert) {
  return cert && cert->prefill_batched > 0u && cert->prefill_batched <= cert->prefill_sequential;
}
