/*===- bcir_kplan.c - the native K_BCIR planner (BKPI -> BKPR, version zero) -===
 *
 * See bcir_kplan.h. Each function names the oracle function it mirrors; the parity gate
 * (bcir/tests/planner_fixtures.py, `planner.parity`) holds the two byte for byte.
 *===----------------------------------------------------------------------===*/
#include "bcir_kplan.h"

/* ---- little-endian access (every scratch array is read and written through these, so the
 * caller's storage needs no alignment and no effective type) ------------------------------ */

static uint16_t kp_rd16(const uint8_t *p) { return (uint16_t)(p[0] | ((unsigned)p[1] << 8)); }
static uint32_t kp_rd32(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t kp_rd64(const uint8_t *p) {
  return (uint64_t)kp_rd32(p) | ((uint64_t)kp_rd32(p + 4) << 32);
}
static void kp_wr16(uint8_t *p, uint16_t v) {
  p[0] = (uint8_t)v;
  p[1] = (uint8_t)(v >> 8);
}
static void kp_wr32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)v;
  p[1] = (uint8_t)(v >> 8);
  p[2] = (uint8_t)(v >> 16);
  p[3] = (uint8_t)(v >> 24);
}
static void kp_wr64(uint8_t *p, uint64_t v) {
  kp_wr32(p, (uint32_t)v);
  kp_wr32(p + 4, (uint32_t)(v >> 32));
}
static void kp_zero(uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; i++) p[i] = 0;
}

/* ---- exact 128-bit arithmetic --------------------------------------------------------------
 * The declared domain keeps every multiplicand under 2**96 and every factor under 2**32, and
 * every path weight under 2**127 (docs/kernel/BCIR_PLANNER_ABI.md), so these never wrap. */

typedef struct kp_u128 {
  uint64_t lo, hi;
} kp_u128;

static kp_u128 kp_u(uint64_t x) {
  kp_u128 r;
  r.lo = x;
  r.hi = 0;
  return r;
}
static kp_u128 kp_add(kp_u128 a, kp_u128 b) {
  kp_u128 r;
  r.lo = a.lo + b.lo;
  r.hi = a.hi + b.hi + (r.lo < a.lo ? 1u : 0u);
  return r;
}
/* a * f, for a < 2**96 and f < 2**32 */
static kp_u128 kp_mul(kp_u128 a, uint32_t f) {
  uint64_t l0 = (a.lo & 0xFFFFFFFFu) * (uint64_t)f;
  uint64_t l1 = (a.lo >> 32) * (uint64_t)f;
  kp_u128 r;
  r.lo = l0 + (l1 << 32);
  r.hi = a.hi * (uint64_t)f + (l1 >> 32) + (r.lo < l0 ? 1u : 0u);
  return r;
}
static kp_u128 kp_shr8(kp_u128 a) {
  kp_u128 r;
  r.lo = (a.lo >> 8) | (a.hi << 56);
  r.hi = a.hi >> 8;
  return r;
}
static int kp_lt(kp_u128 a, kp_u128 b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
static int kp_eq(kp_u128 a, kp_u128 b) { return a.hi == b.hi && a.lo == b.lo; }
static int kp_fits63(kp_u128 a) { return a.hi == 0 && a.lo <= (uint64_t)INT64_MAX; }

/* ---- the model's vocabulary (bcir/model: Opcode, Lane, StrideClass, Domain) --------------- */

enum {
  OP_NOP = 0, OP_ADD = 3, OP_SUB = 4, OP_MUL = 5, OP_ATOMIC_ADD = 6, OP_ATOMIC_SUB = 7,
  OP_ATOMIC_XOR = 8, OP_CMPXCHG = 9, OP_BARRIER = 10, OP_PHASE_ENTER = 11, OP_PHASE_LEAVE = 12,
  OP_T_MACC = 15, OP_GEM_DISPATCH = 16, OP_PROV_NOTE = 17, OP_MAX = 17
};
enum { LANE_U = 0, LANE_UX = 1, LANE_T = 2, LANE_GGG = 3, LANE_A = 4, LANE_H = 5, LANE_MAX = 5 };
enum { SC_SCALAR = 0, SC_UNIT = 1, SC_STRIDED = 2, SC_CACHELINE = 3, SC_TILE = 4, SC_RANDOM = 5 };
enum { DOM_MMIO = 3, DOM_MAX = 5 };
enum { HAZ_UNIQUE = 0, HAZ_BARRIERED = 2, HAZ_COUNT = 3 };
enum { VER_EXACT = 2, VER_HASH = 3, VER_COUNT = 4 };
enum { ACC_HAM = 1, ACC_COUNT = 2 };
enum {
  F_VOLATILE = 1, F_DYNAMIC = 2, F_CALLEE_SIG = 4, F_TIMING = 8, F_LIFETIME = 16, F_IMM = 32,
  F_TOLERANCE = 64, F_QUANTIZED = 128, F2_PRECISION = 1
};
/* cost.DIMS */
enum { D_COMPUTE = 0, D_MEMORY = 1, D_FABRIC = 2, D_SYNC = 3, D_COMPILE = 4, D_THERMAL = 5,
       D_POWER = 6, D_RELIABILITY = 7, D_CONTENTION = 10, D_VERIFICATION = 11, D_N = 12 };
/* cost._DOMAIN_TIER: Domain -> MemTier (RAM, VRAM, NVM, MMIO, CXL, HBM -> DRAM, HBM, SSD, DRAM,
 * CXL, HBM). */
static const uint8_t kp_domain_tier[DOM_MAX + 1] = {3, 4, 6, 3, 5, 4};

/* claim record fields */
#define CL_ID(p)       kp_rd32((p) + 0)
#define CL_OPCODE(p)   ((p)[4])
#define CL_LANE(p)     ((p)[5])
#define CL_SC(p)       ((p)[6])
#define CL_DOMAIN(p)   ((p)[7])
#define CL_HAZARD(p)   ((p)[8])
#define CL_VERIFY(p)   ((p)[9])
#define CL_FLAGS(p)    ((p)[10])
#define CL_FLAGS2(p)   ((p)[11])
#define CL_COUNT(p)    kp_rd32((p) + 12)
#define CL_OP(p)       kp_rd32((p) + 16)
#define CL_NRD(p)      kp_rd16((p) + 20)
#define CL_NWR(p)      kp_rd16((p) + 22)
#define CL_STRIDE_K(p) kp_rd64((p) + 24)
#define CL_OFFSET(p)   kp_rd64((p) + 32)
#define CL_PRIMARY(p)  kp_rd32((p) + 40)
#define CL_RESERVED(p) kp_rd32((p) + 44)

/* ---- BKPI: the decoder -------------------------------------------------------------------- */

static uint64_t kp_input_size(uint32_t n_widths, uint32_t n_phases, uint32_t n_deps,
                              uint32_t n_claims, uint32_t n_refs, uint32_t n_resources,
                              uint32_t n_ops, uint32_t op_bytes, uint32_t n_measured) {
  return (uint64_t)BCIR_KP_INPUT_HEADER_SIZE + BCIR_KP_SCOPE_SIZE + 4u * (uint64_t)n_widths +
         12u * (uint64_t)n_phases + 4u * (uint64_t)n_deps +
         (uint64_t)BCIR_KP_CLAIM_SIZE * n_claims + 4u * (uint64_t)n_refs +
         (uint64_t)BCIR_KP_RESOURCE_SIZE * n_resources + 2u * (uint64_t)n_ops + op_bytes +
         (uint64_t)BCIR_KP_MEASURED_SIZE * n_measured + BCIR_KP_CRC_SIZE;
}

/* PX-3b-2: whether `code` names a measured alternative -- an instance's bit (1, 2, 4, 8), or
 * BCIR_KP_MEASURED_WORKERS | k for 1 .. 32767 workers (planner_abi.measured_alternative). */
static int kp_code_valid(uint32_t code) {
  if (code == 1u || code == 2u || code == 4u || code == 8u) return 1;
  return (code & BCIR_KP_MEASURED_WORKERS) && (code & ~BCIR_KP_MEASURED_WORKERS) != 0u &&
         code <= 0xFFFFu;
}

/* cost.spelled_as_opcode (PX-3b-2): an ASCII capital, then ASCII capitals, digits and
 * underscores -- the law rail's spelling of an op-less claim's op, which no measured entry names. */
static int kp_opcode_spelled(const uint8_t *s, size_t n) {
  if (n == 0u || s[0] < 'A' || s[0] > 'Z') return 0;
  for (size_t i = 1; i < n; i++)
    if (!((s[i] >= 'A' && s[i] <= 'Z') || (s[i] >= '0' && s[i] <= '9') || s[i] == '_')) return 0;
  return 1;
}

/* The measured entry i of a validated input: op index, count, code, q8. */
#define MS_OP(in, i)    kp_rd32((in)->data + (in)->off_measured + BCIR_KP_MEASURED_SIZE * (size_t)(i))
#define MS_COUNT(in, i) kp_rd32((in)->data + (in)->off_measured + BCIR_KP_MEASURED_SIZE * (size_t)(i) + 4u)
#define MS_CODE(in, i)  kp_rd16((in)->data + (in)->off_measured + BCIR_KP_MEASURED_SIZE * (size_t)(i) + 8u)
#define MS_Q8(in, i)    kp_rd16((in)->data + (in)->off_measured + BCIR_KP_MEASURED_SIZE * (size_t)(i) + 10u)

/* The entries a claim of op index `op` and `count` is offered: [first, first + n) of the table,
 * which is ascending by (op, count, code) -- a binary search for its lower bound. */
static uint32_t kp_measured_range(const bcir_kp_input *in, uint32_t op, uint32_t count,
                                  uint32_t *first) {
  uint32_t lo = 0, hi = in->n_measured;
  while (lo < hi) {
    uint32_t mid = lo + (hi - lo) / 2u, mop = MS_OP(in, mid);
    if (mop < op || (mop == op && MS_COUNT(in, mid) < count)) lo = mid + 1u;
    else hi = mid;
  }
  *first = lo;
  uint32_t n = 0;
  while (lo + n < in->n_measured && MS_OP(in, lo + n) == op && MS_COUNT(in, lo + n) == count) n++;
  return n;
}

static int kp_bytes_lt(const uint8_t *a, size_t na, const uint8_t *b, size_t nb) {
  size_t n = na < nb ? na : nb;
  for (size_t i = 0; i < n; i++)
    if (a[i] != b[i]) return a[i] < b[i];
  return na < nb;
}

bcir_status bcir_kp_decode_input(const uint8_t *data, size_t len, bcir_kp_input *out) {
  bcir_kp_input v;
  kp_zero((uint8_t *)&v, sizeof v);
  if (out) kp_zero((uint8_t *)out, sizeof *out);
  if (!out) return BCIR_ERR_NOSPACE;
  /* 1. the framing laws */
  if (!data || len < (size_t)BCIR_KP_INPUT_HEADER_SIZE + BCIR_KP_SCOPE_SIZE + BCIR_KP_CRC_SIZE)
    return BCIR_ERR_TRUNCATED;
  if (data[0] != 'B' || data[1] != 'K' || data[2] != 'P' || data[3] != 'I') return BCIR_ERR_MAGIC;
  uint16_t version = kp_rd16(data + 4);
  if (version != BCIR_KP_VERSION && version != BCIR_KP_VERSION_MEASURED) return BCIR_ERR_VERSION;
  if (kp_rd32(data + len - 4) != bcir_crc32(data, len - 4)) return BCIR_ERR_CRC;
  if (kp_rd16(data + 6) != 0) return BCIR_ERR_RESERVED;
  /* version 1's n_measured is @40; every other header byte past n_widths is reserved */
  for (size_t i = version == BCIR_KP_VERSION_MEASURED ? 44u : 40u; i < 64; i++)
    if (data[i]) return BCIR_ERR_RESERVED;
  /* 2. the counts, then the size */
  v.n_phases = kp_rd32(data + 8);
  v.n_deps = kp_rd32(data + 12);
  v.n_claims = kp_rd32(data + 16);
  v.n_refs = kp_rd32(data + 20);
  v.n_resources = kp_rd32(data + 24);
  v.n_ops = kp_rd32(data + 28);
  v.op_bytes = kp_rd32(data + 32);
  v.n_widths = kp_rd32(data + 36);
  v.n_measured = version == BCIR_KP_VERSION_MEASURED ? kp_rd32(data + 40) : 0u;
  if (v.n_widths < 1 || v.n_widths > BCIR_KP_WIDTHS_MAX) return BCIR_ERR_PLANNER;
  if (version == BCIR_KP_VERSION_MEASURED &&
      (v.n_measured < 1 || v.n_measured > BCIR_KP_MEASURED_MAX))
    return BCIR_ERR_PLANNER;
  if (v.n_phases > BCIR_KP_CLAIMS_MAX || v.n_claims > BCIR_KP_CLAIMS_MAX ||
      v.n_ops > BCIR_KP_CLAIMS_MAX || v.n_deps > BCIR_KP_REFS_MAX || v.n_refs > BCIR_KP_REFS_MAX ||
      v.n_resources > BCIR_KP_REFS_MAX || v.op_bytes > BCIR_KP_OP_BYTES_MAX)
    return BCIR_ERR_PLANNER;
  uint64_t size = kp_input_size(v.n_widths, v.n_phases, v.n_deps, v.n_claims, v.n_refs,
                                v.n_resources, v.n_ops, v.op_bytes, v.n_measured);
  if ((uint64_t)len < size) return BCIR_ERR_TRUNCATED;
  if ((uint64_t)len > size) return BCIR_ERR_TRAILING;
  v.data = data;
  v.len = len;
  v.off_widths = BCIR_KP_INPUT_HEADER_SIZE + BCIR_KP_SCOPE_SIZE;
  v.off_phases = v.off_widths + 4u * (size_t)v.n_widths;
  v.off_deps = v.off_phases + 12u * (size_t)v.n_phases;
  v.off_claims = v.off_deps + 4u * (size_t)v.n_deps;
  v.off_refs = v.off_claims + (size_t)BCIR_KP_CLAIM_SIZE * v.n_claims;
  v.off_resources = v.off_refs + 4u * (size_t)v.n_refs;
  v.off_op_lens = v.off_resources + (size_t)BCIR_KP_RESOURCE_SIZE * v.n_resources;
  v.off_ops = v.off_op_lens + 2u * (size_t)v.n_ops;
  v.off_measured = v.off_ops + (size_t)v.op_bytes;
  /* 3. the scope: target (8), tiers (14), theta (8), policy (12) */
  const uint8_t *sc = data + BCIR_KP_INPUT_HEADER_SIZE;
  uint32_t cacheline = kp_rd32(sc), elem_bytes = kp_rd32(sc + 4), mem_unit = kp_rd32(sc + 12);
  if (cacheline == 0 || (cacheline & (cacheline - 1u)) != 0) return BCIR_ERR_PLANNER;
  if (elem_bytes == 0 || mem_unit == 0) return BCIR_ERR_PLANNER;
  for (unsigned i = 0; i < 8; i++)
    if (kp_rd32(sc + 4u * i) > BCIR_KP_PARAM_MAX) return BCIR_ERR_PLANNER;
  for (unsigned i = 8; i < 22; i++) {
    uint32_t f = kp_rd32(sc + 4u * i);
    if (f < 1 || f > BCIR_KP_PARAM_MAX) return BCIR_ERR_PLANNER;
  }
  for (unsigned i = 22; i < 30; i++)
    if (kp_rd32(sc + 4u * i) > BCIR_KP_THETA_MAX) return BCIR_ERR_PLANNER;
  for (unsigned i = 30; i < 42; i++)
    if (kp_rd32(sc + 4u * i) > BCIR_KP_PARAM_MAX) return BCIR_ERR_PLANNER;
  /* 4. the widths, the phases */
  for (uint32_t i = 0; i < v.n_widths; i++) {
    uint32_t w = kp_rd32(data + v.off_widths + 4u * (size_t)i);
    if (w < 1 || w > BCIR_KP_PARAM_MAX) return BCIR_ERR_PLANNER;
  }
  uint64_t sum_deps = 0, sum_claims = 0;
  for (uint32_t i = 0; i < v.n_phases; i++) {
    const uint8_t *p = data + v.off_phases + 12u * (size_t)i;
    sum_deps += kp_rd32(p + 4);
    sum_claims += kp_rd32(p + 8);
  }
  if (sum_deps != v.n_deps || sum_claims != v.n_claims) return BCIR_ERR_PLANNER;
  /* 5. the resources, the op table */
  for (uint32_t i = 0; i < v.n_resources; i++) {
    const uint8_t *r = data + v.off_resources + BCIR_KP_RESOURCE_SIZE * (size_t)i;
    if (r[3]) return BCIR_ERR_RESERVED;
    if (r[0] > 1 || r[1] > DOM_MAX || r[2] >= ACC_COUNT) return BCIR_ERR_PLANNER;
    if (!r[0] && (r[1] || r[2])) return BCIR_ERR_PLANNER;
  }
  uint64_t sum_ops = 0;
  for (uint32_t i = 0; i < v.n_ops; i++) sum_ops += kp_rd16(data + v.off_op_lens + 2u * (size_t)i);
  if (sum_ops != v.op_bytes) return BCIR_ERR_PLANNER;
  size_t pos = v.off_ops, prev = 0, prev_len = 0;
  for (uint32_t i = 0; i < v.n_ops; i++) {
    size_t n = kp_rd16(data + v.off_op_lens + 2u * (size_t)i);
    if (!bcir_utf8_valid(data + pos, n)) return BCIR_ERR_UTF8;
    if (i && !kp_bytes_lt(data + prev, prev_len, data + pos, n)) return BCIR_ERR_PLANNER;
    prev = pos;
    prev_len = n;
    pos += n;
  }
  /* 5b. PX-3b-2: the measured table -- each entry's op an index naming a non-empty op never
   * spelled as an opcode, its count positive, its code an alternative's, its price 1 .. 255;
   * strictly ascending by (op, count, code); at most BCIR_KP_MEASURED_PER_KEY_MAX entries sharing
   * an op and count. The entries ascend by op, so one forward walk of the op table finds each
   * entry's bytes (`at_off`, op `at_op`'s): linear in the record. */
  uint32_t run = 0, at_op = 0;
  size_t at_off = v.off_ops;
  for (uint32_t i = 0; i < v.n_measured; i++) {
    uint32_t op = MS_OP(&v, i), count = MS_COUNT(&v, i), code = MS_CODE(&v, i), q8 = MS_Q8(&v, i);
    if (op >= v.n_ops || kp_rd16(data + v.off_op_lens + 2u * (size_t)op) == 0)
      return BCIR_ERR_PLANNER;
    if (op < at_op) return BCIR_ERR_PLANNER; /* not ascending by op */
    while (at_op < op) at_off += kp_rd16(data + v.off_op_lens + 2u * (size_t)at_op++);
    if (kp_opcode_spelled(data + at_off, kp_rd16(data + v.off_op_lens + 2u * (size_t)op)))
      return BCIR_ERR_PLANNER;
    if (count < 1u) return BCIR_ERR_PLANNER;
    if (!kp_code_valid(code)) return BCIR_ERR_PLANNER;
    if (q8 < 1u || q8 > 255u) return BCIR_ERR_PLANNER;
    if (i) {
      uint32_t pop = MS_OP(&v, i - 1u), pcount = MS_COUNT(&v, i - 1u), pcode = MS_CODE(&v, i - 1u);
      if (!(pop < op || (pop == op && (pcount < count || (pcount == count && pcode < code)))))
        return BCIR_ERR_PLANNER;
      run = pop == op && pcount == count ? run + 1u : 1u;
    } else {
      run = 1u;
    }
    if (run > BCIR_KP_MEASURED_PER_KEY_MAX) return BCIR_ERR_PLANNER;
  }
  /* 6. each claim, in order */
  uint64_t ref_pos = 0;
  uint32_t next_resource = 0;
  for (uint32_t c = 0; c < v.n_claims; c++) {
    const uint8_t *cl = data + v.off_claims + (size_t)BCIR_KP_CLAIM_SIZE * c;
    if (CL_RESERVED(cl)) return BCIR_ERR_RESERVED;
    if (CL_OPCODE(cl) > OP_MAX || CL_LANE(cl) > LANE_MAX || CL_SC(cl) > SC_RANDOM ||
        CL_DOMAIN(cl) > DOM_MAX || CL_HAZARD(cl) >= HAZ_COUNT || CL_VERIFY(cl) >= VER_COUNT ||
        (CL_FLAGS2(cl) & ~F2_PRECISION) != 0 || CL_OP(cl) >= v.n_ops)
      return BCIR_ERR_PLANNER;
    uint32_t operands = (uint32_t)CL_NRD(cl) + CL_NWR(cl);
    if (operands > BCIR_KP_OPERANDS_MAX) return BCIR_ERR_PLANNER;
    if (operands > (uint64_t)v.n_refs - ref_pos) return BCIR_ERR_PLANNER;
    for (uint32_t k = 0; k < operands; k++) {
      uint32_t x = kp_rd32(data + v.off_refs + 4u * (size_t)(ref_pos + k));
      if (x > next_resource || x >= v.n_resources) return BCIR_ERR_PLANNER;
      if (x == next_resource) next_resource++;
    }
    ref_pos += operands;
    uint32_t primary = CL_PRIMARY(cl);
    if (primary != BCIR_KP_NO_RESOURCE) {
      if (CL_NRD(cl) || primary > next_resource || primary >= v.n_resources)
        return BCIR_ERR_PLANNER;
      if (!data[v.off_resources + BCIR_KP_RESOURCE_SIZE * (size_t)primary]) return BCIR_ERR_PLANNER;
      if (primary == next_resource) next_resource++;
    }
  }
  /* 7. every operand and resource accounted for */
  if (ref_pos != v.n_refs) return BCIR_ERR_PLANNER;
  if (next_resource != v.n_resources) return BCIR_ERR_PLANNER;
  *out = v;
  return BCIR_OK;
}

/* ---- the planner's working set --------------------------------------------------------------
 * Byte offsets into the caller's scratch; every array is little-endian u32 or u8. */

typedef struct kp_layout {
  uint64_t ph_tab, ph_color, ph_stack, ph_dep, ph_claim, topo, pos_claim, pos_phase, cl_ref,
      rdver, res_ver, res_vstamp, res_bstamp, id_tab, id_stamp, op_seen, ms_seen, pos_mode,
      node_start, pred, chosen, total;
  uint32_t cap_p, cap_c;
  uint64_t n_nodes;
} kp_layout;

static uint32_t kp_pow2_at_least(uint64_t n) {
  uint32_t c = 2;
  while (c < n) c <<= 1;
  return c;
}

static int kp_is_reduce_gather(const bcir_kp_input *in, uint32_t op) {
  static const char name[] = "reduce.gather";
  size_t off = in->off_ops;
  for (uint32_t i = 0; i < op; i++) off += kp_rd16(in->data + in->off_op_lens + 2u * (size_t)i);
  size_t n = kp_rd16(in->data + in->off_op_lens + 2u * (size_t)op);
  if (n != sizeof name - 1u) return 0;
  for (size_t i = 0; i < n; i++)
    if (in->data[off + i] != (uint8_t)name[i]) return 0;
  return 1;
}

/* The op index spelled "reduce.gather", or n_ops when the table has none (it is sorted, but a
 * linear scan keeps this trivially the same predicate as `claim.op == "reduce.gather"`). */
static uint32_t kp_reduce_gather_op(const bcir_kp_input *in) {
  for (uint32_t i = 0; i < in->n_ops; i++)
    if (kp_is_reduce_gather(in, i)) return i;
  return in->n_ops;
}

/* realize._geometry: the ascending unique widths, the cacheline-bucket width, the tile width */
typedef struct kp_geom {
  uint32_t uw[BCIR_KP_WIDTHS_MAX];
  unsigned n_uw;
  uint32_t ux, tile;
} kp_geom;

static void kp_geometry(const bcir_kp_input *in, kp_geom *g) {
  g->n_uw = 0;
  for (uint32_t i = 0; i < in->n_widths; i++) {
    uint32_t w = kp_rd32(in->data + in->off_widths + 4u * (size_t)i);
    unsigned k = 0;
    while (k < g->n_uw && g->uw[k] < w) k++;
    if (k < g->n_uw && g->uw[k] == w) continue;
    for (unsigned m = g->n_uw; m > k; m--) g->uw[m] = g->uw[m - 1];
    g->uw[k] = w;
    g->n_uw++;
  }
  uint32_t widest = g->uw[g->n_uw - 1];
  uint32_t last = kp_rd32(in->data + in->off_widths + 4u * (size_t)(in->n_widths - 1u));
  g->ux = widest < 8u ? widest : 8u;
  g->tile = last < 16u ? last : 16u;
}

/* realize.UNMEASURED_OPCODES: the control ops and the barrier, never offered a measured
 * alternative (PX-3b-2). */
static int kp_unmeasured(uint8_t op) {
  return op == OP_NOP || op == OP_PHASE_ENTER || op == OP_PHASE_LEAVE || op == OP_PROV_NOTE ||
         op == OP_BARRIER;
}

/* How many measured entries a claim is offered (PX-3b-2): the table's entries naming its op
 * and count, none for an unmeasured opcode; `first` the first of them. */
static uint32_t kp_measured_hits(const bcir_kp_input *in, const uint8_t *cl, uint32_t *first) {
  *first = 0;
  if (!in->n_measured || kp_unmeasured(CL_OPCODE(cl))) return 0;
  return kp_measured_range(in, CL_OP(cl), CL_COUNT(cl), first);
}

/* How many realizations realize._offer_rows enumerates for a claim: its own, each also run
 * each measured entry it is offered. */
static unsigned kp_row_count(const bcir_kp_input *in, const uint8_t *cl, const kp_geom *g,
                             uint32_t reduce_gather) {
  uint8_t op = CL_OPCODE(cl), sc = CL_SC(cl);
  unsigned own;
  uint32_t first;
  if (op == OP_NOP || op == OP_PHASE_ENTER || op == OP_PHASE_LEAVE || op == OP_PROV_NOTE) return 1;
  if (op == OP_BARRIER) return 1;
  if (op >= OP_ATOMIC_ADD && op <= OP_CMPXCHG) own = 1;
  else if (CL_OP(cl) == reduce_gather) own = 2;
  else if (sc == SC_UNIT || sc == SC_SCALAR) own = g->n_uw;
  else if (sc == SC_STRIDED || sc == SC_CACHELINE) own = 2;
  else own = 1; /* RANDOM, TILE */
  return own * (1u + kp_measured_hits(in, cl, &first));
}

static bcir_status kp_plan_layout(const bcir_kp_input *in, kp_layout *L) {
  /* The one invariant the geometry indexes by: a record bcir_kp_decode_input accepted holds it,
   * and a hand-built bcir_kp_input that does not is refused here, before kp_geometry reads
   * uw[n_uw - 1] or inserts past uw[BCIR_KP_WIDTHS_MAX - 1]. */
  if (in->n_widths == 0 || in->n_widths > BCIR_KP_WIDTHS_MAX) return BCIR_ERR_PLANNER;
  kp_geom g;
  kp_geometry(in, &g);
  uint32_t reduce_gather = kp_reduce_gather_op(in);
  uint64_t nodes = 0;
  for (uint32_t c = 0; c < in->n_claims; c++)
    nodes += kp_row_count(in, in->data + in->off_claims + (size_t)BCIR_KP_CLAIM_SIZE * c, &g,
                          reduce_gather);
  uint64_t np = in->n_phases, nc = in->n_claims, o = 0;
  L->cap_p = kp_pow2_at_least(2u * np);
  L->cap_c = kp_pow2_at_least(2u * nc);
  L->n_nodes = nodes;
  L->ph_tab = o;     o += 4u * (uint64_t)L->cap_p;
  L->ph_color = o;   o += np;
  L->ph_stack = o;   o += 8u * np;
  L->ph_dep = o;     o += 4u * np;
  L->ph_claim = o;   o += 4u * np;
  L->topo = o;       o += 4u * np;
  L->pos_claim = o;  o += 4u * nc;
  L->pos_phase = o;  o += 4u * nc;
  L->cl_ref = o;     o += 4u * nc;
  L->rdver = o;      o += 4u * (uint64_t)in->n_refs;
  L->res_ver = o;    o += 4u * (uint64_t)in->n_resources;
  L->res_vstamp = o; o += 4u * (uint64_t)in->n_resources;
  L->res_bstamp = o; o += 4u * (uint64_t)in->n_resources;
  L->id_tab = o;     o += 4u * (uint64_t)L->cap_c;
  L->id_stamp = o;   o += 4u * (uint64_t)L->cap_c;
  L->op_seen = o;    o += ((uint64_t)in->n_ops + 7u) / 8u;
  L->ms_seen = o;    o += in->n_measured;
  L->pos_mode = o;   o += nc;
  L->node_start = o; o += 4u * (nc + 1u);
  L->pred = o;       o += nodes;
  L->chosen = o;     o += nc;
  L->total = o;
  if (o > (uint64_t)SIZE_MAX) return BCIR_ERR_OVERFLOW;
  return BCIR_OK;
}

bcir_status bcir_kp_scratch_size(const bcir_kp_input *in, size_t *bytes) {
  if (bytes) *bytes = 0;
  if (!in || !in->data || !bytes) return BCIR_ERR_NOSPACE;
  kp_layout L;
  bcir_status st = kp_plan_layout(in, &L);
  if (st != BCIR_OK) return st;
  *bytes = (size_t)L.total;
  return BCIR_OK;
}

bcir_status bcir_kp_realization_size(const bcir_kp_input *in, size_t *bytes) {
  if (bytes) *bytes = 0;
  if (!in || !in->data || !bytes) return BCIR_ERR_NOSPACE;
  uint64_t n = (uint64_t)BCIR_KP_REALIZATION_HEADER_SIZE +
               (uint64_t)BCIR_KP_STEP_SIZE * in->n_claims + BCIR_KP_CRC_SIZE;
  if (n > (uint64_t)SIZE_MAX) return BCIR_ERR_OVERFLOW;
  *bytes = (size_t)n;
  return BCIR_OK;
}

/* ---- the planner -------------------------------------------------------------------------- */

typedef struct kp_ctx {
  const bcir_kp_input *in;
  uint8_t *s; /* scratch */
  kp_layout L;
  kp_geom g;
  uint32_t target[8]; /* cacheline, elem_bytes, gather_penalty, mem_unit, base_overhead,
                       * thermal_density, power_density, per_op_heat */
  uint32_t tier_bw[7], tier_lat[7];
  uint32_t w[D_N]; /* weights.weights(): the policy folded with Theta */
  int hot;         /* Theta.thermal >= 60 */
  uint32_t reduce_gather;
} kp_ctx;

enum { T_CACHELINE = 0, T_ELEM = 1, T_GATHER = 2, T_MEM_UNIT = 3, T_OVERHEAD = 4, T_THERMAL = 5,
       T_POWER = 6, T_HEAT = 7 };

#define S32(off, i)        kp_rd32(x->s + (off) + 4u * (uint64_t)(i))
#define S32_SET(off, i, v) kp_wr32(x->s + (off) + 4u * (uint64_t)(i), (v))

static const uint8_t *kp_claim(const kp_ctx *x, uint32_t c) {
  return x->in->data + x->in->off_claims + (size_t)BCIR_KP_CLAIM_SIZE * c;
}
static uint32_t kp_ref(const kp_ctx *x, uint64_t k) {
  return kp_rd32(x->in->data + x->in->off_refs + 4u * (size_t)k);
}
static const uint8_t *kp_resource(const kp_ctx *x, uint32_t r) {
  return x->in->data + x->in->off_resources + BCIR_KP_RESOURCE_SIZE * (size_t)r;
}

/* weights.weights(h, theta, phase, policy) */
static void kp_weights(kp_ctx *x) {
  const uint8_t *sc = x->in->data + BCIR_KP_INPUT_HEADER_SIZE;
  uint32_t thermal = kp_rd32(sc + 88), power = kp_rd32(sc + 92), mem = kp_rd32(sc + 96),
           contention = kp_rd32(sc + 100), wear = kp_rd32(sc + 108);
  for (unsigned i = 0; i < D_N; i++) x->w[i] = kp_rd32(sc + 120 + 4u * i);
  x->w[D_THERMAL] += thermal / 20u;
  x->w[D_POWER] += power / 20u;
  x->w[D_RELIABILITY] += (thermal + wear) / 50u;
  x->w[D_MEMORY] += mem / 40u;
  x->w[D_FABRIC] += mem / 60u;
  x->w[D_CONTENTION] += contention / 40u;
  x->hot = thermal >= 60u;
}

/* One realization: realize._offer_rows' spec (lane, width, name, stride penalty, extra
 * compile) and -- PX-3b-2 -- the measured alternative it runs (code 0: its own; else the code
 * and the price that scales its compute and memory axes). */
typedef struct kp_spec {
  uint8_t lane, name;
  uint16_t code, q8;
  uint32_t width, sp, extra;
} kp_spec;

static uint32_t kp_bit_length(uint64_t v) {
  uint32_t n = 0;
  while (v) {
    n++;
    v >>= 1;
  }
  return n;
}

static unsigned kp_specs(const kp_ctx *x, const uint8_t *cl, int ham, kp_spec *out) {
  uint8_t op = CL_OPCODE(cl), sc = CL_SC(cl);
  unsigned n = 0;
#define KP_SPEC(L_, W_, N_, SP_, EX_) \
  (out[n].lane = (uint8_t)(L_), out[n].width = (W_), out[n].name = (uint8_t)(N_), \
   out[n].sp = (SP_), out[n].extra = (EX_), out[n].code = 0u, out[n].q8 = 0u, n++)
  if (op == OP_NOP || op == OP_PHASE_ENTER || op == OP_PHASE_LEAVE || op == OP_PROV_NOTE) {
    KP_SPEC(LANE_H, 1u, BCIR_KP_NAME_NOOP, 0u, 0u);
    return n;
  }
  if (op == OP_BARRIER) {
    KP_SPEC(LANE_H, 1u, BCIR_KP_NAME_BARRIER, 0u, 0u);
    return n;
  }
  uint32_t gp = x->target[T_GATHER];
  if (ham) {
    uint32_t count = CL_COUNT(cl);
    uint64_t nn = count > 1u ? count : 1u;
    uint32_t b = kp_bit_length(nn - 1u);
    gp = b > 1u ? b : 1u;
  }
  if (op >= OP_ATOMIC_ADD && op <= OP_CMPXCHG) { /* one realization, measured too (PX-3b-2) */
    KP_SPEC(LANE_A, 1u, BCIR_KP_NAME_ATOMIC, 1u, 0u);
  } else if (CL_OP(cl) == x->reduce_gather) {
    KP_SPEC(LANE_U, 1u, BCIR_KP_NAME_BLOCKED, 1u, 0u);
    KP_SPEC(LANE_GGG, 1u, BCIR_KP_NAME_GATHER, gp, 0u);
  } else if (sc == SC_UNIT || sc == SC_SCALAR) {
    for (unsigned i = 0; i < x->g.n_uw; i++) {
      uint32_t w = x->g.uw[i];
      if (w == 1u)
        KP_SPEC(CL_LANE(cl), 1u, BCIR_KP_NAME_SCALAR, 1u, 0u);
      else
        KP_SPEC(LANE_U, w, BCIR_KP_NAME_VEC, 1u, 0u);
    }
  } else if (sc == SC_STRIDED) {
    /* realize._stride_penalty: min(max(stride_k, 1), cacheline // elem_bytes) */
    int64_t k = (int64_t)CL_STRIDE_K(cl);
    uint32_t cap = x->target[T_CACHELINE] / x->target[T_ELEM];
    uint64_t kk = k > 1 ? (uint64_t)k : 1u;
    KP_SPEC(LANE_U, 1u, BCIR_KP_NAME_STRIDED, kk < cap ? (uint32_t)kk : cap, 0u);
    KP_SPEC(LANE_GGG, 1u, BCIR_KP_NAME_GATHER, gp, 0u);
  } else if (sc == SC_CACHELINE) {
    KP_SPEC(LANE_UX, x->g.ux, BCIR_KP_NAME_UX_BUCKET, 2u, CL_COUNT(cl) / 4u);
    KP_SPEC(LANE_GGG, 1u, BCIR_KP_NAME_GATHER, gp, 0u);
  } else if (sc == SC_RANDOM) {
    KP_SPEC(LANE_GGG, 1u, BCIR_KP_NAME_GATHER, gp, 0u);
  } else { /* SC_TILE */
    KP_SPEC(LANE_T, x->g.tile, BCIR_KP_NAME_TILE, 1u, 0u);
  }
#undef KP_SPEC
  /* PX-3b-2: each own realization run each measured entry the claim is offered, in the order
   * (realization, then entry) -- the rows realize._offer_rows appends after its own */
  uint32_t first, hits = kp_measured_hits(x->in, cl, &first);
  unsigned own = n;
  for (unsigned k = 0; k < own; k++)
    for (uint32_t e = 0; e < hits; e++) {
      out[n] = out[k];
      out[n].code = MS_CODE(x->in, first + e);
      out[n].q8 = MS_Q8(x->in, first + e);
      n++;
    }
  return n;
}

enum { MODE_PLAIN = 0, MODE_CSE = 1, MODE_DEFOREST = 2 };

/* realize._base_cost, then the intra-phase discount (the Q8 couple). `base` has 12 entries. */
static void kp_base(const kp_ctx *x, const uint8_t *cl, const kp_spec *sp, uint32_t bw_f,
                    uint32_t lat_f, unsigned mode, kp_u128 *base) {
  uint32_t count = CL_COUNT(cl);
  uint64_t n = count > 1u ? count : 1u;
  uint32_t streams = (uint32_t)CL_NRD(cl) + CL_NWR(cl);
  uint64_t ceil = (n + sp->width - 1u) / sp->width;
  uint8_t op = CL_OPCODE(cl);
  for (unsigned i = 0; i < D_N; i++) base[i] = kp_u(0);
  if (op == OP_NOP || op == OP_PHASE_ENTER || op == OP_PHASE_LEAVE || op == OP_PROV_NOTE) {
    /* the zero vector */
  } else if (op == OP_BARRIER) {
    base[D_SYNC] = kp_u(16u);
  } else {
    uint64_t compute = 0;
    if (op == OP_ADD || op == OP_SUB || op == OP_MUL) compute = ceil;
    else if (op == OP_T_MACC) compute = ceil * 2u;
    kp_u128 mem_shared = kp_shr8(kp_mul(
        kp_mul(kp_mul(kp_u(n), streams), x->target[T_MEM_UNIT]), bw_f));
    kp_u128 access = kp_mul(kp_mul(kp_mul(kp_mul(kp_u(ceil), streams), x->target[T_OVERHEAD]),
                                   sp->sp),
                            lat_f);
    uint64_t heat = ceil * x->target[T_HEAT];
    base[D_COMPUTE] = kp_u(compute);
    base[D_MEMORY] = kp_add(mem_shared, kp_shr8(access));
    base[D_COMPILE] = kp_u(sp->extra);
    base[D_THERMAL] = kp_u((uint64_t)sp->width * x->target[T_THERMAL] + heat);
    base[D_POWER] = kp_u((uint64_t)sp->width * x->target[T_POWER] + heat);
    uint8_t ver = CL_VERIFY(cl);
    base[D_VERIFICATION] = kp_u(ver == VER_EXACT || ver == VER_HASH ? n : 0u);
  }
  if (mode == MODE_CSE) {
    /* realize._cse_memory_q8: ((1 + |wr|) * 256) // max(1, |rd| + |wr|) */
    uint32_t full = streams ? streams : 1u;
    uint32_t q = ((1u + CL_NWR(cl)) * 256u) / full;
    base[D_COMPUTE] = kp_u(0);
    base[D_MEMORY] = kp_shr8(kp_mul(base[D_MEMORY], q));
  } else if (mode == MODE_DEFOREST) {
    base[D_MEMORY] = kp_shr8(kp_mul(base[D_MEMORY], 192u));
  }
  if (sp->code) { /* PX-3b-2: a measured alternative, priced after the discount */
    base[D_COMPUTE] = kp_shr8(kp_mul(base[D_COMPUTE], sp->q8));
    base[D_MEMORY] = kp_shr8(kp_mul(base[D_MEMORY], sp->q8));
  }
}

/* realize._edge_cost_pair */
static void kp_edge(const kp_ctx *x, const kp_u128 *base, int hot, kp_u128 *plain,
                    kp_u128 *fused) {
  kp_u128 rest = kp_u(0);
  for (unsigned i = 0; i < D_N; i++) {
    if (i == D_MEMORY) continue;
    kp_u128 b = base[i];
    if (hot && (i == D_THERMAL || i == D_POWER)) b = kp_shr8(kp_mul(b, 320u));
    rest = kp_add(rest, kp_mul(b, x->w[i]));
  }
  *plain = kp_add(rest, kp_mul(base[D_MEMORY], x->w[D_MEMORY]));
  *fused = kp_add(rest, kp_mul(kp_shr8(kp_mul(base[D_MEMORY], 192u)), x->w[D_MEMORY]));
}

/* realize.cse_eligible */
static int kp_cse_eligible(const kp_ctx *x, const uint8_t *cl, uint32_t ref0) {
  uint8_t op = CL_OPCODE(cl), fl = CL_FLAGS(cl);
  if (CL_NRD(cl) == 0) return 0;
  if (CL_HAZARD(cl) != HAZ_UNIQUE || (fl & F_VOLATILE)) return 0;
  if ((op >= OP_ATOMIC_ADD && op <= OP_CMPXCHG) || op == OP_BARRIER || op == OP_PHASE_ENTER ||
      op == OP_PHASE_LEAVE || op == OP_GEM_DISPATCH || op == OP_PROV_NOTE)
    return 0;
  if (fl & (F_CALLEE_SIG | F_TIMING | F_LIFETIME)) return 0;
  if (CL_LANE(cl) == LANE_GGG || CL_SC(cl) == SC_RANDOM) return 0;
  if ((fl & (F_IMM | F_TOLERANCE | F_QUANTIZED)) || (CL_FLAGS2(cl) & F2_PRECISION)) return 0;
  if (CL_DOMAIN(cl) == DOM_MMIO) return 0;
  uint32_t operands = (uint32_t)CL_NRD(cl) + CL_NWR(cl);
  for (uint32_t k = 0; k < operands; k++) {
    const uint8_t *r = kp_resource(x, kp_ref(x, (uint64_t)ref0 + k));
    if (r[0] && r[1] == DOM_MMIO) return 0;
  }
  return 1;
}

/* FNV-1a over realize.cse_identity's fields (the reads at their versions). */
static uint64_t kp_mix(uint64_t h, uint64_t v) {
  for (unsigned i = 0; i < 8; i++) {
    h ^= (uint8_t)(v >> (8u * i));
    h *= 1099511628211ull;
  }
  return h;
}

static uint64_t kp_identity_hash(const kp_ctx *x, const uint8_t *cl, uint32_t ref0) {
  uint64_t h = 1469598103934665603ull;
  h = kp_mix(h, CL_OP(cl));
  h = kp_mix(h, CL_OPCODE(cl) | ((uint64_t)CL_LANE(cl) << 8) | ((uint64_t)CL_SC(cl) << 16) |
                    ((uint64_t)CL_DOMAIN(cl) << 24) |
                    ((uint64_t)((CL_FLAGS(cl) & F_DYNAMIC) != 0) << 32));
  h = kp_mix(h, CL_COUNT(cl));
  h = kp_mix(h, CL_STRIDE_K(cl));
  h = kp_mix(h, CL_OFFSET(cl));
  for (uint32_t k = 0; k < CL_NRD(cl); k++) {
    h = kp_mix(h, kp_ref(x, (uint64_t)ref0 + k));
    h = kp_mix(h, S32(x->L.rdver, (uint64_t)ref0 + k));
  }
  return h;
}

static int kp_same_identity(const kp_ctx *x, uint32_t a, uint32_t b) {
  const uint8_t *ca = kp_claim(x, a), *cb = kp_claim(x, b);
  if (CL_OP(ca) != CL_OP(cb) || CL_OPCODE(ca) != CL_OPCODE(cb) || CL_LANE(ca) != CL_LANE(cb) ||
      CL_SC(ca) != CL_SC(cb) || CL_COUNT(ca) != CL_COUNT(cb) ||
      CL_STRIDE_K(ca) != CL_STRIDE_K(cb) || CL_OFFSET(ca) != CL_OFFSET(cb) ||
      CL_DOMAIN(ca) != CL_DOMAIN(cb) ||
      ((CL_FLAGS(ca) & F_DYNAMIC) != 0) != ((CL_FLAGS(cb) & F_DYNAMIC) != 0) ||
      CL_NRD(ca) != CL_NRD(cb))
    return 0;
  uint32_t ra = S32(x->L.cl_ref, a), rb = S32(x->L.cl_ref, b);
  for (uint32_t k = 0; k < CL_NRD(ca); k++) {
    if (kp_ref(x, (uint64_t)ra + k) != kp_ref(x, (uint64_t)rb + k)) return 0;
    if (S32(x->L.rdver, (uint64_t)ra + k) != S32(x->L.rdver, (uint64_t)rb + k)) return 0;
  }
  return 1;
}

/* The phase-id table: an id -> its record index (+1; 0 empty). 0 on a duplicate id. */
static uint32_t kp_hash32(uint32_t v, uint32_t cap) {
  return (uint32_t)(((uint64_t)v * 0x9E3779B97F4A7C15ull) >> 32) & (cap - 1u);
}

static int kp_phase_insert(kp_ctx *x, uint32_t id, uint32_t index) {
  uint32_t cap = x->L.cap_p, i = kp_hash32(id, cap);
  for (;;) {
    uint32_t e = S32(x->L.ph_tab, i);
    if (!e) {
      S32_SET(x->L.ph_tab, i, index + 1u);
      return 1;
    }
    if (kp_rd32(x->in->data + x->in->off_phases + 12u * (size_t)(e - 1u)) == id) return 0;
    i = (i + 1u) & (cap - 1u);
  }
}

static uint32_t kp_phase_find(const kp_ctx *x, uint32_t id) {
  uint32_t cap = x->L.cap_p, i = kp_hash32(id, cap);
  for (;;) {
    uint32_t e = S32(x->L.ph_tab, i);
    if (!e) return 0xFFFFFFFFu;
    if (kp_rd32(x->in->data + x->in->off_phases + 12u * (size_t)(e - 1u)) == id) return e - 1u;
    i = (i + 1u) & (cap - 1u);
  }
}

/* The laws that need memory, in order: phase ids unique, claim ids unique, every op
 * referenced (bcir.abi.planner_abi.check_input). */
static bcir_status kp_check(kp_ctx *x) {
  const bcir_kp_input *in = x->in;
  for (uint32_t i = 0; i < x->L.cap_p; i++) S32_SET(x->L.ph_tab, i, 0u);
  for (uint32_t p = 0; p < in->n_phases; p++)
    if (!kp_phase_insert(x, kp_rd32(in->data + in->off_phases + 12u * (size_t)p), p))
      return BCIR_ERR_PLANNER;
  uint32_t cap = x->L.cap_c;
  for (uint32_t i = 0; i < cap; i++) S32_SET(x->L.id_tab, i, 0u);
  for (uint32_t c = 0; c < in->n_claims; c++) {
    uint32_t id = CL_ID(kp_claim(x, c)), i = kp_hash32(id, cap);
    for (;;) {
      uint32_t e = S32(x->L.id_tab, i);
      if (!e) {
        S32_SET(x->L.id_tab, i, c + 1u);
        break;
      }
      if (CL_ID(kp_claim(x, e - 1u)) == id) return BCIR_ERR_PLANNER;
      i = (i + 1u) & (cap - 1u);
    }
  }
  uint64_t bytes = ((uint64_t)in->n_ops + 7u) / 8u;
  kp_zero(x->s + x->L.op_seen, (size_t)bytes);
  uint32_t seen = 0;
  for (uint32_t c = 0; c < in->n_claims; c++) {
    uint32_t op = CL_OP(kp_claim(x, c));
    uint8_t *b = x->s + x->L.op_seen + op / 8u;
    if (!(*b & (1u << (op % 8u)))) {
      *b = (uint8_t)(*b | (1u << (op % 8u)));
      seen++;
    }
  }
  if (seen != in->n_ops) return BCIR_ERR_PLANNER;
  /* PX-3b-2: every measured entry is read -- some claim not of an unmeasured opcode has its
   * op and count (planner_abi.check_input) */
  if (in->n_measured) {
    kp_zero(x->s + x->L.ms_seen, (size_t)in->n_measured);
    for (uint32_t c = 0; c < in->n_claims; c++) {
      uint32_t first, n = kp_measured_hits(in, kp_claim(x, c), &first);
      for (uint32_t k = 0; k < n; k++) x->s[x->L.ms_seen + first + k] = 1u;
    }
    for (uint32_t i = 0; i < in->n_measured; i++)
      if (!x->s[x->L.ms_seen + i]) return BCIR_ERR_PLANNER;
  }
  return BCIR_OK;
}

/* model.topological_phase_ids: dependency-first, roots in declaration order, a missing
 * dependency ignored, a back edge skipped. Fills `topo` with phase record indices. */
static void kp_topo(kp_ctx *x) {
  const bcir_kp_input *in = x->in;
  uint32_t np = in->n_phases, dep_at = 0, claim_at = 0, out = 0;
  for (uint32_t p = 0; p < np; p++) {
    const uint8_t *ph = in->data + in->off_phases + 12u * (size_t)p;
    S32_SET(x->L.ph_dep, p, dep_at);
    S32_SET(x->L.ph_claim, p, claim_at);
    dep_at += kp_rd32(ph + 4);
    claim_at += kp_rd32(ph + 8);
    x->s[x->L.ph_color + p] = 0;
  }
  for (uint32_t root = 0; root < np; root++) {
    if (x->s[x->L.ph_color + root]) continue;
    x->s[x->L.ph_color + root] = 1;
    uint32_t depth = 0;
    S32_SET(x->L.ph_stack, 0, root);
    S32_SET(x->L.ph_stack, 1, 0u);
    depth = 1;
    while (depth) {
      uint32_t pid = S32(x->L.ph_stack, 2u * (depth - 1u));
      uint32_t next = S32(x->L.ph_stack, 2u * (depth - 1u) + 1u);
      const uint8_t *ph = in->data + in->off_phases + 12u * (size_t)pid;
      uint32_t nd = kp_rd32(ph + 4), d0 = S32(x->L.ph_dep, pid);
      int pushed = 0;
      while (next < nd) {
        uint32_t dep_id = kp_rd32(in->data + in->off_deps + 4u * (size_t)(d0 + next));
        next++;
        S32_SET(x->L.ph_stack, 2u * (depth - 1u) + 1u, next);
        uint32_t dep = kp_phase_find(x, dep_id);
        if (dep != 0xFFFFFFFFu && x->s[x->L.ph_color + dep] == 0) {
          x->s[x->L.ph_color + dep] = 1;
          S32_SET(x->L.ph_stack, 2u * depth, dep);
          S32_SET(x->L.ph_stack, 2u * depth + 1u, 0u);
          depth++;
          pushed = 1;
          break;
        }
      }
      if (!pushed) {
        depth--;
        if (x->s[x->L.ph_color + pid] != 2) {
          x->s[x->L.ph_color + pid] = 2;
          S32_SET(x->L.topo, out, pid);
          out++;
        }
      }
    }
  }
}

/* The Q8 resource factors of a claim's primary resource (realize.fused_offer): the first read,
 * else the primary resource; a declared resource's tier and addressing model, else DRAM/flat. */
static void kp_factors(const kp_ctx *x, const uint8_t *cl, uint32_t ref0, uint32_t *bw,
                       uint32_t *lat, int *ham) {
  uint32_t r = CL_NRD(cl) ? kp_ref(x, ref0) : CL_PRIMARY(cl);
  *bw = 256u;
  *lat = 256u;
  *ham = 0;
  if (r == BCIR_KP_NO_RESOURCE) return;
  const uint8_t *res = kp_resource(x, r);
  if (!res[0]) return;
  uint8_t tier = kp_domain_tier[res[1]];
  *bw = x->tier_bw[tier];
  *lat = x->tier_lat[tier];
  *ham = res[2] == ACC_HAM;
}

static int kp_shares_reads(const kp_ctx *x, uint32_t a, uint32_t b) {
  const uint8_t *ca = kp_claim(x, a), *cb = kp_claim(x, b);
  uint32_t ra = S32(x->L.cl_ref, a), rb = S32(x->L.cl_ref, b);
  for (uint32_t i = 0; i < CL_NRD(ca); i++)
    for (uint32_t k = 0; k < CL_NRD(cb); k++)
      if (kp_ref(x, (uint64_t)ra + i) == kp_ref(x, (uint64_t)rb + k)) return 1;
  return 0;
}

/* ---- the budgeted label DP (kbcir.rcsp, N14) ------------------------------------------------
 * optimize_constrained's labels over the same offer: per realization a slot of non-dominated
 * (score, tracked resources) labels, each extending a label of the column before; an extension
 * past a cap is cut, a dominated label pruned (rcsp._insert: stable, a tie keeps the first). A
 * label is 2 + k 128-bit words in the caller's storage: the score, a meta word (the parent label,
 * the row, whether the row is wide) and the k tracked resources, in the caps' dimension order. */

#define KP_SOURCE 0xFFFFFFFFu

typedef struct kp_budget {
  uint32_t k;
  uint8_t dim[BCIR_KP_BUDGET_MAX];
  kp_u128 cap[BCIR_KP_BUDGET_MAX];
  int uncapped;            /* the Pareto front's run: the dimensions tracked, none capped */
  kp_u128 *lab;
  size_t n, max;          /* labels held; the most the storage holds */
  size_t prev_lo, prev_hi; /* the column before's labels */
  size_t front;            /* the Pareto front's plans (bcir_kp_pareto) */
} kp_budget;

static kp_u128 *kp_lab(const kp_budget *B, size_t i) { return B->lab + i * (2u + B->k); }

static int kp_dominates(const kp_budget *B, const kp_u128 *a, const kp_u128 *b) {
  if (kp_lt(b[0], a[0])) return 0;
  for (uint32_t t = 0; t < B->k; t++)
    if (kp_lt(b[2u + t], a[2u + t])) return 0;
  return 1;
}

/* rcsp._insert into the slot [slot, n): 0 when the storage is full */
static int kp_insert(kp_budget *B, size_t slot, const kp_u128 *nw) {
  if (!B->lab) return 0;
  size_t words = 2u + B->k;
  for (size_t e = slot; e < B->n; e++)
    if (kp_dominates(B, kp_lab(B, e), nw)) return 1;
  size_t j = slot;
  for (size_t e = slot; e < B->n; e++) {
    if (kp_dominates(B, nw, kp_lab(B, e))) continue;
    if (j != e) {
      kp_u128 *dst = kp_lab(B, j);
      const kp_u128 *src = kp_lab(B, e);
      for (size_t w = 0; w < words; w++) dst[w] = src[w];
    }
    j++;
  }
  B->n = j;
  if (B->n == B->max) return 0;
  kp_u128 *end = kp_lab(B, B->n);
  for (size_t w = 0; w < words; w++) end[w] = nw[w];
  B->n++;
  return 1;
}

static int kp_lex_lt(const kp_budget *B, const kp_u128 *a, const kp_u128 *b) {
  if (!kp_eq(a[0], b[0])) return kp_lt(a[0], b[0]);
  for (uint32_t t = 0; t < B->k; t++)
    if (!kp_eq(a[2u + t], b[2u + t])) return kp_lt(a[2u + t], b[2u + t]);
  return 0;
}

static bcir_status kp_run(const bcir_kp_input *in, kp_budget *B, void *scratch, size_t scratch_len,
                          uint8_t *out, size_t cap, size_t *out_len, uint32_t *infeasible);

bcir_status bcir_kp_plan(const bcir_kp_input *in, void *scratch, size_t scratch_len,
                         uint8_t *out, size_t cap, size_t *out_len) {
  return kp_run(in, NULL, scratch, scratch_len, out, cap, out_len, NULL);
}

bcir_status bcir_kp_pareto(const bcir_kp_input *in, const uint32_t *dims, size_t n_dims, void *scratch,
                           size_t scratch_len, void *labels, size_t labels_len, uint8_t *out, size_t cap,
                           size_t *out_len, size_t *n_plans) {
  if (out_len) *out_len = 0;
  if (n_plans) *n_plans = 0;
  kp_budget B;
  kp_zero((uint8_t *)&B, sizeof B);
  /* the dimensions: cost.DIMS indices, in the caller's order (a repeat is a second coordinate, as in Python) */
  int bad = n_dims > BCIR_KP_BUDGET_MAX || (n_dims && !dims);
  for (size_t t = 0; !bad && t < n_dims; t++)
    if (dims[t] >= (uint32_t)D_N) bad = 1;
  if (bad) {
    if (out && cap) kp_zero(out, cap);
    return BCIR_ERR_PLANNER;
  }
  if (!n_plans || !labels) {
    if (out && cap) kp_zero(out, cap);
    return BCIR_ERR_NOSPACE;
  }
  B.k = (uint32_t)n_dims;
  B.uncapped = 1;
  for (size_t t = 0; t < n_dims; t++) B.dim[t] = (uint8_t)dims[t];
  size_t stride = (2u + n_dims) * sizeof(kp_u128);
  size_t pad = (size_t)((16u - ((uintptr_t)labels & 15u)) & 15u);
  B.lab = (kp_u128 *)(void *)((uint8_t *)labels + (labels_len >= pad ? pad : 0u));
  B.max = labels_len >= pad ? (labels_len - pad) / stride : 0u;
  if (B.max > (size_t)KP_SOURCE - 1u) B.max = (size_t)KP_SOURCE - 1u;
  if (B.max < 2u) {
    if (out && cap) kp_zero(out, cap);
    return BCIR_ERR_NOSPACE;
  }
  bcir_status st = kp_run(in, &B, scratch, scratch_len, out, cap, out_len, NULL);
  *n_plans = B.front;
  return st;
}

size_t bcir_kp_check_bank_moves(const bcir_kp_input *in, uint32_t exempt_mask, bcir_kp_move_finding *out,
                                size_t cap) {
  static const char move[] = "mem.move.";
  if (!in || !in->data) return 0;
  size_t n = 0;
  uint64_t ref = 0;
  for (uint32_t c = 0; c < in->n_claims; c++) {
    const uint8_t *cl = in->data + in->off_claims + (size_t)BCIR_KP_CLAIM_SIZE * c;
    uint32_t n_rd = CL_NRD(cl), n_wr = CL_NWR(cl), tiers = 0;
    for (uint32_t k = 0; k < n_rd + n_wr; k++) {
      uint32_t r = kp_rd32(in->data + in->off_refs + 4u * (size_t)(ref + k));
      const uint8_t *res = in->data + in->off_resources + (size_t)BCIR_KP_RESOURCE_SIZE * r;
      if (!res[0] || res[1] == DOM_MMIO || ((exempt_mask >> res[1]) & 1u)) continue; /* not a memory tier */
      tiers |= 1u << res[1];
    }
    ref += (uint64_t)n_rd + n_wr;
    if (!(tiers & (tiers - 1u))) continue; /* one tier at most */
    size_t off = in->off_ops, len;
    for (uint32_t i = 0; i < CL_OP(cl); i++) off += kp_rd16(in->data + in->off_op_lens + 2u * (size_t)i);
    len = kp_rd16(in->data + in->off_op_lens + 2u * (size_t)CL_OP(cl));
    int is_move = len >= sizeof move - 1u;
    for (size_t i = 0; is_move && i < sizeof move - 1u; i++) is_move = in->data[off + i] == (uint8_t)move[i];
    uint32_t kind = !is_move ? BCIR_KP_MOVE_IMPLICIT : (n_rd != 1u || n_wr != 1u) ? BCIR_KP_MOVE_ARITY : 0u;
    if (!kind) continue;
    if (out && n < cap) {
      out[n].claim = c;
      out[n].id = CL_ID(cl);
      out[n].kind = kind;
      out[n].tiers = tiers;
    }
    n++;
  }
  return n;
}

size_t bcir_kp_label_bytes(size_t n_caps, size_t labels) {
  if (n_caps > BCIR_KP_BUDGET_MAX) return 0;
  size_t stride = (2u + n_caps) * sizeof(kp_u128);
  if (labels > (SIZE_MAX - 16u) / stride) return 0;
  return labels * stride + 16u; /* the storage's own alignment */
}

bcir_status bcir_kp_plan_budgeted(const bcir_kp_input *in, const bcir_kp_cap *caps, size_t n_caps,
                                  void *scratch, size_t scratch_len, void *labels,
                                  size_t labels_len, uint8_t *out, size_t cap, size_t *out_len,
                                  uint32_t *infeasible_claim, size_t *labels_kept) {
  if (out_len) *out_len = 0;
  if (infeasible_claim) *infeasible_claim = KP_SOURCE;
  if (labels_kept) *labels_kept = 0;
  kp_budget B;
  kp_zero((uint8_t *)&B, sizeof B);
  /* the caps: at most one a dimension, ascending (rcsp.Budget sorts them), each a cost.DIMS index */
  int bad = n_caps > BCIR_KP_BUDGET_MAX || (n_caps && !caps);
  for (size_t t = 0; !bad && t < n_caps; t++)
    if (caps[t].dim >= (uint32_t)D_N || (t && caps[t].dim <= caps[t - 1u].dim)) bad = 1;
  if (bad) {
    if (out && cap) kp_zero(out, cap);
    return BCIR_ERR_PLANNER;
  }
  B.k = (uint32_t)n_caps;
  for (size_t t = 0; t < n_caps; t++) {
    B.dim[t] = (uint8_t)caps[t].dim;
    B.cap[t] = kp_u(caps[t].cap);
  }
  size_t stride = (2u + n_caps) * sizeof(kp_u128);
  if (!labels) {
    if (out && cap) kp_zero(out, cap);
    return BCIR_ERR_NOSPACE;
  }
  size_t pad = (size_t)((16u - ((uintptr_t)labels & 15u)) & 15u);
  B.lab = (kp_u128 *)(void *)((uint8_t *)labels + (labels_len >= pad ? pad : 0u));
  B.max = labels_len >= pad ? (labels_len - pad) / stride : 0u;
  if (B.max > (size_t)KP_SOURCE - 1u) B.max = (size_t)KP_SOURCE - 1u; /* a parent is a u32 */
  if (B.max < 2u) {
    if (out && cap) kp_zero(out, cap);
    return BCIR_ERR_NOSPACE;
  }
  bcir_status st = kp_run(in, &B, scratch, scratch_len, out, cap, out_len, infeasible_claim);
  if (labels_kept) *labels_kept = B.n;
  return st;
}

/* One column of the label DP: the slots of `rows` realizations, extending the column before's
 * labels (the source's, for the first). 0 when the storage runs out. */
static int kp_label_column(kp_ctx *x, kp_budget *B, uint32_t pos, const uint8_t *cl, uint32_t bw,
                           uint32_t lat, unsigned mode, const kp_spec *specs, unsigned rows,
                           int shares) {
  if (!B->lab) return 0; /* bcir_kp_plan_budgeted never runs without storage */
  size_t lo = B->n;
  kp_u128 nw[2u + BCIR_KP_BUDGET_MAX], rp[BCIR_KP_BUDGET_MAX], rf[BCIR_KP_BUDGET_MAX];
  for (unsigned i = 0; i < rows; i++) {
    kp_u128 base[D_N], plain, fused;
    int hot = x->hot && specs[i].width >= 16u;
    kp_base(x, cl, &specs[i], bw, lat, mode, base);
    kp_edge(x, base, hot, &plain, &fused);
    /* the coupled resources: x1.25 thermal/power for wide SIMD on a hot machine; x0.75 memory
     * after a vector predecessor sharing a read (the fused edge) */
    for (uint32_t t = 0; t < B->k; t++) {
      unsigned d = B->dim[t];
      kp_u128 v = base[d];
      if (hot && (d == D_THERMAL || d == D_POWER)) v = kp_shr8(kp_mul(v, 320u));
      rp[t] = v;
      rf[t] = d == D_MEMORY ? kp_shr8(kp_mul(base[D_MEMORY], 192u)) : v;
    }
    size_t slot = B->n, plo = pos ? B->prev_lo : 0, phi = pos ? B->prev_hi : 1;
    for (size_t p = plo; p < phi; p++) {
      const kp_u128 *pl = pos ? kp_lab(B, p) : 0;
      int wide = pl ? (int)((pl[1].lo >> 40) & 1u) : 0;
      int fuse = wide && specs[i].width > 1u && shares;
      nw[0] = kp_add(pl ? pl[0] : kp_u(0), fuse ? fused : plain);
      int over = 0;
      for (uint32_t t = 0; t < B->k; t++) {
        nw[2u + t] = kp_add(pl ? pl[2u + t] : kp_u(0), fuse ? rf[t] : rp[t]);
        if (!B->uncapped && kp_lt(B->cap[t], nw[2u + t])) over = 1; /* R(pi) would exceed B: cut */
      }
      if (over) continue;
      nw[1].lo = (uint64_t)(pl ? (uint32_t)p : KP_SOURCE) | ((uint64_t)i << 32) |
                 ((uint64_t)(specs[i].width > 1u) << 40);
      nw[1].hi = 0;
      if (!kp_insert(B, slot, nw)) return 0;
    }
  }
  B->prev_lo = lo;
  B->prev_hi = B->n;
  return 1;
}

/* The realization of the path x->s[chosen] holds, `score` its total, into out[0, need): each chosen row
 * re-derived, its cost the edge the path took. OVERFLOW (out left for the caller to zero) for a value no
 * signed 64-bit field holds. */
static bcir_status kp_write(kp_ctx *x, const bcir_kp_input *in, kp_u128 score, uint8_t *out, size_t need) {
  if (!kp_fits63(score)) return BCIR_ERR_OVERFLOW;
  kp_zero(out, need);
  out[0] = 'B';
  out[1] = 'K';
  out[2] = 'P';
  out[3] = 'R';
  kp_wr32(out + 8, in->n_claims);
  kp_wr64(out + 16, score.lo);
  uint32_t prev_width = 0;
  for (uint32_t j = 0; j < in->n_claims; j++) {
    uint32_t c = S32(x->L.pos_claim, j);
    const uint8_t *cl = kp_claim(x, c);
    uint32_t ref0 = S32(x->L.cl_ref, c), bw, lat;
    int ham;
    kp_factors(x, cl, ref0, &bw, &lat, &ham);
    kp_spec specs[BCIR_KP_ROWS_MAX];
    (void)kp_specs(x, cl, ham, specs);
    const kp_spec *sp = &specs[x->s[x->L.chosen + j]];
    kp_u128 base[D_N], plain, fused;
    kp_base(x, cl, sp, bw, lat, x->s[x->L.pos_mode + j], base);
    kp_edge(x, base, x->hot && sp->width >= 16u, &plain, &fused);
    int shares = j > 0 && kp_shares_reads(x, S32(x->L.pos_claim, j - 1u), c);
    kp_u128 cost = j > 0 && prev_width > 1u && sp->width > 1u && shares ? fused : plain;
    uint8_t *step = out + BCIR_KP_REALIZATION_HEADER_SIZE + (size_t)BCIR_KP_STEP_SIZE * j;
    if (!kp_fits63(cost)) return BCIR_ERR_OVERFLOW;
    for (unsigned i = 0; i < D_N; i++) {
      if (!kp_fits63(base[i])) return BCIR_ERR_OVERFLOW;
      kp_wr64(step + 24 + 8u * i, base[i].lo);
    }
    kp_wr32(step, CL_ID(cl));
    kp_wr32(step + 4, kp_rd32(in->data + in->off_phases + 12u * (size_t)S32(x->L.pos_phase, j)));
    kp_wr32(step + 8, sp->width);
    step[12] = sp->lane;
    step[13] = sp->name;
    kp_wr16(step + 14, sp->code); /* PX-3b-2: the measured alternative (0: its own) */
    if (sp->code) out[4] = (uint8_t)BCIR_KP_VERSION_MEASURED;
    kp_wr64(step + 16, cost.lo);
    prev_width = sp->width;
  }
  size_t body = need - BCIR_KP_CRC_SIZE;
  kp_wr32(out + body, bcir_crc32(out, body));
  return BCIR_OK;
}

/* Label a precedes label b in rcsp.pareto_plans' stable sort by (score, resources). */
static int kp_before(const kp_budget *B, size_t a, size_t b) {
  if (kp_lex_lt(B, kp_lab(B, a), kp_lab(B, b))) return 1;
  if (kp_lex_lt(B, kp_lab(B, b), kp_lab(B, a))) return 0;
  return a < b;
}

/* The plan a label of the last column names: each claim's row, read back through the labels' parents (a label's
 * low meta word is its row << 32 | its parent's index). The budgeted plan's and every plan of the front's. */
static void kp_walk_back(kp_ctx *x, const bcir_kp_input *in, const kp_budget *B, size_t start) {
  size_t e = start;
  for (uint32_t j = in->n_claims; j-- > 0;) {
    uint64_t meta = kp_lab(B, e)[1].lo;
    x->s[x->L.chosen + j] = (uint8_t)(meta >> 32);
    e = (size_t)(uint32_t)meta;
  }
}

/* bcir_kp_pareto's answer, rcsp.pareto_plans' front: the last column's labels in the stable (score, resources)
 * order, each kept unless one before it in that order dominates it (`_insert` over the sorted labels never
 * removes one it kept: a label after another dominates it only when the two are equal), one realization each,
 * back to back, by rising (score, resources). An empty module's front is its one empty plan. */
static bcir_status kp_front(kp_ctx *x, const bcir_kp_input *in, kp_budget *B, uint8_t *out, size_t cap,
                            size_t *out_len, size_t need) {
  if (!in->n_claims) {
    B->front = 1;
    bcir_status st = kp_write(x, in, kp_u(0), out, need);
    if (st != BCIR_OK) {
      kp_zero(out, cap);
      return st;
    }
    *out_len = need;
    return BCIR_OK;
  }
  size_t n = 0;
  for (size_t e = B->prev_lo; e < B->prev_hi; e++) {
    int kept = 1;
    for (size_t m = B->prev_lo; kept && m < B->prev_hi; m++)
      if (m != e && kp_before(B, m, e) && kp_dominates(B, kp_lab(B, m), kp_lab(B, e))) kept = 0;
    kp_lab(B, e)[1].hi = (uint64_t)kept; /* the front's mark (a label's high meta word is otherwise 0) */
    n += (size_t)kept;
  }
  B->front = n;
  if (n > cap / need) { /* the caller sizes the output from bcir_kp_pareto's *n_plans */
    kp_zero(out, cap);
    return BCIR_ERR_NOSPACE;
  }
  size_t last = SIZE_MAX;
  for (size_t k = 0; k < n; k++) {
    size_t next = SIZE_MAX;
    for (size_t e = B->prev_lo; e < B->prev_hi; e++)
      if (kp_lab(B, e)[1].hi && (last == SIZE_MAX || kp_before(B, last, e)) &&
          (next == SIZE_MAX || kp_before(B, e, next)))
        next = e;
    kp_walk_back(x, in, B, next);
    bcir_status st = kp_write(x, in, kp_lab(B, next)[0], out + k * need, need);
    if (st != BCIR_OK) {
      kp_zero(out, cap);
      return st;
    }
    last = next;
  }
  *out_len = n * need;
  return BCIR_OK;
}

static bcir_status kp_run(const bcir_kp_input *in, kp_budget *B, void *scratch, size_t scratch_len,
                          uint8_t *out, size_t cap, size_t *out_len, uint32_t *infeasible) {
  if (out_len) *out_len = 0;
  size_t need = 0;
  if (!in || !in->data || !out_len) {
    if (out && cap) kp_zero(out, cap);
    return BCIR_ERR_NOSPACE;
  }
  bcir_status st = bcir_kp_realization_size(in, &need);
  if (st != BCIR_OK) {
    if (out && cap) kp_zero(out, cap);
    return st;
  }
  kp_ctx ctx;
  kp_ctx *x = &ctx;
  kp_zero((uint8_t *)x, sizeof *x);
  x->in = in;
  st = kp_plan_layout(in, &x->L);
  if (st == BCIR_OK && (!out || cap < need || !scratch || scratch_len < x->L.total))
    st = BCIR_ERR_NOSPACE;
  if (st != BCIR_OK) {
    if (out && cap) kp_zero(out, cap);
    return st;
  }
  x->s = (uint8_t *)scratch;
  st = kp_check(x);
  if (st != BCIR_OK) {
    kp_zero(out, cap);
    return st;
  }
  const uint8_t *sc = in->data + BCIR_KP_INPUT_HEADER_SIZE;
  for (unsigned i = 0; i < 8; i++) x->target[i] = kp_rd32(sc + 4u * i);
  for (unsigned i = 0; i < 7; i++) {
    x->tier_bw[i] = kp_rd32(sc + 32 + 8u * i);
    x->tier_lat[i] = kp_rd32(sc + 36 + 8u * i);
  }
  kp_geometry(in, &x->g);
  kp_weights(x);
  x->reduce_gather = kp_reduce_gather_op(in);
  kp_topo(x);

  /* The claims' first operand reference, in record order. */
  uint64_t ref = 0;
  for (uint32_t c = 0; c < in->n_claims; c++) {
    const uint8_t *cl = kp_claim(x, c);
    S32_SET(x->L.cl_ref, c, (uint32_t)ref);
    ref += (uint32_t)CL_NRD(cl) + CL_NWR(cl);
  }
  for (uint32_t r = 0; r < in->n_resources; r++) {
    S32_SET(x->L.res_vstamp, r, 0u);
    S32_SET(x->L.res_bstamp, r, 0u);
    S32_SET(x->L.res_ver, r, 0u);
  }
  for (uint32_t i = 0; i < x->L.cap_c; i++) {
    S32_SET(x->L.id_tab, i, 0u);
    S32_SET(x->L.id_stamp, i, 0u);
  }

  /* One pass: the offer of each column (realize.fused_offer) and its relaxation (optimize). */
  kp_u128 dist[2][BCIR_KP_ROWS_MAX];
  uint32_t width[2][BCIR_KP_ROWS_MAX];
  /* Every row the SINK reads is written by its column first (n_claims > 0 means one column ran),
   * but GCC 13's -O2 flow analysis cannot see that once the hydrate shares this unit. */
  kp_zero((uint8_t *)dist, sizeof dist);
  unsigned cur = 0, prev_rows = 0;
  int narrow = -1, wide = -1; /* the previous column's cheapest narrow / wide row */
  uint32_t pos = 0, node = 0, prev_claim = 0;
  for (uint32_t t = 0; t < in->n_phases; t++) {
    uint32_t p = S32(x->L.topo, t), stamp = t + 1u;
    const uint8_t *ph = in->data + in->off_phases + 12u * (size_t)p;
    uint32_t c0 = S32(x->L.ph_claim, p), nc = kp_rd32(ph + 8);
    for (uint32_t c = c0; c < c0 + nc; c++, pos++) {
      const uint8_t *cl = kp_claim(x, c);
      uint32_t ref0 = S32(x->L.cl_ref, c), n_rd = CL_NRD(cl), n_wr = CL_NWR(cl);
      S32_SET(x->L.pos_claim, pos, c);
      S32_SET(x->L.pos_phase, pos, p);
      /* the discount: CSE by value-numbered identity, else deforestation */
      int eligible = kp_cse_eligible(x, cl, ref0), found = 0;
      uint32_t slot = 0;
      if (eligible) {
        for (uint32_t k = 0; k < n_rd; k++) {
          uint32_t r = kp_ref(x, (uint64_t)ref0 + k);
          S32_SET(x->L.rdver, (uint64_t)ref0 + k,
                  S32(x->L.res_vstamp, r) == stamp ? S32(x->L.res_ver, r) : 0u);
        }
        uint32_t mask = x->L.cap_c - 1u;
        slot = (uint32_t)kp_identity_hash(x, cl, ref0) & mask;
        for (;;) {
          uint32_t e = S32(x->L.id_tab, slot);
          if (!e || S32(x->L.id_stamp, slot) != stamp) break;
          if (kp_same_identity(x, e - 1u, c)) {
            found = 1;
            break;
          }
          slot = (slot + 1u) & mask;
        }
      }
      unsigned mode = MODE_PLAIN;
      if (eligible && found) {
        mode = MODE_CSE;
      } else {
        int shared = 0, fenced = 0;
        for (uint32_t k = 0; k < n_rd; k++) {
          uint32_t r = kp_ref(x, (uint64_t)ref0 + k);
          if (S32(x->L.res_vstamp, r) == stamp) shared = 1;
          if (S32(x->L.res_bstamp, r) == stamp) fenced = 1;
        }
        if (shared && CL_HAZARD(cl) != HAZ_BARRIERED && !fenced) mode = MODE_DEFOREST;
      }
      if (eligible && !found) {
        S32_SET(x->L.id_tab, slot, c + 1u);
        S32_SET(x->L.id_stamp, slot, stamp);
      }
      for (uint32_t k = 0; k < n_wr; k++) {
        uint32_t r = kp_ref(x, (uint64_t)ref0 + n_rd + k);
        if (S32(x->L.res_vstamp, r) == stamp) {
          S32_SET(x->L.res_ver, r, S32(x->L.res_ver, r) + 1u);
        } else {
          S32_SET(x->L.res_vstamp, r, stamp);
          S32_SET(x->L.res_ver, r, 1u);
        }
        if (CL_HAZARD(cl) == HAZ_BARRIERED) S32_SET(x->L.res_bstamp, r, stamp);
      }
      x->s[x->L.pos_mode + pos] = (uint8_t)mode;

      /* the column's rows and their relaxation */
      uint32_t bw, lat;
      int ham;
      kp_factors(x, cl, ref0, &bw, &lat, &ham);
      kp_spec specs[BCIR_KP_ROWS_MAX];
      unsigned rows = kp_specs(x, cl, ham, specs);
      int shares = pos > 0 && kp_shares_reads(x, prev_claim, c);
      unsigned nxt = cur ^ 1u;
      S32_SET(x->L.node_start, pos, node);
      if (B) {
        bcir_status bst = BCIR_OK;
        if (!kp_label_column(x, B, pos, cl, bw, lat, mode, specs, rows, shares)) {
          bst = BCIR_ERR_NOSPACE;
        } else if (B->prev_lo == B->prev_hi) { /* rcsp.Infeasible: no label survives this claim */
          if (infeasible) *infeasible = CL_ID(cl);
          bst = BCIR_ERR_INFEASIBLE;
        }
        if (bst != BCIR_OK) {
          kp_zero(out, cap);
          return bst;
        }
        prev_rows = rows;
        node += rows;
        prev_claim = c;
        continue;
      }
      for (unsigned i = 0; i < rows; i++) {
        kp_u128 base[D_N], plain, fused;
        kp_base(x, cl, &specs[i], bw, lat, mode, base);
        kp_edge(x, base, x->hot && specs[i].width >= 16u, &plain, &fused);
        width[nxt][i] = specs[i].width;
        uint8_t pred = 0xFF;
        kp_u128 best = plain;
        if (pos > 0) {
          kp_u128 via_wide = specs[i].width > 1u && shares ? fused : plain;
          if (narrow >= 0) {
            best = kp_add(dist[cur][narrow], plain);
            pred = (uint8_t)narrow;
            if (wide >= 0) {
              kp_u128 d = kp_add(dist[cur][wide], via_wide);
              if (kp_lt(d, best) || (kp_eq(d, best) && wide < narrow)) {
                best = d;
                pred = (uint8_t)wide;
              }
            }
          } else {
            best = kp_add(dist[cur][wide], via_wide);
            pred = (uint8_t)wide;
          }
        }
        dist[nxt][i] = best;
        x->s[x->L.pred + node + i] = pred;
      }
      narrow = wide = -1;
      for (unsigned i = 0; i < rows; i++) {
        if (width[nxt][i] > 1u) {
          if (wide < 0 || kp_lt(dist[nxt][i], dist[nxt][wide])) wide = (int)i;
        } else if (narrow < 0 || kp_lt(dist[nxt][i], dist[nxt][narrow])) {
          narrow = (int)i;
        }
      }
      cur = nxt;
      prev_rows = rows;
      node += rows;
      prev_claim = c;
    }
  }
  S32_SET(x->L.node_start, pos, node);
  if (B && B->uncapped) return kp_front(x, in, B, out, cap, out_len, need);

  /* SINK: the first last-column row with the least distance; then the path, backwards. */
  kp_u128 score = kp_u(0);
  if (in->n_claims && B) {
    /* the least (score, resources) of the last column, the first on a tie; then its parents */
    size_t best = B->prev_lo;
    for (size_t e = B->prev_lo + 1u; e < B->prev_hi; e++)
      if (kp_lex_lt(B, kp_lab(B, e), kp_lab(B, best))) best = e;
    const kp_u128 *won = kp_lab(B, best);
    score = won[0];
    kp_walk_back(x, in, B, best);
  } else if (in->n_claims) {
    unsigned b = 0;
    for (unsigned i = 1; i < prev_rows; i++)
      if (kp_lt(dist[cur][i], dist[cur][b])) b = i;
    score = dist[cur][b];
    for (uint32_t j = in->n_claims; j-- > 0;) {
      x->s[x->L.chosen + j] = (uint8_t)b;
      b = x->s[x->L.pred + S32(x->L.node_start, j) + b];
    }
  }
  bcir_status wst = kp_write(x, in, score, out, need);
  if (wst != BCIR_OK) {
    kp_zero(out, cap);
    return wst;
  }
  *out_len = need;
  return BCIR_OK;
}

/* ---- BKPR: the decoder -------------------------------------------------------------------- */

bcir_status bcir_kp_decode_realization(const uint8_t *data, size_t len,
                                       bcir_kp_realization *out) {
  if (out) kp_zero((uint8_t *)out, sizeof *out);
  if (!out) return BCIR_ERR_NOSPACE;
  if (!data || len < (size_t)BCIR_KP_REALIZATION_HEADER_SIZE + BCIR_KP_CRC_SIZE)
    return BCIR_ERR_TRUNCATED;
  if (data[0] != 'B' || data[1] != 'K' || data[2] != 'P' || data[3] != 'R') return BCIR_ERR_MAGIC;
  uint16_t version = kp_rd16(data + 4);
  if (version != BCIR_KP_VERSION && version != BCIR_KP_VERSION_MEASURED) return BCIR_ERR_VERSION;
  if (kp_rd32(data + len - 4) != bcir_crc32(data, len - 4)) return BCIR_ERR_CRC;
  if (kp_rd16(data + 6) != 0) return BCIR_ERR_RESERVED;
  uint32_t n = kp_rd32(data + 8);
  if (kp_rd32(data + 12) != 0 || kp_rd64(data + 24) != 0) return BCIR_ERR_RESERVED;
  uint64_t size =
      (uint64_t)BCIR_KP_REALIZATION_HEADER_SIZE + (uint64_t)BCIR_KP_STEP_SIZE * n + BCIR_KP_CRC_SIZE;
  if ((uint64_t)len < size) return BCIR_ERR_TRUNCATED;
  if ((uint64_t)len > size) return BCIR_ERR_TRAILING;
  uint64_t score = kp_rd64(data + 16);
  if (score > (uint64_t)INT64_MAX) return BCIR_ERR_OVERFLOW;
  kp_u128 total = kp_u(0);
  int measured = 0;
  for (uint32_t i = 0; i < n; i++) {
    const uint8_t *s = data + BCIR_KP_REALIZATION_HEADER_SIZE + (size_t)BCIR_KP_STEP_SIZE * i;
    uint16_t code = kp_rd16(s + 14);
    if (code != 0 && version == BCIR_KP_VERSION) return BCIR_ERR_RESERVED;
    for (unsigned k = 0; k < 13; k++)
      if (kp_rd64(s + 16 + 8u * k) > (uint64_t)INT64_MAX) return BCIR_ERR_OVERFLOW;
    uint32_t width = kp_rd32(s + 8);
    uint8_t lane = s[12], name = s[13];
    if (lane > LANE_MAX || name >= BCIR_KP_NAME_COUNT || width == 0) return BCIR_ERR_PLANNER;
    if (name == BCIR_KP_NAME_VEC ? width < 2u
                                 : (name != BCIR_KP_NAME_UX_BUCKET && name != BCIR_KP_NAME_TILE &&
                                    width != 1u))
      return BCIR_ERR_PLANNER;
    if (code != 0 && !kp_code_valid(code)) return BCIR_ERR_PLANNER; /* PX-3b-2 */
    measured |= code != 0;
    total = kp_add(total, kp_u(kp_rd64(s + 16)));
  }
  if (!kp_eq(total, kp_u(score))) return BCIR_ERR_PLANNER;
  if (version == BCIR_KP_VERSION_MEASURED && !measured) return BCIR_ERR_PLANNER;
  out->data = data;
  out->len = len;
  out->n_steps = n;
  out->score = score;
  return BCIR_OK;
}

/* ---- BKPB: the binding, and the native hydrate (CXX4) ------------------------------------ */

bcir_status bcir_kp_decode_binding(const uint8_t *data, size_t len, bcir_kp_binding *out) {
  if (out) kp_zero((uint8_t *)out, sizeof *out);
  if (!out) return BCIR_ERR_NOSPACE;
  if (!data || len < (size_t)BCIR_KP_BINDING_HEADER_SIZE + BCIR_KP_CRC_SIZE)
    return BCIR_ERR_TRUNCATED;
  if (data[0] != 'B' || data[1] != 'K' || data[2] != 'P' || data[3] != 'B') return BCIR_ERR_MAGIC;
  if (kp_rd16(data + 4) != BCIR_KP_VERSION) return BCIR_ERR_VERSION;
  if (kp_rd32(data + len - 4) != bcir_crc32(data, len - 4)) return BCIR_ERR_CRC;
  if (kp_rd16(data + 6) != 0 || kp_rd64(data + 24) != 0) return BCIR_ERR_RESERVED;
  bcir_kp_binding v;
  kp_zero((uint8_t *)&v, sizeof v);
  v.n_resources = kp_rd32(data + 8);
  v.n_gens = kp_rd32(data + 12);
  v.topo_gen = kp_rd32(data + 16);
  v.plan_len = kp_rd32(data + 20);
  if (v.n_resources > BCIR_KP_REFS_MAX || v.n_gens > BCIR_KP_REFS_MAX ||
      v.plan_len > BCIR_KP_PLAN_NAME_MAX)
    return BCIR_ERR_PLANNER;
  uint64_t size = (uint64_t)BCIR_KP_BINDING_HEADER_SIZE + 4u * (uint64_t)v.n_resources +
                  12u * (uint64_t)v.n_gens + v.plan_len + BCIR_KP_CRC_SIZE;
  if ((uint64_t)len < size) return BCIR_ERR_TRUNCATED;
  if ((uint64_t)len > size) return BCIR_ERR_TRAILING;
  v.off_rids = BCIR_KP_BINDING_HEADER_SIZE;
  v.off_gens = v.off_rids + 4u * (size_t)v.n_resources;
  v.off_plan = v.off_gens + 12u * (size_t)v.n_gens;
  if (!bcir_utf8_valid(data + v.off_plan, v.plan_len)) return BCIR_ERR_UTF8;
  for (uint32_t i = 1; i < v.n_gens; i++)
    if (kp_rd32(data + v.off_gens + 12u * (size_t)i) <=
        kp_rd32(data + v.off_gens + 12u * (size_t)(i - 1u)))
      return BCIR_ERR_GENERATION;
  v.data = data;
  v.len = len;
  *out = v;
  return BCIR_OK;
}

/* The hydrate's working set: the planner's phase and claim tables (kp_check, kp_topo) and its
 * own -- each phase's place in the canonical order, each claim's phase and first operand, the
 * claims a step has planned, a RID table and each op string's offset. */
typedef struct kh_layout {
  kp_layout L;
  uint64_t pos, cl_phase, seen, rid_tab, op_off, step_claim, total;
  uint32_t cap_r;
} kh_layout;

static bcir_status kh_plan_layout(const bcir_kp_input *in, const bcir_kp_binding *b,
                                  kh_layout *H) {
  kp_zero((uint8_t *)H, sizeof *H);
  uint64_t np = in->n_phases, nc = in->n_claims, o = 0;
  kp_layout *L = &H->L;
  L->cap_p = kp_pow2_at_least(2u * np);
  L->cap_c = kp_pow2_at_least(2u * nc);
  H->cap_r = kp_pow2_at_least(2u * (uint64_t)b->n_resources);
  L->ph_tab = o;   o += 4u * (uint64_t)L->cap_p;
  L->ph_color = o; o += np;
  L->ph_stack = o; o += 8u * np;
  L->ph_dep = o;   o += 4u * np;
  L->ph_claim = o; o += 4u * np;
  L->topo = o;     o += 4u * np;
  L->cl_ref = o;   o += 4u * nc;
  L->id_tab = o;   o += 4u * (uint64_t)L->cap_c;
  L->op_seen = o;  o += ((uint64_t)in->n_ops + 7u) / 8u;
  L->ms_seen = o;  o += in->n_measured; /* PX-3b-2: kp_check's measured-entry law */
  H->pos = o;      o += 4u * np;
  H->cl_phase = o; o += 4u * nc;
  H->seen = o;     o += nc;
  H->rid_tab = o;  o += 4u * (uint64_t)H->cap_r;
  H->op_off = o;   o += 4u * (uint64_t)in->n_ops;
  H->step_claim = o; o += 4u * nc; /* each step's claim, once the steps cover the claims */
  H->total = o;
  if (o > (uint64_t)SIZE_MAX) return BCIR_ERR_OVERFLOW;
  return BCIR_OK;
}

bcir_status bcir_kp_hydrate_scratch_size(const bcir_kp_input *in, const bcir_kp_binding *b,
                                         size_t *bytes) {
  if (bytes) *bytes = 0;
  if (!in || !in->data || !b || !b->data || !bytes) return BCIR_ERR_NOSPACE;
  kh_layout H;
  bcir_status st = kh_plan_layout(in, b, &H);
  if (st != BCIR_OK) return st;
  *bytes = (size_t)H.total;
  return BCIR_OK;
}

/* A bounds-checked little-endian writer; a NULL buffer counts (bcir_hydrate.c's W). */
typedef struct kh_w {
  uint8_t *p;
  size_t cap, n;
  int err;
} kh_w;

static void kh_bytes(kh_w *w, const uint8_t *src, size_t n) {
  if (w->err || n > w->cap - w->n) {
    w->err = 1;
    return;
  }
  if (w->p)
    for (size_t i = 0; i < n; i++) w->p[w->n + i] = src[i];
  w->n += n;
}
static void kh_u8(kh_w *w, uint8_t v) { kh_bytes(w, &v, 1); }
static void kh_u16(kh_w *w, uint16_t v) {
  uint8_t b[2] = {(uint8_t)v, (uint8_t)(v >> 8)};
  kh_bytes(w, b, 2);
}
static void kh_u32(kh_w *w, uint32_t v) {
  uint8_t b[4];
  kp_wr32(b, v);
  kh_bytes(w, b, 4);
}
static void kh_u64(kh_w *w, uint64_t v) {
  uint8_t b[8];
  kp_wr64(b, v);
  kh_bytes(w, b, 8);
}
static void kh_str(kh_w *w, const uint8_t *s, size_t n) { /* u16 length + bytes */
  kh_u16(w, (uint16_t)n);
  kh_bytes(w, s, n);
}
/* "<prefix><n>" in decimal, the oracle's f"seg{n}" / f"pf{n}" / f"vec{width}". */
static size_t kh_label(uint8_t *buf, const char *prefix, uint32_t n) {
  size_t k = 0;
  while (prefix[k]) {
    buf[k] = (uint8_t)prefix[k];
    k++;
  }
  uint8_t digits[10];
  unsigned d = 0;
  do {
    digits[d++] = (uint8_t)('0' + n % 10u);
    n /= 10u;
  } while (n);
  while (d) buf[k++] = digits[--d];
  return k;
}

/* Realization names by BKPR code (bcir.abi.planner_abi.NAMES); "vec" carries its width. */
static const char *const kh_names[BCIR_KP_NAME_COUNT] = {
    "noop", "barrier", "atomic", "blocked", "gather", "scalar", "vec", "strided", "ux_bucket",
    "tile"};

typedef struct kh_ctx {
  const bcir_kp_input *in;
  const bcir_kp_realization *plan;
  const bcir_kp_binding *b;
  kp_ctx x; /* the planner's tables, reused */
  kh_layout H;
} kh_ctx;

static const uint8_t *kh_step(const kh_ctx *h, uint32_t n) {
  return h->plan->data + BCIR_KP_REALIZATION_HEADER_SIZE + (size_t)BCIR_KP_STEP_SIZE * n;
}
static uint32_t kh_rid(const kh_ctx *h, uint32_t index) {
  return kp_rd32(h->b->data + h->b->off_rids + 4u * (size_t)index);
}
static int kh_has_generation(const kh_ctx *h, uint32_t rid) {
  uint32_t lo = 0, hi = h->b->n_gens;
  while (lo < hi) {
    uint32_t mid = lo + (hi - lo) / 2u, at = kp_rd32(h->b->data + h->b->off_gens + 12u * (size_t)mid);
    if (at == rid) return 1;
    if (at < rid) lo = mid + 1u;
    else hi = mid;
  }
  return 0;
}
/* The claim a step names, by id (kp_check's id table), or 0xFFFFFFFF. */
static uint32_t kh_claim_of(const kh_ctx *h, uint32_t id) {
  const kp_ctx *x = &h->x;
  uint32_t cap = x->L.cap_c, i = kp_hash32(id, cap);
  for (;;) {
    uint32_t e = S32(x->L.id_tab, i);
    if (!e) return 0xFFFFFFFFu;
    if (CL_ID(kp_claim(x, e - 1u)) == id) return e - 1u;
    i = (i + 1u) & (cap - 1u);
  }
}

/* The binding against the input: one resource count, one RID per index, and a generation for
 * exactly the declared resources (the oracle's vector covers every declared resource). */
static bcir_status kh_check_binding(kh_ctx *h) {
  const bcir_kp_input *in = h->in;
  kp_ctx *x = &h->x;
  if (h->b->n_resources != in->n_resources) return BCIR_ERR_PLANNER;
  uint32_t cap = h->H.cap_r;
  for (uint32_t i = 0; i < cap; i++) S32_SET(h->H.rid_tab, i, 0u);
  for (uint32_t r = 0; r < in->n_resources; r++) {
    uint32_t rid = kh_rid(h, r), i = kp_hash32(rid, cap);
    for (;;) {
      uint32_t e = S32(h->H.rid_tab, i);
      if (!e) {
        S32_SET(h->H.rid_tab, i, r + 1u);
        break;
      }
      if (kh_rid(h, e - 1u) == rid) return BCIR_ERR_PLANNER;
      i = (i + 1u) & (cap - 1u);
    }
    if ((kp_resource(x, r)[0] != 0) != kh_has_generation(h, rid)) return BCIR_ERR_PLANNER;
  }
  return BCIR_OK;
}

/* The oracle hydrate's laws over the steps (gem.streampack.hydrate), then the encoder's over
 * the records it would write (streampack_abi._validate_encode_contract, then the blocks). */
static bcir_status kh_check_steps(kh_ctx *h) {
  const bcir_kp_input *in = h->in;
  kp_ctx *x = &h->x;
  for (uint32_t c = 0; c < in->n_claims; c++) h->x.s[h->H.seen + c] = 0;
  uint32_t last = 0, planned = 0;
  for (uint32_t n = 0; n < h->plan->n_steps; n++) {
    const uint8_t *st = kh_step(h, n);
    uint32_t c = kh_claim_of(h, kp_rd32(st));
    if (c == 0xFFFFFFFFu || x->s[h->H.seen + c]) return BCIR_ERR_PROVENANCE;
    S32_SET(h->H.step_claim, n, c); /* n < n_claims: a step past them names a claim twice */
    uint32_t p = S32(h->H.cl_phase, c);
    if (kp_rd32(st + 4) != kp_rd32(in->data + in->off_phases + 12u * (size_t)p))
      return BCIR_ERR_PROVENANCE;
    uint32_t at = S32(h->H.pos, p);
    if (n && at < last) return BCIR_ERR_PROVENANCE;
    last = at;
    x->s[h->H.seen + c] = 1;
    planned++;
  }
  if (planned != in->n_claims) return BCIR_ERR_PROVENANCE;
  for (uint32_t n = 0; n < h->plan->n_steps; n++) {
    uint32_t w = kp_rd32(kh_step(h, n) + 8);
    if (w & (w - 1u)) return BCIR_ERR_WIDTH; /* nonzero: the BKPR decoder holds it */
  }
  for (uint32_t n = 0; n < h->plan->n_steps; n++) {
    const uint8_t *cl = kp_claim(x, S32(h->H.step_claim, n));
    if (CL_OFFSET(cl) > (uint64_t)INT64_MAX || CL_STRIDE_K(cl) > (uint64_t)INT64_MAX)
      return BCIR_ERR_OVERFLOW;
  }
  return BCIR_OK;
}

/* gem.streampack.hydrate + streampack_abi.encode, record by record (counting when w->p is NULL). */
static void kh_emit(kh_ctx *h, kh_w *w) {
  const bcir_kp_input *in = h->in;
  const bcir_kp_binding *b = h->b;
  kp_ctx *x = &h->x;
  int v4 = b->n_gens != 0;
  uint32_t n_steps = h->plan->n_steps, n_pf = 0, map_gen = 0, data_gen = 0;
  for (uint32_t i = 0; i < b->n_gens; i++) {
    const uint8_t *g = b->data + b->off_gens + 12u * (size_t)i;
    if (kp_rd32(g + 4) > map_gen) map_gen = kp_rd32(g + 4);
    if (kp_rd32(g + 8) > data_gen) data_gen = kp_rd32(g + 8);
  }
  for (uint32_t n = 0; n < n_steps; n++) {
    const uint8_t *st = kh_step(h, n);
    if (kp_rd32(st + 8) > 1u && CL_NRD(kp_claim(x, S32(h->H.step_claim, n)))) n_pf++;
  }
  /* header (64) */
  static const uint8_t magic[4] = {'B', 'S', 'P', 'K'};
  kh_bytes(w, magic, 4);
  kh_u16(w, v4 ? 4u : 1u);
  kh_u16(w, 0);
  kh_u32(w, b->topo_gen);
  kh_u32(w, map_gen);
  kh_u32(w, data_gen);
  kh_u32(w, n_steps); /* segments, prefetches, blocks, trace notes */
  kh_u32(w, n_pf);
  kh_u32(w, n_steps);
  kh_u32(w, n_steps);
  if (v4) {
    kh_u16(w, 1); /* pipeline_depth */
    kh_u16(w, 0);
    kh_u32(w, b->n_gens);
    for (unsigned i = 0; i < 20; i++) kh_u8(w, 0);
  } else {
    for (unsigned i = 0; i < 28; i++) kh_u8(w, 0);
  }
  kh_str(w, b->data + b->off_plan, b->plan_len);
  /* segments */
  uint8_t label[24];
  for (uint32_t n = 0; n < n_steps; n++) {
    const uint8_t *st = kh_step(h, n);
    uint32_t c = S32(h->H.step_claim, n), width = kp_rd32(st + 8);
    const uint8_t *cl = kp_claim(x, c);
    uint32_t ref0 = S32(x->L.cl_ref, c), n_rd = CL_NRD(cl), n_wr = CL_NWR(cl);
    kh_str(w, label, kh_label(label, "seg", n));
    kh_u64(w, CL_ID(cl));
    kh_u32(w, kp_rd32(st + 4));
    kh_u8(w, st[12]);
    kh_u32(w, width);
    kh_u32(w, 0); /* stride_k: reserved on the wire */
    uint32_t op = CL_OP(cl), op_len = kp_rd16(in->data + in->off_op_lens + 2u * (size_t)op);
    if (op_len) {
      kh_str(w, in->data + in->off_ops + S32(h->H.op_off, op), op_len);
    } else { /* the realization's name, the oracle's `claim.op or cand.name` */
      uint8_t name[40];
      size_t k = 0;
      if (st[13] == BCIR_KP_NAME_VEC) {
        k = kh_label(name, "vec", width);
      } else {
        for (const char *own = kh_names[st[13]]; own[k]; k++) name[k] = (uint8_t)own[k];
      }
      uint16_t code = kp_rd16(st + 14); /* PX-3b-2: a measured one is "<name>@<alternative>" */
      if (code) {
        name[k++] = '@';
        k += code & BCIR_KP_MEASURED_WORKERS
                 ? kh_label(name + k, "t", code & ~BCIR_KP_MEASURED_WORKERS)
                 : kh_label(name + k, "i", code);
      }
      kh_str(w, name, k);
    }
    kh_u16(w, (uint16_t)n_rd);
    for (uint32_t k = 0; k < n_rd; k++) kh_u32(w, kh_rid(h, kp_ref(x, (uint64_t)ref0 + k)));
    kh_u16(w, (uint16_t)n_wr);
    for (uint32_t k = 0; k < n_wr; k++) kh_u32(w, kh_rid(h, kp_ref(x, (uint64_t)ref0 + n_rd + k)));
    if (width > 1u && n_rd) kh_str(w, label, kh_label(label, "pf", n)); /* its prefetch */
    else kh_u16(w, 0);
    kh_u16(w, 0); /* fence_before */
    kh_u16(w, 0); /* fence_after */
    if (v4) {
      static const uint8_t host[4] = {'h', 'o', 's', 't'};
      kh_u8(w, 0); /* dispatch core */
      kh_str(w, host, 4);
    }
  }
  /* prefetches: a vector step with reads streams them ahead */
  static const uint8_t t0[2] = {'T', '0'}, linear[6] = {'l', 'i', 'n', 'e', 'a', 'r'};
  for (uint32_t n = 0; n < n_steps; n++) {
    const uint8_t *st = kh_step(h, n);
    uint32_t c = S32(h->H.step_claim, n);
    const uint8_t *cl = kp_claim(x, c);
    uint32_t ref0 = S32(x->L.cl_ref, c), n_rd = CL_NRD(cl);
    if (kp_rd32(st + 8) <= 1u || !n_rd) continue;
    kh_str(w, label, kh_label(label, "pf", n));
    kh_u32(w, 4); /* distance */
    kh_u16(w, (uint16_t)n_rd);
    for (uint32_t k = 0; k < n_rd; k++) kh_u32(w, kh_rid(h, kp_ref(x, (uint64_t)ref0 + k)));
    kh_str(w, t0, 2);
    kh_str(w, linear, 6);
    if (v4) kh_u8(w, 1); /* buffers */
  }
  /* blocks */
  for (uint32_t n = 0; n < n_steps; n++) {
    const uint8_t *cl = kp_claim(x, S32(h->H.step_claim, n));
    kh_u64(w, CL_OFFSET(cl));
    kh_u64(w, CL_COUNT(cl));
    kh_u16(w, 1);
    kh_u64(w, CL_STRIDE_K(cl));
  }
  /* trace notes */
  for (uint32_t n = 0; n < n_steps; n++) {
    kh_u64(w, kp_rd32(kh_step(h, n)));
    kh_u64(w, 0);
    kh_u64(w, 0);
  }
  /* the generation vector (v4) */
  if (v4) kh_bytes(w, b->data + b->off_gens, 12u * (size_t)b->n_gens);
}

/* Every law; then, when `need` is not NULL, the pack's size (the counting pass). `h` is ready to
 * emit on BCIR_OK. */
static bcir_status kh_prepare(kh_ctx *h, const bcir_kp_input *in, const bcir_kp_realization *plan,
                              const bcir_kp_binding *b, void *scratch, size_t scratch_len,
                              size_t *need) {
  if (need) *need = 0;
  if (!in || !in->data || !plan || !plan->data || !b || !b->data || !scratch)
    return BCIR_ERR_NOSPACE;
  kp_zero((uint8_t *)h, sizeof *h);
  h->in = in;
  h->plan = plan;
  h->b = b;
  bcir_status st = kh_plan_layout(in, b, &h->H);
  if (st != BCIR_OK) return st;
  if (scratch_len < h->H.total) return BCIR_ERR_NOSPACE;
  kp_ctx *x = &h->x;
  x->in = in;
  x->s = (uint8_t *)scratch;
  x->L = h->H.L;
  st = kp_check(x);
  if (st == BCIR_OK) st = kh_check_binding(h);
  if (st != BCIR_OK) return st;
  kp_topo(x);
  for (uint32_t t = 0; t < in->n_phases; t++) S32_SET(h->H.pos, S32(x->L.topo, t), t);
  uint64_t ref = 0;
  for (uint32_t p = 0, c = 0; p < in->n_phases; p++) {
    uint32_t nc = kp_rd32(in->data + in->off_phases + 12u * (size_t)p + 8u);
    for (uint32_t k = 0; k < nc; k++, c++) {
      const uint8_t *cl = kp_claim(x, c);
      S32_SET(h->H.cl_phase, c, p);
      S32_SET(x->L.cl_ref, c, (uint32_t)ref);
      ref += (uint32_t)CL_NRD(cl) + CL_NWR(cl);
    }
  }
  uint32_t off = 0;
  for (uint32_t i = 0; i < in->n_ops; i++) {
    S32_SET(h->H.op_off, i, off);
    off += kp_rd16(in->data + in->off_op_lens + 2u * (size_t)i);
  }
  st = kh_check_steps(h);
  if (st != BCIR_OK || !need) return st;
  kh_w count = {NULL, SIZE_MAX, 0, 0};
  kh_emit(h, &count);
  if (count.err || count.n > SIZE_MAX - BCIR_KP_CRC_SIZE) return BCIR_ERR_OVERFLOW;
  *need = count.n + BCIR_KP_CRC_SIZE;
  return BCIR_OK;
}

bcir_status bcir_kp_hydrate_size(const bcir_kp_input *in, const bcir_kp_realization *plan,
                                 const bcir_kp_binding *b, void *scratch, size_t scratch_len,
                                 size_t *bytes) {
  if (bytes) *bytes = 0;
  if (!bytes) return BCIR_ERR_NOSPACE;
  kh_ctx ctx;
  return kh_prepare(&ctx, in, plan, b, scratch, scratch_len, bytes);
}

bcir_status bcir_kp_hydrate(const bcir_kp_input *in, const bcir_kp_realization *plan,
                            const bcir_kp_binding *b, void *scratch, size_t scratch_len,
                            uint8_t *out, size_t cap, size_t *out_len) {
  if (out_len) *out_len = 0;
  kh_ctx ctx;
  /* Every law first; the write then goes straight into `out`, bounded by `cap` -- a pack that
   * does not fit is BCIR_ERR_NOSPACE with the output zeroed (bcir_kp_hydrate_size sizes it). */
  bcir_status st = out_len ? kh_prepare(&ctx, in, plan, b, scratch, scratch_len, NULL)
                           : BCIR_ERR_NOSPACE;
  if (st == BCIR_OK && !out) st = BCIR_ERR_NOSPACE;
  if (st != BCIR_OK) {
    if (out && cap) kp_zero(out, cap);
    return st;
  }
  kh_w w = {out, cap, 0, 0};
  kh_emit(&ctx, &w);
  if (!w.err) kh_u32(&w, bcir_crc32(out, w.n));
  if (w.err) {
    kp_zero(out, cap);
    return BCIR_ERR_NOSPACE;
  }
  *out_len = w.n;
  return BCIR_OK;
}
