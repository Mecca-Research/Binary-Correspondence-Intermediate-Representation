//===- fuzz_objectives.cpp - the objective registry's facade, under libFuzzer or replayed ---------------------------===//
//
// PORT-6 (bcir_objectives.h). The input's octets decode to one of four questions, now and then with an allocation
// the allocator refuses. What `objectives.py` defines, read with code of this file's own, must hold whatever the
// octets:
//
//   - the laws: every entry, under either policy, admits lawful samples of its carrier -- non-negative and finite
//     where a policy clamps, frontiers for `pareto`, non-negative rationals for `expectation` -- with no failure but
//     the one a set of all-zero pairs earns (`select` idempotent: a choice);
//   - `dag_best_path` over a small DAG is the best over every path from the source, enumerated here, and each
//     predecessor is a node whose edge gives the value it names;
//   - `dag_path_sum` is the sum over every path of (P, P x its cost), and an edge back from a node the source reaches
//     with a probability is the order's refusal;
//   - a frontier holds only input points, none dominating another, and covers every input point; a Pareto `combine` is
//     the frontier of every sum;
//   - an allocation refused is NOMEM with nothing written and nothing the allocator gave still live, and a second run
//     gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_objectives` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "bcir_objectives.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_objectives: invariant violated: %s\n", what);
  std::abort();
}
#define HOLD(cond) \
  do {             \
    if (!(cond)) violated(#cond); \
  } while (0)

struct Cursor {
  const uint8_t *p;
  size_t n;
  uint8_t next() {
    if (!n) return 0;
    n--;
    return *p++;
  }
};

struct Counting { size_t attempts = 0, fail_at = 0, live = 0; };
void *count_alloc(void *ctx, size_t n) {
  Counting *c = static_cast<Counting *>(ctx);
  if (++c->attempts == c->fail_at) return nullptr;
  void *q = std::malloc(n ? n : 1);
  if (q) c->live++;
  return q;
}
void *count_realloc(void *ctx, void *q, size_t n) {
  Counting *c = static_cast<Counting *>(ctx);
  if (++c->attempts == c->fail_at) return nullptr;
  if (!q) {
    void *r = std::malloc(n ? n : 1);
    if (r) c->live++;
    return r;
  }
  return std::realloc(q, n ? n : 1);
}
void count_free(void *ctx, void *q) {
  Counting *c = static_cast<Counting *>(ctx);
  if (q) {
    c->live--;
    std::free(q);
  }
}

using S = bcir_ob_scalar;

struct Tally { size_t inputs = 0, laws = 0, paths = 0, sums = 0, orders = 0, frontiers = 0, nomem = 0; } tally;

// --- this file's own rationals, small enough for what it draws --------------------------------------------------------

struct R {
  int64_t n = 0, d = 1;
  R() = default;
  R(int64_t a, int64_t b) {
    const int64_t g = std::gcd(a, b);
    n = g ? a / g : 0;
    d = g ? b / g : 1;
    if (d < 0) n = -n, d = -d;
  }
  bool operator==(const R &o) const { return n == o.n && d == o.d; }
};
R add(R a, R b) { return R(a.n * b.d + b.n * a.d, a.d * b.d); }
R mul(R a, R b) { return R(a.n * b.n, a.d * b.d); }
bool same(const bcir_ob_ratio &x, R y) { return R(x.num, x.den) == y; }

// --- the laws -------------------------------------------------------------------------------------------------------

void laws(Cursor &c, const bcir_host_allocator *al, bool failing) {
  const bcir_ob_kind kind = static_cast<bcir_ob_kind>(c.next() % 7);
  const bcir_ob_policy policy = c.next() & 1 ? BCIR_OB_SATURATE : BCIR_OB_CHECKED;
  const size_t count = 1 + c.next() % 9;
  std::vector<S> scalars;
  std::vector<size_t> np;
  std::vector<int64_t> pts;
  std::vector<bcir_ob_pair> pairs;
  size_t arity = 1;
  bool all_zero = true;
  for (size_t k = 0; k < count; k++) {
    switch (kind) {
      case BCIR_OB_BOOLEAN: scalars.push_back({c.next() & 1, 0}); break;
      case BCIR_OB_MIN_PLUS:
      case BCIR_OB_MAX_PLUS:
      case BCIR_OB_MIN_MAX: {
        const uint8_t b = c.next();
        // non-negative and finite where a policy clamps; the entry's own infinity besides
        if (b == 255) scalars.push_back({0, kind == BCIR_OB_MAX_PLUS ? -1 : 1});
        else scalars.push_back({b & 1 ? int64_t{b} * 977 : (int64_t{b} << 52), 0});
        break;
      }
      case BCIR_OB_LEXICOGRAPHIC:
        arity = 3;
        for (int j = 0; j < 3; j++) scalars.push_back({c.next() % 7, 0});
        break;
      case BCIR_OB_PARETO: {
        arity = 2;
        // a frontier: points on a strictly falling staircase; the first one nonempty, since the identities take
        // their arity from it (`identity_for`), so an empty first frontier fails the combine identity, there as here
        const size_t m = (k == 0) + c.next() % 4;
        int64_t x = c.next() % 5, y = 30 + c.next() % 5;
        np.push_back(m);
        for (size_t j = 0; j < m; j++) {
          pts.push_back(x);
          pts.push_back(y);
          x += 1 + c.next() % 3;
          y -= 1 + c.next() % 3;
        }
        break;
      }
      default: {
        const int64_t p = c.next() % 5, r = c.next() % 9;
        all_zero = all_zero && p == 0 && r == 0;
        pairs.push_back({{p, 1 + c.next() % 3}, {r, 1 + c.next() % 3}});
      }
    }
  }
  const bcir_ob_samples s{count, arity, scalars.data(), np.data(), pts.data(), pairs.data()};
  uint32_t problems = 77;
  const bcir_ob_status st = bcir_ob_verify(kind, policy, &s, al, &problems);
  if (failing && st == BCIR_OB_ERR_NOMEM) {
    HOLD(problems == 77);
    tally.nomem++;
    return;
  }
  HOLD(st == BCIR_OB_OK);
  HOLD(problems == (kind == BCIR_OB_EXPECTATION && all_zero ? uint32_t{BCIR_OB_LAW_SUM_IDEMPOTENT} : 0u));
  uint32_t again = 0;
  HOLD(bcir_ob_verify(kind, policy, &s, nullptr, &again) == BCIR_OB_OK && again == problems);
  tally.laws++;
}

// --- dag_best_path, against every path ---------------------------------------------------------------------------------

struct Edge { size_t u, v; int64_t w[3]; };

// The value of a path under the objective, folded from `one` -- this file's own reading of each entry.
struct Fold {
  bcir_ob_kind kind;
  size_t arity;
  void one(int64_t *v, bool &inf) const {
    inf = kind == BCIR_OB_MIN_MAX;  // min_max's `one` is -inf, below every weight
    for (size_t k = 0; k < arity; k++) v[k] = kind == BCIR_OB_BOOLEAN ? 1 : 0;
  }
  void step(int64_t *v, bool &inf, const int64_t *w) const {
    if (kind == BCIR_OB_MIN_MAX) {
      v[0] = inf ? w[0] : std::max(v[0], w[0]);
      inf = false;
    } else if (kind == BCIR_OB_BOOLEAN) {
      v[0] = v[0] && w[0];
    } else {
      for (size_t k = 0; k < arity; k++) v[k] += w[k];
    }
  }
  // whether a path value `a` beats `b`
  bool better(const int64_t *a, const int64_t *b) const {
    if (kind == BCIR_OB_MAX_PLUS) return a[0] > b[0];
    if (kind == BCIR_OB_BOOLEAN) return a[0] && !b[0];
    return std::lexicographical_compare(a, a + arity, b, b + arity);
  }
};

void enumerate(const std::vector<Edge> &edges, const Fold &f, size_t u, int64_t *v, bool inf, std::vector<bool> &seen,
               std::vector<std::vector<int64_t>> &best, std::vector<bool> &best_inf) {
  seen[u] = true;
  // only the source holds min_max's -inf (no edge enters it), and nothing finite beats it
  const bool beats = best[u].empty() || (inf && !best_inf[u]) || (!inf && !best_inf[u] && f.better(v, best[u].data()));
  if (beats) {
    best[u].assign(v, v + f.arity);
    best_inf[u] = inf;
  }
  for (const Edge &e : edges)
    if (e.u == u) {
      int64_t next[3] = {v[0], v[1], v[2]};
      bool ninf = inf;
      f.step(next, ninf, e.w);
      enumerate(edges, f, e.v, next, ninf, seen, best, best_inf);
    }
}

void paths(Cursor &c, const bcir_host_allocator *al, bool failing) {
  static constexpr bcir_ob_kind kinds[5] = {BCIR_OB_MIN_PLUS, BCIR_OB_MAX_PLUS, BCIR_OB_MIN_MAX, BCIR_OB_BOOLEAN,
                                            BCIR_OB_LEXICOGRAPHIC};
  const bcir_ob_kind kind = kinds[c.next() % 5];
  const size_t arity = kind == BCIR_OB_LEXICOGRAPHIC ? 1 + c.next() % 3 : 1;
  const size_t n = 2 + c.next() % 6, source = c.next() % 2 == 0 ? 0 : c.next() % n;
  std::vector<Edge> edges;
  for (size_t u = 0; u < n; u++)
    for (size_t v = u + 1; v < n; v++)
      if (c.next() % 3 == 0) {
        Edge e{u, v, {0, 0, 0}};
        for (size_t k = 0; k < arity; k++) e.w[k] = kind == BCIR_OB_BOOLEAN ? c.next() % 3 != 0 : c.next() % 9;
        edges.push_back(e);
      }
  std::vector<bcir_ob_edge> flat;
  std::vector<S> w;
  for (const Edge &e : edges) {
    flat.push_back({e.u, e.v});
    for (size_t k = 0; k < arity; k++) w.push_back({e.w[k], 0});
  }
  const size_t width = edges.empty() && kind == BCIR_OB_LEXICOGRAPHIC ? 0 : arity;
  std::vector<S> best(n * 3, S{-7, 0});
  std::vector<int64_t> pred(n, -7);
  const bcir_ob_status st = bcir_ob_dag_best_path(kind, BCIR_OB_CHECKED, arity, n, flat.data(), w.data(), flat.size(),
                                                  source, al, best.data(), pred.data());
  if (failing && st == BCIR_OB_ERR_NOMEM) {
    HOLD(pred[0] == -7 && best[0].value == -7);
    tally.nomem++;
    return;
  }
  HOLD(st == BCIR_OB_OK);
  const Fold f{kind, arity};
  std::vector<std::vector<int64_t>> want(n);
  std::vector<bool> want_inf(n, false), seen(n, false);
  int64_t v[3];
  bool inf = false;
  f.one(v, inf);
  enumerate(edges, f, source, v, inf, seen, want, want_inf);
  for (size_t x = 0; x < n; x++) {
    const S *got = best.data() + x * width;
    if (!seen[x]) {  // unreached: the entry's `zero`
      if (width) HOLD(kind == BCIR_OB_BOOLEAN ? got[0].value == 0 && !got[0].infinite
                      : got[0].infinite == (kind == BCIR_OB_MAX_PLUS ? -1 : 1));
      HOLD(pred[x] == -1);
      continue;
    }
    if (x == source) HOLD(pred[x] == -1);  // no edge enters the source
    if (kind == BCIR_OB_BOOLEAN && want[x][0] == 0) {  // reached by no true path: the zero, never relaxed into
      HOLD(got[0].value == 0);
      continue;
    }
    if (want_inf[x]) {
      HOLD(got[0].infinite == -1);
    } else {
      for (size_t k = 0; k < width; k++) HOLD(!got[k].infinite && got[k].value == want[x][k]);
    }
    if (x != source) {  // a predecessor's edge gives the value it names
      HOLD(pred[x] >= 0);
      bool found = false;
      for (const Edge &e : edges)
        if (e.u == static_cast<size_t>(pred[x]) && e.v == x) {
          const S *at = best.data() + e.u * width;
          int64_t from[3] = {0, 0, 0};
          bool finf = at[0].infinite == -1;
          for (size_t k = 0; k < width; k++) from[k] = at[k].value;
          f.step(from, finf, e.w);
          bool match = finf == (got[0].infinite == -1);
          for (size_t k = 0; k < width && match && !finf; k++) match = from[k] == got[k].value;
          found = found || match;
        }
      HOLD(found);
    }
  }
  std::vector<S> again(n * 3);
  std::vector<int64_t> pred2(n);
  HOLD(bcir_ob_dag_best_path(kind, BCIR_OB_CHECKED, arity, n, flat.data(), w.data(), flat.size(), source, nullptr,
                             again.data(), pred2.data()) == BCIR_OB_OK);
  HOLD(pred2 == pred);
  tally.paths++;
}

// --- dag_path_sum, against every path -----------------------------------------------------------------------------------

void walk(const std::vector<bcir_ob_edge> &edges, const std::vector<R> &q, const std::vector<int64_t> &cost, size_t u,
          R p, R c, std::vector<R> &P, std::vector<R> &E) {
  P[u] = add(P[u], p);
  E[u] = add(E[u], mul(p, c));
  for (size_t k = 0; k < edges.size(); k++)
    if (edges[k].u == u && edges[k].v > u) walk(edges, q, cost, edges[k].v, mul(p, q[k]), add(c, R(cost[k], 1)), P, E);
}

void sums(Cursor &c, const bcir_host_allocator *al, bool failing) {
  const size_t n = 2 + c.next() % 6, source = c.next() % 3 == 0 ? c.next() % n : 0;
  std::vector<bcir_ob_edge> edges;
  std::vector<R> q;
  std::vector<int64_t> cost;
  for (size_t u = 0; u < n; u++)
    for (size_t v = u + 1; v < n; v++)
      if (c.next() % 3 == 0) {
        edges.push_back({u, v});
        q.push_back(R(c.next() % 5, 4));
        cost.push_back(c.next() % 7);
      }
  const bool back = c.next() % 8 == 0 && n > 1;
  size_t back_from = 0;
  if (back) {  // one edge back, to a node not higher
    back_from = 1 + c.next() % (n - 1);
    edges.push_back({back_from, c.next() % (back_from + 1)});
    q.push_back(R(1, 2));
    cost.push_back(1);
  }
  std::vector<bcir_ob_pair> w;
  for (size_t k = 0; k < edges.size(); k++) {
    const R qc = mul(q[k], R(cost[k], 1));
    w.push_back({{q[k].n, q[k].d}, {qc.n, qc.d}});
  }
  std::vector<bcir_ob_pair> val(n, bcir_ob_pair{{-7, 1}, {-7, 1}});
  const bcir_ob_status st = bcir_ob_dag_path_sum(n, edges.data(), w.data(), edges.size(), source, al, val.data());
  if (failing && st == BCIR_OB_ERR_NOMEM) {
    HOLD(val[0].p.num == -7);
    tally.nomem++;
    return;
  }
  std::vector<R> P(n, R(0, 1)), E(n, R(0, 1));
  walk(edges, q, cost, source, R(1, 1), R(0, 1), P, E);
  if (back && back_from >= source && !(P[back_from] == R(0, 1) && E[back_from] == R(0, 1))) {
    HOLD(st == BCIR_OB_ERR_ORDER && val[0].p.num == -7);
    tally.orders++;
    return;
  }
  HOLD(st == BCIR_OB_OK);
  for (size_t x = 0; x < n; x++) HOLD(same(val[x].p, P[x]) && same(val[x].r, E[x]));
  tally.sums++;
}

// --- frontiers ---------------------------------------------------------------------------------------------------------

bool dominates(const int64_t *a, const int64_t *b, size_t arity) { return bcir_ob_dominates(arity, a, b) != 0; }

// `out` is the frontier of `in`: each of its points one of `in`'s, none dominating another, every point of `in`
// dominated by or equal to one of them, ascending and distinct.
void is_frontier(const std::vector<int64_t> &in, const std::vector<int64_t> &out, size_t n_out, size_t arity) {
  const size_t n_in = arity ? in.size() / arity : 0;
  for (size_t i = 0; i < n_out; i++) {
    const int64_t *p = out.data() + i * arity;
    bool member = false;
    for (size_t k = 0; k < n_in && !member; k++) member = std::equal(p, p + arity, in.data() + k * arity);
    HOLD(member);
    for (size_t j = 0; j < n_out; j++) HOLD(i == j || !dominates(out.data() + j * arity, p, arity));
    if (i) HOLD(std::lexicographical_compare(p - arity, p, p, p + arity));
  }
  for (size_t k = 0; k < n_in; k++) {
    const int64_t *q = in.data() + k * arity;
    bool covered = false;
    for (size_t i = 0; i < n_out && !covered; i++)
      covered = std::equal(q, q + arity, out.data() + i * arity) || dominates(out.data() + i * arity, q, arity);
    HOLD(covered);
  }
}

void frontiers(Cursor &c, const bcir_host_allocator *al, bool failing) {
  const size_t arity = 1 + c.next() % 3, na = c.next() % 7, nb = c.next() % 5;
  std::vector<int64_t> a, b;
  for (size_t k = 0; k < na * arity; k++) a.push_back(static_cast<int64_t>(c.next() % 9) - 3);
  for (size_t k = 0; k < nb * arity; k++) b.push_back(static_cast<int64_t>(c.next() % 9) - 3);
  std::vector<int64_t> out((na * nb + na + nb + 1) * arity, -77);
  size_t n = 0;
  const bcir_ob_status st = bcir_ob_frontier(arity, a.data(), na, al, out.data(), na + 1, &n);
  if (failing && st == BCIR_OB_ERR_NOMEM) {
    HOLD(out[0] == -77);
    tally.nomem++;
    return;
  }
  HOLD(st == BCIR_OB_OK);
  is_frontier(a, out, n, arity);
  // a Pareto combine: the frontier of every sum
  std::vector<int64_t> sums;
  for (size_t i = 0; i < na; i++)
    for (size_t j = 0; j < nb; j++)
      for (size_t k = 0; k < arity; k++) sums.push_back(a[i * arity + k] + b[j * arity + k]);
  HOLD(bcir_ob_pareto_combine(BCIR_OB_CHECKED, arity, a.data(), na, b.data(), nb, nullptr, out.data(), na * nb + 1,
                              &n) == BCIR_OB_OK);
  is_frontier(sums, out, n, arity);
  // a Pareto select: the frontier of the union
  std::vector<int64_t> both(a);
  both.insert(both.end(), b.begin(), b.end());
  HOLD(bcir_ob_pareto_select(arity, a.data(), na, b.data(), nb, nullptr, out.data(), na + nb + 1, &n) == BCIR_OB_OK);
  is_frontier(both, out, n, arity);
  tally.frontiers++;
}

int one_input(const uint8_t *data, size_t size) {
  Cursor c{data, size};
  tally.inputs++;
  const uint8_t shape = c.next(), fail = c.next();
  Counting counting;
  counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 8 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  const bool failing = counting.fail_at != 0;
  switch (shape % 4) {
    case 0: laws(c, &al, failing); break;
    case 1: paths(c, &al, failing); break;
    case 2: sums(c, &al, failing); break;
    default: frontiers(c, &al, failing); break;
  }
  HOLD(counting.live == 0);
  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return one_input(data, size); }

#ifndef BCIR_LIBFUZZER
int main(int argc, char **argv) {
  if (argc > 1) {
    for (int k = 1; k < argc; k++) {
      std::FILE *f = std::fopen(argv[k], "rb");
      if (!f) {
        std::fprintf(stderr, "fuzz_objectives: cannot read %s\n", argv[k]);
        return 2;
      }
      std::vector<uint8_t> bytes;
      int ch;
      while ((ch = std::fgetc(f)) != EOF) bytes.push_back(static_cast<uint8_t>(ch));
      std::fclose(f);
      one_input(bytes.data(), bytes.size());
    }
  } else {
    uint64_t state = 0x9E3779B97F4A7C15ull;  // a fixed stream: the same inputs on every host
    std::vector<uint8_t> bytes;
    for (size_t k = 0; k < 6000; k++) {
      bytes.clear();
      for (size_t j = 0; j < 96; j++) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        bytes.push_back(static_cast<uint8_t>(state >> 24));
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_objectives: %zu inputs; %zu sample sets admitted, %zu best paths and %zu path sums held to every "
              "path (%zu refused for the order), %zu frontiers; %zu refused an allocation\n",
              tally.inputs, tally.laws, tally.paths, tally.sums, tally.orders, tally.frontiers, tally.nomem);
  if (argc == 1 && (!tally.laws || !tally.paths || !tally.sums || !tally.orders || !tally.frontiers || !tally.nomem)) {
    std::printf("fuzz_objectives: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
