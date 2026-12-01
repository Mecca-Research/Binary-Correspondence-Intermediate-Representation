//===- fuzz_dataflow.cpp - the dataflow models' facade, under libFuzzer or replayed -------===//
//
// PORT-6 (bcir_dataflow.h). The input's octets decode to a small region -- up to five actors over FIFOs 0..7, each
// port of one to three phases of rates 0..4, initial tokens 0..3, latencies 0..9, a port now and then malformed --
// a query (the SDF model or the timed one), and on request an allocation the allocator refuses. This file reads what
// the oracle's `dataflow.py` defines, with code of its own, and what must hold, whatever the octets:
//
//   - the status is one of the facade's, NOMEM only where an allocation was refused, nothing written on a refusal,
//     and nothing the allocator gave still live on return;
//   - an SDF model balances every channel, its repetition vector shares no factor within a connected component, its
//     firings are the vector times the phases, and its schedule is this file's round robin, firing for firing: never
//     a token that is not there, every FIFO back at its delays, each bound the schedule's peak;
//   - a timed model's cycle time is the maximum over every simple cycle of the channel graph (each actor's self-cycle
//     of one token included) of latency over tokens, enumerated here, reduced; its critical cycle closes on itself;
//   - a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_dataflow` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

#include "bcir_dataflow.h"

namespace {

[[noreturn]] void violated(const char *what) {
  std::fprintf(stderr, "fuzz_dataflow: invariant violated: %s\n", what);
  std::abort();
}
#define HOLD(cond) \
  do {             \
    if (!(cond)) violated(#cond); \
  } while (0)

struct Cursor {
  const uint8_t *p; size_t n;
  uint8_t next() { if (!n) return 0; n--; return *p++; }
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
  if (!q) { void *r = std::malloc(n ? n : 1); if (r) c->live++; return r; }
  return std::realloc(q, n ? n : 1);
}
void count_free(void *ctx, void *q) {
  Counting *c = static_cast<Counting *>(ctx);
  if (q) { c->live--; std::free(q); }
}

struct Actor {
  int64_t id = 0, latency = 0;
  std::vector<int64_t> reads, writes;
  std::vector<std::pair<int64_t, std::vector<int64_t>>> consume, produce;
  std::vector<bcir_df_initial> initial;
};

struct Region {
  std::vector<Actor> actors;
  std::vector<std::vector<bcir_df_port>> ports;
  std::vector<bcir_df_actor> view;
  const bcir_df_actor *build() {
    ports.assign(actors.size(), {});
    view.clear();
    for (size_t i = 0; i < actors.size(); i++) {
      for (auto &[rid, rates] : actors[i].consume) ports[i].push_back({rid, rates.data(), rates.size()});
      for (auto &[rid, rates] : actors[i].produce) ports[i].push_back({rid, rates.data(), rates.size()});
    }
    for (size_t i = 0; i < actors.size(); i++) {
      Actor &x = actors[i];
      view.push_back({x.id, x.reads.data(), x.reads.size(), x.writes.data(), x.writes.size(), ports[i].data(),
                      x.consume.size(), ports[i].data() + x.consume.size(), x.produce.size(), x.initial.data(),
                      x.initial.size(), x.latency});
    }
    return view.data();
  }
};

// A region whose FIFOs mostly have one producer and one consumer, of one phase count an actor, all homogeneous now and
// then; and, on request, one malformation of the kinds the oracle refuses, one of them a FIFO with no consumer.
Region decode(Cursor &c, int &query, bool &open) {
  Region r;
  query = c.next() & 1;
  const uint8_t shape = c.next();
  const bool homogeneous = (shape & 3) == 0;
  const size_t n = 1 + c.next() % 5;
  std::vector<size_t> phases(n);
  for (size_t i = 0; i < n; i++) {
    r.actors.push_back({});
    r.actors[i].id = static_cast<int64_t>(i) + 1 + (shape >> 6) * 10;
    r.actors[i].latency = c.next() % 10;
    phases[i] = homogeneous ? 1 : 1 + c.next() % 3;
  }
  auto rates = [&](size_t phase_count) {
    std::vector<int64_t> v(phase_count);
    for (auto &x : v) x = homogeneous ? 1 : (c.next() % 8 == 0 ? 0 : 1 + c.next() % 4);
    return v;
  };
  // a chain through every actor, so each has a port, then FIFOs between any two
  const int64_t fifos = static_cast<int64_t>(n) - 1 + c.next() % 4;
  for (int64_t rid = 0; rid < std::max<int64_t>(fifos, 1); rid++) {
    const bool chain = rid + 1 < static_cast<int64_t>(n);
    const size_t p = chain ? static_cast<size_t>(rid) : c.next() % n, q = chain ? static_cast<size_t>(rid) + 1 : c.next() % n;
    Actor &a = r.actors[p];
    a.writes.push_back(rid);
    a.produce.push_back({rid, rates(phases[p])});
    if (c.next() % 3 == 0) a.initial.push_back({rid, c.next() % 4});
    Actor &b = r.actors[q];
    b.reads.push_back(rid);
    b.consume.push_back({rid, rates(phases[q])});
  }
  switch ((shape >> 2) & 15) {  // one malformation, a quarter of the time
    case 1: if (!r.actors[0].reads.empty()) r.actors[0].reads.pop_back(); break;
    case 2: if (!r.actors[0].produce.empty()) r.actors[0].produce[0].second.clear(); break;
    case 3: if (!r.actors[0].consume.empty()) r.actors[0].consume.push_back(r.actors[0].consume[0]); break;
    case 4: r.actors[0].initial.push_back({99, 1}); break;
    case 5:  // a FIFO consumed outside the region: an open stream, and nothing else malformed (an actor left with no
             // port at all would be a `rate`)
      for (Actor &x : r.actors)
        if (!x.consume.empty() && x.consume.size() + x.produce.size() > 1) {
          x.reads.pop_back();
          x.consume.pop_back();
          open = true;
          break;
        }
      break;
    default: break;
  }
  return r;
}

int64_t gcd64(int64_t a, int64_t b) { return std::gcd(a < 0 ? -a : a, b < 0 ? -b : b); }

// The round robin the oracle defines, replayed: the schedule, the peaks, and whether it completes.
struct Replay { std::vector<int64_t> schedule; std::map<int64_t, int64_t> peak; bool ok = true; };

Replay round_robin(const Region &r, const std::vector<int64_t> &firings) {
  Replay out;
  std::map<int64_t, int64_t> tokens;
  for (const Actor &a : r.actors)
    for (auto &[rid, rates] : a.produce) tokens[rid] = 0;
  for (const Actor &a : r.actors)
    for (const bcir_df_initial &t : a.initial) tokens[t.rid] = t.tokens;
  out.peak = tokens;
  std::vector<int64_t> fired(r.actors.size(), 0);
  int64_t remaining = std::accumulate(firings.begin(), firings.end(), int64_t{0});
  while (remaining) {
    bool progressed = false;
    for (size_t i = 0; i < r.actors.size(); i++) {
      const Actor &a = r.actors[i];
      if (fired[i] >= firings[i]) continue;
      const size_t phases = (a.consume.empty() ? a.produce[0].second : a.consume[0].second).size();
      const size_t ph = static_cast<size_t>(fired[i] % static_cast<int64_t>(phases));
      bool ready = true;
      for (auto &[rid, rates] : a.consume) ready = ready && tokens[rid] >= rates[ph];
      if (!ready) continue;
      for (auto &[rid, rates] : a.consume) tokens[rid] -= rates[ph];
      for (auto &[rid, rates] : a.produce) {
        tokens[rid] += rates[ph];
        out.peak[rid] = std::max(out.peak[rid], tokens[rid]);
      }
      fired[i]++, remaining--, progressed = true;
      out.schedule.push_back(a.id);
    }
    if (!progressed) { out.ok = false; break; }
  }
  return out;
}

// The maximum over every simple cycle of latency over tokens, by enumeration (dataflow_fixtures.max_cycle_ratio).
std::pair<int64_t, int64_t> max_cycle_ratio(const Region &r) {
  struct E { size_t u, v; int64_t d; };
  std::vector<E> edges;
  std::map<int64_t, size_t> producer, consumer;
  std::map<int64_t, int64_t> initial;
  for (size_t i = 0; i < r.actors.size(); i++) {
    for (auto &[rid, rates] : r.actors[i].produce) producer[rid] = i;
    for (auto &[rid, rates] : r.actors[i].consume) consumer[rid] = i;
    for (const bcir_df_initial &t : r.actors[i].initial) initial[t.rid] = t.tokens;
  }
  for (auto &[rid, p] : producer) edges.push_back({p, consumer.at(rid), initial.count(rid) ? initial[rid] : 0});
  for (size_t i = 0; i < r.actors.size(); i++) edges.push_back({i, i, 1});
  int64_t bn = -1, bd = 1;
  struct Frame { size_t node; std::vector<size_t> path; std::vector<bool> seen; };
  for (size_t start = 0; start < r.actors.size(); start++) {
    std::vector<Frame> stack{{start, {}, std::vector<bool>(r.actors.size(), false)}};
    stack.back().seen[start] = true;
    while (!stack.empty()) {
      Frame f = stack.back();
      stack.pop_back();
      for (size_t k = 0; k < edges.size(); k++) {
        if (edges[k].u != f.node) continue;
        if (edges[k].v == start) {
          int64_t tokens = 0, work = 0;
          for (size_t i : f.path) tokens += edges[i].d, work += r.actors[edges[i].u].latency;
          tokens += edges[k].d, work += r.actors[edges[k].u].latency;
          HOLD(tokens > 0);  // a model the facade returned has no zero-token cycle
          if (bn < 0 || work * bd > bn * tokens) bn = work, bd = tokens;
        } else if (edges[k].v > start && !f.seen[edges[k].v]) {
          Frame g = f;
          g.node = edges[k].v;
          g.path.push_back(k);
          g.seen[edges[k].v] = true;
          stack.push_back(g);
        }
      }
    }
  }
  int64_t g = gcd64(bn, bd);
  return {bn / g, bd / g};
}

struct Tally { size_t inputs = 0, sdf = 0, timed = 0, refused = 0, nomem = 0; std::map<int, size_t> by; } tally;

int one_input(const uint8_t *data, size_t size) {
  Cursor c{data, size};
  const uint8_t fail = c.next();
  int query = 0;
  bool open = false;
  Region r = decode(c, query, open);
  const bcir_df_actor *v = r.build();
  const size_t n = r.actors.size();
  tally.inputs++;
  Counting counting;
  counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 8 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  bcir_df_status got;
  if (query == 0) {
    static std::vector<int64_t> schedule(BCIR_DF_ITERATION_BUDGET), s2(BCIR_DF_ITERATION_BUDGET);  // one buffer each
    schedule[0] = -7;
    std::vector<int64_t> phases(n, -7), rep(n, -7), firings(n, -7);
    std::vector<bcir_df_channel> channels(16, bcir_df_channel{-7, -7, -7, -7, -7});
    bcir_df_sdf m{phases.data(), rep.data(), firings.data(), channels.data(), 0, channels.size(), schedule.data(), 0,
                  schedule.size()};
    got = bcir_df_sdf_model(v, n, &al, &m);
    if (got == BCIR_DF_OK) {
      // balance, the smallest vector, the firings, and the schedule replayed
      std::map<int64_t, size_t> at;
      for (size_t i = 0; i < n; i++) at[r.actors[i].id] = i;
      std::vector<size_t> comp(n);
      std::iota(comp.begin(), comp.end(), size_t{0});
      auto root = [&](size_t x) { while (comp[x] != x) x = comp[x] = comp[comp[x]]; return x; };
      for (size_t k = 0; k < m.n_channels; k++) {
        const bcir_df_channel &ch = channels[k];
        const Actor &p = r.actors[at.at(ch.producer)], &q = r.actors[at.at(ch.consumer)];
        int64_t ps = 0, cs = 0;
        for (auto &[rid, rates] : p.produce)
          if (rid == ch.rid) ps = std::accumulate(rates.begin(), rates.end(), int64_t{0});
        for (auto &[rid, rates] : q.consume)
          if (rid == ch.rid) cs = std::accumulate(rates.begin(), rates.end(), int64_t{0});
        HOLD(rep[at.at(ch.producer)] * ps == rep[at.at(ch.consumer)] * cs);
        comp[root(at.at(ch.producer))] = root(at.at(ch.consumer));
      }
      std::map<size_t, int64_t> common;
      for (size_t i = 0; i < n; i++) {
        HOLD(rep[i] > 0 && firings[i] == rep[i] * phases[i]);
        common[root(i)] = gcd64(common[root(i)], rep[i]);
      }
      for (auto &[k, g] : common) HOLD(g == 1);
      Replay want = round_robin(r, firings);
      HOLD(want.ok && want.schedule.size() == m.n_schedule);
      HOLD(std::equal(want.schedule.begin(), want.schedule.end(), schedule.begin()));
      for (size_t k = 0; k < m.n_channels; k++) HOLD(want.peak.at(channels[k].rid) == channels[k].buffer);
      std::vector<int64_t> rep2(n), ph2(n), f2(n);
      std::vector<bcir_df_channel> c2(16);
      bcir_df_sdf again{ph2.data(), rep2.data(), f2.data(), c2.data(), 0, c2.size(), s2.data(), 0, s2.size()};
      HOLD(bcir_df_sdf_model(v, n, nullptr, &again) == BCIR_DF_OK && rep2 == rep && again.n_schedule == m.n_schedule);
      tally.sdf++;
    } else {
      HOLD(phases[0] == -7 && rep[0] == -7 && schedule[0] == -7 && channels[0].rid == -7);
    }
  } else {
    std::vector<bcir_df_node> critical(BCIR_DF_TIMED_LIMIT + 1, bcir_df_node{-7, -7, -7});
    bcir_df_timed t{-7, -7, critical.data(), 0, critical.size()};
    got = bcir_df_timed_model(v, n, &al, &t);
    if (got == BCIR_DF_OK) {
      auto [num, den] = max_cycle_ratio(r);
      HOLD(t.cycle_den > 0 && gcd64(t.cycle_num, t.cycle_den) == 1);
      HOLD(t.cycle_num == num && t.cycle_den == den);
      HOLD(t.n_critical >= 2 && critical[0].kind == critical[t.n_critical - 1].kind &&
           critical[0].id == critical[t.n_critical - 1].id && critical[0].k == critical[t.n_critical - 1].k);
      bcir_df_timed again{0, 0, critical.data(), 0, critical.size()};
      const size_t first = t.n_critical;
      HOLD(bcir_df_timed_model(v, n, nullptr, &again) == BCIR_DF_OK && again.cycle_num == t.cycle_num &&
           again.n_critical == first);
      tally.timed++;
    } else {
      HOLD(t.cycle_num == -7 && critical[0].kind == -7);
    }
  }
  HOLD(counting.live == 0);
  HOLD(!open || got == BCIR_DF_ERR_OPEN_STREAM || got == BCIR_DF_ERR_NOMEM);
  if (got == BCIR_DF_ERR_NOMEM) {
    HOLD(counting.fail_at != 0);
    tally.nomem++;
  } else if (got != BCIR_DF_OK) {
    HOLD(got > BCIR_DF_OK && got <= BCIR_DF_ERR_CAPACITY && got != BCIR_DF_ERR_INVALID && got != BCIR_DF_ERR_CAPACITY);
    tally.refused++;
    tally.by[got]++;
  }
  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return one_input(data, size); }

#ifndef BCIR_LIBFUZZER
int main(int argc, char **argv) {
  if (argc > 1) {
    for (int k = 1; k < argc; k++) {
      std::FILE *f = std::fopen(argv[k], "rb");
      if (!f) { std::fprintf(stderr, "fuzz_dataflow: cannot read %s\n", argv[k]); return 2; }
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
      size_t len = 0;
      for (size_t j = 0; j < 200; j++) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        if (j == 0) len = 8 + state % 190;
        else if (j <= len) bytes.push_back(static_cast<uint8_t>(state >> 24));
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_dataflow: %zu inputs, %zu SDF models, %zu timed models; refused %zu (rate %zu, open-stream %zu, "
              "inconsistent %zu, deadlock %zu, budget %zu), %zu an allocation\n", tally.inputs, tally.sdf, tally.timed,
              tally.refused, tally.by[BCIR_DF_ERR_RATE], tally.by[BCIR_DF_ERR_OPEN_STREAM],
              tally.by[BCIR_DF_ERR_INCONSISTENT], tally.by[BCIR_DF_ERR_DEADLOCK], tally.by[BCIR_DF_ERR_BUDGET],
              tally.nomem);
  if (argc == 1 && (!tally.sdf || !tally.timed || !tally.by[BCIR_DF_ERR_RATE] || !tally.by[BCIR_DF_ERR_OPEN_STREAM] ||
                    !tally.by[BCIR_DF_ERR_INCONSISTENT] ||
                    !tally.by[BCIR_DF_ERR_DEADLOCK] || !tally.nomem)) {
    std::printf("fuzz_dataflow: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
