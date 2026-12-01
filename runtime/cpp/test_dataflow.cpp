//===- test_dataflow.cpp - the dataflow models' contracts, and their text driver (PORT-6, bcir_dataflow.h) ---===//
//
// Two modes. With no argument: the facade's contracts -- the oracle corpus's hand-derived regions (a multirate pair,
// the CD-to-DAT converter, a cycle with a delay, a cyclo-static downsampler, a two-phase source, the timed pipeline and
// rings) and its refusals (deadlock, inconsistent rates, an open stream, ports disagreeing on phases), every refusal
// of this file's own (INVALID, RANGE, LIMIT, CAPACITY), determinism, and every allocation of each entry point refused
// in turn (NOMEM, nothing leaked, nothing written). With FILE: each case of test_cpp_dataflow.py's corpus modelled and
// printed in the text the oracle's model prints there, which the parity test compares line for line.
//===----------------------------------------------------------------------===//
#include "bcir_dataflow.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
  } while (0)

// An actor as the fixtures' `actor(i, rd, wr, consume, produce, initial, latency)` writes it.
struct Actor {
  int64_t id = 0, latency = 0;
  std::vector<int64_t> reads, writes;
  std::vector<std::pair<int64_t, std::vector<int64_t>>> consume, produce;
  std::vector<bcir_df_initial> initial;
};

struct Region {
  std::vector<Actor> actors;
  std::vector<std::vector<bcir_df_port>> ports;  // per actor: its consume ports then its produce ports
  std::vector<bcir_df_actor> view;
  Actor &add(int64_t id, int64_t latency = 0) {
    actors.push_back({});
    actors.back().id = id, actors.back().latency = latency;
    return actors.back();
  }
  const bcir_df_actor *build() {
    ports.assign(actors.size(), {});
    view.clear();
    for (size_t i = 0; i < actors.size(); i++) {
      Actor &x = actors[i];
      for (auto &[rid, rates] : x.consume) ports[i].push_back({rid, rates.data(), rates.size()});
      for (auto &[rid, rates] : x.produce) ports[i].push_back({rid, rates.data(), rates.size()});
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

struct SdfResult {
  bcir_df_status status;
  std::vector<int64_t> phases, repetition, firings, schedule;
  std::vector<bcir_df_channel> channels;
  bcir_df_sdf m{};
};

SdfResult sdf(Region &r, const bcir_host_allocator *al = nullptr, size_t cap_schedule = BCIR_DF_ITERATION_BUDGET) {
  SdfResult out;
  const size_t n = r.actors.size();
  out.phases.assign(n, -7), out.repetition.assign(n, -7), out.firings.assign(n, -7);
  size_t ports = 0;
  for (const Actor &a : r.actors) ports += a.produce.size();
  out.channels.assign(ports + 1, bcir_df_channel{-7, -7, -7, -7, -7});
  out.schedule.assign(cap_schedule ? cap_schedule : 1, -7);
  out.m = {out.phases.data(), out.repetition.data(), out.firings.data(), out.channels.data(), 0, ports,
           out.schedule.data(), 0, cap_schedule};
  const bcir_df_actor *v = r.build();
  out.status = bcir_df_sdf_model(v, n, al, &out.m);
  return out;
}

struct TimedResult {
  bcir_df_status status;
  bcir_df_timed m{};
  std::vector<bcir_df_node> critical;
};

TimedResult timed(Region &r, const bcir_host_allocator *al = nullptr, size_t cap = BCIR_DF_TIMED_LIMIT + 1) {
  TimedResult out;
  out.critical.assign(cap ? cap : 1, bcir_df_node{-7, -7, -7});
  out.m = {-7, -7, out.critical.data(), 0, cap};
  const bcir_df_actor *v = r.build();
  out.status = bcir_df_timed_model(v, r.actors.size(), al, &out.m);
  return out;
}

std::map<int64_t, int64_t> by_actor(const Region &r, const std::vector<int64_t> &v) {
  std::map<int64_t, int64_t> out;
  for (size_t i = 0; i < r.actors.size(); i++) out[r.actors[i].id] = v[i];
  return out;
}

// --- a counting allocator that refuses attempt `fail_at` (0: none) ---------------------------------------------------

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

// --- the oracle corpus's regions ----------------------------------------------------------------------------------------

// A chain of actors 1..n+1 with rates [(produce, consume), ...] on FIFOs base.. (the fixtures' `_chain`).
Region chain(const std::vector<std::pair<int64_t, int64_t>> &rates, int64_t base = 100) {
  Region r;
  const int64_t n = static_cast<int64_t>(rates.size());
  for (int64_t i = 0; i <= n; i++) {
    Actor &a = r.add(i + 1);
    if (i) a.reads = {base + i - 1}, a.consume = {{base + i - 1, {rates[static_cast<size_t>(i - 1)].second}}};
    if (i < n) a.writes = {base + i}, a.produce = {{base + i, {rates[static_cast<size_t>(i)].first}}};
  }
  return r;
}

// A ring 1 -> 2 -> ... -> n -> 1 of homogeneous actors, `tokens` on the channel closing it (the fixtures' `_ring`).
Region ring(const std::vector<int64_t> &latencies, int64_t tokens, int64_t base = 200) {
  Region r;
  const int64_t n = static_cast<int64_t>(latencies.size());
  for (int64_t i = 0; i < n; i++) {
    Actor &a = r.add(i + 1, latencies[static_cast<size_t>(i)]);
    const int64_t into = base + (i - 1 + n) % n, outof = base + i;
    a.reads = {into}, a.writes = {outof};
    a.consume = {{into, {1}}}, a.produce = {{outof, {1}}};
    if (i == n - 1) a.initial = {{outof, tokens}};
  }
  return r;
}

void test_the_corpus_regions() {
  {  // multirate pair 2:3: q = (3, 2), peak 4
    Region r;
    Actor &a = r.add(1); a.writes = {10}; a.produce = {{10, {2}}};
    Actor &b = r.add(2); b.reads = {10}; b.consume = {{10, {3}}};
    SdfResult m = sdf(r);
    CHECK(m.status == BCIR_DF_OK);
    CHECK((by_actor(r, m.repetition) == std::map<int64_t, int64_t>{{1, 3}, {2, 2}}));
    CHECK(m.m.n_channels == 1 && m.channels[0].rid == 10 && m.channels[0].buffer == 4);
    CHECK(m.m.n_schedule == 5);
  }
  {  // CD to DAT: 147, 147, 98, 28, 32, 160
    Region r = chain({{1, 1}, {2, 3}, {2, 7}, {8, 7}, {5, 1}});
    SdfResult m = sdf(r);
    CHECK(m.status == BCIR_DF_OK);
    CHECK((m.repetition == std::vector<int64_t>{147, 147, 98, 28, 32, 160}));
    CHECK(m.m.n_schedule == 147 + 147 + 98 + 28 + 32 + 160);
  }
  {  // a cycle with one delay; without it, a deadlock
    Region r;
    Actor &a = r.add(1); a.reads = {21}; a.writes = {20}; a.consume = {{21, {1}}}; a.produce = {{20, {1}}};
    Actor &b = r.add(2); b.reads = {20}; b.writes = {21}; b.consume = {{20, {1}}}; b.produce = {{21, {1}}};
    CHECK(sdf(r).status == BCIR_DF_ERR_DEADLOCK);
    r.actors[1].initial = {{21, 1}};
    SdfResult m = sdf(r);
    CHECK(m.status == BCIR_DF_OK && m.channels[0].buffer == 1 && m.channels[1].buffer == 1);
  }
  {  // the cyclo-static downsampler: q = (2, 1, 1), firings (2, 2, 1)
    Region r;
    Actor &a = r.add(1); a.writes = {50}; a.produce = {{50, {1}}};
    Actor &d = r.add(2); d.reads = {50}; d.writes = {51}; d.consume = {{50, {1, 1}}}; d.produce = {{51, {1, 0}}};
    Actor &b = r.add(3); b.reads = {51}; b.consume = {{51, {1}}};
    SdfResult m = sdf(r);
    CHECK(m.status == BCIR_DF_OK);
    CHECK((m.repetition == std::vector<int64_t>{2, 1, 1}) && (m.firings == std::vector<int64_t>{2, 2, 1}));
    CHECK((m.phases == std::vector<int64_t>{1, 2, 1}));
  }
  {  // inconsistent triangle; an open stream; ports disagreeing on phases
    Region r;
    Actor &a = r.add(1); a.writes = {30, 32}; a.produce = {{30, {1}}, {32, {2}}};
    Actor &b = r.add(2); b.reads = {30}; b.writes = {31}; b.consume = {{30, {1}}}; b.produce = {{31, {1}}};
    Actor &c = r.add(3); c.reads = {31, 32}; c.consume = {{31, {1}}, {32, {1}}};
    CHECK(sdf(r).status == BCIR_DF_ERR_INCONSISTENT);
    Region open;
    Actor &o = open.add(1); o.writes = {40}; o.produce = {{40, {1}}};
    CHECK(sdf(open).status == BCIR_DF_ERR_OPEN_STREAM);
    Region unfed;  // consumed and never produced
    Actor &u = unfed.add(1); u.reads = {41}; u.consume = {{41, {1}}};
    CHECK(sdf(unfed).status == BCIR_DF_ERR_OPEN_STREAM);
    Region empty_open;  // an empty rate list is a `rate`, before the stream is found open
    Actor &eo = empty_open.add(1); eo.writes = {42}; eo.produce = {{42, {}}};
    CHECK(sdf(empty_open).status == BCIR_DF_ERR_RATE);
    Region split;
    Actor &s1 = split.add(1); s1.writes = {47}; s1.produce = {{47, {1}}};
    Actor &s2 = split.add(2); s2.reads = {47}; s2.writes = {48}; s2.consume = {{47, {1}}}; s2.produce = {{48, {1, 0}}};
    Actor &s3 = split.add(3); s3.reads = {48}; s3.consume = {{48, {1}}};
    CHECK(sdf(split).status == BCIR_DF_ERR_RATE);
  }
  {  // two-phase source, one-phase sink: q = (1, 2), the FIFO never above 1
    Region r;
    Actor &a = r.add(1); a.writes = {45}; a.produce = {{45, {1, 1}}};
    Actor &b = r.add(2); b.reads = {45}; b.consume = {{45, {1}}};
    SdfResult m = sdf(r);
    CHECK(m.status == BCIR_DF_OK && (m.repetition == std::vector<int64_t>{1, 2}) && m.channels[0].buffer == 1);
  }
  {  // timed: the pipeline with feedback is B's self 5; the rings 9 and 9 / 2
    Region r;
    Actor &a = r.add(1, 3); a.reads = {61}; a.writes = {60}; a.consume = {{61, {1}}}; a.produce = {{60, {1}}};
    Actor &b = r.add(2, 5); b.reads = {60}; b.writes = {61}; b.consume = {{60, {1}}}; b.produce = {{61, {1}}};
    b.initial = {{61, 2}};
    TimedResult t = timed(r);
    CHECK(t.status == BCIR_DF_OK && t.m.cycle_num == 5 && t.m.cycle_den == 1);
    Region one = ring({2, 4, 3}, 1), two = ring({2, 4, 3}, 2);
    TimedResult t1 = timed(one), t2 = timed(two);
    CHECK(t1.status == BCIR_DF_OK && t1.m.cycle_num == 9 && t1.m.cycle_den == 1);
    CHECK(t2.status == BCIR_DF_OK && t2.m.cycle_num == 9 && t2.m.cycle_den == 2);
    CHECK(t1.m.n_critical >= 2 && t1.critical[0].kind == t1.critical[t1.m.n_critical - 1].kind &&
          t1.critical[0].id == t1.critical[t1.m.n_critical - 1].id);
    // a ring with no token deadlocks before it is timed; a multirate region is not homogeneous
    Region none = ring({2, 4, 3}, 0);
    CHECK(timed(none).status == BCIR_DF_ERR_DEADLOCK);
    Region multi = chain({{2, 3}});
    CHECK(timed(multi).status == BCIR_DF_ERR_RATE);
    // no actor: nothing to time
    Region empty;
    CHECK(timed(empty).status == BCIR_DF_ERR_ZERO_TOKEN_CYCLE);
    CHECK(sdf(empty).status == BCIR_DF_OK);
  }
}

void test_every_refusal_of_this_file() {
  Region r = chain({{2, 3}});
  const bcir_df_actor *v = r.build();
  bcir_df_sdf none{};
  CHECK(bcir_df_sdf_model(v, 2, nullptr, nullptr) == BCIR_DF_ERR_INVALID);
  CHECK(bcir_df_sdf_model(nullptr, 2, nullptr, &none) == BCIR_DF_ERR_INVALID);
  CHECK(bcir_df_sdf_model(v, 2, nullptr, &none) == BCIR_DF_ERR_INVALID);  // no per-actor arrays
  CHECK(bcir_df_timed_model(v, 2, nullptr, nullptr) == BCIR_DF_ERR_INVALID);
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  SdfResult b = sdf(r, &broken);
  CHECK(b.status == BCIR_DF_ERR_INVALID);
  Region twice = chain({{1, 1}});
  twice.actors[1].id = 1;
  CHECK(sdf(twice).status == BCIR_DF_ERR_INVALID);
  // the oracle's `rate`s: an empty or negative rate list, a port twice, a FIFO not read or not written, two producers,
  // initial tokens on a FIFO not produced or below zero; a FIFO moving no token
  Region e = chain({{1, 1}}); e.actors[0].produce[0].second.clear();
  CHECK(sdf(e).status == BCIR_DF_ERR_RATE);
  Region neg = chain({{1, 1}}); neg.actors[1].consume[0].second = {-1};
  CHECK(sdf(neg).status == BCIR_DF_ERR_RATE);
  Region unread = chain({{1, 1}}); unread.actors[1].reads.clear();
  CHECK(sdf(unread).status == BCIR_DF_ERR_RATE);
  Region dup = chain({{1, 1}}); dup.actors[1].consume.push_back(dup.actors[1].consume[0]);
  CHECK(sdf(dup).status == BCIR_DF_ERR_RATE);
  Region tok = chain({{1, 1}}); tok.actors[1].initial = {{100, 1}};
  CHECK(sdf(tok).status == BCIR_DF_ERR_RATE);
  Region below = chain({{1, 1}}); below.actors[0].initial = {{100, -1}};
  CHECK(sdf(below).status == BCIR_DF_ERR_RATE);
  Region zero = chain({{0, 1}});
  CHECK(sdf(zero).status == BCIR_DF_ERR_RATE);
  Region noport; noport.add(1);
  CHECK(sdf(noport).status == BCIR_DF_ERR_RATE);
  // past 64 bits: a rate of 2^40, a balance whose ratios pass 2^62, a repetition vector past the budget
  Region big = chain({{int64_t{1} << 40, 1}});
  CHECK(sdf(big).status == BCIR_DF_ERR_RANGE);
  std::vector<std::pair<int64_t, int64_t>> steep(8, {(int64_t{1} << 39) - 1, 1});
  Region steep_r = chain(steep);
  CHECK(sdf(steep_r).status == BCIR_DF_ERR_RANGE);
  Region wide = chain({{1 << 11, 1}, {1 << 11, 1}});
  CHECK(sdf(wide).status == BCIR_DF_ERR_BUDGET);
  // a latency of 2^30; a timed graph past the node limit
  Region slow = ring({int64_t{1} << 30, 1}, 1);
  CHECK(timed(slow).status == BCIR_DF_ERR_RANGE);
  Region many = ring({1, 1}, BCIR_DF_TIMED_LIMIT);
  CHECK(timed(many).status == BCIR_DF_ERR_LIMIT);
  // a schedule or a cycle longer than its buffer: the count, and nothing else, written
  Region cd = chain({{1, 1}, {2, 3}});
  SdfResult shortm = sdf(cd, nullptr, 3);
  CHECK(shortm.status == BCIR_DF_ERR_CAPACITY && shortm.m.n_schedule == 3 + 3 + 2 && shortm.repetition[0] == -7);
  Region rg = ring({2, 4, 3}, 1);
  TimedResult shortt = timed(rg, nullptr, 1);
  CHECK(shortt.status == BCIR_DF_ERR_CAPACITY && shortt.m.n_critical > 1 && shortt.m.cycle_num == -7);
}

void test_every_answer_is_deterministic() {
  Region r = chain({{1, 1}, {2, 3}, {2, 7}, {8, 7}, {5, 1}});
  SdfResult a = sdf(r), b = sdf(r);
  CHECK(a.status == BCIR_DF_OK && a.schedule == b.schedule && a.repetition == b.repetition);
  Region t = ring({2, 4, 3, 7}, 3);
  TimedResult x = timed(t), y = timed(t);
  CHECK(x.status == BCIR_DF_OK && x.m.cycle_num == y.m.cycle_num && x.m.n_critical == y.m.n_critical);
}

template <class Run>
void each_allocation_refused(const char *what, Run run) {
  Counting probe;
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  CHECK(run(&al) == BCIR_DF_OK && probe.attempts > 0 && probe.live == 0);
  for (size_t k = 1; k <= probe.attempts; k++) {
    Counting c;
    c.fail_at = k;
    bcir_host_allocator fa{&c, count_alloc, count_realloc, count_free};
    bcir_df_status s = run(&fa);
    if (s != BCIR_DF_ERR_NOMEM || c.live != 0) {
      std::fprintf(stderr, "%s: allocation %zu of %zu refused: status %d, %zu live\n", what, k, probe.attempts, s,
                   c.live);
      failures++;
    }
  }
}

void test_every_allocation_failed_in_turn() {
  Region r = chain({{1, 1}, {2, 3}, {2, 7}});
  each_allocation_refused("sdf", [&](const bcir_host_allocator *al) {
    SdfResult m = sdf(r, al);
    if (m.status != BCIR_DF_OK && (m.repetition[0] != -7 || m.schedule[0] != -7)) failures++;
    return m.status;
  });
  Region t = ring({2, 4, 3}, 3);
  each_allocation_refused("timed", [&](const bcir_host_allocator *al) {
    TimedResult m = timed(t, al);
    if (m.status != BCIR_DF_OK && (m.m.cycle_num != -7 || m.critical[0].kind != -7)) failures++;
    return m.status;
  });
}

// --- the text driver -------------------------------------------------------------------------------------------------
//
//   case
//   actor ID LATENCY                       (each actor, in order; the lines below are the last actor's)
//   reads R1 ..
//   writes W1 ..
//   consume RID N R1 .. RN | produce RID N R1 .. RN
//   initial RID TOKENS
//   sdf | timed
//   end
//
// printed as test_cpp_dataflow.py prints the oracle's model: `sdf` then the phases, repetition and firings by actor,
// each channel, the schedule; `timed N/D` and the critical cycle's names; or `error NAME`.

int tool_fail(const char *why) { std::fprintf(stderr, "test_dataflow: %s\n", why); return 2; }

const char *status_word(bcir_df_status s) {
  switch (s) {
    case BCIR_DF_ERR_INVALID: return "invalid";
    case BCIR_DF_ERR_RATE: return "rate";
    case BCIR_DF_ERR_OPEN_STREAM: return "open-stream";
    case BCIR_DF_ERR_INCONSISTENT: return "inconsistent-rates";
    case BCIR_DF_ERR_DEADLOCK: return "deadlock";
    case BCIR_DF_ERR_BUDGET: return "iteration-budget";
    case BCIR_DF_ERR_ZERO_TOKEN_CYCLE: return "zero-token-cycle";
    case BCIR_DF_ERR_LIMIT: return "limit";
    case BCIR_DF_ERR_NOMEM: return "nomem";
    case BCIR_DF_ERR_RANGE: return "range";
    case BCIR_DF_ERR_CAPACITY: return "capacity";
    default: return "ok";
  }
}

void print_sdf(const Region &r, const SdfResult &m) {
  std::printf("sdf\n");
  const char *rows[3] = {"phases", "repetition", "firings"};
  const std::vector<int64_t> *vals[3] = {&m.phases, &m.repetition, &m.firings};
  for (int k = 0; k < 3; k++) {
    std::printf("%s", rows[k]);
    for (size_t i = 0; i < r.actors.size(); i++)
      std::printf(" %lld:%lld", (long long)r.actors[i].id, (long long)(*vals[k])[i]);
    std::printf("\n");
  }
  for (size_t k = 0; k < m.m.n_channels; k++) {
    const bcir_df_channel &c = m.channels[k];
    std::printf("channel %lld %lld %lld %lld %lld\n", (long long)c.rid, (long long)c.producer, (long long)c.consumer,
                (long long)c.initial, (long long)c.buffer);
  }
  std::printf("schedule");
  for (size_t k = 0; k < m.m.n_schedule; k++) std::printf(" %lld", (long long)m.schedule[k]);
  std::printf("\n");
}

void print_timed(const TimedResult &t) {
  std::printf("timed %lld/%lld", (long long)t.m.cycle_num, (long long)t.m.cycle_den);
  for (size_t k = 0; k < t.m.n_critical; k++) {
    const bcir_df_node &v = t.critical[k];
    if (v.kind == 0) std::printf(" a%lld", (long long)v.id);
    else std::printf(" r%lld.%lld", (long long)v.id, (long long)v.k);
  }
  std::printf("\n");
}

bool read_list(std::istringstream &ls, std::vector<int64_t> &out) {
  int64_t v = 0;
  while (ls >> v) out.push_back(v);
  return ls.eof();
}

int drive(const char *path) {
  std::ifstream in(path);
  if (!in) return tool_fail("cannot read the file");
  std::string line, query;
  Region r;
  bool open = false;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string kw;
    if (!(ls >> kw)) continue;
    if (kw == "case") { r = Region{}; query.clear(); open = true; continue; }
    if (!open) return tool_fail("text before a case");
    if (kw == "actor") {
      int64_t id = 0, latency = 0;
      if (!(ls >> id >> latency)) return tool_fail("a malformed actor");
      r.add(id, latency);
    } else if (kw == "sdf" || kw == "timed") {
      query = kw;
    } else if (kw == "end") {
      if (query == "sdf") {
        SdfResult m = sdf(r);
        if (m.status == BCIR_DF_OK) print_sdf(r, m);
        else std::printf("error %s\n", status_word(m.status));
      } else if (query == "timed") {
        TimedResult t = timed(r);
        if (t.status == BCIR_DF_OK) print_timed(t);
        else std::printf("error %s\n", status_word(t.status));
      } else {
        return tool_fail("a case with no query");
      }
      open = false;
    } else {
      if (r.actors.empty()) return tool_fail("a port before an actor");
      Actor &a = r.actors.back();
      if (kw == "reads" || kw == "writes") {
        if (!read_list(ls, kw == "reads" ? a.reads : a.writes)) return tool_fail("a malformed list");
      } else if (kw == "consume" || kw == "produce") {
        int64_t rid = 0;
        size_t n = 0;
        if (!(ls >> rid >> n)) return tool_fail("a malformed port");
        std::vector<int64_t> rates(n);
        for (auto &x : rates)
          if (!(ls >> x)) return tool_fail("a malformed port");
        (kw == "consume" ? a.consume : a.produce).push_back({rid, rates});
      } else if (kw == "initial") {
        bcir_df_initial t{};
        if (!(ls >> t.rid >> t.tokens)) return tool_fail("a malformed initial");
        a.initial.push_back(t);
      } else {
        return tool_fail("an unknown line");
      }
    }
  }
  return open ? tool_fail("an unterminated case") : 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2) return drive(argv[1]);
  if (argc != 1) { std::fprintf(stderr, "usage: test_dataflow [FILE]\n"); return 2; }
  test_the_corpus_regions();
  test_every_refusal_of_this_file();
  test_every_answer_is_deterministic();
  test_every_allocation_failed_in_turn();
  if (failures) { std::printf("test_dataflow: %d FAILED\n", failures); return 1; }
  std::printf("test_dataflow: OK\n");
  return 0;
}
