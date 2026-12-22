// Host-side lowering and deterministic byte-BPE fitting over PORT-9's
// injected resource. Release pair-count storage after each round.
#include "bcir_uc_compiler.h"
#include "bcir_solver.hpp"
#include <string>
#include <unordered_map>

namespace {
using Words = std::pmr::vector<uint32_t>;
using Result = bcir::expected<Words, int>;

template <class Compile>
int run(Compile compile, const bcir_host_allocator *allocator, uint32_t *out, size_t cap,
        size_t *written) {
  if (!written || (cap && !out) || (allocator && !bcir_host_allocator_valid(allocator)))
    return BCIR_UCB_INVALID;
  *written = 0;
  try {
    bcir::solver::host_resource resource(allocator);
    Result answer = compile(&resource);
    if (!answer)
      return answer.error();
    *written = answer->size();
    if (cap < *written)
      return BCIR_UCB_SPACE;
    if (*written)
      std::copy(answer->begin(), answer->end(), out);
    return BCIR_UCB_OK;
  } catch (...) {
    return BCIR_UCB_NOMEM;
  }
}
uint32_t pair_key(uint32_t left, uint32_t right) {
  return (left << 16) | right;
}

using Spellings = std::pmr::vector<std::pmr::string>;
// Compare byte strings without materializing two concatenations on each tie.
bool precedes(uint32_t x, uint32_t y, const Spellings &bytes) {
  const auto &a = bytes[x >> 16], &b = bytes[x & 65535], &c = bytes[y >> 16], &d = bytes[y & 65535];
  const size_t m = a.size() + b.size(), n = c.size() + d.size();
  for (size_t i = 0; i < std::min(m, n); i++) {
    unsigned char l = i < a.size() ? a[i] : b[i - a.size()];
    unsigned char r = i < c.size() ? c[i] : d[i - c.size()];
    if (l != r)
      return l < r;
  }
  return m != n ? m < n : x < y;
}
} // namespace

extern "C" int bcir_uc_pages(const uint32_t *starts, size_t count, uint32_t limit, unsigned shift,
                             const bcir_host_allocator *allocator, uint32_t *out, size_t cap,
                             size_t *written) {
  return run(
      [&](std::pmr::memory_resource *mem) -> Result {
        if (!starts || !count || count > limit || limit > 0x110000 || starts[0] || shift < 4 ||
            shift > 12 || (limit & ((1u << shift) - 1)))
          return bcir::unexpected<int>(BCIR_UCB_INVALID);
        for (size_t i = 1; i < count; i++)
          if (starts[i] <= starts[i - 1] || starts[i] >= limit)
            return bcir::unexpected<int>(BCIR_UCB_INVALID);
        uint32_t pages = limit >> shift, width = 1u << shift, row = 0;
        Words compiled(pages, 0, mem);
        for (uint32_t i = 0; i < pages; i++) {
          uint32_t start = i * width;
          if (row + 1 < count && starts[row + 1] == start)
            row++;
          if (row + 1 == count || starts[row + 1] >= start + width)
            compiled[i] = row;
          else {
            compiled[i] = 0x80000000u | static_cast<uint32_t>(compiled.size());
            for (uint32_t p = start; p < start + width; p++) {
              if (row + 1 < count && starts[row + 1] == p)
                row++;
              compiled.push_back(row);
            }
          }
        }
        return compiled;
      },
      allocator, out, cap, written);
}

extern "C" int bcir_uc_fit(const uint8_t *data, size_t bytes, const uint32_t *ends,
                           size_t documents, unsigned vocab, unsigned minimum, uint64_t work,
                           const bcir_host_allocator *allocator, uint32_t *out, size_t cap,
                           size_t *written) {
  return run(
      [&](std::pmr::memory_resource *mem) -> Result {
        if (!data || !ends || !documents || documents > bytes || bytes > 16777216 ||
            ends[documents - 1] != bytes || vocab < 260 || vocab > 65535 || !minimum)
          return bcir::unexpected<int>(BCIR_UCB_INVALID);
        Words ids(mem), rules(mem);
        ids.reserve(bytes + documents);
        size_t start = 0;
        for (size_t i = 0; i < documents; i++) {
          if (ends[i] <= start || ends[i] > bytes)
            return bcir::unexpected<int>(BCIR_UCB_INVALID);
          while (start < ends[i])
            ids.push_back(4u + data[start++]);
          ids.push_back(0); // internal document separator, never a candidate
        }
        Spellings spelling(mem);
        spelling.resize(260);
        for (unsigned i = 0; i < 256; i++)
          spelling[i + 4].push_back(static_cast<char>(i));
        while (spelling.size() < vocab) {
          if (ids.size() > work)
            return bcir::unexpected<int>(BCIR_UCB_LIMIT);
          work -= ids.size();
          std::pmr::unordered_map<uint32_t, uint32_t> counts(mem);
          for (size_t i = 1; i < ids.size(); i++)
            if (ids[i - 1] && ids[i])
              counts[pair_key(ids[i - 1], ids[i])]++;
          uint32_t freq = 0, best = 0;
          for (const auto &[pair, n] : counts) {
            if (n < minimum)
              continue;
            // Charge all eligible spellings so a budget has identical semantics
            // across standard libraries with different hash traversal orders.
            size_t cost = spelling[pair >> 16].size() + spelling[pair & 65535].size();
            if (cost > work)
              return bcir::unexpected<int>(BCIR_UCB_LIMIT);
            work -= cost;
            if (n < freq || (n == freq && !precedes(pair, best, spelling)))
              continue;
            best = pair;
            freq = n;
          }
          if (!freq)
            break;
          uint32_t token = static_cast<uint32_t>(spelling.size()), l = best >> 16, r = best & 65535;
          rules.insert(rules.end(), {l, r, token});
          if (spelling[l].size() + spelling[r].size() > work)
            return bcir::unexpected<int>(BCIR_UCB_LIMIT);
          spelling.emplace_back();
          spelling.back().append(spelling[l]).append(spelling[r]);
          work -= spelling.back().size();
          size_t k = 0;
          for (size_t i = 0; i < ids.size(); i++) {
            if (ids[i] == l && i + 1 < ids.size() && ids[i + 1] == r) {
              ids[k++] = token;
              i++;
            } else
              ids[k++] = ids[i];
          }
          ids.resize(k);
        }
        return rules;
      },
      allocator, out, cap, written);
}
