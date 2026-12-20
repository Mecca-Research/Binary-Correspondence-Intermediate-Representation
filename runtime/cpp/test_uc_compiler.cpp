/* Coverage for the compiler facade, independent of any training data. */
#include "bcir_uc_compiler.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
void check(bool ok) {
  if (!ok)
    std::abort();
}
struct Budget {
  size_t calls, fail, live;
};
void *take(void *p, size_t size) {
  auto &b = *static_cast<Budget *>(p);
  if (++b.calls == b.fail)
    return nullptr;
  void *ptr = std::malloc(size);
  if (ptr)
    b.live++;
  return ptr;
}
void release(void *p, void *ptr) {
  if (ptr)
    static_cast<Budget *>(p)->live--;
  std::free(ptr);
}
void *unused(void *, void *, size_t) {
  std::abort();
}
const uint32_t starts[] = {0, 3, 16, 63};
const uint32_t ends[] = {4, 8};
const uint8_t data[] = {'a', 'b', 'a', 'b', 'a', 'b', 'a', 'b'};
int execute(bool fit, bcir_host_allocator *a, uint32_t *out, size_t cap, size_t *n) {
  return fit ? bcir_uc_fit(data, 8, ends, 2, 280, 2, 10000, a, out, cap, n)
             : bcir_uc_pages(starts, 4, 64, 4, a, out, cap, n);
}
void exercise(bool fit) {
  Budget b{};
  bcir_host_allocator a{&b, take, unused, release};
  size_t n = 0, z = 0;
  uint32_t out[64] = {}, copy[64] = {};
  check(execute(fit, &a, out, 64, &n) == 0 && !b.live && b.calls);
  if (fit) {
    uint32_t want[] = {101, 102, 260, 260, 260, 261};
    check(n == 6 && std::memcmp(out, want, sizeof want) == 0);
  } else {
    check(n == 36 && out[0] == 0x80000004u && out[1] == 2 && out[2] == 2 && out[3] == 0x80000014u);
    for (unsigned i = 0; i < 64; i++) {
      uint32_t h = out[i >> 4], id = (h >> 31) ? out[(h & 0x7fffffffu) + (i & 15)] : h;
      check(id == static_cast<uint32_t>((i >= 3) + (i >= 16) + (i >= 63)));
    }
  }
  size_t calls = b.calls;
  for (size_t fail = 1; fail <= calls; fail++) {
    b = {0, fail, 0};
    check(execute(fit, &a, copy, 64, &z) == BCIR_UCB_NOMEM && !b.live && z == 0);
    for (auto x : copy)
      check(!x);
  }
  check(execute(fit, nullptr, copy, n - 1, &z) == BCIR_UCB_SPACE && z == n && !copy[0]);
  check(execute(fit, nullptr, copy, n, &z) == 0 && z == n && !std::memcmp(out, copy, n * 4));
}
} // namespace
int main() {
  exercise(false);
  exercise(true);
  size_t n = 0;
  uint32_t bad[] = {0, 0};
  check(bcir_uc_pages(bad, 2, 16, 4, nullptr, nullptr, 0, &n) == BCIR_UCB_INVALID);
  check(bcir_uc_pages(starts, 4, 64, 33, nullptr, nullptr, 0, &n) == BCIR_UCB_INVALID);
  check(bcir_uc_fit(data, 8, ends, 2, 270, 1, 1, nullptr, nullptr, 0, &n) == BCIR_UCB_LIMIT);
  check(bcir_uc_fit(data, 7, ends, 2, 270, 1, 20, nullptr, nullptr, 0, &n) == BCIR_UCB_INVALID);
  std::puts("test_uc_compiler: OK");
}
