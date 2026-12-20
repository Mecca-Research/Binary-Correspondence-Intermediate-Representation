/* Differential expansion of arbitrary range plans, with a deterministic replay. */
#include "bcir_uc_compiler.h"
#include <cstdio>
#include <cstdlib>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t n) {
  if (!n || n > 512)
    return 0;
  uint32_t starts[256] = {0}, out[272], rules[48];
  size_t count = 1, used = 0;
  for (size_t i = 1; i < 256; i++)
    if (data[i % n] & 1u)
      starts[count++] = static_cast<uint32_t>(i);
  unsigned bits = 4 + data[0] % 5;
  if (bcir_uc_pages(starts, count, 256, bits, nullptr, out, 272, &used))
    std::abort();
  uint32_t row = 0;
  for (uint32_t i = 0; i < 256; i++) {
    if (row + 1 < count && starts[row + 1] == i)
      row++;
    uint32_t h = out[i >> bits], index = (h & 0x7fffffffu) + (i & ((1u << bits) - 1));
    if ((h >> 31) ? (index >= used || out[index] != row) : h != row)
      std::abort();
  }
  uint32_t end = static_cast<uint32_t>(n);
  if (bcir_uc_fit(data, n, &end, 1, 276, 2, 100000, nullptr, rules, 48, &used))
    std::abort();
  if (used > 48 || used % 3)
    std::abort();
  for (size_t j = 0; j < used; j += 3) {
    uint32_t t = rules[j + 2];
    if (t != 260 + j / 3 || rules[j] >= t || rules[j + 1] >= t || rules[j] < 4 || rules[j + 1] < 4)
      std::abort();
  }
  return 0;
}
#ifndef BCIR_LIBFUZZER
int main() {
  uint8_t data[128] = {0};
  for (size_t n = 1; n <= sizeof data; n++) {
    data[n - 1] = static_cast<uint8_t>((n * n + 71 * n + 19) % 53);
    LLVMFuzzerTestOneInput(data, n);
  }
  std::puts("fuzz_uc_compiler: 128 cases");
}
#endif
