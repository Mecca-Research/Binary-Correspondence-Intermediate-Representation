/* Optional KERN_20 extension. See database/tools/intel_driver/phase3. */
#ifndef BCIR_INTEL_TILES_H
#define BCIR_INTEL_TILES_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Computes [m,k] times [k,n], optionally adding base BEFORE the later K
 * blocks. Finite FP32, no contraction except explicit FMA. B uses the
 * canonical KERN_20 packed strips (padded to a multiple of 16 columns).
 * Row-major X is [m,k] with pitch ldx, or [k,m] with pitch ldx when
 * transposed. Capacities count floats from each pointer. Output and base
 * are contiguous [m,n]. Arrays do not overlap except base may equal out.
 * A worker may own a row interval with a correspondingly offset X.
 * Tier 0 is scalar, 1 is AVX2, 2 and 3 are AVX-512. Unsupported shapes,
 * tiers and short arrays return -1 before any store. */
unsigned bcir_tile_tiers(void);
int bcir_tile_update(unsigned tier, unsigned transposed, size_t m, size_t k,
                     size_t n, size_t ldx, const float *x, size_t nx,
                     const float *packed, size_t nb, const float *base,
                     size_t nc, float *out, size_t no);
#ifdef __cplusplus
}
#endif
#endif
