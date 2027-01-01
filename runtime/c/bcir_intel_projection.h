/* Optional one-KBLOCK FP32 projection. Public sources and limits are in
 * database/tools/intel_driver/phase2/README.md. */
#ifndef BCIR_INTEL_PROJECTION_H
#define BCIR_INTEL_PROJECTION_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Bit i admits tier i. 0 = scalar, 1 = AVX2 6x16, 2/3 = AVX-512 8/12x32.
 * A feature bit only authorizes testing. The caller selects a tier. */
unsigned bcir_projection_tiers(void);
/* X [m,k] and out [m,n] are row major. W is the KERN_20 single-block
 * packed B layout [ceil(n/16),k,16]. The last strip includes padding.
 * Distinct caller-owned arrays, capacities in floats, finite inputs and
 * the same FP environment on each worker. k in [1,448]. Returns -1 for
 * unsupported dimensions, capacities or tiers before writing output.
 * An application may partition independent row ranges across its pool. */
int bcir_project(unsigned tier, size_t m, size_t k, size_t n,
                 const float *x, size_t nx, const float *w, size_t nw,
                 float *out, size_t no);
#ifdef __cplusplus
}
#endif
#endif
