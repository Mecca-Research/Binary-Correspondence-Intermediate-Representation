/*===- bcir_arch_ops.h - optimized model architecture kernels (C twin) ----===*
 *
 * The C11 twin of bcir/kbcir/arch_ops.py: caller-owned, zero-heap numeric
 * kernels for modern small/mid-scale LLM architecture, memory, quantization,
 * and optimizer primitives evaluated across the 600M-1.0B BCIR study:
 *   - SSMax query scaling (arXiv:2501.19399)
 *   - LAuReL-RW+LR learned augmented residual fwd/bwd (arXiv:2411.07501)
 *   - LinOSS-IM / LinOSS-IMEX forced harmonic oscillator SSM (arXiv:2410.03943)
 *   - MTA causal 2D score convolution & head mixing (arXiv:2504.00927)
 *   - AoE router-free low-rank expert self-selection (arXiv:2501.13074)
 *   - LM2 persistent gated memory bank cross-attention (arXiv:2502.06049)
 *   - HIGGS Hadamard incoherence + Gaussian MSE-optimal 4-bit quantization
 *     (arXiv:2411.17525) & fused SVDQuant rank-r residual matvec (arXiv:2411.05007)
 *   - NAMM Hann-STFT spectrogram KV eviction scorer (arXiv:2410.13166)
 *   - SGG online gradient-grouping MDA LR calibration (arXiv:2506.01049)
 *   - MTP exact lossless greedy speculative verification (arXiv:2404.19737)
 *   - Soup-of-Experts linear parameter bank instantiation (arXiv:2502.01804)
 *
 * Ownership contract: every pointer is borrowed for the duration of the call;
 * no heap allocation is performed and no ownership is transferred.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_ARCH_OPS_H
#define BCIR_ARCH_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BCIR_ARCH_OPS_ABI_VERSION UINT32_C(1)
#define BCIR_ARCH_SGG_MAX_CLUSTERS UINT32_C(8)

/* 16-level symmetric Gaussian MSE-optimal Lloyd-Max / Pages-Printems grid
 * for post-Hadamard standard normal weights (HIGGS-4, arXiv:2411.17525). */
extern const float bcir_arch_higgs4_grid[16];

/* 1. Scalable-Softmax (SSMax, arXiv:2501.19399 Eq. 2 & 11):
 * Scales query vector by s_param * ln(max(seq_pos_1based, 2)).
 * May operate in-place (q_out == q_in). Returns 0 on success, -1 on error. */
int bcir_arch_ssmax_scale_q(const float *q_in, size_t d, size_t seq_pos_1based,
                            float s_param, float *q_out);

/* 2. LAuReL-RW+LR (arXiv:2411.07501 Sec. 2.1-2.2):
 * y = alpha * fx + beta * x + B * (A * x), where A is (r x d) and B is (d x r).
 * Caller supplies tmp_r[r] (may be NULL when r == 0). */
int bcir_arch_laurel_fwd(const float *x, const float *fx,
                         const float *a_r_by_d, const float *b_d_by_r,
                         size_t d, size_t r, float alpha, float beta,
                         float *tmp_r, float *y_out);

/* Exact reverse-mode gradient for LAuReL-RW+LR.
 * Accumulates into da_acc[r*d], db_acc[d*r], *dalpha_acc, *dbeta_acc; writes
 * dx_out[d] and dfx_out[d]. Caller supplies tmp_r[r] and tmp_dr[r]. */
int bcir_arch_laurel_bwd(const float *x, const float *fx, const float *dy,
                         const float *a_r_by_d, const float *b_d_by_r,
                         size_t d, size_t r, float alpha, float beta,
                         float *tmp_r, float *tmp_dr,
                         float *dx_out, float *dfx_out,
                         float *da_acc, float *db_acc,
                         float *dalpha_acc, float *dbeta_acc);

/* 3. Oscillatory State-Space Models (LinOSS, arXiv:2410.03943):
 * Nonnegative diagonal A_k = ReLU(a_raw[k]) >= 0, dt > 0.
 * Implicit dissipative step (Prop. 3.1, spectral radius <= 1):
 *   S_k = 1 / (1 + dt^2 * A_k)
 *   z_n = S * (z_{n-1} - dt * A * y_{n-1} + dt * bu_t)
 *   y_n = y_{n-1} + dt * z_n */
int bcir_arch_linoss_im_step(const float *a_raw, const float *bu_t, float dt,
                             size_t m, float *z_state, float *y_state);

/* Implicit-Explicit symplectic step (Remark 1, |lambda| == 1):
 *   z_n = z_{n-1} + dt * (-A * y_{n-1} + bu_t)
 *   y_n = y_{n-1} + dt * z_n */
int bcir_arch_linoss_imex_step(const float *a_raw, const float *bu_t, float dt,
                               size_t m, float *z_state, float *y_state);

/* Sequence forward scan for LinOSS-IM over [seq_len x m] (initial state 0). */
int bcir_arch_linoss_im_scan(const float *a_raw, const float *bu_seq, float dt,
                             size_t seq_len, size_t m,
                             float *z_seq_out, float *y_seq_out);

/* Exact reverse-mode BPTT for bcir_arch_linoss_im_scan.
 * Accumulates da_raw_acc[m] and writes dbu_seq_out[seq_len * m].
 * Caller supplies dz_scratch[m] and dy_scratch[m]. */
int bcir_arch_linoss_im_bwd(const float *a_raw, const float *bu_seq,
                            const float *z_seq, const float *y_seq,
                            const float *dy_seq, float dt,
                            size_t seq_len, size_t m,
                            float *dz_scratch, float *dy_scratch,
                            float *da_raw_acc, float *dbu_seq_out);

/* 4. Multi-Token Attention (MTA, arXiv:2504.00927 Sec. 3.1-3.2):
 * Causal pre-softmax 2D convolution on scores_in[seq_q * seq_k].
 * Kernel layout: kernel_cq_ck[dq * ck + dk], dq in [0..cq-1] (causal past),
 * dk centered around ck/2 (zero-padded outside causal triangle k' <= q'). */
int bcir_arch_mta_score_conv_causal(const float *scores_in, size_t seq_q,
                                    size_t seq_k, const float *kernel_cq_ck,
                                    size_t cq, size_t ck, float *scores_out);

/* Non-overlapping head-group mixing over probs_in[n_heads * n_elem].
 * n_heads must be divisible by c_h. mix_w_groups has (n_heads/c_h) blocks
 * of (c_h x c_h) row-major mixing weights. */
int bcir_arch_mta_head_mix(const float *probs_in, size_t n_heads, size_t n_elem,
                           const float *mix_w_groups, size_t c_h,
                           float *probs_out);

/* 5. Autonomy-of-Experts (AoE, arXiv:2501.13074 Sec. 3.2):
 * Computes low-rank pre-activations c_e = x * W_down_e^T (stored into
 * cache_out[n_experts * d_low]), ranks experts by L2 norm ||c_e||_2 with
 * deterministic lower-index tie breaking, and outputs top_k expert indices
 * and softmax-normalized weights. all_norms_out[n_experts] may be NULL. */
int bcir_arch_aoe_select_topk(const float *x, const float *w_down_all,
                              size_t d_model, size_t n_experts, size_t d_low,
                              size_t top_k, float *cache_out,
                              uint32_t *topk_idx_out, float *topk_weight_out,
                              float *all_norms_out);

/* 6. Large Memory Model (LM2, arXiv:2502.06049 Sec. 2.1-2.2):
 * Single-token interaction with persistent memory bank mem_slots[n_slots * d]:
 * cross-attention retrieval, sigmoid output/input/forget gating, in-place
 * memory slot update, and gated residual e_next_out = e_attn + g_o * e_mem.
 * Gate vectors w_o_gate, w_i_gate, w_f_gate have length d (diagonal gates
 * for O(d) per-step cost). Caller supplies scores_scratch[n_slots]. */
int bcir_arch_lm2_step(const float *e_attn, float *mem_slots,
                       const float *w_o_gate, const float *w_i_gate,
                       const float *w_f_gate, size_t n_slots, size_t d,
                       float *scores_scratch, float *e_next_out);

/* 7. HIGGS-4 (arXiv:2411.17525) & SVDQuant (arXiv:2411.05007):
 * Normalized in-place Fast Walsh-Hadamard Transform (n must be power of 2). */
int bcir_arch_fwht_f32(float *v, size_t n);

/* Blockwise Hadamard-rotated Gaussian MSE-optimal 4-bit quantization.
 * cols must be a multiple of group_size (power of 2, >= 16).
 * packed_out: rows * (cols / 2) bytes (low nibble first, indices 0..15).
 * scales_out: rows * (cols / group_size) floats (RMS scale per block).
 * row_scratch: cols floats (caller-owned). */
int bcir_arch_higgs4_quantize(const float *w_rows, size_t rows, size_t cols,
                              size_t group_size, uint8_t *packed_out,
                              float *scales_out, float *row_scratch);

/* Matvec y = W_hat * x where x_rotated already has blockwise FWHT applied
 * (matching group_size). */
int bcir_arch_higgs4_matvec(const uint8_t *packed_w, const float *scales,
                            const float *x_rotated, size_t rows, size_t cols,
                            size_t group_size, float *y_out);

/* Fused SVDQuant + HIGGS-4 matvec:
 * y = R_hat_higgs4 * x_rotated + L1 * (L2 * x_raw),
 * where L1 is (rows x rank) and L2 is (rank x cols). Caller supplies tmp_r[rank]. */
int bcir_arch_svdquant_higgs4_matvec(const uint8_t *packed_res,
                                     const float *scales,
                                     const float *l1_rows_by_r,
                                     const float *l2_r_by_cols,
                                     const float *x_raw,
                                     const float *x_rotated,
                                     size_t rows, size_t cols, size_t rank,
                                     size_t group_size, float *tmp_r,
                                     float *y_out);

/* 8. Neural Attention Memory Model (NAMM, arXiv:2410.13166 Sec. 3.1-3.2):
 * Extracts Hann-windowed STFT magnitude features (n_freqs bins) + EMA decay
 * over attn_hist[n_keys * hist_len] and runs a 2-layer ReLU MLP (w1: hidden x
 * (n_freqs + 1), b1: hidden, w2: hidden, b2: scalar; +1 is normalized key pos)
 * to emit eviction score scores_out[n_keys] (< 0 => evict).
 * Caller supplies feat_scratch[n_freqs + 1] and hid_scratch[hidden]. */
int bcir_arch_namm_evict_scores(const float *attn_hist, size_t n_keys,
                                size_t hist_len, size_t n_freqs,
                                float ema_gamma,
                                const float *mlp_w1, const float *mlp_b1,
                                const float *mlp_w2, float mlp_b2,
                                size_t hidden,
                                float *feat_scratch, float *hid_scratch,
                                float *scores_out);

/* 9. Scaling with Gradient Grouping (SGG, arXiv:2506.01049 Alg. 1, Eq. 5-7):
 * Online 1D K-means clustering of momentum[n] into k_clusters (1..8),
 * computes cluster Median of Deviation to Average (MDA) against global_mda,
 * clamps ratio to [0.1, 10.0], and EMA-updates scales_ema[k_clusters].
 * Writes cluster_idx[n] and updated centroids[k_clusters]. */
int bcir_arch_sgg_group_scale(const float *momentum, size_t n,
                              size_t k_clusters, float global_mda, float beta3,
                              uint8_t *cluster_idx, float *centroids,
                              float *scales_ema);

/* 10. Multi-Token Prediction greedy verification (MTP, arXiv:2404.19737):
 * Compares draft_tokens[0..n_draft-1] against verify_argmax[0..n_draft]
 * (where verify_argmax[k] is the target model's greedy token at draft step k,
 * and verify_argmax[n_draft] is the bonus token when all drafts match).
 * Writes accepted tokens into accepted_out[n_draft + 1] and stores accepted
 * count (1..n_draft+1) in *n_accepted_out. Guarantees 0 divergence vs greedy. */
int bcir_arch_mtp_verify_greedy(const uint32_t *draft_tokens,
                                const uint32_t *verify_argmax,
                                size_t n_draft,
                                uint32_t *accepted_out,
                                size_t *n_accepted_out);

/* 11. Soup-of-Experts linear parameter bank blending (arXiv:2502.01804):
 * Computes theta_out[i] = shared_s[i] + sum_{b=0}^{n_banks-1} alphas[b] *
 * expert_banks[b][i]. shared_s may be NULL (treated as 0). */
int bcir_arch_soup_blend_f32(const float *shared_s,
                             const float *const *expert_banks,
                             const float *alphas, size_t n_banks,
                             size_t n_elems, float *theta_out);

#ifdef __cplusplus
}
#endif

#endif
