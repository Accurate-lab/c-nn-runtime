#include "nn/op_api.h"
#include "nn/nn_conv_profile.h"

#include <math.h>
#include <omp.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#  define NN_RESTRICT __restrict
#else
#  define NN_RESTRICT restrict
#endif

#if defined(NN_AVX2)
#  include <immintrin.h>
#endif

#if defined(_WIN32)
#  include <windows.h>
static double profile_now_ms(void) {
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1000.0 / (double)frequency.QuadPart;
}
#else
#  include <time.h>
static double profile_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}
#endif

static int g_conv_profile_enabled = 0;
static double g_conv_profile_ms[4];
static unsigned long long g_conv_profile_calls;

void NN_CALL nn_conv2d_profile_enable(int enabled) { g_conv_profile_enabled = enabled ? 1 : 0; }
void NN_CALL nn_conv2d_profile_reset(void) {
    int i;
    for (i = 0; i < 4; ++i) g_conv_profile_ms[i] = 0.0;
    g_conv_profile_calls = 0;
}
void NN_CALL nn_conv2d_profile_read(double milliseconds[4], unsigned long long* calls) {
    int i;
    if (milliseconds) for (i = 0; i < 4; ++i) milliseconds[i] = g_conv_profile_ms[i];
    if (calls) *calls = g_conv_profile_calls;
}

#if defined(NN_AVX2)
static float horizontal_sum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

#define CONV_K 3
#define CONV_KK (CONV_K * CONV_K)
#define CONV_OC_BLOCK 8
#define CONV_S_BLOCK 8
#define CONV_DCOL_P_BLOCK 32

typedef struct conv2d_ctx {
    nn_op_context_t base;
    int in_channels;
    int out_channels;
    int kernel;
    float* weight;       /* [out_channels, in_channels, 3, 3] */
    float* bias;         /* [out_channels] */
    float* grad_weight;
    float* grad_bias;
    nn_param_view_t params[2];
    const float* last_x;
    int last_batch, last_h, last_w, last_oh, last_ow;
    /* col_cache[k * P + p] = im2col(X), P=N*OH*OW, K=Cin*3*3.
       dcol_cache has the same shape and is only needed during backward. */
    float* col_cache;
    size_t col_capacity;
    float* dcol_cache;
    size_t dcol_capacity;
    float* dyt_cache;       /* [P, out_channels] transposed dY workspace */
    size_t dyt_capacity;
    float* wt_cache;        /* [K, out_channels] packed weights workspace */
    size_t wt_capacity;
} conv2d_ctx_t;

static uint32_t next_random(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x ? x : 0x6D2B79F5u;
    return *state;
}

static int ensure_cache(float** buffer, size_t* capacity, size_t needed) {
    float* grown;
    if (*capacity >= needed) return NN_OK;
    grown = (float*)realloc(*buffer, needed * sizeof(float));
    if (!grown) return NN_ERR_OUT_OF_MEMORY;
    *buffer = grown;
    *capacity = needed;
    return NN_OK;
}

NN_API int NN_CALL op_api_version(void) { return (int)NN_OP_API_VERSION; }

NN_API int NN_CALL nn_conv2d_init(void** out_ctx, const nn_op_init_desc_t* desc) {
    conv2d_ctx_t* ctx;
    size_t w_count, b_count, i;
    int in_c, out_c;
    float fan_in, fan_out, limit;
    uint32_t rng;
    if (!out_ctx || !desc) return NN_ERR_INVALID_ARGUMENT;
    *out_ctx = NULL;
    if (desc->nattrs != 3) return NN_ERR_INVALID_ARGUMENT;
    in_c = desc->attrs[0];
    out_c = desc->attrs[1];
    if (in_c <= 0 || out_c <= 0 || desc->attrs[2] != CONV_K) return NN_ERR_UNSUPPORTED;
    ctx = (conv2d_ctx_t*)calloc(1, sizeof(*ctx));
    if (!ctx) return NN_ERR_OUT_OF_MEMORY;
    ctx->base.op_code = desc->op_code;
    ctx->in_channels = in_c;
    ctx->out_channels = out_c;
    ctx->kernel = CONV_K;
    w_count = (size_t)out_c * (size_t)in_c * CONV_KK;
    b_count = (size_t)out_c;
    ctx->weight = (float*)calloc(w_count, sizeof(float));
    ctx->bias = (float*)calloc(b_count, sizeof(float));
    ctx->grad_weight = (float*)calloc(w_count, sizeof(float));
    ctx->grad_bias = (float*)calloc(b_count, sizeof(float));
    if (!ctx->weight || !ctx->bias || !ctx->grad_weight || !ctx->grad_bias) {
        free(ctx->weight); free(ctx->bias); free(ctx->grad_weight); free(ctx->grad_bias); free(ctx);
        return NN_ERR_OUT_OF_MEMORY;
    }
    rng = desc->seed ? desc->seed : 1u;
    fan_in = (float)(in_c * CONV_KK);
    fan_out = (float)(out_c * CONV_KK);
    limit = sqrtf(6.0f / (fan_in + fan_out));
    for (i = 0; i < w_count; ++i) {
        float unit = (float)(next_random(&rng) >> 8) * (1.0f / 16777216.0f);
        ctx->weight[i] = (unit * 2.0f - 1.0f) * limit;
    }
    ctx->params[0].name = "weight";
    ctx->params[0].param = nn_tensor_make(ctx->weight, 4, out_c, in_c, CONV_K, CONV_K);
    ctx->params[0].grad = nn_tensor_make(ctx->grad_weight, 4, out_c, in_c, CONV_K, CONV_K);
    ctx->params[1].name = "bias";
    ctx->params[1].param = nn_tensor_make(ctx->bias, 1, out_c, 0, 0, 0);
    ctx->params[1].grad = nn_tensor_make(ctx->grad_bias, 1, out_c, 0, 0, 0);
    *out_ctx = ctx;
    return NN_OK;
}

/* im2col writes K rows, each row contiguous over all P output positions. */
static void im2col_transposed(const conv2d_ctx_t* ctx, int batch, int h, int w, int oh, int ow) {
    const int K = ctx->in_channels * CONV_KK;
    const int spatial = oh * ow;
    const size_t P = (size_t)batch * (size_t)spatial;
    const size_t HW = (size_t)h * (size_t)w;
    float* col = ctx->col_cache;
    const float* x = ctx->last_x;
    #pragma omp parallel
    {
        int tid = omp_get_thread_num(), threads = omp_get_num_threads();
        int n, ic, ky, kx, oy, ox;
        for (n = tid; n < batch; n += threads) {
          for (ic = 0; ic < ctx->in_channels; ++ic) {
            const float* input_plane = x + ((size_t)n * ctx->in_channels + ic) * HW;
            for (ky = 0; ky < CONV_K; ++ky) {
                for (kx = 0; kx < CONV_K; ++kx) {
                    int k = (ic * CONV_K + ky) * CONV_K + kx;
                    float* dst = col + (size_t)k * P + (size_t)n * spatial;
                    for (oy = 0; oy < oh; ++oy) {
                        const float* src = input_plane + (size_t)(oy + ky) * w + kx;
                        float* drow = dst + (size_t)oy * ow;
                        for (ox = 0; ox < ow; ++ox) drow[ox] = src[ox];
                    }
                }
            }
          }
        }
    }
    (void)K;
}

NN_API int NN_CALL nn_conv2d_forward(void* opaque, const nn_tensor_t* in,
                                     nn_tensor_t* out, nn_graph_t* g) {
    conv2d_ctx_t* ctx = (conv2d_ctx_t*)opaque;
    int batch, h, w, oh, ow;
    int K, spatial, jobs, oc_blocks, s_tiles;
    size_t P, needed;
    int rc;
    if (!ctx || !in || !out || !in->data || !out->data || in->dtype != NN_FLOAT32 ||
        out->dtype != NN_FLOAT32 || in->ndim != 4 || out->ndim != 4) return NN_ERR_INVALID_ARGUMENT;
    batch = (int)in->shape[0]; h = (int)in->shape[2]; w = (int)in->shape[3];
    if (batch <= 0 || in->shape[1] != ctx->in_channels) return NN_ERR_SHAPE;
    if (h < CONV_K || w < CONV_K) return NN_ERR_SHAPE;
    oh = h - CONV_K + 1; ow = w - CONV_K + 1;
    if (out->shape[0] != batch || out->shape[1] != ctx->out_channels ||
        out->shape[2] != oh || out->shape[3] != ow ||
        out->size != (size_t)batch * ctx->out_channels * oh * ow) return NN_ERR_SHAPE;
    K = ctx->in_channels * CONV_KK;
    spatial = oh * ow;
    P = (size_t)batch * (size_t)spatial;
    needed = (size_t)K * P;
    if (P != 0 && needed / P != (size_t)K) return NN_ERR_CAPACITY;
    rc = ensure_cache(&ctx->col_cache, &ctx->col_capacity, needed);
    if (rc != NN_OK) return rc;
    ctx->last_x = in->data;
    ctx->last_batch = batch; ctx->last_h = h; ctx->last_w = w; ctx->last_oh = oh; ctx->last_ow = ow;
    im2col_transposed(ctx, batch, h, w, oh, ow);

    /* Register-blocked GEMM: one 4x16 output tile is accumulated for a fixed
       sample. Each im2col element loaded is reused by four output channels. */
    oc_blocks = (ctx->out_channels + CONV_OC_BLOCK - 1) / CONV_OC_BLOCK;
    s_tiles = (spatial + CONV_S_BLOCK - 1) / CONV_S_BLOCK;
    jobs = batch * oc_blocks * s_tiles;
    #pragma omp parallel
    {
        int tid = omp_get_thread_num(), threads = omp_get_num_threads();
        int jb, k, s, b, bn, ob, st, oc0, ss, oc_count, s_count;
        for (jb = tid; jb < jobs; jb += threads) {
            float acc[CONV_OC_BLOCK * CONV_S_BLOCK];
            float col_tile[CONV_S_BLOCK];
            bn = jb / (oc_blocks * s_tiles);
            ob = (jb % (oc_blocks * s_tiles)) / s_tiles;
            st = jb % s_tiles;
            oc0 = ob * CONV_OC_BLOCK;
            ss = st * CONV_S_BLOCK;
            oc_count = ctx->out_channels - oc0;
            if (oc_count > CONV_OC_BLOCK) oc_count = CONV_OC_BLOCK;
            s_count = spatial - ss;
            if (s_count > CONV_S_BLOCK) s_count = CONV_S_BLOCK;
#if defined(NN_AVX2)
            if (oc_count == CONV_OC_BLOCK && s_count == CONV_S_BLOCK) {
                __m256 vacc[CONV_OC_BLOCK];
                for (b = 0; b < CONV_OC_BLOCK; ++b) vacc[b] = _mm256_set1_ps(ctx->bias[oc0 + b]);
                for (k = 0; k < K; ++k) {
                    const float* col = ctx->col_cache + (size_t)k * P + (size_t)bn * spatial + ss;
                    __m256 xv = _mm256_loadu_ps(col);
                    for (b = 0; b < CONV_OC_BLOCK; ++b) {
                        __m256 wv = _mm256_set1_ps(ctx->weight[(size_t)(oc0 + b) * K + k]);
                        vacc[b] = _mm256_fmadd_ps(wv, xv, vacc[b]);
                    }
                }
                for (b = 0; b < CONV_OC_BLOCK; ++b) {
                    float* orow = out->data + ((size_t)bn * ctx->out_channels + oc0 + b) * spatial + ss;
                    _mm256_storeu_ps(orow, vacc[b]);
                }
                continue;
            }
#endif
            for (b = 0; b < oc_count; ++b)
                for (s = 0; s < s_count; ++s) acc[b * CONV_S_BLOCK + s] = ctx->bias[oc0 + b];
            for (k = 0; k < K; ++k) {
                const float* NN_RESTRICT col = ctx->col_cache + (size_t)k * P + (size_t)bn * spatial + ss;
                for (s = 0; s < s_count; ++s) col_tile[s] = col[s];
                for (b = 0; b < oc_count; ++b) {
                    float weight_value = ctx->weight[(size_t)(oc0 + b) * K + k];
                    for (s = 0; s < s_count; ++s) acc[b * CONV_S_BLOCK + s] += weight_value * col_tile[s];
                }
            }
            for (b = 0; b < oc_count; ++b) {
                float* NN_RESTRICT orow = out->data + ((size_t)bn * ctx->out_channels + oc0 + b) * spatial + ss;
                for (s = 0; s < s_count; ++s) orow[s] = acc[b * CONV_S_BLOCK + s];
            }
        }
    }
    if (g && !nn_graph_is_frozen(g)) return nn_graph_push(g, ctx, in, out);
    return NN_OK;
}

NN_API int NN_CALL nn_conv2d_backward(void* opaque, const nn_tensor_t* grad_out,
                                      nn_tensor_t* grad_in, nn_graph_t* g) {
    conv2d_ctx_t* ctx = (conv2d_ctx_t*)opaque;
    int batch, h, w, oh, ow, oc, n, s;
    int K, spatial;
    size_t P, needed;
    int rc;
    double prof_t0 = 0.0, prof_t1 = 0.0;
    (void)g;
    if (!ctx || !grad_out || !grad_out->data || !ctx->last_x || !ctx->col_cache) return NN_ERR_STATE;
    batch = ctx->last_batch; h = ctx->last_h; w = ctx->last_w; oh = ctx->last_oh; ow = ctx->last_ow;
    if (grad_out->ndim != 4 || grad_out->shape[0] != batch || grad_out->shape[1] != ctx->out_channels ||
        grad_out->shape[2] != oh || grad_out->shape[3] != ow ||
        grad_out->size != (size_t)batch * ctx->out_channels * oh * ow) return NN_ERR_SHAPE;
    if (grad_in && (!grad_in->data || grad_in->ndim != 4 || grad_in->shape[0] != batch ||
        grad_in->shape[1] != ctx->in_channels || grad_in->shape[2] != h || grad_in->shape[3] != w ||
        grad_in->size != (size_t)batch * ctx->in_channels * h * w)) return NN_ERR_SHAPE;
    K = ctx->in_channels * CONV_KK;
    spatial = oh * ow;
    P = (size_t)batch * (size_t)spatial;
    needed = (size_t)K * P;
    if (g_conv_profile_enabled) { ++g_conv_profile_calls; prof_t0 = profile_now_ms(); }

    /* db[oc] += sum dy. */
    for (oc = 0; oc < ctx->out_channels; ++oc) {
        float sum = ctx->grad_bias[oc];
        for (n = 0; n < batch; ++n) {
            const float* dy = grad_out->data + ((size_t)n * ctx->out_channels + oc) * spatial;
            for (s = 0; s < spatial; ++s) sum += dy[s];
        }
        ctx->grad_bias[oc] = sum;
    }
    if (g_conv_profile_enabled) {
        prof_t1 = profile_now_ms();
        g_conv_profile_ms[0] += prof_t1 - prof_t0;
        prof_t0 = prof_t1;
    }
    /* dW[oc,k] += sum_{n,s} dy[n,oc,s] * col[k, n, s]. Different oc rows are
       independent; each row accumulates sequentially over n,k,s. */
    #pragma omp parallel
    {
        int tid = omp_get_thread_num(), threads = omp_get_num_threads();
        int occ, nn, kk, ss;
        for (occ = tid; occ < ctx->out_channels; occ += threads) {
        float* NN_RESTRICT dwrow = ctx->grad_weight + (size_t)occ * K;
        for (nn = 0; nn < batch; ++nn) {
            const float* NN_RESTRICT dy = grad_out->data + ((size_t)nn * ctx->out_channels + occ) * spatial;
            const size_t pn = (size_t)nn * spatial;
#if defined(NN_AVX2)
            /* Eight k rows share one dY vector load; each FMA drives one row. */
            for (kk = 0; kk + 8 <= K; kk += 8) {
                const float* NN_RESTRICT cp[8];
                __m256 acc[8];
                int r;
                for (r = 0; r < 8; ++r) {
                    cp[r] = ctx->col_cache + (size_t)(kk + r) * P + pn;
                    acc[r] = _mm256_setzero_ps();
                }
                for (ss = 0; ss + 8 <= spatial; ss += 8) {
                    __m256 dyv = _mm256_loadu_ps(dy + ss);
                    for (r = 0; r < 8; ++r) acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(cp[r] + ss), dyv, acc[r]);
                }
                for (r = 0; r < 8; ++r) {
                    float sum = horizontal_sum_avx2(acc[r]);
                    int st;
                    for (st = ss; st < spatial; ++st) sum += dy[st] * cp[r][st];
                    dwrow[kk + r] += sum;
                }
            }
            for (; kk < K; ++kk) {
                const float* NN_RESTRICT col = ctx->col_cache + (size_t)kk * P + pn;
                float sum = 0.0f;
                for (ss = 0; ss < spatial; ++ss) sum += dy[ss] * col[ss];
                dwrow[kk] += sum;
            }
#else
            for (kk = 0; kk < K; ++kk) {
                const float* NN_RESTRICT col = ctx->col_cache + (size_t)kk * P + pn;
                float sum = 0.0f;
                for (ss = 0; ss < spatial; ++ss) sum += dy[ss] * col[ss];
                dwrow[kk] += sum;
            }
#endif
        }
        }
    }
    if (g_conv_profile_enabled) {
        prof_t1 = profile_now_ms();
        g_conv_profile_ms[1] += prof_t1 - prof_t0;
        prof_t0 = prof_t1;
    }
    if (!grad_in) return NN_OK;
    rc = ensure_cache(&ctx->dcol_cache, &ctx->dcol_capacity, needed);
    if (rc != NN_OK) return rc;
    rc = ensure_cache(&ctx->dyt_cache, &ctx->dyt_capacity, P * (size_t)ctx->out_channels);
    if (rc != NN_OK) return rc;
    rc = ensure_cache(&ctx->wt_cache, &ctx->wt_capacity, (size_t)K * ctx->out_channels);
    if (rc != NN_OK) return rc;
    /* dCol[k,p] = dot(W_T[k,0..OC-1], dY_T[p,0..OC-1]).
       Repack both operands so the 64-channel dot product reads contiguous
       memory; every dCol element is written exactly once after accumulation. */
    #pragma omp parallel
    {
        int tid = omp_get_thread_num(), threads = omp_get_num_threads();
        const int OC = ctx->out_channels;
        size_t pp;
        int kk, occ, nn, ss;
        int p_jobs = (int)((P + CONV_DCOL_P_BLOCK - 1) / CONV_DCOL_P_BLOCK);
        int job, p0, pc, q, k;
        /* Transpose dY from [n,oc,s] to [p,oc], parallel over p rows. */
        for (pp = (size_t)tid; pp < P; pp += (size_t)threads) {
            nn = (int)(pp / (size_t)spatial);
            ss = (int)(pp % (size_t)spatial);
            float* NN_RESTRICT dst = ctx->dyt_cache + pp * (size_t)OC;
            for (occ = 0; occ < OC; ++occ) {
                dst[occ] = grad_out->data[((size_t)nn * OC + (size_t)occ) * (size_t)spatial + (size_t)ss];
            }
        }
        /* Pack W[oc,k] into W_T[k,oc], parallel over k rows. */
        for (kk = tid; kk < K; kk += threads) {
            float* NN_RESTRICT dst = ctx->wt_cache + (size_t)kk * (size_t)OC;
            for (occ = 0; occ < OC; ++occ) dst[occ] = ctx->weight[(size_t)occ * (size_t)K + (size_t)kk];
        }
        #pragma omp barrier
        /* Each job owns a disjoint block of output positions p for every k. */
        for (job = tid; job < p_jobs; job += threads) {
            p0 = job * CONV_DCOL_P_BLOCK;
            pc = (int)P - p0;
            if (pc > CONV_DCOL_P_BLOCK) pc = CONV_DCOL_P_BLOCK;
            for (k = 0; k < K; ++k) {
                const float* NN_RESTRICT wrow = ctx->wt_cache + (size_t)k * (size_t)OC;
                float* NN_RESTRICT outrow = ctx->dcol_cache + (size_t)k * P + (size_t)p0;
#if defined(NN_AVX2)
                if ((OC & 15) == 0) {
                    for (q = 0; q + 4 <= pc; q += 4) {
                        __m256 a0[4], a1[4];
                        int t;
                        for (t = 0; t < 4; ++t) { a0[t] = _mm256_setzero_ps(); a1[t] = _mm256_setzero_ps(); }
                        for (occ = 0; occ < OC; occ += 16) {
                            __m256 w0 = _mm256_loadu_ps(wrow + occ);
                            __m256 w1 = _mm256_loadu_ps(wrow + occ + 8);
                            for (t = 0; t < 4; ++t) {
                                const float* drow = ctx->dyt_cache + ((size_t)p0 + (size_t)q + (size_t)t) * (size_t)OC + occ;
                                a0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(drow), a0[t]);
                                a1[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(drow + 8), a1[t]);
                            }
                        }
                        for (t = 0; t < 4; ++t) outrow[q + t] = horizontal_sum_avx2(_mm256_add_ps(a0[t], a1[t]));
                    }
                } else {
                    q = 0;
                }
#else
                q = 0;
#endif
                for (; q < pc; ++q) {
                    const float* NN_RESTRICT drow = ctx->dyt_cache + ((size_t)p0 + (size_t)q) * (size_t)OC;
                    float sum = 0.0f;
                    for (occ = 0; occ < OC; ++occ) sum += wrow[occ] * drow[occ];
                    outrow[q] = sum;
                }
            }
        }
    }
    if (g_conv_profile_enabled) {
        prof_t1 = profile_now_ms();
        g_conv_profile_ms[2] += prof_t1 - prof_t0;
        prof_t0 = prof_t1;
    }
    memset(grad_in->data, 0, grad_in->size * sizeof(float));
    /* col2im scatter. Parallel only across batch samples: each thread has a
       private dX[n] slice, so overlapping patches within a sample cannot race. */
    #pragma omp parallel
    {
        int tid = omp_get_thread_num(), threads = omp_get_num_threads();
        int nn, icc, kyy, kxx, oyy, oxx;
        for (nn = tid; nn < batch; nn += threads) {
            float* NN_RESTRICT dxn = grad_in->data + (size_t)nn * ctx->in_channels * h * w;
            for (icc = 0; icc < ctx->in_channels; ++icc) {
                float* plane = dxn + (size_t)icc * h * w;
                for (kyy = 0; kyy < CONV_K; ++kyy) {
                    for (kxx = 0; kxx < CONV_K; ++kxx) {
                        int index = (icc * CONV_K + kyy) * CONV_K + kxx;
                        const float* NN_RESTRICT dc = ctx->dcol_cache + (size_t)index * P + (size_t)nn * spatial;
                        for (oyy = 0; oyy < oh; ++oyy) {
                            float* row = plane + (size_t)(oyy + kyy) * w + kxx;
                            const float* src = dc + (size_t)oyy * ow;
                            for (oxx = 0; oxx < ow; ++oxx) row[oxx] += src[oxx];
                        }
                    }
                }
            }
        }
    }
    if (g_conv_profile_enabled) {
        prof_t1 = profile_now_ms();
        g_conv_profile_ms[3] += prof_t1 - prof_t0;
    }
    return NN_OK;
}

NN_API int NN_CALL nn_conv2d_get_params(void* opaque, nn_param_view_t** params, int* count) {
    conv2d_ctx_t* ctx = (conv2d_ctx_t*)opaque;
    if (!ctx || !params || !count) return NN_ERR_INVALID_ARGUMENT;
    *params = ctx->params;
    *count = 2;
    return NN_OK;
}

NN_API int NN_CALL nn_conv2d_release(void* opaque) {
    conv2d_ctx_t* ctx = (conv2d_ctx_t*)opaque;
    if (!ctx) return NN_OK;
    free(ctx->weight); free(ctx->bias); free(ctx->grad_weight); free(ctx->grad_bias);
    free(ctx->col_cache); free(ctx->dcol_cache); free(ctx->dyt_cache); free(ctx->wt_cache); free(ctx);
    return NN_OK;
}
