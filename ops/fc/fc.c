#include "nn/op_api.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(NN_AVX2)
#include <immintrin.h>
#include <omp.h>
#endif

typedef struct fc_ctx {
    nn_op_context_t base;
    int in_dim;
    int out_dim;
    float* weight;
    float* bias;
    float* grad_weight;
    float* grad_bias;
    nn_param_view_t params[2];
    const float* last_x;
    int last_batch;
} fc_ctx_t;

static uint32_t next_random(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x ? x : 0x6D2B79F5u;
    return *state;
}

NN_API int NN_CALL op_api_version(void) { return (int)NN_OP_API_VERSION; }

NN_API int NN_CALL nn_fc_init(void** out_ctx, const nn_op_init_desc_t* desc) {
    fc_ctx_t* ctx;
    size_t w_count, b_count, i;
    float limit;
    uint32_t rng;
    if (!out_ctx || !desc || desc->nattrs != 2) return NN_ERR_INVALID_ARGUMENT;
    *out_ctx = NULL;
    if (desc->attrs[0] <= 0 || desc->attrs[1] <= 0 || desc->attrs[0] > 100000 ||
        desc->attrs[1] > 100000) return NN_ERR_INVALID_ARGUMENT;
    ctx = (fc_ctx_t*)calloc(1, sizeof(*ctx));
    if (!ctx) return NN_ERR_OUT_OF_MEMORY;
    ctx->base.op_code = desc->op_code;
    ctx->in_dim = desc->attrs[0];
    ctx->out_dim = desc->attrs[1];
    w_count = (size_t)ctx->in_dim * (size_t)ctx->out_dim;
    b_count = (size_t)ctx->out_dim;
    ctx->weight = (float*)calloc(w_count, sizeof(float));
    ctx->bias = (float*)calloc(b_count, sizeof(float));
    ctx->grad_weight = (float*)calloc(w_count, sizeof(float));
    ctx->grad_bias = (float*)calloc(b_count, sizeof(float));
    if (!ctx->weight || !ctx->bias || !ctx->grad_weight || !ctx->grad_bias) {
        free(ctx->weight); free(ctx->bias); free(ctx->grad_weight); free(ctx->grad_bias); free(ctx);
        return NN_ERR_OUT_OF_MEMORY;
    }
    rng = desc->seed ? desc->seed : 1u;
    limit = sqrtf(6.0f / (float)(ctx->in_dim + ctx->out_dim));
    for (i = 0; i < w_count; ++i) {
        float unit = (float)(next_random(&rng) >> 8) * (1.0f / 16777216.0f);
        ctx->weight[i] = (unit * 2.0f - 1.0f) * limit;
    }
    ctx->params[0].name = "weight";
    ctx->params[0].param = nn_tensor_make(ctx->weight, 2, ctx->out_dim, ctx->in_dim, 0, 0);
    ctx->params[0].grad = nn_tensor_make(ctx->grad_weight, 2, ctx->out_dim, ctx->in_dim, 0, 0);
    ctx->params[1].name = "bias";
    ctx->params[1].param = nn_tensor_make(ctx->bias, 1, ctx->out_dim, 0, 0, 0);
    ctx->params[1].grad = nn_tensor_make(ctx->grad_bias, 1, ctx->out_dim, 0, 0, 0);
    *out_ctx = ctx;
    return NN_OK;
}

NN_API int NN_CALL nn_fc_forward(void* opaque, const nn_tensor_t* in,
                                 nn_tensor_t* out, nn_graph_t* g) {
    fc_ctx_t* ctx = (fc_ctx_t*)opaque;
    int n, j, i, batch;
    if (!ctx || !in || !out || !in->data || !out->data || in->dtype != NN_FLOAT32 ||
        out->dtype != NN_FLOAT32 || in->size == 0 || in->size % (size_t)ctx->in_dim != 0) {
        return NN_ERR_INVALID_ARGUMENT;
    }
    batch = (int)(in->size / (size_t)ctx->in_dim);
    if (out->size != (size_t)batch * (size_t)ctx->out_dim) return NN_ERR_SHAPE;
    ctx->last_x = in->data;
    ctx->last_batch = batch;
    for (n = 0; n < batch; ++n) {
        const float* x = in->data + (size_t)n * (size_t)ctx->in_dim;
        float* y = out->data + (size_t)n * (size_t)ctx->out_dim;
        for (j = 0; j < ctx->out_dim; ++j) {
            const float* row = ctx->weight + (size_t)j * (size_t)ctx->in_dim;
            float sum = ctx->bias[j];
            for (i = 0; i < ctx->in_dim; ++i) sum += x[i] * row[i];
            y[j] = sum;
        }
    }
    if (g && !nn_graph_is_frozen(g)) return nn_graph_push(g, ctx, in, out);
    return NN_OK;
}

NN_API int NN_CALL nn_fc_backward(void* opaque, const nn_tensor_t* grad_out,
                                  nn_tensor_t* grad_in, nn_graph_t* g) {
    fc_ctx_t* ctx = (fc_ctx_t*)opaque;
    int n, j, batch;
    (void)g;
    if (!ctx || !grad_out || !grad_out->data || !ctx->last_x || !ctx->last_batch) return NN_ERR_STATE;
    batch = ctx->last_batch;
    if (grad_out->size != (size_t)batch * (size_t)ctx->out_dim) return NN_ERR_SHAPE;
    if (grad_in && (!grad_in->data || grad_in->size != (size_t)batch * (size_t)ctx->in_dim)) {
        return NN_ERR_SHAPE;
    }
#if defined(NN_AVX2)
    /* Each i-block owns disjoint columns of grad_weight and grad_input. */
    for (j = 0; j < ctx->out_dim; ++j) {
        float gb = ctx->grad_bias[j];
        for (n = 0; n < batch; ++n) gb += grad_out->data[(size_t)n * ctx->out_dim + j];
        ctx->grad_bias[j] = gb;
    }
    {
        int vec_dim = ctx->in_dim & ~7;
        #pragma omp parallel
        {
            int tid = omp_get_thread_num(), threads = omp_get_num_threads();
            int i0, nn, jj;
            for (i0 = tid * 8; i0 < vec_dim; i0 += threads * 8) {
                if (grad_in && grad_in->data) {
                    for (nn = 0; nn < batch; ++nn) {
                        const float* dy = grad_out->data + (size_t)nn * ctx->out_dim;
                        float* dx = grad_in->data + (size_t)nn * ctx->in_dim;
                        __m256 dxv = _mm256_loadu_ps(dx + i0);
                        for (jj = 0; jj < ctx->out_dim; ++jj) {
                            __m256 gv = _mm256_set1_ps(dy[jj]);
                            const float* wrow = ctx->weight + (size_t)jj * ctx->in_dim + i0;
                            dxv = _mm256_fmadd_ps(gv, _mm256_loadu_ps(wrow), dxv);
                        }
                        _mm256_storeu_ps(dx + i0, dxv);
                    }
                }
                for (jj = 0; jj < ctx->out_dim; ++jj) {
                    __m256 dw = _mm256_loadu_ps(ctx->grad_weight + (size_t)jj * ctx->in_dim + i0);
                    for (nn = 0; nn < batch; ++nn) {
                        __m256 gv = _mm256_set1_ps(grad_out->data[(size_t)nn * ctx->out_dim + jj]);
                        const float* xv = ctx->last_x + (size_t)nn * ctx->in_dim + i0;
                        dw = _mm256_fmadd_ps(gv, _mm256_loadu_ps(xv), dw);
                    }
                    _mm256_storeu_ps(ctx->grad_weight + (size_t)jj * ctx->in_dim + i0, dw);
                }
            }
            if (tid == 0) {
                for (i0 = vec_dim; i0 < ctx->in_dim; ++i0) {
                    for (nn = 0; nn < batch; ++nn) {
                        const float* dy = grad_out->data + (size_t)nn * ctx->out_dim;
                        float* dx = (grad_in && grad_in->data) ? grad_in->data + (size_t)nn * ctx->in_dim : NULL;
                        for (jj = 0; jj < ctx->out_dim; ++jj) {
                            float gval = dy[jj];
                            ctx->grad_weight[(size_t)jj * ctx->in_dim + i0] += gval * ctx->last_x[(size_t)nn * ctx->in_dim + i0];
                            if (dx) dx[i0] += gval * ctx->weight[(size_t)jj * ctx->in_dim + i0];
                        }
                    }
                }
            }
        }
    }
#else
    int i;
    for (n = 0; n < batch; ++n) {
        const float* x = ctx->last_x + (size_t)n * (size_t)ctx->in_dim;
        const float* dy = grad_out->data + (size_t)n * (size_t)ctx->out_dim;
        float* dx = grad_in && grad_in->data ? grad_in->data + (size_t)n * (size_t)ctx->in_dim : NULL;
        for (j = 0; j < ctx->out_dim; ++j) {
            const float* row = ctx->weight + (size_t)j * (size_t)ctx->in_dim;
            float* drow = ctx->grad_weight + (size_t)j * (size_t)ctx->in_dim;
            float gval = dy[j];
            ctx->grad_bias[j] += gval;
            for (i = 0; i < ctx->in_dim; ++i) drow[i] += gval * x[i];
            if (dx) {
                for (i = 0; i < ctx->in_dim; ++i) dx[i] += gval * row[i];
            }
        }
    }
#endif
    return NN_OK;
}

NN_API int NN_CALL nn_fc_get_params(void* opaque, nn_param_view_t** params, int* count) {
    fc_ctx_t* ctx = (fc_ctx_t*)opaque;
    if (!ctx || !params || !count) return NN_ERR_INVALID_ARGUMENT;
    *params = ctx->params;
    *count = 2;
    return NN_OK;
}

NN_API int NN_CALL nn_fc_release(void* opaque) {
    fc_ctx_t* ctx = (fc_ctx_t*)opaque;
    if (!ctx) return NN_OK;
    free(ctx->weight); free(ctx->bias); free(ctx->grad_weight); free(ctx->grad_bias); free(ctx);
    return NN_OK;
}
