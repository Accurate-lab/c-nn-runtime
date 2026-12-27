#include "nn/op_api.h"

#include <stdlib.h>
#include <string.h>
#if defined(NN_AVX2)
#include <omp.h>
#endif

typedef struct maxpool2d_ctx {
    nn_op_context_t base;
    int kernel;
    int stride;
    unsigned char* argmax; /* offset 0..3 inside each 2x2 window */
    size_t argmax_capacity;
    int last_batch, last_channels, last_h, last_w, last_oh, last_ow;
} maxpool2d_ctx_t;

NN_API int NN_CALL op_api_version(void) { return (int)NN_OP_API_VERSION; }

NN_API int NN_CALL nn_maxpool2d_init(void** out_ctx, const nn_op_init_desc_t* desc) {
    maxpool2d_ctx_t* ctx;
    if (!out_ctx || !desc) return NN_ERR_INVALID_ARGUMENT;
    *out_ctx = NULL;
    if (desc->nattrs < 1 || desc->attrs[0] != 2) return NN_ERR_UNSUPPORTED;
    if (desc->nattrs >= 2 && desc->attrs[1] != 2) return NN_ERR_UNSUPPORTED;
    ctx = (maxpool2d_ctx_t*)calloc(1, sizeof(*ctx));
    if (!ctx) return NN_ERR_OUT_OF_MEMORY;
    ctx->base.op_code = desc->op_code;
    ctx->kernel = 2;
    ctx->stride = 2;
    *out_ctx = ctx;
    return NN_OK;
}

NN_API int NN_CALL nn_maxpool2d_forward(void* opaque, const nn_tensor_t* in,
                                        nn_tensor_t* out, nn_graph_t* g) {
    maxpool2d_ctx_t* ctx = (maxpool2d_ctx_t*)opaque;
    int batch, channels, h, w, oh, ow, n, c, oy, ox;
    size_t out_size;
    if (!ctx || !in || !out || !in->data || !out->data || in->dtype != NN_FLOAT32 ||
        out->dtype != NN_FLOAT32 || in->ndim != 4 || out->ndim != 4) return NN_ERR_INVALID_ARGUMENT;
    batch = (int)in->shape[0]; channels = (int)in->shape[1];
    h = (int)in->shape[2]; w = (int)in->shape[3];
    if (batch <= 0 || channels <= 0 || h < 2 || w < 2) return NN_ERR_SHAPE;
    oh = h / 2;
    ow = w / 2;
    out_size = (size_t)batch * (size_t)channels * (size_t)oh * (size_t)ow;
    if (out->shape[0] != batch || out->shape[1] != channels || out->shape[2] != oh ||
        out->shape[3] != ow || out->size != out_size) return NN_ERR_SHAPE;
    if (ctx->argmax_capacity < out_size) {
        unsigned char* grown = (unsigned char*)realloc(ctx->argmax, out_size);
        if (!grown) return NN_ERR_OUT_OF_MEMORY;
        ctx->argmax = grown;
        ctx->argmax_capacity = out_size;
    }
    for (n = 0; n < batch; ++n) {
        for (c = 0; c < channels; ++c) {
            for (oy = 0; oy < oh; ++oy) {
                for (ox = 0; ox < ow; ++ox) {
                    size_t oi = (((size_t)n * channels + c) * oh + oy) * ow + ox;
                    size_t base = (((size_t)n * channels + c) * h + (size_t)oy * 2) * w + (size_t)ox * 2;
                    int best = 0;
                    float best_value = in->data[base];
                    int k;
                    for (k = 1; k < 4; ++k) {
                        size_t ii = base + (size_t)(k / 2) * w + (size_t)(k % 2);
                        if (in->data[ii] > best_value) {
                            best_value = in->data[ii];
                            best = k;
                        }
                    }
                    out->data[oi] = best_value;
                    ctx->argmax[oi] = (unsigned char)best;
                }
            }
        }
    }
    ctx->last_batch = batch; ctx->last_channels = channels;
    ctx->last_h = h; ctx->last_w = w; ctx->last_oh = oh; ctx->last_ow = ow;
    if (g && !nn_graph_is_frozen(g)) return nn_graph_push(g, ctx, in, out);
    return NN_OK;
}

NN_API int NN_CALL nn_maxpool2d_backward(void* opaque, const nn_tensor_t* grad_out,
                                         nn_tensor_t* grad_in, nn_graph_t* g) {
    maxpool2d_ctx_t* ctx = (maxpool2d_ctx_t*)opaque;
    int n, c, oy, ox;
    size_t out_size;
    (void)g;
    if (!ctx || !grad_out || !grad_out->data || !ctx->argmax || ctx->last_batch <= 0) return NN_ERR_STATE;
    out_size = (size_t)ctx->last_batch * ctx->last_channels * ctx->last_oh * ctx->last_ow;
    if (grad_out->ndim != 4 || grad_out->size != out_size ||
        grad_out->shape[0] != ctx->last_batch || grad_out->shape[1] != ctx->last_channels ||
        grad_out->shape[2] != ctx->last_oh || grad_out->shape[3] != ctx->last_ow) return NN_ERR_SHAPE;
    if (!grad_in) return NN_OK;
    if (!grad_in->data || grad_in->ndim != 4 || grad_in->shape[0] != ctx->last_batch ||
        grad_in->shape[1] != ctx->last_channels || grad_in->shape[2] != ctx->last_h ||
        grad_in->shape[3] != ctx->last_w ||
        grad_in->size != (size_t)ctx->last_batch * ctx->last_channels * ctx->last_h * ctx->last_w) return NN_ERR_SHAPE;
#if defined(NN_AVX2)
    /* 2x2 stride-2 windows are disjoint. Parallelize whole (n,c) planes:
       each thread zeroes and scatters only its own private plane. */
    {
        size_t planes = (size_t)ctx->last_batch * (size_t)ctx->last_channels;
        size_t plane;
        #pragma omp parallel
        {
            int tid = omp_get_thread_num(), threads = omp_get_num_threads();
            for (plane = (size_t)tid; plane < planes; plane += (size_t)threads) {
                float* gi = grad_in->data + plane * (size_t)ctx->last_h * ctx->last_w;
                const float* go = grad_out->data + plane * (size_t)ctx->last_oh * ctx->last_ow;
                const unsigned char* am = ctx->argmax + plane * (size_t)ctx->last_oh * ctx->last_ow;
                int yy, xx;
                memset(gi, 0, (size_t)ctx->last_h * ctx->last_w * sizeof(float));
                for (yy = 0; yy < ctx->last_oh; ++yy) {
                    for (xx = 0; xx < ctx->last_ow; ++xx) {
                        size_t oi = (size_t)yy * ctx->last_ow + xx;
                        unsigned char winner = am[oi];
                        size_t ii = ((size_t)yy * 2 + winner / 2) * ctx->last_w + (size_t)xx * 2 + winner % 2;
                        gi[ii] = go[oi];
                    }
                }
            }
        }
        return NN_OK;
    }
#else
    memset(grad_in->data, 0, grad_in->size * sizeof(float));
    for (n = 0; n < ctx->last_batch; ++n) {
        for (c = 0; c < ctx->last_channels; ++c) {
            for (oy = 0; oy < ctx->last_oh; ++oy) {
                for (ox = 0; ox < ctx->last_ow; ++ox) {
                    size_t oi = (((size_t)n * ctx->last_channels + c) * ctx->last_oh + oy) * ctx->last_ow + ox;
                    unsigned char winner = ctx->argmax[oi];
                    size_t ii = (((size_t)n * ctx->last_channels + c) * ctx->last_h + (size_t)oy * 2 + winner / 2) *
                                ctx->last_w + (size_t)ox * 2 + winner % 2;
                    grad_in->data[ii] += grad_out->data[oi];
                }
            }
        }
    }
#endif
    return NN_OK;
}

NN_API int NN_CALL nn_maxpool2d_get_params(void* opaque, nn_param_view_t** params, int* count) {
    if (!opaque || !params || !count) return NN_ERR_INVALID_ARGUMENT;
    *params = NULL;
    *count = 0;
    return NN_OK;
}

NN_API int NN_CALL nn_maxpool2d_release(void* opaque) {
    maxpool2d_ctx_t* ctx = (maxpool2d_ctx_t*)opaque;
    if (!ctx) return NN_OK;
    free(ctx->argmax);
    free(ctx);
    return NN_OK;
}
