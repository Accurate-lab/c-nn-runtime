#include "nn/op_api.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CONV_K 3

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
} conv2d_ctx_t;

static uint32_t next_random(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x ? x : 0x6D2B79F5u;
    return *state;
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
    w_count = (size_t)out_c * (size_t)in_c * CONV_K * CONV_K;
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
    fan_in = (float)(in_c * CONV_K * CONV_K);
    fan_out = (float)(out_c * CONV_K * CONV_K);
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

NN_API int NN_CALL nn_conv2d_forward(void* opaque, const nn_tensor_t* in,
                                     nn_tensor_t* out, nn_graph_t* g) {
    conv2d_ctx_t* ctx = (conv2d_ctx_t*)opaque;
    int n, oc, oy, ox, ic, ky, kx;
    int batch, h, w, oh, ow;
    if (!ctx || !in || !out || !in->data || !out->data || in->dtype != NN_FLOAT32 ||
        out->dtype != NN_FLOAT32 || in->ndim != 4 || out->ndim != 4) return NN_ERR_INVALID_ARGUMENT;
    batch = (int)in->shape[0];
    h = (int)in->shape[2];
    w = (int)in->shape[3];
    if (batch <= 0 || in->shape[1] != ctx->in_channels) return NN_ERR_SHAPE;
    if (h < CONV_K || w < CONV_K) return NN_ERR_SHAPE;
    oh = h - CONV_K + 1;
    ow = w - CONV_K + 1;
    if (out->shape[0] != batch || out->shape[1] != ctx->out_channels ||
        out->shape[2] != oh || out->shape[3] != ow ||
        out->size != (size_t)batch * (size_t)ctx->out_channels * (size_t)oh * (size_t)ow) {
        return NN_ERR_SHAPE;
    }
    for (n = 0; n < batch; ++n) {
        for (oc = 0; oc < ctx->out_channels; ++oc) {
            for (oy = 0; oy < oh; ++oy) {
                for (ox = 0; ox < ow; ++ox) {
                    float sum = ctx->bias[oc];
                    for (ic = 0; ic < ctx->in_channels; ++ic) {
                        for (ky = 0; ky < CONV_K; ++ky) {
                            for (kx = 0; kx < CONV_K; ++kx) {
                                size_t xi = (((size_t)n * ctx->in_channels + ic) * h + (oy + ky)) * w + (ox + kx);
                                size_t wi = (((size_t)oc * ctx->in_channels + ic) * CONV_K + ky) * CONV_K + kx;
                                sum += in->data[xi] * ctx->weight[wi];
                            }
                        }
                    }
                    out->data[(((size_t)n * ctx->out_channels + oc) * oh + oy) * ow + ox] = sum;
                }
            }
        }
    }
    ctx->last_x = in->data;
    ctx->last_batch = batch;
    ctx->last_h = h;
    ctx->last_w = w;
    ctx->last_oh = oh;
    ctx->last_ow = ow;
    if (g && !nn_graph_is_frozen(g)) return nn_graph_push(g, ctx, in, out);
    return NN_OK;
}

NN_API int NN_CALL nn_conv2d_backward(void* opaque, const nn_tensor_t* grad_out,
                                      nn_tensor_t* grad_in, nn_graph_t* g) {
    conv2d_ctx_t* ctx = (conv2d_ctx_t*)opaque;
    int n, oc, oy, ox, ic, ky, kx;
    int batch, h, w, oh, ow;
    (void)g;
    if (!ctx || !grad_out || !grad_out->data || !ctx->last_x) return NN_ERR_STATE;
    batch = ctx->last_batch; h = ctx->last_h; w = ctx->last_w; oh = ctx->last_oh; ow = ctx->last_ow;
    if (grad_out->ndim != 4 || grad_out->shape[0] != batch || grad_out->shape[1] != ctx->out_channels ||
        grad_out->shape[2] != oh || grad_out->shape[3] != ow ||
        grad_out->size != (size_t)batch * ctx->out_channels * oh * ow) return NN_ERR_SHAPE;
    if (grad_in) {
        if (!grad_in->data || grad_in->ndim != 4 || grad_in->shape[0] != batch ||
            grad_in->shape[1] != ctx->in_channels || grad_in->shape[2] != h ||
            grad_in->shape[3] != w || grad_in->size != (size_t)batch * ctx->in_channels * h * w) {
            return NN_ERR_SHAPE;
        }
        memset(grad_in->data, 0, grad_in->size * sizeof(float));
    }
    for (n = 0; n < batch; ++n) {
        for (oc = 0; oc < ctx->out_channels; ++oc) {
            for (oy = 0; oy < oh; ++oy) {
                for (ox = 0; ox < ow; ++ox) {
                    size_t oi = (((size_t)n * ctx->out_channels + oc) * oh + oy) * ow + ox;
                    float go = grad_out->data[oi];
                    ctx->grad_bias[oc] += go;
                    for (ic = 0; ic < ctx->in_channels; ++ic) {
                        for (ky = 0; ky < CONV_K; ++ky) {
                            for (kx = 0; kx < CONV_K; ++kx) {
                                size_t xi = (((size_t)n * ctx->in_channels + ic) * h + (oy + ky)) * w + (ox + kx);
                                size_t wi = (((size_t)oc * ctx->in_channels + ic) * CONV_K + ky) * CONV_K + kx;
                                ctx->grad_weight[wi] += go * ctx->last_x[xi];
                                if (grad_in && grad_in->data) grad_in->data[xi] += go * ctx->weight[wi];
                            }
                        }
                    }
                }
            }
        }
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
    free(ctx->weight); free(ctx->bias); free(ctx->grad_weight); free(ctx->grad_bias); free(ctx);
    return NN_OK;
}
