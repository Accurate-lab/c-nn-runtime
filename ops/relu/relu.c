#include "nn/op_api.h"

#include <stdlib.h>
#if defined(NN_AVX2)
#include <immintrin.h>
#endif

typedef struct relu_ctx {
    nn_op_context_t base;
    const float* last_x;
    size_t last_size;
} relu_ctx_t;

NN_API int NN_CALL op_api_version(void) { return (int)NN_OP_API_VERSION; }

NN_API int NN_CALL nn_relu_init(void** out_ctx, const nn_op_init_desc_t* desc) {
    relu_ctx_t* ctx;
    if (!out_ctx || !desc) return NN_ERR_INVALID_ARGUMENT;
    *out_ctx = NULL;
    ctx = (relu_ctx_t*)calloc(1, sizeof(*ctx));
    if (!ctx) return NN_ERR_OUT_OF_MEMORY;
    ctx->base.op_code = desc->op_code;
    *out_ctx = ctx;
    return NN_OK;
}

NN_API int NN_CALL nn_relu_forward(void* opaque, const nn_tensor_t* in,
                                   nn_tensor_t* out, nn_graph_t* g) {
    relu_ctx_t* ctx = (relu_ctx_t*)opaque;
    size_t i;
    if (!ctx || !in || !out || !in->data || !out->data || in->dtype != NN_FLOAT32 ||
        out->dtype != NN_FLOAT32 || in->size != out->size) return NN_ERR_INVALID_ARGUMENT;
    ctx->last_x = in->data;
    ctx->last_size = in->size;
#if defined(NN_AVX2)
    {
        const __m256 zero = _mm256_setzero_ps();
        for (i = 0; i + 8 <= in->size; i += 8) {
            __m256 x = _mm256_loadu_ps(in->data + i);
            __m256 y = _mm256_and_ps(x, _mm256_cmp_ps(x, zero, _CMP_GT_OQ));
            _mm256_storeu_ps(out->data + i, y);
        }
    }
#else
    i = 0;
#endif
    for (; i < in->size; ++i) out->data[i] = in->data[i] > 0.0f ? in->data[i] : 0.0f;
    if (g && !nn_graph_is_frozen(g)) return nn_graph_push(g, ctx, in, out);
    return NN_OK;
}

NN_API int NN_CALL nn_relu_backward(void* opaque, const nn_tensor_t* grad_out,
                                    nn_tensor_t* grad_in, nn_graph_t* g) {
    relu_ctx_t* ctx = (relu_ctx_t*)opaque;
    size_t i;
    (void)g;
    if (!ctx || !grad_out || !grad_out->data || !ctx->last_x || grad_out->size != ctx->last_size) {
        return NN_ERR_STATE;
    }
    if (!grad_in) return NN_OK;
    if (!grad_in->data || grad_in->size != ctx->last_size) return NN_ERR_SHAPE;
#if defined(NN_AVX2)
    {
        const __m256 zero = _mm256_setzero_ps();
        for (i = 0; i + 8 <= ctx->last_size; i += 8) {
            __m256 x = _mm256_loadu_ps(ctx->last_x + i);
            __m256 gv = _mm256_loadu_ps(grad_out->data + i);
            _mm256_storeu_ps(grad_in->data + i, _mm256_and_ps(gv, _mm256_cmp_ps(x, zero, _CMP_GT_OQ)));
        }
    }
#else
    i = 0;
#endif
    for (; i < ctx->last_size; ++i) grad_in->data[i] = ctx->last_x[i] > 0.0f ? grad_out->data[i] : 0.0f;
    return NN_OK;
}

NN_API int NN_CALL nn_relu_get_params(void* opaque, nn_param_view_t** params, int* count) {
    if (!opaque || !params || !count) return NN_ERR_INVALID_ARGUMENT;
    *params = NULL;
    *count = 0;
    return NN_OK;
}

NN_API int NN_CALL nn_relu_release(void* opaque) {
    free(opaque);
    return NN_OK;
}
