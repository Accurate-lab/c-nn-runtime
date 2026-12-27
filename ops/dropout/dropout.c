#include "nn/op_api.h"

#include <stdlib.h>
#include <string.h>
#if defined(NN_AVX2)
#include <immintrin.h>
#endif

/* Fixed baseline recipe: inverted dropout with p=0.5. */
typedef struct dropout_ctx {
    nn_op_context_t base;
    uint32_t rng_state;
    unsigned char* mask;
    size_t mask_capacity;
    size_t last_size;
    int last_training;
} dropout_ctx_t;

static uint32_t next_random(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x ? x : 0x6D2B79F5u;
    return *state;
}

NN_API int NN_CALL op_api_version(void) { return (int)NN_OP_API_VERSION; }

NN_API int NN_CALL nn_dropout_init(void** out_ctx, const nn_op_init_desc_t* desc) {
    dropout_ctx_t* ctx;
    if (!out_ctx || !desc) return NN_ERR_INVALID_ARGUMENT;
    *out_ctx = NULL;
    ctx = (dropout_ctx_t*)calloc(1, sizeof(*ctx));
    if (!ctx) return NN_ERR_OUT_OF_MEMORY;
    ctx->base.op_code = desc->op_code;
    ctx->rng_state = desc->seed ? desc->seed : 0x1234567u;
    *out_ctx = ctx;
    return NN_OK;
}

NN_API int NN_CALL nn_dropout_forward(void* opaque, const nn_tensor_t* in,
                                      nn_tensor_t* out, nn_graph_t* g) {
    dropout_ctx_t* ctx = (dropout_ctx_t*)opaque;
    size_t i;
    int training;
    if (!ctx || !in || !out || !in->data || !out->data || in->dtype != NN_FLOAT32 ||
        out->dtype != NN_FLOAT32 || in->size == 0 || in->size != out->size) return NN_ERR_INVALID_ARGUMENT;
    training = g ? nn_graph_is_training(g) : 0;
    if (training) {
        if (ctx->mask_capacity < in->size) {
            unsigned char* grown = (unsigned char*)realloc(ctx->mask, in->size);
            if (!grown) return NN_ERR_OUT_OF_MEMORY;
            ctx->mask = grown;
            ctx->mask_capacity = in->size;
        }
        for (i = 0; i < in->size; ++i) {
            unsigned char keep = (unsigned char)(next_random(&ctx->rng_state) & 1u);
            ctx->mask[i] = keep;
            out->data[i] = keep ? in->data[i] * 2.0f : 0.0f; /* inverted dropout: 1/(1-p)=2 */
        }
    } else {
        memcpy(out->data, in->data, in->size * sizeof(float));
    }
    ctx->last_size = in->size;
    ctx->last_training = training;
    if (g && !nn_graph_is_frozen(g)) return nn_graph_push(g, ctx, in, out);
    return NN_OK;
}

NN_API int NN_CALL nn_dropout_backward(void* opaque, const nn_tensor_t* grad_out,
                                       nn_tensor_t* grad_in, nn_graph_t* g) {
    dropout_ctx_t* ctx = (dropout_ctx_t*)opaque;
    size_t i;
    (void)g;
    if (!ctx || !grad_out || !grad_out->data || grad_out->size != ctx->last_size ||
        ctx->last_size == 0) return NN_ERR_STATE;
    if (!grad_in) return NN_OK;
    if (!grad_in->data || grad_in->size != ctx->last_size) return NN_ERR_SHAPE;
    if (ctx->last_training) {
        if (!ctx->mask) return NN_ERR_STATE;
#if defined(NN_AVX2)
        {
            const __m256 zero = _mm256_setzero_ps();
            const __m256 two = _mm256_set1_ps(2.0f);
            for (i = 0; i + 8 <= ctx->last_size; i += 8) {
                __m128i bytes = _mm_loadl_epi64((const __m128i*)(ctx->mask + i));
                __m256 mf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                __m256 keep = _mm256_cmp_ps(mf, zero, _CMP_GT_OQ);
                __m256 gv = _mm256_mul_ps(_mm256_loadu_ps(grad_out->data + i), two);
                _mm256_storeu_ps(grad_in->data + i, _mm256_and_ps(gv, keep));
            }
        }
#else
        i = 0;
#endif
        for (; i < ctx->last_size; ++i) grad_in->data[i] = ctx->mask[i] ? grad_out->data[i] * 2.0f : 0.0f;
    } else {
        memcpy(grad_in->data, grad_out->data, ctx->last_size * sizeof(float));
    }
    return NN_OK;
}

NN_API int NN_CALL nn_dropout_get_params(void* opaque, nn_param_view_t** params, int* count) {
    if (!opaque || !params || !count) return NN_ERR_INVALID_ARGUMENT;
    *params = NULL;
    *count = 0;
    return NN_OK;
}

NN_API int NN_CALL nn_dropout_release(void* opaque) {
    dropout_ctx_t* ctx = (dropout_ctx_t*)opaque;
    if (!ctx) return NN_OK;
    free(ctx->mask);
    free(ctx);
    return NN_OK;
}
