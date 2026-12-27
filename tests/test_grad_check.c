#include "nn/nn_registry.h"
#include "nn/nn_loss.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void init_desc(nn_op_init_desc_t* d, uint32_t code, int a, int b) {
    memset(d, 0, sizeof(*d));
    d->op_code = code;
    d->seed = 17u;
    d->nattrs = 2;
    d->attrs[0] = a;
    d->attrs[1] = b;
}

static double fc_objective(const nn_op_vtable_t* vt, void* ctx,
                           const nn_tensor_t* in, nn_tensor_t* out,
                           const float* dy) {
    size_t i;
    double value = 0.0;
    if (vt->forward(ctx, in, out, NULL) != NN_OK) return NAN;
    for (i = 0; i < out->size; ++i) value += (double)out->data[i] * (double)dy[i];
    return value;
}

static int test_fc_numerical_gradients(const nn_op_vtable_t* vt, uint32_t code) {
    nn_op_init_desc_t d;
    void* ctx = NULL;
    nn_param_view_t* params = NULL;
    int count = 0, i;
    float x[] = {0.25f, -0.5f, 0.75f, 1.0f, 0.1f, -0.2f};
    float y[4] = {0};
    float dy[] = {0.7f, -0.4f, 0.2f, 0.9f};
    float dx[6] = {0};
    nn_tensor_t tin, tout, tdy, tdx;
    const float eps = 1.0e-3f;
    init_desc(&d, code, 3, 2);
    TEST_ASSERT(vt->init(&ctx, &d) == NN_OK);
    TEST_ASSERT(vt->get_params(ctx, &params, &count) == NN_OK);
    TEST_ASSERT(count == 2 && params[0].param.size == 6 && params[1].param.size == 2);
    /* Fixed, well-conditioned values make finite differences unambiguous. */
    {
        float w[] = {0.2f, -0.3f, 0.4f, -0.1f, 0.5f, 0.1f};
        float b[] = {0.05f, -0.02f};
        memcpy(params[0].param.data, w, sizeof(w));
        memcpy(params[1].param.data, b, sizeof(b));
        memset(params[0].grad.data, 0, sizeof(w));
        memset(params[1].grad.data, 0, sizeof(b));
    }
    tin = nn_tensor_make(x, 2, 2, 3, 0, 0);
    tout = nn_tensor_make(y, 2, 2, 2, 0, 0);
    tdy = nn_tensor_make(dy, 2, 2, 2, 0, 0);
    tdx = nn_tensor_make(dx, 2, 2, 3, 0, 0);
    TEST_ASSERT(vt->forward(ctx, &tin, &tout, NULL) == NN_OK);
    /* y[0,0] = .05 + .25*.2 + (-.5)*(-.3) + .75*.4 = .55 */
    TEST_ASSERT(fabsf(y[0] - 0.55f) < 1.0e-6f);
    TEST_ASSERT(vt->backward(ctx, &tdy, &tdx, NULL) == NN_OK);
    /* dX[0,0] = .7*.2 + (-.4)*(-.1) = .18 */
    TEST_ASSERT(fabsf(dx[0] - 0.18f) < 1.0e-6f);
    for (i = 0; i < count; ++i) {
        size_t k;
        for (k = 0; k < params[i].param.size; ++k) {
            float* value = &params[i].param.data[k];
            float old = *value;
            double plus, minus, numeric, analytic;
            *value = old + eps;
            plus = fc_objective(vt, ctx, &tin, &tout, dy);
            *value = old - eps;
            minus = fc_objective(vt, ctx, &tin, &tout, dy);
            *value = old;
            numeric = (plus - minus) / (2.0 * eps);
            analytic = params[i].grad.data[k];
            if (fabs(numeric - analytic) > 2.0e-3 * (1.0 + fabs(numeric))) {
                fprintf(stderr, "grad mismatch param=%d index=%zu numeric=%.8f analytic=%.8f\n",
                        i, k, numeric, analytic);
                return 1;
            }
        }
    }
    TEST_ASSERT(vt->release(ctx) == NN_OK);
    return 0;
}

static int test_relu_backward(const nn_op_vtable_t* vt, uint32_t code) {
    nn_op_init_desc_t d;
    void* ctx = NULL;
    float x[] = {-2.0f, 0.5f, 3.0f, -0.1f};
    float y[4] = {0}, dy[] = {1.0f, 2.0f, 3.0f, 4.0f}, dx[4] = {0};
    nn_tensor_t tin, tout, tdy, tdx;
    memset(&d, 0, sizeof(d));
    d.op_code = code;
    TEST_ASSERT(vt->init(&ctx, &d) == NN_OK);
    tin = nn_tensor_make(x, 2, 1, 4, 0, 0);
    tout = nn_tensor_make(y, 2, 1, 4, 0, 0);
    tdy = nn_tensor_make(dy, 2, 1, 4, 0, 0);
    tdx = nn_tensor_make(dx, 2, 1, 4, 0, 0);
    TEST_ASSERT(vt->forward(ctx, &tin, &tout, NULL) == NN_OK);
    TEST_ASSERT(y[0] == 0.0f && y[1] == 0.5f && y[2] == 3.0f && y[3] == 0.0f);
    TEST_ASSERT(vt->backward(ctx, &tdy, &tdx, NULL) == NN_OK);
    TEST_ASSERT(dx[0] == 0.0f && dx[1] == 2.0f && dx[2] == 3.0f && dx[3] == 0.0f);
    TEST_ASSERT(vt->release(ctx) == NN_OK);
    return 0;
}

static int test_cross_entropy_gradients(void) {
    float logits[] = {1.2f, -0.3f, 0.7f, -0.5f, 0.4f, 1.1f};
    float grad[6] = {0};
    int labels[] = {2, 0};
    float loss = 0.0f;
    const float eps = 1.0e-3f;
    int i;
    TEST_ASSERT(nn_softmax_cross_entropy(logits, labels, 2, 3, &loss, grad) == NN_OK);
    for (i = 0; i < 6; ++i) {
        float old = logits[i];
        float lp, lm, numeric;
        logits[i] = old + eps;
        TEST_ASSERT(nn_softmax_cross_entropy(logits, labels, 2, 3, &lp, NULL) == NN_OK);
        logits[i] = old - eps;
        TEST_ASSERT(nn_softmax_cross_entropy(logits, labels, 2, 3, &lm, NULL) == NN_OK);
        logits[i] = old;
        numeric = (lp - lm) / (2.0f * eps);
        if (fabsf(numeric - grad[i]) > 2.0e-3f * (1.0f + fabsf(numeric))) {
            fprintf(stderr, "CE grad mismatch index=%d numeric=%f analytic=%f\n", i, numeric, grad[i]);
            return 1;
        }
    }
    {
        float z[] = {1000.0f, -1000.0f, 0.0f};
        int lab[] = {0};
        float lg[3];
        TEST_ASSERT(nn_softmax_cross_entropy(z, lab, 1, 3, &loss, lg) == NN_OK);
        TEST_ASSERT(isfinite(loss) && fabsf(loss) < 1.0e-6f);
        TEST_ASSERT(lg[0] == 0.0f && lg[1] == 0.0f && lg[2] == 0.0f);
    }
    return 0;
}

int main(int argc, char** argv) {
    nn_runtime_t* rt = NULL;
    const nn_op_vtable_t* table;
    int count = 0;
    if (argc < 2) return 2;
    TEST_ASSERT(nn_runtime_load(&rt, argv[1]) == NN_OK);
    table = nn_runtime_table(rt, &count);
    TEST_ASSERT(table != NULL && count >= 2);
    {
        int fc = nn_runtime_find(rt, "fc");
        int relu = nn_runtime_find(rt, "relu");
        TEST_ASSERT(fc >= 0 && relu >= 0);
        TEST_ASSERT(test_fc_numerical_gradients(&table[fc], (uint32_t)fc) == 0);
        printf("PASS fc numerical gradients\n");
        TEST_ASSERT(test_relu_backward(&table[relu], (uint32_t)relu) == 0);
        printf("PASS relu backward\n");
    }
    TEST_ASSERT(test_cross_entropy_gradients() == 0);
    printf("PASS softmax cross-entropy gradients\n");
    nn_runtime_destroy(rt);
    printf("ALL GRADIENT CHECKS PASSED\n");
    return 0;
}
