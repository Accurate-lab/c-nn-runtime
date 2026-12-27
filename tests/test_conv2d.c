#include "nn/nn_registry.h"
#include "test_util.h"

#include <math.h>
#include <string.h>

static const float OUT_EXPECTED[8] = {
    -13.130000114440918f, -14.65999984741211f, -19.25f, -20.779998779296875f,
    31.48000144958496f, 33.19000244140625f, 38.31999588012695f, 40.029998779296875f
};
static const float DX_EXPECTED[32] = {
    -0.12000000476837158f, -0.3400000035762787f, -0.20000001788139343f, -0.12000000476837158f,
    -0.3800000548362732f, -0.8600000143051147f, -0.5f, -0.24000000953674316f,
    0.09999996423721313f, 0.2200000137090683f, 0.5800000429153442f, 0.36000001430511475f,
    0.15999996662139893f, 0.37999996542930603f, 0.6000000238418579f, 0.35999998450279236f,
    0.41999998688697815f, 0.9200000166893005f, 1.0600000619888306f, 0.6000000238418579f,
    1.059999942779541f, 2.380000114440918f, 2.740000009536743f, 1.5600000619888306f,
    1.5399999618530273f, 3.4600000381469727f, 3.820000171661377f, 2.1600000858306885f,
    1.059999942779541f, 2.359999895095825f, 2.5799999237060547f, 1.4399999380111694f
};
static const float DW_EXPECTED[36] = {
    0.4399999976158142f, 0.5400000214576721f, 0.64000004529953f, 0.8400000333786011f,
    0.940000057220459f, 1.040000081062317f, 1.2400000095367432f, 1.3400001525878906f,
    1.440000057220459f, 2.0399999618530273f, 2.1399998664855957f, 2.240000009536743f,
    2.440000057220459f, 2.5399999618530273f, 2.640000104904175f, 2.8400001525878906f,
    2.940000057220459f, 3.0399999618530273f, 1.0f, 1.2599999904632568f, 1.5199999809265137f,
    2.0399999618530273f, 2.3000001907348633f, 2.559999942779541f, 3.0799999237060547f,
    3.3400001525878906f, 3.5999999046325684f, 5.159999847412109f, 5.420000076293945f,
    5.679999828338623f, 6.199999809265137f, 6.460000038146973f, 6.720000267028809f,
    7.239999771118164f, 7.5f, 7.760000228881836f
};
static const float DB_EXPECTED[2] = {1.0f, 2.5999999046325684f};

static void init_conv(nn_op_init_desc_t* d, uint32_t code) {
    memset(d, 0, sizeof(*d));
    d->op_code = code;
    d->seed = 55u;
    d->nattrs = 3;
    d->attrs[0] = 2;
    d->attrs[1] = 2;
    d->attrs[2] = 3;
}

static double objective(const nn_op_vtable_t* vt, void* ctx, nn_tensor_t* x, nn_tensor_t* y, const float* dy) {
    size_t i;
    double v = 0.0;
    if (vt->forward(ctx, x, y, NULL) != NN_OK) return NAN;
    for (i = 0; i < y->size; ++i) v += (double)y->data[i] * (double)dy[i];
    return v;
}

int main(int argc, char** argv) {
    nn_runtime_t* rt = NULL;
    const nn_op_vtable_t* table;
    int count = 0, conv, i;
    uint32_t code;
    nn_op_init_desc_t d;
    void* ctx = NULL;
    nn_param_view_t* params = NULL;
    int nparams = 0;
    float x_values[32], x_original[32], y[8], y_alt[8], dy[8], dx[32], dx_analytic[32];
    nn_tensor_t tx, ty, tdy, tdx, bad;
    float dw_analytic[36], db_analytic[2];
    const float eps = 1.0e-3f;
    if (argc < 2) return 2;
    TEST_ASSERT(nn_runtime_load(&rt, argv[1]) == NN_OK);
    table = nn_runtime_table(rt, &count);
    conv = nn_runtime_find(rt, "conv2d");
    TEST_ASSERT(table != NULL && conv >= 0);
    code = (uint32_t)conv;
    init_conv(&d, code);
    TEST_ASSERT(table[conv].init(&ctx, &d) == NN_OK);
    TEST_ASSERT(((nn_op_context_t*)ctx)->op_code == code);
    TEST_ASSERT(table[conv].get_params(ctx, &params, &nparams) == NN_OK);
    TEST_ASSERT(nparams == 2 && params[0].param.size == 36 && params[1].param.size == 2);
    TEST_ASSERT(params[0].param.ndim == 4 && params[0].param.shape[0] == 2 &&
                params[0].param.shape[1] == 2 && params[0].param.shape[2] == 3 && params[0].param.shape[3] == 3);

    for (i = 0; i < 32; ++i) x_values[i] = (float)(i + 1) / 10.0f;
    for (i = 0; i < 8; ++i) dy[i] = (float)(i + 1) / 10.0f;
    for (i = 0; i < 36; ++i) params[0].param.data[i] = (float)(i + 1 - 18) / 10.0f;
    params[1].param.data[0] = 0.25f;
    params[1].param.data[1] = -0.5f;
    memset(params[0].grad.data, 0, 36 * sizeof(float));
    memset(params[1].grad.data, 0, 2 * sizeof(float));
    memcpy(x_original, x_values, sizeof(x_values));
    tx = nn_tensor_make(x_values, 4, 1, 2, 4, 4);
    ty = nn_tensor_make(y, 4, 1, 2, 2, 2);
    tdy = nn_tensor_make(dy, 4, 1, 2, 2, 2);
    tdx = nn_tensor_make(dx, 4, 1, 2, 4, 4);
    TEST_ASSERT(table[conv].forward(ctx, &tx, &ty, NULL) == NN_OK);
    TEST_ASSERT(table[conv].backward(ctx, &tdy, &tdx, NULL) == NN_OK);
    for (i = 0; i < 8; ++i) TEST_ASSERT(fabsf(y[i] - OUT_EXPECTED[i]) < 2.0e-5f);
    for (i = 0; i < 32; ++i) TEST_ASSERT(fabsf(dx[i] - DX_EXPECTED[i]) < 2.0e-5f);
    for (i = 0; i < 36; ++i) TEST_ASSERT(fabsf(params[0].grad.data[i] - DW_EXPECTED[i]) < 2.0e-5f);
    for (i = 0; i < 2; ++i) TEST_ASSERT(fabsf(params[1].grad.data[i] - DB_EXPECTED[i]) < 2.0e-5f);
    printf("PASS conv2d forward/backward matches PyTorch fixture\n");

    /* Keep the analytic gradients, then verify them by central finite differences. */
    memcpy(dw_analytic, params[0].grad.data, sizeof(dw_analytic));
    memcpy(db_analytic, params[1].grad.data, sizeof(db_analytic));
    memcpy(dx_analytic, dx, sizeof(dx_analytic));
    {
        nn_tensor_t alt = nn_tensor_make(y_alt, 4, 1, 2, 2, 2);
        for (i = 0; i < 36; ++i) {
            float old = params[0].param.data[i], plus, minus, numeric;
            params[0].param.data[i] = old + eps; plus = (float)objective(table + conv, ctx, &tx, &alt, dy);
            params[0].param.data[i] = old - eps; minus = (float)objective(table + conv, ctx, &tx, &alt, dy);
            params[0].param.data[i] = old;
            numeric = (plus - minus) / (2.0f * eps);
            TEST_ASSERT(fabsf(numeric - dw_analytic[i]) <= 3.0e-3f * (1.0f + fabsf(numeric)));
        }
        for (i = 0; i < 2; ++i) {
            float old = params[1].param.data[i], plus, minus, numeric;
            params[1].param.data[i] = old + eps; plus = (float)objective(table + conv, ctx, &tx, &alt, dy);
            params[1].param.data[i] = old - eps; minus = (float)objective(table + conv, ctx, &tx, &alt, dy);
            params[1].param.data[i] = old;
            numeric = (plus - minus) / (2.0f * eps);
            TEST_ASSERT(fabsf(numeric - db_analytic[i]) <= 3.0e-3f * (1.0f + fabsf(numeric)));
        }
        for (i = 0; i < 32; ++i) {
            float old = x_original[i], plus, minus, numeric;
            x_values[i] = old + eps; plus = (float)objective(table + conv, ctx, &tx, &alt, dy);
            x_values[i] = old - eps; minus = (float)objective(table + conv, ctx, &tx, &alt, dy);
            x_values[i] = old;
            numeric = (plus - minus) / (2.0f * eps);
            TEST_ASSERT(fabsf(numeric - dx_analytic[i]) <= 3.0e-3f * (1.0f + fabsf(numeric)));
        }
    }
    printf("PASS conv2d numerical gradients: dX dW db\n");

    /* Shape errors must be rejected. */
    bad = nn_tensor_make(y_alt, 4, 1, 1, 2, 2);
    TEST_ASSERT(table[conv].forward(ctx, &tx, &bad, NULL) == NN_ERR_SHAPE);
    tx.shape[1] = 1;
    TEST_ASSERT(table[conv].forward(ctx, &tx, &ty, NULL) == NN_ERR_SHAPE);
    TEST_ASSERT(table[conv].release(ctx) == NN_OK);
    nn_runtime_destroy(rt);
    printf("ALL CONV2D TESTS PASSED\n");
    return 0;
}
