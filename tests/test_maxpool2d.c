#include "nn/nn_registry.h"
#include "test_util.h"

#include <string.h>

int main(int argc, char** argv) {
    nn_runtime_t* rt = NULL;
    const nn_op_vtable_t* table;
    int count = 0, maxpool, i;
    uint32_t code;
    nn_op_init_desc_t d;
    void* ctx = NULL;
    float x[16], y[4] = {0}, dx[16] = {0};
    float expected_y[4] = {6.0f, 8.0f, 14.0f, 16.0f};
    float expected_dx[16] = {0,0,0,0, 0,1,0,2, 0,0,0,0, 0,3,0,4};
    float dy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    nn_tensor_t tx, ty, tdy, tdx, bad;
    nn_param_view_t* params = NULL;
    int nparams = -1;
    if (argc < 2) return 2;
    TEST_ASSERT(nn_runtime_load(&rt, argv[1]) == NN_OK);
    table = nn_runtime_table(rt, &count);
    maxpool = nn_runtime_find(rt, "maxpool2d");
    TEST_ASSERT(table != NULL && maxpool >= 0);
    code = (uint32_t)maxpool;
    memset(&d, 0, sizeof(d));
    d.op_code = code;
    d.nattrs = 1;
    d.attrs[0] = 2;
    TEST_ASSERT(table[maxpool].init(&ctx, &d) == NN_OK);
    TEST_ASSERT(((nn_op_context_t*)ctx)->op_code == code);
    TEST_ASSERT(table[maxpool].get_params(ctx, &params, &nparams) == NN_OK);
    TEST_ASSERT(nparams == 0 && params == NULL);
    for (i = 0; i < 16; ++i) x[i] = (float)(i + 1);
    tx = nn_tensor_make(x, 4, 1, 1, 4, 4);
    ty = nn_tensor_make(y, 4, 1, 1, 2, 2);
    tdy = nn_tensor_make(dy, 4, 1, 1, 2, 2);
    tdx = nn_tensor_make(dx, 4, 1, 1, 4, 4);
    TEST_ASSERT(table[maxpool].forward(ctx, &tx, &ty, NULL) == NN_OK);
    for (i = 0; i < 4; ++i) TEST_ASSERT(y[i] == expected_y[i]);
    printf("PASS maxpool2d forward matches PyTorch fixture\n");
    TEST_ASSERT(table[maxpool].backward(ctx, &tdy, &tdx, NULL) == NN_OK);
    for (i = 0; i < 16; ++i) TEST_ASSERT(dx[i] == expected_dx[i]);
    printf("PASS maxpool2d backward routes gradients only to winners\n");

    /* A second forward with different values reuses the argmax buffer. */
    for (i = 0; i < 16; ++i) x[i] = -(float)(i + 1);
    TEST_ASSERT(table[maxpool].forward(ctx, &tx, &ty, NULL) == NN_OK);
    TEST_ASSERT(y[0] == -1.0f && y[1] == -3.0f && y[2] == -9.0f && y[3] == -11.0f);
    TEST_ASSERT(table[maxpool].backward(ctx, &tdy, &tdx, NULL) == NN_OK);
    TEST_ASSERT(dx[0] == 1.0f && dx[2] == 2.0f && dx[8] == 3.0f && dx[10] == 4.0f);

    bad = nn_tensor_make(y, 4, 1, 1, 4, 1);
    TEST_ASSERT(table[maxpool].forward(ctx, &tx, &bad, NULL) == NN_ERR_SHAPE);
    TEST_ASSERT(table[maxpool].release(ctx) == NN_OK);

    memset(&d, 0, sizeof(d));
    d.op_code = code;
    d.nattrs = 1;
    d.attrs[0] = 3;
    TEST_ASSERT(table[maxpool].init(&ctx, &d) == NN_ERR_UNSUPPORTED);
    nn_runtime_destroy(rt);
    printf("ALL MAXPOOL2D TESTS PASSED\n");
    return 0;
}
