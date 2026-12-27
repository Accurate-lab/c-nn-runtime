#include "nn/nn_registry.h"
#include "test_util.h"

#include <string.h>

int main(int argc, char** argv) {
    nn_runtime_t* rt = NULL;
    const nn_op_vtable_t* table;
    int count = 0, flatten_code;
    nn_op_init_desc_t d;
    void* ctx = NULL;
    float x[24], y[24] = {0}, dy[24], dx[24] = {0};
    nn_tensor_t tx, ty, tdy, tdx, bad;
    int i;
    if (argc < 2) return 2;
    TEST_ASSERT(nn_runtime_load(&rt, argv[1]) == NN_OK);
    table = nn_runtime_table(rt, &count);
    flatten_code = nn_runtime_find(rt, "flatten");
    TEST_ASSERT(table != NULL && flatten_code >= 0);
    memset(&d, 0, sizeof(d));
    d.op_code = (uint32_t)flatten_code;
    TEST_ASSERT(table[flatten_code].init(&ctx, &d) == NN_OK);
    for (i = 0; i < 24; ++i) { x[i] = (float)(i + 1); dy[i] = (float)(24 - i); }
    tx = nn_tensor_make(x, 4, 2, 2, 2, 3);
    ty = nn_tensor_make(y, 2, 2, 12, 0, 0);
    tdy = nn_tensor_make(dy, 2, 2, 12, 0, 0);
    tdx = nn_tensor_make(dx, 4, 2, 2, 2, 3);
    TEST_ASSERT(table[flatten_code].forward(ctx, &tx, &ty, NULL) == NN_OK);
    TEST_ASSERT(ty.size == 24 && ty.shape[0] == 2 && ty.shape[1] == 12);
    for (i = 0; i < 24; ++i) TEST_ASSERT(y[i] == x[i]);
    TEST_ASSERT(table[flatten_code].backward(ctx, &tdy, &tdx, NULL) == NN_OK);
    for (i = 0; i < 24; ++i) TEST_ASSERT(dx[i] == dy[i]);
    printf("PASS flatten order and inverse shape\n");
    bad = nn_tensor_make(y, 2, 2, 11, 0, 0);
    TEST_ASSERT(table[flatten_code].forward(ctx, &tx, &bad, NULL) == NN_ERR_SHAPE);
    TEST_ASSERT(table[flatten_code].release(ctx) == NN_OK);
    nn_runtime_destroy(rt);
    printf("ALL FLATTEN TESTS PASSED\n");
    return 0;
}
