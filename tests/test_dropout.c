#include "nn/nn_graph.h"
#include "nn/nn_registry.h"
#include "test_util.h"

#include <string.h>

int main(int argc, char** argv) {
    nn_runtime_t* rt = NULL;
    const nn_op_vtable_t* table;
    int count = 0, dropout_code, i, zeros = 0, nonzero = 0;
    nn_op_init_desc_t d;
    void* ctx = NULL;
    nn_graph_t* g = NULL;
    float x[16], y[16], dy[16], dx[16];
    nn_tensor_t tx, ty, tdy, tdx;
    nn_param_view_t* params = NULL;
    int nparams = -1;
    if (argc < 2) return 2;
    TEST_ASSERT(nn_runtime_load(&rt, argv[1]) == NN_OK);
    table = nn_runtime_table(rt, &count);
    dropout_code = nn_runtime_find(rt, "dropout");
    TEST_ASSERT(table != NULL && dropout_code >= 0);
    memset(&d, 0, sizeof(d));
    d.op_code = (uint32_t)dropout_code;
    d.seed = 20261227u;
    TEST_ASSERT(table[dropout_code].init(&ctx, &d) == NN_OK);
    TEST_ASSERT(table[dropout_code].get_params(ctx, &params, &nparams) == NN_OK);
    TEST_ASSERT(nparams == 0);
    TEST_ASSERT(nn_graph_create(&g, 1, table, count) == NN_OK);
    for (i = 0; i < 16; ++i) { x[i] = (float)(i + 1); dy[i] = 1.0f; }
    tx = nn_tensor_make(x, 2, 1, 16, 0, 0);
    ty = nn_tensor_make(y, 2, 1, 16, 0, 0);
    tdy = nn_tensor_make(dy, 2, 1, 16, 0, 0);
    tdx = nn_tensor_make(dx, 2, 1, 16, 0, 0);
    /* Build/eval mode: identity, and the node is recorded. */
    TEST_ASSERT(table[dropout_code].forward(ctx, &tx, &ty, g) == NN_OK);
    TEST_ASSERT(nn_graph_node_count(g) == 1);
    for (i = 0; i < 16; ++i) TEST_ASSERT(y[i] == x[i]);
    TEST_ASSERT(nn_graph_freeze(g) == NN_OK);
    TEST_ASSERT(nn_graph_set_training(g, 1) == NN_OK);
    TEST_ASSERT(table[dropout_code].forward(ctx, &tx, &ty, g) == NN_OK);
    TEST_ASSERT(nn_graph_node_count(g) == 1);
    for (i = 0; i < 16; ++i) {
        if (y[i] == 0.0f) zeros++;
        else { TEST_ASSERT(y[i] == x[i] * 2.0f); nonzero++; }
    }
    TEST_ASSERT(zeros > 0 && nonzero > 0);
    TEST_ASSERT(table[dropout_code].backward(ctx, &tdy, &tdx, NULL) == NN_OK);
    for (i = 0; i < 16; ++i) TEST_ASSERT(dx[i] == (y[i] == 0.0f ? 0.0f : 2.0f));
    printf("PASS dropout training mask: %d dropped, %d kept and scaled\n", zeros, nonzero);
    /* Eval mode disables both masking and scaling; backward is identity. */
    TEST_ASSERT(nn_graph_set_training(g, 0) == NN_OK);
    TEST_ASSERT(table[dropout_code].forward(ctx, &tx, &ty, g) == NN_OK);
    for (i = 0; i < 16; ++i) TEST_ASSERT(y[i] == x[i]);
    TEST_ASSERT(table[dropout_code].backward(ctx, &tdy, &tdx, NULL) == NN_OK);
    for (i = 0; i < 16; ++i) TEST_ASSERT(dx[i] == 1.0f);
    printf("PASS dropout eval identity and backward\n");
    nn_graph_destroy(g);
    nn_runtime_destroy(rt);
    printf("ALL DROPOUT TESTS PASSED\n");
    return 0;
}
