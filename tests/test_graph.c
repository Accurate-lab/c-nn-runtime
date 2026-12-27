#include "nn/nn_graph.h"
#include "nn/nn_registry.h"
#include "test_util.h"

#include <string.h>

int main(int argc, char** argv) {
    nn_runtime_t* rt = NULL;
    const nn_op_vtable_t* table;
    int count = 0, relu;
    nn_graph_t* g = NULL;
    nn_op_init_desc_t d;
    void* ctx = NULL;
    float x[] = {-2.0f, 0.5f, 3.0f, -0.1f};
    float y[4] = {0};
    float dy[] = {1.2f, -2.0f, 3.0f, -4.0f};
    nn_tensor_t tx, ty, tdy;
    if (argc < 2) return 2;
    TEST_ASSERT(nn_runtime_load(&rt, argv[1]) == NN_OK);
    table = nn_runtime_table(rt, &count);
    relu = nn_runtime_find(rt, "relu");
    TEST_ASSERT(relu >= 0 && table != NULL);
    memset(&d, 0, sizeof(d));
    d.op_code = (uint32_t)relu;
    TEST_ASSERT(table[relu].init(&ctx, &d) == NN_OK);
    TEST_ASSERT(nn_graph_create(&g, 1, table, count) == NN_OK);
    tx = nn_tensor_make(x, 2, 1, 4, 0, 0);
    ty = nn_tensor_make(y, 2, 1, 4, 0, 0);
    tdy = nn_tensor_make(dy, 2, 1, 4, 0, 0);
    TEST_ASSERT(table[relu].forward(ctx, &tx, &ty, g) == NN_OK);
    TEST_ASSERT(nn_graph_node_count(g) == 1);
    TEST_ASSERT(nn_graph_backward(g, &tdy) == NN_ERR_NOT_FROZEN);
    TEST_ASSERT(nn_graph_freeze(g) == NN_OK);
    TEST_ASSERT(nn_graph_is_frozen(g) == 1);
    TEST_ASSERT(nn_graph_freeze(g) == NN_ERR_FROZEN);
    TEST_ASSERT(nn_graph_push(g, ctx, &tx, &ty) == NN_ERR_FROZEN);
    memset(y, 0, sizeof(y));
    TEST_ASSERT(nn_graph_forward(g) == NN_OK);
    TEST_ASSERT(y[0] == 0.0f && y[1] == 0.5f && y[2] == 3.0f && y[3] == 0.0f);
    TEST_ASSERT(nn_graph_zero_grad(g) == NN_OK);
    TEST_ASSERT(nn_graph_backward(g, &tdy) == NN_OK);
    TEST_ASSERT(nn_graph_set_training(g, 1) == NN_OK && nn_graph_is_training(g) == 1);
    nn_graph_destroy(g);
    nn_runtime_destroy(rt);
    printf("ALL GRAPH TESTS PASSED\n");
    return 0;
}
