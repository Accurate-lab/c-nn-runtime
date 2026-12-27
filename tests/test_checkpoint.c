#include "nn/nn_checkpoint.h"
#include "nn/nn_optimizer.h"
#include "nn/nn_registry.h"
#include "test_util.h"

#include <stdio.h>
#include <string.h>

static void desc_fc(nn_op_init_desc_t* d, uint32_t code, int in_dim, int out_dim) {
    memset(d, 0, sizeof(*d));
    d->op_code = code;
    d->seed = 123u;
    d->nattrs = 2;
    d->attrs[0] = in_dim;
    d->attrs[1] = out_dim;
}

int main(int argc, char** argv) {
    nn_runtime_t* rt = NULL;
    const nn_op_vtable_t* table;
    int count = 0, fc, rc;
    nn_op_init_desc_t d;
    void* ctx = NULL;
    nn_graph_t* g = NULL;
    nn_graph_t* other = NULL;
    void* other_ctx = NULL;
    float x[6] = {0.2f, -0.4f, 0.6f, -0.1f, 0.3f, 0.5f};
    float y[4] = {0}, y_saved[4];
    float y2[6] = {0};
    nn_tensor_t tx, ty, ty2;
    nn_param_view_t* params = NULL;
    nn_param_view_t* other_params = NULL;
    int nparams = 0, other_count = 0;
    float saved_weight[6], saved_bias[2], other_weight_before;
    FILE* f;
    if (argc < 2) return 2;
    TEST_ASSERT(nn_runtime_load(&rt, argv[1]) == NN_OK);
    table = nn_runtime_table(rt, &count);
    fc = nn_runtime_find(rt, "fc");
    TEST_ASSERT(table != NULL && fc >= 0);

    desc_fc(&d, (uint32_t)fc, 3, 2);
    TEST_ASSERT(table[fc].init(&ctx, &d) == NN_OK);
    TEST_ASSERT(nn_graph_create(&g, 1, table, count) == NN_OK);
    tx = nn_tensor_make(x, 2, 2, 3, 0, 0);
    ty = nn_tensor_make(y, 2, 2, 2, 0, 0);
    TEST_ASSERT(table[fc].forward(ctx, &tx, &ty, g) == NN_OK);
    TEST_ASSERT(nn_checkpoint_save(g, "must_fail_unfrozen.bin") == NN_ERR_NOT_FROZEN);
    TEST_ASSERT(nn_graph_freeze(g) == NN_OK);
    TEST_ASSERT(nn_graph_node_get_params(g, 0, &params, &nparams) == NN_OK);
    TEST_ASSERT(nparams == 2 && params[0].param.size == 6 && params[1].param.size == 2);
    memcpy(saved_weight, params[0].param.data, sizeof(saved_weight));
    memcpy(saved_bias, params[1].param.data, sizeof(saved_bias));
    memcpy(y_saved, y, sizeof(y));

    TEST_ASSERT(nn_checkpoint_save(g, "test_model.nnckpt") == NN_OK);
    memset(params[0].param.data, 0, sizeof(saved_weight));
    memset(params[1].param.data, 0, sizeof(saved_bias));
    memset(y, 0, sizeof(y));
    TEST_ASSERT(nn_graph_forward(g) == NN_OK);
    TEST_ASSERT(memcmp(y, y_saved, sizeof(y)) != 0);
    TEST_ASSERT(nn_checkpoint_load(g, "test_model.nnckpt") == NN_OK);
    TEST_ASSERT(memcmp(params[0].param.data, saved_weight, sizeof(saved_weight)) == 0);
    TEST_ASSERT(memcmp(params[1].param.data, saved_bias, sizeof(saved_bias)) == 0);
    memset(y, 0, sizeof(y));
    TEST_ASSERT(nn_graph_forward(g) == NN_OK);
    TEST_ASSERT(memcmp(y, y_saved, sizeof(y)) == 0);

    /* Failure paths. */
    TEST_ASSERT(nn_checkpoint_load(g, "missing_checkpoint.bin") == NN_ERR_IO);
    TEST_ASSERT(nn_checkpoint_save(NULL, "x") == NN_ERR_INVALID_ARGUMENT);
    f = fopen("bad_checkpoint.bin", "wb");
    TEST_ASSERT(f != NULL);
    fputs("not a checkpoint", f);
    fclose(f);
    TEST_ASSERT(nn_checkpoint_load(g, "bad_checkpoint.bin") == NN_ERR_PARSE);

    /* A checkpoint for shape 3->2 must not load into 3->3, nor change its weights. */
    desc_fc(&d, (uint32_t)fc, 3, 3);
    TEST_ASSERT(table[fc].init(&other_ctx, &d) == NN_OK);
    TEST_ASSERT(nn_graph_create(&other, 1, table, count) == NN_OK);
    ty2 = nn_tensor_make(y2, 2, 2, 3, 0, 0);
    TEST_ASSERT(table[fc].forward(other_ctx, &tx, &ty2, other) == NN_OK);
    TEST_ASSERT(nn_graph_freeze(other) == NN_OK);
    TEST_ASSERT(nn_graph_node_get_params(other, 0, &other_params, &other_count) == NN_OK);
    other_weight_before = other_params[0].param.data[0];
    rc = nn_checkpoint_load(other, "test_model.nnckpt");
    TEST_ASSERT(rc == NN_ERR_SHAPE);
    TEST_ASSERT(other_params[0].param.data[0] == other_weight_before);

    nn_graph_destroy(other);
    nn_graph_destroy(g);
    nn_runtime_destroy(rt);
    printf("ALL CHECKPOINT TESTS PASSED\n");
    return 0;
}
