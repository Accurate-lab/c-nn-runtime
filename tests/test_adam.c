#include "nn/nn_graph.h"
#include "nn/nn_optimizer.h"
#include "nn/nn_registry.h"
#include "test_util.h"

#include <math.h>
#include <string.h>

static const float initial_values[6] = {0.1f, -0.2f, 0.3f, -0.4f, 0.05f, -0.05f};
static const float grads_by_step[3][6] = {
    {0.10f, -0.20f, 0.30f, -0.40f, 0.05f, -0.10f},
    {0.00f, 0.15f, -0.25f, 0.05f, -0.02f, 0.03f},
    {0.20f, 0.10f, -0.05f, -0.15f, 0.04f, 0.08f}
};
/* torch 2.7.1+cpu torch.optim.Adam(lr=.001, betas=(.9,.999), eps=1e-7). */
static const float expected[3][6] = {
    {0.0989999994635582f, -0.19900000095367432f, 0.2990000247955322f,
     -0.39900001883506775f, 0.049000002443790436f, -0.049000002443790436f},
    {0.09832993894815445f, -0.1989106833934784f, 0.29896190762519836f,
     -0.39842748641967773f, 0.04865439608693123f, -0.048572152853012085f},
    {0.09752699732780457f, -0.19908399879932404f, 0.2990138828754425f,
     -0.39778977632522583f, 0.04805886000394821f, -0.048698507249355316f}
};

static void fill_desc(nn_op_init_desc_t* d, uint32_t code) {
    memset(d, 0, sizeof(*d));
    d->op_code = code;
    d->seed = 77u;
    d->nattrs = 2;
    d->attrs[0] = 2;
    d->attrs[1] = 2;
}

int main(int argc, char** argv) {
    nn_runtime_t* rt = NULL;
    const nn_op_vtable_t* table;
    int count = 0, fc, i;
    nn_op_init_desc_t d;
    void* ctx = NULL;
    nn_graph_t* g = NULL;
    float x[4] = {0.25f, -0.5f, 0.75f, 0.1f};
    float y[4] = {0};
    nn_tensor_t tx, ty;
    nn_param_view_t* params = NULL;
    int nparams = 0;
    nn_adam_config_t config = {0.001f, 0.9f, 0.999f, 1.0e-7f};
    nn_adam_t* adam = NULL;
    if (argc < 2) return 2;
    TEST_ASSERT(nn_runtime_load(&rt, argv[1]) == NN_OK);
    table = nn_runtime_table(rt, &count);
    fc = nn_runtime_find(rt, "fc");
    TEST_ASSERT(table != NULL && fc >= 0);
    fill_desc(&d, (uint32_t)fc);
    TEST_ASSERT(table[fc].init(&ctx, &d) == NN_OK);
    TEST_ASSERT(nn_graph_create(&g, 1, table, count) == NN_OK);
    tx = nn_tensor_make(x, 2, 2, 2, 0, 0);
    ty = nn_tensor_make(y, 2, 2, 2, 0, 0);
    TEST_ASSERT(table[fc].forward(ctx, &tx, &ty, g) == NN_OK);
    TEST_ASSERT(nn_adam_create(&adam, g, &config) == NN_ERR_NOT_FROZEN);
    TEST_ASSERT(nn_graph_freeze(g) == NN_OK);
    TEST_ASSERT(nn_graph_node_get_params(g, 0, &params, &nparams) == NN_OK);
    TEST_ASSERT(nparams == 2 && params[0].param.size == 4 && params[1].param.size == 2);
    memcpy(params[0].param.data, initial_values, 4 * sizeof(float));
    memcpy(params[1].param.data, initial_values + 4, 2 * sizeof(float));
    config.epsilon = 0.0f;
    TEST_ASSERT(nn_adam_create(&adam, g, &config) == NN_ERR_INVALID_ARGUMENT);
    config.epsilon = 1.0e-7f;
    TEST_ASSERT(nn_adam_create(&adam, g, &config) == NN_OK);
    /* Compare three normal steps from the initial values with PyTorch. */
    for (i = 0; i < 3; ++i) {
        int j;
        memcpy(params[0].grad.data, grads_by_step[i], 4 * sizeof(float));
        memcpy(params[1].grad.data, grads_by_step[i] + 4, 2 * sizeof(float));
        TEST_ASSERT(nn_adam_step(adam) == NN_OK);
        TEST_ASSERT(nn_adam_timestep(adam) == i + 1);
        for (j = 0; j < 4; ++j) {
            TEST_ASSERT(fabsf(params[0].param.data[j] - expected[i][j]) <= 2.0e-7f);
        }
        for (j = 0; j < 2; ++j) {
            TEST_ASSERT(fabsf(params[1].param.data[j] - expected[i][j + 4]) <= 2.0e-7f);
        }
    }
    nn_adam_destroy(adam);
    nn_graph_destroy(g);
    nn_runtime_destroy(rt);
    printf("ALL ADAM TESTS PASSED (3 steps match PyTorch 2.7.1)\n");
    return 0;
}
