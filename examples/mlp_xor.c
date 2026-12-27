#include "nn/nn_graph.h"
#include "nn/nn_arena.h"
#include "nn/nn_loss.h"
#include "nn/nn_optimizer.h"
#include "nn/nn_registry.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void make_desc(nn_op_init_desc_t* d, uint32_t code, uint32_t seed, int in_dim, int out_dim) {
    memset(d, 0, sizeof(*d));
    d->op_code = code;
    d->seed = seed;
    d->nattrs = 2;
    d->attrs[0] = in_dim;
    d->attrs[1] = out_dim;
}

int main(int argc, char** argv) {
    const char* config = "registry.json";
    int epochs = 4000, quiet = 0, arg;
    float learning_rate = 0.1f;
    nn_runtime_t* rt = NULL;
    const nn_op_vtable_t* table;
    int count = 0, fc, relu, epoch, rc = 1;
    nn_graph_t* g = NULL;
    nn_op_init_desc_t d1, d2, dr;
    void* fc1 = NULL;
    void* act = NULL;
    void* fc2 = NULL;
    nn_arena_t arena;
    int arena_ready = 0;
    void* x_raw = NULL; void* pre_raw = NULL; void* hid_raw = NULL;
    void* logits_raw = NULL; void* grad_raw = NULL;
    float logits_values[8] = {0};
    const float xor_x[] = {0, 0, 0, 1, 1, 0, 1, 1};
    const int labels[] = {0, 1, 1, 0};
    nn_tensor_t tx, tpre, thid, tlogits, tgrad;
    nn_sgd_t sgd;
    float loss = 0.0f;
    for (arg = 1; arg < argc; ++arg) {
        if (strcmp(argv[arg], "--config") == 0 && arg + 1 < argc) config = argv[++arg];
        else if (strcmp(argv[arg], "--epochs") == 0 && arg + 1 < argc) epochs = atoi(argv[++arg]);
        else if (strcmp(argv[arg], "--lr") == 0 && arg + 1 < argc) learning_rate = (float)atof(argv[++arg]);
        else if (strcmp(argv[arg], "--quiet") == 0) quiet = 1;
        else { fprintf(stderr, "usage: mlp_xor [--config registry.json] [--epochs N] [--lr X] [--quiet]\n"); return 2; }
    }
    if (epochs <= 0 || learning_rate <= 0.0f) return 2;
    if ((rc = nn_runtime_load(&rt, config)) != NN_OK) goto cleanup;
    table = nn_runtime_table(rt, &count);
    fc = nn_runtime_find(rt, "fc");
    relu = nn_runtime_find(rt, "relu");
    if (fc < 0 || relu < 0) { rc = NN_ERR_NOT_FOUND; goto cleanup; }
    if ((rc = nn_graph_create(&g, 4, table, count)) != NN_OK) goto cleanup;
    make_desc(&d1, (uint32_t)fc, 101u, 2, 8);
    make_desc(&dr, (uint32_t)relu, 0u, 0, 0);
    make_desc(&d2, (uint32_t)fc, 202u, 8, 2);
    if ((rc = table[fc].init(&fc1, &d1)) != NN_OK) goto cleanup;
    if ((rc = table[relu].init(&act, &dr)) != NN_OK) goto cleanup;
    if ((rc = table[fc].init(&fc2, &d2)) != NN_OK) goto cleanup;
    if ((rc = nn_arena_init(&arena, 4096)) != NN_OK) goto cleanup;
    arena_ready = 1;
    if ((rc = nn_arena_alloc(&arena, 8 * sizeof(float), 32, &x_raw)) != NN_OK) goto cleanup;
    if ((rc = nn_arena_alloc(&arena, 32 * sizeof(float), 32, &pre_raw)) != NN_OK) goto cleanup;
    if ((rc = nn_arena_alloc(&arena, 32 * sizeof(float), 32, &hid_raw)) != NN_OK) goto cleanup;
    if ((rc = nn_arena_alloc(&arena, 8 * sizeof(float), 32, &logits_raw)) != NN_OK) goto cleanup;
    if ((rc = nn_arena_alloc(&arena, 8 * sizeof(float), 32, &grad_raw)) != NN_OK) goto cleanup;
    memcpy(x_raw, xor_x, sizeof(xor_x));
    tx = nn_tensor_make((float*)x_raw, 2, 4, 2, 0, 0);
    tpre = nn_tensor_make((float*)pre_raw, 2, 4, 8, 0, 0);
    thid = nn_tensor_make((float*)hid_raw, 2, 4, 8, 0, 0);
    tlogits = nn_tensor_make((float*)logits_raw, 2, 4, 2, 0, 0);
    tgrad = nn_tensor_make((float*)grad_raw, 2, 4, 2, 0, 0);
    /* Building calls forward through handles; nodes remember the runtime code. */
    if ((rc = table[fc].forward(fc1, &tx, &tpre, g)) != NN_OK) goto cleanup;
    if ((rc = table[relu].forward(act, &tpre, &thid, g)) != NN_OK) goto cleanup;
    if ((rc = table[fc].forward(fc2, &thid, &tlogits, g)) != NN_OK) goto cleanup;
    if ((rc = nn_graph_freeze(g)) != NN_OK) goto cleanup;
    if ((rc = nn_graph_set_training(g, 1)) != NN_OK) goto cleanup;
    sgd.learning_rate = learning_rate;
    if (!quiet) printf("XOR MLP 2 -> 8 (ReLU) -> 2, full-batch SGD lr=%.4f, epochs=%d\n", learning_rate, epochs);
    for (epoch = 1; epoch <= epochs; ++epoch) {
        if ((rc = nn_graph_zero_grad(g)) != NN_OK) goto cleanup;
        if ((rc = nn_graph_forward(g)) != NN_OK) goto cleanup;
        if ((rc = nn_softmax_cross_entropy(tlogits.data, labels, 4, 2, &loss,
                                           tgrad.data)) != NN_OK) goto cleanup;
        if ((rc = nn_graph_backward(g, &tgrad)) != NN_OK) goto cleanup;
        if ((rc = nn_sgd_step(g, &sgd)) != NN_OK) goto cleanup;
        if (!quiet && (epoch == 1 || epoch == epochs || epoch % (epochs / 10 > 0 ? epochs / 10 : 1) == 0)) {
            printf("epoch=%4d loss=%.6f\n", epoch, loss);
        }
    }
    if ((rc = nn_graph_forward(g)) != NN_OK) goto cleanup;
    if ((rc = nn_softmax_cross_entropy(tlogits.data, labels, 4, 2, &loss, NULL)) != NN_OK) goto cleanup;
    {
        int correct = 0, n;
        const float* logits = (const float*)logits_raw;
        int predictions[4];
        for (n = 0; n < 4; ++n) {
            predictions[n] = logits[n * 2 + 1] > logits[n * 2] ? 1 : 0;
            if (predictions[n] == labels[n]) correct++;
        }
        if (!quiet) {
            printf("final_loss=%.6f predicted=[%d,%d,%d,%d] labels=[%d,%d,%d,%d] correct=%d/4\n",
                   loss, predictions[0], predictions[1], predictions[2], predictions[3],
                   labels[0], labels[1], labels[2], labels[3], correct);
        }
        if (correct == 4) rc = NN_OK; else rc = NN_ERR_STATE;
    }
cleanup:
    if (rc != NN_OK && rc != NN_ERR_STATE) fprintf(stderr, "mlp_xor failed: code=%d\n", rc);
    if (g) nn_graph_destroy(g);
    else {
        if (fc1 && fc >= 0) table[fc].release(fc1);
        if (act && relu >= 0) table[relu].release(act);
        if (fc2 && fc >= 0) table[fc].release(fc2);
    }
    if (arena_ready) nn_arena_destroy(&arena);
    if (rt) nn_runtime_destroy(rt);
    return rc == NN_OK ? 0 : 1;
}
