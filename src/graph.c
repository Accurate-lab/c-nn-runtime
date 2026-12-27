#include "nn/nn_graph.h"

#include <stdlib.h>
#include <string.h>

typedef struct nn_graph_node {
    uint32_t op_code;
    void* ctx;
    nn_tensor_t input;
    nn_tensor_t output;
    nn_tensor_t grad_input;
} nn_graph_node_t;

struct nn_graph {
    nn_graph_node_t* nodes;
    int count;
    int capacity;
    int frozen;
    int training;
    nn_op_vtable_t* table;
    int op_count;
    size_t grad_bytes;
    size_t arena_bytes_snapshot;
};

static int valid_code(const nn_graph_t* g, uint32_t code) {
    return g && code < (uint32_t)g->op_count && g->table[code].forward != NULL;
}

int NN_CALL nn_graph_create(nn_graph_t** out, int capacity,
                           const nn_op_vtable_t* table, int op_count) {
    nn_graph_t* g;
    if (!out || capacity <= 0 || !table || op_count <= 0) return NN_ERR_INVALID_ARGUMENT;
    *out = NULL;
    g = (nn_graph_t*)calloc(1, sizeof(*g));
    if (!g) return NN_ERR_OUT_OF_MEMORY;
    g->nodes = (nn_graph_node_t*)calloc((size_t)capacity, sizeof(*g->nodes));
    g->table = (nn_op_vtable_t*)calloc((size_t)op_count, sizeof(*g->table));
    if (!g->nodes || !g->table) {
        free(g->nodes);
        free(g->table);
        free(g);
        return NN_ERR_OUT_OF_MEMORY;
    }
    memcpy(g->table, table, (size_t)op_count * sizeof(*table));
    g->capacity = capacity;
    g->op_count = op_count;
    *out = g;
    return NN_OK;
}

void NN_CALL nn_graph_destroy(nn_graph_t* g) {
    int i;
    if (!g) return;
    for (i = 0; i < g->count; ++i) {
        nn_graph_node_t* n = &g->nodes[i];
        if (valid_code(g, n->op_code) && g->table[n->op_code].release && n->ctx) {
            (void)g->table[n->op_code].release(n->ctx);
        }
        free(n->grad_input.data);
    }
    free(g->nodes);
    free(g->table);
    free(g);
}

int NN_CALL nn_graph_push(nn_graph_t* g, void* ctx,
                         const nn_tensor_t* in, const nn_tensor_t* out) {
    nn_graph_node_t* n;
    uint32_t code;
    if (!g || !ctx || !in || !out || !in->data || !out->data) return NN_ERR_INVALID_ARGUMENT;
    if (g->frozen) return NN_ERR_FROZEN;
    if (g->count >= g->capacity) return NN_ERR_CAPACITY;
    code = ((nn_op_context_t*)ctx)->op_code;
    if (!valid_code(g, code) || !g->table[code].backward) return NN_ERR_STATE;
    n = &g->nodes[g->count];
    n->op_code = code;
    n->ctx = ctx;
    n->input = *in;
    n->output = *out;
    g->count++;
    return NN_OK;
}

int NN_CALL nn_graph_freeze(nn_graph_t* g) {
    int i;
    if (!g) return NN_ERR_INVALID_ARGUMENT;
    if (g->frozen) return NN_ERR_FROZEN;
    if (g->count == 0) return NN_ERR_STATE;
    for (i = 0; i < g->count; ++i) {
        nn_graph_node_t* n = &g->nodes[i];
        size_t bytes = n->input.size * sizeof(float);
        n->grad_input = n->input;
        n->grad_input.data = (float*)calloc(1, bytes ? bytes : 1);
        if (!n->grad_input.data) {
            int j;
            for (j = 0; j < i; ++j) {
                free(g->nodes[j].grad_input.data);
                g->nodes[j].grad_input.data = NULL;
            }
            return NN_ERR_OUT_OF_MEMORY;
        }
        g->grad_bytes += bytes;
    }
    g->frozen = 1;
    return NN_OK;
}

int NN_CALL nn_graph_forward(nn_graph_t* g) {
    int i;
    if (!g) return NN_ERR_INVALID_ARGUMENT;
    if (!g->frozen) return NN_ERR_NOT_FROZEN;
    for (i = 0; i < g->count; ++i) {
        nn_graph_node_t* n = &g->nodes[i];
        int rc;
        if (!valid_code(g, n->op_code)) return NN_ERR_STATE;
        rc = g->table[n->op_code].forward(n->ctx, &n->input, &n->output, g);
        if (rc != NN_OK) return rc;
    }
    return NN_OK;
}

int NN_CALL nn_graph_backward(nn_graph_t* g, const nn_tensor_t* grad_out) {
    int i;
    if (!g || !grad_out || !grad_out->data) return NN_ERR_INVALID_ARGUMENT;
    if (!g->frozen) return NN_ERR_NOT_FROZEN;
    if (g->count == 0) return NN_ERR_STATE;
    for (i = g->count - 1; i >= 0; --i) {
        nn_graph_node_t* n = &g->nodes[i];
        const nn_tensor_t* go = (i == g->count - 1) ? grad_out : &g->nodes[i + 1].grad_input;
        int rc;
        if (!valid_code(g, n->op_code) || !g->table[n->op_code].backward) return NN_ERR_STATE;
        memset(n->grad_input.data, 0, n->grad_input.size * sizeof(float));
        rc = g->table[n->op_code].backward(n->ctx, go, &n->grad_input, g);
        if (rc != NN_OK) return rc;
    }
    return NN_OK;
}

int NN_CALL nn_graph_zero_grad(nn_graph_t* g) {
    int i;
    if (!g) return NN_ERR_INVALID_ARGUMENT;
    for (i = 0; i < g->count; ++i) {
        nn_graph_node_t* n = &g->nodes[i];
        nn_param_view_t* params = NULL;
        int count = 0, j;
        if (!valid_code(g, n->op_code) || !g->table[n->op_code].get_params) return NN_ERR_STATE;
        if (g->table[n->op_code].get_params(n->ctx, &params, &count) != NN_OK) return NN_ERR_STATE;
        for (j = 0; j < count; ++j) {
            if (!params[j].grad.data || !params[j].grad.size) return NN_ERR_STATE;
            memset(params[j].grad.data, 0, params[j].grad.size * sizeof(float));
        }
    }
    return NN_OK;
}

int NN_CALL nn_graph_is_frozen(const nn_graph_t* g) {
    return g ? g->frozen : 0;
}

int NN_CALL nn_graph_is_training(const nn_graph_t* g) {
    return g ? g->training : 0;
}

int NN_CALL nn_graph_set_training(nn_graph_t* g, int enabled) {
    if (!g) return NN_ERR_INVALID_ARGUMENT;
    g->training = enabled ? 1 : 0;
    return NN_OK;
}

int NN_CALL nn_graph_node_count(const nn_graph_t* g) {
    return g ? g->count : 0;
}

int NN_CALL nn_graph_capacity(const nn_graph_t* g) {
    return g ? g->capacity : 0;
}

size_t NN_CALL nn_graph_arena_bytes(const nn_graph_t* g) {
    return g ? g->grad_bytes : 0;
}

void* NN_CALL nn_graph_node_context(const nn_graph_t* g, int index) {
    if (!g || index < 0 || index >= g->count) return NULL;
    return g->nodes[index].ctx;
}

int NN_CALL nn_graph_node_get_params(const nn_graph_t* g, int index,
                                    nn_param_view_t** params, int* count) {
    nn_graph_node_t* n;
    if (!g || index < 0 || index >= g->count || !params || !count) return NN_ERR_INVALID_ARGUMENT;
    n = &g->nodes[index];
    if (!valid_code(g, n->op_code) || !g->table[n->op_code].get_params) return NN_ERR_STATE;
    return g->table[n->op_code].get_params(n->ctx, params, count);
}
