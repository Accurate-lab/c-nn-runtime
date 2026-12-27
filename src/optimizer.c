#include "nn/nn_optimizer.h"

#include <string.h>

int NN_CALL nn_sgd_step(nn_graph_t* g, const nn_sgd_t* optimizer) {
    nn_param_view_t* params = NULL;
    int i, j, k, count = 0;
    if (!g || !optimizer || optimizer->learning_rate < 0.0f) return NN_ERR_INVALID_ARGUMENT;
    if (!nn_graph_is_frozen(g)) return NN_ERR_NOT_FROZEN;
    for (i = 0; i < nn_graph_node_count(g); ++i) {
        void* ctx = nn_graph_node_context(g, i);
        for (k = 0; k < i; ++k) {
            if (nn_graph_node_context(g, k) == ctx) break;
        }
        if (k < i) continue; /* shared parameter owner is updated once */
        if (nn_graph_node_get_params(g, i, &params, &count) != NN_OK) return NN_ERR_STATE;
        for (j = 0; j < count; ++j) {
            size_t p;
            if (!params[j].param.data || !params[j].grad.data ||
                params[j].param.size != params[j].grad.size) return NN_ERR_STATE;
            for (p = 0; p < params[j].param.size; ++p) {
                params[j].param.data[p] -= optimizer->learning_rate * params[j].grad.data[p];
            }
        }
    }
    return NN_OK;
}
