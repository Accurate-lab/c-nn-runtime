#include "nn/nn_optimizer.h"

#include <math.h>
#include <stdlib.h>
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

typedef struct nn_adam_entry {
    float* param;
    float* grad;
    float* exp_avg;
    float* exp_avg_sq;
    size_t count;
} nn_adam_entry_t;

struct nn_adam {
    nn_adam_config_t config;
    int timestep;
    int entry_count;
    nn_adam_entry_t* entries;
};

static int is_first_context(const nn_graph_t* g, int node_index) {
    int i;
    void* ctx = nn_graph_node_context(g, node_index);
    for (i = 0; i < node_index; ++i) {
        if (nn_graph_node_context(g, i) == ctx) return 0;
    }
    return 1;
}

int NN_CALL nn_adam_create(nn_adam_t** out, const nn_graph_t* g,
                          const nn_adam_config_t* config) {
    nn_adam_t* optimizer;
    int i, j, entry_count = 0, next = 0;
    if (!out || !g || !config) return NN_ERR_INVALID_ARGUMENT;
    *out = NULL;
    if (!nn_graph_is_frozen(g)) return NN_ERR_NOT_FROZEN;
    if (!(config->learning_rate > 0.0f) || !(config->beta1 >= 0.0f && config->beta1 < 1.0f) ||
        !(config->beta2 >= 0.0f && config->beta2 < 1.0f) || !(config->epsilon > 0.0f)) {
        return NN_ERR_INVALID_ARGUMENT;
    }
    for (i = 0; i < nn_graph_node_count(g); ++i) {
        nn_param_view_t* params = NULL;
        int count = 0;
        if (!is_first_context(g, i)) continue;
        if (nn_graph_node_get_params(g, i, &params, &count) != NN_OK) return NN_ERR_STATE;
        entry_count += count;
    }
    optimizer = (nn_adam_t*)calloc(1, sizeof(*optimizer));
    if (!optimizer) return NN_ERR_OUT_OF_MEMORY;
    optimizer->config = *config;
    optimizer->entry_count = entry_count;
    if (entry_count > 0) {
        optimizer->entries = (nn_adam_entry_t*)calloc((size_t)entry_count, sizeof(*optimizer->entries));
        if (!optimizer->entries) { nn_adam_destroy(optimizer); return NN_ERR_OUT_OF_MEMORY; }
    }
    for (i = 0; i < nn_graph_node_count(g); ++i) {
        nn_param_view_t* params = NULL;
        int count = 0;
        if (!is_first_context(g, i)) continue;
        if (nn_graph_node_get_params(g, i, &params, &count) != NN_OK) {
            nn_adam_destroy(optimizer); return NN_ERR_STATE;
        }
        for (j = 0; j < count; ++j) {
            nn_adam_entry_t* entry = &optimizer->entries[next++];
            if (!params[j].param.data || !params[j].grad.data ||
                params[j].param.size != params[j].grad.size) {
                nn_adam_destroy(optimizer); return NN_ERR_STATE;
            }
            entry->param = params[j].param.data;
            entry->grad = params[j].grad.data;
            entry->count = params[j].param.size;
            entry->exp_avg = (float*)calloc(entry->count, sizeof(float));
            entry->exp_avg_sq = (float*)calloc(entry->count, sizeof(float));
            if (!entry->exp_avg || !entry->exp_avg_sq) {
                nn_adam_destroy(optimizer); return NN_ERR_OUT_OF_MEMORY;
            }
        }
    }
    *out = optimizer;
    return NN_OK;
}

int NN_CALL nn_adam_step(nn_adam_t* optimizer) {
    int i;
    size_t j;
    double bias_correction1, bias_correction2, inverse_sqrt_bc2, step_size;
    double beta1, beta2, one_minus_beta1, one_minus_beta2;
    if (!optimizer) return NN_ERR_INVALID_ARGUMENT;
    optimizer->timestep++;
    beta1 = optimizer->config.beta1;
    beta2 = optimizer->config.beta2;
    one_minus_beta1 = 1.0 - beta1;
    one_minus_beta2 = 1.0 - beta2;
    bias_correction1 = 1.0 - pow(beta1, (double)optimizer->timestep);
    bias_correction2 = 1.0 - pow(beta2, (double)optimizer->timestep);
    step_size = (double)optimizer->config.learning_rate / bias_correction1;
    inverse_sqrt_bc2 = 1.0 / sqrt(bias_correction2);
    for (i = 0; i < optimizer->entry_count; ++i) {
        nn_adam_entry_t* entry = &optimizer->entries[i];
        if (!entry->param || !entry->grad || !entry->exp_avg || !entry->exp_avg_sq) {
            return NN_ERR_STATE;
        }
        for (j = 0; j < entry->count; ++j) {
            double g = entry->grad[j];
            double m = beta1 * entry->exp_avg[j] + one_minus_beta1 * g;
            double v = beta2 * entry->exp_avg_sq[j] + one_minus_beta2 * g * g;
            double denom;
            entry->exp_avg[j] = (float)m;
            entry->exp_avg_sq[j] = (float)v;
            denom = sqrt(v) * inverse_sqrt_bc2 + (double)optimizer->config.epsilon;
            entry->param[j] -= (float)(step_size * m / denom);
        }
    }
    return NN_OK;
}

int NN_CALL nn_adam_timestep(const nn_adam_t* optimizer) {
    return optimizer ? optimizer->timestep : 0;
}

void NN_CALL nn_adam_destroy(nn_adam_t* optimizer) {
    int i;
    if (!optimizer) return;
    if (optimizer->entries) {
        for (i = 0; i < optimizer->entry_count; ++i) {
            free(optimizer->entries[i].exp_avg);
            free(optimizer->entries[i].exp_avg_sq);
        }
        free(optimizer->entries);
    }
    free(optimizer);
}
