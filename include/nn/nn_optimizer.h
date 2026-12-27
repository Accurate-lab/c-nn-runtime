#ifndef NN_OPTIMIZER_H
#define NN_OPTIMIZER_H

#include "nn_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nn_sgd {
    float learning_rate;
} nn_sgd_t;

NN_API int NN_CALL nn_sgd_step(nn_graph_t* g, const nn_sgd_t* optimizer);

typedef struct nn_adam nn_adam_t;

typedef struct nn_adam_config {
    float learning_rate;
    float beta1;
    float beta2;
    float epsilon;
} nn_adam_config_t;

/* Creates per-parameter exp_avg / exp_avg_sq state for a frozen graph. */
NN_API int NN_CALL nn_adam_create(nn_adam_t** out, const nn_graph_t* g,
                                 const nn_adam_config_t* config);
NN_API int NN_CALL nn_adam_step(nn_adam_t* optimizer);
NN_API void NN_CALL nn_adam_destroy(nn_adam_t* optimizer);
NN_API int NN_CALL nn_adam_timestep(const nn_adam_t* optimizer);

#ifdef __cplusplus
}
#endif

#endif
