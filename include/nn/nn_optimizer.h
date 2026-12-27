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

#ifdef __cplusplus
}
#endif

#endif
