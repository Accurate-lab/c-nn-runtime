#ifndef NN_CHECKPOINT_H
#define NN_CHECKPOINT_H

#include "nn_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Versioned little-endian binary checkpoint of all trainable parameters. */
NN_API int NN_CALL nn_checkpoint_save(const nn_graph_t* g, const char* path);
NN_API int NN_CALL nn_checkpoint_load(nn_graph_t* g, const char* path);

#ifdef __cplusplus
}
#endif

#endif
