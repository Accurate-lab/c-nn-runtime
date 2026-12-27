#ifndef NN_GRAPH_H
#define NN_GRAPH_H

#include "nn_arena.h"
#include "nn_types.h"
#include "op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nn_graph nn_graph_t;

NN_API int NN_CALL nn_graph_create(nn_graph_t** out, int capacity,
                                  const nn_op_vtable_t* table, int op_count);
NN_API void NN_CALL nn_graph_destroy(nn_graph_t* g);
NN_API int NN_CALL nn_graph_push(nn_graph_t* g, void* ctx,
                                const nn_tensor_t* in, const nn_tensor_t* out);
NN_API int NN_CALL nn_graph_freeze(nn_graph_t* g);
NN_API int NN_CALL nn_graph_forward(nn_graph_t* g);
NN_API int NN_CALL nn_graph_backward(nn_graph_t* g, const nn_tensor_t* grad_out);
NN_API int NN_CALL nn_graph_zero_grad(nn_graph_t* g);
NN_API int NN_CALL nn_graph_is_frozen(const nn_graph_t* g);
NN_API int NN_CALL nn_graph_is_training(const nn_graph_t* g);
NN_API int NN_CALL nn_graph_set_training(nn_graph_t* g, int enabled);
NN_API int NN_CALL nn_graph_node_count(const nn_graph_t* g);
NN_API int NN_CALL nn_graph_capacity(const nn_graph_t* g);
NN_API size_t NN_CALL nn_graph_arena_bytes(const nn_graph_t* g);
NN_API void* NN_CALL nn_graph_node_context(const nn_graph_t* g, int index);
NN_API int NN_CALL nn_graph_node_get_params(const nn_graph_t* g, int index,
                                           nn_param_view_t** params, int* count);

#ifdef __cplusplus
}
#endif

#endif
