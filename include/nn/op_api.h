#ifndef NN_OP_API_H
#define NN_OP_API_H

#include "nn_export.h"
#include "nn_types.h"

#define NN_OP_API_VERSION 1u
#define NN_OP_MAX_ATTRS 8

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nn_op_init_desc {
    uint32_t op_code;
    uint32_t seed;
    int nattrs;
    int attrs[NN_OP_MAX_ATTRS];
} nn_op_init_desc_t;

/* Every operator context starts with this header. Runtime fills op_code. */
typedef struct nn_op_context {
    uint32_t op_code;
} nn_op_context_t;

typedef struct nn_param_view {
    const char* name;
    nn_tensor_t param;
    nn_tensor_t grad;
} nn_param_view_t;

typedef struct nn_op_vtable {
    int (NN_CALL *api_version)(void);
    int (NN_CALL *init)(void** ctx, const nn_op_init_desc_t* desc);
    int (NN_CALL *forward)(void* ctx, const nn_tensor_t* in,
                           nn_tensor_t* out, nn_graph_t* g);
    int (NN_CALL *backward)(void* ctx, const nn_tensor_t* grad_out,
                            nn_tensor_t* grad_in, nn_graph_t* g);
    int (NN_CALL *get_params)(void* ctx, nn_param_view_t** params, int* count);
    int (NN_CALL *release)(void* ctx);
} nn_op_vtable_t;

/* Capsule functions exported by each operator DLL. */
NN_API int NN_CALL op_api_version(void);

/* Runtime services used by operators while building or executing a graph. */
int NN_CALL nn_graph_push(nn_graph_t* g, void* ctx,
                         const nn_tensor_t* in, const nn_tensor_t* out);
int NN_CALL nn_graph_is_frozen(const nn_graph_t* g);
int NN_CALL nn_graph_is_training(const nn_graph_t* g);

#ifdef __cplusplus
}
#endif

#endif
