#ifndef NN_REGISTRY_H
#define NN_REGISTRY_H

#include "nn_export.h"
#include "nn_types.h"
#include "op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nn_runtime nn_runtime_t;

NN_API int NN_CALL nn_runtime_load(nn_runtime_t** out, const char* registry_path);
NN_API void NN_CALL nn_runtime_destroy(nn_runtime_t* runtime);
NN_API int NN_CALL nn_runtime_count(const nn_runtime_t* runtime);
NN_API const char* NN_CALL nn_runtime_name(const nn_runtime_t* runtime, int index);
NN_API int NN_CALL nn_runtime_find(const nn_runtime_t* runtime, const char* name);
NN_API const nn_op_vtable_t* NN_CALL nn_runtime_table(const nn_runtime_t* runtime, int* count);

#ifdef __cplusplus
}
#endif

#endif
