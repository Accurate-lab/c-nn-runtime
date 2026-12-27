#ifndef NN_ARENA_H
#define NN_ARENA_H

#include "nn_export.h"
#include "nn_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nn_arena {
    unsigned char* base;
    size_t capacity;
    size_t offset;
} nn_arena_t;

NN_API int NN_CALL nn_arena_init(nn_arena_t* arena, size_t capacity);
NN_API void NN_CALL nn_arena_destroy(nn_arena_t* arena);
NN_API int NN_CALL nn_arena_alloc(nn_arena_t* arena, size_t bytes,
                                 size_t alignment, void** out);
NN_API int NN_CALL nn_arena_mark(const nn_arena_t* arena, size_t* mark);
NN_API int NN_CALL nn_arena_restore(nn_arena_t* arena, size_t mark);
NN_API void NN_CALL nn_arena_reset(nn_arena_t* arena);

#ifdef __cplusplus
}
#endif

#endif
