#include "nn/nn_arena.h"

#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  include <malloc.h>
#  define NN_ARENA_BASE_ALIGN 64
#endif

static int is_power_of_two(size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

int NN_CALL nn_arena_init(nn_arena_t* arena, size_t capacity) {
    if (!arena || capacity == 0) return NN_ERR_INVALID_ARGUMENT;
    arena->base = NULL;
    arena->capacity = 0;
    arena->offset = 0;
#if defined(_WIN32)
    arena->base = (unsigned char*)_aligned_malloc(capacity, NN_ARENA_BASE_ALIGN);
#else
    if (posix_memalign((void**)&arena->base, 32, capacity) != 0) arena->base = NULL;
#endif
    if (!arena->base) return NN_ERR_OUT_OF_MEMORY;
    arena->capacity = capacity;
    return NN_OK;
}

void NN_CALL nn_arena_destroy(nn_arena_t* arena) {
    if (!arena) return;
#if defined(_WIN32)
    if (arena->base) _aligned_free(arena->base);
#else
    free(arena->base);
#endif
    arena->base = NULL;
    arena->capacity = 0;
    arena->offset = 0;
}

int NN_CALL nn_arena_alloc(nn_arena_t* arena, size_t bytes,
                          size_t alignment, void** out) {
    size_t start;
    size_t mask;
    if (!arena || !arena->base || !out || !is_power_of_two(alignment)) {
        return NN_ERR_INVALID_ARGUMENT;
    }
    *out = NULL;
    mask = alignment - 1;
    if (arena->offset > (size_t)-1 - mask) return NN_ERR_CAPACITY;
    start = (arena->offset + mask) & ~mask;
    if (start > arena->capacity || bytes > arena->capacity - start) {
        return NN_ERR_CAPACITY;
    }
    *out = arena->base + start;
    arena->offset = start + bytes;
    return NN_OK;
}

int NN_CALL nn_arena_mark(const nn_arena_t* arena, size_t* mark) {
    if (!arena || !arena->base || !mark) return NN_ERR_INVALID_ARGUMENT;
    *mark = arena->offset;
    return NN_OK;
}

int NN_CALL nn_arena_restore(nn_arena_t* arena, size_t mark) {
    if (!arena || !arena->base) return NN_ERR_INVALID_ARGUMENT;
    if (mark > arena->capacity) return NN_ERR_CAPACITY;
    arena->offset = mark;
    return NN_OK;
}

void NN_CALL nn_arena_reset(nn_arena_t* arena) {
    if (arena) arena->offset = 0;
}
