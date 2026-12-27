#include "nn/nn_arena.h"
#include "test_util.h"

#include <stdint.h>

static int test_alignment_and_non_overlap(void) {
    nn_arena_t a;
    unsigned char* p = NULL;
    void* x = NULL;
    void* y = NULL;
    TEST_ASSERT(nn_arena_init(&a, 4096) == NN_OK);
    TEST_ASSERT(((uintptr_t)a.base % 64u) == 0);
    TEST_ASSERT(nn_arena_alloc(&a, 1, 32, &x) == NN_OK);
    TEST_ASSERT(((uintptr_t)x % 32u) == 0);
    TEST_ASSERT(nn_arena_alloc(&a, 13, 1, &y) == NN_OK);
    TEST_ASSERT((unsigned char*)y >= (unsigned char*)x + 1);
    TEST_ASSERT(nn_arena_alloc(&a, 64, 64, &p) == NN_OK);
    TEST_ASSERT(((uintptr_t)p % 64u) == 0);
    TEST_ASSERT((unsigned char*)p >= (unsigned char*)y + 13);
    nn_arena_destroy(&a);
    return 0;
}

static int test_overflow_does_not_move_offset(void) {
    nn_arena_t a;
    void* x = NULL;
    size_t before;
    TEST_ASSERT(nn_arena_init(&a, 128) == NN_OK);
    TEST_ASSERT(nn_arena_alloc(&a, 64, 32, &x) == NN_OK);
    before = a.offset;
    TEST_ASSERT(nn_arena_alloc(&a, 65, 32, &x) == NN_ERR_CAPACITY);
    TEST_ASSERT(x == NULL);
    TEST_ASSERT(a.offset == before);
    TEST_ASSERT(nn_arena_alloc(&a, (size_t)-1, 32, &x) == NN_ERR_CAPACITY);
    TEST_ASSERT(nn_arena_alloc(&a, 8, 3, &x) == NN_ERR_INVALID_ARGUMENT);
    nn_arena_destroy(&a);
    return 0;
}

static int test_mark_restore_and_reset(void) {
    nn_arena_t a;
    void* keep = NULL;
    void* scratch = NULL;
    void* again = NULL;
    size_t mark = 0;
    TEST_ASSERT(nn_arena_init(&a, 512) == NN_OK);
    TEST_ASSERT(nn_arena_alloc(&a, 32, 32, &keep) == NN_OK);
    TEST_ASSERT(nn_arena_mark(&a, &mark) == NN_OK);
    TEST_ASSERT(nn_arena_alloc(&a, 200, 32, &scratch) == NN_OK);
    TEST_ASSERT(nn_arena_restore(&a, mark) == NN_OK);
    TEST_ASSERT(nn_arena_alloc(&a, 200, 32, &again) == NN_OK);
    TEST_ASSERT(again == scratch);
    TEST_ASSERT(nn_arena_restore(&a, 999u) == NN_ERR_CAPACITY);
    nn_arena_reset(&a);
    TEST_ASSERT(a.offset == 0);
    nn_arena_destroy(&a);
    return 0;
}

static int test_invalid_arguments(void) {
    nn_arena_t a = {0};
    void* p = NULL;
    size_t mark = 0;
    TEST_ASSERT(nn_arena_init(NULL, 32) == NN_ERR_INVALID_ARGUMENT);
    TEST_ASSERT(nn_arena_init(&a, 0) == NN_ERR_INVALID_ARGUMENT);
    TEST_ASSERT(nn_arena_alloc(NULL, 4, 4, &p) == NN_ERR_INVALID_ARGUMENT);
    TEST_ASSERT(nn_arena_mark(NULL, &mark) == NN_ERR_INVALID_ARGUMENT);
    TEST_ASSERT(nn_arena_restore(NULL, 0) == NN_ERR_INVALID_ARGUMENT);
    nn_arena_destroy(NULL);
    return 0;
}

int main(void) {
    RUN_TEST(test_alignment_and_non_overlap);
    RUN_TEST(test_overflow_does_not_move_offset);
    RUN_TEST(test_mark_restore_and_reset);
    RUN_TEST(test_invalid_arguments);
    printf("ALL ARENA TESTS PASSED\n");
    return 0;
}
