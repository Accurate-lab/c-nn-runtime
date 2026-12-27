#ifndef NN_TEST_UTIL_H
#define NN_TEST_UTIL_H

#include <stdio.h>

#define TEST_ASSERT(condition)                                                  \
    do {                                                                        \
        if (!(condition)) {                                                     \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
            return 1;                                                           \
        }                                                                       \
    } while (0)

#define RUN_TEST(fn)                                                            \
    do {                                                                        \
        int r_ = fn();                                                          \
        if (r_ != 0) return r_;                                                 \
        printf("PASS %s\n", #fn);                                               \
    } while (0)

#endif
