#ifndef NN_CONV_PROFILE_H
#define NN_CONV_PROFILE_H

#include "nn/nn_export.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Diagnostic-only, process-global counters for single-graph benchmarking.
   The production training path leaves profiling disabled. */
NN_API void NN_CALL nn_conv2d_profile_enable(int enabled);
NN_API void NN_CALL nn_conv2d_profile_reset(void);
NN_API void NN_CALL nn_conv2d_profile_read(double milliseconds[4], unsigned long long* calls);

#ifdef __cplusplus
}
#endif

#endif
