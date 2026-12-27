#ifndef NN_LOSS_H
#define NN_LOSS_H

#include "nn_export.h"
#include "nn_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Mean softmax cross-entropy on logits. grad_logits may be NULL for metrics. */
NN_API int NN_CALL nn_softmax_cross_entropy(const float* logits,
                                           const int* labels,
                                           int batch, int classes,
                                           float* loss_out,
                                           float* grad_logits);

#ifdef __cplusplus
}
#endif

#endif
