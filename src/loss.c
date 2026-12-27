#include "nn/nn_loss.h"

#include <math.h>

int NN_CALL nn_softmax_cross_entropy(const float* logits, const int* labels,
                                    int batch, int classes,
                                    float* loss_out, float* grad_logits) {
    double total_loss = 0.0;
    int n, j;
    if (!logits || !labels || !loss_out || batch <= 0 || classes <= 1) return NN_ERR_INVALID_ARGUMENT;
    for (n = 0; n < batch; ++n) {
        const float* row = logits + (size_t)n * (size_t)classes;
        float maximum = row[0];
        double sum = 0.0;
        if (labels[n] < 0 || labels[n] >= classes) return NN_ERR_INVALID_ARGUMENT;
        for (j = 1; j < classes; ++j) if (row[j] > maximum) maximum = row[j];
        for (j = 0; j < classes; ++j) {
            double e = exp((double)(row[j] - maximum));
            if (grad_logits) grad_logits[(size_t)n * (size_t)classes + (size_t)j] = (float)e;
            sum += e;
        }
        total_loss += (double)(maximum - row[labels[n]]) + log(sum);
        if (grad_logits) {
            float* grad = grad_logits + (size_t)n * (size_t)classes;
            for (j = 0; j < classes; ++j) grad[j] = (float)((double)grad[j] / sum);
            grad[labels[n]] -= 1.0f;
            for (j = 0; j < classes; ++j) grad[j] /= (float)batch;
        }
    }
    *loss_out = (float)(total_loss / (double)batch);
    return NN_OK;
}
