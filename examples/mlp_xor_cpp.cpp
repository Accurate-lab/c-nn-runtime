#include "cnn/runtime.hpp"
#include "nn/nn_loss.h"

#include <array>
#include <iostream>
#include <memory>
#include <string>

static nn_op_init_desc_t fc_desc(uint32_t code, uint32_t seed, int in_dim, int out_dim) {
    nn_op_init_desc_t d{};
    d.op_code = code;
    d.seed = seed;
    d.nattrs = 2;
    d.attrs[0] = in_dim;
    d.attrs[1] = out_dim;
    return d;
}

int main(int argc, char** argv) {
    const char* config = argc > 1 ? argv[1] : "registry.json";
    const bool use_adam = argc > 2 && std::string(argv[2]) == "adam";
    try {
        cnn::Runtime runtime(config);
        const auto& fc = runtime.op("fc");
        const auto& relu = runtime.op("relu");
        const int fc_code = runtime.find("fc");
        const int relu_code = runtime.find("relu");
        cnn::Graph graph(4, runtime);

        std::array<float, 8> x = {0, 0, 0, 1, 1, 0, 1, 1};
        std::array<float, 32> pre{}, hidden{};
        std::array<float, 8> logits{}, grad{};
        std::array<int, 4> labels = {0, 1, 1, 0};
        nn_tensor_t tx = nn_tensor_make(x.data(), 2, 4, 2, 0, 0);
        nn_tensor_t tpre = nn_tensor_make(pre.data(), 2, 4, 8, 0, 0);
        nn_tensor_t thid = nn_tensor_make(hidden.data(), 2, 4, 8, 0, 0);
        nn_tensor_t tlogits = nn_tensor_make(logits.data(), 2, 4, 2, 0, 0);
        nn_tensor_t tgrad = nn_tensor_make(grad.data(), 2, 4, 2, 0, 0);

        void* fc1 = nullptr;
        void* act = nullptr;
        void* fc2 = nullptr;
        auto d1 = fc_desc((uint32_t)fc_code, 101u, 2, 8);
        auto d2 = fc_desc((uint32_t)fc_code, 202u, 8, 2);
        nn_op_init_desc_t dr{};
        dr.op_code = (uint32_t)relu_code;
        cnn::check(fc.init(&fc1, &d1), "fc1 init");
        cnn::check(relu.init(&act, &dr), "relu init");
        cnn::check(fc.init(&fc2, &d2), "fc2 init");
        // Graph takes ownership after a successful push. In this example all pushes succeed.
        cnn::check(fc.forward(fc1, &tx, &tpre, graph.native()), "fc1 forward");
        cnn::check(relu.forward(act, &tpre, &thid, graph.native()), "relu forward");
        cnn::check(fc.forward(fc2, &thid, &tlogits, graph.native()), "fc2 forward");
        graph.freeze();
        graph.training(true);
        std::unique_ptr<cnn::Adam> adam;
        if (use_adam) adam = std::make_unique<cnn::Adam>(graph, 0.01f);

        float loss = 0.0f;
        for (int epoch = 0; epoch < 4000; ++epoch) {
            graph.zero_grad();
            graph.forward();
            cnn::check(nn_softmax_cross_entropy(logits.data(), labels.data(), 4, 2, &loss, grad.data()),
                       "softmax_cross_entropy");
            graph.backward(tgrad);
            if (adam) adam->step();
            else cnn::sgd_step(graph, 0.1f);
        }
        graph.forward();
        cnn::check(nn_softmax_cross_entropy(logits.data(), labels.data(), 4, 2, &loss, nullptr), "evaluate loss");
        std::cout << "C++20 RAII facade (" << (adam ? "Adam lr=0.01" : "SGD lr=0.1") << "): final_loss=" << loss << " predictions=";
        int correct = 0;
        for (int n = 0; n < 4; ++n) {
            int prediction = logits[(size_t)n * 2 + 1] > logits[(size_t)n * 2] ? 1 : 0;
            correct += prediction == labels[(size_t)n];
            std::cout << prediction << (n == 3 ? "\n" : ",");
        }
        std::cout << "correct=" << correct << "/4 nodes=" << graph.node_count() << "\n";
        return correct == 4 ? 0 : 1;
    } catch (const cnn::Error& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
