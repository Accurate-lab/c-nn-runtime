/* Reproduce the original freshman MLP with the new runtime:
   784 -> 114 (ReLU) -> 10, small uniform init, bias 0.1, one-sample SGD.
   This is a regression/comparison experiment, not the CNN. */
#include "cnn/runtime.hpp"
#include "nn/nn_loss.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct IdxImages {
    uint32_t count = 0, rows = 0, cols = 0;
    std::vector<uint8_t> data;
};
struct IdxLabels {
    uint32_t count = 0;
    std::vector<uint8_t> data;
};

static uint32_t read_be32(FILE* f) {
    unsigned char b[4];
    if (std::fread(b, 1, 4, f) != 4) throw std::runtime_error("unexpected end of IDX file");
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | b[3];
}

static IdxImages load_images(const std::filesystem::path& p) {
    FILE* f = std::fopen(p.string().c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open image file: " + p.string());
    IdxImages out;
    try {
        if (read_be32(f) != 2051u) throw std::runtime_error("bad image magic");
        out.count = read_be32(f);
        out.rows = read_be32(f);
        out.cols = read_be32(f);
        const size_t bytes = (size_t)out.count * out.rows * out.cols;
        if (out.rows != 28 || out.cols != 28) throw std::runtime_error("expected 28x28 images");
        out.data.resize(bytes);
        if (std::fread(out.data.data(), 1, bytes, f) != bytes) throw std::runtime_error("truncated images");
        std::fclose(f);
        return out;
    } catch (...) {
        std::fclose(f);
        throw;
    }
}

static IdxLabels load_labels(const std::filesystem::path& p) {
    FILE* f = std::fopen(p.string().c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open label file: " + p.string());
    IdxLabels out;
    try {
        if (read_be32(f) != 2049u) throw std::runtime_error("bad label magic");
        out.count = read_be32(f);
        out.data.resize(out.count);
        if (std::fread(out.data.data(), 1, out.count, f) != out.count) throw std::runtime_error("truncated labels");
        std::fclose(f);
        return out;
    } catch (...) {
        std::fclose(f);
        throw;
    }
}

static uint32_t next_random(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float small_uniform(uint32_t& state, float scale) {
    float unit = (float)(next_random(state) >> 8) * (1.0f / 16777216.0f);
    return (unit * 2.0f - 1.0f) * scale;
}

int main(int argc, char** argv) {
    std::filesystem::path data_dir = "data/MNIST/raw";
    std::filesystem::path registry = "registry.json";
    uint32_t seed = 20261227u;
    float learning_rate = 0.01f;
    int epochs = 1;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (arg == "--registry" && i + 1 < argc) registry = argv[++i];
        else if (arg == "--seed" && i + 1 < argc) seed = (uint32_t)std::stoul(argv[++i]);
        else if (arg == "--lr" && i + 1 < argc) learning_rate = std::stof(argv[++i]);
        else if (arg == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else { std::cerr << "usage: mlp_mnist [--data-dir DIR] [--registry FILE] [--seed N] [--lr X] [--epochs N]\n"; return 2; }
    }
    try {
        std::cout << "Loading MNIST IDX from " << data_dir << "\n";
        IdxImages train_images = load_images(data_dir / "train-images.idx3-ubyte");
        IdxLabels train_labels = load_labels(data_dir / "train-labels.idx1-ubyte");
        IdxImages test_images = load_images(data_dir / "t10k-images.idx3-ubyte");
        IdxLabels test_labels = load_labels(data_dir / "t10k-labels.idx1-ubyte");
        if (train_images.count != 60000 || train_labels.count != 60000 ||
            test_images.count != 10000 || test_labels.count != 10000) {
            throw std::runtime_error("unexpected MNIST counts");
        }
        constexpr int IN = 784, HIDDEN = 114, CLASSES = 10, TRAIN = 55000, HOLDOUT = 5000;
        cnn::Runtime runtime(registry);
        const auto& fc = runtime.op("fc");
        const auto& relu = runtime.op("relu");
        const int fc_code = runtime.find("fc");
        const int relu_code = runtime.find("relu");
        cnn::Graph graph(3, runtime);
        nn_op_init_desc_t d1{}, d2{}, dr{};
        d1.op_code = (uint32_t)fc_code; d1.seed = 1u; d1.nattrs = 2; d1.attrs[0] = IN; d1.attrs[1] = HIDDEN;
        d2.op_code = (uint32_t)fc_code; d2.seed = 2u; d2.nattrs = 2; d2.attrs[0] = HIDDEN; d2.attrs[1] = CLASSES;
        dr.op_code = (uint32_t)relu_code;
        void* fc1 = nullptr; void* act = nullptr; void* fc2 = nullptr;
        cnn::check(fc.init(&fc1, &d1), "fc1 init");
        cnn::check(relu.init(&act, &dr), "relu init");
        cnn::check(fc.init(&fc2, &d2), "fc2 init");
        /* Match the original initialization distribution: U(-0.01, 0.01), bias 0.1. */
        nn_param_view_t* p1 = nullptr; nn_param_view_t* p2 = nullptr;
        int n1 = 0, n2 = 0;
        cnn::check(fc.get_params(fc1, &p1, &n1), "fc1 params");
        cnn::check(fc.get_params(fc2, &p2, &n2), "fc2 params");
        uint32_t rng1 = seed ? seed : 1u, rng2 = rng1 ^ 0x9E3779B9u;
        if (!rng2) rng2 = 1u;
        for (size_t i = 0; i < p1[0].param.size; ++i) p1[0].param.data[i] = small_uniform(rng1, 0.01f);
        for (size_t i = 0; i < p1[1].param.size; ++i) p1[1].param.data[i] = 0.1f;
        for (size_t i = 0; i < p2[0].param.size; ++i) p2[0].param.data[i] = small_uniform(rng2, 0.01f);
        for (size_t i = 0; i < p2[1].param.size; ++i) p2[1].param.data[i] = 0.1f;

        std::vector<float> x(IN), pre(HIDDEN), hidden(HIDDEN), logits(CLASSES), grad(CLASSES);
        nn_tensor_t tx = nn_tensor_make(x.data(), 2, 1, IN, 0, 0);
        nn_tensor_t tpre = nn_tensor_make(pre.data(), 2, 1, HIDDEN, 0, 0);
        nn_tensor_t thid = nn_tensor_make(hidden.data(), 2, 1, HIDDEN, 0, 0);
        nn_tensor_t tlogits = nn_tensor_make(logits.data(), 2, 1, CLASSES, 0, 0);
        nn_tensor_t tgrad = nn_tensor_make(grad.data(), 2, 1, CLASSES, 0, 0);
        cnn::check(fc.forward(fc1, &tx, &tpre, graph.native()), "fc1 forward");
        cnn::check(relu.forward(act, &tpre, &thid, graph.native()), "relu forward");
        cnn::check(fc.forward(fc2, &thid, &tlogits, graph.native()), "fc2 forward");
        graph.freeze();
        graph.training(true);

        const size_t parameter_count = p1[0].param.size + p1[1].param.size + p2[0].param.size + p2[1].param.size;
        std::cout << "Model: FC(784->114) -> ReLU -> FC(114->10), trainable params=" << parameter_count << "\n";
        std::cout << "Init: U(-0.01,0.01), biases=0.1, seeds=" << seed << "/" << rng2
                  << " | optimizer=SGD lr=" << learning_rate << " batch=1 epochs=" << epochs << "\n";
        std::cout << "Train=" << TRAIN << " holdout=" << HOLDOUT << " official_test=" << test_images.count << "\n";
        float running_loss = 0.0f;
        const auto train_start = std::chrono::steady_clock::now();
        for (int epoch = 0; epoch < epochs; ++epoch) {
            for (int i = 0; i < TRAIN; ++i) {
                const uint8_t* image = train_images.data.data() + (size_t)i * IN;
                for (int k = 0; k < IN; ++k) x[(size_t)k] = (float)image[k] / 255.0f;
                graph.zero_grad();
                graph.forward();
                int label = (int)train_labels.data[(size_t)i];
                cnn::check(nn_softmax_cross_entropy(logits.data(), &label, 1, CLASSES, &running_loss, grad.data()), "loss");
                graph.backward(tgrad);
                cnn::sgd_step(graph, learning_rate);
            }
        }
        const double train_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - train_start).count();
        auto evaluate = [&](const IdxImages& images, const IdxLabels& labels, int start, int count) {
            int correct = 0;
            double loss_sum = 0.0;
            for (int i = start; i < start + count; ++i) {
                const uint8_t* image = images.data.data() + (size_t)i * IN;
                for (int k = 0; k < IN; ++k) x[(size_t)k] = (float)image[k] / 255.0f;
                graph.forward();
                int label = (int)labels.data[(size_t)i];
                float sample_loss = 0.0f;
                cnn::check(nn_softmax_cross_entropy(logits.data(), &label, 1, CLASSES, &sample_loss, nullptr), "eval loss");
                loss_sum += sample_loss;
                int best = 0;
                for (int j = 1; j < CLASSES; ++j) if (logits[(size_t)j] > logits[(size_t)best]) best = j;
                if (best == label) correct++;
            }
            return std::pair<int, double>{correct, loss_sum / count};
        };
        const auto eval_start = std::chrono::steady_clock::now();
        auto holdout = evaluate(train_images, train_labels, TRAIN, HOLDOUT);
        double eval_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - eval_start).count();
        std::cout.precision(7);
        std::cout << "TRAIN_SECONDS=" << std::fixed << train_seconds
                  << " EVAL_SECONDS=" << eval_seconds << " last_train_loss=" << running_loss << "\n";
        std::cout << "HOLDOUT correct=" << holdout.first << "/" << HOLDOUT
                  << " accuracy=" << std::fixed << (100.0 * holdout.first / HOLDOUT)
                  << "% loss=" << holdout.second << "\n";
        auto official = evaluate(test_images, test_labels, 0, (int)test_images.count);
        std::cout << "OFFICIAL_TEST correct=" << official.first << "/" << test_images.count
                  << " accuracy=" << (100.0 * official.first / test_images.count)
                  << "% loss=" << official.second << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
