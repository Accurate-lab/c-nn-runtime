/* Evaluate the PyTorch-trained CNN with the self-developed runtime.
   Architecture: Conv32 -> ReLU -> Pool -> Conv64 -> ReLU -> Pool
                 -> Flatten -> Dropout(eval) -> FC10. */
#include "cnn/runtime.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Images { uint32_t count = 0; std::vector<uint8_t> data; };
struct Labels { uint32_t count = 0; std::vector<uint8_t> data; };

static uint32_t be32(FILE* f) {
    unsigned char b[4];
    if (std::fread(b, 1, 4, f) != 4) throw std::runtime_error("unexpected EOF");
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | b[3];
}
static Images load_images(const std::filesystem::path& p) {
    FILE* f = std::fopen(p.string().c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + p.string());
    try {
        if (be32(f) != 2051u) throw std::runtime_error("bad image magic");
        Images out; out.count = be32(f); uint32_t rows = be32(f), cols = be32(f);
        if (rows != 28 || cols != 28) throw std::runtime_error("expected 28x28");
        out.data.resize((size_t)out.count * 784);
        if (std::fread(out.data.data(), 1, out.data.size(), f) != out.data.size()) throw std::runtime_error("truncated images");
        std::fclose(f); return out;
    } catch (...) { std::fclose(f); throw; }
}
static Labels load_labels(const std::filesystem::path& p) {
    FILE* f = std::fopen(p.string().c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + p.string());
    try {
        if (be32(f) != 2049u) throw std::runtime_error("bad label magic");
        Labels out; out.count = be32(f); out.data.resize(out.count);
        if (std::fread(out.data.data(), 1, out.data.size(), f) != out.data.size()) throw std::runtime_error("truncated labels");
        std::fclose(f); return out;
    } catch (...) { std::fclose(f); throw; }
}
static nn_op_init_desc_t make_desc(uint32_t code, uint32_t seed, int nattrs, int a, int b, int c) {
    nn_op_init_desc_t d{};
    d.op_code = code; d.seed = seed; d.nattrs = nattrs;
    d.attrs[0] = a; d.attrs[1] = b; d.attrs[2] = c;
    return d;
}
static nn_tensor_t make2(std::vector<float>& v, int d0, int d1) {
    return nn_tensor_make(v.data(), 2, d0, d1, 0, 0);
}
static nn_tensor_t make4(std::vector<float>& v, int d0, int d1, int d2, int d3) {
    return nn_tensor_make(v.data(), 4, d0, d1, d2, d3);
}

int main(int argc, char** argv) {
    std::filesystem::path registry = "registry.json";
    std::filesystem::path data_dir = "data/MNIST/raw";
    std::filesystem::path checkpoint = "reference/cnn_baseline.nnckpt";
    std::filesystem::path logits_out;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--registry" && i + 1 < argc) registry = argv[++i];
        else if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--checkpoint" && i + 1 < argc) checkpoint = argv[++i];
        else if (a == "--logits-out" && i + 1 < argc) logits_out = argv[++i];
        else { std::cerr << "usage: cnn_mnist_eval [--registry FILE] [--data-dir DIR] [--checkpoint FILE] [--logits-out FILE]\n"; return 2; }
    }
    constexpr int B = 100, IN_C = 1, IN_H = 28, IN_W = 28;
    constexpr int C1 = 32, H1 = 26, W1 = 26;
    constexpr int P1C = 32, P1H = 13, P1W = 13;
    constexpr int C2 = 64, H2 = 11, W2 = 11;
    constexpr int P2C = 64, P2H = 5, P2W = 5, FEATURES = 1600, CLASSES = 10;
    try {
        Images images = load_images(data_dir / "t10k-images.idx3-ubyte");
        Labels labels = load_labels(data_dir / "t10k-labels.idx1-ubyte");
        if (images.count != 10000 || labels.count != 10000) throw std::runtime_error("expected 10,000 test samples");
        cnn::Runtime runtime(registry);
        const auto& conv = runtime.op("conv2d");
        const auto& pool = runtime.op("maxpool2d");
        const auto& relu = runtime.op("relu");
        const auto& flatten = runtime.op("flatten");
        const auto& dropout = runtime.op("dropout");
        const auto& fc = runtime.op("fc");
        const uint32_t c_conv = (uint32_t)runtime.find("conv2d");
        const uint32_t c_pool = (uint32_t)runtime.find("maxpool2d");
        const uint32_t c_relu = (uint32_t)runtime.find("relu");
        const uint32_t c_flat = (uint32_t)runtime.find("flatten");
        const uint32_t c_drop = (uint32_t)runtime.find("dropout");
        const uint32_t c_fc = (uint32_t)runtime.find("fc");
        cnn::Graph graph(12, runtime);

        /* Model data buffers; all have fixed shapes for batch=100. */
        std::vector<float> x((size_t)B * IN_C * IN_H * IN_W);
        std::vector<float> h1((size_t)B * C1 * H1 * W1), a1(h1.size()), p1((size_t)B * P1C * P1H * P1W);
        std::vector<float> h2((size_t)B * C2 * H2 * W2), a2(h2.size()), p2((size_t)B * P2C * P2H * P2W);
        std::vector<float> flat((size_t)B * FEATURES), dropped(flat.size()), logits((size_t)B * CLASSES);
        nn_tensor_t tx = make4(x, B, IN_C, IN_H, IN_W);
        nn_tensor_t th1 = make4(h1, B, C1, H1, W1);
        nn_tensor_t ta1 = make4(a1, B, C1, H1, W1);
        nn_tensor_t tp1 = make4(p1, B, P1C, P1H, P1W);
        nn_tensor_t th2 = make4(h2, B, C2, H2, W2);
        nn_tensor_t ta2 = make4(a2, B, C2, H2, W2);
        nn_tensor_t tp2 = make4(p2, B, P2C, P2H, P2W);
        nn_tensor_t tflat = make2(flat, B, FEATURES);
        nn_tensor_t tdrop = make2(dropped, B, FEATURES);
        nn_tensor_t tlogits = make2(logits, B, CLASSES);

        auto dc1 = make_desc(c_conv, 101u, 3, 1, 32, 3);
        auto dc2 = make_desc(c_conv, 202u, 3, 32, 64, 3);
        auto dp1 = make_desc(c_pool, 0u, 1, 2, 0, 0);
        auto dp2 = make_desc(c_pool, 0u, 1, 2, 0, 0);
        auto dr1 = make_desc(c_relu, 0u, 0, 0, 0, 0);
        auto dr2 = make_desc(c_relu, 0u, 0, 0, 0, 0);
        auto dflat = make_desc(c_flat, 0u, 0, 0, 0, 0);
        auto ddrop = make_desc(c_drop, 777u, 0, 0, 0, 0);
        auto dfc = make_desc(c_fc, 303u, 2, FEATURES, CLASSES, 0);
        void *c1 = nullptr, *r1 = nullptr, *p1c = nullptr, *c2 = nullptr, *r2 = nullptr, *p2c = nullptr;
        void *fl = nullptr, *dr = nullptr, *lin = nullptr;
        cnn::check(conv.init(&c1, &dc1), "conv1 init");
        cnn::check(relu.init(&r1, &dr1), "relu1 init");
        cnn::check(pool.init(&p1c, &dp1), "pool1 init");
        cnn::check(conv.init(&c2, &dc2), "conv2 init");
        cnn::check(relu.init(&r2, &dr2), "relu2 init");
        cnn::check(pool.init(&p2c, &dp2), "pool2 init");
        cnn::check(flatten.init(&fl, &dflat), "flatten init");
        cnn::check(dropout.init(&dr, &ddrop), "dropout init");
        cnn::check(fc.init(&lin, &dfc), "fc init");
        /* Calls before freeze record nodes 0..8 while computing a first pass. */
        cnn::check(conv.forward(c1, &tx, &th1, graph.native()), "conv1 forward");
        cnn::check(relu.forward(r1, &th1, &ta1, graph.native()), "relu1 forward");
        cnn::check(pool.forward(p1c, &ta1, &tp1, graph.native()), "pool1 forward");
        cnn::check(conv.forward(c2, &tp1, &th2, graph.native()), "conv2 forward");
        cnn::check(relu.forward(r2, &th2, &ta2, graph.native()), "relu2 forward");
        cnn::check(pool.forward(p2c, &ta2, &tp2, graph.native()), "pool2 forward");
        cnn::check(flatten.forward(fl, &tp2, &tflat, graph.native()), "flatten forward");
        cnn::check(dropout.forward(dr, &tflat, &tdrop, graph.native()), "dropout forward");
        cnn::check(fc.forward(lin, &tdrop, &tlogits, graph.native()), "fc forward");
        graph.freeze();
        graph.training(false); /* deterministic inference: Dropout is identity */
        cnn::load_checkpoint(graph, checkpoint);
        std::cout << "Graph nodes=" << graph.node_count() << " | params=34826 | batch=" << B
                  << " | checkpoint=" << checkpoint.string() << "\n";
        FILE* logits_file = nullptr;
        if (!logits_out.empty()) {
            logits_file = std::fopen(logits_out.string().c_str(), "wb");
            if (!logits_file) throw std::runtime_error("cannot open logits output");
        }
        int correct = 0;
        auto start = std::chrono::steady_clock::now();
        for (int batch = 0; batch < (int)images.count / B; ++batch) {
            for (int n = 0; n < B; ++n) {
                const uint8_t* src = images.data.data() + ((size_t)batch * B + n) * 784;
                for (int k = 0; k < 784; ++k) x[(size_t)n * 784 + k] = (float)src[k] / 255.0f;
            }
            graph.forward();
            for (int n = 0; n < B; ++n) {
                const float* row = logits.data() + (size_t)n * CLASSES;
                int best = 0;
                for (int j = 1; j < CLASSES; ++j) if (row[j] > row[best]) best = j;
                if (best == labels.data[(size_t)batch * B + n]) correct++;
            }
            if (logits_file && std::fwrite(logits.data(), sizeof(float), logits.size(), logits_file) != logits.size()) {
                std::fclose(logits_file); throw std::runtime_error("short write of logits");
            }
        }
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (logits_file) std::fclose(logits_file);
        std::cout << "OFFICIAL_TEST correct=" << correct << "/10000 accuracy=" << (100.0 * correct / 10000.0) << "%\n";
        std::cout << "FORWARD_SECONDS=" << seconds << " AVG_MS_PER_IMAGE=" << (seconds * 1000.0 / 10000.0) << "\n";
        return correct == 9914 ? 0 : 3;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
