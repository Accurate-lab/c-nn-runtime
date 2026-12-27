#ifndef CNN_RUNTIME_HPP
#define CNN_RUNTIME_HPP

#include "nn/nn_graph.h"
#include "nn/nn_checkpoint.h"
#include "nn/nn_optimizer.h"
#include "nn/nn_registry.h"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace cnn {

class Error : public std::runtime_error {
public:
    Error(int code, const std::string& what) : std::runtime_error(what), code_(code) {}
    int code() const noexcept { return code_; }
private:
    int code_;
};

inline void check(int status, std::string_view operation) {
    if (status == NN_OK) return;
    throw Error(status, std::string(operation) + " failed (code " + std::to_string(status) + ")");
}

/* Non-owning C ABI view with RAII. */
class Runtime {
public:
    explicit Runtime(const std::filesystem::path& registry) : handle_(nullptr) {
        check(nn_runtime_load(&handle_, registry.string().c_str()), "nn_runtime_load");
    }
    ~Runtime() { nn_runtime_destroy(handle_); }
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    Runtime(Runtime&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Runtime& operator=(Runtime&& other) noexcept {
        if (this != &other) {
            nn_runtime_destroy(handle_);
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    int count() const noexcept { return nn_runtime_count(handle_); }
    int find(std::string_view name) const {
        std::string owned(name);
        int code = nn_runtime_find(handle_, owned.c_str());
        if (code < 0) throw Error(code, "operator not found: " + owned);
        return code;
    }
    const nn_op_vtable_t* table(int* count_out = nullptr) const noexcept {
        return nn_runtime_table(handle_, count_out);
    }
    const nn_op_vtable_t& op(const char* name) const {
        int code = find(name);
        return table()[code];
    }
    nn_runtime_t* native() const noexcept { return handle_; }
private:
    nn_runtime_t* handle_;
};

/* Owns the graph and the operator contexts of every pushed node.
   The referenced Runtime's vtable must outlive this Graph. */
class Graph {
public:
    Graph(int capacity, const Runtime& runtime) : handle_(nullptr) {
        int count = 0;
        const nn_op_vtable_t* ops = runtime.table(&count);
        check(nn_graph_create(&handle_, capacity, ops, count), "nn_graph_create");
    }
    ~Graph() { nn_graph_destroy(handle_); }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    Graph(Graph&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    void freeze() { check(nn_graph_freeze(handle_), "nn_graph_freeze"); }
    void forward() { check(nn_graph_forward(handle_), "nn_graph_forward"); }
    void backward(const nn_tensor_t& grad_out) { check(nn_graph_backward(handle_, &grad_out), "nn_graph_backward"); }
    void zero_grad() { check(nn_graph_zero_grad(handle_), "nn_graph_zero_grad"); }
    void training(bool enabled) { check(nn_graph_set_training(handle_, enabled ? 1 : 0), "nn_graph_set_training"); }
    int node_count() const noexcept { return nn_graph_node_count(handle_); }
    nn_graph_t* native() const noexcept { return handle_; }
private:
    nn_graph_t* handle_;
};

inline void sgd_step(Graph& graph, float learning_rate) {
    nn_sgd_t optimizer{learning_rate};
    check(nn_sgd_step(graph.native(), &optimizer), "nn_sgd_step");
}

/* Stateful Adam over a frozen Graph. Declare Adam after Graph so it is
   destroyed first; the Graph must stay alive for the optimizer's lifetime. */
class Adam {
public:
    explicit Adam(Graph& graph, float learning_rate = 0.001f, float beta1 = 0.9f,
                  float beta2 = 0.999f, float epsilon = 1e-7f)
        : handle_(nullptr) {
        nn_adam_config_t config{learning_rate, beta1, beta2, epsilon};
        check(nn_adam_create(&handle_, graph.native(), &config), "nn_adam_create");
    }
    ~Adam() { nn_adam_destroy(handle_); }
    Adam(const Adam&) = delete;
    Adam& operator=(const Adam&) = delete;
    Adam(Adam&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    void step() { check(nn_adam_step(handle_), "nn_adam_step"); }
    int timestep() const noexcept { return nn_adam_timestep(handle_); }
private:
    nn_adam_t* handle_;
};

inline void save_checkpoint(const Graph& graph, const std::filesystem::path& path) {
    check(nn_checkpoint_save(graph.native(), path.string().c_str()), "nn_checkpoint_save");
}

inline void load_checkpoint(Graph& graph, const std::filesystem::path& path) {
    check(nn_checkpoint_load(graph.native(), path.string().c_str()), "nn_checkpoint_load");
}

} // namespace cnn

#endif
