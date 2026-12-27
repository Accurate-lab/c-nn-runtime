#include "cnn/runtime.hpp"

// The current C++ facade is intentionally thin and header-based.
// This translation unit gives the facade its own library target and anchor.
namespace cnn {
int facade_abi_version() noexcept { return 1; }
}
