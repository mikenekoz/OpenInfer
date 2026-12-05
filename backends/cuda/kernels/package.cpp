// Entry point of the official base kernel package: collects the entries of every kernel
// file and exports the two C ABI symbols.
#include <vector>

#include "openinfer/kernel_abi.h"

namespace oi {
using Registry = std::vector<oi_op_entry_t>;
void register_rmsnorm(Registry& r);
void register_elementwise(Registry& r);
void register_embedding(Registry& r);
void register_argmax(Registry& r);
}  // namespace oi

namespace {
const oi::Registry& entries() {
    static const oi::Registry r = [] {
        oi::Registry v;
        oi::register_rmsnorm(v);
        oi::register_elementwise(v);
        oi::register_embedding(v);
        oi::register_argmax(v);
        return v;
    }();
    return r;
}
}  // namespace

extern "C" {

uint32_t oi_abi_version(void) { return OPENINFER_KERNEL_ABI_VERSION; }

const oi_op_entry_t* oi_kernel_package(uint32_t abi_version, int32_t* count) {
    if (abi_version != OPENINFER_KERNEL_ABI_VERSION) {
        *count = 0;
        return nullptr;
    }
    const auto& r = entries();
    *count = static_cast<int32_t>(r.size());
    return r.data();
}

}  // extern "C"
