// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <arch/rad_arch.h>
#include <map>

namespace seedvr2 {

inline rad_weight mapped_weight(RadBuilder* b, const char* name, std::initializer_list<int64_t> shape) {
    using namespace rad::arch;
    if (map_copy(b, name, name) < 0) return RAD_NULL_HANDLE;
    return decl_w(b, name, RAD_BF16, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
}

// A shared MMModule calls both streams with the same mapped weights and different activations.
struct BlockWeights {
    explicit BlockWeights(const char* prefix) : names(prefix) {}

    rad_weight get(RadBuilder* b, const std::string& key, std::initializer_list<int64_t> shape) {
        auto& handle = handles[key];
        if (!handle) handle = mapped_weight(b, names.f("%s", key.c_str()), shape);
        return handle;
    }

private:
    rad::arch::Names names;
    std::map<std::string, rad_weight> handles;
};

} // namespace seedvr2
