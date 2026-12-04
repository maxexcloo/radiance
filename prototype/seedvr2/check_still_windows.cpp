// SPDX-License-Identifier: Apache-2.0
// Link with libref/ref_elementwise.cpp, using the abi and libref include directories.
#include "still_windows.h"
#include "ref_ops.h"

#include <cstdio>

namespace {

bool check(int height, int width, bool shifted,
           const std::vector<int>& y_edges, const std::vector<int>& x_edges) {
    auto layout = seedvr2::still_windows(height, width, shifted);
    std::vector<std::array<int32_t, 3>> shapes;
    std::vector<int32_t> expected;
    for (size_t col = 1; col < x_edges.size(); ++col) {
        for (size_t row = 1; row < y_edges.size(); ++row) {
            shapes.push_back({1, y_edges[row] - y_edges[row - 1], x_edges[col] - x_edges[col - 1]});
            for (int y = y_edges[row - 1]; y < y_edges[row]; ++y)
                for (int x = x_edges[col - 1]; x < x_edges[col]; ++x)
                    expected.push_back(y * width + x);
        }
    }
    if (layout.shapes != shapes || layout.rows != expected) return false;

    const int rows = height * width;
    RadTensor indices{layout.rows.data(), RAD_I32, 1, {rows}, {1}};
    for (bool restore : {false, true}) {
        const int lanes = (restore ? 1 : 3) * 20 * 128;
        std::vector<uint16_t> input(rows * lanes), output(input.size());
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = uint16_t(0x3000 + ((i * 97 + i / lanes) % 0x1400)); // finite BF16
        RadTensor tensors[] = {
            {input.data(), RAD_BF16, 2, {rows, lanes}, {lanes, 1}},
            indices,
            {output.data(), RAD_BF16, 2, {rows, lanes}, {lanes, 1}},
        };
        const RadParam params[] = {RAD_INT("M", rows), RAD_INT("n", lanes), RAD_STR("dtype", "bf16")};
        const RadArgs args{tensors, 3, params, 3, nullptr, 0, nullptr, 0, 1, -1, 0};
        const int status = (restore ? ref_scatter_rows : ref_gather_rows)(&args, nullptr);
        if (status != RAD_OK) return false;
        for (int i = 0; i < rows; ++i) {
            const int src = restore ? i : expected[i], dst = restore ? expected[i] : i;
            if (!std::equal(input.data() + src * lanes, input.data() + (src + 1) * lanes,
                            output.data() + dst * lanes)) return false;
        }
    }
    return true;
}

} // namespace

int main() {
    // 19x29 patches normalise to 49x74 at 720p, so the window extent is 17x25.
    if (!check(19, 29, false, {0, 17, 19}, {0, 25, 29}) ||
        !check(19, 29, true, {0, 8, 19}, {0, 12, 29}) ||
        !check(30, 40, true, {0, 9, 27, 30}, {0, 11, 34, 40}) ||
        !check(3, 5, true, {0, 3}, {0, 5})) {
        std::fputs("SeedVR2 still window mismatch\n", stderr);
        return 1;
    }
    std::puts("SeedVR2 still window shapes, visual QKV gather and attention output scatter match");
}
