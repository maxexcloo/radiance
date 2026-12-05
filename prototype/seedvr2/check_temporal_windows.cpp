// SPDX-License-Identifier: Apache-2.0
#include "temporal_windows.h"
#include <mmrope.h> // The known still implementation supplied by the fixture.

#include <iostream>
#include <string>

template <class Range>
static void emit(const char* name, const Range& values) {
    std::cout << name;
    for (auto value : values) std::cout << ' ' << value;
    std::cout << '\n';
}

int main(int argc, char** argv) {
    if (argc != 6) return 1;
    const std::array<int32_t, 3> grid{std::stoi(argv[1]), std::stoi(argv[2]), std::stoi(argv[3])};
    const bool shifted = std::stoi(argv[4]) != 0;
    const int64_t capacity = std::stoll(argv[5]);
    using StillLayout = seedvr2::WindowRotaryLayout;
    const auto win = seedvr2::temporal_windows(grid, shifted, StillLayout::text_rows, StillLayout::table_rows, capacity);
    if (win.rows.empty()) return 2;
    if (grid[0] == 1) {
        const auto still = seedvr2::still_windows(grid[1], grid[2], shifted);
        StillLayout layout;
        if (!layout.set(still, capacity) || still.rows != win.rows || still.shapes != win.shapes ||
            layout.visual != win.visual || layout.joint != win.joint || layout.restore != win.restore ||
            layout.cu != win.cu || !std::equal(layout.text_cu.begin(), layout.text_cu.end(),
                                                win.text_cu.begin(), win.text_cu.end())) return 3;
    }

    std::vector<int32_t> shapes;
    for (const auto& shape : win.shapes) shapes.insert(shapes.end(), shape.begin(), shape.end());
    emit("shapes", shapes);
    emit("rows", win.rows);
    emit("joint", win.joint);
    emit("cu", win.cu);
    emit("text_cu", win.text_cu);
    emit("restore", win.restore);
    emit("time", win.visual[0]);
    emit("height", win.visual[1]);
    emit("width", win.visual[2]);
    std::cout << "max_seqlen " << win.max_seqlen << '\n';
}
