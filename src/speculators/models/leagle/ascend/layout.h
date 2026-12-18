#pragma once

namespace leagle {
constexpr int META = 8; // One aligned record per token, never a shared cache line.
enum Field { CE, TV, MAXIMUM, INV_SUM, LOG_SUM, PRED, LABEL, STATUS };

__aicore__ inline int MinInt(int x, int y) {
    return x < y ? x : y;
}
} // namespace leagle
