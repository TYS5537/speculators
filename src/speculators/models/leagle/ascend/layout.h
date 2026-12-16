#pragma once

// One Cube worker and its paired Vector workers own these rows until the
// reverse handoff. The last group may have fewer than ROWS valid tokens.
#ifndef LEAGLE_ROWS
#define LEAGLE_ROWS 16
#endif
#ifndef LEAGLE_SEG
#define LEAGLE_SEG 49152
#endif
#ifndef LEAGLE_VEC
#define LEAGLE_VEC 4096
#endif
#ifndef LEAGLE_N
#define LEAGLE_N 128
#endif
#ifndef LEAGLE_K
#define LEAGLE_K 128
#endif
#ifndef LEAGLE_DN
#define LEAGLE_DN 128
#endif
#ifndef LEAGLE_DK
#define LEAGLE_DK 128
#endif

namespace leagle {
constexpr int H = 2560;
constexpr int V = 151936;
constexpr int R = LEAGLE_ROWS;
constexpr int S = LEAGLE_SEG;
constexpr int T = LEAGLE_VEC;
constexpr int PARTS = (V + S - 1) / S;
constexpr int META = 8; // One aligned record per token, never a shared cache line.
enum Field { CE, TV, MAXIMUM, INV_SUM, LOG_SUM, PRED, LABEL, STATUS };
static_assert(R >= 16 && R % 16 == 0);
static_assert(S > 0 && S < 65536 && S % T == 0);
static_assert(T >= 256 && T % 256 == 0 && V % 128 == 0);
// UB buffers in Loss::Init plus 8 KiB reserved for A3 Select. The actual
// compiler allocation is checked for every build before testing on device.
static_assert((5 * T + T / 16 + 16) * 4 + 10 * T + T / 8 + META * 4 + 8192 <= 196608);
static_assert(LEAGLE_N % 16 == 0 && LEAGLE_K % 16 == 0);
static_assert(LEAGLE_DN % 16 == 0 && LEAGLE_DK % 16 == 0);

__aicore__ inline int MinInt(int x, int y) {
    return x < y ? x : y;
}

// Each block has [R,V] BF16 storage, packed as [segment][row][column].
// A3 ND->NZ uses a 16-bit row stride. Never give it the 151936-wide row.
__aicore__ inline int Packed(int row, int col) {
    const int base = (col / S) * S;
    return base * R + row * MinInt(S, V - base) + col - base;
}
} // namespace leagle
