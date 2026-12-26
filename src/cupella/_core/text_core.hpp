#pragma once
// Text helpers: tab-separated output that equals the pandas writer byte for byte, and BLAKE2b-64 of short strings.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

namespace text_detail {

// Shortest decimal digits that read back as the same value, as "d.ddde+XX". Returns the position of the 'e'.
template <typename Real>
inline int shortest_scientific(Real v, char (&out)[64]) noexcept {
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    *std::to_chars(out, out + 63, v, std::chars_format::scientific).ptr = '\0';
#else
    for (int p = 14; p <= 16; ++p) {
        std::snprintf(out, 64, "%.*e", p, v);
        if (std::strtod(out, nullptr) == v) break;
    }
#endif
    return static_cast<int>(std::strchr(out, 'e') - out);
}

} // namespace text_detail

// Appends a number the way Python prints it; NaN is an empty field.
template <typename Real>
inline void append_real(std::string& s, Real v, double upper = 0.) {
    if (std::isnan(v)) return;
    if (std::isinf(v)) { s += v > 0 ? "inf" : "-inf"; return; }
    if (std::signbit(v)) { s += '-'; v = -v; }
    if (v == 0.0) { s += "0.0"; return; }
    char raw[64], digits[32];
    const int e = text_detail::shortest_scientific(v, raw);
    const int exponent = std::atoi(raw + e + 1);
    int nd = 0;
    for (int i = 0; i < e; ++i) if (raw[i] >= '0' && raw[i] <= '9') digits[nd++] = raw[i];
    while (nd > 1 && digits[nd - 1] == '0') --nd;
    // Single precision follows the array printer: compare the actual
    // magnitude (even if the shortest decimal rounds onto the boundary).
    const bool scientific = sizeof(Real) == sizeof(float)
        ? static_cast<double>(v) < 1.e-4 || static_cast<double>(v) >= upper
        : exponent < -4 || exponent >= 16;
    if (scientific) {
        s += digits[0];
        if (nd > 1) { s += '.'; s.append(digits + 1, static_cast<size_t>(nd - 1)); }
        const int a = std::abs(exponent);
        s += exponent < 0 ? "e-" : "e+";
        if (a < 10) s += '0';
        s += std::to_string(a);
    } else if (exponent < 0) {
        s += "0.";
        s.append(static_cast<size_t>(-exponent - 1), '0');
        s.append(digits, static_cast<size_t>(nd));
    } else {
        const int whole = exponent + 1;
        s.append(digits, static_cast<size_t>(std::min(nd, whole)));
        if (nd < whole) s.append(static_cast<size_t>(whole - nd), '0');
        s += '.';
        if (nd > whole) s.append(digits + whole, static_cast<size_t>(nd - whole));
        else s += '0';
    }
}

struct TextColumn {
    enum class Kind { f64, f32, i64, boolean, text } kind = Kind::i64;
    double upper = 0.;        // float32 scientific switch in the active array printer
    const void* data = nullptr;
    std::vector<int64_t> integers;              // owned copy for every integer type
    std::vector<std::string_view> texts;        // views into Python strings that outlive the call
};

// Rows [first, last) as lines of tab-separated fields.
inline void append_rows(std::string& s, const std::vector<TextColumn>& columns, int64_t first, int64_t last) {
    for (int64_t i = first; i < last; ++i) {
        for (size_t c = 0; c < columns.size(); ++c) {
            if (c > 0) s += '\t';
            const TextColumn& k = columns[c];
            const size_t u = static_cast<size_t>(i);
            switch (k.kind) {
                case TextColumn::Kind::f32: {
                    float x;
                    std::memcpy(&x, static_cast<const char*>(k.data) + u * sizeof(x), sizeof(x));
                    append_real(s, x, k.upper);
                    break;
                }
                case TextColumn::Kind::f64: {
                    double x;
                    std::memcpy(&x, static_cast<const char*>(k.data) + u * sizeof(x), sizeof(x));
                    append_real(s, x);
                    break;
                }
                case TextColumn::Kind::boolean: s += static_cast<const uint8_t*>(k.data)[u] != 0 ? "True" : "False"; break;
                case TextColumn::Kind::text: s += k.texts[u]; break;
                case TextColumn::Kind::i64: {
                    char b[24];
                    s.append(b, static_cast<size_t>(std::to_chars(b, b + sizeof(b), k.integers[u]).ptr - b));
                    break;
                }
            }
        }
        s += '\n';
    }
}

inline constexpr int64_t kTsvBlock = 2048;

// Calls sink(text) with consecutive pieces of the table, formatted in parallel.
template <class Sink>
inline void format_table(const std::vector<TextColumn>& columns, int64_t n_rows, int n_threads, Sink&& sink) {
    constexpr int64_t block = kTsvBlock;
    if (n_rows <= 0) return;
    const int64_t at_once = std::min<int64_t>(1 + (n_rows - 1) / block, std::max(1, n_threads));
    std::vector<std::string> pieces(static_cast<size_t>(at_once));
    for (int64_t start = 0; start < n_rows; start += at_once * block) {
        const int64_t n = std::min(at_once, (n_rows - start + block - 1) / block);
#ifdef _OPENMP
        #pragma omp parallel for num_threads(static_cast<int>(n)) schedule(dynamic, 1) if(n > 1)
#endif
        for (int64_t k = 0; k < n; ++k) {
            std::string& s = pieces[static_cast<size_t>(k)];
            s.clear();
            append_rows(s, columns, start + k * block, std::min(n_rows, start + (k + 1) * block));
        }
        for (int64_t k = 0; k < n; ++k) sink(pieces[static_cast<size_t>(k)]);
    }
}

// BLAKE2b (RFC 7693) with an 8-byte digest and no key, read as a little-endian integer.
inline uint64_t blake2b_64(std::string_view message) noexcept {
    static constexpr std::array<uint64_t, 8> iv = {
        0x6A09E667F3BCC908ULL, 0xBB67AE8584CAA73BULL, 0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL,
        0x510E527FADE682D1ULL, 0x9B05688C2B3E6C1FULL, 0x1F83D9ABFB41BD6BULL, 0x5BE0CD19137E2179ULL};
    static constexpr uint8_t sigma[10][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0}};
    std::array<uint64_t, 8> h = iv;
    h[0] ^= 0x01010000ULL ^ 8ULL;
    const auto rotr = [](uint64_t x, int n) { return (x >> n) | (x << (64 - n)); };
    size_t done = 0;
    do {
        const size_t take = std::min<size_t>(128, message.size() - done);
        std::array<uint8_t, 128> bytes{};
        std::memcpy(bytes.data(), message.data() + done, take);
        done += take;
        std::array<uint64_t, 16> m{}, v{};
        for (size_t i = 0; i < 128; ++i) m[i / 8] |= static_cast<uint64_t>(bytes[i]) << (8 * (i % 8));
        for (size_t i = 0; i < 8; ++i) { v[i] = h[i]; v[i + 8] = iv[i]; }
        v[12] ^= static_cast<uint64_t>(done);
        if (done == message.size()) v[14] = ~v[14];
        const auto mix = [&](size_t a, size_t b, size_t c, size_t d, uint64_t x, uint64_t y) {
            v[a] += v[b] + x; v[d] = rotr(v[d] ^ v[a], 32); v[c] += v[d]; v[b] = rotr(v[b] ^ v[c], 24);
            v[a] += v[b] + y; v[d] = rotr(v[d] ^ v[a], 16); v[c] += v[d]; v[b] = rotr(v[b] ^ v[c], 63);
        };
        for (size_t r = 0; r < 12; ++r) {
            const uint8_t* s = sigma[r % 10];
            mix(0, 4, 8, 12, m[s[0]], m[s[1]]); mix(1, 5, 9, 13, m[s[2]], m[s[3]]); mix(2, 6, 10, 14, m[s[4]], m[s[5]]); mix(3, 7, 11, 15, m[s[6]], m[s[7]]);
            mix(0, 5, 10, 15, m[s[8]], m[s[9]]); mix(1, 6, 11, 12, m[s[10]], m[s[11]]); mix(2, 7, 8, 13, m[s[12]], m[s[13]]); mix(3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for (size_t i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
    } while (done < message.size());
    return h[0];
}

} // namespace cupella
