#pragma once
// Decompression of Zstandard frames (RFC 8878), so that timsTOF recordings can be read without a library.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace cupella::zstd {

[[noreturn]] inline void broken() { throw std::runtime_error("damaged zstd data"); }

inline uint64_t little_endian(const uint8_t* p, size_t n) noexcept {
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

inline int highest_bit(uint32_t v) noexcept { return 31 - std::countl_zero(v); }

struct Bytes {
    const uint8_t* at;
    const uint8_t* end;
    size_t left() const noexcept { return static_cast<size_t>(end - at); }
    Bytes take(size_t n) {
        if (n > left()) broken();
        const Bytes part{at, at + n};
        at += n;
        return part;
    }
    uint64_t number(size_t n) { return little_endian(take(n).at, n); }
};

// A bit stream that is read from its end to its start. Before the start come zeros.
class Backward {
    const uint8_t* start;
    const uint8_t* end;
    int64_t bits;               // that are left; negative once zeros were read
public:
    explicit Backward(Bytes b) : start(b.at), end(b.end), bits(0) {
        if (b.left() == 0 || end[-1] == 0) broken();
        bits = 8 * static_cast<int64_t>(b.left()) - 8 + highest_bit(end[-1]);
    }
    int64_t left() const noexcept { return bits; }
    uint64_t peek(int n) const noexcept {           // n <= 56
        if (bits < n) return bits <= 0 ? 0 : take_at(0, static_cast<int>(bits)) << (n - bits);
        return take_at(bits - n, n);
    }
    void skip(int n) noexcept { bits -= n; }
    uint64_t read(int n) noexcept {
        const uint64_t v = peek(n);
        bits -= n;
        return v;
    }
private:
    uint64_t take_at(int64_t from, int n) const noexcept {
        const uint8_t* p = start + (from >> 3);
        const uint64_t v = end - p >= 8 ? little_endian(p, 8) : little_endian(p, static_cast<size_t>(end - p));
        return (v >> (from & 7)) & ((uint64_t{1} << n) - 1);
    }
};

// Table of a finite state entropy code.
struct States {
    struct Cell { uint16_t base; uint8_t symbol; uint8_t bits; };
    std::array<Cell, 512> cell{};
    int log = -1;               // -1: no table yet

    void one(uint8_t symbol) noexcept { log = 0; cell[0] = {0, symbol, 0}; }

    void build(const int16_t* share, int n_symbols, int log_size) {
        log = log_size;
        const uint32_t size = 1u << log;
        std::array<uint16_t, 256> next{};
        uint32_t high = size;
        for (int s = 0; s < n_symbols; ++s) {
            if (share[s] < 0) { cell[--high].symbol = static_cast<uint8_t>(s); next[static_cast<size_t>(s)] = 1; }
            else next[static_cast<size_t>(s)] = static_cast<uint16_t>(share[s]);
        }
        const uint32_t step = (size >> 1) + (size >> 3) + 3;
        uint32_t at = 0;
        for (int s = 0; s < n_symbols; ++s)
            for (int i = 0; i < share[s]; ++i) {
                cell[at].symbol = static_cast<uint8_t>(s);
                do at = (at + step) & (size - 1); while (at >= high);
            }
        if (at != 0) broken();
        for (uint32_t i = 0; i < size; ++i) {
            const uint32_t x = next[cell[i].symbol]++;
            const int bits = log - highest_bit(x);
            cell[i].bits = static_cast<uint8_t>(bits);
            cell[i].base = static_cast<uint16_t>((x << bits) - size);
        }
    }

    // The shares of the symbols as they stand before a stream.
    void read(Bytes& in, int most_log, int most_symbols) {
        std::array<int16_t, 256> share{};
        int64_t bit = 0;
        const int64_t bits = 8 * static_cast<int64_t>(in.left());
        const auto peek = [&](int n) {
            const uint8_t* p = in.at + (bit >> 3);
            const uint64_t v = p < in.end ? little_endian(p, std::min<size_t>(8, static_cast<size_t>(in.end - p))) : 0;
            return static_cast<uint32_t>((v >> (bit & 7)) & ((uint64_t{1} << n) - 1));
        };
        const int log_size = static_cast<int>(peek(4)) + 5;
        bit += 4;
        if (log_size > most_log) broken();
        int remaining = 1 << log_size, symbol = 0;
        while (remaining > 0) {
            if (symbol >= most_symbols || bit > bits) broken();
            const int n = highest_bit(static_cast<uint32_t>(remaining) + 1) + 1;
            uint32_t v = peek(n);
            const uint32_t low = (1u << (n - 1)) - 1, spare = (1u << n) - 1 - (static_cast<uint32_t>(remaining) + 1);
            if ((v & low) < spare) { v &= low; bit += n - 1; }
            else { if (v > low) v -= spare; bit += n; }
            const int p = static_cast<int>(v) - 1;
            remaining -= p < 0 ? -p : p;
            share[static_cast<size_t>(symbol++)] = static_cast<int16_t>(p);
            for (uint32_t more = p == 0 ? 3 : 0; more == 3;) {
                more = peek(2);
                bit += 2;
                symbol += static_cast<int>(more);
                if (symbol > most_symbols || bit > bits) broken();
            }
        }
        if (remaining < 0 || bit > bits) broken();
        in.take(static_cast<size_t>((bit + 7) >> 3));
        build(share.data(), symbol, log_size);
    }
};

struct Huffman {
    static constexpr int kMostBits = 11;
    struct Cell { uint8_t symbol; uint8_t bits; };
    std::array<Cell, size_t{1} << kMostBits> cell{};
    int log = 0;                // 0: no table yet

    void read(Bytes& in) {
        std::array<uint8_t, 256> weight{};
        size_t n = 0;
        const size_t head = static_cast<size_t>(in.number(1));
        if (head >= 128) {
            n = head - 127;
            const Bytes b = in.take((n + 1) / 2);
            for (size_t i = 0; i < n; ++i) weight[i] = i % 2 == 0 ? b.at[i / 2] >> 4 : b.at[i / 2] & 15;
        } else {
            Bytes b = in.take(head);
            States code;
            code.read(b, 6, 13);
            Backward bits(b);
            std::array<size_t, 2> state{static_cast<size_t>(bits.read(code.log)), static_cast<size_t>(bits.read(code.log))};
            for (size_t turn = 0;; turn ^= 1) {
                const States::Cell c = code.cell[state[turn]];
                if (n >= 254) broken();
                weight[n++] = c.symbol;
                state[turn] = c.base + static_cast<size_t>(bits.read(c.bits));
                if (bits.left() < 0) { weight[n++] = code.cell[state[turn ^ 1]].symbol; break; }
            }
        }
        uint32_t sum = 0;
        for (size_t i = 0; i < n; ++i) { if (weight[i] > kMostBits) broken(); sum += (1u << weight[i]) >> 1; }
        if (sum == 0) broken();
        log = highest_bit(sum) + 1;
        const uint32_t rest = (1u << log) - sum;
        if (log > kMostBits || !std::has_single_bit(rest)) broken();
        weight[n++] = static_cast<uint8_t>(highest_bit(rest) + 1);
        size_t at = 0;
        for (int w = 1; w <= log; ++w)
            for (size_t s = 0; s < n; ++s)
                if (weight[s] == w) {
                    const size_t cells = size_t{1} << (w - 1);
                    std::fill_n(cell.begin() + static_cast<std::ptrdiff_t>(at), cells, Cell{static_cast<uint8_t>(s), static_cast<uint8_t>(log + 1 - w)});
                    at += cells;
                }
    }

    void decode(Bytes from, uint8_t* out, size_t n) const {
        Backward in(from);
        const uint64_t mask = (uint64_t{1} << log) - 1;
        while (n >= 5 && in.left() >= 56) {
            const uint64_t v = in.peek(56);
            int rest = 56 - log;
            for (int k = 0; k < 5; ++k) {
                const Cell c = cell[(v >> rest) & mask];
                *out++ = c.symbol;
                rest -= c.bits;
            }
            in.skip(56 - log - rest);
            n -= 5;
        }
        for (; n > 0; --n) {
            const Cell c = cell[in.peek(log)];
            *out++ = c.symbol;
            in.skip(c.bits);
        }
        if (in.left() != 0) broken();
    }
};

class Decoder {
    static constexpr size_t kBlock = size_t{1} << 17;       // most that a block gives
    static constexpr size_t kSlack = 32;                    // copies may write so far beyond their end
    static constexpr std::array<uint32_t, 36> kLiteral{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
    static constexpr std::array<uint8_t, 36> kLiteralBits{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    static constexpr std::array<uint32_t, 53> kMatch{3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539};
    static constexpr std::array<uint8_t, 53> kMatchBits{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    static constexpr std::array<int16_t, 36> kLiteralShare{4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1};
    static constexpr std::array<int16_t, 53> kMatchShare{1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1};
    static constexpr std::array<int16_t, 29> kOffsetShare{1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1};

    Huffman huffman;
    States literal_length, offset, match_length;
    std::array<size_t, 3> recent{};
    std::vector<uint8_t> literals;
    size_t n_literals = 0;

    void read_literals(Bytes& in) {
        const uint32_t b = in.left() > 0 ? *in.at : 0u;
        const uint32_t type = b & 3, format = (b >> 2) & 3;
        if (type < 2) {                                     // as they are, or one byte repeated
            const size_t head = (format & 1) == 0 ? 1 : format == 1 ? 2 : 3;
            n_literals = static_cast<size_t>(in.number(head) >> (head == 1 ? 3 : 4));
            if (n_literals > kBlock) broken();
            if (type == 0) std::memcpy(literals.data(), in.take(n_literals).at, n_literals);
            else std::memset(literals.data(), static_cast<int>(in.number(1)), n_literals);
            return;
        }
        const int width = format < 2 ? 10 : format == 2 ? 14 : 18;
        const uint64_t head = in.number(format < 2 ? 3 : format == 2 ? 4 : 5) >> 4;
        n_literals = static_cast<size_t>(head & ((1u << width) - 1));
        Bytes part = in.take(static_cast<size_t>((head >> width) & ((1u << width) - 1)));
        if (n_literals > kBlock) broken();
        if (type == 2) huffman.read(part);
        else if (huffman.log == 0) broken();
        if (format == 0) { huffman.decode(part, literals.data(), n_literals); return; }
        const std::array<size_t, 3> size{static_cast<size_t>(part.number(2)), static_cast<size_t>(part.number(2)), static_cast<size_t>(part.number(2))};
        const size_t each = (n_literals + 3) / 4;
        if (3 * each > n_literals) broken();
        for (size_t k = 0; k < 4; ++k) huffman.decode(part.take(k < 3 ? size[k] : part.left()), literals.data() + k * each, k < 3 ? each : n_literals - 3 * each);
    }

    template <size_t N>
    static void read_states(States& s, uint32_t mode, Bytes& in, const std::array<int16_t, N>& usual, int usual_log, int most_log) {
        if (mode == 0) s.build(usual.data(), static_cast<int>(N), usual_log);
        else if (mode == 1) s.one(static_cast<uint8_t>(in.number(1)));
        else if (mode == 2) s.read(in, most_log, 256);
        else if (s.log < 0) broken();
    }

    // `to` has room for a whole block and the slack; what was written so far starts at `first`.
    uint8_t* sequences(Bytes in, const uint8_t* first, uint8_t* to) {
        const uint8_t *lit = literals.data(), *const lit_end = lit + n_literals, *const most = to + kBlock;
        size_t n = static_cast<size_t>(in.number(1));
        if (n >= 255) n = static_cast<size_t>(in.number(2)) + 0x7F00;
        else if (n >= 128) n = ((n - 128) << 8) + static_cast<size_t>(in.number(1));
        if (n > 0) {
            const uint32_t modes = static_cast<uint32_t>(in.number(1));
            read_states(literal_length, modes >> 6, in, kLiteralShare, 6, 9);
            read_states(offset, (modes >> 4) & 3, in, kOffsetShare, 5, 8);
            read_states(match_length, (modes >> 2) & 3, in, kMatchShare, 6, 9);
            Backward bits(in);
            size_t l = static_cast<size_t>(bits.read(literal_length.log)), o = static_cast<size_t>(bits.read(offset.log)), m = static_cast<size_t>(bits.read(match_length.log));
            for (size_t i = 0; i < n; ++i) {
                const States::Cell cl = literal_length.cell[l], co = offset.cell[o], cm = match_length.cell[m];
                if (cl.symbol >= kLiteral.size() || cm.symbol >= kMatch.size() || co.symbol > 31) broken();
                const size_t code = (size_t{1} << co.symbol) + static_cast<size_t>(bits.read(co.symbol));
                const size_t match = kMatch[cm.symbol] + static_cast<size_t>(bits.read(kMatchBits[cm.symbol]));
                const size_t literal = kLiteral[cl.symbol] + static_cast<size_t>(bits.read(kLiteralBits[cl.symbol]));
                if (i + 1 < n) {
                    l = cl.base + static_cast<size_t>(bits.read(cl.bits));
                    m = cm.base + static_cast<size_t>(bits.read(cm.bits));
                    o = co.base + static_cast<size_t>(bits.read(co.bits));
                }
                size_t back = code - 3;
                if (code > 3) recent = {back, recent[0], recent[1]};
                else {
                    const size_t k = code - 1 + (literal == 0 ? 1 : 0);
                    back = k < 3 ? recent[k] : recent[0] - 1;
                    if (k > 0) recent = {back, recent[0], k > 1 ? recent[1] : recent[2]};
                }
                if (literal > static_cast<size_t>(lit_end - lit) || literal + match > static_cast<size_t>(most - to)) broken();
                copy(to, lit, literal);
                to += literal; lit += literal;
                if (back == 0 || back > static_cast<size_t>(to - first)) broken();
                if (back >= 16) copy(to, to - back, match);
                else { const uint8_t* src = to - back; for (size_t k = 0; k < match; ++k) to[k] = src[k]; }
                to += match;
            }
            if (bits.left() != 0) broken();
        }
        const size_t rest = static_cast<size_t>(lit_end - lit);
        if (rest > static_cast<size_t>(most - to)) broken();
        std::memcpy(to, lit, rest);
        return to + rest;
    }

    static void copy(uint8_t* to, const uint8_t* from, size_t n) noexcept {     // in steps of 16 bytes, up to 15 too many
        for (size_t k = 0; k < n; k += 16) std::memcpy(to + k, from + k, 16);
    }

public:
    Decoder() : literals(kBlock + kSlack) {}

    // Bytes that the frame `data` holds; `out` keeps its memory from call to call.
    void operator()(const uint8_t* data, size_t size, std::vector<uint8_t>& out) {
        Bytes in{data, data + size};
        if (in.number(4) != 0xFD2FB528u) broken();
        const uint32_t head = static_cast<uint32_t>(in.number(1)), whole = (head >> 5) & 1;
        if ((head & 8) != 0) broken();
        if (whole == 0) in.take(1);
        in.take(std::array<size_t, 4>{0, 1, 2, 4}[head & 3]);
        const size_t known = std::array<size_t, 4>{whole, 2, 4, 8}[head >> 6];
        const uint64_t stated = in.number(known) + (known == 2 ? 256 : 0);
        huffman.log = 0;
        literal_length.log = offset.log = match_length.log = -1;
        recent = {1, 4, 8};
        size_t n = 0;
        for (bool last = false; !last;) {
            const uint32_t block = static_cast<uint32_t>(in.number(3)), type = (block >> 1) & 3;
            const size_t length = block >> 3;
            last = (block & 1) != 0;
            if (length > kBlock || type == 3) broken();
            if (out.size() < n + kBlock + kSlack) out.resize(std::max<size_t>(n + kBlock + kSlack, std::min<uint64_t>(stated, 64 * (n + kBlock)) + kBlock + kSlack));
            if (type == 0) { std::memcpy(out.data() + n, in.take(length).at, length); n += length; }
            else if (type == 1) { std::memset(out.data() + n, static_cast<int>(in.number(1)), length); n += length; }
            else {
                Bytes b = in.take(length);
                read_literals(b);
                n = static_cast<size_t>(sequences(b, out.data(), out.data() + n) - out.data());
            }
        }
        if (known > 0 && n != stated) broken();
        out.resize(n);
    }
};

} // namespace cupella::zstd
