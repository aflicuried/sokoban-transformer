// Exact indexing for two families of scaled dot-product attention.
// Each precondition is checked at runtime. No approximate nearest neighbors.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using F = double;
template<size_t D> using Row = std::array<F, D>;
inline void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
inline int32_t integer(F x) {
    require(x >= -2147483647. && x <= 2147483647. && F(int32_t(x)) == x,
            "expected int32-exact value");
    return int32_t(x);
}
inline constexpr F scale = 8192;

// q/S = (2i, 1), K_j = (j, -j^2 - penalty).
// The indexed rows cover consecutive j. Penalty is either 0 or >= 1.
// A causal bank additionally requires queries in range.
template<size_t V, bool causal>
struct Line {
    using Packed = std::array<int32_t, V>;
    std::vector<Packed> rows;
    void add(const Row<2>& k, const Row<V>& v) {
        const int32_t j = integer(k[0]);
        require(0 <= j && j <= 32000000, "ID outside exact interval");
        const F penalty = -k[1] - F(j)*j;
        if (penalty >= 1 && causal) return;
        require(penalty == 0 && size_t(j) == rows.size(), "nonconsecutive line key");
        Packed tmp;
        for (size_t i=0; i<V; ++i) tmp[i] = integer(v[i]);
        rows.push_back(tmp);
    }
    Row<V> read(const Row<2>& q) const {
        const int32_t i = integer(q[0] / (2*scale));
        require(q[1] == scale && !rows.empty(), "invalid line query");
        const int last = int(rows.size())-1;
        if constexpr (causal) require(0 <= i && i <= last, "missing causal address");
        else require(std::abs(F(i)) <= 32000000, "line address out of range");
        const Packed &a = rows[std::clamp(i, 0, last)];
        Row<V> v;
        for (size_t t=0; t<V; ++t) v[t] = a[t];
        return v;
    }
    size_t size() const {return rows.size();}
};

// q/S = (2x, 1, -|x|^2), K = (y, -|y|^2 - penalty, 1).
// Constant fallback key (0, -0.5, 0) wins exactly the misses.
// Exact packed indexing of byte coordinates. Store projected values.
template<size_t D, size_t V>
struct Point {
    static_assert(D > 0 && D <= 8 && V > 0);
    std::unordered_map<uint64_t, Row<V>> rows;
    Row<V> fallback;
    explicit Point(const Row<D+2+V>& nil) {
        for (size_t i=0; i<D+2; ++i)
            require(nil[i] == (i==D ? -0.5 : 0.), "unexpected null key");
        for (size_t i=0; i<V; ++i) fallback[i] = nil[D+2+i];
    }
    static uint64_t address(const Row<D+2>& a, F factor, F& norm) {
        uint64_t packed = 0;
        norm = 0;
        for (size_t i=0; i<D; ++i) {
            const F x = a[i]*factor;
            require(0 <= x && x <= 255 && x == int(x), "coordinate outside byte range");
            packed = (packed << 8) | uint64_t(x);
            norm += x*x;
        }
        return packed;
    }
    void add(const Row<D+2>& k, const Row<V>& v) {
        F norm;
        const auto p = address(k, 1., norm);
        require(k[D+1] == 1, "invalid point key");
        const F penalty = -k[D]-norm;
        if (penalty >= 1) return;
        require(penalty == 0 && rows.emplace(p, v).second, "ambiguous point key");
    }
    Row<V> read(const Row<D+2>& q) const {
        F norm;
        const auto p = address(q, 1./(2*scale), norm);
        require(q[D] == scale && q[D+1] == -scale*norm, "invalid point query");
        const auto hit = rows.find(p);
        return hit == rows.end() ? fallback : hit->second;
    }
    size_t size() const {return rows.size();}
};
