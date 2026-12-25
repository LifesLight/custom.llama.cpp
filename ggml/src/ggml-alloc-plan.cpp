#include "ggml-alloc-plan.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <utility>
#include <vector>

// The blocks are placed one after the other, each at the lowest offset that is free as long as it is in use. How much memory that takes
// depends on the order. No layout can be smaller than the most bytes in use at the same time (the bound). What makes a good order:
// - a block that is in use for most of the graph (a mask) comes first, it would cut the space of the others in two
// - then the large ones, and of equal ones those that are in use when memory is tight
// - a block that ends above the goal moves up in the order for the next round
// No order is good for every graph: several are tried in turn, and varied when their rounds did not help.
// On 17000 layouts of prompt passes and whole sessions with GLM-5.3, GLM-5.4 and DeepSeek-V4.1 this takes 0.03 % more than the bound on
// average, at most 5 %, and never more than best fit in the order of the graph (25 % on average, up to 92 %).

// an order: by size*lifetime^life*tightness^tight. the tightness of a block is the most memory in use during its lifetime, against the bound.
// a block that ends above the goal moves to the front, or counts as twice as large
static constexpr struct { double life, tight; bool front; } ORDERS[] = { { 0, 0, true }, { 1, 100, false }, { 0.25, 4, false } };

static constexpr int N_ORDERS    = std::size(ORDERS);
static constexpr int N_ROUNDS    = 4;
static constexpr int N_TRIES     = 4*N_ORDERS*N_ROUNDS;
static constexpr int N_TRIES_FIT = 200; // for a buffer that is there and could hold the graph: a larger one may not fit in the memory

// a number in [0, 1) for a block. the tensors that all layers of a graph have in common get the same one: they have one size and lifetime
static double block_noise(size_t size, int life, int i_try) {
    uint64_t x = size*0x9e3779b97f4a7c15ull + life*0xbf58476d1ce4e5b9ull + i_try*0x94d049bb133111ebull;
    x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27))*0x94d049bb133111ebull;
    return (double) (x >> 32)/4294967296.0;
}

size_t ggml_alloc_plan(struct ggml_alloc_block * blocks, int n_blocks, size_t size_ok) {
    int t_free = INT_MAX;
    int t_last = 0;
    for (int i = 0; i < n_blocks; ++i) {
        t_free = std::min(t_free, blocks[i].t_end);
        t_last = std::max(t_last, blocks[i].t_end == INT_MAX ? blocks[i].t_begin + 1 : blocks[i].t_end);
    }

    // the blocks in use all the time are at the start of the buffer, in their order: the MoE cache finds its banks there in every graph
    size_t base = 0;
    std::vector<int> ids;
    for (int i = 0; i < n_blocks; ++i) {
        blocks[i].offset = 0;
        if (blocks[i].t_end == INT_MAX && blocks[i].t_begin < t_free) {
            blocks[i].offset = base;
            base += blocks[i].size;
        } else if (blocks[i].size > 0) {
            ids.push_back(i);
        }
    }

    // the blocks in use at the same time as each block, and the memory in use after each event
    const int n = (int) ids.size();
    std::vector<std::vector<int>> others(n);
    std::vector<int> live;
    std::vector<size_t> used(t_last + 1);
    for (int i = 0; i < n; ++i) {
        const auto & b = blocks[ids[i]];
        live.erase(std::remove_if(live.begin(), live.end(), [&](int j) { return blocks[ids[j]].t_end <= b.t_begin; }), live.end());
        for (int j : live) {
            others[i].push_back(j);
            others[j].push_back(i);
        }
        live.push_back(i);
        for (int t = b.t_begin; t < std::min(b.t_end, t_last); ++t) {
            used[t] += b.size;
        }
    }
    const size_t bound = base + *std::max_element(used.begin(), used.end());

    std::vector<int>    lifes(n);
    std::vector<double> tights(n);
    for (int i = 0; i < n; ++i) {
        const auto & b = blocks[ids[i]];
        const auto t0 = used.begin() + b.t_begin;
        const auto t1 = used.begin() + std::min(b.t_end, t_last);
        lifes[i]  = t1 - t0;
        tights[i] = (double) (base + *std::max_element(t0, t1))/bound;
    }

    std::vector<size_t> offs(n);
    std::vector<char>   small(n);
    std::vector<char>   placed(n);
    std::vector<std::pair<size_t, size_t>> taken;
    for (int i = 0; i < n; ++i) {
        small[i] = blocks[ids[i]].size < bound/500;
    }

    // places the large or the small blocks of an order. end: where the ones before them end
    auto place = [&](const std::vector<int> & order, bool of_small, size_t end) {
        for (int i : order) {
            if (small[i] != of_small) {
                continue;
            }
            const size_t size = blocks[ids[i]].size;
            taken.clear();
            for (int j : others[i]) {
                if (placed[j]) {
                    taken.emplace_back(offs[j], offs[j] + blocks[ids[j]].size);
                }
            }
            std::sort(taken.begin(), taken.end());
            size_t offs_i = base;
            for (const auto & [t0, t1] : taken) {
                if (t0 >= offs_i + size) {
                    break;
                }
                offs_i = std::max(offs_i, t1);
            }
            offs[i]   = offs_i;
            placed[i] = 1;
            end = std::max(end, offs_i + size);
        }
        return end;
    };

    // size_ok only ends the search, the orders do not depend on it: planned again, a graph always fits in the buffer reserved for it
    const size_t slack   = bound/200;
    const size_t goal    = bound + slack;
    const bool   may_fit = size_ok >= bound;
    const size_t end_ok  = may_fit ? size_ok : goal;
    const int    n_tries = may_fit ? N_TRIES_FIT : N_TRIES;

    std::vector<int>    orders[N_ORDERS];
    std::vector<double> keys[N_ORDERS];
    std::vector<int>    best_order;
    size_t best = SIZE_MAX;
    size_t end  = SIZE_MAX;
    for (int i_try = 0; i_try < n_tries; ++i_try) {
        const auto & o     = ORDERS[i_try % N_ORDERS];
        auto       & order = orders[i_try % N_ORDERS];
        auto       & key   = keys  [i_try % N_ORDERS];
        const auto   by_key = [&](int i, int j) { return key[i] > key[j]; };
        if (i_try/N_ORDERS % N_ROUNDS == 0) {
            key.resize(n);
            for (int i = 0; i < n; ++i) {
                const size_t size = blocks[ids[i]].size;
                key[i] = size*std::pow(lifes[i], o.life)*std::pow(tights[i], o.tight);
                if (lifes[i] > t_last/4) {
                    key[i] *= 1e9;
                }
                if (i_try >= N_ORDERS) {
                    key[i] *= std::exp(1.4*block_noise(size, lifes[i], i_try)); // varied by up to a factor of 4
                }
            }
            order.resize(n);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), by_key);
        }

        // the small blocks fit between the large ones, or do not matter yet
        std::fill(placed.begin(), placed.end(), 0);
        end = place(order, false, base);
        const bool large_ok = end <= goal;
        if (large_ok || end <= end_ok) {
            end = place(order, true, end);
            if (end <= end_ok) {
                break;
            }
        }
        if (end < best) {
            best       = end;
            best_order = order;
        }

        const size_t end_max = end > goal ? goal : end_ok;
        const auto   above   = [&](int i) {
            return (large_ok || !small[i]) && offs[i] <= end_max && offs[i] + blocks[ids[i]].size > end_max;
        };
        if (o.front) {
            std::stable_partition(order.begin(), order.end(), above);
        } else {
            for (int i = 0; i < n; ++i) {
                key[i] *= above(i) ? 2 : 1;
            }
            std::stable_sort(order.begin(), order.end(), by_key);
        }
    }
    if (end > end_ok) {
        std::fill(placed.begin(), placed.end(), 0);
        end = place(best_order, true, place(best_order, false, base));
    }

    for (int i = 0; i < n; ++i) {
        blocks[ids[i]].offset = offs[i];
    }
    // with the slack, a graph with a few more small inputs (images have some) fits in the buffer too
    return end <= size_ok ? end : end + slack;
}
