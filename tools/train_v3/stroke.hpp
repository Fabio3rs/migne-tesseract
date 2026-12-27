#pragma once
#include "common.hpp"

// Zhang-Suen com os mesmos dois passos de cv::ximgproc::thinning.
// Só precisamos do comprimento do esqueleto. Visite apenas a tinta e
// retenha as bordas, evitando varrer uma página de fundo a cada passo.
inline constexpr auto remove_pixel = [] {
    array<array<bool, 256>, 2> table{};
    for (int mask = 0; mask < 256; mask++) {
        int count = popcount(unsigned(mask));
        if (count < 2 || count > 6)
            continue;
        int changes = 0;
        for (int i = 0; i < 8; i++)
            if (!(mask & (1 << i)) && (mask & (1 << ((i + 1) % 8))))
                changes++;
        if (changes != 1)
            continue;
        bool n = mask & 1, e = mask & 4, s = mask & 16, w = mask & 64;
        table[0][mask] = !(n && e && s) && !(e && s && w);
        table[1][mask] = !(n && e && w) && !(n && s && w);
    }
    return table;
}();

int skeleton_length(const Gray &ink) {
    Gray pixels = ink.clone();
    int stride = pixels.cols;
    int border = 0;
    vector<int> active, erase;
    for (int y = 0; y < pixels.rows; y++)
        for (int x = 0; x < stride; x++) {
            if (!pixels(y, x))
                continue;
            if (x == 0 || y == 0 || x + 1 == stride || y + 1 == pixels.rows)
                border++;
            else
                active.push_back(y * stride + x);
        }
    bool changed;
    do {
        changed = false;
        for (const auto &step : remove_pixel) {
            erase.clear();
            size_t kept = 0;
            for (int index : active) {
                auto p = pixels.data + index;
                auto top = p - stride, bottom = p + stride;
                int mask = (top[0] & 1) | (top[1] & 2) | (p[1] & 4) |
                           (bottom[1] & 8) | (bottom[0] & 16) |
                           (bottom[-1] & 32) | (p[-1] & 64) | (top[-1] & 128);
                if (step[mask])
                    erase.push_back(index);
                else
                    active[kept++] = index;
            }
            active.resize(kept);
            // Todos os vizinhos devem ser avaliados antes das remoções
            // simultâneas.
            for (auto i : erase)
                pixels.data[i] = 0;
            changed |= !erase.empty();
        }
    } while (changed);
    return border + int(active.size());
}
