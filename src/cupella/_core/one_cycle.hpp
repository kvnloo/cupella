#pragma once
// Step size of a training that ends after a known number of steps: up to `top` over the first 15% of them, then down to zero along
// half a cosine. Large steps cover the distance and small ones at the end settle, so few passes over the data are enough.
#include <cmath>

namespace cupella {

inline double one_cycle(double top, double done, double all) noexcept {
    if (!(all > 0.0)) return top;
    const double up = 0.15 * all;
    return done < up ? top * (0.1 + 0.9 * done / up) : 0.5 * top * (1.0 + std::cos(3.14159265358979323846 * (done - up) / (all - up)));
}

} // namespace cupella
