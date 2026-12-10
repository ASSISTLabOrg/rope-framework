#pragma once
#include <vector>

namespace rope::forecast {

struct UnscentedResult {
    std::vector<float> sigma_lat;  // (H_lat * N_SIG * K), N_SIG = 2K+1
    std::vector<float> Wm;         // (N_SIG) — mean weights
    std::vector<float> Wc;         // (N_SIG) — covariance weights
    int N_SIG;
};

// UT sigma points (α=1, β=2, κ=0) from mu_lat (H_lat, K), denormed base_latents (M, H_lat-1, K), and init_lat (K).
UnscentedResult ut_sigma_points(
    const std::vector<float>& mu_lat,
    const std::vector<float>& base_latents,
    const std::vector<float>& init_lat,
    int M, int K, int H_lat
);

} // namespace rope::forecast
