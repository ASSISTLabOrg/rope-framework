#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "rollout_strategy.h"
#include "rope/io/model_manifest.h"

namespace rope::forecast {

// Forward Euler Butcher tableau.
struct EulerTableau {
    static constexpr int STAGES = 1;
    static constexpr std::array<std::array<float, 1>, 1> A{{{0.0f}}};
    static constexpr std::array<float, 1> B{1.0f};
    static constexpr std::array<float, 1> C{0.0f};
};

// Explicit midpoint Butcher tableau.
struct Rk2Tableau {
    static constexpr int STAGES = 2;
    static constexpr std::array<std::array<float, 2>, 2> A{{{0.0f, 0.0f}, {0.5f, 0.0f}}};
    static constexpr std::array<float, 2> B{0.0f, 1.0f};
    static constexpr std::array<float, 2> C{0.0f, 0.5f};
};

// Classical RK4 Butcher tableau.
struct Rk4Tableau {
    static constexpr int STAGES = 4;
    static constexpr std::array<std::array<float, 4>, 4> A{{
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.5f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.5f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f}}};
    static constexpr std::array<float, 4> B{1.0f / 6.0f, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 6.0f};
    static constexpr std::array<float, 4> C{0.0f, 0.5f, 0.5f, 1.0f};
};

// Fixed-step explicit RK rollout of a vector field f([y | u]) -> dy/dtau, sampled hourly.
template <class Tableau, io::DriverInterp INTERP>
class ExplicitRkRollout : public IRolloutStrategy {
public:
    // K = latent_dim, S = seq_len, D = total_dim, P = state_dim (>= K).
    ExplicitRkRollout(int K, int S, int D, int P, int substeps, double time_unit_hours)
        : K_(K), S_(S), D_(D), P_(P), n_(substeps),
          h_(static_cast<float>(1.0 / (time_unit_hours * substeps))) {
        if (P_ < K_)
            throw std::runtime_error("ExplicitRkRollout: state_dim < latent_dim");
        if (n_ < 1 || !(time_unit_hours > 0.0))
            throw std::runtime_error("ExplicitRkRollout: invalid substeps or time_unit_hours");
    }

    // Integrates from x_chunk window 0's latent; writes y(1..H)[0:K] to preds_out (H, K).
    void run(IModel& model, const float* x_chunk, int H, float* preds_out) const override {
        const int Dd     = D_ - K_;
        const int in_dim = P_ + Dd;
        const std::size_t window = static_cast<std::size_t>(S_) * D_;
        const std::size_t last   = static_cast<std::size_t>(S_ - 1) * D_;

        std::vector<float> y(P_, 0.0f);
        std::copy(x_chunk + last, x_chunk + last + K_, y.begin());

        std::vector<float> k(static_cast<std::size_t>(Tableau::STAGES) * P_);
        std::vector<float> in(in_dim);
        const std::vector<int64_t> in_shape  = {1, in_dim};
        const std::vector<int64_t> out_shape = {1, P_};
        bool shape_checked = false;

        const float inv_n = 1.0f / static_cast<float>(n_);

        for (int t = 1; t <= H; ++t) {
            const float* u0 = x_chunk + static_cast<std::size_t>(t - 1) * window + last + K_;
            const float* u1 = x_chunk + static_cast<std::size_t>(t) * window + last + K_;

            for (int j = 0; j < n_; ++j) {
                for (int i = 0; i < Tableau::STAGES; ++i) {
                    for (int p = 0; p < P_; ++p) {
                        float acc = y[p];
                        for (int l = 0; l < i; ++l)
                            acc += h_ * Tableau::A[i][l] * k[static_cast<std::size_t>(l) * P_ + p];
                        in[p] = acc;
                    }
                    if constexpr (INTERP == io::DriverInterp::HOLD) {
                        std::copy(u0, u0 + Dd, in.begin() + P_);
                    } else {
                        const float s = (static_cast<float>(j) + Tableau::C[i]) * inv_n;
                        for (int d = 0; d < Dd; ++d)
                            in[P_ + d] = (1.0f - s) * u0[d] + s * u1[d];
                    }
                    float* ki = k.data() + static_cast<std::size_t>(i) * P_;
                    if (!shape_checked) {
                        eval_checked(model, in, in_shape, ki);
                        shape_checked = true;
                    } else if (!model.try_infer_into(in.data(), in_shape, ki, out_shape)) {
                        eval_checked(model, in, in_shape, ki);
                    }
                }
                for (int i = 0; i < Tableau::STAGES; ++i) {
                    const float w = h_ * Tableau::B[i];
                    if (w == 0.0f) continue;
                    const float* ki = k.data() + static_cast<std::size_t>(i) * P_;
                    for (int p = 0; p < P_; ++p) y[p] += w * ki[p];
                }
            }

            for (int p = 0; p < P_; ++p)
                if (!std::isfinite(y[p]))
                    throw std::runtime_error(
                        "ExplicitRkRollout: non-finite ODE state at hour " + std::to_string(t) +
                        " (component " + std::to_string(p) + ") for model " + model.name());
            std::copy(y.begin(), y.begin() + K_, preds_out + static_cast<std::size_t>(t - 1) * K_);
        }
    }

private:
    int   K_, S_, D_, P_, n_;
    float h_;  // model time units per substep

    // Allocating forward pass that throws unless the output is exactly P floats.
    void eval_checked(IModel& model, const std::vector<float>& in,
                      const std::vector<int64_t>& in_shape, float* out) const {
        std::vector<int64_t> shape;
        std::vector<float> r = model.infer(in, in_shape, shape);
        if (static_cast<int>(r.size()) != P_)
            throw std::runtime_error(
                "ExplicitRkRollout: vector field " + model.name() + " returned " +
                std::to_string(r.size()) + " values, expected state_dim=" + std::to_string(P_));
        std::copy(r.begin(), r.end(), out);
    }
};

// Builds the rollout for a continuous member's method and driver interpolation.
inline std::unique_ptr<IRolloutStrategy> make_ode_rollout(const io::BaseModelSpec& bm,
                                                          int K, int S, int D) {
    using io::DriverInterp;
    using io::OdeMethod;
    const int    P  = bm.state_dim;
    const int    n  = bm.integrator.substeps;
    const double tu = bm.time_unit_hours;
    const bool hold = bm.driver_interp == DriverInterp::HOLD;
    switch (bm.integrator.method) {
    case OdeMethod::EULER:
        if (hold) return std::make_unique<ExplicitRkRollout<EulerTableau, DriverInterp::HOLD>>(K, S, D, P, n, tu);
        return std::make_unique<ExplicitRkRollout<EulerTableau, DriverInterp::LINEAR>>(K, S, D, P, n, tu);
    case OdeMethod::RK2:
        if (hold) return std::make_unique<ExplicitRkRollout<Rk2Tableau, DriverInterp::HOLD>>(K, S, D, P, n, tu);
        return std::make_unique<ExplicitRkRollout<Rk2Tableau, DriverInterp::LINEAR>>(K, S, D, P, n, tu);
    case OdeMethod::RK4:
        if (hold) return std::make_unique<ExplicitRkRollout<Rk4Tableau, DriverInterp::HOLD>>(K, S, D, P, n, tu);
        return std::make_unique<ExplicitRkRollout<Rk4Tableau, DriverInterp::LINEAR>>(K, S, D, P, n, tu);
    }
    throw std::runtime_error("make_ode_rollout: unknown integrator method");
}

} // namespace rope::forecast
