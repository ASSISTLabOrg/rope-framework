#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "stacked_ensemble/ode_rollout.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rope::forecast;
using rope::io::DriverInterp;
using Catch::Matchers::WithinAbs;

namespace {

// Linear vector field dy/dtau = A*y + Bu*u; optionally returns extra/NaN values to provoke errors.
class LinearField : public IModel {
public:
    LinearField(int P, int Dd, std::vector<float> A, std::vector<float> Bu)
        : P_(P), Dd_(Dd), A_(std::move(A)), Bu_(std::move(Bu)) {}

    int  extra_outputs = 0;
    bool emit_nan      = false;
    int  calls         = 0;

    // Allocating forward pass on [1, P+Dd].
    std::vector<float> infer(const std::vector<float>& in, const std::vector<int64_t>&,
                             std::vector<int64_t>& out_shape) override {
        std::vector<float> out(P_ + extra_outputs, 0.0f);
        eval(in.data(), out.data());
        out_shape = {1, static_cast<int64_t>(out.size())};
        return out;
    }

    // Zero-copy forward pass on [1, P+Dd].
    bool try_infer_into(float* in, const std::vector<int64_t>&, float* out,
                        const std::vector<int64_t>&) override {
        eval(in, out);
        return true;
    }

    // Model name.
    const std::string& name() const override { return name_; }

private:
    int P_, Dd_;
    std::vector<float> A_, Bu_;
    std::string name_ = "linear_field";

    // Writes A*y + Bu*u (or NaN) into out[0:P].
    void eval(const float* in, float* out) {
        ++calls;
        for (int p = 0; p < P_; ++p) {
            float acc = 0.0f;
            for (int q = 0; q < P_; ++q)  acc += A_[p * P_ + q] * in[q];
            for (int d = 0; d < Dd_; ++d) acc += Bu_[p * Dd_ + d] * in[P_ + d];
            out[p] = emit_nan ? std::numeric_limits<float>::quiet_NaN() : acc;
        }
    }
};

// (H+1, S, D) x_chunk with z0 in window 0's last-row latents and u(t) in each window's last-row drivers.
std::vector<float> make_x_chunk(int H, int S, int K, int Dd, const std::vector<float>& z0,
                                float (*u_of_hour)(int)) {
    const int D = K + Dd;
    std::vector<float> x(static_cast<std::size_t>(H + 1) * S * D, 0.0f);
    for (int k = 0; k < K; ++k) x[(S - 1) * D + k] = z0[k];
    for (int t = 0; t <= H; ++t)
        for (int d = 0; d < Dd; ++d)
            x[static_cast<std::size_t>(t) * S * D + (S - 1) * D + K + d] = u_of_hour(t);
    return x;
}

// Constant driver of 1.
float u_one(int) { return 1.0f; }
// Driver equal to the hour index.
float u_ramp(int t) { return static_cast<float>(t); }

// Diagonal decay field dz/dt = -a*z + b*u for K latents and one driver.
LinearField decay_field(int K, float a, float b) {
    std::vector<float> A(K * K, 0.0f), Bu(K, b);
    for (int k = 0; k < K; ++k) A[k * K + k] = -a;
    return LinearField(K, 1, A, Bu);
}

// Absolute error at hour H of a single-latent decay rollout from z0=1, u=0.
double decay_error(int substeps, bool rk4) {
    constexpr int K = 1, S = 2, H = 1;
    auto f = decay_field(K, 1.0f, 0.0f);
    auto x = make_x_chunk(H, S, K, 1, {1.0f}, [](int) { return 0.0f; });
    std::vector<float> out(H * K);
    if (rk4)
        ExplicitRkRollout<Rk4Tableau, DriverInterp::HOLD>(K, S, K + 1, K, substeps, 1.0).run(f, x.data(), H, out.data());
    else
        ExplicitRkRollout<EulerTableau, DriverInterp::HOLD>(K, S, K + 1, K, substeps, 1.0).run(f, x.data(), H, out.data());
    return std::abs(static_cast<double>(out[0]) - std::exp(-1.0));
}

} // namespace

TEST_CASE("ODE rollout: RK4 with hold matches the closed-form decay solution") {
    constexpr int K = 3, S = 3, H = 6;
    constexpr float a = 0.5f, b = 0.2f;
    auto f = decay_field(K, a, b);
    const std::vector<float> z0 = {1.0f, -0.5f, 0.0f};
    auto x = make_x_chunk(H, S, K, 1, z0, u_one);

    std::vector<float> out(H * K);
    ExplicitRkRollout<Rk4Tableau, DriverInterp::HOLD>(K, S, K + 1, K, 4, 1.0).run(f, x.data(), H, out.data());

    const double zss = b / a;
    for (int t = 1; t <= H; ++t)
        for (int k = 0; k < K; ++k) {
            const double expect = zss + (z0[k] - zss) * std::exp(-a * t);
            CHECK_THAT(out[(t - 1) * K + k], WithinAbs(expect, 1e-5));
        }
    CHECK(f.calls == H * 4 * 4);
}

TEST_CASE("ODE rollout: Euler is first order and RK4 fourth order in substeps") {
    const double e1 = decay_error(8, false), e2 = decay_error(16, false);
    CHECK_THAT(e1 / e2, WithinAbs(2.0, 0.15));
    const double r1 = decay_error(2, true), r2 = decay_error(4, true);
    CHECK(r1 / r2 > 12.0);  // asymptotically 16; ~19.7 at this coarse step
    CHECK(r1 / r2 < 24.0);
}

TEST_CASE("ODE rollout: time_unit_hours rescales the step") {
    constexpr int K = 1, S = 1, H = 4;
    constexpr float a = 2.0f;
    auto f = decay_field(K, a, 0.0f);
    auto x = make_x_chunk(H, S, K, 1, {1.0f}, u_one);
    std::vector<float> out(H * K);
    ExplicitRkRollout<Rk4Tableau, DriverInterp::HOLD>(K, S, K + 1, K, 2, 24.0).run(f, x.data(), H, out.data());
    for (int t = 1; t <= H; ++t)
        CHECK_THAT(out[t - 1], WithinAbs(std::exp(-a * t / 24.0), 1e-6));
}

TEST_CASE("ODE rollout: linear driver interpolation tracks a ramp, hold lags it") {
    constexpr int K = 1, S = 2, H = 5;
    constexpr float a = 1.0f;
    auto f = decay_field(K, a, 1.0f);
    auto x = make_x_chunk(H, S, K, 1, {0.0f}, u_ramp);

    std::vector<float> lin(H), hold(H);
    ExplicitRkRollout<Rk4Tableau, DriverInterp::LINEAR>(K, S, K + 1, K, 8, 1.0).run(f, x.data(), H, lin.data());
    ExplicitRkRollout<Rk4Tableau, DriverInterp::HOLD>(K, S, K + 1, K, 8, 1.0).run(f, x.data(), H, hold.data());

    // dz/dt = -z + t, z(0)=0  =>  z = t - 1 + e^{-t}
    for (int t = 1; t <= H; ++t) {
        CHECK_THAT(lin[t - 1], WithinAbs(t - 1.0 + std::exp(-1.0 * t), 1e-5));
        CHECK(hold[t - 1] < lin[t - 1] - 0.1f);
    }
}

TEST_CASE("ODE rollout: augmented state integrates extra dims but emits only K") {
    // State [z, w]: dz/dt = w, dw/dt = u (=1), w(0)=0  =>  z = z0 + t^2/2.
    constexpr int K = 1, P = 2, S = 2, H = 4;
    LinearField f(P, 1, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 1.0f});
    auto x = make_x_chunk(H, S, K, 1, {0.25f}, u_one);
    std::vector<float> out(H * K, -99.0f);
    ExplicitRkRollout<Rk4Tableau, DriverInterp::HOLD>(K, S, K + 1, P, 1, 1.0).run(f, x.data(), H, out.data());
    for (int t = 1; t <= H; ++t)
        CHECK_THAT(out[t - 1], WithinAbs(0.25 + 0.5 * t * t, 1e-5));
}

TEST_CASE("ODE rollout: make_ode_rollout selects the method from the spec") {
    constexpr int K = 1, S = 1, H = 1;
    auto x = make_x_chunk(H, S, K, 1, {1.0f}, u_one);
    rope::io::BaseModelSpec bm;
    bm.dynamics        = rope::io::MemberDynamics::CONTINUOUS;
    bm.integrator      = {rope::io::OdeMethod::EULER, 1};
    bm.driver_interp   = DriverInterp::HOLD;
    bm.time_unit_hours = 1.0;
    bm.state_dim       = K;

    auto f = decay_field(K, 0.5f, 0.0f);
    std::vector<float> out(1);
    make_ode_rollout(bm, K, S, K + 1)->run(f, x.data(), H, out.data());
    CHECK_THAT(out[0], WithinAbs(0.5, 1e-7));  // one Euler step: 1 + 1*(-0.5)

    bm.integrator.method = rope::io::OdeMethod::RK2;
    make_ode_rollout(bm, K, S, K + 1)->run(f, x.data(), H, out.data());
    CHECK_THAT(out[0], WithinAbs(1.0 - 0.5 + 0.125, 1e-7));  // midpoint: 1 + h*f(1 - 0.25)
}

TEST_CASE("ODE rollout: is deterministic") {
    constexpr int K = 2, S = 3, H = 5;
    auto f = decay_field(K, 0.3f, 0.1f);
    auto x = make_x_chunk(H, S, K, 1, {0.4f, -0.2f}, u_ramp);
    ExplicitRkRollout<Rk4Tableau, DriverInterp::LINEAR> r(K, S, K + 1, K, 3, 1.0);
    std::vector<float> a(H * K), b(H * K);
    r.run(f, x.data(), H, a.data());
    r.run(f, x.data(), H, b.data());
    CHECK(a == b);
}

TEST_CASE("ODE rollout: wrong vector-field output size throws") {
    constexpr int K = 2, S = 1, H = 2;
    auto f = decay_field(K, 0.5f, 0.0f);
    f.extra_outputs = 1;
    auto x = make_x_chunk(H, S, K, 1, {1.0f, 1.0f}, u_one);
    std::vector<float> out(H * K);
    ExplicitRkRollout<Rk4Tableau, DriverInterp::HOLD> r(K, S, K + 1, K, 1, 1.0);
    CHECK_THROWS_AS(r.run(f, x.data(), H, out.data()), std::runtime_error);
}

TEST_CASE("ODE rollout: non-finite state throws") {
    constexpr int K = 2, S = 1, H = 2;
    auto f = decay_field(K, 0.5f, 0.0f);
    f.emit_nan = true;
    auto x = make_x_chunk(H, S, K, 1, {1.0f, 1.0f}, u_one);
    std::vector<float> out(H * K);
    ExplicitRkRollout<EulerTableau, DriverInterp::HOLD> r(K, S, K + 1, K, 1, 1.0);
    CHECK_THROWS_AS(r.run(f, x.data(), H, out.data()), std::runtime_error);
}

TEST_CASE("ODE rollout: constructor rejects state_dim < K and bad step settings") {
    CHECK_THROWS_AS((ExplicitRkRollout<Rk4Tableau, DriverInterp::HOLD>(3, 1, 4, 2, 1, 1.0)), std::runtime_error);
    CHECK_THROWS_AS((ExplicitRkRollout<Rk4Tableau, DriverInterp::HOLD>(3, 1, 4, 3, 0, 1.0)), std::runtime_error);
    CHECK_THROWS_AS((ExplicitRkRollout<Rk4Tableau, DriverInterp::HOLD>(3, 1, 4, 3, 1, 0.0)), std::runtime_error);
}
