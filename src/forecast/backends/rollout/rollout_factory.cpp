#include "backends/rollout/rollout_factory.h"
#include "backends/rollout/explicit_rk_rollout.h"
#include "backends/rollout/sliding_window_rollout.h"

#include <nlohmann/json.hpp>

#include <set>
#include <stdexcept>

namespace rope::forecast {

namespace {

constexpr const char* SLIDING_WINDOW = "sliding_window";
constexpr const char* EXPLICIT_RK    = "explicit_rk";

// Error prefix naming the member and its rollout kind.
std::string where(int member_index, const std::string& kind) {
    return "make_rollout: base_models[" + std::to_string(member_index) + "] rollout '" + kind + "': ";
}

// Throws if params has any key outside `allowed`.
void reject_unknown_keys(const nlohmann::json& params, const std::set<std::string>& allowed,
                         const std::string& at) {
    for (const auto& [key, _] : params.items())
        if (!allowed.contains(key))
            throw std::runtime_error(at + "unknown params key '" + key + "'");
}

// Parses and validates explicit_rk params.
ExplicitRkParams parse_explicit_rk(const nlohmann::json& p, const std::string& at) {
    reject_unknown_keys(p, {"method", "substeps", "driver_interpolation"}, at);
    ExplicitRkParams out;

    if (!p.contains("method") || !p["method"].is_string())
        throw std::runtime_error(at + "missing 'method'");
    const std::string method = p["method"].get<std::string>();
    if      (method == "euler") out.method = OdeMethod::EULER;
    else if (method == "rk2")   out.method = OdeMethod::RK2;
    else if (method == "rk4")   out.method = OdeMethod::RK4;
    else throw std::runtime_error(at + "unknown method '" + method + "'");

    if (!p.contains("substeps") || !p["substeps"].is_number_integer())
        throw std::runtime_error(at + "missing 'substeps'");
    out.substeps = p["substeps"].get<int>();
    if (out.substeps < 1)
        throw std::runtime_error(at + "'substeps' must be >= 1");

    if (!p.contains("driver_interpolation") || !p["driver_interpolation"].is_string())
        throw std::runtime_error(at + "missing 'driver_interpolation'");
    const std::string interp = p["driver_interpolation"].get<std::string>();
    if      (interp == "linear") out.interp = DriverInterp::LINEAR;
    else if (interp == "hold")   out.interp = DriverInterp::HOLD;
    else throw std::runtime_error(at + "unknown driver_interpolation '" + interp + "'");
    return out;
}

// Instantiates ExplicitRkRollout for the tableau/interpolation pair.
template <class Tableau>
std::unique_ptr<IRolloutStrategy> make_rk(const ExplicitRkParams& rp, const io::BaseModelSpec& bm,
                                          int K, int S, int D) {
    if (rp.interp == DriverInterp::HOLD)
        return std::make_unique<ExplicitRkRollout<Tableau, DriverInterp::HOLD>>(
            K, S, D, bm.state_dim, rp.substeps, bm.time_unit_hours);
    return std::make_unique<ExplicitRkRollout<Tableau, DriverInterp::LINEAR>>(
        K, S, D, bm.state_dim, rp.substeps, bm.time_unit_hours);
}

} // namespace

const char* dynamics_name(io::MemberDynamics d) {
    return d == io::MemberDynamics::CONTINUOUS ? "continuous" : "discrete";
}

std::vector<RolloutKindInfo> known_rollout_kinds() {
    return {
        {SLIDING_WINDOW, SlidingWindowRollout::ACCEPTS},
        {EXPLICIT_RK,    ExplicitRkRollout<Rk4Tableau, DriverInterp::LINEAR>::ACCEPTS},
    };
}

std::unique_ptr<IRolloutStrategy> make_rollout(const io::BaseModelSpec& bm, int member_index,
                                               int K, int S, int D) {
    const std::string at = where(member_index, bm.rollout_kind);

    const RolloutKindInfo* info = nullptr;
    const auto kinds = known_rollout_kinds();
    for (const auto& k : kinds)
        if (k.kind == bm.rollout_kind) info = &k;
    if (!info)
        throw std::runtime_error(at + "unknown rollout kind");
    if (info->accepts != bm.dynamics)
        throw std::runtime_error(at + "accepts " + dynamics_name(info->accepts) +
                                 " models, but the member declares " + dynamics_name(bm.dynamics));

    nlohmann::json params;
    try {
        params = nlohmann::json::parse(bm.rollout_params_json);
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(at + "malformed params: " + e.what());
    }
    if (!params.is_object())
        throw std::runtime_error(at + "params must be an object");

    if (bm.rollout_kind == SLIDING_WINDOW) {
        reject_unknown_keys(params, {}, at);
        return std::make_unique<SlidingWindowRollout>(K, S, D);
    }

    const ExplicitRkParams rp = parse_explicit_rk(params, at);
    switch (rp.method) {
    case OdeMethod::EULER: return make_rk<EulerTableau>(rp, bm, K, S, D);
    case OdeMethod::RK2:   return make_rk<Rk2Tableau>(rp, bm, K, S, D);
    case OdeMethod::RK4:   return make_rk<Rk4Tableau>(rp, bm, K, S, D);
    }
    throw std::runtime_error(at + "unhandled method");
}

} // namespace rope::forecast
