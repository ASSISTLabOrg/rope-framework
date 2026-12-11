#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "backends/rollout/rollout_factory.h"
#include "rope/io/model_manifest.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rope::forecast;
using rope::io::BaseModelSpec;
using rope::io::MemberDynamics;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;
namespace fs = std::filesystem;

namespace {

// Field dy/dt = -0.5*y on one latent with one driver.
class DecayField : public IModel {
public:
    // Allocating forward pass.
    std::vector<float> infer(const std::vector<float>& in, const std::vector<int64_t>&,
                             std::vector<int64_t>& shape) override {
        shape = {1, 1};
        return {-0.5f * in[0]};
    }
    // Model name.
    const std::string& name() const override { return name_; }
private:
    std::string name_ = "decay";
};

// Continuous member spec with the given explicit_rk params.
BaseModelSpec continuous(const std::string& params_json) {
    BaseModelSpec bm;
    bm.dynamics            = MemberDynamics::CONTINUOUS;
    bm.time_unit_hours     = 1.0;
    bm.state_dim           = 1;
    bm.rollout_kind        = "explicit_rk";
    bm.rollout_params_json = params_json;
    return bm;
}

// Discrete member spec with a sliding_window rollout.
BaseModelSpec discrete() {
    BaseModelSpec bm;
    bm.dynamics     = MemberDynamics::DISCRETE;
    bm.rollout_kind = "sliding_window";
    return bm;
}

// One-hour rollout of DecayField from y0=1 through the factory-built strategy.
float one_hour(const BaseModelSpec& bm) {
    std::vector<float> x = {1.0f, 0.0f, 0.0f, 0.0f};  // (H+1=2, S=1, D=2)
    std::vector<float> out(1);
    DecayField f;
    make_rollout(bm, 0, 1, 1, 2)->run(f, x.data(), 1, out.data());
    return out[0];
}

// Copies a rope-registry fixture into a temp exported_dir and loads it.
rope::io::ModelManifest load_registry_fixture(const char* name) {
    const fs::path src = fs::path(ROPE_REGISTRY_DIR) / "tests" / "fixtures" / name;
    REQUIRE(fs::exists(src));
    const fs::path dir = fs::temp_directory_path() / (std::string("rope_rollout_fixture_") + name);
    fs::create_directories(dir);
    fs::copy_file(src, dir / "model_manifest.json", fs::copy_options::overwrite_existing);
    return rope::io::ModelManifest::load(dir);
}

} // namespace

TEST_CASE("known_rollout_kinds() matches stable rope-registry/rollout_kinds.json, including accepts") {
    std::ifstream f(fs::path(ROPE_REGISTRY_DIR) / "rollout_kinds.json");
    REQUIRE(f.is_open());
    std::map<std::string, std::string> registry;
    for (const auto& e : nlohmann::json::parse(f))
        if (e.at("status").get<std::string>() == "stable")
            registry[e.at("kind").get<std::string>()] = e.at("accepts").get<std::string>();

    std::map<std::string, std::string> known;
    for (const auto& k : known_rollout_kinds())
        known[k.kind] = rope::io::dynamics_name(k.accepts);

    CHECK(known == registry);
}

TEST_CASE("make_rollout: builds both kinds for compatible members") {
    CHECK(make_rollout(discrete(), 0, 2, 3, 4) != nullptr);
    CHECK(make_rollout(continuous(R"({"method":"rk4","substeps":2,"driver_interpolation":"hold"})"), 0, 1, 1, 2) != nullptr);
}

TEST_CASE("make_rollout: method maps to the right tableau") {
    CHECK_THAT(one_hour(continuous(R"({"method":"euler","substeps":1,"driver_interpolation":"hold"})")),
               WithinAbs(0.5, 1e-7));
    CHECK_THAT(one_hour(continuous(R"({"method":"rk2","substeps":1,"driver_interpolation":"linear"})")),
               WithinAbs(0.625, 1e-7));
    CHECK_THAT(one_hour(continuous(R"({"method":"rk4","substeps":1,"driver_interpolation":"hold"})")),
               WithinAbs(1.0 - 0.5 + 0.125 - 0.5 / 24.0 + 0.0625 / 24.0, 1e-6));
}

TEST_CASE("make_rollout: incompatible dynamics throws and names the member") {
    auto disc_with_rk = discrete();
    disc_with_rk.rollout_kind        = "explicit_rk";
    disc_with_rk.rollout_params_json = R"({"method":"rk4","substeps":1,"driver_interpolation":"hold"})";
    CHECK_THROWS_WITH(make_rollout(disc_with_rk, 7, 1, 1, 2),
                      ContainsSubstring("base_models[7]") && ContainsSubstring("accepts continuous"));

    auto cont_with_window = continuous("{}");
    cont_with_window.rollout_kind = "sliding_window";
    CHECK_THROWS_WITH(make_rollout(cont_with_window, 2, 1, 1, 2),
                      ContainsSubstring("base_models[2]") && ContainsSubstring("accepts discrete"));
}

TEST_CASE("make_rollout: unknown kind throws") {
    auto bm = discrete();
    bm.rollout_kind = "dopri5";
    CHECK_THROWS_WITH(make_rollout(bm, 0, 1, 1, 2), ContainsSubstring("unknown rollout kind"));
}

TEST_CASE("make_rollout: invalid params throw") {
    for (const char* p : {
             R"({"method":"dopri5","substeps":1,"driver_interpolation":"hold"})",
             R"({"method":"rk4","substeps":0,"driver_interpolation":"hold"})",
             R"({"method":"rk4","driver_interpolation":"hold"})",
             R"({"method":"rk4","substeps":1})",
             R"({"method":"rk4","substeps":1,"driver_interpolation":"cubic"})",
             R"({"method":"rk4","substeps":1,"driver_interpolation":"hold","rtol":1e-6})",
             R"([1,2])",
             R"(not json)"}) {
        INFO(p);
        CHECK_THROWS_AS(make_rollout(continuous(p), 0, 1, 1, 2), std::runtime_error);
    }
    auto win = discrete();
    win.rollout_params_json = R"({"window":3})";
    CHECK_THROWS_AS(make_rollout(win, 0, 1, 1, 2), std::runtime_error);
}

TEST_CASE("make_rollout: registry rollout-level invalid fixtures load in io but fail in make_rollout") {
    for (const char* name : {"invalid_rollout_incompatible.json", "invalid_rollout_unknown_kind.json",
                             "invalid_rollout_bad_params.json"}) {
        INFO(name);
        auto m = load_registry_fixture(name);
        const auto& bms = m.stacked_ensemble->base_models;
        bool threw = false;
        for (int i = 0; i < static_cast<int>(bms.size()); ++i) {
            try { make_rollout(bms[i], i, m.latent_dim, m.stacked_ensemble->seq_len, m.latent_dim + 6); }
            catch (const std::runtime_error&) { threw = true; }
        }
        CHECK(threw);
    }
}

TEST_CASE("make_rollout: registry valid ODE fixtures build every member") {
    for (const char* name : {"valid_manifest_ode.json", "valid_manifest_ode_augmented.json"}) {
        INFO(name);
        auto m = load_registry_fixture(name);
        const auto& bms = m.stacked_ensemble->base_models;
        for (int i = 0; i < static_cast<int>(bms.size()); ++i)
            CHECK_NOTHROW(make_rollout(bms[i], i, m.latent_dim, m.stacked_ensemble->seq_len, m.latent_dim + 6));
    }
}
