// Drift test: rope-registry fixtures vs ModelManifest::load().

#include <catch2/catch_test_macros.hpp>
#include "rope/io/model_manifest.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

using rope::io::ModelManifest;
namespace fs = std::filesystem;

// Copies a rope-registry fixture into its own temp exported_dir as model_manifest.json.
static fs::path copy_fixture_to_tempdir(const char* fixture_name) {
    fs::path src = fs::path(ROPE_REGISTRY_DIR) / "tests" / "fixtures" / fixture_name;
    std::ifstream in(src, std::ios::binary);
    if (!in)
        throw std::runtime_error("copy_fixture_to_tempdir: cannot open " + src.string());
    std::ostringstream ss;
    ss << in.rdbuf();

    fs::path dir = fs::temp_directory_path() / (std::string("rope_schema_fixture_") + fixture_name);
    fs::create_directories(dir);
    std::ofstream out(dir / "model_manifest.json", std::ios::binary);
    out << ss.str();
    return dir;
}

TEST_CASE("ModelManifest::load agrees with rope-registry: valid_manifest.json") {
    CHECK_NOTHROW(ModelManifest::load(copy_fixture_to_tempdir("valid_manifest.json")));
}

TEST_CASE("ModelManifest::load agrees with rope-registry: valid_manifest_with_validation.json") {
    CHECK_NOTHROW(ModelManifest::load(copy_fixture_to_tempdir("valid_manifest_with_validation.json")));
}

TEST_CASE("ModelManifest::load agrees with rope-registry: invalid_ic_missing_grid_axes.json throws") {
    CHECK_THROWS_AS(
        ModelManifest::load(copy_fixture_to_tempdir("invalid_ic_missing_grid_axes.json")),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest::load agrees with rope-registry: invalid_envelope_missing_ic.json throws") {
    CHECK_THROWS_AS(
        ModelManifest::load(copy_fixture_to_tempdir("invalid_envelope_missing_ic.json")),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest::load intentionally does not validate ic.kind membership (deferred to make_ic_source)") {
    CHECK_NOTHROW(ModelManifest::load(copy_fixture_to_tempdir("invalid_ic_bad_kind.json")));
}

TEST_CASE("ModelManifest::load agrees with rope-registry: valid_manifest_uncert_scale.json") {
    auto m = ModelManifest::load(copy_fixture_to_tempdir("valid_manifest_uncert_scale.json"));
    CHECK(m.uncert_scale_factor == 1.15);
}

TEST_CASE("ModelManifest::load agrees with rope-registry: invalid_envelope_bad_uncert_scale.json throws") {
    CHECK_THROWS_AS(
        ModelManifest::load(copy_fixture_to_tempdir("invalid_envelope_bad_uncert_scale.json")),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest::load agrees with rope-registry: valid ODE manifests") {
    auto m = ModelManifest::load(copy_fixture_to_tempdir("valid_manifest_ode.json"));
    CHECK(m.stacked_ensemble->base_models.back().dynamics == rope::io::MemberDynamics::CONTINUOUS);
    CHECK(m.stacked_ensemble->base_models.back().rollout_kind == "explicit_rk");
    auto a = ModelManifest::load(copy_fixture_to_tempdir("valid_manifest_ode_augmented.json"));
    CHECK(a.stacked_ensemble->base_models.back().state_dim == 12);
}

TEST_CASE("ModelManifest::load agrees with rope-registry: member-shape-invalid fixtures throw") {
    for (const char* f : {"invalid_ode_missing_time_unit.json", "invalid_ode_bad_time_unit.json",
                          "invalid_ode_schema_v1.json", "invalid_ode_state_dim_below_latent.json",
                          "invalid_v2_member_missing_rollout.json", "invalid_v2_member_missing_dynamics.json",
                          "invalid_v2_member_missing_model.json", "invalid_v2_member_flat_file.json",
                          "invalid_v2_meta_model_flat.json"}) {
        INFO(f);
        REQUIRE(fs::exists(fs::path(ROPE_REGISTRY_DIR) / "tests" / "fixtures" / f));
        CHECK_THROWS_AS(ModelManifest::load(copy_fixture_to_tempdir(f)), std::runtime_error);
    }
}

TEST_CASE("ModelManifest::load intentionally does not validate rollout kind/params (deferred to make_rollout)") {
    for (const char* f : {"invalid_rollout_incompatible.json", "invalid_rollout_unknown_kind.json",
                          "invalid_rollout_bad_params.json"}) {
        INFO(f);
        CHECK_NOTHROW(ModelManifest::load(copy_fixture_to_tempdir(f)));
    }
}

TEST_CASE("ModelManifest::load agrees with rope-registry: valid_manifest_v2_discrete.json") {
    auto m = ModelManifest::load(copy_fixture_to_tempdir("valid_manifest_v2_discrete.json"));
    CHECK(m.stacked_ensemble->base_models[0].model.kind == "neural_net");
    CHECK(m.stacked_ensemble->meta_model.model.kind == "neural_net");
}

TEST_CASE("ModelManifest::load intentionally does not validate model kind/params (deferred to make_model)") {
    for (const char* f : {"invalid_model_unknown_kind.json", "invalid_model_bad_params.json",
                          "invalid_model_meta_bad_params.json"}) {
        INFO(f);
        CHECK_NOTHROW(ModelManifest::load(copy_fixture_to_tempdir(f)));
    }
}
