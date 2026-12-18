#include <catch2/catch_test_macros.hpp>
#include "rope/forecast/pipeline.h"
#include "rope/core/types.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

// Copies ROPE_FIXTURE_MODELS into a temp dir and patches top-level uncert_scale_factor into its manifest.
static fs::path fixture_models_with_uncert_scale(double factor, const char* dir_name) {
    fs::path src_dir = fs::path(ROPE_FIXTURE_MODELS);
    fs::path dst_dir = fs::temp_directory_path() / dir_name;
    fs::remove_all(dst_dir);
    fs::create_directories(dst_dir);
    fs::copy(src_dir, dst_dir, fs::copy_options::recursive | fs::copy_options::overwrite_existing);

    fs::path manifest_path = dst_dir / "model_manifest.json";
    std::ifstream in(manifest_path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string manifest = ss.str();

    const std::string needle = "\"validated\": false,";
    auto pos = manifest.find(needle);
    if (pos == std::string::npos)
        throw std::runtime_error("fixture_models_with_uncert_scale: validated field not found in manifest");
    manifest.replace(pos, needle.size(),
                     needle + " \"uncert_scale_factor\": " + std::to_string(factor) + ",");

    std::ofstream out(manifest_path, std::ios::binary | std::ios::trunc);
    out << manifest;
    return dst_dir;
}

static rope::forecast::Config make_test_config() {
    rope::forecast::Config cfg;
    cfg.exported_dir          = fs::path(ROPE_FIXTURE_MODELS);
    cfg.driver_path           = fs::path(ROPE_FIXTURE_DIR) / "sw_test.csv";
    cfg.intra_threads_base    = 1;
    cfg.intra_threads_meta    = 1;
    cfg.intra_threads_decoder = 1;
    cfg.compute_uncertainty   = true;
    return cfg;
}

static const char* TEST_START = "2024-01-01 00:00:00";
static constexpr int TEST_HORIZON = 3;
// run()'s output spans hour 0 through hour TEST_HORIZON, inclusive.
static constexpr int TEST_H_LAT = TEST_HORIZON + 1;

TEST_CASE("Pipeline: loads successfully from synthetic fixtures") {
    auto pipe = rope::forecast::load(make_test_config());
    REQUIRE(pipe != nullptr);
}

TEST_CASE("Pipeline: run() returns correctly shaped ForecastGrid") {
    auto pipe = rope::forecast::load(make_test_config());
    auto grid = pipe->run(TEST_START, TEST_HORIZON);

    CHECK(grid.H == TEST_H_LAT);
    CHECK(static_cast<int>(grid.density.size())     == TEST_H_LAT * grid.shape.voxels());
    CHECK(static_cast<int>(grid.uncertainty.size()) == TEST_H_LAT * grid.shape.voxels());
    CHECK(static_cast<int>(grid.times.size())       == TEST_H_LAT);
}

TEST_CASE("Pipeline: density is positive everywhere") {
    auto pipe = rope::forecast::load(make_test_config());
    auto grid = pipe->run(TEST_START, TEST_HORIZON);
    for (float d : grid.density)
        CHECK(d > 0.0f);
}

TEST_CASE("Pipeline: uncertainty is non-negative everywhere") {
    auto pipe = rope::forecast::load(make_test_config());
    auto grid = pipe->run(TEST_START, TEST_HORIZON);
    for (float u : grid.uncertainty)
        CHECK(u >= 0.0f);
}

TEST_CASE("Pipeline: time steps are monotonically increasing") {
    auto pipe = rope::forecast::load(make_test_config());
    auto grid = pipe->run(TEST_START, TEST_HORIZON);
    for (int i = 1; i < grid.H; ++i)
        CHECK(grid.times[i] > grid.times[i - 1]);
}

TEST_CASE("Pipeline: uncertainty disabled sets it to zero") {
    auto cfg = make_test_config();
    cfg.compute_uncertainty = false;
    auto pipe = rope::forecast::load(cfg);
    auto grid = pipe->run(TEST_START, TEST_HORIZON);
    for (float u : grid.uncertainty)
        CHECK(u == 0.0f);
    for (float d : grid.density)
        CHECK(d > 0.0f);
}

TEST_CASE("Pipeline: run() is deterministic - repeated calls produce identical output") {
    auto pipe  = rope::forecast::load(make_test_config());
    auto grid1 = pipe->run(TEST_START, TEST_HORIZON);
    auto grid2 = pipe->run(TEST_START, TEST_HORIZON);

    CHECK(grid1.H == grid2.H);
    CHECK(grid1.times == grid2.times);
    CHECK(grid1.density == grid2.density);
    CHECK(grid1.uncertainty == grid2.uncertainty);
}

TEST_CASE("Pipeline: M=3 small ensemble produces correctly shaped ForecastGrid") {
    rope::forecast::Config cfg;
    cfg.exported_dir          = fs::path(ROPE_FIXTURE_DIR) / "test_models_m3";
    cfg.driver_path           = fs::path(ROPE_FIXTURE_DIR) / "sw_test.csv";
    cfg.intra_threads_base    = 1;
    cfg.intra_threads_meta    = 1;
    cfg.intra_threads_decoder = 1;
    cfg.compute_uncertainty   = false;

    auto pipe = rope::forecast::load(cfg);
    REQUIRE(pipe != nullptr);

    auto grid = pipe->run(TEST_START, TEST_HORIZON);
    CHECK(grid.H == TEST_H_LAT);
    CHECK(static_cast<int>(grid.density.size())     == TEST_H_LAT * grid.shape.voxels());
    CHECK(static_cast<int>(grid.uncertainty.size()) == TEST_H_LAT * grid.shape.voxels());
    CHECK(static_cast<int>(grid.times.size())       == TEST_H_LAT);
    for (float d : grid.density)
        CHECK(d > 0.0f);
}

TEST_CASE("Pipeline: split-decoder stages land in correct altitude ranges") {
    constexpr int SPLIT = 22;

    rope::forecast::Config cfg;
    cfg.exported_dir          = fs::path(ROPE_FIXTURE_DIR) / "test_models_split";
    cfg.driver_path           = fs::path(ROPE_FIXTURE_DIR) / "sw_test.csv";
    cfg.intra_threads_base    = 1;
    cfg.intra_threads_meta    = 1;
    cfg.intra_threads_decoder = 1;
    cfg.compute_uncertainty   = false;

    auto pipe = rope::forecast::load(cfg);
    REQUIRE(pipe != nullptr);

    auto grid = pipe->run(TEST_START, 1);  // horizon=1; hours 0..1, two frames
    REQUIRE(grid.H == 2);
    REQUIRE(static_cast<int>(grid.density.size()) == 2 * grid.shape.voxels());

    const int n_lst = grid.shape.n_lst, n_lat = grid.shape.n_lat, n_alt = grid.shape.n_alt;
    const int voxels = grid.shape.voxels();
    bool lo_ok = true, hi_ok = true;
    for (int t = 0; t < grid.H && (lo_ok || hi_ok); ++t)
        for (int lst = 0; lst < n_lst && (lo_ok || hi_ok); ++lst)
            for (int lat = 0; lat < n_lat && (lo_ok || hi_ok); ++lat) {
                const float* col = grid.density.data()
                                   + t * voxels + (lst * n_lat + lat) * n_alt;
                for (int alt = 0;     alt < SPLIT;  ++alt)
                    if (col[alt] != 1.0f)  { lo_ok = false; break; }
                for (int alt = SPLIT; alt < n_alt;   ++alt)
                    if (col[alt] != 10.0f) { hi_ok = false; break; }
            }
    CHECK(lo_ok);
    CHECK(hi_ok);
}

TEST_CASE("Pipeline: uncert_scale_factor scales uncertainty but not density") {
    constexpr float FACTOR = 2.5f;

    auto baseline_pipe = rope::forecast::load(make_test_config());
    auto baseline       = baseline_pipe->run(TEST_START, TEST_HORIZON);

    auto scaled_dir = fixture_models_with_uncert_scale(FACTOR, "rope_ptest_uncert_scale");
    auto cfg         = make_test_config();
    cfg.exported_dir = scaled_dir;
    auto scaled_pipe = rope::forecast::load(cfg);
    auto scaled      = scaled_pipe->run(TEST_START, TEST_HORIZON);

    REQUIRE(scaled.uncertainty.size() == baseline.uncertainty.size());
    CHECK(scaled.density == baseline.density);
    // Byte-identical models + thread counts make pre-scale uncertainty bit-reproducible (determinism invariant).
    for (std::size_t i = 0; i < baseline.uncertainty.size(); ++i)
        CHECK(scaled.uncertainty[i] == baseline.uncertainty[i] * FACTOR);
}

TEST_CASE("Pipeline: default uncert_scale_factor (1.0, explicit) matches the implicit default") {
    auto baseline_pipe = rope::forecast::load(make_test_config());
    auto baseline       = baseline_pipe->run(TEST_START, TEST_HORIZON);

    auto explicit_dir = fixture_models_with_uncert_scale(1.0, "rope_ptest_uncert_default_explicit");
    auto cfg           = make_test_config();
    cfg.exported_dir   = explicit_dir;
    auto explicit_pipe = rope::forecast::load(cfg);
    auto explicit_grid = explicit_pipe->run(TEST_START, TEST_HORIZON);

    CHECK(explicit_grid.density == baseline.density);
    CHECK(explicit_grid.uncertainty == baseline.uncertainty);
}

// Config for the mixed discrete + continuous (ODE) fixture: members 0-1 zero-Gemm, member 2 linear vector field.
static rope::forecast::Config make_ode_config(bool uncertainty) {
    auto cfg = make_test_config();
    cfg.exported_dir        = fs::path(ROPE_FIXTURE_DIR) / "test_models_ode";
    cfg.compute_uncertainty = uncertainty;
    return cfg;
}

TEST_CASE("Pipeline: mixed discrete + continuous ensemble produces a valid ForecastGrid") {
    auto pipe = rope::forecast::load(make_ode_config(true));
    REQUIRE(pipe != nullptr);
    auto grid = pipe->run(TEST_START, TEST_HORIZON);
    CHECK(grid.H == TEST_H_LAT);
    CHECK(static_cast<int>(grid.density.size())     == TEST_H_LAT * grid.shape.voxels());
    CHECK(static_cast<int>(grid.uncertainty.size()) == TEST_H_LAT * grid.shape.voxels());
    for (float d : grid.density)     CHECK(d > 0.0f);
    for (float u : grid.uncertainty) CHECK(u >= 0.0f);
}

TEST_CASE("Pipeline: continuous member contributes to the fused latent trajectory") {
    auto pipe = rope::forecast::load(make_ode_config(false));
    std::vector<float> lat;
    pipe->run(TEST_START, TEST_HORIZON, &lat);
    const int K = pipe->latent_dim();
    REQUIRE(static_cast<int>(lat.size()) == TEST_H_LAT * K);

    for (int k = 0; k < K; ++k) CHECK(lat[k] == 0.0f);  // IC latents are zero
    for (int t = 1; t < TEST_H_LAT; ++t) {
        CHECK(lat[t * K] > 0.0f);  // discrete members output 0; only the ODE member can lift this
        for (int k = 1; k < K; ++k)
            CHECK(lat[t * K + k] == lat[t * K]);  // field is symmetric across latents
    }
}

TEST_CASE("Pipeline: load logs one line per member with model kind, backend, architecture, dynamics and rollout") {
    auto cfg = make_ode_config(false);
    std::vector<std::string> lines;
    cfg.log = [&](std::string_view l) { lines.emplace_back(l); };
    rope::forecast::load(cfg);
    const auto has = [&](const std::string& s) {
        for (const auto& l : lines) if (l.find(s) != std::string::npos) return true;
        return false;
    };
    CHECK(has("base_models[0]: neural_net/onnx (lstm), discrete, rollout sliding_window"));
    CHECK(has("base_models[2]: neural_net/onnx (neural_ode), continuous, rollout explicit_rk"));
    CHECK(has("meta_model: neural_net/onnx"));
}

// Config for the SINDy fixture: test_models_ode with member 2's field as a rope-sindy artifact.
static rope::forecast::Config make_sindy_config(bool uncertainty) {
    auto cfg = make_ode_config(uncertainty);
    cfg.exported_dir = fs::path(ROPE_FIXTURE_DIR) / "test_models_sindy";
    return cfg;
}

TEST_CASE("Pipeline: SINDy member produces a valid, deterministic ForecastGrid") {
    auto pipe = rope::forecast::load(make_sindy_config(true));
    std::vector<float> l1, l2;
    auto g1 = pipe->run(TEST_START, TEST_HORIZON, &l1);
    auto g2 = pipe->run(TEST_START, TEST_HORIZON, &l2);
    CHECK(static_cast<int>(g1.density.size()) == TEST_H_LAT * g1.shape.voxels());
    for (float d : g1.density)     CHECK(d > 0.0f);
    for (float u : g1.uncertainty) CHECK(u >= 0.0f);
    CHECK(l1 == l2);
    CHECK(g1.density == g2.density);
}

TEST_CASE("Pipeline: SINDy member matches the same field exported as ONNX") {
    std::vector<float> l_sindy, l_onnx;
    rope::forecast::load(make_sindy_config(false))->run(TEST_START, TEST_HORIZON, &l_sindy);
    rope::forecast::load(make_ode_config(false))->run(TEST_START, TEST_HORIZON, &l_onnx);
    REQUIRE(l_sindy.size() == l_onnx.size());
    float max_diff = 0.0f, max_abs = 0.0f;
    for (std::size_t i = 0; i < l_sindy.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(l_sindy[i] - l_onnx[i]));
        max_abs  = std::max(max_abs, std::abs(l_onnx[i]));
    }
    INFO("max |sindy - onnx| = " << max_diff);
    CHECK(max_abs > 0.0f);
    CHECK(max_diff <= 1e-5f);  // ORT float32 Gemm vs SINDy double accumulation
}

TEST_CASE("Pipeline: SINDy member load log names kind without backend") {
    auto cfg = make_sindy_config(false);
    std::vector<std::string> lines;
    cfg.log = [&](std::string_view l) { lines.emplace_back(l); };
    rope::forecast::load(cfg);
    bool found = false;
    for (const auto& l : lines)
        found |= l.find("base_models[2]: sindy (sindy_linear), continuous, rollout explicit_rk") != std::string::npos;
    CHECK(found);
}

TEST_CASE("Pipeline: mixed ensemble run() is deterministic") {
    auto pipe = rope::forecast::load(make_ode_config(true));
    std::vector<float> l1, l2;
    auto g1 = pipe->run(TEST_START, TEST_HORIZON, &l1);
    auto g2 = pipe->run(TEST_START, TEST_HORIZON, &l2);
    CHECK(l1 == l2);
    CHECK(g1.density == g2.density);
    CHECK(g1.uncertainty == g2.uncertainty);
}

TEST_CASE("Pipeline: mixed ensemble streaming output is chunk-size invariant") {
    auto pipe = rope::forecast::load(make_ode_config(true));
    auto whole = pipe->run(TEST_START, TEST_HORIZON);

    std::vector<float> dens, unc;
    pipe->run_streaming(TEST_START, TEST_HORIZON, 1,
        [&](int, std::span<const std::int64_t>, std::span<const float> d, std::span<const float> u) {
            dens.insert(dens.end(), d.begin(), d.end());
            unc.insert(unc.end(), u.begin(), u.end());
        }, nullptr);
    CHECK(dens == whole.density);
    CHECK(unc == whole.uncertainty);
}
