#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "rope/core/datetime.h"
#include "rope/forecast/pipeline.h"
#include "rope/io/config_reader.h"
#include "rope/io/latent_state_bin.h"
#include "rope/io/model_manifest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Catch::Matchers::ContainsSubstring;
using rope::io::LatentState;
using rope::io::LatentStateBin;

namespace {

const char* RUN_START     = "2024-01-01 00:00:00";
const char* RESTART_START = "2024-01-01 10:00:00";
constexpr int RUN_HORIZON     = 20;
constexpr int RESTART_HOUR    = 10;
constexpr int RESTART_HORIZON = 8;

// Fixture config against `exported_dir`, optionally restarting from `restart`.
rope::forecast::Config make_config(const fs::path& exported_dir = ROPE_FIXTURE_MODELS,
                                   const fs::path& restart = {}) {
    rope::forecast::Config cfg;
    cfg.exported_dir          = exported_dir;
    cfg.driver_path           = fs::path(ROPE_FIXTURE_DIR) / "sw_test_long.csv";
    cfg.intra_threads_base    = 1;
    cfg.intra_threads_meta    = 1;
    cfg.intra_threads_decoder = 1;
    cfg.compute_uncertainty   = true;
    cfg.restart_path          = restart;
    return cfg;
}

// Runs the fixture model from RUN_START and returns its latent trajectory as a restart state.
LatentState capture_state(const fs::path& exported_dir = ROPE_FIXTURE_MODELS) {
    auto pipe = rope::forecast::load(make_config(exported_dir));
    LatentState s;
    s.kind        = pipe->model_kind();
    s.k           = pipe->latent_dim();
    s.fingerprint = rope::io::model_fingerprint(exported_dir, rope::io::ModelManifest::load(exported_dir));
    pipe->run_streaming(RUN_START, RUN_HORIZON, RUN_HORIZON + 1,
        [](int, std::span<const std::int64_t>, std::span<const float>, std::span<const float>) {},
        [&](std::span<const std::int64_t> t, std::span<const float> lm) {
            s.times.assign(t.begin(), t.end());
            s.latent.assign(lm.begin(), lm.end());
        });
    return s;
}

// The captured trajectory's times/identity with distinct nonzero latents (the fixture's own latents are all zero).
LatentState synthetic_state() {
    LatentState s = capture_state();
    for (std::size_t i = 0; i < s.latent.size(); ++i)
        s.latent[i] = 0.5f + 0.01f * static_cast<float>(i);
    return s;
}

// Saves `s` under the temp dir as `name` and returns the path.
fs::path save_state(const LatentState& s, const char* name) {
    fs::path p = fs::temp_directory_path() / name;
    LatentStateBin::save(s, p);
    return p;
}

// Copies the fixture model dir to a fresh temp dir named `name`.
fs::path copy_fixture(const char* name) {
    fs::path dst = fs::temp_directory_path() / name;
    fs::remove_all(dst);
    fs::create_directories(dst);
    fs::copy(fs::path(ROPE_FIXTURE_MODELS), dst, fs::copy_options::recursive);
    return dst;
}

// Writes `body` to a temp rope.conf named `name` and returns its path.
fs::path write_conf(const char* name, const std::string& body) {
    fs::path p = fs::temp_directory_path() / name;
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << "[paths]\nexported_dir = " << ROPE_FIXTURE_MODELS << "\n" << body;
    return p;
}

} // namespace

TEST_CASE("Restart: a captured trajectory saves and restarts cleanly") {
    const LatentState s = capture_state();
    REQUIRE(s.n_steps() == RUN_HORIZON + 1);
    const fs::path p = save_state(s, "rope_restart_captured.lsbin");
    CHECK_NOTHROW(rope::forecast::load(make_config(ROPE_FIXTURE_MODELS, p))
                      ->run(RESTART_START, RESTART_HORIZON));
    fs::remove(p);
}

TEST_CASE("Restart: hour-0 latent of a restarted run equals the saved latent at that hour") {
    const LatentState s = synthetic_state();
    const fs::path p = save_state(s, "rope_restart_roundtrip.lsbin");

    auto pipe = rope::forecast::load(make_config(ROPE_FIXTURE_MODELS, p));
    std::vector<float> mu;
    auto grid = pipe->run(RESTART_START, RESTART_HORIZON, &mu);

    const int K = s.k;
    REQUIRE(static_cast<int>(mu.size()) == (RESTART_HORIZON + 1) * K);
    CHECK(grid.times.front() == rope::parse_datetime(RESTART_START));
    CHECK(s.times[RESTART_HOUR] == rope::parse_datetime(RESTART_START));
    for (int k = 0; k < K; ++k) {
        const float saved = s.latent[static_cast<std::size_t>(RESTART_HOUR) * K + k];
        CHECK(std::abs(mu[k] - saved) <= 1e-5f * std::max(1.0f, std::abs(saved)));
    }
    for (float d : grid.density) CHECK(d > 0.0f);
    for (float u : grid.uncertainty) CHECK(u >= 0.0f);
    fs::remove(p);
}

TEST_CASE("Restart: repeated restarted runs are deterministic") {
    const fs::path p = save_state(capture_state(), "rope_restart_determinism.lsbin");
    auto pipe = rope::forecast::load(make_config(ROPE_FIXTURE_MODELS, p));
    auto g1 = pipe->run(RESTART_START, RESTART_HORIZON);
    auto g2 = pipe->run(RESTART_START, RESTART_HORIZON);
    CHECK(g1.times == g2.times);
    CHECK(g1.density == g2.density);
    CHECK(g1.uncertainty == g2.uncertainty);
    fs::remove(p);
}

TEST_CASE("Restart: differs from the manifest IC (the IC table is not consulted)") {
    const fs::path p = save_state(synthetic_state(), "rope_restart_differs.lsbin");
    std::vector<float> restarted, table_ic;
    rope::forecast::load(make_config(ROPE_FIXTURE_MODELS, p))->run(RESTART_START, RESTART_HORIZON, &restarted);
    rope::forecast::load(make_config())->run(RESTART_START, RESTART_HORIZON, &table_ic);
    CHECK(restarted != table_ic);
    fs::remove(p);
}

TEST_CASE("Restart: works with the model's IC table removed") {
    const fs::path dir = copy_fixture("rope_restart_no_ic_table");
    const fs::path p = save_state(capture_state(dir), "rope_restart_no_ic_table.lsbin");
    fs::remove(dir / "ic_table.icbin");
    fs::remove(dir / "ic_table.csv");
    CHECK_NOTHROW(rope::forecast::load(make_config(dir, p))->run(RESTART_START, RESTART_HORIZON));
    CHECK_THROWS(rope::forecast::load(make_config(dir)));
    fs::remove(p);
    fs::remove_all(dir);
}

TEST_CASE("Restart: a window the state does not cover fails loudly") {
    const fs::path p = save_state(capture_state(), "rope_restart_uncovered.lsbin");
    auto pipe = rope::forecast::load(make_config(ROPE_FIXTURE_MODELS, p));
    // seq_len=3 history ending at RUN_START needs 2023-12-31T22, which precedes the state.
    CHECK_THROWS_WITH(pipe->run(RUN_START, 2),
                      ContainsSubstring("no latent at 2023-12-31T22:00:00"));
    fs::remove(p);
}

TEST_CASE("Restart: state from a different model is rejected at load") {
    const LatentState good = capture_state();

    SECTION("kind mismatch") {
        LatentState s = good;
        s.kind = "other_kind";
        const fs::path p = save_state(s, "rope_restart_badkind.lsbin");
        CHECK_THROWS_WITH(rope::forecast::load(make_config(ROPE_FIXTURE_MODELS, p)),
                          ContainsSubstring("kind 'other_kind'"));
        fs::remove(p);
    }
    SECTION("latent_dim mismatch") {
        LatentState s = good;
        s.k += 1;
        s.latent.resize(s.times.size() * static_cast<std::size_t>(s.k), 0.0f);
        const fs::path p = save_state(s, "rope_restart_badk.lsbin");
        CHECK_THROWS_WITH(rope::forecast::load(make_config(ROPE_FIXTURE_MODELS, p)),
                          ContainsSubstring("latent_dim"));
        fs::remove(p);
    }
    SECTION("fingerprint mismatch") {
        const fs::path dir = copy_fixture("rope_restart_other_model");
        std::ofstream(dir / "model_manifest.json", std::ios::binary | std::ios::app) << "\n";
        const fs::path p = save_state(good, "rope_restart_badfp.lsbin");
        CHECK_THROWS_WITH(rope::forecast::load(make_config(dir, p)),
                          ContainsSubstring("fingerprint"));
        fs::remove(p);
        fs::remove_all(dir);
    }
    SECTION("missing file") {
        CHECK_THROWS_WITH(
            rope::forecast::load(make_config(ROPE_FIXTURE_MODELS,
                                             fs::temp_directory_path() / "rope_restart_nope.lsbin")),
            ContainsSubstring("cannot open restart file"));
    }
}

TEST_CASE("Restart config: [restart] section selects and resolves the restart path") {
    SECTION("absent section leaves restart off") {
        auto conf = write_conf("rope_restart_absent.conf", "");
        CHECK(rope::forecast::config_from_reader(rope::io::ConfigReader{conf}, conf.parent_path())
                  .restart_path.empty());
    }
    SECTION("restart = false ignores path") {
        auto conf = write_conf("rope_restart_false.conf", "[restart]\nrestart = false\npath = s.lsbin\n");
        CHECK(rope::forecast::config_from_reader(rope::io::ConfigReader{conf}, conf.parent_path())
                  .restart_path.empty());
    }
    SECTION("restart = true resolves path against the config dir") {
        auto conf = write_conf("rope_restart_true.conf", "[restart]\nrestart = true\npath = s.lsbin\n");
        CHECK(rope::forecast::config_from_reader(rope::io::ConfigReader{conf}, conf.parent_path())
                  .restart_path == conf.parent_path() / "s.lsbin");
    }
    SECTION("restart = true without path throws") {
        auto conf = write_conf("rope_restart_nopath.conf", "[restart]\nrestart = true\n");
        CHECK_THROWS_WITH(
            rope::forecast::config_from_reader(rope::io::ConfigReader{conf}, conf.parent_path()),
            ContainsSubstring("requires a non-empty restart.path"));
    }
    SECTION("non-boolean restart value throws") {
        auto conf = write_conf("rope_restart_bad.conf", "[restart]\nrestart = yes\npath = s.lsbin\n");
        CHECK_THROWS_WITH(
            rope::forecast::config_from_reader(rope::io::ConfigReader{conf}, conf.parent_path()),
            ContainsSubstring("must be 'true' or 'false'"));
    }
}
