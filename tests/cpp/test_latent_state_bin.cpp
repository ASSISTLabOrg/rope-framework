#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "rope/io/latent_state_bin.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Catch::Matchers::ContainsSubstring;
using rope::io::LatentState;
using rope::io::LatentStateBin;

// Builds a valid N-step, K-dim hourly state starting at t0.
static LatentState make_state(int n, int k, std::int64_t t0 = 1704067200) {
    LatentState s;
    s.kind        = "stacked_ensemble";
    s.fingerprint = 0x0123456789abcdefull;
    s.k           = k;
    for (int i = 0; i < n; ++i) s.times.push_back(t0 + 3600LL * i);
    for (int i = 0; i < n * k; ++i) s.latent.push_back(0.25f * static_cast<float>(i) - 1.0f);
    return s;
}

// Raw byte contents of `p`.
static std::vector<char> read_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Overwrites `p` with `bytes`.
static void write_bytes(const fs::path& p, const std::vector<char>& bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

TEST_CASE("LatentStateBin: save/load round-trips every field exactly") {
    auto path = fs::temp_directory_path() / "rope_lsbin_roundtrip.lsbin";
    const LatentState in = make_state(5, 3);
    LatentStateBin::save(in, path);
    const LatentState out = LatentStateBin::load(path);
    CHECK(out.kind == in.kind);
    CHECK(out.fingerprint == in.fingerprint);
    CHECK(out.k == in.k);
    CHECK(out.times == in.times);
    CHECK(out.latent == in.latent);
    CHECK(out.n_steps() == 5);
    fs::remove(path);
}

TEST_CASE("LatentStateBin: save leaves no temp file behind") {
    auto dir = fs::temp_directory_path() / "rope_lsbin_tmpcheck";
    fs::remove_all(dir);
    fs::create_directories(dir);
    LatentStateBin::save(make_state(2, 2), dir / "s.lsbin");
    int n_files = 0;
    for ([[maybe_unused]] const auto& e : fs::directory_iterator(dir)) ++n_files;
    CHECK(n_files == 1);
    fs::remove_all(dir);
}

TEST_CASE("LatentStateBin: load of a missing file throws") {
    CHECK_THROWS_WITH(LatentStateBin::load(fs::temp_directory_path() / "rope_lsbin_missing.lsbin"),
                      ContainsSubstring("cannot open"));
}

TEST_CASE("LatentStateBin: bad magic throws") {
    auto path = fs::temp_directory_path() / "rope_lsbin_badmagic.lsbin";
    LatentStateBin::save(make_state(2, 2), path);
    auto bytes = read_bytes(path);
    bytes[0] = 'X';
    write_bytes(path, bytes);
    CHECK_THROWS_WITH(LatentStateBin::load(path), ContainsSubstring("bad magic"));
    fs::remove(path);
}

TEST_CASE("LatentStateBin: unsupported version throws") {
    auto path = fs::temp_directory_path() / "rope_lsbin_badversion.lsbin";
    LatentStateBin::save(make_state(2, 2), path);
    auto bytes = read_bytes(path);
    bytes[4] = 99;
    write_bytes(path, bytes);
    CHECK_THROWS_WITH(LatentStateBin::load(path), ContainsSubstring("unsupported version"));
    fs::remove(path);
}

TEST_CASE("LatentStateBin: truncated file throws") {
    auto path = fs::temp_directory_path() / "rope_lsbin_truncated.lsbin";
    LatentStateBin::save(make_state(3, 2), path);
    auto bytes = read_bytes(path);
    bytes.resize(bytes.size() - 4);
    write_bytes(path, bytes);
    CHECK_THROWS_WITH(LatentStateBin::load(path), ContainsSubstring("truncated"));
    fs::remove(path);
}

TEST_CASE("LatentStateBin: trailing bytes throw") {
    auto path = fs::temp_directory_path() / "rope_lsbin_trailing.lsbin";
    LatentStateBin::save(make_state(3, 2), path);
    auto bytes = read_bytes(path);
    bytes.push_back(0);
    write_bytes(path, bytes);
    CHECK_THROWS_WITH(LatentStateBin::load(path), ContainsSubstring("trailing bytes"));
    fs::remove(path);
}

TEST_CASE("LatentStateBin: save rejects malformed states without touching the target") {
    auto path = fs::temp_directory_path() / "rope_lsbin_reject.lsbin";
    fs::remove(path);

    SECTION("empty") {
        LatentState s = make_state(1, 2);
        s.times.clear();
        s.latent.clear();
        CHECK_THROWS_WITH(LatentStateBin::save(s, path), ContainsSubstring("no timesteps"));
    }
    SECTION("non-hourly times") {
        LatentState s = make_state(3, 2);
        s.times[2] += 60;
        CHECK_THROWS_WITH(LatentStateBin::save(s, path), ContainsSubstring("hourly-contiguous"));
    }
    SECTION("NaN latent") {
        LatentState s = make_state(3, 2);
        s.latent[4] = std::numeric_limits<float>::quiet_NaN();
        CHECK_THROWS_WITH(LatentStateBin::save(s, path), ContainsSubstring("non-finite"));
    }
    SECTION("latent size mismatch") {
        LatentState s = make_state(3, 2);
        s.latent.pop_back();
        CHECK_THROWS_WITH(LatentStateBin::save(s, path), ContainsSubstring("expected n_steps*latent_dim"));
    }
    CHECK_FALSE(fs::exists(path));
}

TEST_CASE("LatentStateBin: load rejects non-hourly times written by another producer") {
    auto path = fs::temp_directory_path() / "rope_lsbin_gap.lsbin";
    LatentStateBin::save(make_state(3, 2), path);
    auto bytes = read_bytes(path);
    // times[2] lives at 28 + kind_len + 2*8; bump it by one hour.
    const std::size_t off = 28 + std::string("stacked_ensemble").size() + 16;
    std::int64_t t = 0;
    std::memcpy(&t, bytes.data() + off, 8);
    t += 3600;
    std::memcpy(bytes.data() + off, &t, 8);
    write_bytes(path, bytes);
    CHECK_THROWS_WITH(LatentStateBin::load(path), ContainsSubstring("hourly-contiguous"));
    fs::remove(path);
}
