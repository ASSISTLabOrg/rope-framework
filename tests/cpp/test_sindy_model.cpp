#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "backends/models/sindy_model.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rope::forecast;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;
namespace fs = std::filesystem;

namespace {

const std::vector<std::string> DRIVERS = {"f10"};

// P=2 field over (z0, z1, f10): dz0 = 0.1 - 0.5 z0 + 2 z0^3 f10; dz1 = 1e-3 z0 f10 - 0.25 sin(2 z1) + 0.3 cos(0.5 f10).
const char* FIELD = R"({
  "format": "rope-sindy", "format_version": 1, "state_dim": 2, "inputs": ["z0", "z1", "f10"],
  "terms": [
    {"factors": []},
    {"factors": [{"input": 0, "fn": "pow", "n": 1}]},
    {"factors": [{"input": 0, "fn": "pow", "n": 1}, {"input": 2, "fn": "pow", "n": 1}]},
    {"factors": [{"input": 1, "fn": "sin", "freq": 2.0}]},
    {"factors": [{"input": 0, "fn": "pow", "n": 3}, {"input": 2, "fn": "pow", "n": 1}]},
    {"factors": [{"input": 2, "fn": "cos", "freq": 0.5}]},
    {"factors": [{"input": 1, "fn": "pow", "n": 2}]}
  ],
  "coefficients": [[0, 0, 0.1], [1, 0, -0.5], [2, 1, 0.001], [3, 1, -0.25], [4, 0, 2.0], [5, 1, 0.3]]
})";

// Hand-computed FIELD at one input row.
std::vector<double> field_ref(double z0, double z1, double f) {
    return {0.1 - 0.5 * z0 + 2.0 * z0 * z0 * z0 * f,
            0.001 * z0 * f - 0.25 * std::sin(2.0 * z1) + 0.3 * std::cos(0.5 * f)};
}

// FIELD with `from` replaced by `to` (must occur exactly once).
std::string field_with(const std::string& from, const std::string& to) {
    std::string s = FIELD;
    const auto pos = s.find(from);
    REQUIRE(pos != std::string::npos);
    REQUIRE(s.find(from, pos + 1) == std::string::npos);
    return s.replace(pos, from.size(), to);
}

// Reads a rope-registry artifact fixture as text.
std::string registry_artifact(const char* name) {
    const fs::path p = fs::path(ROPE_REGISTRY_DIR) / "tests" / "fixtures" / "artifacts" / name;
    REQUIRE(fs::exists(p));
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

TEST_CASE("SindyModel: evaluates constant, linear, cross, pow, sin and cos terms") {
    SindyModel m(parse_sindy_artifact(FIELD, DRIVERS, ""), "field");
    const std::vector<float> in = {0.3f, -0.2f, 1.5f, -1.1f, 0.7f, -0.4f};  // B=2
    std::vector<int64_t> shape;
    const auto out = m.infer(in, {2, 3}, shape);
    REQUIRE(shape == std::vector<int64_t>{2, 2});
    for (int b = 0; b < 2; ++b) {
        const auto r = field_ref(in[b * 3], in[b * 3 + 1], in[b * 3 + 2]);
        CHECK_THAT(out[b * 2], WithinAbs(r[0], 1e-6));
        CHECK_THAT(out[b * 2 + 1], WithinAbs(r[1], 1e-6));
    }
}

TEST_CASE("SindyModel: try_infer_into equals infer bit-for-bit and is deterministic") {
    SindyModel m(parse_sindy_artifact(FIELD, DRIVERS, ""), "field");
    std::vector<float> in = {0.3f, -0.2f, 1.5f, -1.1f, 0.7f, -0.4f};
    std::vector<int64_t> shape;
    const auto a = m.infer(in, {2, 3}, shape);
    std::vector<float> b(4), c(4);
    REQUIRE(m.try_infer_into(in.data(), {2, 3}, b.data(), {2, 2}));
    REQUIRE(m.try_infer_into(in.data(), {2, 3}, c.data(), {2, 2}));
    CHECK(a == b);
    CHECK(b == c);
}

TEST_CASE("SindyModel: wrong input or output shape throws") {
    SindyModel m(parse_sindy_artifact(FIELD, DRIVERS, ""), "field");
    std::vector<int64_t> shape;
    CHECK_THROWS_WITH(m.infer(std::vector<float>(4), {1, 4}, shape), ContainsSubstring("[B, 3]"));
    CHECK_THROWS_AS(m.infer(std::vector<float>(3), {3}, shape), std::runtime_error);
    CHECK_THROWS_AS(m.infer(std::vector<float>(5), {2, 3}, shape), std::runtime_error);
    std::vector<float> in(3), out(3);
    CHECK_THROWS_AS(m.try_infer_into(in.data(), {1, 3}, out.data(), {1, 3}), std::runtime_error);
}

TEST_CASE("parse_sindy_artifact: rule violations throw") {
    struct Case { const char* name; std::string text; const char* fragment; };
    const Case cases[] = {
        {"format", field_with(R"("rope-sindy")", R"("pysindy")"), "format"},
        {"version", field_with(R"("format_version": 1)", R"("format_version": 2)"), "format_version"},
        {"driver order", field_with(R"(["z0", "z1", "f10"])", R"(["z0", "z1", "kp"])"), "driver_columns"},
        {"state names", field_with(R"(["z0", "z1", "f10"])", R"(["z1", "z0", "f10"])"), "inputs"},
        {"bad fn", field_with(R"("fn": "sin")", R"("fn": "tanh")"), "unknown fn"},
        {"pow zero", field_with(R"("n": 3)", R"("n": 0)"), "'n'"},
        {"pow huge", field_with(R"("n": 3)", R"("n": 65)"), "'n'"},
        {"input range", field_with(R"({"input": 1, "fn": "sin")", R"({"input": 3, "fn": "sin")"), "out of range"},
        {"pow freq", field_with(R"("fn": "pow", "n": 3})", R"("fn": "pow", "n": 3, "freq": 1.0})"), "unknown key"},
        {"term range", field_with("[5, 1, 0.3]", "[7, 1, 0.3]"), "term 7"},
        {"output range", field_with("[5, 1, 0.3]", "[5, 2, 0.3]"), "output 2"},
        {"duplicate", field_with("[5, 1, 0.3]", "[5, 1, 0.3], [5, 1, 0.4]"), "duplicates"},
        {"not triplet", field_with("[5, 1, 0.3]", "[5, 1]"), "[term, output, value]"},
        {"inf", field_with("[5, 1, 0.3]", "[5, 1, 1e999]"), "1e999"},  // nlohmann rejects overflow at parse
        {"no terms", field_with(R"("terms": [)", R"("terms": [], "x": [)"), "unknown key"},
        {"extra key", field_with(R"("state_dim": 2)", R"("state_dim": 2, "library": "poly")"), "unknown key"},
        {"json", "{", "malformed"},
    };
    for (const auto& c : cases) {
        INFO(c.name);
        CHECK_THROWS_WITH(parse_sindy_artifact(c.text, DRIVERS, "m: "), ContainsSubstring(c.fragment));
    }
}

TEST_CASE("parse_sindy_artifact: agrees with rope-registry artifact fixtures") {
    CHECK_NOTHROW(parse_sindy_artifact(registry_artifact("valid_sindy.json"), DRIVERS, ""));
    for (const char* name : {"invalid_sindy_bad_fn.json", "invalid_sindy_pow_zero.json",
                             "invalid_sindy_bad_format_version.json", "invalid_sindy_input_out_of_range.json",
                             "invalid_sindy_output_out_of_range.json", "invalid_sindy_term_out_of_range.json",
                             "invalid_sindy_duplicate_coeff.json", "invalid_sindy_bad_state_inputs.json"}) {
        INFO(name);
        CHECK_THROWS_AS(parse_sindy_artifact(registry_artifact(name), DRIVERS, ""), std::runtime_error);
    }
}

TEST_CASE("load_sindy_artifact: missing file throws naming the path") {
    CHECK_THROWS_WITH(load_sindy_artifact(fs::temp_directory_path() / "rope_no_such.sindy.json", DRIVERS, "m: "),
                      ContainsSubstring("rope_no_such.sindy.json"));
}
