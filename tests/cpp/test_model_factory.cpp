#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "backends/models/model_factory.h"
#include "rope/io/model_manifest.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rope::forecast;
using rope::io::MemberDynamics;
using rope::io::ModelBlockSpec;
using rope::io::RuntimeRequirements;
using Catch::Matchers::ContainsSubstring;
namespace fs = std::filesystem;

namespace {

// neural_net block with the given params JSON.
ModelBlockSpec neural_net(const std::string& params_json) {
    return {"neural_net", params_json};
}

// Runtime requirements with ORT and LibTorch both set.
RuntimeRequirements both_runtimes() {
    return {"1.25", "2.5"};
}

// Copies a rope-registry fixture into a temp exported_dir and loads it.
rope::io::ModelManifest load_registry_fixture(const char* name) {
    const fs::path src = fs::path(ROPE_REGISTRY_DIR) / "tests" / "fixtures" / name;
    REQUIRE(fs::exists(src));
    const fs::path dir = fs::temp_directory_path() / (std::string("rope_model_fixture_") + name);
    fs::create_directories(dir);
    fs::copy_file(src, dir / "model_manifest.json", fs::copy_options::overwrite_existing);
    return rope::io::ModelManifest::load(dir);
}

// Runs check_model_block on every member and the meta model; true if any throws.
bool any_block_throws(const rope::io::ModelManifest& m) {
    const auto& se = *m.stacked_ensemble;
    bool threw = false;
    for (int i = 0; i < static_cast<int>(se.base_models.size()); ++i) {
        try { check_model_block(se.base_models[i].model, se.base_models[i].dynamics, m.runtime_requirements,
                                "base_models[" + std::to_string(i) + "]"); }
        catch (const std::runtime_error&) { threw = true; }
    }
    try { check_model_block(se.meta_model.model, MemberDynamics::DISCRETE, m.runtime_requirements, "meta_model"); }
    catch (const std::runtime_error&) { threw = true; }
    return threw;
}

} // namespace

TEST_CASE("known_model_kinds() matches stable rope-registry/model_kinds.json, including dynamics") {
    std::ifstream f(fs::path(ROPE_REGISTRY_DIR) / "model_kinds.json");
    REQUIRE(f.is_open());
    std::map<std::string, std::set<std::string>> registry;
    for (const auto& e : nlohmann::json::parse(f))
        if (e.at("status").get<std::string>() == "stable")
            registry[e.at("kind").get<std::string>()] = e.at("dynamics").get<std::set<std::string>>();

    std::map<std::string, std::set<std::string>> known;
    for (const auto& k : known_model_kinds())
        for (auto d : k.dynamics)
            known[k.kind].insert(rope::io::dynamics_name(d));

    CHECK(known == registry);
}

TEST_CASE("check_model_block: valid neural_net params pass for both dynamics") {
    const auto b = neural_net(R"({"file":"a.onnx","backend":"onnx","inter_op_threads":2})");
    CHECK_NOTHROW(check_model_block(b, MemberDynamics::DISCRETE, both_runtimes(), "base_models[0]"));
    CHECK_NOTHROW(check_model_block(b, MemberDynamics::CONTINUOUS, both_runtimes(), "base_models[0]"));
    CHECK(describe_model(b) == "neural_net/onnx");
}

TEST_CASE("check_model_block: unknown kind throws and names the owner") {
    CHECK_THROWS_WITH(check_model_block({"sindy_library", "{}"}, MemberDynamics::CONTINUOUS, both_runtimes(),
                                        "base_models[4]"),
                      ContainsSubstring("base_models[4]") && ContainsSubstring("unknown model kind"));
}

TEST_CASE("check_model_block: invalid neural_net params throw") {
    for (const char* p : {
             R"({"backend":"onnx","inter_op_threads":1})",
             R"({"file":"","backend":"onnx","inter_op_threads":1})",
             R"({"file":"a.onnx","inter_op_threads":1})",
             R"({"file":"a.onnx","backend":"tensorrt","inter_op_threads":1})",
             R"({"file":"a.onnx","backend":"onnx"})",
             R"({"file":"a.onnx","backend":"onnx","inter_op_threads":0})",
             R"({"file":"a.onnx","backend":"onnx","inter_op_threads":1,"device":"cuda"})",
             R"([1])",
             R"(not json)"}) {
        INFO(p);
        CHECK_THROWS_AS(check_model_block(neural_net(p), MemberDynamics::DISCRETE, both_runtimes(), "meta_model"),
                        std::runtime_error);
    }
}

TEST_CASE("check_model_block: backend without its runtime requirement throws") {
    CHECK_THROWS_WITH(check_model_block(neural_net(R"({"file":"a.onnx","backend":"onnx","inter_op_threads":1})"),
                                        MemberDynamics::DISCRETE, RuntimeRequirements{}, "meta_model"),
                      ContainsSubstring("meta_model") &&
                      ContainsSubstring("runtime_requirements.onnxruntime is not set"));
    CHECK_THROWS_WITH(check_model_block(neural_net(R"({"file":"a.pt","backend":"libtorch","inter_op_threads":1})"),
                                        MemberDynamics::DISCRETE, RuntimeRequirements{"1.25", ""}, "base_models[1]"),
                      ContainsSubstring("runtime_requirements.libtorch is not set"));
}

TEST_CASE("make_model: rejects invalid blocks before touching the file") {
    const ModelLoadContext ctx{fs::temp_directory_path(), both_runtimes(), {}, 1, "cpu"};
    CHECK_THROWS_WITH(make_model(ModelBlockSpec{"sindy_library", "{}"}, ctx, "base_models[0]"),
                      ContainsSubstring("unknown model kind"));
    CHECK_THROWS_WITH(make_model(neural_net(R"({"file":"a.onnx","backend":"onnx"})"), ctx, "base_models[0]"),
                      ContainsSubstring("inter_op_threads"));
}

TEST_CASE("make_model: registry model-level invalid fixtures load in io but fail check_model_block") {
    for (const char* name : {"invalid_model_unknown_kind.json", "invalid_model_bad_params.json",
                             "invalid_model_meta_bad_params.json", "invalid_model_sindy_discrete.json",
                             "invalid_model_sindy_bad_params.json"}) {
        INFO(name);
        CHECK(any_block_throws(load_registry_fixture(name)));
    }
}

TEST_CASE("make_model: registry valid v1 and v2 fixtures pass check_model_block") {
    for (const char* name : {"valid_manifest_v2_discrete.json", "valid_manifest_ode.json",
                             "valid_manifest_ode_augmented.json", "valid_manifest.json",
                             "valid_manifest_sindy.json"}) {
        INFO(name);
        CHECK_FALSE(any_block_throws(load_registry_fixture(name)));
    }
}

TEST_CASE("check_model_block: sindy is continuous-only and takes only a file") {
    const ModelBlockSpec ok{"sindy", R"({"file":"m.sindy.json"})"};
    CHECK_NOTHROW(check_model_block(ok, MemberDynamics::CONTINUOUS, RuntimeRequirements{}, "base_models[3]"));
    CHECK(describe_model(ok) == "sindy");
    CHECK_THROWS_WITH(check_model_block(ok, MemberDynamics::DISCRETE, RuntimeRequirements{}, "base_models[3]"),
                      ContainsSubstring("base_models[3]") && ContainsSubstring("does not support discrete"));
    CHECK_THROWS_WITH(check_model_block(ok, MemberDynamics::DISCRETE, RuntimeRequirements{}, "meta_model"),
                      ContainsSubstring("meta_model"));
    for (const char* p : {R"({})", R"({"file":""})", R"({"file":"m.sindy.json","backend":"onnx"})"}) {
        INFO(p);
        CHECK_THROWS_AS(check_model_block({"sindy", p}, MemberDynamics::CONTINUOUS, RuntimeRequirements{},
                                          "base_models[0]"), std::runtime_error);
    }
}

TEST_CASE("make_model: sindy loads its artifact and checks driver order against the manifest") {
    const fs::path dir = fs::temp_directory_path() / "rope_sindy_make_model";
    fs::create_directories(dir);
    std::ofstream(dir / "m.sindy.json") << R"({"format":"rope-sindy","format_version":1,"state_dim":1,
      "inputs":["z0","f10","kp"],"terms":[{"factors":[{"input":0,"fn":"pow","n":1}]}],"coefficients":[[0,0,-0.5]]})";
    const ModelBlockSpec block{"sindy", R"({"file":"m.sindy.json"})"};

    auto m = make_model(block, ModelLoadContext{dir, {}, {"f10", "kp"}, 1, "cpu"}, "base_models[0]");
    std::vector<int64_t> shape;
    CHECK(m->infer({2.0f, 0.0f, 0.0f}, {1, 3}, shape) == std::vector<float>{-1.0f});
    CHECK(m->name() == "m.sindy.json");

    CHECK_THROWS_WITH(make_model(block, ModelLoadContext{dir, {}, {"kp", "f10"}, 1, "cpu"}, "base_models[0]"),
                      ContainsSubstring("base_models[0]") && ContainsSubstring("driver_columns"));
}
