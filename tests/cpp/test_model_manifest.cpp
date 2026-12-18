#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "rope/io/model_manifest.h"
#include "rope/core/types.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <string>

using rope::io::ModelManifest;
namespace fs = std::filesystem;

// Write json_str to exported_dir/model_manifest.json, creating the dir first.
static fs::path write_manifest(const std::string& json_str, const char* dir_name) {
    auto dir = fs::temp_directory_path() / dir_name;
    fs::create_directories(dir);
    fs::remove(dir / "model_manifest.json");
    std::ofstream f(dir / "model_manifest.json");
    f << json_str;
    return dir;
}

// A minimal valid manifest with 3 base models and one decoder stage.
static const char* VALID_3BM = R"({
  "schema_version": 1,
  "kind": "stacked_ensemble",
  "runtime_requirements": { "onnxruntime": "1.25" },
  "latent_dim": 10,
  "drivers": {
    "source": "celestrak_sw",
    "columns": [
      { "name": "f10", "description": "d" },
      { "name": "kp", "description": "d" },
      { "name": "t1", "description": "d" },
      { "name": "t2", "description": "d" },
      { "name": "t3", "description": "d" },
      { "name": "t4", "description": "d" }
    ]
  },
  "validated": false,
  "grid": { "n_lst": 72, "n_lat": 36, "n_alt": 45,
            "lat_min_deg": -87.5, "lat_max_deg": 87.5,
            "alt_min_km": 100.0, "alt_max_km": 980.0 },
  "ic": { "kind": "ic_lookup_table", "params": { "grid_axes": ["f10", "kp"], "file": "ic_table.icbin" } },
  "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
      { "backends": { "onnx": "coae_decoder.onnx" },
        "stats": "stats_cae.bin", "alt_start": 0, "alt_end": 45 }
    ] } },
  "stacked_ensemble": {
    "seq_len": 3,
    "base_models": [
      { "file": "base_model_00.onnx", "backend": "onnx", "architecture": "lstm", "inter_op_threads": 1 },
      { "file": "base_model_01.onnx", "backend": "onnx", "architecture": "lstm", "inter_op_threads": 1 },
      { "file": "base_model_02.onnx", "backend": "onnx", "architecture": "transformer", "inter_op_threads": 2 }
    ],
    "meta_model": { "file": "meta_model.onnx", "backend": "onnx" }
  }
})";

// -------------------------------------------------------------------
// Missing manifest
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: missing file throws") {
    auto dir = fs::temp_directory_path() / "rope_mtest_nomatch";
    fs::create_directories(dir);
    fs::remove(dir / "model_manifest.json");
    REQUIRE_THROWS_AS(ModelManifest::load(dir), std::runtime_error);
}

// -------------------------------------------------------------------
// Malformed JSON
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: malformed JSON throws") {
    write_manifest("{ this is not json }", "rope_mtest_badjson");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_badjson"),
        std::runtime_error
    );
}

// -------------------------------------------------------------------
// Missing required envelope fields
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: missing schema_version throws") {
    write_manifest(R"({
      "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_nover");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_nover"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: missing latent_dim throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]}, "validated": false,
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_noldim");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_noldim"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: missing drivers throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "validated": false,
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_nodcols");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_nodcols"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: drivers.columns entry missing name throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "validated": false,
      "drivers": {"source": "s", "columns": [{"description": "d"}]},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_colnoname");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_colnoname"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: drivers.columns entry missing description throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "validated": false,
      "drivers": {"source": "s", "columns": [{"name": "f10"}]},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_colnodesc");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_colnodesc"),
        std::runtime_error
    );
}

// -------------------------------------------------------------------
// Unsupported kind
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: unsupported kind throws") {
    write_manifest(R"({
      "schema_version": 1,
      "kind": "future_kind_that_does_not_exist",
      "runtime_requirements": {},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false
    })", "rope_mtest_badkind");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_badkind"),
        std::runtime_error
    );
}

// -------------------------------------------------------------------
// Unsupported schema_version
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: unsupported schema_version throws") {
    write_manifest(R"({
      "schema_version": 99, "kind": "stacked_ensemble",
      "runtime_requirements": {}, "latent_dim": 10,
      "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]}, "validated": false
    })", "rope_mtest_badver");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_badver"),
        std::runtime_error
    );
}

// -------------------------------------------------------------------
// Top-level ic block (rope-registry shape)
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: missing ic throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_noic");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_noic"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: ic missing kind throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_icnokind");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_icnokind"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: ic.params missing grid_axes throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_icnoaxes");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_icnoaxes"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: valid top-level ic block parses") {
    auto dir = write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}, {"name": "kp", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_icok");
    auto m = ModelManifest::load(dir);
    CHECK(m.ic_kind == "ic_lookup_table");
    REQUIRE(m.ic_grid_axes.size() == 2);
    CHECK(m.ic_grid_axes[0] == "f10");
    CHECK(m.ic_grid_axes[1] == "kp");
}

// -------------------------------------------------------------------
// Decoder backend without matching runtime_requirements entry (model blocks: test_model_factory.cpp)
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: onnx backend without onnxruntime version throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_nort");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_nort"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: libtorch backend without libtorch version throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx","libtorch":"d.pt"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_nolt");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_nolt"),
        std::runtime_error
    );
}

// -------------------------------------------------------------------
// M != 15: 3 base models parse correctly
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: 3 base models parse with correct count") {
    auto dir = write_manifest(VALID_3BM, "rope_mtest_3bm");
    auto m = ModelManifest::load(dir);
    REQUIRE(m.kind == "stacked_ensemble");
    REQUIRE(m.latent_dim == 10);
    REQUIRE(m.driver_columns.size() == 6);
    REQUIRE(m.stacked_ensemble.has_value());
    CHECK(m.stacked_ensemble->base_models.size() == 3);
    CHECK(nlohmann::json::parse(m.stacked_ensemble->base_models[2].model.params_json)["inter_op_threads"] == 2);
    CHECK(m.stacked_ensemble->base_models[2].architecture == "transformer");
    CHECK(m.decoder_stages.size() == 1);
}

// -------------------------------------------------------------------
// grid — per-model physical shape
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: missing grid throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_nogrid");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_nogrid"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: grid.lat_min_deg >= lat_max_deg throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":87.5,"lat_max_deg":-87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_badlat");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_badlat"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: grid.n_alt above GRID_MAX_N_ALT throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":257,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":257}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_bignalt");
    REQUIRE_THROWS_WITH(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_bignalt"),
        Catch::Matchers::ContainsSubstring("exceeds the maximum of 256")
    );
}

TEST_CASE("ModelManifest: grid with a different physical shape parses") {
    // A model trained on a coarser, shorter-range grid than the 72x36x45 default.
    auto dir = write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":36,"n_lat":18,"n_alt":20,"lat_min_deg":-60.0,"lat_max_deg":60.0,"alt_min_km":150.0,"alt_max_km":500.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [{"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":20}] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_altgrid");
    auto m = ModelManifest::load(dir);
    CHECK(m.grid.n_lst == 36);
    CHECK(m.grid.n_lat == 18);
    CHECK(m.grid.n_alt == 20);
    CHECK(m.grid.voxels() == 36 * 18 * 20);
}

// -------------------------------------------------------------------
// Decoder altitude range validation
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: altitude gap throws") {
    // [0,20) then [22,45) — gap between 20 and 22
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
          {"backends":{"onnx":"d0.onnx"},"stats":"s0.bin","alt_start":0,"alt_end":20},
          {"backends":{"onnx":"d1.onnx"},"stats":"s1.bin","alt_start":22,"alt_end":45}
        ] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_gap");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_gap"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: altitude overlap throws") {
    // [0,25) then [20,45) — overlap between 20 and 25
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
          {"backends":{"onnx":"d0.onnx"},"stats":"s0.bin","alt_start":0,"alt_end":25},
          {"backends":{"onnx":"d1.onnx"},"stats":"s1.bin","alt_start":20,"alt_end":45}
        ] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_overlap");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_overlap"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: first alt_start != 0 throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
          {"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":1,"alt_end":45}
        ] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_start");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_start"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: last alt_end != grid.n_alt throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
          {"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":44}
        ] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_end");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_end"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: valid two-stage altitude split parses") {
    // [0,22) + [22,45) — exact tiling with libtorch declared
    auto dir = write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25","libtorch":"2.7"},
      "latent_dim": 10, "drivers": {"source": "celestrak_sw", "columns": [{"name": "f10", "description": "d"}, {"name": "kp", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
          {"backends":{"onnx":"dec_lo.onnx","libtorch":"dec_lo.pt"},
           "stats":"stats_lo.bin","alt_start":0,"alt_end":22},
          {"backends":{"onnx":"dec_hi.onnx","libtorch":"dec_hi.pt"},
           "stats":"stats_hi.bin","alt_start":22,"alt_end":45}
        ] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_2stage");
    auto m = ModelManifest::load(dir);
    REQUIRE(m.stacked_ensemble.has_value());
    const auto& stages = m.decoder_stages;
    REQUIRE(stages.size() == 2);
    CHECK(stages[0].alt_start == 0);
    CHECK(stages[0].alt_end   == 22);
    CHECK(stages[1].alt_start == 22);
    CHECK(stages[1].alt_end   == m.grid.n_alt);
    CHECK(stages[0].stats == "stats_lo.bin");
    CHECK(stages[1].stats == "stats_hi.bin");
}

// -------------------------------------------------------------------
// Decoder ordering: stages given out of order must be sorted
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: out-of-order decoder stages are sorted on load") {
    auto dir = write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
          {"backends":{"onnx":"dec_hi.onnx"},"stats":"stats_hi.bin","alt_start":22,"alt_end":45},
          {"backends":{"onnx":"dec_lo.onnx"},"stats":"stats_lo.bin","alt_start":0,"alt_end":22}
        ] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_order");
    auto m = ModelManifest::load(dir);
    const auto& stages = m.decoder_stages;
    REQUIRE(stages.size() == 2);
    CHECK(stages[0].alt_start == 0);
    CHECK(stages[1].alt_start == 22);
}

// -------------------------------------------------------------------
// uncert_scale_factor (top-level, kind-agnostic)
// -------------------------------------------------------------------
TEST_CASE("ModelManifest: uncert_scale_factor defaults to 1.0 when absent") {
    auto dir = write_manifest(VALID_3BM, "rope_mtest_uncert_default");
    auto m = ModelManifest::load(dir);
    CHECK(m.uncert_scale_factor == 1.0);
}

TEST_CASE("ModelManifest: explicit uncert_scale_factor parses") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false, "uncert_scale_factor": 1.5,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
          {"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}
        ] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_uncert_explicit");
    auto m = ModelManifest::load(fs::temp_directory_path() / "rope_mtest_uncert_explicit");
    CHECK(m.uncert_scale_factor == 1.5);
}

TEST_CASE("ModelManifest: zero uncert_scale_factor throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false, "uncert_scale_factor": 0,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
          {"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}
        ] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_uncert_zero");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_uncert_zero"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: negative uncert_scale_factor throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false, "uncert_scale_factor": -2.0,
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
          {"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}
        ] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_uncert_negative");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_uncert_negative"),
        std::runtime_error
    );
}

TEST_CASE("ModelManifest: non-numeric uncert_scale_factor throws") {
    write_manifest(R"({
      "schema_version": 1, "kind": "stacked_ensemble",
      "runtime_requirements": {"onnxruntime":"1.25"},
      "latent_dim": 10, "drivers": {"source": "s", "columns": [{"name": "f10", "description": "d"}]},
      "validated": false, "uncert_scale_factor": "1.5",
      "grid": {"n_lst":72,"n_lat":36,"n_alt":45,"lat_min_deg":-87.5,"lat_max_deg":87.5,"alt_min_km":100.0,"alt_max_km":980.0},
      "ic": {"kind":"ic_lookup_table","params":{"grid_axes":["f10","kp"],"file":"ic_table.icbin"}},
      "decoder": { "kind": "coae", "params": { "decode_batch_size": 120, "stages": [
          {"backends":{"onnx":"d.onnx"},"stats":"s.bin","alt_start":0,"alt_end":45}
        ] } },
      "stacked_ensemble": {"seq_len":3,"base_models":[{"file":"a.onnx","backend":"onnx","architecture":"lstm","inter_op_threads":1}],
        "meta_model":{"file":"m.onnx","backend":"onnx"}}
    })", "rope_mtest_uncert_badtype");
    REQUIRE_THROWS_AS(
        ModelManifest::load(fs::temp_directory_path() / "rope_mtest_uncert_badtype"),
        std::runtime_error
    );
}

// -------------------------------------------------------------------
// schema_version 2 — explicit dynamics + rollout block per member
// -------------------------------------------------------------------

// A well-formed continuous member entry with an explicit_rk rollout.
static const char* ODE_MEMBER = R"({ "model": { "kind": "neural_net", "params": { "file": "base_model_03.onnx", "backend": "onnx", "inter_op_threads": 1 } },
  "architecture": "neural_ode",
  "dynamics": "continuous", "time_unit_hours": 1.0,
  "rollout": { "kind": "explicit_rk", "params": { "method": "rk4", "substeps": 4, "driver_interpolation": "hold" } } })";

// neural_net model block for an ONNX file.
static nlohmann::json neural_net(const nlohmann::json& file, const nlohmann::json& threads) {
    return {{"kind", "neural_net"}, {"params", {{"file", file}, {"backend", "onnx"}, {"inter_op_threads", threads}}}};
}

// VALID_3BM at the given schema_version, existing members optionally upgraded to v2 form, with `member` appended; v2+ meta_model uses a model block.
static std::string with_member(int schema_version, const std::string& member, bool upgrade_existing = true) {
    auto j = nlohmann::json::parse(VALID_3BM);
    j["schema_version"] = schema_version;
    auto& se = j["stacked_ensemble"];
    if (upgrade_existing)
        for (auto& bm : se["base_models"])
            bm = {{"model", neural_net(bm["file"], bm["inter_op_threads"])}, {"architecture", bm["architecture"]},
                  {"dynamics", "discrete"}, {"rollout", {{"kind", "sliding_window"}, {"params", nlohmann::json::object()}}}};
    if (schema_version >= 2)
        se["meta_model"] = {{"model", neural_net(se["meta_model"]["file"], 1)}};
    if (!member.empty()) se["base_models"].push_back(nlohmann::json::parse(member));
    return j.dump(2);
}

// with_member(2, ODE_MEMBER) with stacked_ensemble.meta_model replaced by `meta`.
static std::string with_meta(const nlohmann::json& meta, int schema_version = 2) {
    auto j = nlohmann::json::parse(with_member(schema_version, schema_version >= 2 ? ODE_MEMBER : "", schema_version >= 2));
    j["stacked_ensemble"]["meta_model"] = meta;
    return j.dump(2);
}

// ODE_MEMBER with `field` replaced by `replacement` (empty replacement deletes it).
static std::string ode_member_with(const std::string& field, const std::string& replacement) {
    std::string s = ODE_MEMBER;
    const auto pos = s.find(field);
    REQUIRE(pos != std::string::npos);
    s.replace(pos, field.size(), replacement);
    return s;
}

TEST_CASE("ModelManifest: v1 members imply neural_net + discrete + sliding_window") {
    auto m = ModelManifest::load(write_manifest(VALID_3BM, "rope_mtest_v1_implicit"));
    for (const auto& bm : m.stacked_ensemble->base_models) {
        CHECK(bm.model.kind == "neural_net");
        CHECK(bm.dynamics == rope::io::MemberDynamics::DISCRETE);
        CHECK(bm.rollout_kind == "sliding_window");
        CHECK(bm.rollout_params_json == "{}");
    }
    CHECK(nlohmann::json::parse(m.stacked_ensemble->base_models[0].model.params_json) ==
          nlohmann::json::parse(R"({"file":"base_model_00.onnx","backend":"onnx","inter_op_threads":1})"));
}

TEST_CASE("ModelManifest: v1 meta_model implies neural_net with one inter-op thread") {
    auto m = ModelManifest::load(write_manifest(VALID_3BM, "rope_mtest_v1_meta"));
    CHECK(m.stacked_ensemble->meta_model.model.kind == "neural_net");
    CHECK(nlohmann::json::parse(m.stacked_ensemble->meta_model.model.params_json) ==
          nlohmann::json::parse(R"({"file":"meta_model.onnx","backend":"onnx","inter_op_threads":1})"));
}

TEST_CASE("ModelManifest: schema_version 2 parses mixed discrete + continuous members") {
    auto m = ModelManifest::load(write_manifest(with_member(2, ODE_MEMBER), "rope_mtest_v2_mixed"));
    const auto& bms = m.stacked_ensemble->base_models;
    REQUIRE(bms.size() == 4);
    CHECK(m.schema_version == 2);
    CHECK(bms[0].dynamics == rope::io::MemberDynamics::DISCRETE);
    CHECK(bms[0].rollout_kind == "sliding_window");
    CHECK(bms[3].dynamics == rope::io::MemberDynamics::CONTINUOUS);
    CHECK(bms[3].rollout_kind == "explicit_rk");
    CHECK(nlohmann::json::parse(bms[3].rollout_params_json) ==
          nlohmann::json::parse(R"({"method":"rk4","substeps":4,"driver_interpolation":"hold"})"));
    CHECK(bms[3].time_unit_hours == 1.0);
    CHECK(bms[3].state_dim == 10);
    CHECK(bms[3].architecture == "neural_ode");
    CHECK(bms[3].model.kind == "neural_net");
    CHECK(nlohmann::json::parse(bms[3].model.params_json) ==
          nlohmann::json::parse(R"({"file":"base_model_03.onnx","backend":"onnx","inter_op_threads":1})"));
    CHECK(m.stacked_ensemble->meta_model.model.kind == "neural_net");
}

TEST_CASE("ModelManifest: continuous member honours an augmented state_dim") {
    auto member = ode_member_with(R"("time_unit_hours": 1.0)", R"("time_unit_hours": 24.0, "state_dim": 12)");
    auto m = ModelManifest::load(write_manifest(with_member(2, member), "rope_mtest_v2_aug"));
    CHECK(m.stacked_ensemble->base_models[3].state_dim == 12);
    CHECK(m.stacked_ensemble->base_models[3].time_unit_hours == 24.0);
}

TEST_CASE("ModelManifest: io does not validate rollout kind or params (deferred to make_rollout)") {
    auto member = ode_member_with(R"("kind": "explicit_rk")", R"("kind": "dopri5")");
    CHECK_NOTHROW(ModelManifest::load(write_manifest(with_member(2, member), "rope_mtest_v2_kind_deferred")));
}

TEST_CASE("ModelManifest: io does not validate model kind or params (deferred to make_model)") {
    auto member = ode_member_with(R"("kind": "neural_net", "params": { "file": "base_model_03.onnx", "backend": "onnx", "inter_op_threads": 1 })",
                                  R"("kind": "sindy_library", "params": { "coefficients": "xi.bin" })");
    CHECK_NOTHROW(ModelManifest::load(write_manifest(with_member(2, member), "rope_mtest_v2_model_deferred")));
}

TEST_CASE("ModelManifest: v1 manifest with v2 member fields throws") {
    REQUIRE_THROWS_AS(
        ModelManifest::load(write_manifest(with_member(1, ODE_MEMBER, false), "rope_mtest_v1_with_rollout")),
        std::runtime_error);
}

TEST_CASE("ModelManifest: v2 member without dynamics or rollout throws") {
    REQUIRE_THROWS_AS(
        ModelManifest::load(write_manifest(with_member(2, "", false), "rope_mtest_v2_bare")),
        std::runtime_error);
}

TEST_CASE("ModelManifest: schema_version 3 throws") {
    REQUIRE_THROWS_AS(
        ModelManifest::load(write_manifest(with_member(3, ODE_MEMBER), "rope_mtest_v3")),
        std::runtime_error);
}

TEST_CASE("ModelManifest: invalid v2 member fields throw") {
    struct Case { const char* name; std::string member; };
    const Case cases[] = {
        {"rope_mtest_v2_norollout", ode_member_with(R"(,
  "rollout": { "kind": "explicit_rk", "params": { "method": "rk4", "substeps": 4, "driver_interpolation": "hold" } })", "")},
        {"rope_mtest_v2_noparams", ode_member_with(R"(, "params": { "method": "rk4", "substeps": 4, "driver_interpolation": "hold" })", "")},
        {"rope_mtest_v2_rollextra", ode_member_with(R"("kind": "explicit_rk")", R"("kind": "explicit_rk", "extra": 1)")},
        {"rope_mtest_v2_nodyn",   ode_member_with(R"("dynamics": "continuous", )", "")},
        {"rope_mtest_v2_baddyn",  ode_member_with(R"("dynamics": "continuous")", R"("dynamics": "stochastic")")},
        {"rope_mtest_v2_notu",    ode_member_with(R"(, "time_unit_hours": 1.0)", "")},
        {"rope_mtest_v2_tu0",     ode_member_with(R"("time_unit_hours": 1.0)", R"("time_unit_hours": 0)")},
        {"rope_mtest_v2_lowstate", ode_member_with(R"("time_unit_hours": 1.0)", R"("time_unit_hours": 1.0, "state_dim": 9)")},
        {"rope_mtest_v2_disc_tu", ode_member_with(R"("dynamics": "continuous")", R"("dynamics": "discrete")")},
        {"rope_mtest_v2_nomodel", ode_member_with(R"("model": { "kind": "neural_net", "params": { "file": "base_model_03.onnx", "backend": "onnx", "inter_op_threads": 1 } },)", "")},
        {"rope_mtest_v2_modelstr", ode_member_with(R"({ "kind": "neural_net", "params": { "file": "base_model_03.onnx", "backend": "onnx", "inter_op_threads": 1 } })", R"("neural_net")")},
        {"rope_mtest_v2_modelnoparams", ode_member_with(R"(, "params": { "file": "base_model_03.onnx", "backend": "onnx", "inter_op_threads": 1 })", "")},
        {"rope_mtest_v2_modelextra", ode_member_with(R"("kind": "neural_net")", R"("kind": "neural_net", "extra": 1)")},
        {"rope_mtest_v2_flatfile", ode_member_with(R"("architecture")", R"("file": "base_model_03.onnx", "architecture")")},
        {"rope_mtest_v2_noarch",  ode_member_with(R"("architecture": "neural_ode",)", "")},
    };
    for (const auto& c : cases) {
        INFO(c.name);
        CHECK_THROWS_AS(ModelManifest::load(write_manifest(with_member(2, c.member), c.name)),
                        std::runtime_error);
    }
}

TEST_CASE("ModelManifest: invalid meta_model shapes throw") {
    const auto flat = nlohmann::json::parse(R"({"file":"meta_model.onnx","backend":"onnx"})");
    const auto block = nlohmann::json{{"model", neural_net("meta_model.onnx", 1)}};
    auto block_extra = block;
    block_extra["backend"] = "onnx";
    auto flat_with_model = flat;
    flat_with_model["model"] = block["model"];
    struct Case { const char* name; std::string manifest; };
    const Case cases[] = {
        {"rope_mtest_v2_meta_flat",   with_meta(flat)},
        {"rope_mtest_v2_meta_extra",  with_meta(block_extra)},
        {"rope_mtest_v2_meta_nomodel", with_meta(nlohmann::json::object())},
        {"rope_mtest_v1_meta_model",  with_meta(flat_with_model, 1)},
    };
    for (const auto& c : cases) {
        INFO(c.name);
        CHECK_THROWS_AS(ModelManifest::load(write_manifest(c.manifest, c.name)), std::runtime_error);
    }
}
