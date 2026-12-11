#pragma once
#include "rope/core/types.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace rope::io {

// Time semantics of a stacked_ensemble member's model artifact; each rollout kind accepts exactly one.
enum class MemberDynamics { DISCRETE, CONTINUOUS };

// Manifest spelling of a dynamics value.
const char* dynamics_name(MemberDynamics d);

// Model block; kind and params are validated by forecast::make_model(), not here.
struct ModelBlockSpec {
    std::string kind;                  // v1 manifests imply "neural_net"
    std::string params_json = "{}";    // raw model.params object
};

struct BaseModelSpec {
    ModelBlockSpec model;
    std::string    architecture;  // logging only

    // Model contract; v1 manifests imply DISCRETE.
    MemberDynamics dynamics = MemberDynamics::DISCRETE;
    double time_unit_hours  = 0.0;  // CONTINUOUS only: hours per model time unit, > 0
    int    state_dim        = 0;    // CONTINUOUS only: ODE state width, >= latent_dim

    // Rollout block; kind and params are validated by forecast::make_rollout(), not here.
    std::string rollout_kind;                 // v1 manifests imply "sliding_window"
    std::string rollout_params_json = "{}";   // raw rollout.params object
};

struct MetaModelSpec {
    ModelBlockSpec model;
};

struct DecoderStageSpec {
    std::map<std::string, std::string> backends;  // "onnx"/"libtorch" -> filename
    std::string stats;
    int alt_start = 0;
    int alt_end   = 0;
};

struct StackedEnsembleSpec {
    int seq_len = 0;
    std::vector<BaseModelSpec> base_models;
    MetaModelSpec              meta_model;
};

struct RuntimeRequirements {
    std::string onnxruntime;  // major.minor, empty if not required by this manifest
    std::string libtorch;     // major.minor, empty if not required by this manifest
};

// One manifest.drivers.columns entry: name + export-time description (docs/driver-system.md).
struct DriverColumnInfo {
    std::string name;
    std::string description;
};

struct ModelManifest {
    int         schema_version = 0;
    std::string kind;
    RuntimeRequirements runtime_requirements;

    // Kind-agnostic data contract from the top-level "drivers" block ({source, columns: [{name, description}]}).
    int                           latent_dim = 0;
    std::vector<std::string>      driver_columns;      // names only, in feature-vector order
    std::string                   driver_source;
    std::vector<DriverColumnInfo> driver_column_info;  // name + description, same order

    // Validated against a rope-registry suite; informational only, parsed but not otherwise consumed.
    bool validated = false;

    // Required — every model declares the grid it was trained/exported on.
    GridSpec grid;

    // manifest.uncert_scale_factor; multiplies physical-unit uncertainty at pipeline end regardless of kind; optional, default 1.0, must be > 0.
    double uncert_scale_factor = 1.0;

    // manifest.ic.kind. Not validated here — see forecast::make_ic_source().
    std::string ic_kind;

    // manifest.ic.params.grid_axes.
    std::vector<std::string> ic_grid_axes;

    // manifest.decoder.kind. Not validated here — see forecast::make_decoder().
    std::string decoder_kind;

    // manifest.decoder.params.{stages, decode_batch_size}; parsed regardless of decoder_kind (one kind exists today).
    std::vector<DecoderStageSpec> decoder_stages;
    int                           decode_batch_size = 0;

    // Present iff kind == "stacked_ensemble".
    std::optional<StackedEnsembleSpec> stacked_ensemble;

    // Throws on missing/malformed file, unsupported schema_version/kind, or invalid fields.
    static ModelManifest load(const std::filesystem::path& exported_dir);

    // JSON summary (kind, fingerprint, latent_dim, grid, validated, ic, drivers) shared by rope_get_manifest_info and `rope manifest`.
    std::string to_summary_json(std::uint64_t fingerprint) const;
};

// FNV-1a 64 over model_manifest.json and every decoder stage's stats file; identifies the model's latent space.
std::uint64_t model_fingerprint(const std::filesystem::path& exported_dir,
                                const ModelManifest&         manifest);

// 16-char lowercase hex rendering of a fingerprint.
std::string format_fingerprint(std::uint64_t fingerprint);

} // namespace rope::io
