#pragma once
// Constructs an IICSource from manifest.ic.kind, or from a runtime restart state.

#include "backends/ic/ic_source.h"

#include "rope/forecast/pipeline.h"
#include "rope/io/model_manifest.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace rope::forecast {

// Throws std::runtime_error for an unrecognized ic_kind.
std::unique_ptr<IICSource> make_ic_source(
    const std::filesystem::path& dir,
    const std::string&           ic_kind);

// Restart IC if cfg.restart_path is set (checked against kind/latent_dim/fingerprint), else the manifest's IC; throws on any mismatch.
std::unique_ptr<IICSource> select_ic_source(
    const Config&            cfg,
    const io::ModelManifest& manifest,
    const std::filesystem::path& dir);

// IC kinds this build supports; must match rope-registry/ic_kinds.json.
inline std::vector<std::string> known_ic_kinds() {
    return {"ic_lookup_table"};
}

} // namespace rope::forecast
