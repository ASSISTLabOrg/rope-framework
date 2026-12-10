#include "backends/ic/ic_source_factory.h"
#include "backends/ic/lookup_table_ic_source.h"
#include "backends/ic/restart_ic_source.h"

#include "rope/core/text.h"
#include "rope/io/ic_table.h"
#include "rope/io/latent_state_bin.h"

#include <algorithm>
#include <stdexcept>

namespace rope::forecast {

// Renders a name list as "[a, b, ...]".
static std::string join(const std::vector<std::string>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s += ", ";
        s += v[i];
    }
    return s + "]";
}

// True if both name lists match pairwise, ignoring ASCII case.
static bool axis_names_match(const std::vector<std::string>& a, const std::vector<std::string>& b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), rope::core::iequals_ascii);
}

std::unique_ptr<IICSource> make_ic_source(
    const std::filesystem::path& dir,
    const std::string&           ic_kind)
{
    if (ic_kind == "ic_lookup_table")
        return std::make_unique<LookupTableICSource>(
            io::ICTable::load_from_dir(dir));

    throw std::runtime_error(
        "make_ic_source: unrecognized ic.kind '" + ic_kind + "'");
}

// Loads cfg.restart_path and rejects a state produced by a different model.
static std::unique_ptr<IICSource> make_restart_ic_source(
    const Config& cfg, const io::ModelManifest& manifest, const std::filesystem::path& dir)
{
    io::LatentState state = io::LatentStateBin::load(cfg.restart_path);
    const std::string ps = cfg.restart_path.string();
    if (state.kind != manifest.kind)
        throw std::runtime_error(
            "select_ic_source: restart file " + ps + " was produced by kind '" + state.kind +
            "' but the loaded model is kind '" + manifest.kind + "'");
    if (state.k != manifest.latent_dim)
        throw std::runtime_error(
            "select_ic_source: restart file " + ps + " has latent_dim=" + std::to_string(state.k) +
            " but the loaded model has latent_dim=" + std::to_string(manifest.latent_dim));
    const std::uint64_t fp = io::model_fingerprint(dir, manifest);
    if (state.fingerprint != fp)
        throw std::runtime_error(
            "select_ic_source: restart file " + ps + " has model fingerprint " +
            io::format_fingerprint(state.fingerprint) + " but the loaded model is " +
            io::format_fingerprint(fp) + " (state belongs to a different model's latent space)");
    return std::make_unique<RestartICSource>(std::move(state));
}

std::unique_ptr<IICSource> select_ic_source(
    const Config&            cfg,
    const io::ModelManifest& manifest,
    const std::filesystem::path& dir)
{
    if (!cfg.restart_path.empty())
        return make_restart_ic_source(cfg, manifest, dir);

    auto src = make_ic_source(dir, manifest.ic_kind);
    if (src->latent_dim() != manifest.latent_dim)
        throw std::runtime_error(
            "select_ic_source: manifest latent_dim=" +
            std::to_string(manifest.latent_dim) + " does not match IC source latent_dim=" +
            std::to_string(src->latent_dim()));
    if (!axis_names_match(src->axis_names(), manifest.ic_grid_axes))
        throw std::runtime_error(
            "select_ic_source: IC source axes " + join(src->axis_names()) +
            " do not match manifest ic.params.grid_axes " + join(manifest.ic_grid_axes));
    return src;
}

} // namespace rope::forecast
