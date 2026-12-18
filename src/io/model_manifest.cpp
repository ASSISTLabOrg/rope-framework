#include "rope/io/model_manifest.h"
#include "rope/core/types.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace rope::io {

const char* dynamics_name(MemberDynamics d) {
    return d == MemberDynamics::CONTINUOUS ? "continuous" : "discrete";
}

// Error text for a missing required manifest field.
static std::string missing_field(const char* field, const std::string& path) {
    return std::string("ModelManifest::load: missing required field '") +
           field + "' in " + path;
}

// Error text for an invalid base_model entry field.
static std::string bad_member(const std::string& what, const std::string& path) {
    return "ModelManifest::load: base_model entry " + what + " in " + path;
}

// Parses a {kind, params} block at owner[key]; returns {kind, params dump}. err builds the error text.
template <class Err>
static std::pair<std::string, std::string> parse_kind_block(const nlohmann::json& owner, const char* key,
                                                            const Err& err) {
    const std::string k(key);
    if (!owner.contains(key) || !owner[key].is_object())
        throw std::runtime_error(err("missing '" + k + "'"));
    const auto& jb = owner[key];
    if (!jb.contains("kind") || !jb["kind"].is_string() || jb["kind"].get<std::string>().empty())
        throw std::runtime_error(err("missing '" + k + ".kind'"));
    if (!jb.contains("params") || !jb["params"].is_object())
        throw std::runtime_error(err("missing '" + k + ".params'"));
    for (const auto& [name, _] : jb.items())
        if (name != "kind" && name != "params")
            throw std::runtime_error(err(k + " has unknown key '" + name + "'"));
    return {jb["kind"].get<std::string>(), jb["params"].dump()};
}

// v1 neural_net params synthesized from flat file/backend/inter_op_threads fields.
static ModelBlockSpec v1_neural_net(const std::string& file, const std::string& backend, int inter_op_threads) {
    return {"neural_net",
            nlohmann::json{{"file", file}, {"backend", backend}, {"inter_op_threads", inter_op_threads}}.dump()};
}

// Parses a member's model block, model contract (dynamics, time_unit_hours, state_dim) and rollout block.
static void parse_member(const nlohmann::json& jbm, int schema_version,
                         int latent_dim, const std::string& ps,
                         BaseModelSpec& bm) {
    static constexpr const char* V2_FIELDS[] = {
        "model", "dynamics", "rollout", "time_unit_hours", "state_dim"};
    static constexpr const char* V1_FIELDS[] = {"file", "backend", "inter_op_threads"};
    const auto err = [&](const std::string& what) { return bad_member(what, ps); };

    if (schema_version < 2) {
        for (const char* f : V2_FIELDS)
            if (jbm.contains(f))
                throw std::runtime_error(
                    bad_member(std::string("'") + f + "' requires schema_version >= 2", ps));
        if (!jbm.contains("file") || !jbm["file"].is_string())
            throw std::runtime_error(bad_member("missing 'file'", ps));
        if (!jbm.contains("backend") || !jbm["backend"].is_string())
            throw std::runtime_error(bad_member("missing 'backend'", ps));
        bm.model = v1_neural_net(jbm["file"].get<std::string>(), jbm["backend"].get<std::string>(),
                                 jbm.value("inter_op_threads", 1));
        bm.architecture        = jbm.value("architecture", std::string{});
        bm.dynamics            = MemberDynamics::DISCRETE;
        bm.rollout_kind        = "sliding_window";
        bm.rollout_params_json = "{}";
        return;
    }

    for (const char* f : V1_FIELDS)
        if (jbm.contains(f))
            throw std::runtime_error(
                bad_member(std::string("'") + f + "' belongs in model.params in schema_version 2", ps));
    std::tie(bm.model.kind, bm.model.params_json) = parse_kind_block(jbm, "model", err);

    if (!jbm.contains("architecture") || !jbm["architecture"].is_string() ||
            jbm["architecture"].get<std::string>().empty())
        throw std::runtime_error(bad_member("missing 'architecture'", ps));
    bm.architecture = jbm["architecture"].get<std::string>();

    if (!jbm.contains("dynamics") || !jbm["dynamics"].is_string())
        throw std::runtime_error(bad_member("missing 'dynamics'", ps));
    const std::string dyn = jbm["dynamics"].get<std::string>();
    if      (dyn == "discrete")   bm.dynamics = MemberDynamics::DISCRETE;
    else if (dyn == "continuous") bm.dynamics = MemberDynamics::CONTINUOUS;
    else throw std::runtime_error(bad_member("has unknown dynamics '" + dyn + "'", ps));

    std::tie(bm.rollout_kind, bm.rollout_params_json) = parse_kind_block(jbm, "rollout", err);

    if (bm.dynamics == MemberDynamics::DISCRETE) {
        for (const char* f : {"time_unit_hours", "state_dim"})
            if (jbm.contains(f))
                throw std::runtime_error(
                    bad_member(std::string("'") + f + "' is only valid for continuous members", ps));
        return;
    }

    if (!jbm.contains("time_unit_hours") || !jbm["time_unit_hours"].is_number())
        throw std::runtime_error(bad_member("missing 'time_unit_hours'", ps));
    bm.time_unit_hours = jbm["time_unit_hours"].get<double>();
    if (!(bm.time_unit_hours > 0.0))
        throw std::runtime_error(bad_member("'time_unit_hours' must be > 0", ps));

    bm.state_dim = latent_dim;
    if (jbm.contains("state_dim")) {
        if (!jbm["state_dim"].is_number_integer())
            throw std::runtime_error(bad_member("'state_dim' must be an integer", ps));
        bm.state_dim = jbm["state_dim"].get<int>();
    }
    if (bm.state_dim < latent_dim)
        throw std::runtime_error(bad_member(
            "'state_dim' (" + std::to_string(bm.state_dim) + ") must be >= latent_dim (" +
            std::to_string(latent_dim) + ")", ps));
}

ModelManifest ModelManifest::load(const std::filesystem::path& exported_dir) {
    auto path = exported_dir / "model_manifest.json";

    if (!std::filesystem::exists(path))
        throw std::runtime_error(
            "ModelManifest::load: no model_manifest.json in " +
            exported_dir.string());

    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error(
            "ModelManifest::load: cannot open " + path.string());
    std::ostringstream raw_stream;
    raw_stream << f.rdbuf();
    const std::string raw = raw_stream.str();

    nlohmann::json j;
    try {
        j = nlohmann::json::parse(raw);
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(
            "ModelManifest::load: malformed JSON in " +
            path.string() + ": " + e.what());
    }

    ModelManifest m;
    const std::string ps = path.string();

    // schema_version
    if (!j.contains("schema_version") || !j["schema_version"].is_number_integer())
        throw std::runtime_error(missing_field("schema_version", ps));
    m.schema_version = j["schema_version"].get<int>();
    if (m.schema_version != 1 && m.schema_version != 2)
        throw std::runtime_error(
            "ModelManifest::load: unsupported schema_version " +
            std::to_string(m.schema_version) + " in " + ps);

    // kind
    if (!j.contains("kind") || !j["kind"].is_string())
        throw std::runtime_error(missing_field("kind", ps));
    m.kind = j["kind"].get<std::string>();
    if (m.kind != "stacked_ensemble")
        throw std::runtime_error(
            "ModelManifest::load: unsupported kind '" + m.kind + "' in " + ps);

    // runtime_requirements (object with optional keys)
    if (j.contains("runtime_requirements") && j["runtime_requirements"].is_object()) {
        const auto& rr = j["runtime_requirements"];
        if (rr.contains("onnxruntime") && rr["onnxruntime"].is_string())
            m.runtime_requirements.onnxruntime = rr["onnxruntime"].get<std::string>();
        if (rr.contains("libtorch") && rr["libtorch"].is_string())
            m.runtime_requirements.libtorch = rr["libtorch"].get<std::string>();
    }

    // latent_dim
    if (!j.contains("latent_dim") || !j["latent_dim"].is_number_integer())
        throw std::runtime_error(missing_field("latent_dim", ps));
    m.latent_dim = j["latent_dim"].get<int>();
    if (m.latent_dim <= 0)
        throw std::runtime_error(
            "ModelManifest::load: 'latent_dim' must be positive in " + ps);

    // drivers
    if (!j.contains("drivers") || !j["drivers"].is_object())
        throw std::runtime_error(missing_field("drivers", ps));
    const auto& jdrv = j["drivers"];

    if (!jdrv.contains("source") || !jdrv["source"].is_string())
        throw std::runtime_error(missing_field("drivers.source", ps));
    m.driver_source = jdrv["source"].get<std::string>();
    if (m.driver_source.empty())
        throw std::runtime_error(
            "ModelManifest::load: 'drivers.source' must not be empty in " + ps);

    if (!jdrv.contains("columns") || !jdrv["columns"].is_array() || jdrv["columns"].empty())
        throw std::runtime_error(missing_field("drivers.columns", ps));
    for (const auto& jc : jdrv["columns"]) {
        if (!jc.contains("name") || !jc["name"].is_string() || jc["name"].get<std::string>().empty())
            throw std::runtime_error(
                "ModelManifest::load: drivers.columns entry missing 'name' in " + ps);
        if (!jc.contains("description") || !jc["description"].is_string() ||
                jc["description"].get<std::string>().empty())
            throw std::runtime_error(
                "ModelManifest::load: drivers.columns entry missing 'description' in " + ps);
        DriverColumnInfo info{jc["name"].get<std::string>(), jc["description"].get<std::string>()};
        m.driver_columns.push_back(info.name);
        m.driver_column_info.push_back(std::move(info));
    }

    // validated (lenient — defaults to false if absent)
    if (j.contains("validated") && j["validated"].is_boolean())
        m.validated = j["validated"].get<bool>();

    // grid — kind-agnostic physical shape of this model's output grid.
    if (!j.contains("grid") || !j["grid"].is_object())
        throw std::runtime_error(missing_field("grid", ps));
    {
        const auto& jg = j["grid"];
        for (const char* f : {"n_lst", "n_lat", "n_alt"})
            if (!jg.contains(f) || !jg[f].is_number_integer())
                throw std::runtime_error(missing_field((std::string("grid.") + f).c_str(), ps));
        for (const char* f : {"lat_min_deg", "lat_max_deg", "alt_min_km", "alt_max_km"})
            if (!jg.contains(f) || !jg[f].is_number())
                throw std::runtime_error(missing_field((std::string("grid.") + f).c_str(), ps));

        m.grid.n_lst       = jg["n_lst"].get<int>();
        m.grid.n_lat       = jg["n_lat"].get<int>();
        m.grid.n_alt       = jg["n_alt"].get<int>();
        m.grid.lat_min_deg = jg["lat_min_deg"].get<double>();
        m.grid.lat_max_deg = jg["lat_max_deg"].get<double>();
        m.grid.alt_min_km  = jg["alt_min_km"].get<double>();
        m.grid.alt_max_km  = jg["alt_max_km"].get<double>();

        if (m.grid.n_lst <= 0 || m.grid.n_lat <= 1 || m.grid.n_alt <= 1)
            throw std::runtime_error(
                "ModelManifest::load: 'grid' counts must be positive, with n_lat/n_alt >= 2, in " + ps);
        if (m.grid.n_alt > GRID_MAX_N_ALT)
            throw std::runtime_error(
                "ModelManifest::load: 'grid.n_alt' " + std::to_string(m.grid.n_alt) +
                " exceeds the maximum of " + std::to_string(GRID_MAX_N_ALT) + " in " + ps);
        if (m.grid.lat_min_deg >= m.grid.lat_max_deg)
            throw std::runtime_error(
                "ModelManifest::load: 'grid.lat_min_deg' must be < 'grid.lat_max_deg' in " + ps);
        if (m.grid.alt_min_km >= m.grid.alt_max_km)
            throw std::runtime_error(
                "ModelManifest::load: 'grid.alt_min_km' must be < 'grid.alt_max_km' in " + ps);
    }

    // uncert_scale_factor (lenient — defaults to 1.0 if absent).
    if (j.contains("uncert_scale_factor")) {
        if (!j["uncert_scale_factor"].is_number())
            throw std::runtime_error(
                "ModelManifest::load: 'uncert_scale_factor' must be a number in " + ps);
        m.uncert_scale_factor = j["uncert_scale_factor"].get<double>();
        if (!(m.uncert_scale_factor > 0.0))
            throw std::runtime_error(
                "ModelManifest::load: 'uncert_scale_factor' must be positive in " + ps);
    }

    // ic
    if (!j.contains("ic") || !j["ic"].is_object())
        throw std::runtime_error(missing_field("ic", ps));
    const auto& jic = j["ic"];

    if (!jic.contains("kind") || !jic["kind"].is_string())
        throw std::runtime_error(missing_field("ic.kind", ps));
    m.ic_kind = jic["kind"].get<std::string>();
    if (m.ic_kind.empty())
        throw std::runtime_error("ModelManifest::load: 'ic.kind' must not be empty in " + ps);

    if (!jic.contains("params") || !jic["params"].is_object())
        throw std::runtime_error(missing_field("ic.params", ps));
    const auto& jic_params = jic["params"];
    if (!jic_params.contains("grid_axes") || !jic_params["grid_axes"].is_array())
        throw std::runtime_error(missing_field("ic.params.grid_axes", ps));
    m.ic_grid_axes = jic_params["grid_axes"].get<std::vector<std::string>>();
    if (m.ic_grid_axes.size() != 2)
        throw std::runtime_error(
            "ModelManifest::load: 'ic.params.grid_axes' must have exactly 2 entries "
            "(ic_lookup_table is a 2D interpolator), got " +
            std::to_string(m.ic_grid_axes.size()) + " in " + ps);

    // decoder — kind-agnostic, sibling to ic/drivers/grid, like ic's own kind/params split.
    if (!j.contains("decoder") || !j["decoder"].is_object())
        throw std::runtime_error(missing_field("decoder", ps));
    const auto& jdec = j["decoder"];

    if (!jdec.contains("kind") || !jdec["kind"].is_string())
        throw std::runtime_error(missing_field("decoder.kind", ps));
    m.decoder_kind = jdec["kind"].get<std::string>();
    if (m.decoder_kind.empty())
        throw std::runtime_error("ModelManifest::load: 'decoder.kind' must not be empty in " + ps);

    if (!jdec.contains("params") || !jdec["params"].is_object())
        throw std::runtime_error(missing_field("decoder.params", ps));
    const auto& jdec_params = jdec["params"];

    if (!jdec_params.contains("decode_batch_size") || !jdec_params["decode_batch_size"].is_number_integer())
        throw std::runtime_error(missing_field("decoder.params.decode_batch_size", ps));
    m.decode_batch_size = jdec_params["decode_batch_size"].get<int>();
    if (m.decode_batch_size <= 0)
        throw std::runtime_error(
            "ModelManifest::load: 'decoder.params.decode_batch_size' must be positive in " + ps);

    if (!jdec_params.contains("stages") || !jdec_params["stages"].is_array() ||
            jdec_params["stages"].empty())
        throw std::runtime_error(missing_field("decoder.params.stages", ps));
    for (const auto& jd : jdec_params["stages"]) {
        DecoderStageSpec ds;
        if (!jd.contains("backends") || !jd["backends"].is_object())
            throw std::runtime_error(
                "ModelManifest::load: decoder stage missing 'backends' in " + ps);
        for (const auto& [key, val] : jd["backends"].items()) {
            if (!val.is_string())
                throw std::runtime_error(
                    "ModelManifest::load: decoder backends values must be strings in " + ps);
            ds.backends[key] = val.get<std::string>();
        }
        if (ds.backends.empty())
            throw std::runtime_error(
                "ModelManifest::load: decoder 'backends' must not be empty in " + ps);
        if (!jd.contains("stats") || !jd["stats"].is_string())
            throw std::runtime_error(
                "ModelManifest::load: decoder stage missing 'stats' in " + ps);
        ds.stats = jd["stats"].get<std::string>();
        if (!jd.contains("alt_start") || !jd["alt_start"].is_number_integer())
            throw std::runtime_error(
                "ModelManifest::load: decoder stage missing 'alt_start' in " + ps);
        ds.alt_start = jd["alt_start"].get<int>();
        if (!jd.contains("alt_end") || !jd["alt_end"].is_number_integer())
            throw std::runtime_error(
                "ModelManifest::load: decoder stage missing 'alt_end' in " + ps);
        ds.alt_end = jd["alt_end"].get<int>();
        m.decoder_stages.push_back(std::move(ds));
    }

    // Validate decoder altitude ranges: sort by alt_start, verify exact tiling of [0, grid.n_alt).
    std::sort(m.decoder_stages.begin(), m.decoder_stages.end(),
        [](const DecoderStageSpec& a, const DecoderStageSpec& b) {
            return a.alt_start < b.alt_start;
        });
    if (m.decoder_stages.front().alt_start != 0)
        throw std::runtime_error(
            "ModelManifest::load: first decoder must have alt_start=0 in " + ps);
    for (std::size_t i = 1; i < m.decoder_stages.size(); ++i) {
        if (m.decoder_stages[i].alt_start != m.decoder_stages[i - 1].alt_end)
            throw std::runtime_error(
                "ModelManifest::load: decoder altitude ranges have a gap or overlap in " + ps);
    }
    if (m.decoder_stages.back().alt_end != m.grid.n_alt)
        throw std::runtime_error(
            "ModelManifest::load: last decoder must have alt_end=" +
            std::to_string(m.grid.n_alt) + " in " + ps);

    // Kind-specific block
    if (!j.contains("stacked_ensemble") || !j["stacked_ensemble"].is_object())
        throw std::runtime_error(missing_field("stacked_ensemble", ps));

    const auto& jk = j["stacked_ensemble"];
    StackedEnsembleSpec spec;

    if (!jk.contains("seq_len") || !jk["seq_len"].is_number_integer())
        throw std::runtime_error(missing_field("stacked_ensemble.seq_len", ps));
    spec.seq_len = jk["seq_len"].get<int>();
    if (spec.seq_len <= 0)
        throw std::runtime_error(
            "ModelManifest::load: 'seq_len' must be positive in " + ps);

    // base_models
    if (!jk.contains("base_models") || !jk["base_models"].is_array() ||
            jk["base_models"].empty())
        throw std::runtime_error(missing_field("stacked_ensemble.base_models", ps));
    for (const auto& jbm : jk["base_models"]) {
        BaseModelSpec bm;
        parse_member(jbm, m.schema_version, m.latent_dim, ps, bm);
        spec.base_models.push_back(std::move(bm));
    }

    // meta_model
    if (!jk.contains("meta_model") || !jk["meta_model"].is_object())
        throw std::runtime_error(missing_field("stacked_ensemble.meta_model", ps));
    {
        const auto& jmm = jk["meta_model"];
        const auto meta_err = [&](const std::string& what) {
            return "ModelManifest::load: meta_model " + what + " in " + ps;
        };
        if (m.schema_version < 2) {
            if (!jmm.contains("file") || !jmm["file"].is_string())
                throw std::runtime_error(meta_err("missing 'file'"));
            if (!jmm.contains("backend") || !jmm["backend"].is_string())
                throw std::runtime_error(meta_err("missing 'backend'"));
            if (jmm.contains("model"))
                throw std::runtime_error(meta_err("'model' requires schema_version >= 2"));
            spec.meta_model.model = v1_neural_net(jmm["file"].get<std::string>(),
                                                  jmm["backend"].get<std::string>(), 1);
        } else {
            for (const auto& [name, _] : jmm.items())
                if (name != "model")
                    throw std::runtime_error(meta_err(
                        "has key '" + name + "'; schema_version 2 meta_model is {model}"));
            std::tie(spec.meta_model.model.kind, spec.meta_model.model.params_json) =
                parse_kind_block(jmm, "model", meta_err);
        }
    }

    m.stacked_ensemble = std::move(spec);

    // Cross-check: every decoder backend must have a version in runtime_requirements; model blocks are checked by forecast::make_model().
    std::set<std::string> used_backends;
    for (const auto& ds : m.decoder_stages)
        for (const auto& [b, _] : ds.backends)
            used_backends.insert(b);

    for (const auto& b : used_backends) {
        if (b == "onnx" && m.runtime_requirements.onnxruntime.empty())
            throw std::runtime_error(
                "ModelManifest::load: backend 'onnx' is used but "
                "runtime_requirements.onnxruntime is not set in " + ps);
        if (b == "libtorch" && m.runtime_requirements.libtorch.empty())
            throw std::runtime_error(
                "ModelManifest::load: backend 'libtorch' is used but "
                "runtime_requirements.libtorch is not set in " + ps);
    }

    return m;
}

// Folds the bytes of `path` into the running FNV-1a 64 hash `h`; throws if unreadable.
static void fnv1a_file(const std::filesystem::path& path, std::uint64_t& h) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("model_fingerprint: cannot open " + path.string());
    char buf[65536];
    while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
        const auto n = static_cast<std::size_t>(f.gcount());
        for (std::size_t i = 0; i < n; ++i) {
            h ^= static_cast<unsigned char>(buf[i]);
            h *= 0x100000001b3ull;
        }
    }
    if (f.bad())
        throw std::runtime_error("model_fingerprint: read failed for " + path.string());
}

std::uint64_t model_fingerprint(const std::filesystem::path& exported_dir,
                                const ModelManifest&         manifest) {
    std::uint64_t h = 0xcbf29ce484222325ull;
    fnv1a_file(exported_dir / "model_manifest.json", h);
    for (const auto& ds : manifest.decoder_stages)
        fnv1a_file(exported_dir / ds.stats, h);
    return h;
}

std::string format_fingerprint(std::uint64_t fingerprint) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(fingerprint));
    return buf;
}

std::string ModelManifest::to_summary_json(std::uint64_t fingerprint) const {
    nlohmann::json j;
    j["kind"]        = kind;
    j["fingerprint"] = format_fingerprint(fingerprint);
    j["latent_dim"] = latent_dim;
    j["validated"]  = validated;
    j["grid"] = {
        {"n_lst", grid.n_lst}, {"n_lat", grid.n_lat}, {"n_alt", grid.n_alt},
        {"lat_min_deg", grid.lat_min_deg}, {"lat_max_deg", grid.lat_max_deg},
        {"alt_min_km", grid.alt_min_km}, {"alt_max_km", grid.alt_max_km}
    };
    j["ic"] = {
        {"kind", ic_kind},
        {"axes", ic_grid_axes}
    };
    j["drivers"]["source"] = driver_source;
    auto& jcols = j["drivers"]["columns"] = nlohmann::json::array();
    for (const auto& col : driver_column_info)
        jcols.push_back({{"name", col.name}, {"description", col.description}});

    return j.dump();
}

} // namespace rope::io
