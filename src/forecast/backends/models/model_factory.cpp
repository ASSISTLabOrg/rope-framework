#include "backends/models/model_factory.h"
#include "backends/models/onnx_model.h"
#include "backends/models/sindy_model.h"
#ifdef ROPE_USE_LIBTORCH
#  include "backends/models/libtorch_model.h"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>

namespace rope::forecast {

namespace {

constexpr const char* NEURAL_NET = "neural_net";
constexpr const char* SINDY      = "sindy";

// Validated neural_net params.
struct NeuralNetParams {
    std::string  file;
    std::string  backend_name;
    ModelBackend backend = ModelBackend::ONNX;
    int          inter_op_threads = 1;
};

// Error prefix naming the owner and its model kind.
std::string prefix(const std::string& where, const std::string& kind) {
    return "make_model: " + where + " model '" + kind + "': ";
}

// Registry entry for kind; throws if unknown.
ModelKindInfo find_kind(const std::string& kind, const std::string& at) {
    for (auto& k : known_model_kinds())
        if (k.kind == kind) return k;
    throw std::runtime_error(at + "unknown model kind");
}

// Parses block.params_json; throws unless it is a JSON object.
nlohmann::json parse_params(const io::ModelBlockSpec& block, const std::string& at) {
    nlohmann::json params;
    try {
        params = nlohmann::json::parse(block.params_json);
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(at + "malformed params: " + e.what());
    }
    if (!params.is_object())
        throw std::runtime_error(at + "params must be an object");
    return params;
}

// Parses and validates neural_net params, including the backend's runtime requirement.
NeuralNetParams parse_neural_net(const nlohmann::json& p, const io::RuntimeRequirements& reqs,
                                 const std::string& at) {
    static const std::set<std::string> ALLOWED = {"file", "backend", "inter_op_threads"};
    for (const auto& [key, _] : p.items())
        if (!ALLOWED.contains(key))
            throw std::runtime_error(at + "unknown params key '" + key + "'");

    NeuralNetParams out;
    if (!p.contains("file") || !p["file"].is_string() || p["file"].get<std::string>().empty())
        throw std::runtime_error(at + "missing 'file'");
    out.file = p["file"].get<std::string>();

    if (!p.contains("backend") || !p["backend"].is_string())
        throw std::runtime_error(at + "missing 'backend'");
    out.backend_name = p["backend"].get<std::string>();
    if (out.backend_name == "onnx") {
        if (reqs.onnxruntime.empty())
            throw std::runtime_error(at + "backend 'onnx' is used but runtime_requirements.onnxruntime is not set");
        out.backend = ModelBackend::ONNX;
    } else if (out.backend_name == "libtorch") {
        if (reqs.libtorch.empty())
            throw std::runtime_error(at + "backend 'libtorch' is used but runtime_requirements.libtorch is not set");
#ifdef ROPE_USE_LIBTORCH
        out.backend = ModelBackend::LibTorch;
#else
        throw std::runtime_error(at + "backend 'libtorch' is not compiled into this build");
#endif
    } else {
        throw std::runtime_error(at + "unknown backend '" + out.backend_name + "'");
    }

    if (!p.contains("inter_op_threads") || !p["inter_op_threads"].is_number_integer())
        throw std::runtime_error(at + "missing 'inter_op_threads'");
    out.inter_op_threads = p["inter_op_threads"].get<int>();
    if (out.inter_op_threads < 1)
        throw std::runtime_error(at + "'inter_op_threads' must be >= 1");
    return out;
}

// Parses and validates sindy params; returns the artifact file.
std::string parse_sindy_params(const nlohmann::json& p, const std::string& at) {
    for (const auto& [key, _] : p.items())
        if (key != "file")
            throw std::runtime_error(at + "unknown params key '" + key + "'");
    if (!p.contains("file") || !p["file"].is_string() || p["file"].get<std::string>().empty())
        throw std::runtime_error(at + "missing 'file'");
    return p["file"].get<std::string>();
}

// Validates block params for its kind; the kind must already be known.
void check_params(const io::ModelBlockSpec& block, const io::RuntimeRequirements& reqs, const std::string& at) {
    const nlohmann::json params = parse_params(block, at);
    if (block.kind == SINDY) parse_sindy_params(params, at);
    else                     parse_neural_net(params, reqs, at);
}

} // namespace

std::unique_ptr<IModel> make_model(
    const std::string& path,
    ModelBackend       backend,
    int                intra_op_threads,
    int                inter_op_threads,
    bool               use_dnnl,
    const std::string& device)
{
    switch (backend) {
    case ModelBackend::ONNX:
        (void)device;
        return std::make_unique<OnnxModel>(
            path, intra_op_threads, inter_op_threads, use_dnnl);
#ifdef ROPE_USE_LIBTORCH
    case ModelBackend::LibTorch:
        return std::make_unique<LibTorchModel>(path, device, intra_op_threads);
#endif
    }
    throw std::runtime_error("make_model: unknown backend");
}

std::vector<ModelKindInfo> known_model_kinds() {
    return {
        {NEURAL_NET, {io::MemberDynamics::DISCRETE, io::MemberDynamics::CONTINUOUS}},
        {SINDY,      {io::MemberDynamics::CONTINUOUS}},
    };
}

void check_model_block(const io::ModelBlockSpec& block, io::MemberDynamics dynamics,
                       const io::RuntimeRequirements& reqs, const std::string& where) {
    const std::string at   = prefix(where, block.kind);
    const ModelKindInfo info = find_kind(block.kind, at);
    if (std::find(info.dynamics.begin(), info.dynamics.end(), dynamics) == info.dynamics.end()) {
        std::string supported;
        for (auto d : info.dynamics)
            supported += (supported.empty() ? "" : ", ") + std::string(io::dynamics_name(d));
        throw std::runtime_error(at + "does not support " + io::dynamics_name(dynamics) +
                                 " dynamics (supports: " + supported + ")");
    }
    check_params(block, reqs, at);
}

std::string describe_model(const io::ModelBlockSpec& block) {
    const auto p = nlohmann::json::parse(block.params_json);
    return p.contains("backend") ? block.kind + "/" + p["backend"].get<std::string>() : block.kind;
}

std::unique_ptr<IModel> make_model(const io::ModelBlockSpec& block, const ModelLoadContext& ctx,
                                   const std::string& where) {
    const std::string at = prefix(where, block.kind);
    find_kind(block.kind, at);
    if (block.kind == SINDY) {
        const std::string file = parse_sindy_params(parse_params(block, at), at);
        return std::make_unique<SindyModel>(load_sindy_artifact(ctx.dir / file, ctx.driver_columns, at), file);
    }
    const NeuralNetParams p = parse_neural_net(parse_params(block, at), ctx.runtime_requirements, at);
    return make_model((ctx.dir / p.file).string(), p.backend, ctx.intra_op_threads,
                      p.inter_op_threads, false, ctx.device);
}

} // namespace rope::forecast
