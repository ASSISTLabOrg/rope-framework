#pragma once
// Declare-only model-block factory over the backend-level make_model() in model_interface.h.

#include "backends/models/model_interface.h"
#include "rope/io/model_manifest.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace rope::forecast {

// One model kind and the member dynamics it supports.
struct ModelKindInfo {
    std::string                     kind;
    std::vector<io::MemberDynamics> dynamics;
};

// Every model kind this build supports; must match rope-registry/model_kinds.json.
std::vector<ModelKindInfo> known_model_kinds();

// Load-time settings shared by every model block of one pipeline.
struct ModelLoadContext {
    std::filesystem::path   dir;                   // exported_dir; params paths resolve against it
    io::RuntimeRequirements runtime_requirements;  // a backend is usable only if its runtime is set here
    std::vector<std::string> driver_columns;       // manifest driver order; sindy inputs must match it
    int                     intra_op_threads = 1;
    std::string             device           = "cpu";
};

// Throws unless block's kind is known, supports `dynamics`, and its params are valid; `where` names the owner.
void check_model_block(const io::ModelBlockSpec& block, io::MemberDynamics dynamics,
                       const io::RuntimeRequirements& reqs, const std::string& where);

// "kind/backend" log label for a block that passed check_model_block().
std::string describe_model(const io::ModelBlockSpec& block);

// Loads block's model; throws on unknown kind or invalid params, naming `where`.
std::unique_ptr<IModel> make_model(const io::ModelBlockSpec& block, const ModelLoadContext& ctx,
                                   const std::string& where);

} // namespace rope::forecast
