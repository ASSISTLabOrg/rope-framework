#pragma once
// Declare-only: light includes so rope_tests can use known_rollout_kinds() without ORT/LibTorch.

#include "backends/rollout/rollout_strategy.h"
#include "rope/io/model_manifest.h"

#include <memory>
#include <string>
#include <vector>

namespace rope::forecast {

// One rollout kind and the member dynamics it accepts.
struct RolloutKindInfo {
    std::string        kind;
    io::MemberDynamics accepts;
};

// Every rollout kind this build supports; must match rope-registry/rollout_kinds.json.
std::vector<RolloutKindInfo> known_rollout_kinds();

// Builds member `member_index`'s rollout; throws on unknown kind, dynamics mismatch, or invalid params.
std::unique_ptr<IRolloutStrategy> make_rollout(const io::BaseModelSpec& bm, int member_index,
                                               int K, int S, int D);

// Manifest spelling of a dynamics value.
const char* dynamics_name(io::MemberDynamics d);

} // namespace rope::forecast
