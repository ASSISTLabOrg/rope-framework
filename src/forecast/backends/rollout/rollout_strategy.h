#pragma once
#include "backends/models/model_interface.h"

namespace rope::forecast {

// Time-stepping strategy for one ensemble member; concrete strategies declare `static constexpr io::MemberDynamics ACCEPTS`.
class IRolloutStrategy {
public:
    virtual ~IRolloutStrategy() = default;

    // Rolls `model` out from x_chunk (H+1, S, D) and writes H normalized latents to preds_out (H, K).
    virtual void run(
        IModel&      model,
        const float* x_chunk,
        int          H,
        float*       preds_out
    ) const = 0;
};

} // namespace rope::forecast
