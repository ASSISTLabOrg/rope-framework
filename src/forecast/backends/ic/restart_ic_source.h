#pragma once
// IICSource backed by a saved io::LatentState (runtime restart; never a manifest ic.kind).

#include "backends/ic/ic_source.h"
#include "rope/core/datetime.h"
#include "rope/io/latent_state_bin.h"

#include <stdexcept>
#include <utility>

namespace rope::forecast {

class RestartICSource : public IICSource {
public:
    // Takes ownership of a validated, hourly-contiguous state.
    explicit RestartICSource(io::LatentState state) : state_(std::move(state)) {}

    // Returns the saved latent at row.tp; throws if the state does not cover that hour.
    std::vector<float> get_latent_coeffs(const io::DriverRow& row) const override {
        const std::int64_t t0  = state_.times.front();
        const std::int64_t off = static_cast<std::int64_t>(row.tp) - t0;
        if (off < 0 || off % 3600 != 0 || off / 3600 >= state_.n_steps())
            throw std::runtime_error(
                "RestartICSource: restart state has no latent at " + format_iso(row.tp) +
                " (covers " + format_iso(state_.times.front()) + " to " +
                format_iso(state_.times.back()) + ", hourly)");
        const auto base = static_cast<std::size_t>(off / 3600) * static_cast<std::size_t>(state_.k);
        return {state_.latent.begin() + static_cast<std::ptrdiff_t>(base),
                state_.latent.begin() + static_cast<std::ptrdiff_t>(base + state_.k)};
    }

    // Restart is keyed by time, not driver axes.
    std::vector<std::string> axis_names() const override { return {}; }

    // The saved state's latent dimension.
    int latent_dim() const noexcept override { return state_.k; }

private:
    io::LatentState state_;
};

} // namespace rope::forecast
