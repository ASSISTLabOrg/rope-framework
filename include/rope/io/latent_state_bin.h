#pragma once
// Latent-state restart file (.lsbin): written by `rope forecast --save-restart`, read by the restart IC; layout in docs/io.md.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace rope::io {

// Timestamped latent trajectory used as a restart initial condition.
struct LatentState {
    std::string               kind;
    std::uint64_t             fingerprint = 0;
    int                       k = 0;
    std::vector<std::int64_t> times;
    std::vector<float>        latent;

    // Number of hourly steps held.
    int n_steps() const noexcept { return static_cast<int>(times.size()); }
};

class LatentStateBin {
public:
    // Throws on bad magic/version, truncation, trailing bytes, N == 0, non-hourly times, or non-finite latents.
    static LatentState load(const std::filesystem::path& path);

    // Validates like load(), then atomically replaces `path` (temp file + rename).
    static void save(const LatentState& state, const std::filesystem::path& path);
};

} // namespace rope::io
