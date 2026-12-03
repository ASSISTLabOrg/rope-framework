#include "rope/io/latent_state_bin.h"

#include <chrono>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>

namespace rope::io {

static constexpr std::uint32_t LS_MAGIC        = 0x534C5052u;  // "RPLS"
static constexpr std::uint32_t LS_VERSION      = 1u;
static constexpr std::uint32_t LS_MAX_KIND_LEN = 256u;
static constexpr std::int64_t  LS_STEP_SECONDS = 3600;

namespace {

// Temp path in the same directory as `path`, so rename() stays on one volume.
std::filesystem::path make_temp_path(const std::filesystem::path& path) {
    auto ticks = static_cast<std::uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::random_device rd;
    auto suffix = path.filename().string() + ".tmp-" +
                  std::to_string(ticks) + "-" + std::to_string(rd());
    return path.parent_path() / suffix;
}

// Throws unless `s` is a well-formed restart state; `who`/`where` prefix the message.
void validate(const LatentState& s, const std::string& who, const std::string& where) {
    if (s.k <= 0)
        throw std::runtime_error(who + ": latent_dim must be positive in " + where);
    if (s.times.empty())
        throw std::runtime_error(who + ": restart state holds no timesteps in " + where);
    if (s.kind.empty() || s.kind.size() > LS_MAX_KIND_LEN)
        throw std::runtime_error(who + ": implausible kind length " +
                                 std::to_string(s.kind.size()) + " in " + where);
    if (s.latent.size() != s.times.size() * static_cast<std::size_t>(s.k))
        throw std::runtime_error(who + ": latent holds " + std::to_string(s.latent.size()) +
                                 " floats, expected n_steps*latent_dim=" +
                                 std::to_string(s.times.size() * static_cast<std::size_t>(s.k)) +
                                 " in " + where);
    for (std::size_t i = 1; i < s.times.size(); ++i)
        if (s.times[i] - s.times[i - 1] != LS_STEP_SECONDS)
            throw std::runtime_error(who + ": times are not hourly-contiguous at step " +
                                     std::to_string(i) + " in " + where);
    for (std::size_t i = 0; i < s.latent.size(); ++i)
        if (!std::isfinite(s.latent[i]))
            throw std::runtime_error(who + ": non-finite latent value at index " +
                                     std::to_string(i) + " in " + where);
}

} // namespace

LatentState LatentStateBin::load(const std::filesystem::path& path) {
    const std::string ps = path.string();
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("LatentStateBin::load: cannot open restart file " + ps);

    std::uint32_t magic = 0, version = 0, k = 0, n = 0, kind_len = 0;
    std::uint64_t fingerprint = 0;
    f.read(reinterpret_cast<char*>(&magic),       4);
    f.read(reinterpret_cast<char*>(&version),     4);
    f.read(reinterpret_cast<char*>(&k),           4);
    f.read(reinterpret_cast<char*>(&n),           4);
    f.read(reinterpret_cast<char*>(&fingerprint), 8);
    f.read(reinterpret_cast<char*>(&kind_len),    4);
    if (!f)
        throw std::runtime_error("LatentStateBin::load: failed to read header from " + ps);
    if (magic != LS_MAGIC)
        throw std::runtime_error("LatentStateBin::load: bad magic in " + ps + " (not a .lsbin file)");
    if (version != LS_VERSION)
        throw std::runtime_error("LatentStateBin::load: unsupported version " +
                                 std::to_string(version) + " in " + ps);
    if (kind_len == 0 || kind_len > LS_MAX_KIND_LEN)
        throw std::runtime_error("LatentStateBin::load: implausible kind length " +
                                 std::to_string(kind_len) + " in " + ps);
    if (k == 0 || n == 0)
        throw std::runtime_error("LatentStateBin::load: latent_dim and n_steps must be positive in " + ps);

    const std::uintmax_t expected = 28u + kind_len +
        static_cast<std::uintmax_t>(n) * sizeof(std::int64_t) +
        static_cast<std::uintmax_t>(n) * k * sizeof(float);
    const std::uintmax_t actual = std::filesystem::file_size(path);
    if (actual < expected)
        throw std::runtime_error("LatentStateBin::load: truncated restart file " + ps +
                                 " (" + std::to_string(actual) + " bytes, header implies " +
                                 std::to_string(expected) + ")");
    if (actual > expected)
        throw std::runtime_error("LatentStateBin::load: trailing bytes after body in " + ps +
                                 " (" + std::to_string(actual) + " bytes, header implies " +
                                 std::to_string(expected) + ")");

    LatentState s;
    s.k           = static_cast<int>(k);
    s.fingerprint = fingerprint;
    s.kind.resize(kind_len);
    f.read(s.kind.data(), kind_len);

    s.times.resize(n);
    s.latent.resize(static_cast<std::size_t>(n) * k);
    f.read(reinterpret_cast<char*>(s.times.data()),
           static_cast<std::streamsize>(s.times.size() * sizeof(std::int64_t)));
    f.read(reinterpret_cast<char*>(s.latent.data()),
           static_cast<std::streamsize>(s.latent.size() * sizeof(float)));
    if (!f)
        throw std::runtime_error("LatentStateBin::load: read failed for " + ps);

    validate(s, "LatentStateBin::load", ps);
    return s;
}

void LatentStateBin::save(const LatentState& state, const std::filesystem::path& path) {
    validate(state, "LatentStateBin::save", path.string());

    auto tmp = make_temp_path(path);
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f)
            throw std::runtime_error("LatentStateBin::save: cannot open " + tmp.string());

        const std::uint32_t magic    = LS_MAGIC;
        const std::uint32_t version  = LS_VERSION;
        const auto          k        = static_cast<std::uint32_t>(state.k);
        const auto          n        = static_cast<std::uint32_t>(state.times.size());
        const auto          kind_len = static_cast<std::uint32_t>(state.kind.size());
        f.write(reinterpret_cast<const char*>(&magic),             4);
        f.write(reinterpret_cast<const char*>(&version),           4);
        f.write(reinterpret_cast<const char*>(&k),                 4);
        f.write(reinterpret_cast<const char*>(&n),                 4);
        f.write(reinterpret_cast<const char*>(&state.fingerprint), 8);
        f.write(reinterpret_cast<const char*>(&kind_len),          4);
        f.write(state.kind.data(), kind_len);
        f.write(reinterpret_cast<const char*>(state.times.data()),
                static_cast<std::streamsize>(state.times.size() * sizeof(std::int64_t)));
        f.write(reinterpret_cast<const char*>(state.latent.data()),
                static_cast<std::streamsize>(state.latent.size() * sizeof(float)));
        f.flush();
        if (!f) {
            f.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw std::runtime_error("LatentStateBin::save: write failed for " + tmp.string());
        }
    }
    std::filesystem::rename(tmp, path);
}

} // namespace rope::io
