#pragma once
// Declare-only IDecoder factory (light includes so rope_tests links without ORT/LibTorch; concrete decoders only in the .cpp).

#include "backends/decoders/decoder.h"
#include "rope/forecast/pipeline.h"
#include "rope/io/model_manifest.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace rope::forecast {

// Throws std::runtime_error for an unrecognized decoder_kind.
std::unique_ptr<IDecoder> make_decoder(
    const std::filesystem::path& dir,
    const io::ModelManifest&     manifest,
    const Config&                cfg);

// Decoder kinds this build supports; must match rope-registry/decoder_kinds.json.
inline std::vector<std::string> known_decoder_kinds() {
    return {"coae"};
}

} // namespace rope::forecast
