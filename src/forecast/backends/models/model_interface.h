#pragma once
// Backend-agnostic model interface; concrete backends are OnnxModel (onnx_model.h) and LibTorchModel (libtorch_model.h).

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rope::forecast {

// One loaded network; all pipeline code calls models only through this interface.
class IModel {
public:
    virtual ~IModel() = default;

    // Allocating forward pass on row-major float32 input; fills output_shape and returns the row-major output.
    virtual std::vector<float> infer(
        const std::vector<float>&   input,
        const std::vector<int64_t>& input_shape,
        std::vector<int64_t>&       output_shape
    ) = 0;

    // Zero-copy forward pass into a caller buffer of output_shape; returns false if the backend lacks it.
    virtual bool try_infer_into(
        float*                      input_buf,
        const std::vector<int64_t>& input_shape,
        float*                      output_buf,
        const std::vector<int64_t>& output_shape
    ) { (void)input_buf; (void)input_shape; (void)output_buf; (void)output_shape; return false; }

    // Model name for logs and errors.
    virtual const std::string& name() const = 0;
};

// Backend tag used by make_model().
enum class ModelBackend {
    ONNX,
#ifdef ROPE_USE_LIBTORCH
    LibTorch,
#endif
};

// Loads the model file at path with the given backend and threading; see model_factory.h for manifest model blocks.
std::unique_ptr<IModel> make_model(
    const std::string& path,
    ModelBackend       backend            = ModelBackend::ONNX,
    int                intra_op_threads   = 1,
    int                inter_op_threads   = 1,
    bool               use_dnnl           = false,
    const std::string& device             = "cpu"
);

} // namespace rope::forecast
