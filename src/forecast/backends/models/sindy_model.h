#pragma once
// Native evaluator for rope-sindy v1 artifacts (rope-registry/schemas/artifacts/sindy.schema.json).

#include "backends/models/model_interface.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace rope::forecast {

// One factor of a SINDy term: input^n, sin(freq*input) or cos(freq*input).
struct SindyFactor {
    enum class Op : std::uint8_t { POW, SIN, COS };
    int    input = 0;
    Op     op    = Op::POW;
    int    n     = 1;    // POW only
    double freq  = 0.0;  // SIN/COS only
};

// One sparse coefficient: dz/dt[output] += value * terms[term].
struct SindyCoefficient {
    int    term   = 0;
    int    output = 0;
    double value  = 0.0;
};

// Parsed and fully validated rope-sindy artifact.
struct SindyArtifact {
    int                                   state_dim = 0;
    std::vector<std::string>              inputs;
    std::vector<std::vector<SindyFactor>> terms;
    std::vector<SindyCoefficient>         coefficients;
};

// Parses rope-sindy JSON text; throws (prefixed by `at`) on any schema or cross-field violation, including inputs != z0..z{P-1} + driver_columns.
SindyArtifact parse_sindy_artifact(std::string_view json_text, const std::vector<std::string>& driver_columns,
                                   const std::string& at);

// Reads and parses a rope-sindy artifact file; see parse_sindy_artifact().
SindyArtifact load_sindy_artifact(const std::filesystem::path& path, const std::vector<std::string>& driver_columns,
                                  const std::string& at);

// IModel over a SINDy vector field: [B, len(inputs)] -> [B, state_dim]; double-precision, fixed evaluation order; not reentrant.
class SindyModel : public IModel {
public:
    // Compiles the artifact into flat factor and per-term coefficient arrays.
    SindyModel(const SindyArtifact& artifact, std::string name);

    // Allocating forward pass; throws unless input_shape is [B, len(inputs)].
    std::vector<float> infer(const std::vector<float>& input, const std::vector<int64_t>& input_shape,
                             std::vector<int64_t>& output_shape) override;

    // Zero-allocation forward pass; throws unless shapes are [B, len(inputs)] -> [B, state_dim].
    bool try_infer_into(float* input_buf, const std::vector<int64_t>& input_shape,
                        float* output_buf, const std::vector<int64_t>& output_shape) override;

    // Model name for logs and errors.
    const std::string& name() const override { return name_; }

private:
    std::string               name_;
    int                       n_in_ = 0, P_ = 0;
    std::vector<SindyFactor>  factors_;       // all terms' factors, term-major
    std::vector<int>          term_factor_;   // term t's factors: [term_factor_[t], term_factor_[t+1])
    std::vector<int>          term_coeff_;    // term t's coefficients: [term_coeff_[t], term_coeff_[t+1])
    std::vector<int>          coeff_out_;
    std::vector<double>       coeff_val_;
    std::vector<double>       acc_;           // per-row accumulator scratch

    // Batch size B of input_shape; throws unless it is [B, n_in_] with B >= 1.
    int batch_of(const std::vector<int64_t>& input_shape) const;
    // Evaluates B rows of in into out.
    void eval_rows(const float* in, int B, float* out);
};

} // namespace rope::forecast
