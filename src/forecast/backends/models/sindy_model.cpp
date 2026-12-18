#include "backends/models/sindy_model.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace rope::forecast {

namespace {

using nlohmann::json;

// Largest pow exponent; matches the artifact schema.
constexpr int SINDY_MAX_POW = 64;

// Throws unless j is an object whose keys are exactly `required`.
void require_keys(const json& j, const std::set<std::string>& required, const std::string& at) {
    if (!j.is_object())
        throw std::runtime_error(at + "must be an object");
    for (const auto& k : required)
        if (!j.contains(k))
            throw std::runtime_error(at + "missing '" + k + "'");
    for (const auto& [k, _] : j.items())
        if (!required.contains(k))
            throw std::runtime_error(at + "unknown key '" + k + "'");
}

// Integer at j[key] in [min, max]; throws otherwise.
int get_int(const json& j, const char* key, int min, const std::string& at, int max = 1'000'000'000) {
    if (!j[key].is_number_integer())
        throw std::runtime_error(at + "'" + key + "' must be an integer");
    const auto v = j[key].get<std::int64_t>();
    if (v < min || v > max)
        throw std::runtime_error(at + "'" + key + "' out of range: " + std::to_string(v));
    return static_cast<int>(v);
}

// Finite number at j; throws otherwise.
double get_finite(const json& j, const std::string& at) {
    if (!j.is_number())
        throw std::runtime_error(at + "must be a number");
    const double v = j.get<double>();
    if (!std::isfinite(v))
        throw std::runtime_error(at + "must be finite");
    return v;
}

// Parses one factor object.
SindyFactor parse_factor(const json& jf, int n_inputs, const std::string& at) {
    if (!jf.is_object() || !jf.contains("fn") || !jf["fn"].is_string())
        throw std::runtime_error(at + "missing 'fn'");
    const std::string fn = jf["fn"].get<std::string>();
    SindyFactor f;
    if (fn == "pow") {
        require_keys(jf, {"input", "fn", "n"}, at);
        f.op = SindyFactor::Op::POW;
        f.n  = get_int(jf, "n", 1, at, SINDY_MAX_POW);
    } else if (fn == "sin" || fn == "cos") {
        require_keys(jf, {"input", "fn", "freq"}, at);
        f.op   = fn == "sin" ? SindyFactor::Op::SIN : SindyFactor::Op::COS;
        f.freq = get_finite(jf["freq"], at + "'freq' ");
    } else {
        throw std::runtime_error(at + "unknown fn '" + fn + "'");
    }
    f.input = get_int(jf, "input", 0, at);
    if (f.input >= n_inputs)
        throw std::runtime_error(at + "input " + std::to_string(f.input) + " out of range (" +
                                 std::to_string(n_inputs) + " inputs)");
    return f;
}

} // namespace

SindyArtifact parse_sindy_artifact(std::string_view json_text, const std::vector<std::string>& driver_columns,
                                   const std::string& at) {
    json j;
    try {
        j = json::parse(json_text);
    } catch (const json::exception& e) {
        throw std::runtime_error(at + "malformed JSON: " + e.what());
    }
    require_keys(j, {"format", "format_version", "state_dim", "inputs", "terms", "coefficients"}, at);
    if (j["format"] != "rope-sindy")
        throw std::runtime_error(at + "'format' must be \"rope-sindy\"");
    if (!j["format_version"].is_number_integer() || j["format_version"].get<std::int64_t>() != 1)
        throw std::runtime_error(at + "unsupported format_version " + j["format_version"].dump() + " (this build reads 1)");

    SindyArtifact a;
    a.state_dim = get_int(j, "state_dim", 1, at);

    if (!j["inputs"].is_array())
        throw std::runtime_error(at + "'inputs' must be an array");
    for (const auto& n : j["inputs"]) {
        if (!n.is_string())
            throw std::runtime_error(at + "'inputs' entries must be strings");
        a.inputs.push_back(n.get<std::string>());
    }
    std::vector<std::string> expected;
    for (int i = 0; i < a.state_dim; ++i) expected.push_back("z" + std::to_string(i));
    expected.insert(expected.end(), driver_columns.begin(), driver_columns.end());
    if (a.inputs != expected) {
        std::string want, got;
        for (const auto& s : expected) want += (want.empty() ? "" : ",") + s;
        for (const auto& s : a.inputs) got += (got.empty() ? "" : ",") + s;
        throw std::runtime_error(at + "inputs [" + got + "] != expected [" + want + "] (z0..z" +
                                 std::to_string(a.state_dim - 1) + " then the manifest's driver_columns)");
    }
    const int n_inputs = static_cast<int>(a.inputs.size());

    if (!j["terms"].is_array() || j["terms"].empty())
        throw std::runtime_error(at + "'terms' must be a non-empty array");
    for (std::size_t t = 0; t < j["terms"].size(); ++t) {
        const auto& jt = j["terms"][t];
        const std::string tat = at + "terms[" + std::to_string(t) + "] ";
        require_keys(jt, {"factors"}, tat);
        if (!jt["factors"].is_array())
            throw std::runtime_error(tat + "'factors' must be an array");
        std::vector<SindyFactor> factors;
        for (std::size_t k = 0; k < jt["factors"].size(); ++k)
            factors.push_back(parse_factor(jt["factors"][k], n_inputs,
                                           tat + "factors[" + std::to_string(k) + "] "));
        a.terms.push_back(std::move(factors));
    }

    if (!j["coefficients"].is_array())
        throw std::runtime_error(at + "'coefficients' must be an array");
    std::set<std::pair<int, int>> seen;
    for (std::size_t c = 0; c < j["coefficients"].size(); ++c) {
        const auto& jc = j["coefficients"][c];
        const std::string cat = at + "coefficients[" + std::to_string(c) + "] ";
        if (!jc.is_array() || jc.size() != 3 || !jc[0].is_number_integer() || !jc[1].is_number_integer())
            throw std::runtime_error(cat + "must be [term, output, value]");
        SindyCoefficient co;
        const auto term = jc[0].get<std::int64_t>(), out = jc[1].get<std::int64_t>();
        if (term < 0 || term >= static_cast<std::int64_t>(a.terms.size()))
            throw std::runtime_error(cat + "term " + std::to_string(term) + " out of range");
        if (out < 0 || out >= a.state_dim)
            throw std::runtime_error(cat + "output " + std::to_string(out) + " out of range (state_dim " +
                                     std::to_string(a.state_dim) + ")");
        co.term   = static_cast<int>(term);
        co.output = static_cast<int>(out);
        co.value  = get_finite(jc[2], cat + "value ");
        if (!seen.emplace(co.term, co.output).second)
            throw std::runtime_error(cat + "duplicates (" + std::to_string(co.term) + ", " +
                                     std::to_string(co.output) + ")");
        a.coefficients.push_back(co);
    }
    return a;
}

SindyArtifact load_sindy_artifact(const std::filesystem::path& path, const std::vector<std::string>& driver_columns,
                                  const std::string& at) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error(at + "cannot open " + path.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_sindy_artifact(ss.str(), driver_columns, at + path.filename().string() + ": ");
}

SindyModel::SindyModel(const SindyArtifact& a, std::string name)
    : name_(std::move(name)),
      n_in_(static_cast<int>(a.inputs.size())),
      P_(a.state_dim),
      acc_(static_cast<std::size_t>(a.state_dim))
{
    const int n_terms = static_cast<int>(a.terms.size());
    term_factor_.reserve(n_terms + 1);
    for (const auto& t : a.terms) {
        term_factor_.push_back(static_cast<int>(factors_.size()));
        factors_.insert(factors_.end(), t.begin(), t.end());
    }
    term_factor_.push_back(static_cast<int>(factors_.size()));

    // Stable sort keeps file order within a term, so accumulation order is fixed by the artifact.
    std::vector<SindyCoefficient> cs = a.coefficients;
    std::stable_sort(cs.begin(), cs.end(),
                     [](const SindyCoefficient& x, const SindyCoefficient& y) { return x.term < y.term; });
    term_coeff_.assign(n_terms + 1, 0);
    for (const auto& c : cs) {
        ++term_coeff_[c.term + 1];
        coeff_out_.push_back(c.output);
        coeff_val_.push_back(c.value);
    }
    for (int t = 0; t < n_terms; ++t) term_coeff_[t + 1] += term_coeff_[t];
}

int SindyModel::batch_of(const std::vector<int64_t>& s) const {
    if (s.size() != 2 || s[0] < 1 || s[1] != n_in_)
        throw std::runtime_error("SindyModel " + name_ + ": input shape must be [B, " +
                                 std::to_string(n_in_) + "]");
    return static_cast<int>(s[0]);
}

void SindyModel::eval_rows(const float* in, int B, float* out) {
    const int n_terms = static_cast<int>(term_factor_.size()) - 1;
    for (int b = 0; b < B; ++b) {
        const float* x = in + static_cast<std::size_t>(b) * n_in_;
        std::fill(acc_.begin(), acc_.end(), 0.0);
        for (int t = 0; t < n_terms; ++t) {
            const int c0 = term_coeff_[t], c1 = term_coeff_[t + 1];
            if (c0 == c1) continue;
            double v = 1.0;
            for (int f = term_factor_[t]; f < term_factor_[t + 1]; ++f) {
                const SindyFactor& fac = factors_[f];
                const double xi = x[fac.input];
                switch (fac.op) {
                case SindyFactor::Op::POW:
                    for (int k = 0; k < fac.n; ++k) v *= xi;
                    break;
                case SindyFactor::Op::SIN: v *= std::sin(fac.freq * xi); break;
                case SindyFactor::Op::COS: v *= std::cos(fac.freq * xi); break;
                }
            }
            for (int c = c0; c < c1; ++c) acc_[coeff_out_[c]] += coeff_val_[c] * v;
        }
        float* o = out + static_cast<std::size_t>(b) * P_;
        for (int p = 0; p < P_; ++p) o[p] = static_cast<float>(acc_[p]);
    }
}

std::vector<float> SindyModel::infer(const std::vector<float>& input, const std::vector<int64_t>& input_shape,
                                     std::vector<int64_t>& output_shape) {
    const int B = batch_of(input_shape);
    if (input.size() != static_cast<std::size_t>(B) * n_in_)
        throw std::runtime_error("SindyModel " + name_ + ": input has " + std::to_string(input.size()) +
                                 " values, shape implies " + std::to_string(static_cast<std::size_t>(B) * n_in_));
    std::vector<float> out(static_cast<std::size_t>(B) * P_);
    eval_rows(input.data(), B, out.data());
    output_shape = {B, P_};
    return out;
}

bool SindyModel::try_infer_into(float* input_buf, const std::vector<int64_t>& input_shape,
                                float* output_buf, const std::vector<int64_t>& output_shape) {
    const int B = batch_of(input_shape);
    if (output_shape.size() != 2 || output_shape[0] != B || output_shape[1] != P_)
        throw std::runtime_error("SindyModel " + name_ + ": output shape must be [" + std::to_string(B) +
                                 ", " + std::to_string(P_) + "]");
    eval_rows(input_buf, B, output_buf);
    return true;
}

} // namespace rope::forecast
