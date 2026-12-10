#pragma once
// IICSource backed by io::ICTable (manifest ic.kind == "ic_lookup_table").

#include "backends/ic/ic_source.h"
#include "rope/io/ic_table.h"

#include <utility>

namespace rope::forecast {

class LookupTableICSource : public IICSource {
public:
    // Takes ownership of a loaded table.
    explicit LookupTableICSource(io::ICTable table) : table_(std::move(table)) {}

    // Gathers the table's axis values from `row`, then interpolates the table.
    std::vector<float> get_latent_coeffs(const io::DriverRow& row) const override {
        const auto& names = table_.axis_names();
        std::vector<float> axis_vals(names.size());
        for (std::size_t a = 0; a < names.size(); ++a)
            axis_vals[a] = row.get(names[a]);
        return table_.get_latent_coeffs(axis_vals);
    }

    // The table's own axis names, in axis order.
    std::vector<std::string> axis_names() const override { return table_.axis_names(); }

    // The table's latent dimension.
    int latent_dim() const noexcept override { return table_.latent_dim(); }

private:
    io::ICTable table_;
};

} // namespace rope::forecast
