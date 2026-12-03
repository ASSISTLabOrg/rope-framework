#pragma once
// Abstract interface for IC (Initial Condition) loading.

#include "rope/io/driver_db.h"

#include <string>
#include <vector>

namespace rope::forecast {

class IICSource {
public:
    virtual ~IICSource() = default;

    // Denormalized latent IC for one history row; a source reads whichever row fields (driver axes, time) it is keyed by.
    virtual std::vector<float> get_latent_coeffs(const io::DriverRow& row) const = 0;

    // The driver-column names this source is indexed by, in axis order; empty for sources not keyed by drivers.
    virtual std::vector<std::string> axis_names() const = 0;

    // Latent dimension (K) of the vectors this source returns.
    virtual int latent_dim() const noexcept = 0;
};

} // namespace rope::forecast
