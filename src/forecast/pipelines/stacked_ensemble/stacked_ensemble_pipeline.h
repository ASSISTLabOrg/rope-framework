#pragma once

#include "rope/forecast/pipeline.h"
#include "rope/io/model_manifest.h"
#include "rope/io/driver_db.h"
#include "rope/io/stats.h"

#include "backends/decoders/decoder.h"
#include "backends/ic/ic_source.h"
#include "backends/models/model_interface.h"
#include "pipelines/stacked_ensemble/ensemble_fuser.h"
#include "backends/rollout/rollout_strategy.h"

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rope::forecast {

class StackedEnsemblePipeline : public Pipeline {
public:
    // Loads every artifact the manifest names; throws on any mismatch.
    StackedEnsemblePipeline(const Config& cfg, const io::ModelManifest& manifest);
    // See Pipeline::run_streaming.
    void run_streaming(const std::string& start_iso, int horizon, int chunk_hours,
                       const GridChunkSink& sink, const LatentSink& latent_sink) override;
    // Manifest grid.
    GridSpec grid_shape() const override { return grid_shape_; }
    // Manifest kind.
    std::string model_kind() const override { return manifest_kind_; }
    // Latent dimension (K).
    int latent_dim() const override { return K_; }

private:
    // --- Scalars / config ---
    int  K_, S_, M_;
    bool compute_uncertainty_{true};
    float uncert_scale_factor_{1.0f};
    GridSpec grid_shape_;
    std::string manifest_kind_;

    std::vector<std::string>               driver_cols_;
    std::string                            driver_source_;
    std::function<void(std::string_view)>  log_;

    // --- Data sources ---
    std::unique_ptr<io::SpaceWeatherDB>    sw_db_;
    std::unique_ptr<IICSource>             ic_source_;
    std::unique_ptr<io::FeatureNormalizer> ts_norm_;

    // --- Models ---
    std::vector<std::unique_ptr<IModel>>   base_models_;
    std::unique_ptr<EnsembleFuser>         meta_model_;

    std::unique_ptr<IDecoder>                       decoder_;
    std::vector<std::unique_ptr<IRolloutStrategy>>  rollouts_;  // one per base model

    // --- Constructor helpers ---

    // Selects the restart or manifest IC via select_ic_source().
    void load_ic_source(const Config& cfg, const io::ModelManifest& manifest,
                         const std::filesystem::path& dir);
    // Opens driver data from cfg.driver_path or the driver cache.
    void load_sw_db(const Config& cfg);
    // Checks every model block (members and meta) and builds each member's rollout, before anything is loaded.
    void check_blocks_and_build_rollouts(const io::ModelManifest& manifest, int D);
    // Loads the M base models, logging one line per member.
    void load_base_models(const Config& cfg, const io::ModelManifest& manifest,
                           const std::filesystem::path& dir);
    // Loads the meta model wrapped in an EnsembleFuser.
    void load_meta_model(const Config& cfg, const io::ModelManifest& manifest,
                          const std::filesystem::path& dir, int D);

    // --- Sequence building (formerly SequenceBuilder) ---

    // Normalized (S, D) history window: IC latents + drivers per row.
    std::vector<float> build_X_init_norm(
        const std::vector<io::DriverRow>& hist_rows) const;
    // (n_windows, S, D) sliding windows seeded by X_init_norm with forecast drivers.
    std::vector<float> build_x_chunk(
        const std::vector<float>& X_init_norm,
        const std::vector<io::DriverRow>& fcast_rows, int n_windows) const;

    // --- run() phases ---

    // (M, H, K) normalized base-model rollouts.
    std::vector<float> run_base_rollout(
        const std::vector<float>& x_chunk, int H);

    struct MeanLatents {
        std::vector<float> mu_lat;    // (H_lat, K) — IC prepended, denormed
        std::vector<float> init_lat;  // (K) — IC latent at t=0, denormed
    };
    // Fused, denormalized mean trajectory with the IC prepended.
    MeanLatents compute_mean_latents(
        const std::vector<float>& x_chunk,
        const std::vector<float>& base_latents_norm,
        const std::vector<float>& X_init, int H) const;
};

} // namespace rope::forecast
