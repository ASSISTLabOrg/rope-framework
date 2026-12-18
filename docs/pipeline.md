# Forecast Pipeline

The pipeline is implemented as `StackedEnsemblePipeline` (selected by pipeline kind in `model_manifest.json`), a concrete subclass of the abstract `Pipeline` interface in `include/rope/forecast/pipeline.h`. Each `rope forecast` invocation constructs it fresh via `forecast::load(cfg)`.

`run_streaming(start_iso, horizon, chunk_hours, sink, latent_sink)` is the pure-virtual method each kind implements. `run(start_iso, horizon, latent_mean_out)` is concrete on the base class, collecting `run_streaming()`'s chunks into one `ForecastGrid`. `rope forecast` calls `run_streaming()` directly; tests/tooling wanting one in-memory grid call `run()`.

---

## Pipeline constants

| Constant | Typical value | Meaning |
|----------|---------------|---------|
| `K` | 10 | Latent space dimension (read from manifest) |
| `S` | 3 | Sequence length (read from manifest) |
| `M` | 15 | Base model count (read from manifest) |
| `D` | 16–17 | Total feature dim (K + driver_dim); inferred from `stats_ts.bin` |
| `DECODE_BATCH` | 120 | Max latent vectors per decoder call (read from manifest; capped lower via `decode_batch_size` config) |

---

## Config fields

Defined in `include/rope/forecast/pipeline.h`.

| Field | Default | Meaning |
|-------|---------|---------|
| `exported_dir` | — | Directory of model artifacts |
| `driver_path` | empty | Explicit driver file; bypasses cache manager |
| `cache_dir` | platform default | Where `DriverCacheManager` stores `.swbin` files |
| `cache_max_age_hours` | 24 | Max cached driver file age |
| `intra_threads_base` | 1 | ORT intra-op threads for base models |
| `intra_threads_meta` | 0 (→ hw_concurrency) | ORT intra-op threads for meta model |
| `intra_threads_decoder` | 0 (→ hw_concurrency) | ORT/LibTorch threads for decoder |
| `decoder_device` | `"cpu"` | LibTorch device string for decoder |
| `compute_uncertainty` | `true` | When false, skips UT; sets uncertainty to zero |
| `decode_chunk_hours` | `72` | Bounds peak memory during decode (see "Streaming decode" below). `<=0` = one chunk covering the whole horizon |
| `decode_batch_size` | `0` | Caps the decoder's per-call batch below the manifest's `DECODE_BATCH` (never above). `<=0` = use the manifest value unchanged. See "Streaming decode" below |
| `warmup_time_hours` | `0` | Spin-up hours; applied by the CLI, which forces it to 0 under restart |
| `restart_path` | empty | Saved latent state (`.lsbin`); non-empty selects the restart IC over `manifest.ic.kind` |
| `log` | nullptr | `std::function<void(std::string_view)>` called with load progress |

---

## Initialization

Called once per `rope forecast` invocation. Loads all artifacts from `exported_dir`.

```
Load model_manifest.json  → ModelManifest (paths, columns, latent_dim, …)
Load stats_ts.bin         → FeatureNormalizer (K, D, driver_dim)
Check model blocks        → check_model_block() per member (kind supports member dynamics) and meta_model (supports discrete); params + runtime_requirements
Build M rollouts          → make_rollout(member) per member; checks rollout kind accepts member dynamics, parses params
  sliding_window           → SlidingWindowRollout
  explicit_rk              → ExplicitRkRollout<Tableau, DriverInterp>
select_ic_source()         → restart_path set: RestartICSource (LatentStateBin; kind/latent_dim/fingerprint checked)
                             else: make_ic_source(ic.kind) → ICTable (bilinear + nearest-neighbour)
Load decoder               → IDecoder (make_decoder(); today always a CoaeDecoder wrapping one or more stages)
Resolve driver data       → SpaceWeatherDB::from_file(driver_path or cache)
Load M base models        → make_model(member.model) → vector<IModel>; logs kind/backend (architecture), dynamics, rollout per member
Load meta model           → make_model(meta_model.model) → EnsembleFuser
```

Model blocks and rollouts are checked before any artifact loads, so an incompatible or malformed block fails before ORT session setup.

Driver data resolution: explicit `driver_path` → `DriverCacheManager::get_path(source)` → error. See [driver-system.md](driver-system.md).

---

## `run_streaming(start_iso, H, chunk_hours, sink, latent_sink)` — step by step

`H` here is the CLI's `--horizon` value: the number of autoregressive predictions beyond the given IC at `start_iso`. Output — `mu_lat`, `times`, and everything delivered to `sink` — spans hour 0 (`start_iso` itself, the IC) through hour `H`, inclusive: `H+1` timesteps total. `ForecastGridBinWriter`/`ForecastZarrWriter` are opened with `H+1`, not `H`.

### Step 1: Build the driver window

```cpp
all_rows = DriverWindowBuilder::build(*sw_db_, start_iso, H+1, S);
// Returns S+H rows chronologically.

hist_rows  = all_rows[0 .. S-1]    // S rows ending at start_iso
fcast_rows = all_rows[S-1 .. S+H]  // H+1 rows starting at start_iso
```

Each `DriverRow` carries `f10`, `kp`, `t1`–`t4` (harmonics), `doy`, `hour_int`. The extra forecast row is needed because the rollout slides one step past the last prediction.

### Step 2: Build the initial sequence

```
X_init (S, D) — normalized from hist_rows
```

For each of the S history timesteps:
1. `IICSource::get_latent_coeffs(row)` → K-D latent: IC table at the row's axes (e.g. `(f10, kp)`), or the restart state at `row.tp`
2. Fill driver features by column name (from manifest)
3. Z-score normalize the full `(K + driver_dim)` vector via `FeatureNormalizer`

### Step 3: Build the driver chunk

```
x_chunk (H+1, S, D) — normalized sliding windows
```

Each window is the previous shifted by one timestep, with:
- The **latent** part of the last row zeroed (overwritten by model output)
- The **driver** part filled from `fcast_rows[t]` and normalized

### Step 4: Base model rollout (parallel)

```
base_latents_norm (M, H, K) — H normalized predictions per model
```

Each base model runs its own `IRolloutStrategy::run(model, x_chunk, H, out)` independently. OpenMP parallelizes across models; a member's exception is captured and rethrown after the loop.

`sliding_window` (discrete members), loop `t = 1..H`:
1. Feed `inp (S, D)` → model → `pred (K)`  [normalized latent]
2. Store `pred` at `out[(t-1)*K]`
3. If `t < H`: slide window — `inp[0:S-1] ← inp[1:S]`, `last_row.latent ← pred`, `last_row.driver ← x_chunk[t] drivers`

`x_chunk[t]`'s last row is `fcast_rows[t]` (hour `t`) — the same hour as `pred`, so the appended row is internally consistent (state and driver both describe hour `t`). `x_chunk[H]` (built from `fcast_rows[H]`) is never read by the rollout: the last slide happens at `t = H-1` and reads `x_chunk[H-1]`.

`try_infer_into()` on ONNX models binds I/O buffers once per rollout to avoid per-step allocation.

`explicit_rk` (continuous members, `ExplicitRkRollout`), hour `t-1 → t`:

| Step | Action |
|---|---|
| Init | `y ← [x_chunk[0] last-row latent, 0…]` (length `state_dim`) |
| Drivers | `u0 = x_chunk[t-1]`, `u1 = x_chunk[t]` last-row drivers; stage at fraction `s` uses `hold: u0` or `linear: (1-s)·u0 + s·u1` |
| Substeps | `n` fixed RK steps of `h = 1/(time_unit_hours·n)` model units |
| Check | Non-finite `y` throws |
| Store | `out[(t-1)*K] ← y[0:K]` |

- `linear` reads `x_chunk[H]`'s drivers for the last hour.
- First call per rollout uses `infer()` to validate the output width; later calls use `try_infer_into()`.

### Step 5: Meta model fusion

```cpp
FusionResult meta_out = meta_model_->fuse(x_chunk.data(), T, base_latents_norm.data());
// fuse() packs x_chunk + base_latents into the flat ONNX input internally.
meta_mean_norm (H, K) = meta_out.mean
```

### Step 6: Build `mu_lat`

```
ts_norm.denorm_latents_block(meta_mean_norm, H)   // back to physical space

init_lat (K) = X_init[S-1, 0:K] denormalized     // IC at t=0

mu_lat (H+1, K):
    mu_lat[0]    = init_lat          // initial condition
    mu_lat[1..H] = meta_mean_norm    // H model predictions
```

`latent_sink`, if passed, fires here once with `times` and the full `mu_lat` (all `H+1` rows, IC included), before Step 7; `--save-restart` writes this.

### Step 7: Decode — the only chunked step

Steps 1-6 always run whole-horizon (cheap, latent-space). Only decode is chunked, per `[t_lat, t_lat+count_lat)` of `mu_lat`'s `H+1` rows (`count_lat <= chunk_hours`):

```
# uncertainty off
density = decoder.decode(mu_lat[t_lat:t_lat+count_lat], count_lat, K)
uncertainty = zeros(count_lat × voxels)

# uncertainty on (sigma-point construction still runs once, whole-horizon)
sigma_slice = ut.sigma_lat[t_lat*N_SIG : (t_lat+count_lat)*N_SIG]
dens_sigmas = decoder.decode(sigma_slice, count_lat*N_SIG, K)
density_mean, uncertainty = weighted mean/variance over dens_sigmas via ut.Wm/ut.Wc
```

### Step 8: Deliver each chunk to `sink`

Every row of `mu_lat`/`times` (hour 0 through hour `H`, inclusive — `H+1` rows total) is delivered; nothing is dropped. `t_offset` matches `mu_lat`'s row index, which also matches `ForecastGrid::density`/`uncertainty`/`times`. Chunks arrive in increasing, contiguous order summing to `H+1`. `rope forecast` feeds each chunk straight to `ForecastGridBinWriter`/`ForecastZarrWriter` (both opened with `horizon+1` timesteps); the full grid is never held in memory.

---

## Streaming decode (`decode_chunk_hours`, `decode_batch_size`)

`chunk_hours <= 0` = one chunk (whole horizon). The grid-stitch buffers (`dens_sigmas`/`density_mean`/`uncertainty` in `run_streaming()`) scale with it:

```
peak_bytes ≈ chunk_hours × N_SIG × voxels × 4 × 2   (uncertainty on, N_SIG = 2K+1)
peak_bytes ≈ chunk_hours × voxels × 4                (uncertainty off)
```

Reference model (`K=10`, 72×36×45 grid): ~19.6 MB/chunk-hour with uncertainty on. `rope forecast` logs this estimate at start (`main.cpp`) — it covers the grid-stitch buffers only.

**The dominant memory cost is elsewhere:** the decoder network's own forward-pass working memory, which scales with the batch size of a single decoder call (`min(decode_batch_size, count_lat × N_SIG)`), not with `decode_chunk_hours` or horizon directly. Measured on the reference model: peak RSS scales roughly linearly with that batch size (~67 MB/sample), reproducing near-identically on both the ONNX Runtime and LibTorch decoder backends. Root cause (checked via ONNX shape inference on `coae_decoder.onnx`): the decoder keeps a high channel count through its final upsample stage — the last intermediate tensor before the 1-channel output projection is `[batch, 64, n_lst, n_lat, n_alt]`, not tapered down first. That's a property of the decoder's trained architecture, not something rope-framework's inference code controls. Since `N_SIG=21` with uncertainty on, this batch reaches `decode_batch_size`'s cap (120 by default) at a horizon of only ~5 hours, so the memory floor is reached early and stays roughly flat for longer horizons.

`decode_batch_size` (Config field, default 0 = use the manifest's value) caps this batch, trading more sequential decoder calls for lower peak memory. It does not change results (BatchNormalization nodes use precomputed inference-time stats), but does shift ULP-level floating-point rounding versus a run at a different batch size, since the runtime's thread/tiling strategy is batch-size-dependent — repeated runs at the same batch size remain exactly reproducible.

---

## Component files

| Component | Files |
|-----------|-------|
| Public interface | `include/rope/forecast/pipeline.h`, `src/forecast/pipeline.cpp` |
| Kind dispatch | `src/forecast/pipeline_registry.h/.cpp` |
| Pipeline implementation | `src/forecast/pipelines/stacked_ensemble/stacked_ensemble_pipeline.h/.cpp` |
| Ensemble fuser | `src/forecast/pipelines/stacked_ensemble/ensemble_fuser.h` |
| Model interface, factory, backends | `src/forecast/backends/models/` (`model_interface.h`, `model_factory.h/.cpp`, `onnx_model.h`, `libtorch_model.h`, `sindy_model.h/.cpp`) |
| Runtime version check | `src/forecast/backends/models/runtime_compat.h/.cpp` |
| Decoder abstraction | `src/forecast/backends/decoders/` (`decoder.h`, `decoder_factory.h/.cpp`, `coae_decoder.h/.cpp`, `latent_decoder.h`, `grid_stitch.h`) |
| IC source abstraction | `src/forecast/backends/ic/` (`ic_source.h`, `ic_source_factory.h/.cpp`, `lookup_table_ic_source.h`, `restart_ic_source.h`) |
| Rollout abstraction | `src/forecast/backends/rollout/` (`rollout_strategy.h`, `rollout_factory.h/.cpp`, `sliding_window_rollout.h`, `explicit_rk_rollout.h`) |
| Unscented Transform | `src/forecast/backends/transforms/unscented_transform.h/.cpp` |

| Directory | Holds |
|---|---|
| `src/forecast/` | Kind-agnostic plumbing: `pipeline.cpp`, `pipeline_registry.*`, `config_builder.cpp` |
| `src/forecast/backends/<area>/` | Cross-kind blocks, each an interface + factory + implementations |
| `src/forecast/pipelines/<kind>/` | Everything private to one pipeline kind |

Includes are root-relative to `src/forecast` (e.g. `"backends/rollout/rollout_factory.h"`). See [adding-a-pipeline.md](adding-a-pipeline.md).

---

## Performance notes

- **Base model rollout** is the dominant compute cost. OpenMP parallelizes across M models; always whole-horizon.
- **Decoder** has two nested chunking levels: `decode_chunk_hours` (outer, grid-stitch buffer memory) and `DECODE_BATCH`/`decode_batch_size` (inner, one ONNX/LibTorch call's size — the dominant memory cost; see "Streaming decode" above).
- **UT is optional.** `compute_uncertainty = false` skips it.
- **Driver lookup** is O(log N) binary search on sorted timestamps.
