# Model Artifacts

All runtime artifacts live in one flat directory (`paths.exported_dir` in `rope.conf`). Produced by an external training pipeline; read-only at runtime.

---

## Directory layout

```
<exported_dir>/
    model_manifest.json          # self-describing manifest; names every file below
    base_model_NN.onnx|.pt       # neural_net members (M from the manifest)
    base_model_NN.sindy.json     # sindy members
    meta_model.onnx|.pt          # ensemble fusion weights
    coae_decoder.onnx|.pt        # decoder stage(s), per decoder.params.stages
    stats_ts.bin                 # feature normalizer statistics
    stats_cae.bin                # decoder denormalizer statistics (one per stage)
    ic_table.icbin               # IC lookup table
```

- File names are whatever the manifest declares; the names above are exporter defaults.
- Schemas live in rope-registry: `schemas/kinds/stacked_ensemble.schema.json`, `model_kinds.json`, `rollout_kinds.json`, `schemas/artifacts/sindy.schema.json`.

---

## Base models — `stacked_ensemble.base_models[]`

Member block:

| Field | Required | Meaning |
|---|---|---|
| `model` | yes | `{kind, params}` — how the member is evaluated |
| `architecture` | yes | free label (e.g. `lstm`, `node_mlp`, `sindy_poly2`); logged at load only |
| `dynamics` | yes | `discrete` or `continuous` |
| `rollout` | yes | `{kind, params}` — time-stepping strategy |
| `time_unit_hours` | continuous only | hours per model time unit |
| `state_dim` | continuous, optional | state width P ≥ K (default K); latent is `z[0..K)` |

Model kinds:

| Kind | Params | Dynamics |
|---|---|---|
| `neural_net` | `file`, `backend` (`onnx`\|`libtorch`), `inter_op_threads` (optional) | discrete, continuous |
| `sindy` | `file` (rope-sindy JSON) | continuous |

Rollout kinds:

| Kind | Params | Accepts |
|---|---|---|
| `sliding_window` | — | discrete |
| `explicit_rk` | `method` (`euler`\|`rk2`\|`rk4`), `substeps`, `driver_interpolation` (`linear`\|`hold`) | continuous |

Model kind → `dynamics` → rollout `accepts` is checked before any artifact loads; a mismatch fails the load.

I/O contracts (normalized space):

| Dynamics | Input | Output |
|---|---|---|
| discrete | `(1, S, D)` feature window | `(1, K)` next latent |
| continuous | `(B, P + Dd)` `[state \| drivers]` | `(B, P)` dz/dt |

- Discrete members run H times, auto-regressively.
- Continuous members are integrated by `explicit_rk` and sampled at each hour.

### SINDy artifact — `*.sindy.json`

| Field | Meaning |
|---|---|
| `format`, `format_version` | `"rope-sindy"`, `1` |
| `state_dim` | P |
| `inputs` | must equal `z0..z{P-1}` + manifest `driver_columns`, in order |
| `terms[]` | product of factors: `pow` (n 1–64), `sin(freq·x)`, `cos(freq·x)`; empty = 1 |
| `coefficients[]` | sparse `[term, output, value]` triplets |

- Evaluated natively in double precision with a fixed summation order; no ONNX Runtime.
- Written by rope-dev-tools `export/sindy.py`.

---

## Meta model — `stacked_ensemble.meta_model`

`{model: {kind, params}}`; kind must support `discrete`.

| | Shape |
|---|---|
| Input | `x_chunk (T, S, D)` feature windows |
| Output, coefficient-level | `(T, M, K)` weights |
| Output, member-level | `(T, M)` weights |

Mode is detected from the output's rank (or its size, if flat).

```
mean[t,k] = Σ_m w[t,m,k] · z_m[t,k]
std[t,k]  = sqrt( Σ_m w[t,m,k] · (z_m[t,k] − mean[t,k])² )
```

---

## COAE decoder — `decoder.params.stages[]`

Each stage decodes one altitude band `[alt_start, alt_end)`:

| Stage field | Meaning |
|---|---|
| `backends` | `{onnx: file, libtorch: file}`; at least one |
| `stats` | stage's `stats_cae.bin` |
| `alt_start`, `alt_end` | altitude bin range |

- **Input:** `(batch, K)` physical latents.
- **Output:** `(batch, 1, n_lst, n_lat, n_alt_stage)` log10-normalized density.
- **Denormalization:** `density = 10 ^ (out × σ_cae + μ_cae)`, applied by `CoaeDenormalizer::apply_inplace()`.
- **Batching:** batches hold up to `decoder.params.decode_batch_size` latents (default 120); `rope.conf` `forecast.decode_batch_size` can only lower it.
- **Backend:** LibTorch builds use `libtorch` when the stage has it (honours `decoder.device`); otherwise `onnx`.

---

## `stats_ts.bin` — feature normalizer

Z-score statistics for `[latent | driver]`.

```
uint32  ndim
uint32  shape[ndim]     // typically [D]
float32 mu[N]           // N = product(shape)
float32 sigma[N]
```

`D = K + driver_dim`; `driver_dim` is derived from the shape. Used by `FeatureNormalizer`:

| Method | Normalizes |
|---|---|
| `norm_full_inplace` | full `(K + driver_dim)` vector |
| `norm_driver_inplace` | driver portion only |
| `denorm_latents_inplace` | latents back to physical |

---

## `stats_cae.bin` — decoder denormalizer

| Shape | Meaning |
|---|---|
| `(1,)` | scalar μ/σ for all voxels |
| `(1, n_lst, n_lat, n_alt)` | per-voxel μ/σ matching the stage's grid |

Selected automatically from the shape at load.

---

## Drivers and IC config

- `drivers.columns` (`{name, description}`) are resolved by name via `DriverRow::get()`. The `drivers.source` key picks the cache file when no `driver_path` is set.
- `ic.params.grid_axes` (2 names) and `latent_dim` must match the IC table's axes and K; a mismatch throws.

---

## `ic_table.icbin`

- Binary IC lookup table; format in [driver-system.md](driver-system.md).
- Maps the 2-axis grid (`ic.params.grid_axes`, commonly F10/Kp) to K-dim latent ICs by bilinear interpolation.
- Built from CSV via `rope convert-ic`.
- Skipped when a restart `.lsbin` is given (`rope forecast --restart`).

---

## Version compatibility

- `runtime_requirements` records the ORT/LibTorch versions used for export.
- A mismatch with the linked runtime is a hard failure at load.
- Pinned versions: `cmake/Dependencies.cmake`.
- `sindy` members add no runtime requirement.
