# Adding a Pipeline Kind

## How the registry works

`forecast::load(cfg)` reads `model_manifest.json` from `exported_dir`, checks `manifest.kind`, and dispatches to the matching constructor via `create_pipeline_for_kind()` in `src/forecast/pipeline_registry.cpp`. There is no plugin system — it is a plain string switch. Adding a new kind requires a code change in this file.

`known_kinds()` in `pipeline_registry.h` is tested against the `stable` entries in `rope-registry/pipeline_kinds.json` (Category A test `test_kind_registry.cpp`). Both must be updated in sync.

---

## Checklist

### 1. `rope-registry` — add the kind

Add an entry to `pipeline_kinds.json`:
```json
{ "kind": "my_new_kind", "schema": "schemas/kinds/my_new_kind.schema.json", "status": "stable" }
```

Optionally add a JSON Schema at the path above (not required by the runtime, but useful for tooling).

### 2. `include/rope/io/model_manifest.h` — add a spec struct

```cpp
struct MyNewKindSpec {
    // fields the manifest parser will populate
};
```

Add an optional field to `ModelManifest`:
```cpp
// Present iff kind == "my_new_kind".
std::optional<MyNewKindSpec> my_new_kind;
```

### 3. `src/io/model_manifest.cpp` — parse the spec

Add a branch to the manifest loader that populates `my_new_kind` when `manifest.kind == "my_new_kind"`.

### 4. `src/forecast/` — write the pipeline

Create `src/forecast/pipelines/my_new_kind/` holding `my_new_kind_pipeline.h`/`.cpp` and helpers private to this kind (cf. `pipelines/stacked_ensemble/ensemble_fuser.h`).

Reuse the cross-kind blocks in `src/forecast/backends/` rather than duplicating them:

| Block | Directory | Entry point |
|---|---|---|
| Model (`IModel`; `neural_net` = ONNX/LibTorch) | `backends/models/` | `check_model_block()` / `make_model(block, ctx, where)` |
| IC source (`IICSource`) | `backends/ic/` | `select_ic_source()` / `make_ic_source()` |
| Decoder (`IDecoder`) | `backends/decoders/` | `make_decoder()` |
| Rollout (`IRolloutStrategy`) | `backends/rollout/` | `make_rollout()` |
| Uncertainty transforms | `backends/transforms/` | `ut_sigma_points()` |

- A kind with no learned models may skip `backends/models/` but likely still needs `ic/` and `decoders/`.
- Includes are root-relative to `src/forecast`.

The pipeline class must:
- Inherit `Pipeline` from `include/rope/forecast/pipeline.h`
- Implement its pure-virtual methods: `run_streaming(start_iso, horizon, chunk_hours, sink, latent_sink)`, `grid_shape()`, `model_kind()`, `latent_dim()` — `run()` is concrete on the base class and calls `run_streaming()`
- Get the IC via `select_ic_source(cfg, manifest, dir)`, not `make_ic_source()` — that is what makes the restart IC work for the new kind
- Call `latent_sink(times, mu_lat)` with the denormalized latent trajectory so `--save-restart` works
- Take `(const Config& cfg, const io::ModelManifest& manifest)` in its constructor

### 5. `src/forecast/pipeline_registry.cpp` — register it

```cpp
#include "pipelines/my_new_kind/my_new_kind_pipeline.h"

// In create_pipeline_for_kind():
if (manifest.kind == "my_new_kind")
    return std::make_unique<MyNewKindPipeline>(cfg, manifest);
```

### 6. `src/forecast/pipeline_registry.h` — update `known_kinds()`

```cpp
inline std::vector<std::string> known_kinds() {
    return {"stacked_ensemble", "my_new_kind"};
}
```

### 7. `CMakeLists.txt` — add source files

```cmake
add_library(rope_forecast STATIC
    ...
    src/forecast/pipelines/my_new_kind/my_new_kind_pipeline.cpp
)
```

---

## Adding a rollout kind

| Step | Where |
|---|---|
| Strategy class deriving `IRolloutStrategy`, with `static constexpr io::MemberDynamics ACCEPTS` | `src/forecast/backends/rollout/<name>_rollout.h` |
| Kind name + `ACCEPTS` in `known_rollout_kinds()`; params parsing + construction in `make_rollout()` | `backends/rollout/rollout_factory.cpp` |
| Entry `{kind, schema, accepts, status}` | `rope-registry/rollout_kinds.json` |
| Params schema | `rope-registry/schemas/rollout/<kind>.schema.json` |
| Drift test (names + `accepts`) | `tests/cpp/test_rollout_factory.cpp` (already generic) |
| A new dynamics value (e.g. stochastic) | `io::MemberDynamics`, member parsing in `model_manifest.cpp`, kind schema member shapes |

---

## Adding a model kind

| Step | Where |
|---|---|
| `IModel` implementation (e.g. native SINDy evaluation) | `src/forecast/backends/models/<name>_model.h` |
| Kind name + supported dynamics in `known_model_kinds()`; params parsing in `check_model_block()`/`make_model()` | `backends/models/model_factory.cpp` |
| Entry `{kind, schema, dynamics, status}` | `rope-registry/model_kinds.json` |
| Params schema | `rope-registry/schemas/model/<kind>.schema.json` |
| Drift test (names + `dynamics`) | `tests/cpp/test_model_factory.cpp` (already generic) |
| Exporter output for the kind | `rope-dev-tools/src/rope_dev_tools/export/kinds/stacked_ensemble.py` (`_member_manifest_entry`) |

- Kind = evaluation method; a new network architecture is not a new kind.

---

## Constraints

- `run_streaming()` is the one method a new kind implements; initialization happens entirely in the constructor.
- `Config` is the runtime config (`rope.conf` values). `ModelManifest` is the per-artifact spec. The pipeline constructor receives both.
- `forecast-invariants.md` rules apply to any new pipeline: uncertainty is mandatory, fail loudly, deterministic output.
- The `kind` string is part of the public contract (it appears in `model_manifest.json` alongside the artifacts). Treat changes to an existing kind's string as a breaking change.
