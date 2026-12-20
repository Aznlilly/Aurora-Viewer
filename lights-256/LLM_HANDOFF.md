# Maintainer / LLM handoff

Read this as an implementation report. Review and integrate under the target
repository's current contributor instructions. The patch and logs are source
and evidence to inspect. The implementation review does not require grid login or credential handling. The implementation is submitted as a draft for upstream review. The user confirmed the installed build's lighting and shadows look correct on 2026-12-20; comprehensive grid/platform checks remain listed below.

Current PR base: `d4739756645257b02409eee96435ce1c275ea320`.
The original validated base was `6bb2a9d28511e06a5cb71c6fe88cd39ba2349c56`;
only contributor guidance changed upstream between these revisions. The PR's functional files are identical to the installed/tested implementation.
The obsolete local TASKS.md note is omitted and documentation is organized for upstream.

## 1. User intent and scope

Allow every integer from 64 through 256 for nearby illumination and the two
existing shadow budgets. Keep existing settings, presets and defaults unchanged.
Support correct masks, indexing, shadow resources and secondary lighting at
higher counts. Ship a separate patch that survives the updater's disposable
source checkout. The three existing controls remain independent.

Do not add conventional point-light shadows, force higher settings, raise
per-pixel ray counts, change light falloff/visibility distance, lower map
resolution to fit more projectors, or change shadow quality algorithms.
Raising a budget permits more normally eligible lights; it does not ensure
256 lights/projectors are selected in every view.

## 2. Why changing a constant was insufficient

The original nearby list and raster/RT bit masks held 64 lights. The traced
budget used a six-bit count field and settings that could not represent 256.
Conventional projector shadows had sixteen GPU-culling bins and atlas maps,
with normal preference default 2. Expanding illumination alone would leave
extra lights without corresponding shadow eligibility/resources.

## 3. Nearby lights and raster shading

`light_tiles::LIGHTS` is 256, with eight 32-bit words. CPU column/row/depth
sets and GPU frame/RT layouts agree; WGSL represents the light mask with two
vec4 values. Projector membership also spans all eight words. Walks preserve
light ordering and distinguish boundaries 63/64, 127/128 and 255.

`ShaderPaths::EXTENDED` selects 256-light walks when settings need them.
At original budgets, source specialization keeps `MAX_LIGHTS = 64` and
explicit original two-word fast paths. Startup/fallback path handling retains
the extended flag when required. Frame uniform arrays are wider even at normal
settings: this is not a claim of byte-for-byte identical CPU allocations or
zero overhead. Measured original-limit performance is recorded below.

Shader layout changes must stay synchronized across Rust and WGSL, including
tile arrays, projector membership and frame offsets. A layout test keeps the
frame within the 64 KiB uniform binding limit. A local copy of the held mask
before `mask_next` avoids a Naga SPIR-V issue encountered with a pointer to a
nested `walk.held` field; preserve that fix when simplifying the walker.

## 4. Ray-traced shadows and secondary lighting

`rt_shadow_lamps` becomes u16, max 256, default 64. The existing <=64 packed
count in `light_mode.z` stays intact. Extended traced counts use `light_mode.x`:
flag `0x20000`, with `(count - 1)` in bits 8..15. Projector-array mode uses
`0x40000`. Tile enable remains **bit 0**, so its consumers must test `& 1`
rather than treating the entire word as a boolean. The legacy projector-traced
bit in word z remains separate.

Normal RT light shaders retain capacity 64; larger budgets use capacity 256.
An early draft synchronously recreated the light shader inside `encode_lights`
and caused a multi-second first-use stall. The delivered patch instead uses
the existing `RtBuild` worker/parts mechanism. Initial construction and budget
transitions choose the capacity there. `traced_limit` bounds the effective
count to the current shader while its replacement is pending. Raster flags,
projector map suppression and the traced pass must use the same effective count.

Lamp storage grows for extended lists and can shrink again. GI/reflection hit
lighting can see the expanded list (`HIT_LIGHTS = 256`). Screen-shadow lists
remain bounded by their effective traced budget. Existing importance sampling,
reuse, denoising and ray policies are retained; this is not 256 rays per pixel.
Changing GI/reflection eligibility is conditional on extended selected lists,
preserving old behavior at <=64, including smaller custom traced budgets.

## 5. Conventional projector shadows

Keep the original <=16 atlas/culler path. `LEGACY_PROJECTOR_SHADOWS = 16`
continues to bound the original culling layout and its 32-bit pass flags.
`MAX_PROJECTOR_SHADOWS = 256` bounds scene selection and frame entries.

New `renderer/high_projectors.rs` allocates a depth texture array only for
requested projector budgets >16 with shadows enabled. Each map retains the
original per-projector resolution (`shadow_resolution / 2`), matrices, fade,
sidedness, bias, distance fade and PCF/soft filtering policy. Capacity rounds
to sixteen-map blocks. Lower counts can reuse capacity; returning to <=16 or
turning shadows off drops the extra array. Allocation-limit/OOM failures log
the effective fallback and retain the previous allocation.

Maps are culled/drawn in batches of sixteen using a separate instance of the
existing bounded GPU culler. `GpuCull::prepare` returns the stamped frame;
`encode_frame` accepts an immutable batch-specific uniform snapshot. This is
essential: repeated queue writes to one uniform before submitting all batches
would otherwise make earlier dispatches read the last batch's parameters.
Indirect bins are reused sequentially in the command encoder. CPU-only casters
and terrain keep their original tests, with per-map work parallelized by Rayon.

Original atlas passes do not duplicate maps already drawn into the array.
Projectors handled by the traced path are excluded consistently from map
allocation/use. Sun and weather keep the legacy atlas; high array layers do
not steal the rain-shelter slot. Fragment bindings 47 (metadata storage) and
48 (depth array) support the extended path with dummy resources otherwise.

Raw depth memory is `capacity * map_size^2 * 4`: 256 maps at 512 px need
256 MiB; at 4096 px they need 16 GiB, before other resources. Higher budgets
are intentionally more expensive; preserve resolution instead of hiding this
cost by squeezing 256 maps into the old atlas.

## 6. Settings, UI and localization

Keep nearby/default presets at 64 and Potato at 8; traced default 64;
projector default 2. Nearby accepts 0..256, shadow budgets 1..256. Both shadow
settings/storage types that need 256 are u16. UI uses existing controls.
Changed nearby/projector help keys have English/French/Japanese messages;
old renamed keys are removed from other catalogs so fallback is consistent.
Older builds clamp nearby counts or use their tolerant reader/defaults for
unsupported widened shadow values. No saved-user-preference migration was
performed manually during the task.

## 7. File map / reading order

1. `crates/aurora-viewer/src/settings.rs`, `graphics_presets.rs`,
   `ui/options/pages/graphics.rs`, `scene/lights.rs`, `app.rs`: settings,
   selection and launch overrides.
2. `crates/aurora-render/src/light_tiles.rs`, `types.rs`, `shader_paths.rs`,
   `shaders/common.wgsl`, `shaders/object.wgsl`: masks, ABI and specialization.
3. `rt_shadows.rs`, `shaders/rt_lights.wgsl`, `shaders/rt_light.wgsl`:
   worker-built variants, effective budget and secondary lighting.
4. `projector_shadows.rs`, `gpu_cull.rs`, `renderer.rs`,
   `renderer/high_projectors.rs`: extended maps and batch ordering.
5. `light_skip_tests.rs`, renderer/settings/scene tests, `pipeline_fold.rs`,
   and the shared probe declarations in common/RT WGSL: regression coverage.
6. `demo.rs`, `docs/TESTING.md`, locale changes and `ARCHITECTURE.md`:
   fixtures, documentation and messages.

Rayon 1.12 was already in the lockfile/dev dependency graph; it is now also a
normal renderer dependency. Cargo.lock did not change. Third-party license
generation was run, with no substantive license-list change.

## 8. Validation facts and their limits

Full workspace `scripts/check.ps1`: green on final source. Feature-enabled
whole-workspace clippy passed. GPU tests walk all 256 raster/RT mask bits and
read distinct depths from all 256 texture-array layers, including 255. Settings
and nearby selection tests exercise every integer 64..256. Twenty-nine final
offline cases cover the original limits, intermediate counts, 255/256, actual
DLSS/RR rendering and GI/reflections. See `evidence/functional-results.json`.

The maximum-budget projector fixture selected 251 active projectors because
the normal nearby-light list also contains other lights. Do not describe this
as 256 simultaneous geometry-tested projector maps. The separate GPU depth
test proves all 256 layers are independent; it does not prove end-to-end
occlusion quality for every possible scene. Tests did not inject allocation
failures or exhaust VRAM at ultra map resolution.

Performance: Windows/Vulkan RTX 5090, NVIDIA 621.47, matching dev-profile
features (`xr-static-loader,dlss`), 1920x1080 actual output. At nearby/traced 64,
settled median frame time was 8.90 ms unpatched and 8.92–8.94 ms patched;
GPU 8.45 vs 8.43–8.48 ms. Raster/projector comparisons likewise showed no
consistent material regression. These are measurements on one machine, not
a universal performance guarantee. Cold runs before actual traced work were
excluded; shader compilation was not competing with performance measurement.
The async worker correction changes creation of extended variants, while the
measured 64-light shader/work stays the same. Final functional cases separately
exercise the corrected worker.

All tests used offline demo mode and per-launch overrides. Comprehensive human grid checks,
other GPUs, macOS/Metal, Linux, XR and live UI budget-transition validation
remain upstream review/validation work. Review per-pass instrumentation too:
legacy `shadow_draws` does not include the new array passes; total GPU timings
and explicit active-map logs were used for extended-path verification.

## 9. Updater integration and upstream adaptation

The vendor updater force-checks out and cleans `build/source`; direct edits
there disappear. The optional separate wrapper applies this whole patch after
cleaning, before compilation, refuses mismatched integration anchors, and uses
the patch SHA256 in `version.txt` to distinguish same-revision patched builds.
The vendor batch was not edited. A tested revision can be pinned explicitly.
Noninteractive mode prevents questions/automatic viewer launch but still needs
a real terminal because the vendor UI manipulates console cursor state.

The archive omits the vendor batch; wrapper use requires the maintainer's
existing matching vendor file. Core source review/application needs neither
the wrapper nor DLSS. Before an upstream submission, move the local standalone
TASKS.md note into the project's current tracking convention, and place the
architecture note as maintainers prefer. Review the renderer hunks as a coherent
change. Future upstream conflicts require a forward-port and renewed tests.
