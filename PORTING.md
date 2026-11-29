# Porting Notes: `brainwagon/rhayes` (C99 -> Rust)

This repository is a complete, idiomatic Pure-Rust port of [`brainwagon/rhayes`](https://github.com/brainwagon/rhayes), a REYES-style software renderer, RenderMan Interface (`Ri*`) implementation, RIB parser/writer, and RenderMan Shading Language (RSL) compiler and bytecode VM.

All five workspace crates enforce `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, and `clippy::pedantic`.

---

## Architecture & API Mapping

### Workspace Layout

| Original C Library / Binary | Rust Crate / Target | Responsibility |
|---|---|---|
| `librh.a` (`rh_math`, `rh_noise`, `rh_image`, `rh_pfm`, `rh_exr`, `rh_texture`, `rh_shadow`, `rh_geometry`, `rh_raster`, `rh_shader`, `teapot_data.h`) | `crates/rhayes-core` | Math, Perlin/cell noise, multi-format image I/O, PFM, mipmapped textures, `.shd` v2 shadow maps + PCF, primvars, 10 parametric primitives + Utah teapot, rasterizer, built-in shaders |
| `libsl.a` (`rh_sl_lex`, `rh_sl_parse`, `rh_sl_sema`, `rh_sl_codegen`, `rh_sl_slo`, `rh_sl_vm`) + `rh_sldis.c` | `crates/rhayes-sl` | RSL lexer, recursive-descent parser, AST, semantic analyzer, bytecode codegen, `.slo` v1 binary codec, disassembler, register VM |
| `libribparse.a` + `librib.a` (`rib_parse`, `rib_output`, `ri_callbacks.h`) | `crates/rhayes-rib` | Typed `Param`/`ParamValue`, `DeclTable`, `RiCallbacks` trait (57 methods), streaming `RibParser` (55 directives + `ReadArchive`), indented `RibWriter` |
| `libri.a` (`ri_context`, `ri_declare`, `ri_options`, `ri_state`, `ri_light`, `ri_primitive`, `ri_render`) | `crates/rhayes-ri` | Owned `RiContext` implementing `RiCallbacks`, attribute/transform stacks, motion blur, adaptive REYES splitting/dicing, Hi-Z culling, A-buffer, hold-out mattes, shadow map output |
| `bin/render`, `bin/shader`, `bin/sldis`, `bin/catrib`, `bin/scene2rib` | `crates/rhayes-cli` | All 5 CLI binaries (`render`, `shader`, `sldis`, `catrib`, `scene2rib`) |

### Key Type & Function Mapping

| Original C | Rust Equivalent |
|---|---|
| `RhVec2`, `RhVec3`, `RhVec4`, `RhMat4`, `RhBounds3` | `rhayes_core::{Vec2, Vec3, Vec4, Mat4, Bounds3}` |
| `RhColor`, `RhImage`, `rh_image_save*` | `rhayes_core::{Color, Image}` |
| `RhTexture`, `rh_texture_load`, `rh_texture_sample*` | `rhayes_core::{Texture, TextureFormat}` |
| `RhShadowMap`, `rh_shadowmap_read/write`, `rh_shadow_pcf_lookup` | `rhayes_core::ShadowMap` |
| `RhPrimitive`, `RhMicroGrid`, `rh_prim_split`, `rh_prim_dice` | `rhayes_core::{Primitive, PrimitiveKind, MicroGrid}` |
| `RhPrimVar`, `RiStorageClass`, `RiVarType` | `rhayes_core::{PrimVar, PrimVarData, StorageClass, VarType}` |
| `RhShaderContext`, `RhTransformContext`, `RhLight` / `RhLight_ShaderView` | `rhayes_core::shader::{ShaderContext, TransformContext, Light, LightShaderCallback}` |
| `rh_sl_parse` + `rh_sl_sema_analyze` + `rh_sl_codegen` | `rhayes_sl::compile_source(&str) -> Result<SLProgram, CompileError>` |
| `rh_sl_slo_read` / `rh_sl_slo_write` | `rhayes_sl::slo::{read_slo, write_slo}` |
| `RhSLProgram`, `RhSLShader`, `rh_sl_vm_shader_exec` | `rhayes_sl::{SLProgram, SLShader, VmCallbacks}` |
| `RiCallbacks`, `RibParser`, `rib_output_*` | `rhayes_rib::{RiCallbacks, RibParser, RibWriter, catrib}` |
| Global `g_ctx` + `RiBegin`/`RiEnd`/`Ri*` + `RtToken*`/`RtPointer*` | Owned `rhayes_ri::RiContext` + `&[rhayes_rib::Param]` |

---

## Test Mapping

| Original C Test Suite | Rust Test Suite | Count |
|---|---|---|
| `tests/test_sl_lex.c` | `crates/rhayes-sl/tests/test_sl_lex.rs` | 7 |
| `tests/test_sl_parse.c` | `crates/rhayes-sl/tests/test_sl_parse.rs` | 12 |
| `tests/test_sl_sema.c` | `crates/rhayes-sl/tests/test_sl_sema.rs` | 12 |
| `tests/test_sl_codegen.c` | `crates/rhayes-sl/tests/test_sl_codegen.rs` | 9 |
| `tests/test_sl_slo.c` + all `shaders/*.sl` vs `shaders/*.slo` | `crates/rhayes-sl/tests/test_sl_slo.rs` | 10 |
| `tests/test_sl_vm.c` | `crates/rhayes-sl/tests/test_sl_vm.rs` | 8 |
| `tests/test_sl_transform.c` (tests 1–8, 10) | `crates/rhayes-sl/tests/test_sl_transform.rs` | 9 |
| `tests/test_sl_transform.c` (test 9: `RiCoordinateSystem`) | `crates/rhayes-ri/tests/integration_tests.rs` | 1 |
| `tests/rib/**/*.rib` (all 54 RIB scenes + `catrib` roundtrips) | `crates/rhayes-rib/tests/rib_integration.rs` + unit tests | 12 |
| End-to-end REYES renders (sphere, matte, plastic, motion blur, two-pass shadow map, displacement, marble, textures, holdout matte, fog, depthcue, teapot, retained objects, stats) | `crates/rhayes-ri/tests/integration_tests.rs` | 12 |
| Core math & Perlin/cell noise characterization tests | `crates/rhayes-core/src/{math,noise}.rs` | 3 |
| **Total** | | **95** |

---

## Deliberate Differences

1. **No global mutable state or varargs UB**: C's global `g_ctx` and `va_list` (`RiSphere(..., float tmax, ...)` which triggers `-Wvarargs` UB under Clang) are replaced by an owned `RiContext` struct and typed `&[Param]` slices.
2. **Unified `Light` type**: C duplicated `RhLight` and `RhLight_ShaderView` across `ri_internal.h` and `rh_shader.c` and relied on identical struct layouts. Rust defines a single `rhayes_core::shader::Light` shared by `rhayes-core`, `rhayes-sl`, and `rhayes-ri`, with `Arc<dyn LightShaderCallback>` implemented by `SLShader`.
3. **Pure-Rust image codecs**: `stb_image.h`, `stb_image_write.h`, and `rh_exr.c` are replaced by the pure-Rust `image` crate (supporting PNG, JPEG, BMP, TGA, HDR, and OpenEXR), while `rh_pfm.c` is ported directly in `rhayes_core::pfm` and PPM P3 output is ported directly in `rhayes_core::image`.
4. **Thread-safe shader instances**: `SLShader` uses internal `Mutex` caches for lazily loaded textures and shadow maps so shader instances are `Send + Sync` and executable via `&self`.
5. **Growable collections**: Fixed C limits such as `MAX_LIGHTS`, `MAX_DECLARATIONS`, `MAX_IMPL_ATTRIBUTES`, `MAX_NAMED_COORD_SYS`, and 64/256-byte name buffers are replaced with `Vec` and `String`.

---

## Preserved Quirks & Binary Compatibility

- **`.slo` v1 binary compatibility**: Exact `RHSL` magic, version `1`, opcodes `0x01..0xFF`, fixed registers `R_P=0..R_PARAMS_START=51`, and section layout. Every shader in `shaders/*.sl` compiles to byte-identical bytecode matching the C `shader` compiler.
- **`.shd` v2 shadow map binary compatibility**: Exact `RSHD` magic (`0x44485352`), version `2`, header layout, row-major NDC/camera matrices, and camera-space `z` depth buffer.
- **Left-handed RenderMan coordinate system**: `+X` right, `+Y` up, `+Z` into screen, default `Orientation "lh"`.
- **Gamma 2.2 encoding & premultiplied alpha**: Preserved `pow(v, 1/2.2) * 255` output conversion, Rec. 709 luminance alpha (`0.2126*r + 0.7152*g + 0.0722*b`), unpremultiplication for RGBA output, and compositing over black for RGB output.
- **Mat4 singular inverse**: `Mat4::inverse()` returns `Mat4::identity()` on singular matrices, matching `rh_mat4_inverse`.
- **Shadow map FOV widening**: `RiProjection("perspective", ...)` widens FOV by 10% when `display_mode == DisplayMode::Z`, matching `ri_options.c`.

---

## Verification

All commands executed cleanly in `/Users/bhubbard/PROJECTS/rhayes`:

- `cargo fmt --all` — clean
- `cargo clippy --workspace --all-targets -- -D warnings` — 0 warnings, 0 errors
- `cargo test --workspace` — 95 passed, 0 failed
- `cargo doc --workspace --no-deps` — 0 warnings
- `cargo build --release` — all 5 binaries built (`render`, `shader`, `sldis`, `catrib`, `scene2rib`)
- Differential checks against the original C binaries:
  - `shader shaders/matte.sl` produces byte-identical `.slo` output (`cmp -s` passed)
  - `catrib test.rib` and `scene2rib` match C output
  - `render -v tests/rib/primitives/sphere.rib` renders cleanly with statistics output
