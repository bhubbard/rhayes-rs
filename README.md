# rhayes-rs

Pure-Rust port of [`brainwagon/rhayes`](https://github.com/brainwagon/rhayes) — a REYES-style software renderer, RenderMan Interface (`Ri*`) implementation, RIB parser/writer, and RenderMan Shading Language (RSL) compiler and bytecode VM.

All workspace crates enforce `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, and `clippy::pedantic`.

## Workspace Crates

| Crate | Description |
|---|---|
| `rhayes-core` | Math (`Vec2`/`Vec3`/`Vec4`/`Mat4`/`Bounds3`), Perlin/cell noise, multi-format image I/O (PNG/JPEG/BMP/TGA/PPM/HDR/EXR/PFM), mipmapped textures, `.shd` v2 shadow maps + PCF, primvars, 10 parametric REYES primitives + Utah teapot, rasterizer, and built-in shaders |
| `rhayes-sl` | RSL compiler (`lex -> parse -> sema -> codegen`), binary `.slo` v1 codec (byte-compatible with C `rhayes`), disassembler, and register VM |
| `rhayes-rib` | Streaming RIB parser (all 55 directives + `ReadArchive`), `DeclTable`, typed `Param`/`ParamValue`, `RiCallbacks` trait, and indented `RibWriter` |
| `rhayes-ri` | Owned `RiContext` implementing `RiCallbacks`, attribute/transform/motion stacks, adaptive REYES splitting/dicing, displacement pre-pass, backface & Hi-Z occlusion culling, A-buffer transparency compositing, hold-out mattes, motion blur, supersampling + pixel filtering, and shadow map output |
| `rhayes-cli` | Five CLI binaries: `render`, `shader`, `sldis`, `catrib`, `scene2rib` |

## Building & Testing

```bash
cargo build --release
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

## CLI Usage

```bash
# Render a RIB scene
cargo run --release --bin render -- -v tests/rib/primitives/sphere.rib

# Compile an RSL shader (.sl -> .slo)
cargo run --release --bin shader -- shaders/matte.sl

# Disassemble a compiled .slo shader
cargo run --release --bin sldis -- shaders/matte.slo

# Parse and reformat a RIB file
cargo run --release --bin catrib -- test.rib

# Generate the demo teapot + checkerboard scene
cargo run --release --bin scene2rib -- scene.rib
```

See [PORTING.md](PORTING.md) for the full API mapping, test mapping, and compatibility notes.
