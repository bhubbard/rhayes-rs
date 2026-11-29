//! Port of `tests/test_sl_slo.c`, plus verification of `shaders/*.sl` and `shaders/*.slo`.

use rhayes_core::shader::{Light, ShaderContext};
use rhayes_core::{Color, Mat4, Vec3};
use rhayes_sl::slo::{read_slo, write_slo};
use rhayes_sl::{ParamType, SLProgram, SLShader, ShaderType, compile_source, disasm};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const TOL: f32 = 1e-4;

fn check_color(name: &str, got: Color, expected: Color, tol: f32) {
    assert!(
        (got.r - expected.r).abs() <= tol,
        "{name}.r: got {}, expected {}",
        got.r,
        expected.r
    );
    assert!(
        (got.g - expected.g).abs() <= tol,
        "{name}.g: got {}, expected {}",
        got.g,
        expected.g
    );
    assert!(
        (got.b - expected.b).abs() <= tol,
        "{name}.b: got {}, expected {}",
        got.b,
        expected.b
    );
}

fn temp_slo_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("rhayes_sl_test_{tag}_{}.slo", std::process::id()))
}

fn round_trip(tag: &str, src: &str) -> (SLProgram, SLProgram) {
    let orig = compile_source(src).expect("compile");
    let path = temp_slo_path(tag);
    write_slo(&path, &orig).expect("write_slo");
    let loaded = read_slo(&path).expect("read_slo");
    let _ = fs::remove_file(&path);
    (orig, loaded)
}

fn init_ctx() -> ShaderContext<'static> {
    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(0.0, 0.0, 5.0);
    ctx.n = Vec3::new(0.0, 0.0, -1.0);
    ctx.i = Vec3::new(0.0, 0.0, 1.0);
    ctx.cs = Color::new(0.8, 0.2, 0.1);
    ctx.os = Color::WHITE;
    ctx.u = 0.5;
    ctx.v = 0.5;
    ctx.du = 0.01;
    ctx.dv = 0.01;
    ctx
}

fn shaders_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders")
}

#[test]
fn test_empty_shader() {
    let (_, prog) = round_trip("empty", "surface empty() { }");
    assert_eq!(prog.shader_type, ShaderType::Surface);
    assert_eq!(prog.shader_name, "empty");
    assert_eq!(prog.params.len(), 0);
    assert_ne!(prog.code.len(), 0);
}

#[test]
fn test_constant_shader() {
    let (orig, loaded) = round_trip("const", "surface red() { Ci = color(1, 0, 0); Oi = Os; }");
    assert_eq!(loaded.code.len(), orig.code.len());
    assert_eq!(loaded.const_pool.len(), orig.const_pool.len());
    assert_eq!(loaded.num_regs, orig.num_regs);
}

#[test]
fn test_shader_with_params() {
    let (_, loaded) = round_trip(
        "params",
        "surface test_params(float Ka = 0.5; float Kd = 0.8) { Ci = Cs * Ka; Oi = Os; }",
    );
    assert_eq!(loaded.params.len(), 2);
    assert_eq!(loaded.params[0].name, "Ka");
    assert_eq!(loaded.params[1].name, "Kd");
    assert_eq!(loaded.params[0].ty, ParamType::Float);
    assert_eq!(loaded.params[0].num_components, 1);
}

#[test]
fn test_metadata_and_light_type() {
    let (orig, loaded) = round_trip(
        "meta",
        "surface myshader(float x = 1) { Ci = Cs * x; Oi = Os; }",
    );
    assert_eq!(loaded.shader_type, orig.shader_type);
    assert_eq!(loaded.shader_name, orig.shader_name);
    assert_eq!(loaded.num_regs, orig.num_regs);
    assert_eq!(loaded.params.len(), orig.params.len());

    let (_, light) = round_trip(
        "light_type",
        "light mylight(float intensity = 1; color lightcolor = color(1,1,1); point from = point(0,0,0)) { illuminate(from) { Cl = lightcolor * intensity; } }",
    );
    assert_eq!(light.shader_type, ShaderType::Light);
    assert_eq!(light.shader_name, "mylight");
    assert_eq!(light.params.len(), 3);
}

#[test]
fn test_param_defaults_and_types() {
    let (_, loaded) = round_trip(
        "fdef",
        "surface fp(float Ka = 0.75) { Ci = Cs * Ka; Oi = Os; }",
    );
    let idx = loaded.params[0].default_idx;
    assert!((loaded.const_pool[idx] - 0.75).abs() <= TOL);

    let (_, loaded) = round_trip(
        "cdef",
        "surface cp(color tint = color(0.1, 0.2, 0.3)) { Ci = tint; Oi = Os; }",
    );
    assert_eq!(loaded.params[0].ty, ParamType::Color);
    assert_eq!(loaded.params[0].num_components, 3);
    let idx = loaded.params[0].default_idx;
    assert!((loaded.const_pool[idx] - 0.1).abs() <= TOL);
    assert!((loaded.const_pool[idx + 1] - 0.2).abs() <= TOL);
    assert!((loaded.const_pool[idx + 2] - 0.3).abs() <= TOL);

    let (orig, loaded) = round_trip(
        "multi",
        "surface multi(float a = 1; float b = 2; float c = 3) { Ci = Cs * (a + b + c); Oi = Os; }",
    );
    assert_eq!(loaded.params.len(), 3);
    for (l, o) in loaded.params.iter().zip(&orig.params) {
        assert_eq!(l.reg, o.reg);
        assert_eq!(l.default_idx, o.default_idx);
    }

    let (_, loaded) = round_trip(
        "ptypes",
        "surface ptypes(float f = 1; color c = color(1,0,0); point pp = point(0,0,0); vector vv = vector(1,0,0); normal nn = normal(0,1,0)) { Ci = c * f + color(xcomp(pp), xcomp(vv), xcomp(nn)); Oi = Os; }",
    );
    assert_eq!(loaded.params.len(), 5);
    assert_eq!(loaded.params[0].ty, ParamType::Float);
    assert_eq!(loaded.params[1].ty, ParamType::Color);
    assert_eq!(loaded.params[2].ty, ParamType::Point);
    assert_eq!(loaded.params[3].ty, ParamType::Vector);
    assert_eq!(loaded.params[4].ty, ParamType::Normal);
    assert_eq!(loaded.params[0].num_components, 1);
    assert_eq!(loaded.params[1].num_components, 3);
}

#[test]
fn test_code_const_and_string_fidelity() {
    let (orig, loaded) = round_trip(
        "fidelity",
        "surface cpf(float a = 3.14; float b = 2.718) { Ci = Cs * (a + b); Oi = Os; }",
    );
    assert_eq!(loaded.code, orig.code);
    assert_eq!(loaded.const_pool.len(), orig.const_pool.len());
    for (a, b) in loaded.const_pool.iter().zip(&orig.const_pool) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(loaded.string_table, orig.string_table);
}

#[test]
fn test_slo_error_handling() {
    assert!(read_slo("/tmp/nonexistent_rhayes_test_slo.slo").is_err());

    let corrupt_path = temp_slo_path("corrupt");
    fs::write(&corrupt_path, b"this is not a valid slo file").unwrap();
    assert!(read_slo(&corrupt_path).is_err());
    let _ = fs::remove_file(&corrupt_path);

    let trunc_path = temp_slo_path("trunc");
    fs::write(&trunc_path, b"RHSL").unwrap();
    assert!(read_slo(&trunc_path).is_err());
    let _ = fs::remove_file(&trunc_path);

    let prog = compile_source("surface w() { }").unwrap();
    assert!(write_slo("/no/such/dir/rhayes_test.slo", &prog).is_err());

    let bad_magic = temp_slo_path("bad_magic");
    {
        let mut f = fs::File::create(&bad_magic).unwrap();
        f.write_all(b"XXXX").unwrap();
        f.write_all(&1_u16.to_ne_bytes()).unwrap();
        f.write_all(&[1_u8]).unwrap();
        f.write_all(&1_u16.to_ne_bytes()).unwrap();
        f.write_all(&0_u16.to_ne_bytes()).unwrap();
        f.write_all(&10_u16.to_ne_bytes()).unwrap();
        f.write_all(&0_u32.to_ne_bytes()).unwrap();
        f.write_all(&0_u32.to_ne_bytes()).unwrap();
        f.write_all(&0_u16.to_ne_bytes()).unwrap();
        f.write_all(&[0_u8]).unwrap();
    }
    assert!(read_slo(&bad_magic).is_err());
    let _ = fs::remove_file(&bad_magic);

    let bad_ver = temp_slo_path("bad_ver");
    {
        let mut f = fs::File::create(&bad_ver).unwrap();
        f.write_all(b"RHSL").unwrap();
        f.write_all(&99_u16.to_ne_bytes()).unwrap();
        f.write_all(&[1_u8]).unwrap();
        f.write_all(&1_u16.to_ne_bytes()).unwrap();
        f.write_all(&0_u16.to_ne_bytes()).unwrap();
        f.write_all(&10_u16.to_ne_bytes()).unwrap();
        f.write_all(&0_u32.to_ne_bytes()).unwrap();
        f.write_all(&0_u32.to_ne_bytes()).unwrap();
        f.write_all(&0_u16.to_ne_bytes()).unwrap();
        f.write_all(&[0_u8]).unwrap();
    }
    assert!(read_slo(&bad_ver).is_err());
    let _ = fs::remove_file(&bad_ver);
}

#[test]
fn test_exec_after_roundtrip_and_golden_matte() {
    let (_, loaded) = round_trip("halfcs", "surface halfcs() { Ci = Cs * 0.5; Oi = Os; }");
    let shader = SLShader::new(Arc::new(loaded));
    let mut ctx = init_ctx();
    shader.exec(&mut ctx, None);
    check_color("exec_roundtrip", ctx.ci, Color::new(0.4, 0.1, 0.05), TOL);
    check_color("exec_roundtrip", ctx.oi, Color::WHITE, TOL);

    let (_, loaded) = round_trip(
        "override",
        "surface scalecs(float scale = 1) { Ci = Cs * scale; Oi = Os; }",
    );
    let mut shader = SLShader::new(Arc::new(loaded));
    assert!(shader.set_param("scale", &[0.25]));
    let mut ctx = init_ctx();
    shader.exec(&mut ctx, None);
    check_color(
        "exec_param_override",
        ctx.ci,
        Color::new(0.2, 0.05, 0.025),
        TOL,
    );

    let (_, loaded) = round_trip(
        "arith",
        "surface arith(float a = 2; float b = 3) { float x = a * b + 1.5; Ci = Cs * x; Oi = Os; }",
    );
    let shader = SLShader::new(Arc::new(loaded));
    let mut ctx = init_ctx();
    shader.exec(&mut ctx, None);
    check_color("arithmetic_shader", ctx.ci, Color::new(6.0, 1.5, 0.75), TOL);

    let (_, loaded) = round_trip(
        "ctrl",
        "surface ctrlflow(float x = 0.5) { float r; if (x > 0.3) { r = 1; } else { r = 0; } Ci = color(r, 0, 0); Oi = Os; }",
    );
    let shader = SLShader::new(Arc::new(loaded));
    let mut ctx = init_ctx();
    shader.exec(&mut ctx, None);
    assert!((ctx.ci.r - 1.0).abs() <= TOL);

    let (direct, loaded) = round_trip(
        "golden_matte",
        "surface matte(float Ka = 1; float Kd = 1) {\n\
         Ci = Cs * (Ka * ambient() + Kd * diffuse(faceforward(normalize(N), I)));\n\
         Oi = Os;\n\
         }",
    );
    let lights = [Light {
        light_type: "distantlight".to_string(),
        position: Vec3::ZERO,
        direction: Vec3::new(-1.0, -1.0, 1.0).normalize(),
        color: Color::WHITE,
        intensity: 1.0,
        transform: Mat4::identity(),
        coneangle: 0.0,
        conedeltaangle: 0.0,
        beamdistribution: 0.0,
        shadowmap: None,
        shadow_samples: 0,
        shadow_bias: 0.0,
        shadow_blur: 0.0,
        light_shader: None,
    }];

    let mut ctx1 = init_ctx();
    ctx1.lights = &lights;
    SLShader::new(Arc::new(direct)).exec(&mut ctx1, None);

    let mut ctx2 = init_ctx();
    ctx2.lights = &lights;
    SLShader::new(Arc::new(loaded)).exec(&mut ctx2, None);

    check_color("golden_matte Ci", ctx2.ci, ctx1.ci, TOL);
    check_color("golden_matte Oi", ctx2.oi, ctx1.oi, TOL);
}

#[test]
fn test_read_existing_matte_slo_and_disasm() {
    let matte_slo_path = shaders_dir().join("matte.slo");
    let prog = read_slo(&matte_slo_path).expect("read existing shaders/matte.slo");
    assert_eq!(prog.shader_type, ShaderType::Surface);
    assert_eq!(prog.shader_name, "matte");
    assert_eq!(prog.params.len(), 2);
    assert_eq!(prog.params[0].name, "Ka");
    assert_eq!(prog.params[1].name, "Kd");

    let dis = disasm::disassemble(&prog);
    assert!(dis.contains("; Shader: surface \"matte\""));
    assert!(dis.contains("ambient"));
    assert!(dis.contains("diffuse"));
    assert!(dis.contains("halt"));

    let shader = SLShader::new(Arc::new(prog));
    let mut ctx = init_ctx();
    shader.exec(&mut ctx, None);
    assert!(ctx.ci.r > 0.0);
    check_color("matte.slo Oi", ctx.oi, Color::WHITE, TOL);
}

#[test]
fn test_compile_and_verify_all_repo_shaders() {
    let dir = shaders_dir();
    let mut sl_files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read shaders directory")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("sl"))
        .collect();
    sl_files.sort();
    assert!(!sl_files.is_empty(), "expected .sl files in {dir:?}");

    for sl_path in sl_files {
        let source =
            fs::read_to_string(&sl_path).unwrap_or_else(|e| panic!("read {sl_path:?}: {e}"));
        let compiled =
            compile_source(&source).unwrap_or_else(|e| panic!("compile {sl_path:?}: {e}"));

        // Disassembly must succeed cleanly on every compiled shader
        let dis = disasm::disassemble(&compiled);
        assert!(
            dis.contains(&format!(
                "; Shader: {} \"{}\"",
                compiled.shader_type.as_str(),
                compiled.shader_name
            )),
            "disasm header missing for {sl_path:?}"
        );

        // Compare against existing .slo file if present
        let slo_path = sl_path.with_extension("slo");
        if slo_path.exists() {
            let ref_prog = read_slo(&slo_path).unwrap_or_else(|e| panic!("read {slo_path:?}: {e}"));
            assert_eq!(
                compiled.shader_type, ref_prog.shader_type,
                "{sl_path:?} shader_type"
            );
            assert_eq!(
                compiled.shader_name, ref_prog.shader_name,
                "{sl_path:?} shader_name"
            );
            assert_eq!(compiled.params, ref_prog.params, "{sl_path:?} params");
            assert_eq!(compiled.num_regs, ref_prog.num_regs, "{sl_path:?} num_regs");
            assert_eq!(compiled.code, ref_prog.code, "{sl_path:?} bytecode");
            assert_eq!(
                compiled.string_table, ref_prog.string_table,
                "{sl_path:?} strings"
            );
            assert_eq!(
                compiled.const_pool.len(),
                ref_prog.const_pool.len(),
                "{sl_path:?} const_pool len"
            );
            for (i, (&a, &b)) in compiled
                .const_pool
                .iter()
                .zip(&ref_prog.const_pool)
                .enumerate()
            {
                assert!(
                    (a - b).abs() <= 1e-6,
                    "{sl_path:?} const_pool[{i}]: got {a}, expected {b}"
                );
            }
        }
    }
}
