//! Port of `tests/test_sl_codegen.c`.

use rhayes_core::shader::{Light, MatteParams, ShaderContext, shader_surface_matte};
use rhayes_core::texture::MipLevel;
use rhayes_core::{Color, Mat4, Texture, Vec3};
use rhayes_sl::opcodes::{Opcode, decode_flags, decode_op};
use rhayes_sl::{SLProgram, SLShader, ShaderType, VmCallbacks, compile_source};
use std::sync::Arc;

const TOL: f32 = 1e-4;

fn check_float(name: &str, got: f32, expected: f32, tol: f32) {
    assert!(
        (got - expected).abs() <= tol,
        "{name}: got {got}, expected {expected}"
    );
}

fn check_color(name: &str, got: Color, expected: Color, tol: f32) {
    check_float(&format!("{name}.r"), got.r, expected.r, tol);
    check_float(&format!("{name}.g"), got.g, expected.g, tol);
    check_float(&format!("{name}.b"), got.b, expected.b, tol);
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

fn make_light(light_type: &str) -> Light {
    Light {
        light_type: light_type.to_string(),
        position: Vec3::ZERO,
        direction: Vec3::new(0.0, 0.0, -1.0),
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
    }
}

fn run_shader(src: &str, ctx: &mut ShaderContext<'_>) {
    let prog = Arc::new(compile_source(src).expect("compile shader"));
    let shader = SLShader::new(prog);
    shader.exec(ctx, None);
}

fn make_synthetic_texture(r: f32, g: f32, b: f32) -> Arc<Texture> {
    Arc::new(Texture {
        base_width: 1,
        base_height: 1,
        channels: 3,
        is_hdr: false,
        levels: vec![MipLevel {
            width: 1,
            height: 1,
            data: vec![r, g, b],
        }],
    })
}

fn find_texture_flags(prog: &SLProgram) -> Option<u8> {
    for &word in &prog.code {
        if decode_op(word) == Opcode::Texture as u8 {
            return Some(decode_flags(word));
        }
    }
    None
}

#[test]
fn test_basics_and_metadata() {
    let mut ctx = init_ctx();
    run_shader("surface empty() { }", &mut ctx);
    check_color("empty Ci", ctx.ci, Color::BLACK, TOL);
    check_color("empty Oi", ctx.oi, Color::WHITE, TOL);

    let mut ctx = init_ctx();
    run_shader("surface red() { Ci = color(1, 0, 0); Oi = Os; }", &mut ctx);
    check_color("red Ci", ctx.ci, Color::new(1.0, 0.0, 0.0), TOL);
    check_color("red Oi", ctx.oi, Color::WHITE, TOL);

    let mut ctx = init_ctx();
    run_shader("surface flit() { Ci = color(0.5, 0.5, 0.5); }", &mut ctx);
    check_color("flit Ci", ctx.ci, Color::new(0.5, 0.5, 0.5), TOL);

    let mut ctx = init_ctx();
    run_shader("surface pass() { Ci = Cs; Oi = Os; }", &mut ctx);
    check_color("pass Ci", ctx.ci, ctx.cs, TOL);

    let prog = compile_source(
        "surface myshader(float Ka = 0.5; color albedo = color(1, 0.5, 0)) { Ci = albedo; }",
    )
    .unwrap();
    assert_eq!(prog.shader_type, ShaderType::Surface);
    assert_eq!(prog.shader_name, "myshader");
    assert_eq!(prog.params.len(), 2);
    assert_eq!(prog.params[0].name, "Ka");
    assert_eq!(prog.params[1].name, "albedo");
}

#[test]
fn test_arithmetic_ops() {
    let mut ctx = init_ctx();
    run_shader(
        "surface arith() { float a = 3.0; float b = 2.0; float c = (a + b) * 0.5; Ci = color(c, a - b, a / b); }",
        &mut ctx,
    );
    check_color("float_arith", ctx.ci, Color::new(2.5, 1.0, 1.5), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface tuparith() { color a = color(1, 2, 3); color b = color(0.5, 0.5, 0.5); Ci = a * b; }",
        &mut ctx,
    );
    check_color("tuple_arith", ctx.ci, Color::new(0.5, 1.0, 1.5), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface tadd() { color a = color(0.1, 0.2, 0.3); color b = color(0.4, 0.5, 0.6); Ci = a + b; }",
        &mut ctx,
    );
    check_color("tuple_add", ctx.ci, Color::new(0.5, 0.7, 0.9), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface tsub() { color a = color(1, 2, 3); color b = color(0.5, 0.5, 0.5); Ci = a - b; }",
        &mut ctx,
    );
    check_color("tuple_sub", ctx.ci, Color::new(0.5, 1.5, 2.5), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface tdiv() { color a = color(1, 2, 3); Ci = a / 2; }",
        &mut ctx,
    );
    check_color("tuple_div", ctx.ci, Color::new(0.5, 1.0, 1.5), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface stmul() { color a = color(1, 2, 3); Ci = a * 0.5; }",
        &mut ctx,
    );
    check_color("scalar_tuple_mul", ctx.ci, Color::new(0.5, 1.0, 1.5), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface ftmul() { color a = color(1, 2, 3); Ci = 0.5 * a; }",
        &mut ctx,
    );
    check_color("float_times_tuple", ctx.ci, Color::new(0.5, 1.0, 1.5), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface cmpd() { float x = 1.0; x += 2.0; x *= 3.0; Ci = color(x, x, x); }",
        &mut ctx,
    );
    check_float("compound_assign", ctx.ci.r, 9.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface cmpdt() { color c = color(1, 2, 3); c += color(0.1, 0.2, 0.3); Ci = c; }",
        &mut ctx,
    );
    check_color(
        "compound_assign_tuple",
        ctx.ci,
        Color::new(1.1, 2.2, 3.3),
        TOL,
    );

    let mut ctx = init_ctx();
    run_shader(
        "surface neg() { color c = -color(1, 2, 3); Ci = c; }",
        &mut ctx,
    );
    check_color("negation", ctx.ci, Color::new(-1.0, -2.0, -3.0), TOL);
}

#[test]
fn test_math_builtins() {
    let mut ctx = init_ctx();
    run_shader(
        "surface mathb() { float a = sqrt(4.0); float b = abs(-3.0); float c = floor(2.7); Ci = color(a, b, c); }",
        &mut ctx,
    );
    check_color("math_builtins", ctx.ci, Color::new(2.0, 3.0, 2.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface mmp() { float a = min(3, 5); float b = max(3, 5); float c = pow(2, 3); Ci = color(a, b, c); }",
        &mut ctx,
    );
    check_color("minmaxpow", ctx.ci, Color::new(3.0, 5.0, 8.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface trigtest() { float a = sin(0); float b = cos(0); float c = exp(0); Ci = color(a, b, c); }",
        &mut ctx,
    );
    check_color("trig", ctx.ci, Color::new(0.0, 1.0, 1.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface signtest() { float a = sign(5); float b = sign(-3); float c = sign(0); Ci = color(a, b, c); }",
        &mut ctx,
    );
    check_color("sign", ctx.ci, Color::new(1.0, -1.0, 0.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface cr() { float a = ceil(2.3); float b = round(2.5); float c = round(2.4); Ci = color(a, b, c); }",
        &mut ctx,
    );
    check_float("ceil(2.3)", ctx.ci.r, 3.0, TOL);
    assert!((ctx.ci.g - 2.0).abs() < TOL || (ctx.ci.g - 3.0).abs() < TOL);
    check_float("round(2.4)", ctx.ci.b, 2.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface modtest() { float a = mod(7, 3); float b = mod(10, 5); Ci = color(a, b, 0); }",
        &mut ctx,
    );
    check_float("mod(7,3)", ctx.ci.r, 1.0, TOL);
    check_float("mod(10,5)", ctx.ci.g, 0.0, TOL);
}

#[test]
fn test_geometry_and_composite_builtins() {
    let mut ctx = init_ctx();
    run_shader(
        "surface norm() { vector v = vector(3, 0, 4); vector n = normalize(v); Ci = color(n); }",
        &mut ctx,
    );
    check_color("normalize", ctx.ci, Color::new(0.6, 0.0, 0.8), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface dottest() { vector a = vector(1, 0, 0); vector b = vector(0, 1, 0); float d = a . b; Ci = color(d, d, d); }",
        &mut ctx,
    );
    check_float("dot", ctx.ci.r, 0.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface dotf() { vector a = vector(1, 2, 3); vector b = vector(4, 5, 6); float d = dot(a, b); Ci = color(d, d, d); }",
        &mut ctx,
    );
    check_float("dot_func", ctx.ci.r, 32.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface lentest() { vector v = vector(3, 4, 0); float l = length(v); Ci = color(l, l, l); }",
        &mut ctx,
    );
    check_float("length", ctx.ci.r, 5.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface disttest() { point a = point(0, 0, 0); point b = point(3, 4, 0); float d = distance(a, b); Ci = color(d, d, d); }",
        &mut ctx,
    );
    check_float("distance", ctx.ci.r, 5.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface ff() { normal Nf = faceforward(normalize(N), I); Ci = color(Nf); }",
        &mut ctx,
    );
    check_color("faceforward", ctx.ci, Color::new(0.0, 0.0, -1.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface refltest() { vector I2 = vector(1, -1, 0); vector N2 = vector(0, 1, 0); vector R = reflect(I2, N2); Ci = color(R); }",
        &mut ctx,
    );
    check_color("reflect", ctx.ci, Color::new(1.0, 1.0, 0.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface crosstest() { vector a = vector(1, 0, 0); vector b = vector(0, 1, 0); vector c = a ^ b; Ci = color(c); }",
        &mut ctx,
    );
    check_color("cross", ctx.ci, Color::new(0.0, 0.0, 1.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface crossf() { vector a = vector(1, 0, 0); vector b = vector(0, 1, 0); vector c = cross(a, b); Ci = color(c); }",
        &mut ctx,
    );
    check_color("cross_func", ctx.ci, Color::new(0.0, 0.0, 1.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface comptest() { vector v = vector(1, 2, 3); Ci = color(xcomp(v), ycomp(v), zcomp(v)); }",
        &mut ctx,
    );
    check_color("comp_access", ctx.ci, Color::new(1.0, 2.0, 3.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface setctest() { vector v = vector(0, 0, 0); setxcomp(v, 1); setycomp(v, 2); setzcomp(v, 3); Ci = color(v); }",
        &mut ctx,
    );
    check_color("set_comp", ctx.ci, Color::new(1.0, 2.0, 3.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface clamptest() { Ci = color(clamp(-1, 0, 1), clamp(0.5, 0, 1), clamp(2, 0, 1)); }",
        &mut ctx,
    );
    check_color("clamp", ctx.ci, Color::new(0.0, 0.5, 1.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface sstest() { Ci = color(smoothstep(0, 1, -0.5), smoothstep(0, 1, 0.5), smoothstep(0, 1, 1.5)); }",
        &mut ctx,
    );
    check_color("smoothstep", ctx.ci, Color::new(0.0, 0.5, 1.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface steptest() { Ci = color(step(0.5, 0.3), step(0.5, 0.5), step(0.5, 0.7)); }",
        &mut ctx,
    );
    check_color("step", ctx.ci, Color::new(0.0, 1.0, 1.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface mixtest() { Ci = color(mix(0, 10, 0.3), mix(0, 10, 1), mix(0, 10, 0)); }",
        &mut ctx,
    );
    check_color("mix", ctx.ci, Color::new(3.0, 10.0, 0.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface cmix() { color a = color(1, 0, 0); color b = color(0, 0, 1); Ci = mix(a, b, 0.5); }",
        &mut ctx,
    );
    check_color("color_mix", ctx.ci, Color::new(0.5, 0.0, 0.5), TOL);
}

#[test]
fn test_type_constructors_and_control_flow() {
    let mut ctx = init_ctx();
    run_shader("surface splat() { Ci = color(0.5); }", &mut ctx);
    check_color("splat", ctx.ci, Color::new(0.5, 0.5, 0.5), TOL);

    let mut ctx = init_ctx();
    run_shader("surface tc3() { Ci = color(0.1, 0.2, 0.3); }", &mut ctx);
    check_color("tc3", ctx.ci, Color::new(0.1, 0.2, 0.3), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface coerce() { normal n = normalize(N); Ci = color(n); }",
        &mut ctx,
    );
    check_color("coerce", ctx.ci, Color::new(0.0, 0.0, -1.0), TOL);

    let mut ctx = init_ctx();
    run_shader("surface f2t() { Ci = 0.5; }", &mut ctx);
    check_color("f2t", ctx.ci, Color::new(0.5, 0.5, 0.5), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface ifelse() { float x = 1.0; float y; if (x > 0) { y = 1.0; } else { y = 0.0; } Ci = color(y, y, y); }",
        &mut ctx,
    );
    check_float("if_else", ctx.ci.r, 1.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface ifnoelse() { float y = 0.0; if (0) { y = 1.0; } Ci = color(y, y, y); }",
        &mut ctx,
    );
    check_float("if_no_else", ctx.ci.r, 0.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface nif() { float x = 5; float y; if (x > 3) { if (x > 7) { y = 3; } else { y = 2; } } else { y = 1; } Ci = color(y, y, y); }",
        &mut ctx,
    );
    check_float("nested_if", ctx.ci.r, 2.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface whl() { float sum = 0; float i = 0; while (i < 5) { sum += 1; i += 1; } Ci = color(sum, sum, sum); }",
        &mut ctx,
    );
    check_float("while_loop", ctx.ci.r, 5.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface forl() { float sum = 0; float i; for (i = 0; i < 4; i += 1) { sum += i; } Ci = color(sum, sum, sum); }",
        &mut ctx,
    );
    check_float("for_loop", ctx.ci.r, 6.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface brk() { float sum = 0; float i = 0; while (i < 10) { if (i >= 3) break; sum += 1; i += 1; } Ci = color(sum, sum, sum); }",
        &mut ctx,
    );
    check_float("break", ctx.ci.r, 3.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface cont() { float sum = 0; float i; for (i = 0; i < 6; i += 1) { if (i == 2) continue; if (i == 4) continue; sum += 1; } Ci = color(sum, sum, sum); }",
        &mut ctx,
    );
    check_float("continue", ctx.ci.r, 4.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface nested() { float sum = 0; float i; float j; for (i = 0; i < 3; i += 1) { for (j = 0; j < 3; j += 1) { sum += 1; } } Ci = color(sum, sum, sum); }",
        &mut ctx,
    );
    check_float("nested_loops", ctx.ci.r, 9.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface tern() { float x = 1; float y = x > 0 ? 10 : 20; Ci = color(y, y, y); }",
        &mut ctx,
    );
    check_float("ternary", ctx.ci.r, 10.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface ternf() { float x = 0; float y = x > 0 ? 10 : 20; Ci = color(y, y, y); }",
        &mut ctx,
    );
    check_float("ternary_false", ctx.ci.r, 20.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface logictest() { Ci = color(1 && 1, 1 && 0, 0 || 1); }",
        &mut ctx,
    );
    check_color("logical", ctx.ci, Color::new(1.0, 0.0, 1.0), TOL);

    let mut ctx = init_ctx();
    run_shader("surface nottest() { Ci = color(!1, !0, 0); }", &mut ctx);
    check_color("not", ctx.ci, Color::new(0.0, 1.0, 0.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface cmptest() { Ci = color(3 > 2, 3 < 2, 3 == 3); }",
        &mut ctx,
    );
    check_color("comparisons", ctx.ci, Color::new(1.0, 0.0, 1.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface scope() { float x = 1; { float x = 2; Ci = color(x, x, x); } }",
        &mut ctx,
    );
    check_float("scoping", ctx.ci.r, 2.0, TOL);
}

#[test]
fn test_params_and_lighting_and_full_shaders() {
    let mut ctx = init_ctx();
    run_shader(
        "surface pdefault(float Ka = 0.5; float Kd = 0.7) { Ci = color(Ka, Kd, Ka + Kd); }",
        &mut ctx,
    );
    check_color("param_defaults", ctx.ci, Color::new(0.5, 0.7, 1.2), TOL);

    let prog = Arc::new(
        compile_source(
            "surface pover(float Ka = 1; float Kd = 1) { Ci = color(Ka, Kd, Ka + Kd); }",
        )
        .unwrap(),
    );
    let mut shader = SLShader::new(prog);
    assert!(shader.set_param("Ka", &[0.3]));
    assert!(shader.set_param("Kd", &[0.7]));
    let mut ctx = init_ctx();
    shader.exec(&mut ctx, None);
    check_color("param_override", ctx.ci, Color::new(0.3, 0.7, 1.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface cparam(color tint = color(1, 0, 0)) { Ci = Cs * tint; }",
        &mut ctx,
    );
    check_color("color_param", ctx.ci, Color::new(0.8, 0.0, 0.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "surface mp(float Ka = 0.5; color tint = color(1, 0.5, 0)) { Ci = Ka * tint; }",
        &mut ctx,
    );
    check_color("multi_params", ctx.ci, Color::new(0.5, 0.25, 0.0), TOL);

    let mut ctx = init_ctx();
    run_shader("surface amb() { Ci = ambient(); }", &mut ctx);
    check_color("ambient_no_lights", ctx.ci, Color::new(0.2, 0.2, 0.2), TOL);

    let mut amb_light = make_light("ambientlight");
    amb_light.color = Color::new(0.5, 0.5, 0.5);
    let lights = [amb_light];
    let mut ctx = init_ctx();
    ctx.lights = &lights;
    run_shader("surface amblight() { Ci = ambient(); }", &mut ctx);
    check_color("ambient_with_light", ctx.ci, Color::new(0.5, 0.5, 0.5), TOL);

    let dist_lights = [make_light("distantlight")];
    let mut ctx = init_ctx();
    ctx.lights = &dist_lights;
    run_shader(
        "surface diff() { normal Nf = faceforward(normalize(N), I); Ci = diffuse(Nf); }",
        &mut ctx,
    );
    check_color("diffuse_distant", ctx.ci, Color::WHITE, TOL);

    let mut ctx = init_ctx();
    ctx.lights = &dist_lights;
    run_shader(
        "surface spec() { normal Nf = faceforward(normalize(N), I); vector V = -normalize(I); Ci = specular(Nf, V, 0.1); }",
        &mut ctx,
    );
    assert!(ctx.ci.r > 0.0);

    let mut ctx = init_ctx();
    ctx.lights = &dist_lights;
    run_shader(
        "surface illum() {\n\
         normal Nf = faceforward(normalize(N), I);\n\
         color Cdiff = 0;\n\
         illuminance(P, Nf, 1.5707963) { Cdiff += Cl * normalize(L) . Nf; }\n\
         Ci = Cs * Cdiff;\n\
         Oi = Os;\n\
         }",
        &mut ctx,
    );
    assert!(ctx.ci.r > 0.0);

    let mut ctx = init_ctx();
    ctx.u = 0.25;
    ctx.v = 0.75;
    run_shader("surface uvtest() { Ci = color(u, v, 0); }", &mut ctx);
    check_color("read_uv", ctx.ci, Color::new(0.25, 0.75, 0.0), TOL);

    let mut ctx = init_ctx();
    ctx.u = 0.3;
    ctx.v = 0.7;
    run_shader("surface sttest() { Ci = color(s, t, 0); }", &mut ctx);
    check_color("read_st", ctx.ci, Color::new(0.3, 0.7, 0.0), TOL);

    let mut ctx = init_ctx();
    run_shader("surface constant() { Oi = Os; Ci = Os * Cs; }", &mut ctx);
    check_color("constant_shader", ctx.ci, Color::new(0.8, 0.2, 0.1), TOL);

    let mut ctx = init_ctx();
    ctx.lights = &dist_lights;
    run_shader(
        "surface plastic(float Ka = 1; float Kd = 0.5; float Ks = 0.5; float roughness = 0.1; color specularcolor = color(1,1,1)) {\n\
         normal Nf = faceforward(normalize(N), I);\n\
         vector V = -normalize(I);\n\
         Oi = Os;\n\
         Ci = Os * (Cs * (Ka * ambient() + Kd * diffuse(Nf)) + specularcolor * Ks * specular(Nf, V, roughness));\n\
         }",
        &mut ctx,
    );
    assert!(ctx.ci.r > 0.0 && ctx.ci.g > 0.0 && ctx.ci.b > 0.0);

    let marble_src = "\
        surface marble(\
            float Ka = 1; float Kd = 0.8; float Ks = 0.2;\
            float roughness = 0.08;\
            color specularcolor = color(1, 1, 1);\
            color veincolor = color(0.1, 0.08, 0.06);\
            float scale = 4; float veinfreq = 1.5;\
        ) {\
            normal Nf = faceforward(normalize(N), I);\
            vector V = -normalize(I);\
            float t = noise(scale * P);\
            t += 0.5 * noise(2.0 * scale * P);\
            t += 0.25 * noise(4.0 * scale * P);\
            t += 0.125 * noise(8.0 * scale * P);\
            t = t / 1.875;\
            float stripe = sin(veinfreq * 3.14159265 * (xcomp(scale * P) + t));\
            stripe = (stripe + 1.0) * 0.5;\
            stripe = smoothstep(0.3, 0.7, stripe);\
            color c = mix(Cs, veincolor, stripe);\
            Oi = Os;\
            Ci = Os * (c * (Ka * ambient() + Kd * diffuse(Nf)) +\
                       specularcolor * Ks * specular(Nf, V, roughness));\
        }";
    let mut mctx1 = init_ctx();
    mctx1.lights = &dist_lights;
    run_shader(marble_src, &mut mctx1);
    assert!(mctx1.ci.r > 0.0 || mctx1.ci.g > 0.0 || mctx1.ci.b > 0.0);

    let mut mctx2 = init_ctx();
    mctx2.p = Vec3::new(0.1, 0.0, 5.0);
    mctx2.lights = &dist_lights;
    run_shader(marble_src, &mut mctx2);
    assert_ne!(mctx1.ci, mctx2.ci);

    let disp_prog = compile_source(
        "displacement bump(float magnitude = 0.1) { P = P + normalize(N) * magnitude; N = calculatenormal(P); }",
    )
    .unwrap();
    assert_eq!(disp_prog.shader_type, ShaderType::Displacement);
}

#[test]
fn test_matte_golden() {
    let prog = Arc::new(
        compile_source(
            "surface matte(float Ka = 1; float Kd = 1) {\n\
             normal Nf = faceforward(normalize(N), I);\n\
             Oi = Os;\n\
             Ci = Os * Cs * (Ka * ambient() + Kd * diffuse(Nf));\n\
             }",
        )
        .unwrap(),
    );

    // No lights
    {
        let mut vm_ctx = init_ctx();
        SLShader::new(Arc::clone(&prog)).exec(&mut vm_ctx, None);
        let mut c_ctx = init_ctx();
        shader_surface_matte(&mut c_ctx, &MatteParams::default());
        check_color("golden nolight Ci", vm_ctx.ci, c_ctx.ci, 1e-5);
        check_color("golden nolight Oi", vm_ctx.oi, c_ctx.oi, 1e-5);
    }

    // Distant light
    {
        let lights = [make_light("distantlight")];
        let mut vm_ctx = init_ctx();
        vm_ctx.lights = &lights;
        SLShader::new(Arc::clone(&prog)).exec(&mut vm_ctx, None);
        let mut c_ctx = init_ctx();
        c_ctx.lights = &lights;
        shader_surface_matte(&mut c_ctx, &MatteParams::default());
        check_color("golden distant Ci", vm_ctx.ci, c_ctx.ci, 1e-5);
    }

    // Ambient + point light
    {
        let mut amb = make_light("ambientlight");
        amb.color = Color::new(0.3, 0.3, 0.3);
        let mut pt = make_light("pointlight");
        pt.position = Vec3::new(2.0, 3.0, 0.0);
        pt.color = Color::new(1.0, 0.9, 0.8);
        pt.intensity = 1.5;
        let lights = [amb, pt];

        let mut vm_ctx = init_ctx();
        vm_ctx.n = Vec3::new(0.0, 0.707, -0.707);
        vm_ctx.cs = Color::new(0.5, 0.5, 0.5);
        vm_ctx.lights = &lights;
        SLShader::new(Arc::clone(&prog)).exec(&mut vm_ctx, None);

        let mut c_ctx = init_ctx();
        c_ctx.n = Vec3::new(0.0, 0.707, -0.707);
        c_ctx.cs = Color::new(0.5, 0.5, 0.5);
        c_ctx.lights = &lights;
        shader_surface_matte(&mut c_ctx, &MatteParams::default());
        check_color("golden amb+point Ci", vm_ctx.ci, c_ctx.ci, 1e-5);
    }

    // Custom Ka=0.3, Kd=0.7
    {
        let mut light = make_light("distantlight");
        light.direction = Vec3::new(0.577, 0.577, -0.577);
        let lights = [light];

        let mut sh = SLShader::new(Arc::clone(&prog));
        assert!(sh.set_param("Ka", &[0.3]));
        assert!(sh.set_param("Kd", &[0.7]));

        let mut vm_ctx = init_ctx();
        vm_ctx.n = Vec3::new(0.0, 0.707, -0.707);
        vm_ctx.cs = Color::new(1.0, 0.0, 0.0);
        vm_ctx.lights = &lights;
        sh.exec(&mut vm_ctx, None);

        let mut c_ctx = init_ctx();
        c_ctx.n = Vec3::new(0.0, 0.707, -0.707);
        c_ctx.cs = Color::new(1.0, 0.0, 0.0);
        c_ctx.lights = &lights;
        shader_surface_matte(&mut c_ctx, &MatteParams { ka: 0.3, kd: 0.7 });
        check_color("golden custom Ci", vm_ctx.ci, c_ctx.ci, 1e-5);
    }
}

#[test]
fn test_texture_variants() {
    let cases = [
        (
            r#"surface textest() { Ci = texture("t.tex", s, t); Oi = Os; }"#,
            0_u8,
            Color::new(0.5, 0.3, 0.8),
        ),
        (
            r#"surface texblur() { Ci = texture("t.tex", s, t, "blur", 0.5); Oi = Os; }"#,
            1_u8,
            Color::new(0.2, 0.4, 0.6),
        ),
        (
            r#"surface texwidth() { Ci = texture("t.tex", s, t, "width", 2.0); Oi = Os; }"#,
            1_u8,
            Color::new(0.7, 0.1, 0.3),
        ),
        (
            r#"surface texsblur() { Ci = texture("t.tex", s, t, "sblur", 0.1, "tblur", 0.2); Oi = Os; }"#,
            1_u8,
            Color::new(0.9, 0.5, 0.1),
        ),
        (
            r#"surface tex4pt() { float ds = 0.01; Ci = texture("t.tex", s-ds, t-ds, s+ds, t-ds, s-ds, t+ds, s+ds, t+ds); Oi = Os; }"#,
            2_u8,
            Color::new(0.3, 0.6, 0.9),
        ),
    ];

    for (src, expected_flags, col) in cases {
        let prog = Arc::new(compile_source(src).unwrap());
        assert_eq!(find_texture_flags(&prog), Some(expected_flags));
        let tex = make_synthetic_texture(col.r, col.g, col.b);
        let callbacks = VmCallbacks {
            texture_load: Some(Box::new(move |name, _| {
                if name == "t.tex" {
                    Some(Arc::clone(&tex))
                } else {
                    None
                }
            })),
            shadow_read: None,
        };
        let shader = SLShader::new(prog);
        let mut ctx = init_ctx();
        shader.exec(&mut ctx, Some(&callbacks));
        check_color("texture", ctx.ci, col, TOL);
    }
}

#[test]
fn test_printf_and_user_functions() {
    let mut ctx = init_ctx();
    run_shader(
        r#"surface pf_noargs() { printf("hello\n"); Ci = color(1, 0, 0); Oi = Os; }"#,
        &mut ctx,
    );
    check_color("pf_noargs", ctx.ci, Color::new(1.0, 0.0, 0.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        r#"surface pf_float() { float val = 0.5; printf("val=%f\n", val); Ci = color(val, 0, 0); Oi = Os; }"#,
        &mut ctx,
    );
    check_color("pf_float", ctx.ci, Color::new(0.5, 0.0, 0.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        r#"surface pf_tuple() { printf("N=%n\n", N); Ci = Cs; Oi = Os; }"#,
        &mut ctx,
    );
    check_color("pf_tuple", ctx.ci, Color::new(0.8, 0.2, 0.1), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "float square(float x) { return x * x; }\n\
         surface uf_square() { float r = square(3.0); Ci = color(r, 0, 0); Oi = Os; }",
        &mut ctx,
    );
    check_float("uf_square", ctx.ci.r, 9.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "color tint(color c; float f) { return c * f; }\n\
         surface uf_tint() { Ci = tint(color(1, 0.5, 0.25), 2.0); Oi = Os; }",
        &mut ctx,
    );
    check_color("uf_tint", ctx.ci, Color::new(2.0, 1.0, 0.5), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "void addone(output float x) { x = x + 1; }\n\
         surface uf_addone() { float v = 4.0; addone(v); Ci = color(v, 0, 0); Oi = Os; }",
        &mut ctx,
    );
    check_float("uf_addone", ctx.ci.r, 5.0, TOL);

    let mut ctx = init_ctx();
    run_shader(
        "float square(float x) { return x * x; }\n\
         color tint(color c; float f) { return c * f; }\n\
         surface uf_multi() { float s = square(2.0); Ci = tint(color(1, 1, 1), s); Oi = Os; }",
        &mut ctx,
    );
    check_color("uf_multi", ctx.ci, Color::new(4.0, 4.0, 4.0), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "void setci(color c) { Ci = c; }\n\
         surface uf_setci() { setci(color(0.1, 0.2, 0.3)); Oi = Os; }",
        &mut ctx,
    );
    check_color("uf_setci", ctx.ci, Color::new(0.1, 0.2, 0.3), TOL);

    let mut ctx = init_ctx();
    run_shader(
        "float overloaded(float x) { return x * 2.0; }\n\
         float overloaded(point p) { return xcomp(p); }\n\
         surface uf_overload() { float a = overloaded(3.0); float b = overloaded(point(1.0, 2.0, 3.0)); Ci = color(a, b, 0); Oi = Os; }",
        &mut ctx,
    );
    check_float("uf_overload.r", ctx.ci.r, 6.0, TOL);
    check_float("uf_overload.g", ctx.ci.g, 1.0, TOL);
}
