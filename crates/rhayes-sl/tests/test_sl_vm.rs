//! Port of `tests/test_sl_vm.c`, plus `LightShaderCallback` and `Send + Sync` tests.

use rhayes_core::shader::{
    Light, LightShaderCallback, MatteParams, ShaderContext, shader_surface_matte,
};
use rhayes_core::{Color, Mat4, Vec3};
use rhayes_sl::opcodes::{
    Opcode, ParamType, R_CI, R_CS, R_I, R_N, R_OI, R_OS, R_PARAMS_START, ShaderType, instr,
};
use rhayes_sl::{ParamInfo, SLProgram, SLShader, compile_source};
use std::sync::Arc;

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SLProgram>();
    assert_send_sync::<SLShader>();
};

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

fn build_matte_program() -> Arc<SLProgram> {
    const R_KA: u16 = R_PARAMS_START;
    const R_KD: u16 = R_PARAMS_START + 1;
    const R_NF: u16 = 53;
    const R_AMB: u16 = 56;
    const R_DIFF: u16 = 59;
    const R_TMP1: u16 = 62;
    const R_TMP2: u16 = 65;
    const R_TMP3: u16 = 68;

    Arc::new(SLProgram {
        shader_type: ShaderType::Surface,
        shader_name: "matte".to_string(),
        params: vec![
            ParamInfo {
                name: "Ka".to_string(),
                ty: ParamType::Float,
                reg: R_KA as usize,
                default_idx: 0,
                num_components: 1,
            },
            ParamInfo {
                name: "Kd".to_string(),
                ty: ParamType::Float,
                reg: R_KD as usize,
                default_idx: 1,
                num_components: 1,
            },
        ],
        const_pool: vec![1.0, 1.0],
        string_table: Vec::new(),
        num_regs: 71,
        code: vec![
            instr(Opcode::Normalize, R_NF, R_N, 0),
            instr(Opcode::Faceforward, R_NF, R_NF, R_I),
            instr(Opcode::Ambient, R_AMB, 0, 0),
            instr(Opcode::Diffuse, R_DIFF, R_NF, 0),
            instr(Opcode::VSMul, R_TMP1, R_AMB, R_KA),
            instr(Opcode::VSMul, R_TMP2, R_DIFF, R_KD),
            instr(Opcode::VAdd, R_TMP3, R_TMP1, R_TMP2),
            instr(Opcode::VMul, R_TMP1, R_CS, R_TMP3),
            instr(Opcode::VMov, R_OI, R_OS, 0),
            instr(Opcode::VMul, R_CI, R_TMP1, R_OI),
            instr(Opcode::Halt, 0, 0, 0),
        ],
    })
}

#[test]
fn test_arithmetic() {
    const RA: u16 = R_PARAMS_START;
    const RB: u16 = R_PARAMS_START + 1;
    const RC: u16 = R_PARAMS_START + 2;
    const RD: u16 = R_PARAMS_START + 3;

    let prog = Arc::new(SLProgram {
        shader_type: ShaderType::Surface,
        shader_name: String::new(),
        params: Vec::new(),
        const_pool: vec![3.0, 2.0, 0.5],
        string_table: Vec::new(),
        num_regs: (RD + 1) as usize,
        code: vec![
            instr(Opcode::FConst, RA, 0, 0),
            instr(Opcode::FConst, RB, 1, 0),
            instr(Opcode::FConst, RC, 2, 0),
            instr(Opcode::FAdd, RD, RA, RB),
            instr(Opcode::FMul, RD, RD, RC),
            instr(Opcode::FSqrt, RD, RD, 0),
            instr(Opcode::FMov, R_CI, RD, 0),
            instr(Opcode::Halt, 0, 0, 0),
        ],
    });

    let shader = SLShader::new(prog);
    let mut ctx = ShaderContext::empty();
    shader.exec(&mut ctx, None);
    assert!((ctx.ci.r - 2.5_f32.sqrt()).abs() < 1e-6);
}

#[test]
fn test_control_flow() {
    const RX: u16 = R_PARAMS_START;
    const RY: u16 = R_PARAMS_START + 1;
    const RCOND: u16 = R_PARAMS_START + 2;
    const RZERO: u16 = R_PARAMS_START + 3;

    let prog = Arc::new(SLProgram {
        shader_type: ShaderType::Surface,
        shader_name: String::new(),
        params: Vec::new(),
        const_pool: vec![1.0, 0.0, 0.5, 0.25],
        string_table: Vec::new(),
        num_regs: (RZERO + 1) as usize,
        code: vec![
            instr(Opcode::FConst, RX, 2, 0),
            instr(Opcode::FConst, RZERO, 1, 0),
            instr(Opcode::FGt, RCOND, RX, RZERO),
            instr(Opcode::JumpIfNot, 6, RCOND, 0),
            instr(Opcode::FConst, RY, 0, 0),
            instr(Opcode::Jump, 7, 0, 0),
            instr(Opcode::FConst, RY, 3, 0),
            instr(Opcode::FMov, R_CI, RY, 0),
            instr(Opcode::Halt, 0, 0, 0),
        ],
    });

    let shader = SLShader::new(prog);
    let mut ctx = ShaderContext::empty();
    shader.exec(&mut ctx, None);
    assert!((ctx.ci.r - 1.0).abs() < 1e-6);
}

#[test]
fn test_tuple_ops() {
    const RV1: u16 = R_PARAMS_START;
    const RV2: u16 = R_PARAMS_START + 3;
    const RLEN: u16 = R_PARAMS_START + 6;

    let prog1 = Arc::new(SLProgram {
        shader_type: ShaderType::Surface,
        shader_name: String::new(),
        params: Vec::new(),
        const_pool: vec![3.0, 0.0, 4.0],
        string_table: Vec::new(),
        num_regs: (RLEN + 1) as usize,
        code: vec![
            instr(Opcode::VConst, RV1, 0, 0),
            instr(Opcode::Length, RLEN, RV1, 0),
            instr(Opcode::Normalize, RV2, RV1, 0),
            instr(Opcode::FMov, R_CI, RLEN, 0),
            instr(Opcode::Halt, 0, 0, 0),
        ],
    });
    let shader1 = SLShader::new(prog1);
    let mut ctx1 = ShaderContext::empty();
    shader1.exec(&mut ctx1, None);
    assert!((ctx1.ci.r - 5.0).abs() < 1e-5);

    let prog2 = Arc::new(SLProgram {
        shader_type: ShaderType::Surface,
        shader_name: String::new(),
        params: Vec::new(),
        const_pool: vec![3.0, 0.0, 4.0],
        string_table: Vec::new(),
        num_regs: (RLEN + 1) as usize,
        code: vec![
            instr(Opcode::VConst, RV1, 0, 0),
            instr(Opcode::Normalize, RV2, RV1, 0),
            instr(Opcode::VMov, R_CI, RV2, 0),
            instr(Opcode::Halt, 0, 0, 0),
        ],
    });
    let shader2 = SLShader::new(prog2);
    let mut ctx2 = ShaderContext::empty();
    shader2.exec(&mut ctx2, None);
    check_color(
        "normalize((3,0,4))",
        ctx2.ci,
        Color::new(0.6, 0.0, 0.8),
        1e-5,
    );
}

#[test]
fn test_matte_no_lights() {
    let shader = SLShader::new(build_matte_program());

    let mut vm_ctx = ShaderContext::empty();
    vm_ctx.p = Vec3::new(0.0, 0.0, 5.0);
    vm_ctx.n = Vec3::new(0.0, 0.0, -1.0);
    vm_ctx.i = Vec3::new(0.0, 0.0, 1.0);
    vm_ctx.cs = Color::new(0.8, 0.2, 0.1);
    vm_ctx.os = Color::WHITE;
    shader.exec(&mut vm_ctx, None);

    let mut c_ctx = ShaderContext::empty();
    c_ctx.p = Vec3::new(0.0, 0.0, 5.0);
    c_ctx.n = Vec3::new(0.0, 0.0, -1.0);
    c_ctx.i = Vec3::new(0.0, 0.0, 1.0);
    c_ctx.cs = Color::new(0.8, 0.2, 0.1);
    c_ctx.os = Color::WHITE;
    shader_surface_matte(&mut c_ctx, &MatteParams::default());

    check_color("Ci", vm_ctx.ci, c_ctx.ci, 1e-5);
    check_color("Oi", vm_ctx.oi, c_ctx.oi, 1e-5);
}

#[test]
fn test_matte_distant_light() {
    let shader = SLShader::new(build_matte_program());
    let lights = [make_light("distantlight")];

    let mut vm_ctx = ShaderContext::empty();
    vm_ctx.p = Vec3::new(0.0, 0.0, 5.0);
    vm_ctx.n = Vec3::new(0.0, 0.0, -1.0);
    vm_ctx.i = Vec3::new(0.0, 0.0, 1.0);
    vm_ctx.cs = Color::new(0.8, 0.2, 0.1);
    vm_ctx.os = Color::WHITE;
    vm_ctx.lights = &lights;
    shader.exec(&mut vm_ctx, None);

    let mut c_ctx = ShaderContext::empty();
    c_ctx.p = Vec3::new(0.0, 0.0, 5.0);
    c_ctx.n = Vec3::new(0.0, 0.0, -1.0);
    c_ctx.i = Vec3::new(0.0, 0.0, 1.0);
    c_ctx.cs = Color::new(0.8, 0.2, 0.1);
    c_ctx.os = Color::WHITE;
    c_ctx.lights = &lights;
    shader_surface_matte(&mut c_ctx, &MatteParams::default());

    check_color("Ci", vm_ctx.ci, c_ctx.ci, 1e-5);
    check_color("Oi", vm_ctx.oi, c_ctx.oi, 1e-5);
}

#[test]
fn test_matte_ambient_and_point() {
    let shader = SLShader::new(build_matte_program());
    let mut amb = make_light("ambientlight");
    amb.color = Color::new(0.3, 0.3, 0.3);
    let mut pt = make_light("pointlight");
    pt.position = Vec3::new(2.0, 3.0, 0.0);
    pt.color = Color::new(1.0, 0.9, 0.8);
    pt.intensity = 1.5;
    let lights = [amb, pt];

    let mut vm_ctx = ShaderContext::empty();
    vm_ctx.p = Vec3::new(0.0, 0.0, 5.0);
    vm_ctx.n = Vec3::new(0.0, 0.707, -0.707);
    vm_ctx.i = Vec3::new(0.0, 0.0, 1.0);
    vm_ctx.cs = Color::new(0.5, 0.5, 0.5);
    vm_ctx.os = Color::WHITE;
    vm_ctx.lights = &lights;
    shader.exec(&mut vm_ctx, None);

    let mut c_ctx = ShaderContext::empty();
    c_ctx.p = Vec3::new(0.0, 0.0, 5.0);
    c_ctx.n = Vec3::new(0.0, 0.707, -0.707);
    c_ctx.i = Vec3::new(0.0, 0.0, 1.0);
    c_ctx.cs = Color::new(0.5, 0.5, 0.5);
    c_ctx.os = Color::WHITE;
    c_ctx.lights = &lights;
    shader_surface_matte(&mut c_ctx, &MatteParams::default());

    check_color("Ci", vm_ctx.ci, c_ctx.ci, 1e-5);
    check_color("Oi", vm_ctx.oi, c_ctx.oi, 1e-5);
}

#[test]
fn test_matte_custom_params() {
    let mut shader = SLShader::new(build_matte_program());
    assert!(shader.set_param("Ka", &[0.3]));
    assert!(shader.set_param("Kd", &[0.7]));

    let mut light = make_light("distantlight");
    light.direction = Vec3::new(0.577, 0.577, -0.577);
    let lights = [light];

    let mut vm_ctx = ShaderContext::empty();
    vm_ctx.p = Vec3::new(1.0, 2.0, 5.0);
    vm_ctx.n = Vec3::new(0.0, 0.707, -0.707);
    vm_ctx.i = Vec3::new(0.0, 0.0, 1.0);
    vm_ctx.cs = Color::new(1.0, 0.0, 0.0);
    vm_ctx.os = Color::WHITE;
    vm_ctx.lights = &lights;
    shader.exec(&mut vm_ctx, None);

    let mut c_ctx = ShaderContext::empty();
    c_ctx.p = Vec3::new(1.0, 2.0, 5.0);
    c_ctx.n = Vec3::new(0.0, 0.707, -0.707);
    c_ctx.i = Vec3::new(0.0, 0.0, 1.0);
    c_ctx.cs = Color::new(1.0, 0.0, 0.0);
    c_ctx.os = Color::WHITE;
    c_ctx.lights = &lights;
    shader_surface_matte(&mut c_ctx, &MatteParams { ka: 0.3, kd: 0.7 });

    check_color("Ci", vm_ctx.ci, c_ctx.ci, 1e-5);
    check_color("Oi", vm_ctx.oi, c_ctx.oi, 1e-5);
}

#[test]
fn test_light_shader_callback_integration() {
    let light_src = "
        light pointlight(float intensity = 2; color lightcolor = color(1, 0.5, 0.25); point from = point(0, 0, 0)) {
            illuminate(from) {
                Cl = intensity * lightcolor;
                L = Ps - from;
            }
        }
    ";
    let light_prog = Arc::new(compile_source(light_src).expect("compile light"));
    let light_shader: Arc<dyn LightShaderCallback> = Arc::new(SLShader::new(light_prog));

    let mut light = make_light("pointlight");
    light.light_shader = Some(light_shader);
    let lights = [light];

    let surf_prog = Arc::new(
        compile_source(
            "surface matte(float Ka = 0; float Kd = 1) {\n\
             normal Nf = faceforward(normalize(N), I);\n\
             Oi = Os;\n\
             Ci = Os * Cs * (Ka * ambient() + Kd * diffuse(Nf));\n\
             }",
        )
        .expect("compile surface"),
    );
    let surf = SLShader::new(surf_prog);

    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(0.0, 0.0, 1.0);
    ctx.n = Vec3::new(0.0, 0.0, -1.0);
    ctx.i = Vec3::new(0.0, 0.0, 1.0);
    ctx.cs = Color::WHITE;
    ctx.os = Color::WHITE;
    ctx.lights = &lights;
    surf.exec(&mut ctx, None);

    check_color("light callback Ci", ctx.ci, Color::new(2.0, 1.0, 0.5), 1e-5);
}
