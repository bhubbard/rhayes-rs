//! Port of `tests/test_sl_transform.c` (VM transform tests 1-8 and 10).

use rhayes_core::shader::{NamedCoordSys, ShaderContext, TransformContext};
use rhayes_core::{Color, Mat4, Vec3};
use rhayes_sl::{SLShader, compile_source};
use std::sync::Arc;

fn check_vec3(name: &str, got: Vec3, expected: Vec3, tol: f32) {
    assert!(
        (got.x - expected.x).abs() <= tol,
        "{name}.x: got {}, expected {}",
        got.x,
        expected.x
    );
    assert!(
        (got.y - expected.y).abs() <= tol,
        "{name}.y: got {}, expected {}",
        got.y,
        expected.y
    );
    assert!(
        (got.z - expected.z).abs() <= tol,
        "{name}.z: got {}, expected {}",
        got.z,
        expected.z
    );
}

fn setup_transform_context(named: Vec<NamedCoordSys>) -> TransformContext {
    let view = Mat4::translate(0.0, 0.0, 5.0);
    let obj = Mat4::translate(2.0, 0.0, 0.0) * Mat4::scale(2.0, 2.0, 2.0);
    let mut cam_to_screen = Mat4::identity();
    cam_to_screen.m[2][2] = 1.0;
    cam_to_screen.m[2][3] = 1.0;
    cam_to_screen.m[3][3] = 0.0;

    TransformContext {
        world_to_camera: view,
        camera_to_world: view.inverse(),
        object_to_world: obj,
        world_to_object: obj.inverse(),
        shader_to_world: Mat4::identity(),
        camera_to_screen: cam_to_screen,
        named_systems: named,
        xres: 640,
        yres: 480,
        near_clip: 0.1,
        far_clip: 1000.0,
    }
}

#[test]
fn test_transform_camera() {
    let src = r#"
        surface test_xform() {
            point Pw = transform("camera", P);
            Ci = color(xcomp(Pw), ycomp(Pw), zcomp(Pw));
            Oi = Os;
        }
    "#;
    let shader = SLShader::new(Arc::new(compile_source(src).unwrap()));
    let tc = setup_transform_context(Vec::new());
    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(1.0, 2.0, 3.0);
    ctx.n = Vec3::new(0.0, 0.0, -1.0);
    ctx.i = ctx.p;
    ctx.cs = Color::WHITE;
    ctx.os = Color::WHITE;
    ctx.transform_ctx = Some(&tc);

    shader.exec(&mut ctx, None);
    let got = Vec3::new(ctx.ci.r, ctx.ci.g, ctx.ci.b);
    check_vec3("transform(camera, P)", got, Vec3::new(1.0, 2.0, 3.0), 0.001);
}

#[test]
fn test_transform_world() {
    let src = r#"
        surface test_xform() {
            point Pw = transform("world", P);
            Ci = color(xcomp(Pw), ycomp(Pw), zcomp(Pw));
            Oi = Os;
        }
    "#;
    let shader = SLShader::new(Arc::new(compile_source(src).unwrap()));
    let tc = setup_transform_context(Vec::new());
    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(1.0, 2.0, 3.0);
    ctx.n = Vec3::new(0.0, 0.0, -1.0);
    ctx.i = ctx.p;
    ctx.transform_ctx = Some(&tc);

    shader.exec(&mut ctx, None);
    let expected = tc.camera_to_world.mul_point(ctx.p);
    let got = Vec3::new(ctx.ci.r, ctx.ci.g, ctx.ci.b);
    check_vec3("transform(world, P)", got, expected, 0.001);
}

#[test]
fn test_transform_object() {
    let src = r#"
        surface test_xform() {
            point Po = transform("object", P);
            Ci = color(xcomp(Po), ycomp(Po), zcomp(Po));
            Oi = Os;
        }
    "#;
    let shader = SLShader::new(Arc::new(compile_source(src).unwrap()));
    let tc = setup_transform_context(Vec::new());
    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(1.0, 2.0, 3.0);
    ctx.n = Vec3::new(0.0, 0.0, -1.0);
    ctx.i = ctx.p;
    ctx.transform_ctx = Some(&tc);

    shader.exec(&mut ctx, None);
    let expected = (tc.world_to_object * tc.camera_to_world).mul_point(ctx.p);
    let got = Vec3::new(ctx.ci.r, ctx.ci.g, ctx.ci.b);
    check_vec3("transform(object, P)", got, expected, 0.001);
}

#[test]
fn test_ntransform_world() {
    let src = r#"
        surface test_xform() {
            normal Nw = ntransform("world", N);
            Ci = color(xcomp(Nw), ycomp(Nw), zcomp(Nw));
            Oi = Os;
        }
    "#;
    let shader = SLShader::new(Arc::new(compile_source(src).unwrap()));
    let tc = setup_transform_context(Vec::new());
    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(1.0, 2.0, 3.0);
    ctx.n = Vec3::new(0.0, 1.0, 0.0);
    ctx.i = ctx.p;
    ctx.transform_ctx = Some(&tc);

    shader.exec(&mut ctx, None);
    let expected = tc.camera_to_world.inverse().transpose().mul_dir(ctx.n);
    let got = Vec3::new(ctx.ci.r, ctx.ci.g, ctx.ci.b);
    check_vec3("ntransform(world, N)", got, expected, 0.001);
}

#[test]
fn test_vtransform_world() {
    let src = r#"
        surface test_xform() {
            vector Vw = vtransform("world", I);
            Ci = color(xcomp(Vw), ycomp(Vw), zcomp(Vw));
            Oi = Os;
        }
    "#;
    let shader = SLShader::new(Arc::new(compile_source(src).unwrap()));
    let tc = setup_transform_context(Vec::new());
    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(1.0, 2.0, 3.0);
    ctx.n = Vec3::new(0.0, 0.0, -1.0);
    ctx.i = Vec3::new(0.5, 0.3, 0.8);
    ctx.transform_ctx = Some(&tc);

    shader.exec(&mut ctx, None);
    let expected = tc.camera_to_world.mul_dir(ctx.i);
    let got = Vec3::new(ctx.ci.r, ctx.ci.g, ctx.ci.b);
    check_vec3("vtransform(world, I)", got, expected, 0.001);
}

#[test]
fn test_transform_3arg() {
    let src = r#"
        surface test_xform(point Pworld = point(0,0,0)) {
            point Po = transform("world", "object", Pworld);
            Ci = color(xcomp(Po), ycomp(Po), zcomp(Po));
            Oi = Os;
        }
    "#;
    let mut shader = SLShader::new(Arc::new(compile_source(src).unwrap()));
    assert!(shader.set_param("Pworld", &[4.0, 1.0, -2.0]));

    let tc = setup_transform_context(Vec::new());
    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(1.0, 2.0, 3.0);
    ctx.n = Vec3::new(0.0, 0.0, -1.0);
    ctx.i = ctx.p;
    ctx.transform_ctx = Some(&tc);

    shader.exec(&mut ctx, None);
    let expected = tc.world_to_object.mul_point(Vec3::new(4.0, 1.0, -2.0));
    let got = Vec3::new(ctx.ci.r, ctx.ci.g, ctx.ci.b);
    check_vec3("transform(world, object, Pworld)", got, expected, 0.001);
}

#[test]
fn test_transform_named() {
    let src = r#"
        surface test_xform() {
            point Pm = transform("myspace", P);
            Ci = color(xcomp(Pm), ycomp(Pm), zcomp(Pm));
            Oi = Os;
        }
    "#;
    let shader = SLShader::new(Arc::new(compile_source(src).unwrap()));
    let named = NamedCoordSys {
        name: "myspace".to_string(),
        matrix: Mat4::translate(10.0, 0.0, 0.0),
    };
    let tc = setup_transform_context(vec![named.clone()]);

    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(1.0, 2.0, 3.0);
    ctx.n = Vec3::new(0.0, 0.0, -1.0);
    ctx.i = ctx.p;
    ctx.transform_ctx = Some(&tc);

    shader.exec(&mut ctx, None);
    let cam_to_named = named.matrix.inverse() * tc.camera_to_world;
    let expected = cam_to_named.mul_point(ctx.p);
    let got = Vec3::new(ctx.ci.r, ctx.ci.g, ctx.ci.b);
    check_vec3("transform(myspace, P)", got, expected, 0.001);
}

#[test]
fn test_transform_current() {
    let src = r#"
        surface test_xform() {
            point Pc = transform("current", P);
            Ci = color(xcomp(Pc), ycomp(Pc), zcomp(Pc));
            Oi = Os;
        }
    "#;
    let shader = SLShader::new(Arc::new(compile_source(src).unwrap()));
    let tc = setup_transform_context(Vec::new());
    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(5.0, -3.0, 7.0);
    ctx.n = Vec3::new(0.0, 0.0, -1.0);
    ctx.i = ctx.p;
    ctx.transform_ctx = Some(&tc);

    shader.exec(&mut ctx, None);
    let got = Vec3::new(ctx.ci.r, ctx.ci.g, ctx.ci.b);
    check_vec3(
        "transform(current, P)",
        got,
        Vec3::new(5.0, -3.0, 7.0),
        0.001,
    );
}

#[test]
fn test_vtransform_3arg() {
    let src = r#"
        surface test_xform() {
            vector Vw = vtransform("camera", "world", I);
            Ci = color(xcomp(Vw), ycomp(Vw), zcomp(Vw));
            Oi = Os;
        }
    "#;
    let shader = SLShader::new(Arc::new(compile_source(src).unwrap()));
    let tc = setup_transform_context(Vec::new());
    let mut ctx = ShaderContext::empty();
    ctx.p = Vec3::new(1.0, 2.0, 3.0);
    ctx.n = Vec3::new(0.0, 0.0, -1.0);
    ctx.i = Vec3::new(0.5, 0.3, 0.8);
    ctx.transform_ctx = Some(&tc);

    shader.exec(&mut ctx, None);
    let expected = tc.camera_to_world.mul_dir(ctx.i);
    let got = Vec3::new(ctx.ci.r, ctx.ci.g, ctx.ci.b);
    check_vec3("vtransform(camera, world, I)", got, expected, 0.001);
}
