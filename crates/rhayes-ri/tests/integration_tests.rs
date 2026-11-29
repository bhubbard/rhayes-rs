//! Integration tests for `rhayes-ri`: `RiCoordinateSystem`, real RIB scene rendering,
//! `.slo` shaders, displacement, textures, motion blur, two-pass shadow maps,
//! hold-out mattes, retained objects, and statistics output.

use std::fs;
use std::path::{Path, PathBuf};

use rhayes_core::{Color, Mat4, ShadowMap};
use rhayes_ri::{
    BEZIER_BASIS, BSPLINE_BASIS, CATMULL_ROM_BASIS, HERMITE_BASIS, POWER_BASIS, PixelFilter,
    RiContext, box_filter, gaussian_filter, triangle_filter,
};
use rhayes_rib::{Param, RibParser};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(test_name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rhayes_ri_tests_{}_{}",
            std::process::id(),
            test_name
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn shaders_dir() -> PathBuf {
    workspace_root().join("shaders")
}

fn assert_valid_png(path: &Path) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert!(
        bytes.len() > 100,
        "PNG {} unexpectedly small ({} bytes)",
        path.display(),
        bytes.len()
    );
    assert_eq!(
        &bytes[..8],
        b"\x89PNG\r\n\x1a\n",
        "file {} is not a valid PNG",
        path.display()
    );
}

fn assert_has_non_black_pixels(ctx: &RiContext) {
    let img = ctx.image().expect("rendered image present");
    let lit = img
        .pixels
        .iter()
        .filter(|c| c.r > 0.01 || c.g > 0.01 || c.b > 0.01)
        .count();
    assert!(lit > 0, "expected non-black pixels in rendered image");
}

fn render_rib_with_rewrites(
    rib_rel_path: &str,
    replacements: &[(&str, String)],
    shader_path: Option<String>,
    texture_path: Option<String>,
) -> RiContext {
    let rib_path = workspace_root().join("tests/rib").join(rib_rel_path);
    let mut rib_src = fs::read_to_string(&rib_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", rib_path.display()));
    for (from, to) in replacements {
        rib_src = rib_src.replace(from, to);
    }

    let mut ctx = RiContext::new();
    if let Some(sp) = shader_path {
        ctx.set_shader_searchpath(sp);
    }
    if let Some(tp) = texture_path {
        ctx.set_texture_searchpath(tp);
    }

    let mut parser = RibParser::new();
    parser
        .parse_str(&rib_src, &mut ctx)
        .unwrap_or_else(|e| panic!("RIB parse failed for {rib_rel_path}: {e}"));
    ctx
}

fn assert_mat4_approx_eq(got: Mat4, expected: Mat4, tol: f32) {
    for i in 0..4 {
        for j in 0..4 {
            let diff = (got.m[i][j] - expected.m[i][j]).abs();
            assert!(
                diff <= tol,
                "matrix mismatch at [{i}][{j}]: got {}, expected {} (diff {diff} > {tol})",
                got.m[i][j],
                expected.m[i][j]
            );
        }
    }
}

/// Port of Test 9 from `tests/test_sl_transform.c` (`RiCoordinateSystem` storage).
#[test]
fn test_coordinate_system_storage() {
    let mut ctx = RiContext::new();
    ctx.begin(None);
    ctx.translate(5.0, 3.0, 1.0);
    ctx.coordinate_system("testspace");

    assert_eq!(ctx.named_coordinate_systems().len(), 1);
    assert_eq!(ctx.named_coordinate_systems()[0].name, "testspace");

    let expected = ctx.current_transform();
    let stored = ctx
        .named_coordinate_system("testspace")
        .expect("testspace stored");
    assert_mat4_approx_eq(stored, expected, 1e-6);

    // Test overwrite
    ctx.translate(1.0, 0.0, 0.0);
    ctx.coordinate_system("testspace");
    assert_eq!(ctx.named_coordinate_systems().len(), 1);
    assert_mat4_approx_eq(
        ctx.named_coordinate_system("testspace").unwrap(),
        ctx.current_transform(),
        1e-6,
    );

    ctx.end();
}

#[test]
fn standard_basis_matrices_and_pixel_filters() {
    assert_eq!(POWER_BASIS, Mat4::identity());
    assert!((BEZIER_BASIS.m[0][0] - (-1.0)).abs() < 1e-6);
    assert!((BSPLINE_BASIS.m[3][1] - 4.0 / 6.0).abs() < 1e-6);
    assert!((CATMULL_ROM_BASIS.m[3][1] - 1.0).abs() < 1e-6);
    assert!((HERMITE_BASIS.m[0][0] - 2.0).abs() < 1e-6);

    assert!((box_filter(0.5, 0.5, 2.0, 2.0) - 1.0).abs() < 1e-6);
    assert!((triangle_filter(0.0, 0.0, 2.0, 2.0) - 1.0).abs() < 1e-6);
    assert!(triangle_filter(1.0, 0.0, 2.0, 2.0).abs() < 1e-6);
    assert!((gaussian_filter(0.0, 0.0, 2.0, 2.0) - 1.0).abs() < 1e-6);
    assert!(gaussian_filter(1.0, 1.0, 2.0, 2.0) < 1.0);
    assert!((PixelFilter::from_name("gaussian").eval(0.0, 0.0, 2.0, 2.0) - 1.0).abs() < 1e-6);
}

#[test]
fn render_primitives_sphere_rib() {
    let dir = TempDir::new("sphere");
    let out_png = dir.path().join("sphere.png");
    let ctx = render_rib_with_rewrites(
        "primitives/sphere.rib",
        &[("sphere.png", out_png.display().to_string())],
        None,
        None,
    );

    assert_valid_png(&out_png);
    assert_has_non_black_pixels(&ctx);
    assert_eq!(ctx.stats().primitives_by_type[0], 1);
    assert!(ctx.stats().total_micropolygons > 0);
}

#[test]
fn render_shaders_matte_rib() {
    let dir = TempDir::new("matte");
    let out_png = dir.path().join("matte.png");
    let ctx = render_rib_with_rewrites(
        "shaders/matte.rib",
        &[("matte.png", out_png.display().to_string())],
        None,
        None,
    );

    assert_valid_png(&out_png);
    assert_has_non_black_pixels(&ctx);
}

#[test]
fn render_shaders_plastic_rib() {
    let dir = TempDir::new("plastic");
    let out_png = dir.path().join("plastic.png");
    let ctx = render_rib_with_rewrites(
        "shaders/plastic.rib",
        &[("plastic.png", out_png.display().to_string())],
        None,
        None,
    );

    assert_valid_png(&out_png);
    assert_has_non_black_pixels(&ctx);
}

#[test]
fn render_motion_blur_rib() {
    let dir = TempDir::new("motion_blur");
    let out_png = dir.path().join("motion_blur.png");
    let ctx = render_rib_with_rewrites(
        "motion/motion_blur.rib",
        &[("motion_blur.png", out_png.display().to_string())],
        None,
        None,
    );

    assert_valid_png(&out_png);
    assert_has_non_black_pixels(&ctx);
    assert!(ctx.stats().total_micropolygons > 0);
}

#[test]
fn render_shadow_two_pass_rib() {
    let dir = TempDir::new("shadow_two_pass");
    let shd_path = dir.path().join("shadowspotlight.shd");
    let out_png = dir.path().join("shadowspotlight.png");
    let shader_search = format!("BUILTIN:.:{}", shaders_dir().display());

    // Pass 1: generate shadow map (.shd)
    let _pass1 = render_rib_with_rewrites(
        "shadow/shadowspotlight_map.rib",
        &[(
            "tests/shadow/shadowspotlight.shd",
            shd_path.display().to_string(),
        )],
        Some(shader_search.clone()),
        None,
    );

    let sm = ShadowMap::read(&shd_path).expect("shadow map .shd readable");
    assert_eq!(sm.width, 512);
    assert_eq!(sm.height, 512);
    assert!(
        sm.depths.iter().any(|&z| z < 1e29),
        "shadow map should contain hit depths"
    );

    // Pass 2: render scene using SL shadowspotlight shader + shadow map
    let pass2 = render_rib_with_rewrites(
        "shadow/shadowspotlight.rib",
        &[
            ("shadowspotlight.png", out_png.display().to_string()),
            (
                "tests/shadow/shadowspotlight.shd",
                shd_path.display().to_string(),
            ),
        ],
        Some(shader_search),
        Some(format!(".:{}", dir.path().display())),
    );

    assert_valid_png(&out_png);
    assert_has_non_black_pixels(&pass2);
}

#[test]
fn render_displacement_bumpmatte_rib() {
    let dir = TempDir::new("displace");
    let out_png = dir.path().join("displace.png");
    let shader_search = format!("BUILTIN:.:{}", shaders_dir().display());

    let ctx = render_rib_with_rewrites(
        "shaders/displace.rib",
        &[("displace.png", out_png.display().to_string())],
        Some(shader_search),
        None,
    );

    assert_valid_png(&out_png);
    assert_has_non_black_pixels(&ctx);
}

#[test]
fn render_marble_slo_shader_with_params() {
    let dir = TempDir::new("marble");
    let out_png = dir.path().join("marble.png");
    let shader_search = format!("BUILTIN:.:{}", shaders_dir().display());

    let ctx = render_rib_with_rewrites(
        "shaders/marble.rib",
        &[("marble.png", out_png.display().to_string())],
        Some(shader_search),
        None,
    );

    assert_valid_png(&out_png);
    assert_has_non_black_pixels(&ctx);
}

#[test]
fn render_paintedplastic_texture_rib() {
    let dir = TempDir::new("texture");
    let out_png = dir.path().join("texture.png");
    let tex_search = format!(".:{}", workspace_root().display());

    let ctx = render_rib_with_rewrites(
        "textures/texture.rib",
        &[("texture.png", out_png.display().to_string())],
        None,
        Some(tex_search),
    );

    assert_valid_png(&out_png);
    assert_has_non_black_pixels(&ctx);
}

#[test]
fn render_holdout_matte_and_alpha_rib() {
    let dir = TempDir::new("matte_holdout");
    let out_png = dir.path().join("matte_holdout.png");
    let ctx = render_rib_with_rewrites(
        "shaders/matte_holdout.rib",
        &[("matte_holdout.png", out_png.display().to_string())],
        None,
        None,
    );

    assert_valid_png(&out_png);
    let img = ctx.image().expect("image");
    // Center pixel is covered by the hold-out matte sphere -> transparent (opacity = 0)
    let center_idx = (img.height / 2) * img.width + (img.width / 2);
    let center_op = img.opacities[center_idx];
    assert!(
        center_op.r < 0.05 && center_op.g < 0.05 && center_op.b < 0.05,
        "center hold-out matte pixel should be transparent, got {center_op:?}"
    );
}

#[test]
fn render_atmosphere_fog_and_depthcue_rib() {
    let dir = TempDir::new("atmosphere");
    let fog_png = dir.path().join("fog.png");
    let depthcue_png = dir.path().join("depthcue.png");

    let fog_ctx = render_rib_with_rewrites(
        "shaders/fog.rib",
        &[("fog.png", fog_png.display().to_string())],
        None,
        None,
    );
    assert_valid_png(&fog_png);
    assert_has_non_black_pixels(&fog_ctx);

    let dc_ctx = render_rib_with_rewrites(
        "shaders/depthcue.rib",
        &[("depthcue.png", depthcue_png.display().to_string())],
        None,
        None,
    );
    assert_valid_png(&depthcue_png);
    assert_has_non_black_pixels(&dc_ctx);
}

#[test]
fn render_teapot_retained_object_and_statistics_files() {
    let dir = TempDir::new("teapot_stats");
    let out_png = dir.path().join("teapot.png");
    let stats_txt = dir.path().join("stats.txt");
    let stats_json = dir.path().join("stats.json");

    let mut ctx = RiContext::new().with_verbose(2);
    ctx.begin(None);
    ctx.format(120, 100, 1.0);
    ctx.display(&out_png.display().to_string(), "file", "rgba");
    ctx.option(
        "statistics",
        &[
            Param::int("endofframe", 2),
            Param::string("filename", stats_txt.display().to_string()),
            Param::string("jsonfilename", stats_json.display().to_string()),
        ],
    );
    ctx.projection("perspective", &[Param::float("fov", 45.0)]);
    ctx.translate(0.0, 0.0, -8.0);
    ctx.world_begin();
    ctx.light_source(
        "distantlight",
        &[
            Param::float("intensity", 1.0),
            Param::point("from", rhayes_core::Vec3::new(1.0, 2.0, -1.0)),
        ],
    );

    let handle = ctx.object_begin();
    ctx.sphere(0.7, -0.7, 0.7, 360.0, &[]);
    ctx.object_end();

    ctx.attribute_begin();
    ctx.color(Color::new(0.8, 0.2, 0.2));
    ctx.translate(-1.2, 0.0, 0.0);
    ctx.object_instance(handle);
    ctx.attribute_end();

    ctx.attribute_begin();
    ctx.color(Color::new(0.2, 0.8, 0.2));
    ctx.translate(1.2, 0.0, 0.0);
    ctx.object_instance(handle);
    ctx.attribute_end();

    ctx.attribute_begin();
    ctx.color(Color::new(0.6, 0.6, 0.8));
    ctx.translate(0.0, -1.5, 0.0);
    ctx.rotate(-90.0, 1.0, 0.0, 0.0);
    ctx.scale(0.5, 0.5, 0.5);
    ctx.geometry("teapot", &[]);
    ctx.attribute_end();

    ctx.world_end();
    ctx.end();

    assert_valid_png(&out_png);
    assert_has_non_black_pixels(&ctx);
    assert_eq!(ctx.stats().primitives_by_type[0], 2);
    assert_eq!(ctx.stats().primitives_by_type[5], 28);

    let txt = fs::read_to_string(&stats_txt).expect("stats.txt");
    assert!(txt.contains("Rendering Statistics"));
    assert!(txt.contains("Patch (bicubic)"));

    let json = fs::read_to_string(&stats_json).expect("stats.json");
    assert!(json.contains("\"primitives_total\": 30"));
    assert!(json.contains("\"Patch (bicubic)\": 28"));
}
