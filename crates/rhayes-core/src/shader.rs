//! Shader execution context, transform context, light representation, and built-in shaders.

use crate::color::Color;
use crate::math::{Mat4, Vec3};
use crate::primvar::PrimVar;
use crate::shadow::ShadowMap;
use crate::texture::Texture;
use std::sync::Arc;

/// Named user coordinate system saved via `RiCoordinateSystem`.
#[derive(Debug, Clone)]
pub struct NamedCoordSys {
    /// Coordinate system name.
    pub name: String,
    /// Object-to-world matrix when saved.
    pub matrix: Mat4,
}

/// Coordinate space transforms available to shaders during execution.
#[derive(Debug, Clone)]
pub struct TransformContext {
    /// World-to-camera (view) matrix.
    pub world_to_camera: Mat4,
    /// Camera-to-world matrix.
    pub camera_to_world: Mat4,
    /// Object-to-world (model) matrix.
    pub object_to_world: Mat4,
    /// World-to-object matrix.
    pub world_to_object: Mat4,
    /// Shader-to-world matrix (CTM when shader was bound).
    pub shader_to_world: Mat4,
    /// Camera-to-screen (projection) matrix.
    pub camera_to_screen: Mat4,
    /// Named user coordinate systems.
    pub named_systems: Vec<NamedCoordSys>,
    /// Render X resolution.
    pub xres: i32,
    /// Render Y resolution.
    pub yres: i32,
    /// Near clipping plane.
    pub near_clip: f32,
    /// Far clipping plane.
    pub far_clip: f32,
}

impl Default for TransformContext {
    fn default() -> Self {
        Self {
            world_to_camera: Mat4::identity(),
            camera_to_world: Mat4::identity(),
            object_to_world: Mat4::identity(),
            world_to_object: Mat4::identity(),
            shader_to_world: Mat4::identity(),
            camera_to_screen: Mat4::identity(),
            named_systems: Vec::new(),
            xres: 640,
            yres: 480,
            near_clip: 0.1,
            far_clip: 1000.0,
        }
    }
}

/// Callback interface for evaluating a custom (VM) light shader.
pub trait LightShaderCallback: Send + Sync {
    /// Evaluate the light shader given `ctx` (reads `Ps`, `N`, `P_world`, `transform_ctx`, writes `L_out`, `Cl_out`).
    fn evaluate(&self, ctx: &mut ShaderContext<'_>);
}

/// Light source evaluated by built-in shaders and the RSL VM.
#[derive(Clone)]
pub struct Light {
    /// Light type name (`"ambientlight"`, `"pointlight"`, `"distantlight"`, `"spotlight"`, or custom).
    pub light_type: String,
    /// Light position in camera space.
    pub position: Vec3,
    /// Light direction in camera space (normalized).
    pub direction: Vec3,
    /// Light RGB color.
    pub color: Color,
    /// Light intensity multiplier.
    pub intensity: f32,
    /// Transform when light was created.
    pub transform: Mat4,
    /// Spotlight inner cone angle (radians).
    pub coneangle: f32,
    /// Spotlight penumbra delta angle (radians).
    pub conedeltaangle: f32,
    /// Spotlight beam distribution exponent.
    pub beamdistribution: f32,
    /// Optional shadow map.
    pub shadowmap: Option<Arc<ShadowMap>>,
    /// PCF sample count.
    pub shadow_samples: i32,
    /// Shadow depth bias.
    pub shadow_bias: f32,
    /// Shadow blur filter size in pixels.
    pub shadow_blur: f32,
    /// Optional RSL VM light shader evaluator.
    pub light_shader: Option<Arc<dyn LightShaderCallback>>,
}

impl std::fmt::Debug for Light {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Light")
            .field("light_type", &self.light_type)
            .field("position", &self.position)
            .field("direction", &self.direction)
            .field("color", &self.color)
            .field("intensity", &self.intensity)
            .field("has_shadowmap", &self.shadowmap.is_some())
            .field("has_light_shader", &self.light_shader.is_some())
            .finish_non_exhaustive()
    }
}

/// Per-vertex shading state passed to surface, displacement, volume, and light shaders.
pub struct ShaderContext<'a> {
    /// Surface position in camera space.
    pub p: Vec3,
    /// Surface position in world space (for shadow lookup).
    pub p_world: Vec3,
    /// Surface normal in camera space.
    pub n: Vec3,
    /// Incident vector (camera -> point).
    pub i: Vec3,
    /// Surface color (`Cs`).
    pub cs: Color,
    /// Surface opacity (`Os`).
    pub os: Color,
    /// Texture `u`/`s` coordinate.
    pub u: f32,
    /// Texture `v`/`t` coordinate.
    pub v: f32,
    /// Derivative `du`/`ds`.
    pub du: f32,
    /// Derivative `dv`/`dt`.
    pub dv: f32,
    /// Output incident color (`Ci`, premultiplied).
    pub ci: Color,
    /// Output incident opacity (`Oi`).
    pub oi: Color,
    /// Active light list.
    pub lights: &'a [Light],
    /// Grid identifier for diagnostic shaders.
    pub grid_id: usize,
    /// Vertex index within current grid.
    pub vertex_index: usize,
    /// User-defined primitive variables on the current grid.
    pub primvars: &'a [PrimVar],
    /// Surface point being illuminated (input for light shaders).
    pub ps: Vec3,
    /// Light direction output (from light shaders).
    pub l_out: Vec3,
    /// Light color output (from light shaders).
    pub cl_out: Color,
    /// Coordinate space transforms.
    pub transform_ctx: Option<&'a TransformContext>,
    /// Displaced grid positions for `calculatenormal()`.
    pub displaced_grid: Option<&'a [Vec3]>,
    /// Grid width/height (`N` for `N x N` grid) for `calculatenormal()`.
    pub displaced_grid_size: usize,
}

impl ShaderContext<'_> {
    /// Create a default zeroed shader context with empty lights and primvars.
    pub fn empty() -> Self {
        Self {
            p: Vec3::ZERO,
            p_world: Vec3::ZERO,
            n: Vec3::new(0.0, 0.0, 1.0),
            i: Vec3::new(0.0, 0.0, 1.0),
            cs: Color::WHITE,
            os: Color::WHITE,
            u: 0.0,
            v: 0.0,
            du: 0.0,
            dv: 0.0,
            ci: Color::BLACK,
            oi: Color::WHITE,
            lights: &[],
            grid_id: 0,
            vertex_index: 0,
            primvars: &[],
            ps: Vec3::ZERO,
            l_out: Vec3::ZERO,
            cl_out: Color::BLACK,
            transform_ctx: None,
            displaced_grid: None,
            displaced_grid_size: 0,
        }
    }

    /// Look up a primvar by name.
    pub fn get_primvar(&self, name: &str) -> Option<&PrimVar> {
        self.primvars.iter().find(|pv| pv.name == name)
    }
}

/// Parameters for built-in `matte` surface shader.
#[derive(Debug, Clone, Copy)]
pub struct MatteParams {
    /// Ambient coefficient.
    pub ka: f32,
    /// Diffuse coefficient.
    pub kd: f32,
}

impl Default for MatteParams {
    fn default() -> Self {
        Self { ka: 1.0, kd: 1.0 }
    }
}

/// Parameters for built-in `plastic` surface shader.
#[derive(Debug, Clone, Copy)]
pub struct PlasticParams {
    /// Ambient coefficient.
    pub ka: f32,
    /// Diffuse coefficient.
    pub kd: f32,
    /// Specular coefficient.
    pub ks: f32,
    /// Surface roughness.
    pub roughness: f32,
    /// Specular highlight color.
    pub specular_color: Color,
}

impl Default for PlasticParams {
    fn default() -> Self {
        Self {
            ka: 1.0,
            kd: 0.5,
            ks: 0.5,
            roughness: 0.1,
            specular_color: Color::WHITE,
        }
    }
}

/// Parameters for built-in `metal` surface shader.
#[derive(Debug, Clone, Copy)]
pub struct MetalParams {
    /// Ambient coefficient.
    pub ka: f32,
    /// Specular coefficient.
    pub ks: f32,
    /// Surface roughness.
    pub roughness: f32,
}

impl Default for MetalParams {
    fn default() -> Self {
        Self {
            ka: 1.0,
            ks: 1.0,
            roughness: 0.1,
        }
    }
}

/// Parameters for built-in `paintedplastic` surface shader.
#[derive(Debug, Clone)]
pub struct PaintedPlasticParams {
    /// Ambient coefficient.
    pub ka: f32,
    /// Diffuse coefficient.
    pub kd: f32,
    /// Specular coefficient.
    pub ks: f32,
    /// Surface roughness.
    pub roughness: f32,
    /// Specular highlight color.
    pub specular_color: Color,
    /// Texture path.
    pub texturename: String,
    /// Cached loaded texture.
    pub texture: Option<Arc<Texture>>,
}

impl Default for PaintedPlasticParams {
    fn default() -> Self {
        Self {
            ka: 1.0,
            kd: 0.5,
            ks: 0.5,
            roughness: 0.1,
            specular_color: Color::WHITE,
            texturename: String::new(),
            texture: None,
        }
    }
}

/// Parameters for built-in `shinymetal` surface shader.
#[derive(Debug, Clone)]
pub struct ShinyMetalParams {
    /// Ambient coefficient.
    pub ka: f32,
    /// Specular coefficient.
    pub ks: f32,
    /// Reflection coefficient.
    pub kr: f32,
    /// Surface roughness.
    pub roughness: f32,
    /// Environment map name (placeholder).
    pub texturename: String,
}

impl Default for ShinyMetalParams {
    fn default() -> Self {
        Self {
            ka: 1.0,
            ks: 1.0,
            kr: 0.5,
            roughness: 0.1,
            texturename: String::new(),
        }
    }
}

/// Parameters for built-in `depthcue` atmosphere shader.
#[derive(Debug, Clone, Copy)]
pub struct DepthcueParams {
    /// Distance where fade starts.
    pub mindistance: f32,
    /// Distance where fade completes.
    pub maxdistance: f32,
    /// Background color.
    pub background: Color,
}

impl Default for DepthcueParams {
    fn default() -> Self {
        Self {
            mindistance: 0.0,
            maxdistance: 1.0,
            background: Color::BLACK,
        }
    }
}

/// Parameters for built-in `fog` atmosphere shader.
#[derive(Debug, Clone, Copy)]
pub struct FogParams {
    /// Extinction distance.
    pub distance: f32,
    /// Background color.
    pub background: Color,
}

impl Default for FogParams {
    fn default() -> Self {
        Self {
            distance: 1.0,
            background: Color::BLACK,
        }
    }
}

fn calculate_lights(ctx: &ShaderContext<'_>, roughness: f32) -> (Color, Color, Color) {
    let mut ambient = Color::BLACK;
    let mut diff = Color::BLACK;
    let mut spec = Color::BLACK;

    if ctx.lights.is_empty() {
        return (ambient, diff, spec);
    }

    let v = (ctx.i * -1.0).normalize();
    let nn = ctx.n.normalize();

    for l in ctx.lights {
        let lc = l.color * l.intensity;

        if l.light_type.starts_with('a') {
            if let Some(shader) = &l.light_shader {
                let mut lctx = ShaderContext::empty();
                lctx.ps = ctx.p;
                lctx.n = ctx.n;
                shader.evaluate(&mut lctx);
                ambient += lctx.cl_out;
            } else {
                ambient += lc;
            }
            continue;
        }

        let (dir_l, light_cl) = if let Some(shader) = &l.light_shader {
            let mut lctx = ShaderContext::empty();
            lctx.ps = ctx.p;
            lctx.n = ctx.n;
            lctx.p_world = ctx.p_world;
            lctx.transform_ctx = ctx.transform_ctx;
            shader.evaluate(&mut lctx);

            let llen2 = lctx.l_out.length_sq();
            if llen2 < 1e-24 {
                continue;
            }
            let inv_len = 1.0 / llen2.sqrt();
            (lctx.l_out * -inv_len, lctx.cl_out)
        } else {
            let mut attenuation = 1.0_f32;
            let dir_l = if l.light_type.starts_with('d') {
                l.direction
            } else if l.light_type.starts_with('s') {
                let to_light = l.position - ctx.p;
                let dist2 = to_light.length_sq();
                if dist2 < 1e-12 {
                    continue;
                }
                let dl = to_light * (1.0 / dist2.sqrt());
                attenuation /= dist2;

                let cos_angle = l.direction.dot(dl).clamp(-1.0, 1.0);
                let angle = cos_angle.acos();
                let inner = l.coneangle;
                let outer = l.coneangle + l.conedeltaangle;

                if angle > outer {
                    attenuation = 0.0;
                } else if angle > inner {
                    let t = (angle - inner) / (outer - inner);
                    let cone_atten = 1.0 - t;
                    attenuation *= cone_atten * cone_atten;
                }

                if attenuation > 0.0 && l.beamdistribution > 0.0 {
                    attenuation *= cos_angle.max(0.0).powf(l.beamdistribution);
                }
                dl
            } else {
                let to_light = l.position - ctx.p;
                let dist2 = to_light.length_sq();
                if dist2 < 1e-12 {
                    continue;
                }
                let dl = to_light * (1.0 / dist2.sqrt());
                attenuation /= dist2;
                dl
            };

            let mut shadow_factor = 0.0_f32;
            if let Some(sm) = &l.shadowmap
                && attenuation > 0.0
                && sm.in_frustum(ctx.p_world)
            {
                shadow_factor =
                    sm.pcf_lookup(ctx.p_world, l.shadow_samples, l.shadow_bias, l.shadow_blur);
            }

            attenuation *= 1.0 - shadow_factor;
            if attenuation <= 0.0 {
                continue;
            }
            (dir_l, lc * attenuation)
        };

        let n_dot_l = nn.dot(dir_l);
        if n_dot_l > 0.0 {
            diff += light_cl * n_dot_l;
            if roughness > 0.0 {
                let r = nn * (2.0 * n_dot_l) - dir_l;
                let r_dot_v = r.dot(v);
                if r_dot_v > 0.0 {
                    let s = r_dot_v.powf(1.0 / roughness);
                    spec += light_cl * s;
                }
            }
        }
    }

    (ambient, diff, spec)
}

fn faceforward_normal(ctx: &mut ShaderContext<'_>) {
    let mut nf = ctx.n.normalize();
    if nf.dot(ctx.i) > 0.0 {
        nf = nf * -1.0;
    }
    ctx.n = nf;
}

fn default_ambient(ambient: Color) -> Color {
    if ambient.r == 0.0 && ambient.g == 0.0 && ambient.b == 0.0 {
        Color::new(0.2, 0.2, 0.2)
    } else {
        ambient
    }
}

/// Built-in `constant` surface shader.
pub fn shader_surface_constant(ctx: &mut ShaderContext<'_>) {
    ctx.oi = ctx.os;
    ctx.ci = ctx.cs * ctx.oi;
}

/// Built-in `matte` surface shader.
pub fn shader_surface_matte(ctx: &mut ShaderContext<'_>, params: &MatteParams) {
    faceforward_normal(ctx);
    let (ambient, diffuse, _) = calculate_lights(ctx, 0.0);
    let ambient = default_ambient(ambient);
    let final_c = ctx.cs * (ambient * params.ka + diffuse * params.kd);
    ctx.oi = ctx.os;
    ctx.ci = final_c * ctx.oi;
}

/// Built-in `plastic` surface shader.
pub fn shader_surface_plastic(ctx: &mut ShaderContext<'_>, params: &PlasticParams) {
    faceforward_normal(ctx);
    let (ambient, diff, spec) = calculate_lights(ctx, params.roughness);
    let ambient = default_ambient(ambient);
    let final_c = ctx.cs * (ambient * params.ka + diff * params.kd)
        + params.specular_color * (spec * params.ks);
    ctx.oi = ctx.os;
    ctx.ci = final_c * ctx.oi;
}

/// Built-in `metal` surface shader.
pub fn shader_surface_metal(ctx: &mut ShaderContext<'_>, params: &MetalParams) {
    faceforward_normal(ctx);
    let (ambient, _, spec) = calculate_lights(ctx, params.roughness);
    let ambient = default_ambient(ambient);
    let final_c = ctx.cs * (ambient * params.ka + spec * params.ks);
    ctx.oi = ctx.os;
    ctx.ci = final_c * ctx.oi;
}

/// Built-in `paintedplastic` surface shader.
pub fn shader_surface_paintedplastic(ctx: &mut ShaderContext<'_>, params: &PaintedPlasticParams) {
    faceforward_normal(ctx);
    let surface_color = if let Some(tex) = &params.texture {
        tex.sample(ctx.u, ctx.v, ctx.du, ctx.dv)
    } else {
        ctx.cs
    };
    let (ambient, diff, spec) = calculate_lights(ctx, params.roughness);
    let ambient = default_ambient(ambient);
    let final_c = surface_color * (ambient * params.ka + diff * params.kd)
        + params.specular_color * (spec * params.ks);
    ctx.oi = ctx.os;
    ctx.ci = final_c * ctx.oi;
}

/// Built-in `shinymetal` surface shader.
pub fn shader_surface_shinymetal(ctx: &mut ShaderContext<'_>, params: &ShinyMetalParams) {
    faceforward_normal(ctx);
    let (ambient, _, spec) = calculate_lights(ctx, params.roughness);
    let ambient = default_ambient(ambient);

    let v = (ctx.i * -1.0).normalize();
    let nn = ctx.n.normalize();
    let n_dot_v = nn.dot(v).max(0.0);
    let fresnel = 0.9 + 0.1 * (1.0 - n_dot_v).powf(5.0);

    let t = (1.0 - n_dot_v) * (1.0 - n_dot_v);
    let sky = Color::new(0.6, 0.7, 0.9);
    let reflection = ctx.cs * (1.0 - t) + sky * t;

    let final_c =
        ctx.cs * (ambient * params.ka + spec * params.ks) + reflection * (params.kr * fresnel);
    ctx.oi = ctx.os;
    ctx.ci = final_c * ctx.oi;
}

fn hash_id(id: usize) -> u32 {
    let mut val = id as u64;
    val = ((val >> 16) ^ val).wrapping_mul(0x45d_9f3b);
    val = ((val >> 16) ^ val).wrapping_mul(0x45d_9f3b);
    val = (val >> 16) ^ val;
    val as u32
}

fn hash_to_color(hash: u32) -> Color {
    Color::new(
        ((hash) & 0xff) as f32 / 255.0,
        ((hash >> 8) & 0xff) as f32 / 255.0,
        ((hash >> 16) & 0xff) as f32 / 255.0,
    )
}

/// Diagnostic `randomgrid` surface shader.
pub fn shader_surface_randomgrid(ctx: &mut ShaderContext<'_>) {
    let color = hash_to_color(hash_id(ctx.grid_id));
    ctx.oi = ctx.os;
    ctx.ci = color * ctx.oi;
}

/// Diagnostic `random` surface shader.
pub fn shader_surface_random(ctx: &mut ShaderContext<'_>) {
    let hash = hash_id(ctx.grid_id) ^ (ctx.vertex_index as u32).wrapping_mul(2_654_435_761);
    let color = hash_to_color(hash);
    ctx.oi = ctx.os;
    ctx.ci = color * ctx.oi;
}

/// Built-in `depthcue` atmosphere shader.
pub fn shader_atmosphere_depthcue(ctx: &mut ShaderContext<'_>, params: &DepthcueParams) {
    let depth = ctx.p.z;
    let range = params.maxdistance - params.mindistance;
    let f = if range > 0.0 {
        ((depth - params.mindistance) / range).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ci = Color::new(
        if ctx.oi.r > 1e-6 {
            ctx.ci.r / ctx.oi.r
        } else {
            0.0
        },
        if ctx.oi.g > 1e-6 {
            ctx.ci.g / ctx.oi.g
        } else {
            0.0
        },
        if ctx.oi.b > 1e-6 {
            ctx.ci.b / ctx.oi.b
        } else {
            0.0
        },
    );
    let blended = ci * (1.0 - f) + params.background * f;
    ctx.ci = blended * ctx.oi;
}

/// Built-in `fog` atmosphere shader.
pub fn shader_atmosphere_fog(ctx: &mut ShaderContext<'_>, params: &FogParams) {
    let depth = ctx.p.z;
    let f = if params.distance > 0.0 {
        (1.0 - (-depth / params.distance).exp()).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ci = Color::new(
        if ctx.oi.r > 1e-6 {
            ctx.ci.r / ctx.oi.r
        } else {
            0.0
        },
        if ctx.oi.g > 1e-6 {
            ctx.ci.g / ctx.oi.g
        } else {
            0.0
        },
        if ctx.oi.b > 1e-6 {
            ctx.ci.b / ctx.oi.b
        } else {
            0.0
        },
    );
    let blended = ci * (1.0 - f) + params.background * f;
    ctx.ci = blended * ctx.oi;
}
