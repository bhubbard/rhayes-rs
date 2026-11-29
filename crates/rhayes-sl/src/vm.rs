//! Shading Language Virtual Machine (VM) and shader instance runtime.

use crate::opcodes::{
    MAX_CALL_DEPTH, Opcode, ParamType, R_CI, R_CL, R_CS, R_DU, R_DV, R_E, R_I, R_L, R_N, R_NG,
    R_OI, R_OS, R_P, R_PS, R_PW, R_S, R_T, R_U, R_V, ShaderType, decode_dst, decode_flags,
    decode_op, decode_src1, decode_src2,
};
use rhayes_core::noise;
use rhayes_core::shader::{Light, LightShaderCallback, ShaderContext, TransformContext};
use rhayes_core::{Color, Mat4, ShadowMap, Texture, TextureFormat, Vec3};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

/// Metadata for a single shader parameter in a compiled [`SLProgram`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamInfo {
    /// Parameter name.
    pub name: String,
    /// Parameter type tag.
    pub ty: ParamType,
    /// First register index assigned to this parameter.
    pub reg: usize,
    /// Index into `const_pool` (for numeric types) or `string_table` (for `String`).
    pub default_idx: usize,
    /// Number of float components (`1` for float, `3` for tuple, `0` for string).
    pub num_components: usize,
}

/// Compiled RSL bytecode program shared across shader instances.
#[derive(Debug, Clone)]
pub struct SLProgram {
    /// 64-bit bytecode instruction words.
    pub code: Vec<u64>,
    /// Float constant pool referenced by `FConst`, `VConst`, and numeric param defaults.
    pub const_pool: Vec<f32>,
    /// String table for texture/shadow/space/printf literals and string param defaults.
    pub string_table: Vec<String>,
    /// Total number of scalar float registers required.
    pub num_regs: usize,
    /// Shader kind (`Surface`, `Light`, `Displacement`, or `Volume`).
    pub shader_type: ShaderType,
    /// Shader name.
    pub shader_name: String,
    /// Parameter declarations in source order.
    pub params: Vec<ParamInfo>,
}

impl SLProgram {
    /// Construct an empty program with default metadata.
    pub fn new(shader_type: ShaderType, shader_name: impl Into<String>) -> Self {
        Self {
            code: Vec::new(),
            const_pool: Vec::new(),
            string_table: Vec::new(),
            num_regs: crate::opcodes::R_PARAMS_START as usize,
            shader_type,
            shader_name: shader_name.into(),
            params: Vec::new(),
        }
    }
}

/// Callback type for search-path-aware texture loading.
pub type TextureLoadCallback =
    Box<dyn Fn(&str, TextureFormat) -> Option<Arc<Texture>> + Send + Sync>;

/// Callback type for search-path-aware shadow map loading.
pub type ShadowReadCallback = Box<dyn Fn(&str) -> Option<Arc<ShadowMap>> + Send + Sync>;

/// Optional resource-loading callbacks supplied by the renderer (`rhayes-ri`).
#[derive(Default)]
pub struct VmCallbacks {
    /// Custom texture loader (falls back to [`Texture::load`] if `None`).
    pub texture_load: Option<TextureLoadCallback>,
    /// Custom shadow map reader (falls back to [`ShadowMap::read`] if `None`).
    pub shadow_read: Option<ShadowReadCallback>,
}

impl std::fmt::Debug for VmCallbacks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmCallbacks")
            .field("has_texture_load", &self.texture_load.is_some())
            .field("has_shadow_read", &self.shadow_read.is_some())
            .finish()
    }
}

#[derive(Clone, Default)]
enum CachedResource {
    #[default]
    Unloaded,
    Failed,
    Texture(Arc<Texture>),
    Shadow(Arc<ShadowMap>),
}

/// Per-instance shader holding overridden parameter values and lazy texture/shadow caches.
pub struct SLShader {
    program: Arc<SLProgram>,
    param_values: Vec<f32>,
    string_overrides: Vec<Option<String>>,
    cache: Mutex<Vec<CachedResource>>,
    default_callbacks: Option<Arc<VmCallbacks>>,
}

impl std::fmt::Debug for SLShader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SLShader")
            .field("shader_name", &self.program.shader_name)
            .field("shader_type", &self.program.shader_type)
            .field("num_params", &self.program.params.len())
            .finish_non_exhaustive()
    }
}

impl SLShader {
    /// Create a new shader instance initialized with compiled parameter defaults.
    pub fn new(program: Arc<SLProgram>) -> Self {
        let total_floats: usize = program.params.iter().map(|p| p.num_components).sum();
        let mut param_values = vec![0.0_f32; total_floats];
        let mut offset = 0;
        for p in &program.params {
            for c in 0..p.num_components {
                if let Some(&val) = program.const_pool.get(p.default_idx + c) {
                    param_values[offset + c] = val;
                }
            }
            offset += p.num_components;
        }
        let cache_len = program.string_table.len();
        Self {
            program,
            param_values,
            string_overrides: Vec::new(),
            cache: Mutex::new(vec![CachedResource::Unloaded; cache_len]),
            default_callbacks: None,
        }
    }

    /// Borrow the underlying compiled [`SLProgram`].
    pub fn program(&self) -> &SLProgram {
        &self.program
    }

    /// Attach default resource-loading callbacks (used by [`LightShaderCallback`]).
    pub fn set_callbacks(&mut self, callbacks: Arc<VmCallbacks>) {
        self.default_callbacks = Some(callbacks);
    }

    /// Pre-populate the texture cache slot for `string_idx` (useful in tests).
    pub fn inject_texture(&self, str_idx: usize, texture: Arc<Texture>) {
        let mut cache = self.cache.lock().expect("shader resource cache poisoned");
        if str_idx < cache.len() {
            cache[str_idx] = CachedResource::Texture(texture);
        }
    }

    /// Override a numeric or tuple shader parameter by name.
    ///
    /// Returns `true` on success, or `false` if the parameter was not found or is a `string`.
    pub fn set_param(&mut self, name: &str, values: &[f32]) -> bool {
        let mut offset = 0;
        for p in &self.program.params {
            if p.name == name {
                if p.ty == ParamType::String {
                    return false;
                }
                let count = values.len().min(p.num_components);
                self.param_values[offset..offset + count].copy_from_slice(&values[..count]);
                return true;
            }
            offset += p.num_components;
        }
        false
    }

    /// Override a `string` shader parameter by name.
    ///
    /// Returns `true` on success, or `false` if no matching `string` parameter exists.
    pub fn set_string_param(&mut self, name: &str, value: &str) -> bool {
        for p in &self.program.params {
            if p.ty != ParamType::String || p.name != name {
                continue;
            }
            let str_idx = p.default_idx;
            if self.string_overrides.is_empty() && !self.program.string_table.is_empty() {
                self.string_overrides
                    .resize(self.program.string_table.len(), None);
            }
            if str_idx >= self.string_overrides.len() {
                return false;
            }
            self.string_overrides[str_idx] = if value.is_empty() {
                None
            } else {
                Some(value.to_string())
            };
            let mut cache = self.cache.lock().expect("shader resource cache poisoned");
            if str_idx < cache.len() {
                cache[str_idx] = CachedResource::Unloaded;
            }
            return true;
        }
        false
    }

    fn resolve_string(&self, str_idx: usize) -> &str {
        if let Some(Some(ov)) = self.string_overrides.get(str_idx) {
            return ov.as_str();
        }
        self.program
            .string_table
            .get(str_idx)
            .map_or("", String::as_str)
    }

    fn get_texture(
        &self,
        str_idx: usize,
        name: &str,
        callbacks: Option<&VmCallbacks>,
    ) -> Option<Arc<Texture>> {
        if name.is_empty() {
            return None;
        }
        {
            let cache = self.cache.lock().expect("shader resource cache poisoned");
            match cache.get(str_idx) {
                Some(CachedResource::Texture(tex)) => return Some(Arc::clone(tex)),
                Some(CachedResource::Unloaded) => {}
                _ => return None,
            }
        }

        let loaded = if let Some(cb) = callbacks.and_then(|c| c.texture_load.as_ref()) {
            cb(name, TextureFormat::Rgb)
        } else {
            Texture::load(name, TextureFormat::Rgb).ok().map(Arc::new)
        };

        let mut cache = self.cache.lock().expect("shader resource cache poisoned");
        if str_idx < cache.len() {
            cache[str_idx] = match &loaded {
                Some(tex) => CachedResource::Texture(Arc::clone(tex)),
                None => CachedResource::Failed,
            };
        }
        loaded
    }

    fn get_shadowmap(
        &self,
        str_idx: usize,
        name: &str,
        callbacks: Option<&VmCallbacks>,
    ) -> Option<Arc<ShadowMap>> {
        if name.is_empty() {
            return None;
        }
        {
            let cache = self.cache.lock().expect("shader resource cache poisoned");
            match cache.get(str_idx) {
                Some(CachedResource::Shadow(sm)) => return Some(Arc::clone(sm)),
                Some(CachedResource::Unloaded) => {}
                _ => return None,
            }
        }

        let loaded = if let Some(cb) = callbacks.and_then(|c| c.shadow_read.as_ref()) {
            cb(name)
        } else {
            ShadowMap::read(name).ok().map(Arc::new)
        };

        let mut cache = self.cache.lock().expect("shader resource cache poisoned");
        if str_idx < cache.len() {
            cache[str_idx] = match &loaded {
                Some(sm) => CachedResource::Shadow(Arc::clone(sm)),
                None => CachedResource::Failed,
            };
        }
        loaded
    }

    /// Execute the shader for a single shading point.
    pub fn exec(&self, ctx: &mut ShaderContext<'_>, callbacks: Option<&VmCallbacks>) {
        let prog = &self.program;
        let num_regs = prog.num_regs.max(crate::opcodes::R_PARAMS_START as usize);
        let mut regs = vec![0.0_f32; num_regs];

        // Load built-in globals from ShaderContext
        write_vec3(&mut regs, R_P as usize, ctx.p);
        write_vec3(&mut regs, R_N as usize, ctx.n);
        write_vec3(&mut regs, R_NG as usize, ctx.n);
        write_vec3(&mut regs, R_I as usize, ctx.i);
        write_vec3(&mut regs, R_E as usize, Vec3::ZERO);
        write_color(&mut regs, R_CS as usize, ctx.cs);
        write_color(&mut regs, R_OS as usize, ctx.os);

        if prog.shader_type == ShaderType::Volume {
            write_color(&mut regs, R_CI as usize, ctx.ci);
            write_color(&mut regs, R_OI as usize, ctx.oi);
        } else {
            write_color(&mut regs, R_CI as usize, Color::BLACK);
            write_color(&mut regs, R_OI as usize, Color::WHITE);
        }

        regs[R_S as usize] = ctx.u;
        regs[R_T as usize] = ctx.v;
        regs[R_U as usize] = ctx.u;
        regs[R_V as usize] = ctx.v;
        regs[R_DU as usize] = ctx.du;
        regs[R_DV as usize] = ctx.dv;
        write_vec3(&mut regs, R_PW as usize, ctx.p_world);
        write_vec3(&mut regs, R_PS as usize, ctx.ps);

        // Load shader instance parameters
        let mut offset = 0;
        for p in &prog.params {
            for c in 0..p.num_components {
                if p.reg + c < regs.len() && offset + c < self.param_values.len() {
                    regs[p.reg + c] = self.param_values[offset + c];
                }
            }
            offset += p.num_components;
        }

        let effective_cb = callbacks.or(self.default_callbacks.as_deref());
        let mut state = ExecState {
            regs: &mut regs,
            pc: 0,
            call_stack: Vec::with_capacity(MAX_CALL_DEPTH),
            current_light: 0,
            shader_ctx: ctx,
            shader: Some(self),
            callbacks: effective_cb,
        };

        vm_execute_inner(prog, &mut state);

        // Write back outputs
        ctx.ci = read_color(&regs, R_CI as usize);
        ctx.oi = read_color(&regs, R_OI as usize);
        ctx.p = read_vec3(&regs, R_P as usize);
        ctx.n = read_vec3(&regs, R_N as usize);

        if prog.shader_type == ShaderType::Light {
            ctx.l_out = read_vec3(&regs, R_L as usize);
            ctx.cl_out = read_color(&regs, R_CL as usize);
        }
    }
}

impl LightShaderCallback for SLShader {
    fn evaluate(&self, ctx: &mut ShaderContext<'_>) {
        self.exec(ctx, None);
    }
}

struct ExecState<'a, 'ctx> {
    regs: &'a mut [f32],
    pc: usize,
    call_stack: Vec<usize>,
    current_light: usize,
    shader_ctx: &'a ShaderContext<'ctx>,
    shader: Option<&'a SLShader>,
    callbacks: Option<&'a VmCallbacks>,
}

#[inline]
fn read_vec3(regs: &[f32], base: usize) -> Vec3 {
    Vec3::new(regs[base], regs[base + 1], regs[base + 2])
}

#[inline]
fn write_vec3(regs: &mut [f32], base: usize, v: Vec3) {
    regs[base] = v.x;
    regs[base + 1] = v.y;
    regs[base + 2] = v.z;
}

#[inline]
fn read_color(regs: &[f32], base: usize) -> Color {
    Color::new(regs[base], regs[base + 1], regs[base + 2])
}

#[inline]
fn write_color(regs: &mut [f32], base: usize, c: Color) {
    regs[base] = c.r;
    regs[base + 1] = c.g;
    regs[base + 2] = c.b;
}

fn evaluate_light(
    light: &Light,
    regs: &[f32],
    ctx: &ShaderContext<'_>,
) -> Option<([f32; 3], [f32; 3])> {
    let lc_r = light.color.r * light.intensity;
    let lc_g = light.color.g * light.intensity;
    let lc_b = light.color.b * light.intensity;

    if light.light_type.starts_with('a') {
        return None;
    }

    let p = read_vec3(regs, R_P as usize);
    let mut attenuation = 1.0_f32;

    let (lx, ly, lz) = if light.light_type.starts_with('d') {
        (light.direction.x, light.direction.y, light.direction.z)
    } else {
        let d = light.position - p;
        let len = d.length();
        if len < 1e-12 {
            return None;
        }
        let inv = 1.0 / len;
        let lx = d.x * inv;
        let ly = d.y * inv;
        let lz = d.z * inv;
        attenuation /= len * len;

        if light.light_type.starts_with('s') {
            let cos_angle =
                (light.direction.x * lx + light.direction.y * ly + light.direction.z * lz)
                    .clamp(-1.0, 1.0);
            let angle = cos_angle.acos();
            let inner = light.coneangle;
            let outer = light.coneangle + light.conedeltaangle;

            if angle > outer {
                attenuation = 0.0;
            } else if angle > inner {
                let t = (angle - inner) / (outer - inner);
                let cone_atten = 1.0 - t;
                attenuation *= cone_atten * cone_atten;
            }

            if attenuation > 0.0 && light.beamdistribution > 0.0 {
                attenuation *= cos_angle.max(0.0).powf(light.beamdistribution);
            }
        }

        (lx, ly, lz)
    };

    if attenuation <= 0.0 {
        return None;
    }

    if let Some(sm) = &light.shadowmap
        && sm.in_frustum(ctx.p_world)
    {
        let sf = sm.pcf_lookup(
            ctx.p_world,
            light.shadow_samples,
            light.shadow_bias,
            light.shadow_blur,
        );
        attenuation *= 1.0 - sf;
    }

    if attenuation <= 0.0 {
        return None;
    }

    let n = read_vec3(regs, R_N as usize);
    let n_dot_l = n.x * lx + n.y * ly + n.z * lz;
    if n_dot_l <= 0.0 {
        return None;
    }

    Some((
        [lx, ly, lz],
        [lc_r * attenuation, lc_g * attenuation, lc_b * attenuation],
    ))
}

fn eval_light_any(
    light: &Light,
    regs: &[f32],
    ctx: &ShaderContext<'_>,
) -> Option<([f32; 3], [f32; 3])> {
    if let Some(shader) = &light.light_shader {
        let mut ctx_light = ShaderContext::empty();
        ctx_light.ps = read_vec3(regs, R_P as usize);
        ctx_light.n = read_vec3(regs, R_N as usize);
        ctx_light.p_world = ctx.p_world;
        ctx_light.transform_ctx = ctx.transform_ctx;

        shader.evaluate(&mut ctx_light);

        let l_len2 = ctx_light.l_out.length_sq();
        if l_len2 < 1e-24 {
            return None;
        }
        let inv_len = 1.0 / l_len2.sqrt();
        return Some((
            [
                -ctx_light.l_out.x * inv_len,
                -ctx_light.l_out.y * inv_len,
                -ctx_light.l_out.z * inv_len,
            ],
            [ctx_light.cl_out.r, ctx_light.cl_out.g, ctx_light.cl_out.b],
        ));
    }

    evaluate_light(light, regs, ctx)
}

fn builtin_ambient(regs: &[f32], ctx: &ShaderContext<'_>) -> [f32; 3] {
    if ctx.lights.is_empty() {
        return [0.2, 0.2, 0.2];
    }
    let mut out = [0.0_f32; 3];
    let mut found_ambient = false;
    for l in ctx.lights {
        if l.light_type.starts_with('a') {
            if let Some(shader) = &l.light_shader {
                let mut lctx = ShaderContext::empty();
                lctx.ps = read_vec3(regs, R_P as usize);
                lctx.n = read_vec3(regs, R_N as usize);
                shader.evaluate(&mut lctx);
                out[0] += lctx.cl_out.r;
                out[1] += lctx.cl_out.g;
                out[2] += lctx.cl_out.b;
            } else {
                out[0] += l.color.r * l.intensity;
                out[1] += l.color.g * l.intensity;
                out[2] += l.color.b * l.intensity;
            }
            found_ambient = true;
        }
    }
    if found_ambient { out } else { [0.2, 0.2, 0.2] }
}

fn builtin_diffuse(regs: &[f32], ctx: &ShaderContext<'_>, nf_reg: usize) -> [f32; 3] {
    let mut out = [0.0_f32; 3];
    if ctx.lights.is_empty() {
        return out;
    }
    let nfx = regs[nf_reg];
    let nfy = regs[nf_reg + 1];
    let nfz = regs[nf_reg + 2];

    for light in ctx.lights {
        let Some((l, cl)) = eval_light_any(light, regs, ctx) else {
            continue;
        };
        let n_dot_l = nfx * l[0] + nfy * l[1] + nfz * l[2];
        if n_dot_l > 0.0 {
            out[0] += cl[0] * n_dot_l;
            out[1] += cl[1] * n_dot_l;
            out[2] += cl[2] * n_dot_l;
        }
    }
    out
}

fn builtin_specular(
    regs: &[f32],
    ctx: &ShaderContext<'_>,
    nf_reg: usize,
    rough_reg: usize,
) -> [f32; 3] {
    let mut out = [0.0_f32; 3];
    if ctx.lights.is_empty() {
        return out;
    }
    let roughness = regs[rough_reg];
    if roughness <= 0.0 {
        return out;
    }
    let spec_power = 1.0 / roughness;

    let nfx = regs[nf_reg];
    let nfy = regs[nf_reg + 1];
    let nfz = regs[nf_reg + 2];

    let mut vx = -regs[R_I as usize];
    let mut vy = -regs[R_I as usize + 1];
    let mut vz = -regs[R_I as usize + 2];
    let vlen = (vx * vx + vy * vy + vz * vz).sqrt();
    if vlen > 1e-12 {
        let vi = 1.0 / vlen;
        vx *= vi;
        vy *= vi;
        vz *= vi;
    }

    for light in ctx.lights {
        let Some((l, cl)) = eval_light_any(light, regs, ctx) else {
            continue;
        };
        let n_dot_l = nfx * l[0] + nfy * l[1] + nfz * l[2];
        if n_dot_l > 0.0 {
            let rx = 2.0 * nfx * n_dot_l - l[0];
            let ry = 2.0 * nfy * n_dot_l - l[1];
            let rz = 2.0 * nfz * n_dot_l - l[2];
            let r_dot_v = rx * vx + ry * vy + rz * vz;
            if r_dot_v > 0.0 {
                let s = r_dot_v.powf(spec_power);
                out[0] += cl[0] * s;
                out[1] += cl[1] * s;
                out[2] += cl[2] * s;
            }
        }
    }
    out
}

fn advance_light(state: &mut ExecState<'_, '_>) -> bool {
    let lights = state.shader_ctx.lights;
    while state.current_light < lights.len() {
        let light = &lights[state.current_light];
        state.current_light += 1;
        if let Some((l, cl)) = eval_light_any(light, state.regs, state.shader_ctx) {
            let n_dot_l = state.regs[R_N as usize] * l[0]
                + state.regs[R_N as usize + 1] * l[1]
                + state.regs[R_N as usize + 2] * l[2];
            if n_dot_l <= 0.0 {
                continue;
            }
            state.regs[R_L as usize] = l[0];
            state.regs[R_L as usize + 1] = l[1];
            state.regs[R_L as usize + 2] = l[2];
            state.regs[R_CL as usize] = cl[0];
            state.regs[R_CL as usize + 1] = cl[1];
            state.regs[R_CL as usize + 2] = cl[2];
            return true;
        }
    }
    false
}

fn resolve_space_matrix(tc: &TransformContext, space: &str) -> Mat4 {
    match space {
        "camera" | "current" => Mat4::identity(),
        "shader" => tc.shader_to_world.inverse() * tc.camera_to_world,
        "world" => tc.camera_to_world,
        "object" => tc.world_to_object * tc.camera_to_world,
        "screen" | "NDC" | "raster" => tc.camera_to_screen,
        other => {
            for sys in &tc.named_systems {
                if sys.name == other {
                    return sys.matrix.inverse() * tc.camera_to_world;
                }
            }
            Mat4::identity()
        }
    }
}

fn format_printf(fmt: &str, regs: &[f32], base: usize) -> String {
    let mut out = String::new();
    let mut offset = 0;
    let mut chars = fmt.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '%'
            && let Some(&spec) = chars.peek()
        {
            chars.next();
            match spec {
                'd' | 'i' => {
                    let val = regs.get(base + offset).copied().unwrap_or(0.0);
                    offset += 1;
                    let _ = write!(out, "{}", val as i32);
                }
                'f' | 'g' | 'e' => {
                    let val = regs.get(base + offset).copied().unwrap_or(0.0);
                    offset += 1;
                    let _ = write!(out, "{val}");
                }
                'p' | 'c' | 'v' | 'n' => {
                    let x = regs.get(base + offset).copied().unwrap_or(0.0);
                    let y = regs.get(base + offset + 1).copied().unwrap_or(0.0);
                    let z = regs.get(base + offset + 2).copied().unwrap_or(0.0);
                    offset += 3;
                    let _ = write!(out, "{x} {y} {z}");
                }
                '%' => out.push('%'),
                other => {
                    out.push('%');
                    out.push(other);
                }
            }
        } else {
            out.push(c);
        }
    }

    out
}

/// Execute compiled bytecode starting at `pc = 0` on a pre-populated register slice.
pub fn vm_execute_raw(program: &SLProgram, regs: &mut [f32], ctx: &ShaderContext<'_>) {
    let mut state = ExecState {
        regs,
        pc: 0,
        call_stack: Vec::with_capacity(MAX_CALL_DEPTH),
        current_light: 0,
        shader_ctx: ctx,
        shader: None,
        callbacks: None,
    };
    vm_execute_inner(program, &mut state);
}

#[expect(
    clippy::float_cmp,
    reason = "RSL VM == and != opcodes perform exact IEEE-754 float comparison"
)]
fn vm_execute_inner(program: &SLProgram, state: &mut ExecState<'_, '_>) {
    let cp = &program.const_pool;

    while state.pc < program.code.len() {
        let word = program.code[state.pc];
        state.pc += 1;

        let Some(op) = Opcode::from_u8(decode_op(word)) else {
            return;
        };
        let flags = decode_flags(word);
        let dst = decode_dst(word) as usize;
        let src1 = decode_src1(word) as usize;
        let src2 = decode_src2(word) as usize;
        let r = &mut state.regs;

        match op {
            Opcode::FAdd => r[dst] = r[src1] + r[src2],
            Opcode::FSub => r[dst] = r[src1] - r[src2],
            Opcode::FMul => r[dst] = r[src1] * r[src2],
            Opcode::FDiv => {
                r[dst] = if r[src2] == 0.0 {
                    0.0
                } else {
                    r[src1] / r[src2]
                }
            }
            Opcode::FNeg => r[dst] = -r[src1],
            Opcode::FAbs => r[dst] = r[src1].abs(),
            Opcode::FMod => {
                r[dst] = if r[src2] == 0.0 {
                    0.0
                } else {
                    r[src1] % r[src2]
                }
            }
            Opcode::FPow => r[dst] = r[src1].powf(r[src2]),
            Opcode::FSqrt => r[dst] = r[src1].sqrt(),
            Opcode::FMin => r[dst] = if r[src1] < r[src2] { r[src1] } else { r[src2] },
            Opcode::FMax => r[dst] = if r[src1] > r[src2] { r[src1] } else { r[src2] },
            Opcode::FFloor => r[dst] = r[src1].floor(),
            Opcode::FCeil => r[dst] = r[src1].ceil(),
            Opcode::FSign => {
                r[dst] = if r[src1] > 0.0 {
                    1.0
                } else if r[src1] < 0.0 {
                    -1.0
                } else {
                    0.0
                };
            }
            Opcode::FRound => r[dst] = r[src1].round(),

            Opcode::FSin => r[dst] = r[src1].sin(),
            Opcode::FCos => r[dst] = r[src1].cos(),
            Opcode::FTan => r[dst] = r[src1].tan(),
            Opcode::FAsin => r[dst] = r[src1].asin(),
            Opcode::FAcos => r[dst] = r[src1].acos(),
            Opcode::FAtan => r[dst] = r[src1].atan(),
            Opcode::FAtan2 => r[dst] = r[src1].atan2(r[src2]),
            Opcode::FExp => r[dst] = r[src1].exp(),
            Opcode::FLog => r[dst] = r[src1].ln(),

            Opcode::VAdd => {
                r[dst] = r[src1] + r[src2];
                r[dst + 1] = r[src1 + 1] + r[src2 + 1];
                r[dst + 2] = r[src1 + 2] + r[src2 + 2];
            }
            Opcode::VSub => {
                r[dst] = r[src1] - r[src2];
                r[dst + 1] = r[src1 + 1] - r[src2 + 1];
                r[dst + 2] = r[src1 + 2] - r[src2 + 2];
            }
            Opcode::VMul => {
                r[dst] = r[src1] * r[src2];
                r[dst + 1] = r[src1 + 1] * r[src2 + 1];
                r[dst + 2] = r[src1 + 2] * r[src2 + 2];
            }
            Opcode::VDiv => {
                r[dst] = if r[src2] == 0.0 {
                    0.0
                } else {
                    r[src1] / r[src2]
                };
                r[dst + 1] = if r[src2 + 1] == 0.0 {
                    0.0
                } else {
                    r[src1 + 1] / r[src2 + 1]
                };
                r[dst + 2] = if r[src2 + 2] == 0.0 {
                    0.0
                } else {
                    r[src1 + 2] / r[src2 + 2]
                };
            }
            Opcode::VNeg => {
                r[dst] = -r[src1];
                r[dst + 1] = -r[src1 + 1];
                r[dst + 2] = -r[src1 + 2];
            }
            Opcode::VSMul => {
                let s = r[src2];
                r[dst] = r[src1] * s;
                r[dst + 1] = r[src1 + 1] * s;
                r[dst + 2] = r[src1 + 2] * s;
            }
            Opcode::VSDiv => {
                let d = if r[src2] == 0.0 { 0.0 } else { 1.0 / r[src2] };
                r[dst] = r[src1] * d;
                r[dst + 1] = r[src1 + 1] * d;
                r[dst + 2] = r[src1 + 2] * d;
            }
            Opcode::Dot => {
                r[dst] = r[src1] * r[src2] + r[src1 + 1] * r[src2 + 1] + r[src1 + 2] * r[src2 + 2];
            }
            Opcode::Cross => {
                let x = r[src1 + 1] * r[src2 + 2] - r[src1 + 2] * r[src2 + 1];
                let y = r[src1 + 2] * r[src2] - r[src1] * r[src2 + 2];
                let z = r[src1] * r[src2 + 1] - r[src1 + 1] * r[src2];
                r[dst] = x;
                r[dst + 1] = y;
                r[dst + 2] = z;
            }
            Opcode::Length => {
                let lsq = r[src1] * r[src1] + r[src1 + 1] * r[src1 + 1] + r[src1 + 2] * r[src1 + 2];
                r[dst] = lsq.sqrt();
            }
            Opcode::Normalize => {
                let lsq = r[src1] * r[src1] + r[src1 + 1] * r[src1 + 1] + r[src1 + 2] * r[src1 + 2];
                let inv = if lsq > 1e-24 { 1.0 / lsq.sqrt() } else { 0.0 };
                r[dst] = r[src1] * inv;
                r[dst + 1] = r[src1 + 1] * inv;
                r[dst + 2] = r[src1 + 2] * inv;
            }
            Opcode::Distance => {
                let dx = r[src1] - r[src2];
                let dy = r[src1 + 1] - r[src2 + 1];
                let dz = r[src1 + 2] - r[src2 + 2];
                r[dst] = (dx * dx + dy * dy + dz * dz).sqrt();
            }
            Opcode::Faceforward => {
                let d = r[src1] * r[src2] + r[src1 + 1] * r[src2 + 1] + r[src1 + 2] * r[src2 + 2];
                let sign = if d < 0.0 { 1.0 } else { -1.0 };
                r[dst] = r[src1] * sign;
                r[dst + 1] = r[src1 + 1] * sign;
                r[dst + 2] = r[src1 + 2] * sign;
            }
            Opcode::Reflect => {
                let d = r[src1] * r[src2] + r[src1 + 1] * r[src2 + 1] + r[src1 + 2] * r[src2 + 2];
                let t = 2.0 * d;
                r[dst] = r[src1] - t * r[src2];
                r[dst + 1] = r[src1 + 1] - t * r[src2 + 1];
                r[dst + 2] = r[src1 + 2] - t * r[src2 + 2];
            }
            Opcode::VComp => {
                let comp = usize::from(flags & 0x3);
                r[dst] = r[src1 + comp];
            }
            Opcode::VSetComp => {
                let comp = usize::from(flags & 0x3);
                r[dst + comp] = r[src1];
            }

            Opcode::FEq => r[dst] = if r[src1] == r[src2] { 1.0 } else { 0.0 },
            Opcode::FNe => r[dst] = if r[src1] == r[src2] { 0.0 } else { 1.0 },
            Opcode::FLt => r[dst] = if r[src1] < r[src2] { 1.0 } else { 0.0 },
            Opcode::FLe => r[dst] = if r[src1] <= r[src2] { 1.0 } else { 0.0 },
            Opcode::FGt => r[dst] = if r[src1] > r[src2] { 1.0 } else { 0.0 },
            Opcode::FGe => r[dst] = if r[src1] >= r[src2] { 1.0 } else { 0.0 },
            Opcode::And => {
                r[dst] = if r[src1] != 0.0 && r[src2] != 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Opcode::Or => {
                r[dst] = if r[src1] != 0.0 || r[src2] != 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Opcode::Not => r[dst] = if r[src1] == 0.0 { 1.0 } else { 0.0 },

            Opcode::FMov => r[dst] = r[src1],
            Opcode::VMov => {
                let v0 = r[src1];
                let v1 = r[src1 + 1];
                let v2 = r[src1 + 2];
                r[dst] = v0;
                r[dst + 1] = v1;
                r[dst + 2] = v2;
            }
            Opcode::FConst => r[dst] = cp[src1],
            Opcode::VConst => {
                r[dst] = cp[src1];
                r[dst + 1] = cp[src1 + 1];
                r[dst + 2] = cp[src1 + 2];
            }
            Opcode::FTov => {
                let v = r[src1];
                r[dst] = v;
                r[dst + 1] = v;
                r[dst + 2] = v;
            }

            Opcode::Jump => state.pc = dst,
            Opcode::JumpIf => {
                if r[src1] != 0.0 {
                    state.pc = dst;
                }
            }
            Opcode::JumpIfNot => {
                if r[src1] == 0.0 {
                    state.pc = dst;
                }
            }

            Opcode::Call => {
                if state.call_stack.len() < MAX_CALL_DEPTH {
                    state.call_stack.push(state.pc);
                    state.pc = dst;
                }
            }
            Opcode::Ret => {
                if let Some(ret_pc) = state.call_stack.pop() {
                    state.pc = ret_pc;
                }
            }

            Opcode::IlluminanceBegin => {
                state.current_light = 0;
                if state.shader_ctx.lights.is_empty() || !advance_light(state) {
                    state.pc = dst;
                }
            }
            Opcode::IlluminanceEnd => {
                if advance_light(state) {
                    state.pc = dst;
                }
            }

            Opcode::Ambient => {
                let amb = builtin_ambient(r, state.shader_ctx);
                r[dst] = amb[0];
                r[dst + 1] = amb[1];
                r[dst + 2] = amb[2];
            }
            Opcode::Diffuse => {
                let diff = builtin_diffuse(r, state.shader_ctx, src1);
                r[dst] = diff[0];
                r[dst + 1] = diff[1];
                r[dst + 2] = diff[2];
            }
            Opcode::Specular => {
                let spec = builtin_specular(r, state.shader_ctx, src1, src2);
                r[dst] = spec[0];
                r[dst + 1] = spec[1];
                r[dst + 2] = spec[2];
            }

            Opcode::Texture => {
                let (u, v, du, dv) = if flags == 2 {
                    let s0 = r[src1];
                    let t0 = r[src1 + 1];
                    let s1 = r[src1 + 2];
                    let t1 = r[src1 + 3];
                    let s2 = r[src1 + 4];
                    let t2 = r[src1 + 5];
                    let s3 = r[src1 + 6];
                    let t3 = r[src1 + 7];
                    let smin = s0.min(s1).min(s2.min(s3));
                    let smax = s0.max(s1).max(s2.max(s3));
                    let tmin = t0.min(t1).min(t2.min(t3));
                    let tmax = t0.max(t1).max(t2.max(t3));
                    (
                        (s0 + s1 + s2 + s3) * 0.25,
                        (t0 + t1 + t2 + t3) * 0.25,
                        smax - smin,
                        tmax - tmin,
                    )
                } else if flags == 1 {
                    (r[src1], r[src1 + 1], r[src1 + 2], r[src1 + 3])
                } else {
                    (r[src1], r[src1 + 1], r[R_DU as usize], r[R_DV as usize])
                };

                let tex = state.shader.and_then(|sh| {
                    let tname = sh.resolve_string(src2);
                    sh.get_texture(src2, tname, state.callbacks)
                });

                if let Some(tex) = tex {
                    let c = tex.sample(u, v, du, dv);
                    r[dst] = c.r;
                    r[dst + 1] = c.g;
                    r[dst + 2] = c.b;
                } else {
                    r[dst] = 1.0;
                    r[dst + 1] = 0.0;
                    r[dst + 2] = 1.0;
                }
            }

            Opcode::Shadow => {
                let sm = state.shader.and_then(|sh| {
                    let sname = sh.resolve_string(src2);
                    sh.get_shadowmap(src2, sname, state.callbacks)
                });
                if let Some(sm) = sm {
                    let pw = read_vec3(r, src1);
                    r[dst] = sm.pcf_lookup(pw, 16, 0.05, 1.0);
                } else {
                    r[dst] = 0.0;
                }
            }

            Opcode::IlluminateBegin => {
                let lx = r[R_PS as usize] - r[src1];
                let ly = r[R_PS as usize + 1] - r[src1 + 1];
                let lz = r[R_PS as usize + 2] - r[src1 + 2];
                r[R_L as usize] = lx;
                r[R_L as usize + 1] = ly;
                r[R_L as usize + 2] = lz;
            }
            Opcode::IlluminateEnd
            | Opcode::SolarEnd
            | Opcode::EnvMap
            | Opcode::Du
            | Opcode::Dv
            | Opcode::Area => {}

            Opcode::SolarBegin => {
                if src1 != 0 {
                    let mut axis = read_vec3(r, src1);
                    if let Some(tc) = state.shader_ctx.transform_ctx {
                        axis = tc.world_to_camera.mul_dir(axis);
                    }
                    write_vec3(r, R_L as usize, axis);
                }
            }

            Opcode::Noise1 => r[dst] = noise::noise1(r[src1]),
            Opcode::Noise2 => r[dst] = noise::noise2(r[src1], r[src2]),
            Opcode::Noise3 => r[dst] = noise::noise3(r[src1], r[src1 + 1], r[src1 + 2]),
            Opcode::PNoise => r[dst] = noise::pnoise1(r[src1], r[src2]),
            Opcode::CellNoise => r[dst] = noise::cellnoise1(r[src1]),

            Opcode::Transform
            | Opcode::NTransform
            | Opcode::VTransform
            | Opcode::TransformInv
            | Opcode::NTransformInv
            | Opcode::VTransformInv => {
                let Some(tc) = state.shader_ctx.transform_ctx else {
                    continue;
                };
                let space = program
                    .string_table
                    .get(src2)
                    .map_or("current", String::as_str);
                let mut mat = resolve_space_matrix(tc, space);
                let inverse = matches!(
                    op,
                    Opcode::TransformInv | Opcode::NTransformInv | Opcode::VTransformInv
                );
                if inverse {
                    mat = mat.inverse();
                }

                let v_in = read_vec3(r, src1);
                let is_normal = matches!(op, Opcode::NTransform | Opcode::NTransformInv);
                let is_vector = matches!(op, Opcode::VTransform | Opcode::VTransformInv);

                let mut v_out = if is_normal {
                    let inv_t = mat.inverse().transpose();
                    inv_t.mul_dir(v_in)
                } else if is_vector {
                    mat.mul_dir(v_in)
                } else {
                    mat.mul_point(v_in)
                };

                if !is_normal && !is_vector && !inverse {
                    if space == "NDC" {
                        if v_out.z != 0.0 {
                            v_out.x /= v_out.z;
                            v_out.y /= v_out.z;
                        }
                        v_out.x = v_out.x * 0.5 + 0.5;
                        v_out.y = v_out.y * 0.5 + 0.5;
                    } else if space == "raster" {
                        if v_out.z != 0.0 {
                            v_out.x /= v_out.z;
                            v_out.y /= v_out.z;
                        }
                        v_out.x = (v_out.x * 0.5 + 0.5) * (tc.xres as f32);
                        v_out.y = (v_out.y * 0.5 + 0.5) * (tc.yres as f32);
                    }
                }

                write_vec3(r, dst, v_out);
            }

            Opcode::CalcNormal => {
                let ctx = state.shader_ctx;
                let p_disp = read_vec3(r, src1);
                let mut n = Vec3::new(0.0, 0.0, 1.0);

                if let Some(grid) = ctx.displaced_grid
                    && ctx.displaced_grid_size > 0
                {
                    let gs = ctx.displaced_grid_size;
                    let idx = ctx.vertex_index;
                    let gx = idx % gs;
                    let gy = idx / gs;

                    let du = if gx > 0 && gx < gs - 1 {
                        (grid[idx + 1] - grid[idx - 1]) * 0.5
                    } else if gx > 0 {
                        p_disp - grid[idx - 1]
                    } else if gx < gs - 1 {
                        grid[idx + 1] - p_disp
                    } else {
                        Vec3::new(1.0, 0.0, 0.0)
                    };

                    let dv = if gy > 0 && gy < gs - 1 {
                        (grid[idx + gs] - grid[idx - gs]) * 0.5
                    } else if gy > 0 {
                        p_disp - grid[idx - gs]
                    } else if gy < gs - 1 {
                        grid[idx + gs] - p_disp
                    } else {
                        Vec3::new(0.0, 1.0, 0.0)
                    };

                    n = du.cross(dv);
                    let len = n.length();
                    if len > 1e-10 {
                        n = n / len;
                    }
                    let pre_n = read_vec3(r, R_N as usize);
                    if n.dot(pre_n) < 0.0 {
                        n = -n;
                    }
                }

                write_vec3(r, dst, n);
            }

            Opcode::Printf => {
                let fmt = program.string_table.get(src1).map_or("", String::as_str);
                let formatted = format_printf(fmt, r, dst);
                print!("{formatted}");
            }

            Opcode::Halt => return,
        }
    }
}
