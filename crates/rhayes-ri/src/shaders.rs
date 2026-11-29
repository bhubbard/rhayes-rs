//! Shader search paths, `.slo`/`.sl` loading and caching, built-in shaders, and VM callbacks.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rhayes_core::shader::{
    DepthcueParams, FogParams, MatteParams, MetalParams, PaintedPlasticParams, PlasticParams,
    ShaderContext, ShinyMetalParams, shader_atmosphere_depthcue, shader_atmosphere_fog,
    shader_surface_constant, shader_surface_matte, shader_surface_metal,
    shader_surface_paintedplastic, shader_surface_plastic, shader_surface_random,
    shader_surface_randomgrid, shader_surface_shinymetal,
};
use rhayes_core::{ShadowMap, Texture, TextureFormat};
use rhayes_rib::{Param, ParamListExt, ParamValue};
use rhayes_sl::slo::read_slo;
use rhayes_sl::{SLProgram, SLShader, ShaderType, VmCallbacks, compile_source};

/// Default shader search path when `RHAYES_SHADER_PATH` is unset.
pub const DEFAULT_SHADER_SEARCHPATH: &str = "BUILTIN:.:shaders";

/// Default texture search path when `RHAYES_TEXTURE_PATH` is unset.
pub const DEFAULT_TEXTURE_SEARCHPATH: &str = ".:./textures";

/// Resolved surface shader bound to graphics state and render items.
#[derive(Debug, Clone)]
pub(crate) enum SurfaceShader {
    Constant,
    Matte(MatteParams),
    Plastic(PlasticParams),
    Metal(MetalParams),
    PaintedPlastic(Arc<PaintedPlasticParams>),
    ShinyMetal(Arc<ShinyMetalParams>),
    RandomGrid,
    Random,
    Sl(Arc<SLShader>),
}

impl SurfaceShader {
    pub(crate) fn execute(&self, ctx: &mut ShaderContext<'_>, callbacks: &VmCallbacks) {
        match self {
            Self::Constant => shader_surface_constant(ctx),
            Self::Matte(params) => shader_surface_matte(ctx, params),
            Self::Plastic(params) => shader_surface_plastic(ctx, params),
            Self::Metal(params) => shader_surface_metal(ctx, params),
            Self::PaintedPlastic(params) => shader_surface_paintedplastic(ctx, params),
            Self::ShinyMetal(params) => shader_surface_shinymetal(ctx, params),
            Self::RandomGrid => shader_surface_randomgrid(ctx),
            Self::Random => shader_surface_random(ctx),
            Self::Sl(shader) => shader.exec(ctx, Some(callbacks)),
        }
    }
}

/// Resolved atmosphere (volume) shader bound to graphics state and render items.
#[derive(Debug, Clone)]
pub(crate) enum AtmosphereShader {
    Depthcue(DepthcueParams),
    Fog(FogParams),
    Sl(Arc<SLShader>),
}

impl AtmosphereShader {
    pub(crate) fn execute(&self, ctx: &mut ShaderContext<'_>, callbacks: &VmCallbacks) {
        match self {
            Self::Depthcue(params) => shader_atmosphere_depthcue(ctx, params),
            Self::Fog(params) => shader_atmosphere_fog(ctx, params),
            Self::Sl(shader) => shader.exec(ctx, Some(callbacks)),
        }
    }
}

/// Cache of compiled or loaded [`SLProgram`]s keyed by `(directory, shader_name)`.
#[derive(Debug, Default)]
pub(crate) struct ShaderCache {
    entries: HashMap<(PathBuf, String), Arc<SLProgram>>,
}

impl ShaderCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn load_from_dir(&mut self, name: &str, dir: &Path) -> Option<Arc<SLProgram>> {
        let key = (dir.to_path_buf(), name.to_owned());
        if let Some(prog) = self.entries.get(&key) {
            return Some(Arc::clone(prog));
        }

        let slo_path = join_dir_file(dir, &format!("{name}.slo"));
        if slo_path.is_file() {
            match read_slo(&slo_path) {
                Ok(prog) => {
                    log::debug!("shader: loaded '{name}' from '{}'", slo_path.display());
                    let arc = Arc::new(prog);
                    self.entries.insert(key, Arc::clone(&arc));
                    return Some(arc);
                }
                Err(err) => {
                    log::warn!("shader: failed to read '{}': {err}", slo_path.display());
                }
            }
        }

        let sl_path = join_dir_file(dir, &format!("{name}.sl"));
        if sl_path.is_file()
            && let Ok(source) = fs::read_to_string(&sl_path)
        {
            log::debug!("shader: compiling '{name}' from '{}'", sl_path.display());
            match compile_source(&source) {
                Ok(prog) => {
                    log::debug!("shader: loaded '{name}' from '{}'", sl_path.display());
                    let arc = Arc::new(prog);
                    self.entries.insert(key, Arc::clone(&arc));
                    return Some(arc);
                }
                Err(err) => {
                    log::error!("{}: {err}", sl_path.display());
                }
            }
        }

        None
    }
}

fn join_dir_file(dir: &Path, file: &str) -> PathBuf {
    if dir.as_os_str().is_empty() || dir == Path::new(".") {
        PathBuf::from(file)
    } else {
        dir.join(file)
    }
}

/// Search-path element returned by [`iter_searchpath`].
pub(crate) enum SearchPathEntry<'a> {
    Builtin,
    Dir(&'a Path),
}

pub(crate) fn iter_searchpath(searchpath: &str) -> Vec<SearchPathEntry<'_>> {
    searchpath
        .split(':')
        .filter(|s| !s.is_empty())
        .map(|elem| {
            if elem == "BUILTIN" {
                SearchPathEntry::Builtin
            } else {
                SearchPathEntry::Dir(Path::new(elem))
            }
        })
        .collect()
}

pub(crate) fn load_texture_from_searchpath(
    searchpath: &str,
    filename: &str,
    format: TextureFormat,
) -> Option<Arc<Texture>> {
    if filename.is_empty() {
        return None;
    }
    let file_path = Path::new(filename);
    if file_path.is_absolute() {
        return Texture::load(file_path, format).ok().map(Arc::new);
    }

    for entry in iter_searchpath(searchpath) {
        if let SearchPathEntry::Dir(dir) = entry {
            let candidate = join_dir_file(dir, filename);
            if let Ok(tex) = Texture::load(&candidate, format) {
                return Some(Arc::new(tex));
            }
        }
    }
    None
}

pub(crate) fn read_shadowmap_from_searchpath(
    searchpath: &str,
    filename: &str,
) -> Option<Arc<ShadowMap>> {
    if filename.is_empty() {
        return None;
    }
    let file_path = Path::new(filename);
    if file_path.is_absolute() {
        return ShadowMap::read(file_path).ok().map(Arc::new);
    }

    for entry in iter_searchpath(searchpath) {
        if let SearchPathEntry::Dir(dir) = entry {
            let candidate = join_dir_file(dir, filename);
            if let Ok(sm) = ShadowMap::read(&candidate) {
                return Some(Arc::new(sm));
            }
        }
    }
    None
}

pub(crate) fn build_vm_callbacks(texture_searchpath: &str) -> Arc<VmCallbacks> {
    let tex_path = texture_searchpath.to_owned();
    let shd_path = texture_searchpath.to_owned();
    Arc::new(VmCallbacks {
        texture_load: Some(Box::new(move |name, format| {
            load_texture_from_searchpath(&tex_path, name, format)
        })),
        shadow_read: Some(Box::new(move |name| {
            read_shadowmap_from_searchpath(&shd_path, name)
        })),
    })
}

pub(crate) fn apply_params_to_sl_shader(shader: &mut SLShader, params: &[Param]) {
    for param in params {
        match &param.value {
            ParamValue::Floats(fs) => {
                shader.set_param(&param.token, fs);
            }
            ParamValue::Ints(is) => {
                let fs: Vec<f32> = is.iter().map(|&v| v as f32).collect();
                shader.set_param(&param.token, &fs);
            }
            ParamValue::Strings(ss) => {
                if let Some(s) = ss.first() {
                    shader.set_string_param(&param.token, s);
                }
            }
        }
    }
}

pub(crate) fn resolve_surface_shader(
    name: &str,
    params: &[Param],
    shader_searchpath: &str,
    texture_searchpath: &str,
    cache: &mut ShaderCache,
    vm_callbacks: &Arc<VmCallbacks>,
) -> Option<SurfaceShader> {
    for entry in iter_searchpath(shader_searchpath) {
        match entry {
            SearchPathEntry::Builtin => {
                if let Some(builtin) = resolve_builtin_surface(name, params, texture_searchpath) {
                    log::debug!("shader: loaded builtin surface '{name}'");
                    return Some(builtin);
                }
            }
            SearchPathEntry::Dir(dir) => {
                if let Some(prog) = cache.load_from_dir(name, dir) {
                    let mut shader = SLShader::new(prog);
                    apply_params_to_sl_shader(&mut shader, params);
                    shader.set_callbacks(Arc::clone(vm_callbacks));
                    return Some(SurfaceShader::Sl(Arc::new(shader)));
                }
            }
        }
    }
    None
}

fn resolve_builtin_surface(
    name: &str,
    params: &[Param],
    texture_searchpath: &str,
) -> Option<SurfaceShader> {
    match name {
        "constant" => Some(SurfaceShader::Constant),
        "matte" => {
            let mut p = MatteParams::default();
            if let Some(ka) = params.float("Ka") {
                p.ka = ka;
            }
            if let Some(kd) = params.float("Kd") {
                p.kd = kd;
            }
            Some(SurfaceShader::Matte(p))
        }
        "plastic" => {
            let mut p = PlasticParams::default();
            if let Some(ka) = params.float("Ka") {
                p.ka = ka;
            }
            if let Some(kd) = params.float("Kd") {
                p.kd = kd;
            }
            if let Some(ks) = params.float("Ks") {
                p.ks = ks;
            }
            if let Some(r) = params.float("roughness") {
                p.roughness = r;
            }
            if let Some(sc) = params.color("specularcolor") {
                p.specular_color = sc;
            }
            Some(SurfaceShader::Plastic(p))
        }
        "metal" => {
            let mut p = MetalParams::default();
            if let Some(ka) = params.float("Ka") {
                p.ka = ka;
            }
            if let Some(ks) = params.float("Ks") {
                p.ks = ks;
            }
            if let Some(r) = params.float("roughness") {
                p.roughness = r;
            }
            Some(SurfaceShader::Metal(p))
        }
        "shinymetal" => {
            let mut p = ShinyMetalParams::default();
            if let Some(ka) = params.float("Ka") {
                p.ka = ka;
            }
            if let Some(ks) = params.float("Ks") {
                p.ks = ks;
            }
            if let Some(kr) = params.float("Kr") {
                p.kr = kr;
            }
            if let Some(r) = params.float("roughness") {
                p.roughness = r;
            }
            if let Some(texname) = params.string("texturename") {
                texname.clone_into(&mut p.texturename);
            }
            Some(SurfaceShader::ShinyMetal(Arc::new(p)))
        }
        "paintedplastic" => {
            let mut p = PaintedPlasticParams::default();
            if let Some(ka) = params.float("Ka") {
                p.ka = ka;
            }
            if let Some(kd) = params.float("Kd") {
                p.kd = kd;
            }
            if let Some(ks) = params.float("Ks") {
                p.ks = ks;
            }
            if let Some(r) = params.float("roughness") {
                p.roughness = r;
            }
            if let Some(sc) = params.color("specularcolor") {
                p.specular_color = sc;
            }
            if let Some(texname) = params.string("texturename") {
                texname.clone_into(&mut p.texturename);
                p.texture =
                    load_texture_from_searchpath(texture_searchpath, texname, TextureFormat::Rgb);
                if p.texture.is_none() {
                    log::warn!("Failed to load texture '{texname}'");
                }
            }
            Some(SurfaceShader::PaintedPlastic(Arc::new(p)))
        }
        "randomgrid" => Some(SurfaceShader::RandomGrid),
        "random" => Some(SurfaceShader::Random),
        _ => None,
    }
}

pub(crate) fn resolve_atmosphere_shader(
    name: &str,
    params: &[Param],
    shader_searchpath: &str,
    cache: &mut ShaderCache,
    vm_callbacks: &Arc<VmCallbacks>,
) -> Option<AtmosphereShader> {
    for entry in iter_searchpath(shader_searchpath) {
        match entry {
            SearchPathEntry::Builtin => {
                if let Some(builtin) = resolve_builtin_atmosphere(name, params) {
                    log::debug!("shader: loaded builtin atmosphere '{name}'");
                    return Some(builtin);
                }
            }
            SearchPathEntry::Dir(dir) => {
                if let Some(prog) = cache.load_from_dir(name, dir)
                    && matches!(prog.shader_type, ShaderType::Volume)
                {
                    let mut shader = SLShader::new(prog);
                    apply_params_to_sl_shader(&mut shader, params);
                    shader.set_callbacks(Arc::clone(vm_callbacks));
                    return Some(AtmosphereShader::Sl(Arc::new(shader)));
                }
            }
        }
    }
    None
}

fn resolve_builtin_atmosphere(name: &str, params: &[Param]) -> Option<AtmosphereShader> {
    match name {
        "depthcue" => {
            let mut p = DepthcueParams::default();
            if let Some(d) = params.float("mindistance") {
                p.mindistance = d;
            }
            if let Some(d) = params.float("maxdistance") {
                p.maxdistance = d;
            }
            if let Some(bg) = params.color("background") {
                p.background = bg;
            }
            Some(AtmosphereShader::Depthcue(p))
        }
        "fog" => {
            let mut p = FogParams::default();
            if let Some(d) = params.float("distance") {
                p.distance = d;
            }
            if let Some(bg) = params.color("background") {
                p.background = bg;
            }
            Some(AtmosphereShader::Fog(p))
        }
        _ => None,
    }
}
