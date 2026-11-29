//! RenderMan Interface context (`RiContext`) and [`RiCallbacks`] implementation.

use std::sync::Arc;

use rhayes_core::shader::{Light, LightShaderCallback, NamedCoordSys};
use rhayes_core::teapot::TEAPOT_PATCHES;
use rhayes_core::{Color, Image, Mat4, PrimVar, PrimVarData, Primitive, Rasterizer, VarType, Vec3};
use rhayes_rib::{DeclTable, Param, ParamListExt, ParamValue, RiCallbacks};
use rhayes_sl::{SLShader, ShaderType, VmCallbacks};

use crate::abuffer::HiZBuffer;
use crate::basis::Basis;
use crate::filter::PixelFilter;
use crate::render::{
    Bucket, PipelineBuffers, RenderItem, RenderParams, add_item_to_buckets,
    estimate_primitive_memory, render_world_end,
};
use crate::shaders::{
    DEFAULT_SHADER_SEARCHPATH, DEFAULT_TEXTURE_SEARCHPATH, SearchPathEntry, ShaderCache,
    apply_params_to_sl_shader, build_vm_callbacks, iter_searchpath, read_shadowmap_from_searchpath,
    resolve_atmosphere_shader, resolve_surface_shader,
};
use crate::state::{
    AttributeState, DisplayMode, ImplAttrValue, ImplAttribute, OptionsState, RenderStats,
    RetainedItem, RetainedObject, ShadingMode, StatsOptions, TimingStats, TransformFrame,
};

const BUILTIN_LIGHT_NAMES: [&str; 4] = ["ambientlight", "pointlight", "distantlight", "spotlight"];

fn mat4_approx_equal(a: Mat4, b: Mat4) -> bool {
    const EPS: f32 = 1e-6;
    for i in 0..4 {
        for j in 0..4 {
            if (a.m[i][j] - b.m[i][j]).abs() > EPS {
                return false;
            }
        }
    }
    true
}

fn default_searchpath(env_var: &str, fallback: &str) -> String {
    match std::env::var(env_var) {
        Ok(val) if !val.is_empty() => val,
        _ => fallback.to_owned(),
    }
}

/// Owned RenderMan Interface (`libri`) rendering context.
///
/// Replaces the C global `g_ctx` with an owned struct that manages graphics state,
/// options, retained objects, lights, shader caches, and the REYES rendering pipeline.
/// Implements [`rhayes_rib::RiCallbacks`] so [`rhayes_rib::RibParser`] can drive it directly.
pub struct RiContext {
    // Configuration helpers (persisted across `begin`)
    verbose: i32,
    progress: bool,
    shader_searchpath_override: Option<String>,
    texture_searchpath_override: Option<String>,

    // Display options
    xres: i32,
    yres: i32,
    display_name: String,
    display_channels: u8,
    display_mode: DisplayMode,
    projection: Mat4,

    // Supersampling and filtering
    pixel_samples_x: i32,
    pixel_samples_y: i32,
    pixel_filter: PixelFilter,
    filter_width_x: f32,
    filter_width_y: f32,
    ss_xres: i32,
    ss_yres: i32,

    // Depth of field
    dof_fstop: f32,
    dof_focallength: f32,
    dof_focaldistance: f32,

    // Motion blur / shutter
    shutter_open: f32,
    shutter_close: f32,
    motion_active: bool,
    motion_sample_index: usize,
    motion_times: [f32; 2],

    // Clipping planes
    near_clip: f32,
    far_clip: f32,

    // Graphics state stacks
    stack: Vec<AttributeState>,
    transform_stack: Vec<TransformFrame>,

    // Active world state
    view_matrix: Mat4,
    world_to_ndc: Mat4,
    world_active: bool,
    bucket_size: usize,
    num_buckets_x: usize,
    num_buckets_y: usize,
    shading_mode: ShadingMode,

    // Retained geometry
    current_obj: Option<RetainedObject>,
    objects: Vec<RetainedObject>,

    // Lights
    lights: Vec<Light>,

    // Declarations
    decls: DeclTable,

    // Options
    hider_jitter: bool,
    stats_options: StatsOptions,
    show_progress: bool,
    shader_searchpath: String,
    texture_searchpath: String,
    vm_callbacks: Arc<VmCallbacks>,
    shader_cache: ShaderCache,

    // Named coordinate systems
    named_coord_sys: Vec<NamedCoordSys>,

    // Frame state
    frame_active: bool,
    frame_number: i32,
    saved_options: Option<OptionsState>,
    lights_at_frame_begin: usize,
    objects_at_frame_begin: usize,

    // REYES pipeline buffers and statistics
    pipeline: PipelineBuffers,
}

impl std::fmt::Debug for RiContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RiContext")
            .field("xres", &self.xres)
            .field("yres", &self.yres)
            .field("display_name", &self.display_name)
            .field("display_mode", &self.display_mode)
            .field("world_active", &self.world_active)
            .field("num_lights", &self.lights.len())
            .finish_non_exhaustive()
    }
}

impl Default for RiContext {
    fn default() -> Self {
        Self::new()
    }
}

impl RiContext {
    /// Create a new RenderMan context initialized with standard RenderMan defaults.
    pub fn new() -> Self {
        let shader_searchpath = default_searchpath("RHAYES_SHADER_PATH", DEFAULT_SHADER_SEARCHPATH);
        let texture_searchpath =
            default_searchpath("RHAYES_TEXTURE_PATH", DEFAULT_TEXTURE_SEARCHPATH);
        let vm_callbacks = build_vm_callbacks(&texture_searchpath);

        Self {
            verbose: 0,
            progress: false,
            shader_searchpath_override: None,
            texture_searchpath_override: None,
            xres: 800,
            yres: 600,
            display_name: String::from("ri_output.png"),
            display_channels: 4,
            display_mode: DisplayMode::Rgba,
            projection: Mat4::identity(),
            pixel_samples_x: 1,
            pixel_samples_y: 1,
            pixel_filter: PixelFilter::Box,
            filter_width_x: 1.0,
            filter_width_y: 1.0,
            ss_xres: 800,
            ss_yres: 600,
            dof_fstop: 1.0e30,
            dof_focallength: 1.0,
            dof_focaldistance: 1.0,
            shutter_open: 0.0,
            shutter_close: 0.0,
            motion_active: false,
            motion_sample_index: 0,
            motion_times: [0.0, 0.0],
            near_clip: 0.1,
            far_clip: 1.0e30,
            stack: vec![AttributeState::default()],
            transform_stack: Vec::new(),
            view_matrix: Mat4::identity(),
            world_to_ndc: Mat4::identity(),
            world_active: false,
            bucket_size: 32,
            num_buckets_x: 0,
            num_buckets_y: 0,
            shading_mode: ShadingMode::Vertex,
            current_obj: None,
            objects: Vec::new(),
            lights: Vec::new(),
            decls: DeclTable::with_standard_decls(),
            hider_jitter: true,
            stats_options: StatsOptions::default(),
            show_progress: false,
            shader_searchpath,
            texture_searchpath,
            vm_callbacks,
            shader_cache: ShaderCache::new(),
            named_coord_sys: Vec::new(),
            frame_active: false,
            frame_number: 0,
            saved_options: None,
            lights_at_frame_begin: 0,
            objects_at_frame_begin: 0,
            pipeline: PipelineBuffers::default(),
        }
    }

    // --- Configuration Helpers ---

    /// Configure verbosity level (`0` = off, `1` = summary, `>= 2` = detailed) in builder style.
    pub fn with_verbose(mut self, level: i32) -> Self {
        self.set_verbose(level);
        self
    }

    /// Set verbosity level (`0` = off, `1` = summary, `>= 2` = detailed).
    pub fn set_verbose(&mut self, level: i32) {
        self.verbose = level;
        if level > 0 {
            self.stats_options.endofframe = level;
        } else {
            self.stats_options.endofframe = 0;
        }
    }

    /// Return configured verbosity level.
    pub const fn verbose(&self) -> i32 {
        self.verbose
    }

    /// Enable or disable terminal progress bar output in builder style.
    pub fn with_progress(mut self, show: bool) -> Self {
        self.set_progress(show);
        self
    }

    /// Enable or disable terminal progress bar output.
    pub fn set_progress(&mut self, show: bool) {
        self.progress = show;
        self.show_progress = show;
    }

    /// Return whether terminal progress bar output is enabled.
    pub const fn progress(&self) -> bool {
        self.progress
    }

    /// Override the shader search path (persisted across `begin`) in builder style.
    pub fn with_shader_searchpath(mut self, path: impl Into<String>) -> Self {
        self.set_shader_searchpath(path);
        self
    }

    /// Override the shader search path (persisted across `begin`).
    pub fn set_shader_searchpath(&mut self, path: impl Into<String>) {
        let p = path.into();
        self.shader_searchpath.clone_from(&p);
        self.shader_searchpath_override = Some(p);
    }

    /// Override the texture/shadow search path (persisted across `begin`) in builder style.
    pub fn with_texture_searchpath(mut self, path: impl Into<String>) -> Self {
        self.set_texture_searchpath(path);
        self
    }

    /// Override the texture/shadow search path (persisted across `begin`).
    pub fn set_texture_searchpath(&mut self, path: impl Into<String>) {
        let p = path.into();
        self.texture_searchpath.clone_from(&p);
        self.vm_callbacks = build_vm_callbacks(&p);
        self.texture_searchpath_override = Some(p);
    }

    /// Set micropolygon shading mode (`Vertex` or `Center`).
    pub fn set_shading_mode(&mut self, mode: ShadingMode) {
        self.shading_mode = mode;
    }

    // --- Inspection Accessors ---

    /// Return the current framebuffer image, if rendered.
    pub fn image(&self) -> Option<&Image> {
        self.pipeline.raster.as_ref().map(|r| &r.image)
    }

    /// Return statistics from the most recent rendered frame.
    pub const fn stats(&self) -> &RenderStats {
        &self.pipeline.stats
    }

    /// Return the configured output display name.
    pub fn display_name(&self) -> &str {
        &self.display_name
    }

    /// Return the current transformation matrix at the top of the attribute stack.
    pub fn current_transform(&self) -> Mat4 {
        self.curr().transform
    }

    /// Return all named coordinate systems registered via `CoordinateSystem`.
    pub fn named_coordinate_systems(&self) -> &[NamedCoordSys] {
        &self.named_coord_sys
    }

    /// Look up a named coordinate system matrix by name.
    pub fn named_coordinate_system(&self, name: &str) -> Option<Mat4> {
        self.named_coord_sys
            .iter()
            .find(|cs| cs.name == name)
            .map(|cs| cs.matrix)
    }

    // --- Internal Stack Helpers ---

    #[inline]
    fn curr(&self) -> &AttributeState {
        self.stack
            .last()
            .expect("attribute stack always has at least one frame")
    }

    #[inline]
    fn curr_mut(&mut self) -> &mut AttributeState {
        self.stack
            .last_mut()
            .expect("attribute stack always has at least one frame")
    }

    fn apply_transform(&mut self, mat: Mat4, replace: bool) {
        if self.motion_active {
            let idx = self.motion_sample_index;
            self.motion_sample_index += 1;
            let state = self.curr_mut();
            if idx == 0 {
                state.transform = if replace { mat } else { state.transform * mat };
            } else {
                state.transform_t1 = if replace {
                    mat
                } else {
                    state.transform_t1 * mat
                };
            }
        } else {
            let state = self.curr_mut();
            let next = if replace { mat } else { state.transform * mat };
            state.transform = next;
            state.transform_t1 = next;
        }
    }

    fn parse_primvars(&self, params: &[Param]) -> Vec<PrimVar> {
        let mut out = Vec::new();
        for param in params {
            if matches!(param.token.as_str(), "P" | "N" | "Np" | "s" | "t" | "st") {
                continue;
            }
            let Some(decl) = self.decls.lookup(&param.token) else {
                continue;
            };

            let data = match decl.var_type {
                VarType::String => {
                    let strings = param
                        .value
                        .as_strings()
                        .map_or_else(Vec::new, ToOwned::to_owned);
                    PrimVarData::Strings(strings)
                }
                VarType::Integer => {
                    let ints = if let Some(is) = param.value.as_ints() {
                        is.to_vec()
                    } else if let Some(fs) = param.value.as_floats() {
                        fs.iter().map(|&f| f as i32).collect()
                    } else {
                        Vec::new()
                    };
                    PrimVarData::Ints(ints)
                }
                _ => {
                    let floats = if let Some(fs) = param.value.as_floats() {
                        fs.to_vec()
                    } else if let Some(is) = param.value.as_ints() {
                        is.iter().map(|&i| i as f32).collect()
                    } else {
                        Vec::new()
                    };
                    PrimVarData::Floats(floats)
                }
            };

            out.push(PrimVar {
                name: param.token.clone(),
                sclass: decl.sclass,
                var_type: decl.var_type,
                count: decl.array_size,
                data,
            });
        }
        out
    }

    fn add_geometry(&mut self, prim: Primitive) {
        if let Some(obj) = self.current_obj.as_mut() {
            let transform = self.stack.last().expect("stack non-empty").transform;
            obj.items.push(RetainedItem { prim, transform });
        } else {
            let transform = self.curr().transform;
            let color = self.curr().color;
            self.add_to_buckets(prim, transform, color);
        }
    }

    fn add_to_buckets(&mut self, prim: Primitive, transform: Mat4, color: Color) {
        if !self.world_active {
            return;
        }
        let state = self.curr().clone();
        let flipped = state.orientation_lh ^ ((state.reverse_orientation & 1) != 0);
        let estimated_bytes = estimate_primitive_memory(&prim);
        let item = RenderItem {
            prim,
            transform,
            transform_t1: state.transform_t1,
            has_motion: state.has_motion,
            motion_t0: self.motion_times[0],
            motion_t1: self.motion_times[1],
            color,
            opacity: state.opacity,
            shader: state.current_surface_shader,
            atmosphere_shader: state.current_atmosphere_shader,
            shading_rate: state.shading_rate,
            displace_bound: state.displace_bound,
            displace_coordsys: state.displace_coordsys,
            processed: false,
            last_bucket_idx: 0,
            min_depth: 1e30,
            orientation_flipped: flipped,
            sides: state.sides,
            is_matte: state.is_matte,
            shader_to_world: state.current_shader_to_world,
            estimated_bytes,
        };

        add_item_to_buckets(
            &mut self.pipeline,
            item,
            self.view_matrix,
            self.projection,
            self.ss_xres,
            self.ss_yres,
            self.near_clip,
            self.bucket_size,
            self.num_buckets_x,
            self.num_buckets_y,
        );
    }

    // --- 1. Relationship to external world ---

    /// Begin a RenderMan session (`RiBegin`).
    ///
    /// Resets session state to defaults while preserving builder-configured
    /// `verbose`, `progress`, and searchpath overrides.
    pub fn begin(&mut self, _name: Option<&str>) {
        let verbose = self.verbose;
        let progress = self.progress;
        let shader_override = self.shader_searchpath_override.clone();
        let texture_override = self.texture_searchpath_override.clone();

        *self = Self::new();
        self.set_verbose(verbose);
        self.set_progress(progress);
        if let Some(p) = shader_override {
            self.set_shader_searchpath(p);
        }
        if let Some(p) = texture_override {
            self.set_texture_searchpath(p);
        }
    }

    /// End the active RenderMan session and release transient scene resources (`RiEnd`).
    pub fn end(&mut self) {
        self.shader_cache.clear();
        self.pipeline.all_items.clear();
        self.pipeline.buckets.clear();
        self.pipeline.global_hiz = None;
        self.objects.clear();
        self.current_obj = None;
        self.lights.clear();
        self.world_active = false;
        self.frame_active = false;
    }

    // --- Frame Structure ---

    /// Begin a frame block, saving options and tracking per-frame resources (`RiFrameBegin`).
    pub fn frame_begin(&mut self, frame: i32) {
        self.frame_active = true;
        self.frame_number = frame;
        self.saved_options = Some(OptionsState {
            xres: self.xres,
            yres: self.yres,
            display_name: self.display_name.clone(),
            display_channels: self.display_channels,
            display_mode: self.display_mode,
            projection: self.projection,
            pixel_samples_x: self.pixel_samples_x,
            pixel_samples_y: self.pixel_samples_y,
            pixel_filter: self.pixel_filter,
            filter_width_x: self.filter_width_x,
            filter_width_y: self.filter_width_y,
            dof_fstop: self.dof_fstop,
            dof_focallength: self.dof_focallength,
            dof_focaldistance: self.dof_focaldistance,
            shutter_open: self.shutter_open,
            shutter_close: self.shutter_close,
            near_clip: self.near_clip,
            far_clip: self.far_clip,
            hider_jitter: self.hider_jitter,
            stats_options: self.stats_options.clone(),
            show_progress: self.show_progress,
            shader_searchpath: self.shader_searchpath.clone(),
            texture_searchpath: self.texture_searchpath.clone(),
        });
        self.lights_at_frame_begin = self.lights.len();
        self.objects_at_frame_begin = self.objects.len();
    }

    /// End the current frame block, restoring options and reclaiming per-frame lights/objects (`RiFrameEnd`).
    pub fn frame_end(&mut self) {
        if !self.frame_active {
            return;
        }
        if let Some(saved) = self.saved_options.take() {
            self.xres = saved.xres;
            self.yres = saved.yres;
            self.display_name = saved.display_name;
            self.display_channels = saved.display_channels;
            self.display_mode = saved.display_mode;
            self.projection = saved.projection;
            self.pixel_samples_x = saved.pixel_samples_x;
            self.pixel_samples_y = saved.pixel_samples_y;
            self.pixel_filter = saved.pixel_filter;
            self.filter_width_x = saved.filter_width_x;
            self.filter_width_y = saved.filter_width_y;
            self.dof_fstop = saved.dof_fstop;
            self.dof_focallength = saved.dof_focallength;
            self.dof_focaldistance = saved.dof_focaldistance;
            self.shutter_open = saved.shutter_open;
            self.shutter_close = saved.shutter_close;
            self.near_clip = saved.near_clip;
            self.far_clip = saved.far_clip;
            self.hider_jitter = saved.hider_jitter;
            self.stats_options = saved.stats_options;
            self.show_progress = saved.show_progress;
            self.shader_searchpath = saved.shader_searchpath;
            if self.texture_searchpath != saved.texture_searchpath {
                self.texture_searchpath = saved.texture_searchpath;
                self.vm_callbacks = build_vm_callbacks(&self.texture_searchpath);
            }
        }
        self.lights.truncate(self.lights_at_frame_begin);
        self.objects.truncate(self.objects_at_frame_begin);
        self.frame_active = false;
    }

    // --- Declarations ---

    /// Declare a shader or primitive variable (`RiDeclare`).
    pub fn declare(&mut self, name: &str, declaration: &str) {
        self.decls.declare(name, declaration);
    }

    // --- 2. Options ---

    /// Set output image resolution and pixel aspect ratio (`RiFormat`).
    pub fn format(&mut self, xres: i32, yres: i32, _aspect: f32) {
        self.xres = xres.max(1);
        self.yres = yres.max(1);
    }

    /// Configure output display file name, type, and channel mode (`RiDisplay`).
    pub fn display(&mut self, name: &str, _display_type: &str, mode: &str) {
        if !name.is_empty() {
            name.clone_into(&mut self.display_name);
        }
        match mode {
            "rgb" => {
                self.display_channels = 3;
                self.display_mode = DisplayMode::Rgb;
            }
            "rgba" => {
                self.display_channels = 4;
                self.display_mode = DisplayMode::Rgba;
            }
            "z" => {
                self.display_channels = 1;
                self.display_mode = DisplayMode::Z;
            }
            _ => {}
        }
    }

    /// Set camera projection and parameters (`RiProjection`).
    pub fn projection(&mut self, name: &str, params: &[Param]) {
        let fov = params.float("fov").unwrap_or(45.0);
        if name == "perspective" {
            let actual_fov = if self.display_mode == DisplayMode::Z {
                fov * 1.1
            } else {
                fov
            };
            let fov_rad = actual_fov.to_radians();
            let aspect = (self.xres as f32) / (self.yres.max(1) as f32);
            let f = 1.0 / (fov_rad * 0.5).tan();
            let z_near = 0.1_f32;
            let z_far = 1.0e30_f32;

            self.near_clip = z_near;
            self.far_clip = z_far;

            let mut p = Mat4::identity();
            p.m[0][0] = f / aspect;
            p.m[1][1] = f;
            p.m[2][2] = (z_far + z_near) / (z_far - z_near);
            p.m[2][3] = -(2.0 * z_far * z_near) / (z_far - z_near);
            p.m[3][2] = 1.0;
            p.m[3][3] = 0.0;
            self.projection = p;
        } else if name == "orthographic" {
            self.projection = Mat4::identity();
        }
    }

    /// Set sub-pixel supersampling rate (`RiPixelSamples`).
    pub fn pixel_samples(&mut self, xsamples: f32, ysamples: f32) {
        self.pixel_samples_x = xsamples.max(1.0) as i32;
        self.pixel_samples_y = ysamples.max(1.0) as i32;
    }

    /// Set pixel reconstruction filter and filter support width (`RiPixelFilter`).
    pub fn pixel_filter(&mut self, filter: impl Into<PixelFilter>, xwidth: f32, ywidth: f32) {
        self.pixel_filter = filter.into();
        self.filter_width_x = xwidth;
        self.filter_width_y = ywidth;
    }

    /// Configure depth of field parameters (`RiDepthOfField`).
    pub fn depth_of_field(&mut self, fstop: f32, focal_length: f32, focal_distance: f32) {
        self.dof_fstop = fstop;
        self.dof_focallength = focal_length;
        self.dof_focaldistance = focal_distance;
    }

    /// Set shutter open and close times for motion blur (`RiShutter`).
    pub fn shutter(&mut self, open: f32, close: f32) {
        self.shutter_open = open;
        self.shutter_close = close;
    }

    /// Set near and far clipping planes (`RiClipping`).
    pub fn clipping(&mut self, near_clip: f32, far_clip: f32) {
        self.near_clip = near_clip;
        self.far_clip = far_clip;
    }

    /// Set micropolygon shading rate (`RiShadingRate`).
    pub fn shading_rate(&mut self, size: f32) {
        self.curr_mut().shading_rate = size;
    }

    /// Set renderer-specific options (`RiOption`).
    pub fn option(&mut self, name: &str, params: &[Param]) {
        match name {
            "progress" => {
                if let Some(show) = params.int("show") {
                    self.show_progress = show != 0;
                }
            }
            "statistics" => {
                for p in params {
                    match p.token.as_str() {
                        "endofframe" => {
                            if let Some(val) = p.value.as_int() {
                                self.stats_options.endofframe = val;
                            }
                        }
                        "filename" => {
                            self.stats_options.filename = p
                                .value
                                .as_str()
                                .filter(|s| !s.is_empty())
                                .map(ToOwned::to_owned);
                        }
                        "jsonfilename" => {
                            self.stats_options.jsonfilename = p
                                .value
                                .as_str()
                                .filter(|s| !s.is_empty())
                                .map(ToOwned::to_owned);
                        }
                        _ => {}
                    }
                }
            }
            "searchpath" => {
                for p in params {
                    match p.token.as_str() {
                        "shader" => {
                            if let Some(path) = p.value.as_str() {
                                path.clone_into(&mut self.shader_searchpath);
                            }
                        }
                        "texture" => {
                            if let Some(path) = p.value.as_str() {
                                path.clone_into(&mut self.texture_searchpath);
                                self.vm_callbacks = build_vm_callbacks(&self.texture_searchpath);
                            }
                        }
                        _ => {}
                    }
                }
            }
            "limits" => {
                for p in params {
                    match p.token.as_str() {
                        "memory" => {
                            if let Some(mb) = p.value.as_float() {
                                self.pipeline.memory.max_memory_bytes =
                                    (mb.max(0.0) as usize) * 1024 * 1024;
                            }
                        }
                        "bucketsize" => {
                            if let Some(b) = p.value.as_float() {
                                self.bucket_size = (b as i32).clamp(8, 256) as usize;
                            }
                        }
                        "othresh" => {
                            if let Some(t) = p.value.as_float() {
                                self.pipeline.memory.opacity_threshold = t.clamp(0.0, 1.0);
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    /// Configure the hidden-surface hider (`RiHider`).
    pub fn hider(&mut self, _hider_type: &str, params: &[Param]) {
        if let Some(jitter) = params.float("jitter") {
            self.hider_jitter = jitter != 0.0;
        }
    }

    // --- 3. Graphics State ---

    /// Push a copy of the current attribute state onto the stack (`RiAttributeBegin`).
    pub fn attribute_begin(&mut self) {
        let top = self.curr().clone();
        self.stack.push(top);
    }

    /// Pop the top attribute state from the stack (`RiAttributeEnd`).
    pub fn attribute_end(&mut self) {
        if self.stack.len() > 1 {
            self.stack.pop();
        }
    }

    /// Push the current transform onto the transform-only stack (`RiTransformBegin`).
    pub fn transform_begin(&mut self) {
        let state = self.curr();
        self.transform_stack.push(TransformFrame {
            transform: state.transform,
            transform_t1: state.transform_t1,
            has_motion: state.has_motion,
        });
    }

    /// Restore the transform from the transform-only stack (`RiTransformEnd`).
    pub fn transform_end(&mut self) {
        if let Some(frame) = self.transform_stack.pop() {
            let state = self.curr_mut();
            state.transform = frame.transform;
            state.transform_t1 = frame.transform_t1;
            state.has_motion = frame.has_motion;
        }
    }

    // --- Motion Blur ---

    /// Begin a two-sample motion blur transform block (`RiMotionBegin`).
    pub fn motion_begin(&mut self, times: &[f32]) {
        if times.len() != 2 {
            log::warn!("RiMotionBegin only supports n=2 (two-sample motion)");
            return;
        }
        if self.motion_active {
            log::warn!("Nested MotionBegin blocks not supported");
            return;
        }
        self.motion_active = true;
        self.motion_sample_index = 0;
        self.motion_times = [times[0], times[1]];
        let state = self.curr_mut();
        state.transform_t1 = state.transform;
    }

    /// End the current motion blur transform block (`RiMotionEnd`).
    pub fn motion_end(&mut self) {
        if !self.motion_active {
            log::warn!("RiMotionEnd without RiMotionBegin");
            return;
        }
        self.motion_active = false;
        self.motion_sample_index = 0;
        let state = self.curr_mut();
        if !mat4_approx_equal(state.transform, state.transform_t1) {
            state.has_motion = true;
        }
    }

    // --- 4. Transformations ---

    /// Reset the current transformation matrix to identity (`RiIdentity`).
    pub fn identity(&mut self) {
        self.apply_transform(Mat4::identity(), true);
    }

    /// Replace the current transformation matrix (`RiTransform`).
    pub fn transform(&mut self, matrix: &Mat4) {
        self.apply_transform(*matrix, true);
    }

    /// Concatenate `matrix` onto the current transformation (`RiConcatTransform`).
    pub fn concat_transform(&mut self, matrix: &Mat4) {
        self.apply_transform(*matrix, false);
    }

    /// Concatenate a translation onto the current transformation (`RiTranslate`).
    pub fn translate(&mut self, dx: f32, dy: f32, dz: f32) {
        self.apply_transform(Mat4::translate(dx, dy, dz), false);
    }

    /// Concatenate a rotation in degrees around axis `(dx, dy, dz)` (`RiRotate`).
    pub fn rotate(&mut self, angle: f32, dx: f32, dy: f32, dz: f32) {
        let rad = angle.to_radians();
        let c = rad.cos();
        let s = rad.sin();
        let inv_c = 1.0 - c;

        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        let (ax, ay, az) = if len > 0.0 {
            (dx / len, dy / len, dz / len)
        } else {
            (dx, dy, dz)
        };

        let m = Mat4::from_rows([
            [
                ax * ax * inv_c + c,
                ax * ay * inv_c - az * s,
                ax * az * inv_c + ay * s,
                0.0,
            ],
            [
                ay * ax * inv_c + az * s,
                ay * ay * inv_c + c,
                ay * az * inv_c - ax * s,
                0.0,
            ],
            [
                az * ax * inv_c - ay * s,
                az * ay * inv_c + ax * s,
                az * az * inv_c + c,
                0.0,
            ],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        self.apply_transform(m, false);
    }

    /// Concatenate a non-uniform scale onto the current transformation (`RiScale`).
    pub fn scale(&mut self, sx: f32, sy: f32, sz: f32) {
        self.apply_transform(Mat4::scale(sx, sy, sz), false);
    }

    /// Name the current coordinate system (`RiCoordinateSystem`).
    pub fn coordinate_system(&mut self, name: &str) {
        if name.is_empty() {
            return;
        }
        let matrix = self.curr().transform;
        if let Some(existing) = self.named_coord_sys.iter_mut().find(|cs| cs.name == name) {
            existing.matrix = matrix;
        } else {
            self.named_coord_sys.push(NamedCoordSys {
                name: name.to_owned(),
                matrix,
            });
        }
    }

    /// Set spline basis matrices and step sizes for bicubic patches (`RiBasis`).
    pub fn basis(
        &mut self,
        ubasis: impl Into<Basis>,
        ustep: i32,
        vbasis: impl Into<Basis>,
        vstep: i32,
    ) {
        let um = ubasis.into().to_matrix();
        let vm = vbasis.into().to_matrix();
        let state = self.curr_mut();
        state.u_basis = um;
        state.u_step = ustep;
        state.v_basis = vm;
        state.v_step = vstep;
    }

    // --- 5. Attributes ---

    /// Set current surface color (`RiColor`).
    pub fn color(&mut self, color: Color) {
        self.curr_mut().color = color;
    }

    /// Set current surface opacity (`RiOpacity`).
    pub fn opacity(&mut self, opacity: Color) {
        self.curr_mut().opacity = opacity;
    }

    /// Bind the current surface shader (`RiSurface`).
    pub fn surface(&mut self, name: &str, params: &[Param]) {
        let resolved = resolve_surface_shader(
            name,
            params,
            &self.shader_searchpath,
            &self.texture_searchpath,
            &mut self.shader_cache,
            &self.vm_callbacks,
        );
        if let Some(shader) = resolved {
            let state = self.curr_mut();
            state.current_surface_shader = Some(shader);
            state.current_shader_to_world = state.transform;
        } else {
            log::warn!("shader '{name}' not found");
        }
    }

    /// Bind or clear the current atmosphere shader (`RiAtmosphere`).
    pub fn atmosphere(&mut self, name: &str, params: &[Param]) {
        if name.is_empty() {
            self.curr_mut().current_atmosphere_shader = None;
            return;
        }
        let resolved = resolve_atmosphere_shader(
            name,
            params,
            &self.shader_searchpath,
            &mut self.shader_cache,
            &self.vm_callbacks,
        );
        if let Some(shader) = resolved {
            self.curr_mut().current_atmosphere_shader = Some(shader);
        } else {
            log::warn!("Unknown atmosphere shader '{name}'");
        }
    }

    /// Set surface orientation (`"lh"` or `"rh"`) (`RiOrientation`).
    pub fn orientation(&mut self, orientation: &str) {
        self.curr_mut().orientation_lh = orientation == "lh";
    }

    /// Flip the current surface orientation (`RiReverseOrientation`).
    pub fn reverse_orientation(&mut self) {
        self.curr_mut().reverse_orientation = self.curr().reverse_orientation.wrapping_add(1);
    }

    /// Set number of visible sides (`1` or `2`) (`RiSides`).
    pub fn sides(&mut self, nsides: i32) {
        self.curr_mut().sides = if nsides == 2 { 2 } else { 1 };
    }

    /// Enable or disable hold-out matte mode (`RiMatte`).
    pub fn matte(&mut self, on: bool) {
        self.curr_mut().is_matte = on;
    }

    /// Set implementation-specific attributes (`RiAttribute`).
    pub fn attribute(&mut self, name: &str, params: &[Param]) {
        if name == "displacementbound" {
            for p in params {
                match p.token.as_str() {
                    "sphere" => {
                        if let Some(val) = p.value.as_float() {
                            self.curr_mut().displace_bound = val;
                        }
                    }
                    "coordinatesystem" => {
                        if let Some(cs) = p.value.as_str() {
                            cs.clone_into(&mut self.curr_mut().displace_coordsys);
                        }
                    }
                    _ => {}
                }
            }
            return;
        }

        for p in params {
            let decl = self.decls.lookup(&p.token).copied();
            let value = if decl.is_some_and(|d| d.var_type == VarType::String)
                || matches!(p.value, ParamValue::Strings(_))
            {
                ImplAttrValue::String(p.value.as_str().unwrap_or("").to_owned())
            } else if let Some(fs) = p.value.as_floats() {
                ImplAttrValue::Floats(fs.iter().copied().take(16).collect())
            } else if let Some(is) = p.value.as_ints() {
                ImplAttrValue::Floats(is.iter().take(16).map(|&v| v as f32).collect())
            } else {
                continue;
            };

            let state = self.curr_mut();
            if let Some(existing) = state
                .impl_attrs
                .iter_mut()
                .find(|a| a.category == name && a.name == p.token)
            {
                existing.value = value;
            } else {
                state.impl_attrs.push(ImplAttribute {
                    category: name.to_owned(),
                    name: p.token.clone(),
                    value,
                });
            }
        }
    }

    // --- 6. Scene Structure ---

    /// Begin world definition and allocate framebuffer/buckets (`RiWorldBegin`).
    pub fn world_begin(&mut self) {
        let px = self.pixel_samples_x.max(1);
        let py = self.pixel_samples_y.max(1);
        self.ss_xres = self.xres * px;
        self.ss_yres = self.yres * py;

        let mut raster = Rasterizer::new(self.ss_xres as usize, self.ss_yres as usize);
        raster.clear();
        self.pipeline.raster = Some(raster);

        self.world_active = true;
        self.view_matrix = self.curr().transform.inverse();
        self.world_to_ndc = self.projection * self.view_matrix;

        let bsize = self.bucket_size;
        self.num_buckets_x = (self.ss_xres as usize).div_ceil(bsize);
        self.num_buckets_y = (self.ss_yres as usize).div_ceil(bsize);
        self.pipeline.buckets = vec![Bucket::default(); self.num_buckets_x * self.num_buckets_y];

        self.pipeline.all_items.clear();
        self.pipeline.grid_counter = 0;
        self.pipeline.stats = RenderStats::default();
        self.pipeline.timing = TimingStats::default();
        self.pipeline.memory.current_bytes = 0;
        self.pipeline.memory.peak_bytes = 0;
        self.pipeline.memory.primitive_bytes = 0;
        self.pipeline.memory.mpoly_queue_bytes = 0;
        self.pipeline.memory.primitives_dropped = 0;

        self.pipeline.global_hiz = Some(HiZBuffer::new(
            self.ss_xres as usize,
            self.ss_yres as usize,
            0,
            0,
            self.far_clip,
        ));

        self.attribute_begin();
        self.identity();
    }

    /// End world definition and execute the REYES bucket pipeline (`RiWorldEnd`).
    pub fn world_end(&mut self) {
        if !self.world_active {
            return;
        }

        let params = RenderParams {
            xres: self.xres,
            yres: self.yres,
            ss_xres: self.ss_xres,
            ss_yres: self.ss_yres,
            pixel_samples_x: self.pixel_samples_x,
            pixel_samples_y: self.pixel_samples_y,
            pixel_filter: self.pixel_filter,
            filter_width_x: self.filter_width_x,
            filter_width_y: self.filter_width_y,
            shutter_open: self.shutter_open,
            shutter_close: self.shutter_close,
            near_clip: self.near_clip,
            far_clip: self.far_clip,
            hider_jitter: self.hider_jitter,
            display_name: &self.display_name,
            display_channels: self.display_channels,
            display_mode: self.display_mode,
            shading_mode: self.shading_mode,
            bucket_size: self.bucket_size,
            num_buckets_x: self.num_buckets_x,
            num_buckets_y: self.num_buckets_y,
            view_matrix: self.view_matrix,
            projection: self.projection,
            world_to_ndc: self.world_to_ndc,
            lights: &self.lights,
            named_coord_sys: &self.named_coord_sys,
            vm_callbacks: &self.vm_callbacks,
            show_progress: self.show_progress,
            stats_options: &self.stats_options,
            opacity_threshold: self.pipeline.memory.opacity_threshold,
        };

        render_world_end(&mut self.pipeline, &params);

        self.attribute_end();
        self.world_active = false;
    }

    // --- 7. Primitives ---

    /// Emit a sphere quadric (`RiSphere`).
    pub fn sphere(&mut self, radius: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        let mut prim = Primitive::sphere(radius, zmin, zmax, 0.0, tmax);
        prim.primvars = self.parse_primvars(params);
        self.add_geometry(prim);
    }

    /// Emit a cylinder quadric (`RiCylinder`).
    pub fn cylinder(&mut self, radius: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        let mut prim = Primitive::cylinder(radius, zmin, zmax, tmax);
        prim.primvars = self.parse_primvars(params);
        self.add_geometry(prim);
    }

    /// Emit a cone quadric (`RiCone`).
    pub fn cone(&mut self, height: f32, radius: f32, tmax: f32, params: &[Param]) {
        let mut prim = Primitive::cone(height, radius, tmax);
        prim.primvars = self.parse_primvars(params);
        self.add_geometry(prim);
    }

    /// Emit a disk quadric (`RiDisk`).
    pub fn disk(&mut self, height: f32, radius: f32, tmax: f32, params: &[Param]) {
        let mut prim = Primitive::disk(height, radius, tmax);
        prim.primvars = self.parse_primvars(params);
        self.add_geometry(prim);
    }

    /// Emit a torus quadric (`RiTorus`).
    pub fn torus(
        &mut self,
        major_rad: f32,
        minor_rad: f32,
        phi_min: f32,
        phi_max: f32,
        tmax: f32,
        params: &[Param],
    ) {
        let mut prim = Primitive::torus(major_rad, minor_rad, phi_min, phi_max, tmax);
        prim.primvars = self.parse_primvars(params);
        self.add_geometry(prim);
    }

    /// Emit a paraboloid quadric (`RiParaboloid`).
    pub fn paraboloid(&mut self, rmax: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        let mut prim = Primitive::paraboloid(rmax, zmin, zmax, tmax);
        prim.primvars = self.parse_primvars(params);
        self.add_geometry(prim);
    }

    /// Emit a hyperboloid quadric (`RiHyperboloid`).
    pub fn hyperboloid(&mut self, point1: Vec3, point2: Vec3, tmax: f32, params: &[Param]) {
        let mut prim = Primitive::hyperboloid(point1, point2, tmax);
        prim.primvars = self.parse_primvars(params);
        self.add_geometry(prim);
    }

    /// Emit a planar polygon (`RiPolygon`).
    pub fn polygon(&mut self, nvertices: usize, params: &[Param]) {
        let Some(p_floats) = params.floats("P") else {
            return;
        };
        let count = nvertices.min(p_floats.len() / 3);
        if count < 2 {
            return;
        }
        let points: Vec<Vec3> = p_floats[..count * 3]
            .chunks_exact(3)
            .map(|c| Vec3::new(c[0], c[1], c[2]))
            .collect();

        let st = params
            .floats("st")
            .filter(|s| s.len() >= count * 2)
            .map(|s| s[..count * 2].to_vec());

        let normals = params
            .floats("N")
            .filter(|n| n.len() >= count * 3)
            .map(|n| {
                n[..count * 3]
                    .chunks_exact(3)
                    .map(|c| Vec3::new(c[0], c[1], c[2]))
                    .collect()
            });

        let mut prim = Primitive::polygon(points);
        if let rhayes_core::PrimitiveKind::Polygon(poly) = &mut prim.kind {
            poly.st = st;
            poly.normals = normals;
        }
        prim.primvars = self.parse_primvars(params);
        self.add_geometry(prim);
    }

    /// Emit a bilinear or bicubic parametric patch (`RiPatch`).
    pub fn patch(&mut self, patch_type: &str, params: &[Param]) {
        let Some(p_floats) = params.floats("P") else {
            return;
        };
        match patch_type {
            "bicubic" => {
                if p_floats.len() < 48 {
                    return;
                }
                let mut cpts = [Vec3::ZERO; 16];
                for (dst, chunk) in cpts.iter_mut().zip(p_floats.chunks_exact(3)) {
                    *dst = Vec3::new(chunk[0], chunk[1], chunk[2]);
                }
                let state = self.curr();
                let mut prim = Primitive::patch_bicubic(cpts, state.u_basis, state.v_basis);
                prim.primvars = self.parse_primvars(params);
                self.add_geometry(prim);
            }
            "bilinear" => {
                if p_floats.len() < 12 {
                    return;
                }
                let mut cpts = [Vec3::ZERO; 4];
                for (dst, chunk) in cpts.iter_mut().zip(p_floats.chunks_exact(3)) {
                    *dst = Vec3::new(chunk[0], chunk[1], chunk[2]);
                }
                let mut prim = Primitive::patch_bilinear(cpts);
                prim.primvars = self.parse_primvars(params);
                self.add_geometry(prim);
            }
            _ => {}
        }
    }

    /// Emit procedural geometry such as `"teapot"` (`RiGeometry`).
    pub fn geometry(&mut self, geom_type: &str, params: &[Param]) {
        if geom_type == "teapot" {
            let state = self.curr();
            let u_basis = state.u_basis;
            let v_basis = state.v_basis;
            let primvars = self.parse_primvars(params);

            for patch in &TEAPOT_PATCHES {
                let mut cpts = [Vec3::ZERO; 16];
                for (dst, src) in cpts.iter_mut().zip(patch.iter()) {
                    *dst = Vec3::new(src[0], src[1], src[2]);
                }
                let mut prim = Primitive::patch_bicubic(cpts, u_basis, v_basis);
                prim.primvars.clone_from(&primvars);
                self.add_geometry(prim);
            }
        }
    }

    // --- 8. Lighting ---

    /// Define and register a light source (`RiLightSource`).
    pub fn light_source(&mut self, name: &str, params: &[Param]) {
        let mut intensity = 1.0_f32;
        let mut color = Color::WHITE;
        let mut from = Vec3::ZERO;
        let mut to = Vec3::new(0.0, 0.0, 1.0);
        let mut coneangle = 30.0_f32.to_radians();
        let mut conedeltaangle = 5.0_f32.to_radians();
        let mut beamdistribution = 2.0_f32;
        let mut shadowmap_file: Option<&str> = None;
        let mut shadow_samples = 16_i32;
        let mut shadow_bias = 0.05_f32;
        let mut shadow_blur = 1.0_f32;

        for p in params {
            match p.token.as_str() {
                "intensity" => {
                    if let Some(v) = p.value.as_float() {
                        intensity = v;
                    }
                }
                "lightcolor" => {
                    if let Some(c) = p.value.as_color() {
                        color = c;
                    }
                }
                "from" => {
                    if let Some(pt) = p.value.as_vec3() {
                        from = pt;
                    }
                }
                "to" => {
                    if let Some(pt) = p.value.as_vec3() {
                        to = pt;
                    }
                }
                "coneangle" => {
                    if let Some(v) = p.value.as_float() {
                        coneangle = v;
                    }
                }
                "conedeltaangle" => {
                    if let Some(v) = p.value.as_float() {
                        conedeltaangle = v;
                    }
                }
                "beamdistribution" => {
                    if let Some(v) = p.value.as_float() {
                        beamdistribution = v;
                    }
                }
                "shadowmap" => {
                    shadowmap_file = p.value.as_str();
                }
                "shadowsamples" => {
                    if let Some(v) = p.value.as_int() {
                        shadow_samples = v.clamp(1, 64);
                    }
                }
                "shadowbias" => {
                    if let Some(v) = p.value.as_float() {
                        shadow_bias = v;
                    }
                }
                "shadowblur" => {
                    if let Some(v) = p.value.as_float() {
                        shadow_blur = v.max(0.0);
                    }
                }
                _ => {}
            }
        }

        let shadowmap = shadowmap_file.and_then(|file| {
            let loaded = read_shadowmap_from_searchpath(&self.texture_searchpath, file);
            if loaded.is_none() {
                log::warn!("Failed to load shadow map '{file}' for light");
            }
            loaded
        });

        let ctm = self.curr().transform;
        let pos_world = ctm.mul_point(from);
        let to_world = ctm.mul_point(to);
        let direction = (pos_world - to_world).normalize();

        let mut light_shader: Option<Arc<dyn LightShaderCallback>> = None;
        for entry in iter_searchpath(&self.shader_searchpath) {
            match entry {
                SearchPathEntry::Builtin => {
                    if BUILTIN_LIGHT_NAMES.contains(&name) {
                        log::debug!("shader: loaded builtin light '{name}'");
                        break;
                    }
                }
                SearchPathEntry::Dir(dir) => {
                    if let Some(prog) = self.shader_cache.load_from_dir(name, dir)
                        && prog.shader_type == ShaderType::Light
                    {
                        let mut shader = SLShader::new(prog);
                        apply_params_to_sl_shader(&mut shader, params);
                        shader.set_param("from", &[pos_world.x, pos_world.y, pos_world.z]);
                        shader.set_param("to", &[to_world.x, to_world.y, to_world.z]);
                        shader.set_callbacks(Arc::clone(&self.vm_callbacks));
                        light_shader = Some(Arc::new(shader));
                        break;
                    }
                }
            }
        }

        self.lights.push(Light {
            light_type: name.to_owned(),
            position: pos_world,
            direction,
            color,
            intensity,
            transform: ctm,
            coneangle,
            conedeltaangle,
            beamdistribution,
            shadowmap,
            shadow_samples,
            shadow_bias,
            shadow_blur,
            light_shader,
        });
    }

    /// Toggle a light source on or off (`RiIlluminate`).
    pub fn illuminate(&mut self, _light: &str, _on: bool) {}

    // --- 9. Retained Geometry ---

    /// Begin a retained object definition and return its 1-based handle (`RiObjectBegin`).
    pub fn object_begin(&mut self) -> i32 {
        let inv_transform = self.curr().transform.inverse();
        self.current_obj = Some(RetainedObject {
            items: Vec::new(),
            inv_transform,
        });
        (self.objects.len() + 1) as i32
    }

    /// End the current retained object definition (`RiObjectEnd`).
    pub fn object_end(&mut self) {
        if let Some(obj) = self.current_obj.take() {
            self.objects.push(obj);
        }
    }

    /// Instantiate a retained object by its 1-based handle (`RiObjectInstance`).
    pub fn object_instance(&mut self, handle: i32) {
        if !self.world_active || handle <= 0 {
            return;
        }
        let idx = (handle - 1) as usize;
        let Some(obj) = self.objects.get(idx).cloned() else {
            return;
        };

        let instance_transform = self.curr().transform;
        let instance_color = self.curr().color;
        let base_transform = instance_transform * obj.inv_transform;

        for item in &obj.items {
            let final_transform = base_transform * item.transform;
            self.add_to_buckets(item.prim.clone(), final_transform, instance_color);
        }
    }
}

impl RiCallbacks for RiContext {
    fn begin(&mut self, name: Option<&str>) {
        Self::begin(self, name);
    }

    fn end(&mut self) {
        Self::end(self);
    }

    fn frame_begin(&mut self, frame: i32) {
        Self::frame_begin(self, frame);
    }

    fn frame_end(&mut self) {
        Self::frame_end(self);
    }

    fn declare(&mut self, name: &str, declaration: &str) {
        Self::declare(self, name, declaration);
    }

    fn format(&mut self, xres: i32, yres: i32, aspect: f32) {
        Self::format(self, xres, yres, aspect);
    }

    fn display(&mut self, name: &str, display_type: &str, mode: &str) {
        Self::display(self, name, display_type, mode);
    }

    fn projection(&mut self, name: &str, params: &[Param]) {
        Self::projection(self, name, params);
    }

    fn pixel_samples(&mut self, xsamples: f32, ysamples: f32) {
        Self::pixel_samples(self, xsamples, ysamples);
    }

    fn pixel_filter(&mut self, filter_name: &str, xwidth: f32, ywidth: f32) {
        Self::pixel_filter(self, filter_name, xwidth, ywidth);
    }

    fn depth_of_field(&mut self, fstop: f32, focal_length: f32, focal_distance: f32) {
        Self::depth_of_field(self, fstop, focal_length, focal_distance);
    }

    fn shutter(&mut self, open: f32, close: f32) {
        Self::shutter(self, open, close);
    }

    fn clipping(&mut self, near_clip: f32, far_clip: f32) {
        Self::clipping(self, near_clip, far_clip);
    }

    fn shading_rate(&mut self, size: f32) {
        Self::shading_rate(self, size);
    }

    fn option(&mut self, name: &str, params: &[Param]) {
        Self::option(self, name, params);
    }

    fn hider(&mut self, hider_type: &str, params: &[Param]) {
        Self::hider(self, hider_type, params);
    }

    fn attribute_begin(&mut self) {
        Self::attribute_begin(self);
    }

    fn attribute_end(&mut self) {
        Self::attribute_end(self);
    }

    fn transform_begin(&mut self) {
        Self::transform_begin(self);
    }

    fn transform_end(&mut self) {
        Self::transform_end(self);
    }

    fn motion_begin(&mut self, times: &[f32]) {
        Self::motion_begin(self, times);
    }

    fn motion_end(&mut self) {
        Self::motion_end(self);
    }

    fn identity(&mut self) {
        Self::identity(self);
    }

    fn transform(&mut self, matrix: &Mat4) {
        Self::transform(self, matrix);
    }

    fn concat_transform(&mut self, matrix: &Mat4) {
        Self::concat_transform(self, matrix);
    }

    fn translate(&mut self, dx: f32, dy: f32, dz: f32) {
        Self::translate(self, dx, dy, dz);
    }

    fn rotate(&mut self, angle: f32, dx: f32, dy: f32, dz: f32) {
        Self::rotate(self, angle, dx, dy, dz);
    }

    fn scale(&mut self, sx: f32, sy: f32, sz: f32) {
        Self::scale(self, sx, sy, sz);
    }

    fn coordinate_system(&mut self, name: &str) {
        Self::coordinate_system(self, name);
    }

    fn basis(&mut self, ubasis: &str, ustep: i32, vbasis: &str, vstep: i32) {
        Self::basis(self, ubasis, ustep, vbasis, vstep);
    }

    fn color(&mut self, color: Color) {
        Self::color(self, color);
    }

    fn opacity(&mut self, opacity: Color) {
        Self::opacity(self, opacity);
    }

    fn surface(&mut self, name: &str, params: &[Param]) {
        Self::surface(self, name, params);
    }

    fn atmosphere(&mut self, name: &str, params: &[Param]) {
        Self::atmosphere(self, name, params);
    }

    fn orientation(&mut self, orientation: &str) {
        Self::orientation(self, orientation);
    }

    fn reverse_orientation(&mut self) {
        Self::reverse_orientation(self);
    }

    fn sides(&mut self, nsides: i32) {
        Self::sides(self, nsides);
    }

    fn matte(&mut self, on: bool) {
        Self::matte(self, on);
    }

    fn attribute(&mut self, name: &str, params: &[Param]) {
        Self::attribute(self, name, params);
    }

    fn world_begin(&mut self) {
        Self::world_begin(self);
    }

    fn world_end(&mut self) {
        Self::world_end(self);
    }

    fn sphere(&mut self, radius: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        Self::sphere(self, radius, zmin, zmax, tmax, params);
    }

    fn cylinder(&mut self, radius: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        Self::cylinder(self, radius, zmin, zmax, tmax, params);
    }

    fn cone(&mut self, height: f32, radius: f32, tmax: f32, params: &[Param]) {
        Self::cone(self, height, radius, tmax, params);
    }

    fn disk(&mut self, height: f32, radius: f32, tmax: f32, params: &[Param]) {
        Self::disk(self, height, radius, tmax, params);
    }

    fn torus(
        &mut self,
        major_rad: f32,
        minor_rad: f32,
        phi_min: f32,
        phi_max: f32,
        tmax: f32,
        params: &[Param],
    ) {
        Self::torus(self, major_rad, minor_rad, phi_min, phi_max, tmax, params);
    }

    fn paraboloid(&mut self, rmax: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        Self::paraboloid(self, rmax, zmin, zmax, tmax, params);
    }

    fn hyperboloid(&mut self, point1: Vec3, point2: Vec3, tmax: f32, params: &[Param]) {
        Self::hyperboloid(self, point1, point2, tmax, params);
    }

    fn polygon(&mut self, nvertices: usize, params: &[Param]) {
        Self::polygon(self, nvertices, params);
    }

    fn patch(&mut self, patch_type: &str, params: &[Param]) {
        Self::patch(self, patch_type, params);
    }

    fn geometry(&mut self, geom_type: &str, params: &[Param]) {
        Self::geometry(self, geom_type, params);
    }

    fn light_source(&mut self, name: &str, params: &[Param]) {
        Self::light_source(self, name, params);
    }

    fn illuminate(&mut self, light: &str, on: bool) {
        Self::illuminate(self, light, on);
    }

    fn object_begin(&mut self) {
        let _ = Self::object_begin(self);
    }

    fn object_end(&mut self) {
        Self::object_end(self);
    }

    fn object_instance(&mut self, handle: i32) {
        Self::object_instance(self, handle);
    }
}
