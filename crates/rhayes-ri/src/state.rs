//! RenderMan graphics state, options, retained objects, and rendering statistics.

use std::fs::File;
use std::io::{self, Write};

use rhayes_core::shader::PlasticParams;
use rhayes_core::{Color, Mat4, Primitive, PrimitiveKind};

use crate::basis::BEZIER_BASIS;
use crate::filter::PixelFilter;
use crate::shaders::{AtmosphereShader, SurfaceShader};

/// Output display channel mode configured by `Display`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DisplayMode {
    /// 3-channel RGB image output.
    Rgb,
    /// 4-channel RGBA image output (default).
    #[default]
    Rgba,
    /// Single-channel depth shadow map output (`.shd`).
    Z,
}

impl DisplayMode {
    /// Number of channels associated with this display mode.
    #[inline]
    pub const fn channels(self) -> u8 {
        match self {
            Self::Rgb => 3,
            Self::Rgba => 4,
            Self::Z => 1,
        }
    }
}

/// Micropolygon shading evaluation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShadingMode {
    /// Shade per grid vertex and interpolate across each micropolygon (default).
    #[default]
    Vertex,
    /// Flat-shade using the average of the four corner colors.
    Center,
}

/// Typed value stored in an implementation-specific [`ImplAttribute`].
#[derive(Debug, Clone, PartialEq)]
pub enum ImplAttrValue {
    /// Numeric scalar, tuple, or matrix (up to 16 floats).
    Floats(Vec<f32>),
    /// String attribute value.
    String(String),
}

/// Implementation-specific attribute set via `Attribute`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImplAttribute {
    /// Attribute category (e.g., `"dice"`, `"user"`).
    pub category: String,
    /// Parameter name within the category.
    pub name: String,
    /// Attribute payload.
    pub value: ImplAttrValue,
}

/// Saved transform entry for `TransformBegin` / `TransformEnd`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TransformFrame {
    pub(crate) transform: Mat4,
    pub(crate) transform_t1: Mat4,
    pub(crate) has_motion: bool,
}

/// Current graphics state pushed/popped by `AttributeBegin` / `AttributeEnd`.
#[derive(Debug, Clone)]
pub(crate) struct AttributeState {
    pub(crate) transform: Mat4,
    pub(crate) transform_t1: Mat4,
    pub(crate) has_motion: bool,
    pub(crate) color: Color,
    pub(crate) opacity: Color,
    pub(crate) u_basis: Mat4,
    pub(crate) u_step: i32,
    pub(crate) v_basis: Mat4,
    pub(crate) v_step: i32,
    pub(crate) current_surface_shader: Option<SurfaceShader>,
    pub(crate) current_atmosphere_shader: Option<AtmosphereShader>,
    pub(crate) shading_rate: f32,
    pub(crate) displace_bound: f32,
    pub(crate) displace_coordsys: String,
    pub(crate) current_shader_to_world: Mat4,
    pub(crate) orientation_lh: bool,
    pub(crate) reverse_orientation: u32,
    pub(crate) sides: i32,
    pub(crate) is_matte: bool,
    pub(crate) impl_attrs: Vec<ImplAttribute>,
}

impl Default for AttributeState {
    fn default() -> Self {
        Self {
            transform: Mat4::identity(),
            transform_t1: Mat4::identity(),
            has_motion: false,
            color: Color::WHITE,
            opacity: Color::WHITE,
            u_basis: BEZIER_BASIS,
            u_step: 3,
            v_basis: BEZIER_BASIS,
            v_step: 3,
            current_surface_shader: Some(SurfaceShader::Plastic(PlasticParams::default())),
            current_atmosphere_shader: None,
            shading_rate: 1.0,
            displace_bound: 0.0,
            displace_coordsys: String::from("object"),
            current_shader_to_world: Mat4::identity(),
            orientation_lh: true,
            reverse_orientation: 0,
            sides: 1,
            is_matte: false,
            impl_attrs: Vec::new(),
        }
    }
}

/// Statistics output configuration (`Option "statistics" ...`).
#[derive(Debug, Clone, Default)]
pub struct StatsOptions {
    /// Verbosity level (`0` = off, `1` = summary, `>= 2` = detailed).
    pub endofframe: i32,
    /// Optional text statistics output file (`None` writes to `stderr`).
    pub filename: Option<String>,
    /// Optional JSON statistics output file.
    pub jsonfilename: Option<String>,
}

/// Saved options state for `FrameBegin` / `FrameEnd`.
#[derive(Debug, Clone)]
pub(crate) struct OptionsState {
    pub(crate) xres: i32,
    pub(crate) yres: i32,
    pub(crate) display_name: String,
    pub(crate) display_channels: u8,
    pub(crate) display_mode: DisplayMode,
    pub(crate) projection: Mat4,
    pub(crate) pixel_samples_x: i32,
    pub(crate) pixel_samples_y: i32,
    pub(crate) pixel_filter: PixelFilter,
    pub(crate) filter_width_x: f32,
    pub(crate) filter_width_y: f32,
    pub(crate) dof_fstop: f32,
    pub(crate) dof_focallength: f32,
    pub(crate) dof_focaldistance: f32,
    pub(crate) shutter_open: f32,
    pub(crate) shutter_close: f32,
    pub(crate) near_clip: f32,
    pub(crate) far_clip: f32,
    pub(crate) hider_jitter: bool,
    pub(crate) stats_options: StatsOptions,
    pub(crate) show_progress: bool,
    pub(crate) shader_searchpath: String,
    pub(crate) texture_searchpath: String,
}

/// Single primitive captured inside an `ObjectBegin` / `ObjectEnd` block.
#[derive(Debug, Clone)]
pub(crate) struct RetainedItem {
    pub(crate) prim: Primitive,
    pub(crate) transform: Mat4,
}

/// Retained geometry object created by `ObjectBegin` / `ObjectEnd`.
#[derive(Debug, Clone)]
pub(crate) struct RetainedObject {
    pub(crate) items: Vec<RetainedItem>,
    pub(crate) inv_transform: Mat4,
}

/// Per-frame REYES rendering statistics.
#[derive(Debug, Clone, Default)]
pub struct RenderStats {
    /// Count of primitives added by [`PrimitiveKind`] index (`0..=9`).
    pub primitives_by_type: [usize; 10],
    /// Count of diced grids by grid dimension (`1..=16`).
    pub grids_by_size: [usize; 17],
    /// Total grids diced across all buckets.
    pub total_grids: usize,
    /// Total micropolygons emitted.
    pub total_micropolygons: usize,
    /// Total micropolygons freed after bucket rasterization.
    pub mpolys_freed: usize,
    /// Unique primitives processed (not multiplied by bucket overlap).
    pub primitives_processed: usize,
    /// Number of buckets processed.
    pub buckets_processed: usize,
    /// Grids diced in the current bucket.
    pub grids_this_bucket: usize,
    /// Maximum grids diced in any single bucket.
    pub peak_grids_per_bucket: usize,
    /// Micropolygons emitted in the current bucket.
    pub mpolys_this_bucket: usize,
    /// Maximum micropolygons emitted in any single bucket.
    pub peak_mpolys_per_bucket: usize,
    /// Grids skipped by Hi-Z occlusion culling.
    pub grids_culled: usize,
    /// Grids actually shaded.
    pub grids_shaded: usize,
}

/// Timing and motion-blur counters for a rendered frame.
#[derive(Debug, Clone, Default)]
pub struct TimingStats {
    /// Total bucket processing time in seconds.
    pub bucket_time: f64,
    /// Number of micropolygons with motion blur.
    pub motion_mpolys: usize,
    /// Number of static micropolygons.
    pub static_mpolys: usize,
}

/// Memory usage tracking for large scenes.
#[derive(Debug, Clone)]
pub struct MemoryStats {
    /// Current estimated allocated bytes.
    pub current_bytes: usize,
    /// Peak estimated allocated bytes.
    pub peak_bytes: usize,
    /// Estimated bytes used by active render items.
    pub primitive_bytes: usize,
    /// Estimated bytes used by queued micropolygons.
    pub mpoly_queue_bytes: usize,
    /// Optional memory budget in bytes (`0` = unlimited).
    pub max_memory_bytes: usize,
    /// Primitives dropped because `max_memory_bytes` was reached.
    pub primitives_dropped: usize,
    /// Accumulated opacity threshold (`othresh`, default `0.999`) for A-buffer culling.
    pub opacity_threshold: f32,
}

impl Default for MemoryStats {
    fn default() -> Self {
        Self {
            current_bytes: 0,
            peak_bytes: 0,
            primitive_bytes: 0,
            mpoly_queue_bytes: 0,
            max_memory_bytes: 0,
            primitives_dropped: 0,
            opacity_threshold: 0.999,
        }
    }
}

/// Map a [`PrimitiveKind`] to its statistics index (`0..=9`).
pub(crate) const fn primitive_type_index(kind: &PrimitiveKind) -> usize {
    match kind {
        PrimitiveKind::Sphere(_) => 0,
        PrimitiveKind::Cylinder(_) => 1,
        PrimitiveKind::Cone(_) => 2,
        PrimitiveKind::Paraboloid(_) => 3,
        PrimitiveKind::Polygon(_) => 4,
        PrimitiveKind::PatchBicubic(_) => 5,
        PrimitiveKind::PatchBilinear(_) => 6,
        PrimitiveKind::Disk(_) => 7,
        PrimitiveKind::Torus(_) => 8,
        PrimitiveKind::Hyperboloid(_) => 9,
    }
}

const PRIM_NAMES: [&str; 10] = [
    "Sphere",
    "Cylinder",
    "Cone",
    "Paraboloid",
    "Polygon",
    "Patch (bicubic)",
    "Patch (bilinear)",
    "Disk",
    "Torus",
    "Hyperboloid",
];

pub(crate) fn write_statistics(
    opts: &StatsOptions,
    stats: &RenderStats,
    timing: &TimingStats,
    memory: &MemoryStats,
) {
    if opts.endofframe < 1 {
        return;
    }

    let text = format_text_stats(opts.endofframe, stats, timing, memory);
    if let Some(path) = opts.filename.as_deref().filter(|s| !s.is_empty()) {
        if let Ok(mut file) = File::create(path) {
            let _ = file.write_all(text.as_bytes());
        } else {
            let _ = io::stderr().write_all(text.as_bytes());
        }
    } else {
        let _ = io::stderr().write_all(text.as_bytes());
    }

    if let Some(json_path) = opts.jsonfilename.as_deref().filter(|s| !s.is_empty())
        && let Ok(mut file) = File::create(json_path)
    {
        let json = format_json_stats(stats, timing, memory);
        let _ = file.write_all(json.as_bytes());
    }
}

fn format_text_stats(
    level: i32,
    stats: &RenderStats,
    timing: &TimingStats,
    memory: &MemoryStats,
) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let total_prims: usize = stats.primitives_by_type.iter().sum();

    let _ = writeln!(out, "\n=== Rendering Statistics ===");
    let _ = writeln!(out, "Primitives: {total_prims} total");
    for (i, &count) in stats.primitives_by_type.iter().enumerate() {
        if count > 0 {
            let _ = writeln!(out, "  {:<16}: {count}", PRIM_NAMES[i]);
        }
    }

    let num_buckets = stats.buckets_processed;
    let avg_grids = if num_buckets > 0 {
        stats.total_grids as f32 / num_buckets as f32
    } else {
        0.0
    };
    let _ = writeln!(out, "\nGrids:");
    let _ = writeln!(out, "  Allocated:   {}", stats.total_grids);
    let _ = writeln!(out, "  Peak/bucket: {}", stats.peak_grids_per_bucket);
    let _ = writeln!(out, "  Avg/bucket:  {avg_grids:.1}");

    if stats.grids_culled > 0 || stats.grids_shaded > 0 {
        let total_tested = stats.grids_culled + stats.grids_shaded;
        let cull_pct = if total_tested > 0 {
            100.0 * stats.grids_culled as f32 / total_tested as f32
        } else {
            0.0
        };
        let _ = writeln!(out, "\nOcclusion Culling:");
        let _ = writeln!(out, "  Grids shaded: {}", stats.grids_shaded);
        let _ = writeln!(
            out,
            "  Grids culled: {} ({cull_pct:.1}%)",
            stats.grids_culled
        );
    }

    let avg_mpolys = if num_buckets > 0 {
        stats.total_micropolygons as f32 / num_buckets as f32
    } else {
        0.0
    };
    let _ = writeln!(out, "\nMicropolygons:");
    let _ = writeln!(out, "  Allocated:   {}", stats.total_micropolygons);
    let _ = writeln!(out, "  Freed:       {}", stats.mpolys_freed);
    let _ = writeln!(out, "  Peak/bucket: {}", stats.peak_mpolys_per_bucket);
    let _ = writeln!(out, "  Avg/bucket:  {avg_mpolys:.1}");

    if level >= 2 {
        let _ = writeln!(out, "\nGrids by size:");
        for (i, &count) in stats.grids_by_size.iter().enumerate().skip(1) {
            if count > 0 {
                let _ = writeln!(out, "  {i:2}x{i:<2}: {count}");
            }
        }

        let _ = writeln!(out, "\nMotion blur:");
        let _ = writeln!(out, "  Motion mpolys: {}", timing.motion_mpolys);
        let _ = writeln!(out, "  Static mpolys: {}", timing.static_mpolys);

        let _ = writeln!(out, "\nPerformance timing:");
        let _ = writeln!(out, "  Bucket processing: {:.3} s", timing.bucket_time);

        let _ = writeln!(out, "\nMemory usage:");
        let _ = writeln!(
            out,
            "  Peak:          {:.2} MB",
            memory.peak_bytes as f64 / (1024.0 * 1024.0)
        );
        if memory.primitives_dropped > 0 {
            let _ = writeln!(
                out,
                "  Dropped prims: {} (memory limit reached)",
                memory.primitives_dropped
            );
        }
    }

    let _ = writeln!(out, "============================\n");
    out
}

fn format_json_stats(stats: &RenderStats, timing: &TimingStats, memory: &MemoryStats) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let total_prims: usize = stats.primitives_by_type.iter().sum();

    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"primitives\": {{");
    let mut first = true;
    for (i, &count) in stats.primitives_by_type.iter().enumerate() {
        if count > 0 {
            if !first {
                let _ = writeln!(out, ",");
            }
            let _ = write!(out, "    \"{}\": {count}", PRIM_NAMES[i]);
            first = false;
        }
    }
    let _ = writeln!(out, "\n  }},");
    let _ = writeln!(out, "  \"primitives_total\": {total_prims},");
    let _ = writeln!(
        out,
        "  \"primitives_processed\": {},",
        stats.primitives_processed
    );

    let _ = writeln!(out, "  \"grids\": {{");
    first = true;
    for (i, &count) in stats.grids_by_size.iter().enumerate().skip(1) {
        if count > 0 {
            if !first {
                let _ = writeln!(out, ",");
            }
            let _ = write!(out, "    \"{i}x{i}\": {count}");
            first = false;
        }
    }
    let _ = writeln!(out, "\n  }},");
    let _ = writeln!(out, "  \"grids_total\": {},", stats.total_grids);
    let _ = writeln!(out, "  \"grids_shaded\": {},", stats.grids_shaded);
    let _ = writeln!(out, "  \"grids_culled\": {},", stats.grids_culled);
    let _ = writeln!(
        out,
        "  \"grids_peak_per_bucket\": {},",
        stats.peak_grids_per_bucket
    );
    let _ = writeln!(
        out,
        "  \"micropolygons_total\": {},",
        stats.total_micropolygons
    );
    let _ = writeln!(out, "  \"micropolygons_freed\": {},", stats.mpolys_freed);
    let _ = writeln!(
        out,
        "  \"micropolygons_peak_per_bucket\": {},",
        stats.peak_mpolys_per_bucket
    );
    let _ = writeln!(out, "  \"buckets_processed\": {},", stats.buckets_processed);
    let _ = writeln!(out, "  \"motion_mpolys\": {},", timing.motion_mpolys);
    let _ = writeln!(out, "  \"static_mpolys\": {},", timing.static_mpolys);
    let _ = writeln!(out, "  \"bucket_time_sec\": {:.6},", timing.bucket_time);
    let _ = writeln!(out, "  \"memory_peak_bytes\": {},", memory.peak_bytes);
    let _ = writeln!(
        out,
        "  \"primitives_dropped\": {}",
        memory.primitives_dropped
    );
    let _ = writeln!(out, "}}");
    out
}
