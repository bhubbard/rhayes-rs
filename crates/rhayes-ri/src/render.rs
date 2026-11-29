//! REYES bucket rendering pipeline: splitting, dicing, shading, displacement,
//! A-buffer rasterization, motion blur, filtering, and image/shadow output.

use std::io::Write as _;
use std::time::Instant;

use rhayes_core::shader::{Light, NamedCoordSys, ShaderContext, TransformContext};
use rhayes_core::{
    Color, Image, Mat4, MicroGrid, Primitive, PrimitiveKind, Rasterizer, ShadowMap, Vec3,
};
use rhayes_sl::VmCallbacks;

use crate::abuffer::{BucketSamples, HiZBuffer};
use crate::filter::PixelFilter;
use crate::shaders::{AtmosphereShader, SurfaceShader};
use crate::state::{
    DisplayMode, MemoryStats, RenderStats, ShadingMode, StatsOptions, TimingStats,
    primitive_type_index, write_statistics,
};

/// Maximum grid vertex dimension (`16 x 16`).
pub const MAX_GRID_SIZE: usize = 16;
/// Maximum grid pixel area before splitting stops (`256`).
pub const MAX_GRID_AREA: usize = MAX_GRID_SIZE * MAX_GRID_SIZE;
/// Minimum grid vertex dimension (`2 x 2`).
pub const MIN_GRID_SIZE: usize = 2;
/// Maximum recursive split depth.
pub const MAX_SPLIT_DEPTH: usize = 12;
/// Minimum split depth before evaluating screen-space area for curved surfaces.
pub const MIN_SPLIT_DEPTH: usize = 3;
/// Maximum cached motion-blur time slices for non-jittered supersampling.
pub const MAX_MOTION_TIME_SAMPLES: usize = 64;

#[derive(Debug, Clone)]
pub(crate) struct RenderItem {
    pub(crate) prim: Primitive,
    pub(crate) transform: Mat4,
    pub(crate) transform_t1: Mat4,
    pub(crate) has_motion: bool,
    pub(crate) motion_t0: f32,
    pub(crate) motion_t1: f32,
    pub(crate) color: Color,
    pub(crate) opacity: Color,
    pub(crate) shader: Option<SurfaceShader>,
    pub(crate) atmosphere_shader: Option<AtmosphereShader>,
    pub(crate) shading_rate: f32,
    pub(crate) displace_bound: f32,
    pub(crate) displace_coordsys: String,
    pub(crate) processed: bool,
    pub(crate) last_bucket_idx: usize,
    pub(crate) min_depth: f32,
    pub(crate) orientation_flipped: bool,
    pub(crate) sides: i32,
    pub(crate) is_matte: bool,
    pub(crate) shader_to_world: Mat4,
    pub(crate) estimated_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Micropolygon {
    pub(crate) v: [Vec3; 4],
    pub(crate) v_t1: [Vec3; 4],
    pub(crate) has_motion: bool,
    pub(crate) motion_t0: f32,
    pub(crate) motion_t1: f32,
    pub(crate) c: [Color; 4],
    pub(crate) o: [Color; 4],
    pub(crate) center: Color,
    pub(crate) center_opacity: Color,
    pub(crate) min_x: i32,
    pub(crate) min_y: i32,
    pub(crate) max_x: i32,
    pub(crate) max_y: i32,
    pub(crate) orientation_flipped: bool,
    pub(crate) sides: i32,
    pub(crate) is_matte: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Bucket {
    pub(crate) item_indices: Vec<usize>,
    pub(crate) queued: Vec<Micropolygon>,
}

#[derive(Debug, Clone)]
pub(crate) struct GridScratch {
    pub(crate) screen_pos: Vec<Vec3>,
    pub(crate) screen_pos_t1: Vec<Vec3>,
    pub(crate) cam_positions: Vec<Vec3>,
    pub(crate) cam_normals: Vec<Vec3>,
    pub(crate) world_positions: Vec<Vec3>,
    pub(crate) predisplace_positions: Vec<Vec3>,
}

impl Default for GridScratch {
    fn default() -> Self {
        let cap = MAX_GRID_SIZE * MAX_GRID_SIZE;
        Self {
            screen_pos: vec![Vec3::ZERO; cap],
            screen_pos_t1: vec![Vec3::ZERO; cap],
            cam_positions: vec![Vec3::ZERO; cap],
            cam_normals: vec![Vec3::ZERO; cap],
            world_positions: vec![Vec3::ZERO; cap],
            predisplace_positions: vec![Vec3::ZERO; cap],
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TimeSlice {
    v: [Vec3; 4],
    area1: f32,
    area2: f32,
    min_x: i32,
    min_y: i32,
    max_x: i32,
    max_y: i32,
}

pub(crate) struct RenderParams<'a> {
    pub(crate) xres: i32,
    pub(crate) yres: i32,
    pub(crate) ss_xres: i32,
    pub(crate) ss_yres: i32,
    pub(crate) pixel_samples_x: i32,
    pub(crate) pixel_samples_y: i32,
    pub(crate) pixel_filter: PixelFilter,
    pub(crate) filter_width_x: f32,
    pub(crate) filter_width_y: f32,
    pub(crate) shutter_open: f32,
    pub(crate) shutter_close: f32,
    pub(crate) near_clip: f32,
    pub(crate) far_clip: f32,
    pub(crate) hider_jitter: bool,
    pub(crate) display_name: &'a str,
    pub(crate) display_channels: u8,
    pub(crate) display_mode: DisplayMode,
    pub(crate) shading_mode: ShadingMode,
    pub(crate) bucket_size: usize,
    pub(crate) num_buckets_x: usize,
    pub(crate) num_buckets_y: usize,
    pub(crate) view_matrix: Mat4,
    pub(crate) projection: Mat4,
    pub(crate) world_to_ndc: Mat4,
    pub(crate) lights: &'a [Light],
    pub(crate) named_coord_sys: &'a [NamedCoordSys],
    pub(crate) vm_callbacks: &'a VmCallbacks,
    pub(crate) show_progress: bool,
    pub(crate) stats_options: &'a StatsOptions,
    pub(crate) opacity_threshold: f32,
}

#[derive(Default)]
pub(crate) struct PipelineBuffers {
    pub(crate) raster: Option<Rasterizer>,
    pub(crate) buckets: Vec<Bucket>,
    pub(crate) all_items: Vec<Option<RenderItem>>,
    pub(crate) global_hiz: Option<HiZBuffer>,
    pub(crate) grid_scratch: GridScratch,
    pub(crate) grid_counter: usize,
    pub(crate) stats: RenderStats,
    pub(crate) timing: TimingStats,
    pub(crate) memory: MemoryStats,
}

pub(crate) fn estimate_primitive_memory(prim: &Primitive) -> usize {
    let mut size = std::mem::size_of::<RenderItem>();
    if let PrimitiveKind::Polygon(poly) = &prim.kind {
        size += poly.vertices.len() * std::mem::size_of::<Vec3>();
    }
    for pv in &prim.primvars {
        size += std::mem::size_of::<rhayes_core::PrimVar>()
            + pv.count * std::mem::size_of::<f32>() * pv.var_type.component_count();
    }
    size
}

pub(crate) fn displace_bound_in_obj(d: f32, coordsys: &str, obj_to_world: &Mat4) -> f32 {
    if coordsys == "object" {
        return d;
    }
    let s0 = (obj_to_world.m[0][0] * obj_to_world.m[0][0]
        + obj_to_world.m[1][0] * obj_to_world.m[1][0]
        + obj_to_world.m[2][0] * obj_to_world.m[2][0])
        .sqrt();
    let s1 = (obj_to_world.m[0][1] * obj_to_world.m[0][1]
        + obj_to_world.m[1][1] * obj_to_world.m[1][1]
        + obj_to_world.m[2][1] * obj_to_world.m[2][1])
        .sqrt();
    let s2 = (obj_to_world.m[0][2] * obj_to_world.m[0][2]
        + obj_to_world.m[1][2] * obj_to_world.m[1][2]
        + obj_to_world.m[2][2] * obj_to_world.m[2][2])
        .sqrt();
    let ms = s0.min(s1.min(s2));
    d / if ms > 1e-6 { ms } else { 1.0 }
}

pub(crate) fn add_item_to_buckets(
    bufs: &mut PipelineBuffers,
    mut item: RenderItem,
    view_matrix: Mat4,
    projection: Mat4,
    ss_xres: i32,
    ss_yres: i32,
    near_clip: f32,
    bucket_size: usize,
    num_buckets_x: usize,
    num_buckets_y: usize,
) {
    let item_size = item.estimated_bytes;
    if bufs.memory.max_memory_bytes > 0
        && bufs.memory.current_bytes + item_size > bufs.memory.max_memory_bytes
    {
        bufs.memory.primitives_dropped += 1;
        return;
    }

    let type_idx = primitive_type_index(&item.prim.kind);
    bufs.stats.primitives_by_type[type_idx] += 1;

    let mut obj_bounds = item.prim.bound();
    if item.displace_bound > 0.0 {
        let db = displace_bound_in_obj(
            item.displace_bound,
            &item.displace_coordsys,
            &item.transform,
        );
        obj_bounds.min.x -= db;
        obj_bounds.min.y -= db;
        obj_bounds.min.z -= db;
        obj_bounds.max.x += db;
        obj_bounds.max.y += db;
        obj_bounds.max.z += db;
    }

    let corners = [
        Vec3::new(obj_bounds.min.x, obj_bounds.min.y, obj_bounds.min.z),
        Vec3::new(obj_bounds.max.x, obj_bounds.min.y, obj_bounds.min.z),
        Vec3::new(obj_bounds.min.x, obj_bounds.max.y, obj_bounds.min.z),
        Vec3::new(obj_bounds.max.x, obj_bounds.max.y, obj_bounds.min.z),
        Vec3::new(obj_bounds.min.x, obj_bounds.min.y, obj_bounds.max.z),
        Vec3::new(obj_bounds.max.x, obj_bounds.min.y, obj_bounds.max.z),
        Vec3::new(obj_bounds.min.x, obj_bounds.max.y, obj_bounds.max.z),
        Vec3::new(obj_bounds.max.x, obj_bounds.max.y, obj_bounds.max.z),
    ];

    let mvp = projection * (view_matrix * item.transform);
    let mut min_x = 1e30_f32;
    let mut max_x = -1e30_f32;
    let mut min_y = 1e30_f32;
    let mut max_y = -1e30_f32;
    let mut min_depth = 1e30_f32;

    for &c in &corners {
        let p_ndc = mvp.mul_point(c);
        let rx = (p_ndc.x + 1.0) * 0.5 * (ss_xres as f32);
        let ry = (1.0 - (p_ndc.y + 1.0) * 0.5) * (ss_yres as f32);
        min_x = min_x.min(rx);
        max_x = max_x.max(rx);
        min_y = min_y.min(ry);
        max_y = max_y.max(ry);
        min_depth = min_depth.min(p_ndc.z);
    }

    if item.has_motion {
        let mvp_t1 = projection * (view_matrix * item.transform_t1);
        for &c in &corners {
            let p_ndc = mvp_t1.mul_point(c);
            let rx = (p_ndc.x + 1.0) * 0.5 * (ss_xres as f32);
            let ry = (1.0 - (p_ndc.y + 1.0) * 0.5) * (ss_yres as f32);
            min_x = min_x.min(rx);
            max_x = max_x.max(rx);
            min_y = min_y.min(ry);
            max_y = max_y.max(ry);
            min_depth = min_depth.min(p_ndc.z);
        }
    }

    item.min_depth = min_depth;

    let mv = view_matrix * item.transform;
    if corners.iter().all(|&c| mv.mul_point(c).z < near_clip) {
        return;
    }

    let bsize = bucket_size as f32;
    let mut b_min_x = (min_x / bsize).floor() as i32;
    let mut b_max_x = (max_x / bsize).floor() as i32;
    let mut b_min_y = (min_y / bsize).floor() as i32;
    let mut b_max_y = (max_y / bsize).floor() as i32;

    let nbx = num_buckets_x as i32;
    let nby = num_buckets_y as i32;
    if b_max_x < 0 || b_max_y < 0 || b_min_x >= nbx || b_min_y >= nby {
        return;
    }

    b_min_x = b_min_x.max(0);
    b_max_x = b_max_x.min(nbx - 1);
    b_min_y = b_min_y.max(0);
    b_max_y = b_max_y.min(nby - 1);

    item.last_bucket_idx = (b_max_y as usize) * num_buckets_x + (b_max_x as usize);

    let item_idx = bufs.all_items.len();
    bufs.all_items.push(Some(item));

    bufs.memory.current_bytes += item_size;
    bufs.memory.primitive_bytes += item_size;
    if bufs.memory.current_bytes > bufs.memory.peak_bytes {
        bufs.memory.peak_bytes = bufs.memory.current_bytes;
    }

    for y in b_min_y..=b_max_y {
        for x in b_min_x..=b_max_x {
            let bidx = (y as usize) * num_buckets_x + (x as usize);
            bufs.buckets[bidx].item_indices.push(item_idx);
        }
    }
}

pub(crate) fn render_world_end(bufs: &mut PipelineBuffers, params: &RenderParams<'_>) {
    let bucket_start = Instant::now();
    let total_buckets = params.num_buckets_x * params.num_buckets_y;

    if params.show_progress {
        print_progress(0, total_buckets, bucket_start);
    }

    let mut bucket_mpolys: Vec<Micropolygon> = Vec::with_capacity(256);
    let cam_lights: Vec<Light> = params
        .lights
        .iter()
        .map(|l| {
            let mut cl = l.clone();
            cl.position = params.view_matrix.mul_point(l.position);
            cl.direction = params.view_matrix.mul_dir(l.direction).normalize();
            cl
        })
        .collect();

    for by in 0..params.num_buckets_y {
        for bx in 0..params.num_buckets_x {
            let current_bucket_idx = by * params.num_buckets_x + bx;
            bufs.stats.grids_this_bucket = 0;
            bufs.stats.mpolys_this_bucket = 0;

            let clip_min_x = (bx * params.bucket_size) as i32;
            let clip_max_x = (((bx + 1) * params.bucket_size) as i32 - 1).min(params.ss_xres - 1);
            let clip_min_y = (by * params.bucket_size) as i32;
            let clip_max_y = (((by + 1) * params.bucket_size) as i32 - 1).min(params.ss_yres - 1);

            let mut item_indices =
                std::mem::take(&mut bufs.buckets[current_bucket_idx].item_indices);
            let queued = std::mem::take(&mut bufs.buckets[current_bucket_idx].queued);
            let queued_bytes = queued.len() * std::mem::size_of::<Micropolygon>();
            bufs.memory.mpoly_queue_bytes =
                bufs.memory.mpoly_queue_bytes.saturating_sub(queued_bytes);
            bufs.memory.current_bytes = bufs.memory.current_bytes.saturating_sub(queued_bytes);

            if item_indices.len() > 1 {
                item_indices.sort_by(|&a, &b| {
                    let da = bufs.all_items[a]
                        .as_ref()
                        .map_or(f32::MAX, |it| it.min_depth);
                    let db = bufs.all_items[b]
                        .as_ref()
                        .map_or(f32::MAX, |it| it.min_depth);
                    da.total_cmp(&db)
                });
            }

            let bucket_width = (clip_max_x - clip_min_x + 1).max(0) as usize;
            let bucket_height = (clip_max_y - clip_min_y + 1).max(0) as usize;
            let mut bucket_samples =
                BucketSamples::new(bucket_width, bucket_height, 1, 1, params.far_clip);

            for qmpoly in &queued {
                if let Some(raster) = bufs.raster.as_mut() {
                    sample_mpoly(
                        raster,
                        &mut bucket_samples,
                        qmpoly,
                        clip_min_x,
                        clip_min_y,
                        clip_max_x,
                        clip_max_y,
                        params,
                    );
                }
            }
            bufs.stats.mpolys_freed += queued.len();
            drop(queued);

            for &item_idx in &item_indices {
                let Some(mut item) = bufs.all_items[item_idx].take() else {
                    continue;
                };

                if !item.processed {
                    item.processed = true;
                    bufs.stats.primitives_processed += 1;
                    bucket_mpolys.clear();

                    let prim = item.prim.clone();
                    process_item_recursive(
                        &item,
                        &prim,
                        0,
                        &mut bucket_mpolys,
                        bufs,
                        params,
                        &cam_lights,
                    );

                    for mpoly in &bucket_mpolys {
                        if mpoly.has_motion {
                            bufs.timing.motion_mpolys += 1;
                        } else {
                            bufs.timing.static_mpolys += 1;
                        }

                        if mpoly.max_x < 0
                            || mpoly.max_y < 0
                            || mpoly.min_x >= params.ss_xres
                            || mpoly.min_y >= params.ss_yres
                        {
                            bufs.stats.mpolys_freed += 1;
                            continue;
                        }

                        let bsize = params.bucket_size as i32;
                        let mbx_min =
                            (mpoly.min_x / bsize).clamp(0, params.num_buckets_x as i32 - 1);
                        let mbx_max =
                            (mpoly.max_x / bsize).clamp(0, params.num_buckets_x as i32 - 1);
                        let mby_min =
                            (mpoly.min_y / bsize).clamp(0, params.num_buckets_y as i32 - 1);
                        let mby_max =
                            (mpoly.max_y / bsize).clamp(0, params.num_buckets_y as i32 - 1);

                        let mut forwarded = false;
                        for mby in mby_min..=mby_max {
                            for mbx in mbx_min..=mbx_max {
                                let mby_u = mby as usize;
                                let mbx_u = mbx as usize;
                                if mby_u == by && mbx_u == bx {
                                    if let Some(raster) = bufs.raster.as_mut() {
                                        sample_mpoly(
                                            raster,
                                            &mut bucket_samples,
                                            mpoly,
                                            clip_min_x,
                                            clip_min_y,
                                            clip_max_x,
                                            clip_max_y,
                                            params,
                                        );
                                    }
                                } else if mby_u > by || (mby_u == by && mbx_u > bx) {
                                    let later_idx = mby_u * params.num_buckets_x + mbx_u;
                                    bufs.buckets[later_idx].queued.push(*mpoly);
                                    let growth = std::mem::size_of::<Micropolygon>();
                                    bufs.memory.mpoly_queue_bytes += growth;
                                    bufs.memory.current_bytes += growth;
                                    if bufs.memory.current_bytes > bufs.memory.peak_bytes {
                                        bufs.memory.peak_bytes = bufs.memory.current_bytes;
                                    }
                                    forwarded = true;
                                }
                            }
                        }
                        if !forwarded {
                            bufs.stats.mpolys_freed += 1;
                        }
                    }

                    if let Some(hiz) = bufs.global_hiz.as_mut() {
                        hiz.update_from_abuffer(
                            &bucket_samples,
                            clip_min_x,
                            clip_min_y,
                            clip_max_x,
                            clip_max_y,
                            clip_min_x,
                            clip_min_y,
                            clip_max_x,
                            clip_max_y,
                        );
                    }
                }

                if current_bucket_idx == item.last_bucket_idx {
                    bufs.memory.current_bytes = bufs
                        .memory
                        .current_bytes
                        .saturating_sub(item.estimated_bytes);
                    bufs.memory.primitive_bytes = bufs
                        .memory
                        .primitive_bytes
                        .saturating_sub(item.estimated_bytes);
                } else {
                    bufs.all_items[item_idx] = Some(item);
                }
            }

            bufs.stats.buckets_processed += 1;
            if bufs.stats.grids_this_bucket > bufs.stats.peak_grids_per_bucket {
                bufs.stats.peak_grids_per_bucket = bufs.stats.grids_this_bucket;
            }
            if bufs.stats.mpolys_this_bucket > bufs.stats.peak_mpolys_per_bucket {
                bufs.stats.peak_mpolys_per_bucket = bufs.stats.mpolys_this_bucket;
            }

            if params.show_progress {
                print_progress(bufs.stats.buckets_processed, total_buckets, bucket_start);
            }

            if let Some(raster) = bufs.raster.as_mut() {
                for py in 0..bucket_height {
                    for px in 0..bucket_width {
                        let list = &bucket_samples.lists[py * bucket_width + px];
                        if !list.samples.is_empty() {
                            let (comp_color, comp_opacity) = list.composite();
                            let screen_x = (clip_min_x + px as i32) as usize;
                            let screen_y = (clip_min_y + py as i32) as usize;
                            raster.image.set_pixel_with_opacity(
                                screen_x,
                                screen_y,
                                comp_color,
                                comp_opacity,
                            );
                        }
                    }
                }
            }
        }
    }

    bufs.buckets.clear();
    if params.show_progress {
        eprintln!();
    }
    bufs.global_hiz = None;
    bufs.timing.bucket_time = bucket_start.elapsed().as_secs_f64();

    if (params.pixel_samples_x > 1 || params.pixel_samples_y > 1)
        && let Some(raster) = bufs.raster.as_mut()
    {
        let final_image = downsample_with_filter(
            &raster.image,
            params.xres as usize,
            params.yres as usize,
            params.pixel_samples_x as usize,
            params.pixel_samples_y as usize,
            params.pixel_filter,
            params.filter_width_x,
            params.filter_width_y,
        );
        raster.image = final_image;
    }

    if params.display_mode == DisplayMode::Z {
        if let Some(raster) = bufs.raster.as_ref() {
            let xres = params.xres.max(1) as usize;
            let yres = params.yres.max(1) as usize;
            let sx = params.pixel_samples_x.max(1) as usize;
            let sy = params.pixel_samples_y.max(1) as usize;
            let ss_xres = params.ss_xres.max(1) as usize;

            let mut sm = ShadowMap::new(xres, yres);
            sm.near_clip = params.near_clip;
            sm.far_clip = params.far_clip;
            sm.world_to_light_ndc = params.world_to_ndc;
            sm.world_to_light_camera = params.view_matrix;

            for py in 0..yres {
                for px in 0..xres {
                    let mut min_z = 1e30_f32;
                    for ssy in 0..sy {
                        for ssx in 0..sx {
                            let src_x = px * sx + ssx;
                            let src_y = py * sy + ssy;
                            let z = raster.zbuffer[src_y * ss_xres + src_x];
                            if z < min_z {
                                min_z = z;
                            }
                        }
                    }
                    sm.depths[py * xres + px] = min_z;
                }
            }

            if let Err(err) = sm.write(params.display_name) {
                log::error!(
                    "Failed to write shadow map '{}': {err}",
                    params.display_name
                );
            } else {
                log::info!("Saved shadow map to {}", params.display_name);
            }
        }
    } else if let Some(raster) = bufs.raster.as_ref()
        && let Err(err) = raster
            .image
            .save(params.display_name, params.display_channels)
    {
        log::error!("Failed to save image '{}': {err}", params.display_name);
    }

    write_statistics(
        params.stats_options,
        &bufs.stats,
        &bufs.timing,
        &bufs.memory,
    );

    bufs.all_items.clear();
    bufs.memory.current_bytes = 0;
    bufs.memory.primitive_bytes = 0;
}

fn process_item_recursive(
    item: &RenderItem,
    prim: &Primitive,
    depth: usize,
    out_mpolys: &mut Vec<Micropolygon>,
    bufs: &mut PipelineBuffers,
    params: &RenderParams<'_>,
    cam_lights: &[Light],
) {
    if item.displace_bound == 0.0
        && !item.has_motion
        && let PrimitiveKind::Polygon(poly) = &prim.kind
    {
        let mv = params.view_matrix * item.transform;
        if poly
            .vertices
            .iter()
            .all(|&v| mv.mul_point(v).z < params.near_clip)
        {
            return;
        }
    }

    let mvp = params.projection * (params.view_matrix * item.transform);
    let mut screen_area = compute_screen_area(prim, &mvp, params.xres, params.yres);

    if item.displace_bound > 0.0 {
        let db = displace_bound_in_obj(
            item.displace_bound,
            &item.displace_coordsys,
            &item.transform,
        );
        let mut bounds = prim.bound();
        bounds.min.x -= db;
        bounds.min.y -= db;
        bounds.min.z -= db;
        bounds.max.x += db;
        bounds.max.y += db;
        bounds.max.z += db;
        let ea = screen_area_from_bounds(&bounds, &mvp, params.xres, params.yres);
        if ea > screen_area {
            screen_area = ea;
        }
    }

    let shading_rate_sq = item.shading_rate * item.shading_rate;
    let area_threshold = (MAX_GRID_AREA as f32) * shading_rate_sq;

    let poly_len = match &prim.kind {
        PrimitiveKind::Polygon(poly) => Some(poly.vertices.len()),
        _ => None,
    };
    let must_split_polygon = poly_len.is_some_and(|n| n > 4) && depth < 32;
    let is_simple_polygon = poly_len.is_some_and(|n| n <= 4);

    let need_more_splits = (depth < MIN_SPLIT_DEPTH && !is_simple_polygon)
        || (screen_area >= area_threshold && depth < MAX_SPLIT_DEPTH);

    if need_more_splits || must_split_polygon {
        let children = prim.split();
        for child in &children {
            process_item_recursive(item, child, depth + 1, out_mpolys, bufs, params, cam_lights);
        }
        return;
    }

    let grid_size = compute_grid_size(screen_area, item.shading_rate);
    let mut grid = MicroGrid::new(grid_size, grid_size);

    bufs.stats.total_grids += 1;
    bufs.stats.grids_this_bucket += 1;
    if (1..=MAX_GRID_SIZE).contains(&grid_size) {
        bufs.stats.grids_by_size[grid_size] += 1;
    }

    prim.dice(grid_size, grid_size, &mut grid);

    let model = item.transform;
    let model_t1 = item.transform_t1;
    let has_motion = item.has_motion;
    let view = params.view_matrix;
    let proj = params.projection;

    let model_inv = model.inverse();
    let model_inv_tr = model_inv.transpose();

    let xform_ctx = TransformContext {
        world_to_camera: view,
        camera_to_world: view.inverse(),
        object_to_world: model,
        world_to_object: model_inv,
        shader_to_world: item.shader_to_world,
        camera_to_screen: proj,
        named_systems: params.named_coord_sys.to_vec(),
        xres: params.xres,
        yres: params.yres,
        near_clip: params.near_clip,
        far_clip: params.far_clip,
    };

    let nverts = grid_size * grid_size;
    let scratch = &mut bufs.grid_scratch;

    for i in 0..nverts {
        let pos_obj = grid.positions[i];
        let norm_obj = grid.normals[i];

        let pos_world = model.mul_point(pos_obj);
        let norm_world = model_inv_tr.mul_dir(norm_obj).normalize();

        scratch.world_positions[i] = pos_world;
        scratch.cam_positions[i] = view.mul_point(pos_world);
        scratch.cam_normals[i] = view.mul_dir(norm_world).normalize();

        if scratch.cam_positions[i].z < params.near_clip {
            scratch.screen_pos[i] = Vec3::new(-1e9, -1e9, 1e30);
        } else {
            let pos_ndc = proj.mul_point(scratch.cam_positions[i]);
            let rx = (pos_ndc.x + 1.0) * 0.5 * (params.ss_xres as f32);
            let ry = (1.0 - (pos_ndc.y + 1.0) * 0.5) * (params.ss_yres as f32);
            scratch.screen_pos[i] = Vec3::new(rx, ry, scratch.cam_positions[i].z);
        }

        if has_motion {
            let pos_world_t1 = model_t1.mul_point(pos_obj);
            let pos_cam_t1 = view.mul_point(pos_world_t1);
            if pos_cam_t1.z < params.near_clip {
                scratch.screen_pos_t1[i] = Vec3::new(-1e9, -1e9, 1e30);
            } else {
                let pos_ndc_t1 = proj.mul_point(pos_cam_t1);
                let rx_t1 = (pos_ndc_t1.x + 1.0) * 0.5 * (params.ss_xres as f32);
                let ry_t1 = (1.0 - (pos_ndc_t1.y + 1.0) * 0.5) * (params.ss_yres as f32);
                scratch.screen_pos_t1[i] = Vec3::new(rx_t1, ry_t1, pos_cam_t1.z);
            }
        }
    }

    if scratch.cam_positions[..nverts]
        .iter()
        .all(|p| p.z < params.near_clip)
    {
        return;
    }

    let mut grid_min_x = i32::MAX;
    let mut grid_max_x = -1_i32;
    let mut grid_min_y = i32::MAX;
    let mut grid_max_y = -1_i32;
    let mut grid_min_depth = 1e30_f32;

    for i in 0..nverts {
        let sx = scratch.screen_pos[i].x.floor() as i32;
        let sy = scratch.screen_pos[i].y.floor() as i32;
        grid_min_x = grid_min_x.min(sx);
        grid_max_x = grid_max_x.max(sx);
        grid_min_y = grid_min_y.min(sy);
        grid_max_y = grid_max_y.max(sy);
        grid_min_depth = grid_min_depth.min(scratch.screen_pos[i].z);

        if has_motion {
            let sx_t1 = scratch.screen_pos_t1[i].x.floor() as i32;
            let sy_t1 = scratch.screen_pos_t1[i].y.floor() as i32;
            grid_min_x = grid_min_x.min(sx_t1);
            grid_max_x = grid_max_x.max(sx_t1);
            grid_min_y = grid_min_y.min(sy_t1);
            grid_max_y = grid_max_y.max(sy_t1);
            grid_min_depth = grid_min_depth.min(scratch.screen_pos_t1[i].z);
        }
    }

    if let Some(hiz) = bufs.global_hiz.as_ref()
        && hiz.test_occluded(
            grid_min_x,
            grid_min_y,
            grid_max_x,
            grid_max_y,
            grid_min_depth,
        )
    {
        bufs.stats.grids_culled += 1;
        bufs.grid_counter += 1;
        return;
    }

    bufs.stats.grids_shaded += 1;

    // Displacement pre-pass so `calculatenormal()` sees all displaced neighbors.
    let use_displace_prepass = item.displace_bound > 0.0 && item.shader.is_some();
    if use_displace_prepass && let Some(shader) = &item.shader {
        scratch.predisplace_positions[..nverts].copy_from_slice(&scratch.cam_positions[..nverts]);
        for j in 0..nverts {
            let mut prectx = ShaderContext {
                p: scratch.cam_positions[j],
                p_world: scratch.world_positions[j],
                n: scratch.cam_normals[j],
                i: scratch.cam_positions[j],
                cs: item.color,
                os: item.opacity,
                u: grid.s_coords[j],
                v: grid.t_coords[j],
                du: 0.0,
                dv: 0.0,
                ci: Color::BLACK,
                oi: Color::BLACK,
                lights: &[],
                grid_id: bufs.grid_counter,
                vertex_index: j,
                primvars: &prim.primvars,
                ps: Vec3::ZERO,
                l_out: Vec3::ZERO,
                cl_out: Color::BLACK,
                transform_ctx: Some(&xform_ctx),
                displaced_grid: Some(&scratch.cam_positions[..nverts]),
                displaced_grid_size: grid_size,
            };
            shader.execute(&mut prectx, params.vm_callbacks);
            scratch.predisplace_positions[j] = prectx.p;
        }
    }

    for i in 0..nverts {
        let gx = i % grid_size;
        let gy = i / grid_size;

        let (screen_dx_u, screen_dy_u, tex_ds, tex_dt_u) = if gx < grid_size - 1 {
            let r = i + 1;
            (
                scratch.screen_pos[r].x - scratch.screen_pos[i].x,
                scratch.screen_pos[r].y - scratch.screen_pos[i].y,
                grid.s_coords[r] - grid.s_coords[i],
                grid.t_coords[r] - grid.t_coords[i],
            )
        } else if gx > 0 {
            let l = i - 1;
            (
                scratch.screen_pos[i].x - scratch.screen_pos[l].x,
                scratch.screen_pos[i].y - scratch.screen_pos[l].y,
                grid.s_coords[i] - grid.s_coords[l],
                grid.t_coords[i] - grid.t_coords[l],
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        let (screen_dx_v, screen_dy_v, tex_ds_v, tex_dt) = if gy < grid_size - 1 {
            let d = i + grid_size;
            (
                scratch.screen_pos[d].x - scratch.screen_pos[i].x,
                scratch.screen_pos[d].y - scratch.screen_pos[i].y,
                grid.s_coords[d] - grid.s_coords[i],
                grid.t_coords[d] - grid.t_coords[i],
            )
        } else if gy > 0 {
            let u = i - grid_size;
            (
                scratch.screen_pos[i].x - scratch.screen_pos[u].x,
                scratch.screen_pos[i].y - scratch.screen_pos[u].y,
                grid.s_coords[i] - grid.s_coords[u],
                grid.t_coords[i] - grid.t_coords[u],
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        let screen_dist_u = (screen_dx_u * screen_dx_u + screen_dy_u * screen_dy_u).sqrt();
        let screen_dist_v = (screen_dx_v * screen_dx_v + screen_dy_v * screen_dy_v).sqrt();
        let tex_dist_u = (tex_ds * tex_ds + tex_dt_u * tex_dt_u).sqrt();
        let tex_dist_v = (tex_ds_v * tex_ds_v + tex_dt * tex_dt).sqrt();

        const MIN_SCREEN_DIST: f32 = 0.5;
        const MAX_FILTER: f32 = 1.0;

        let filter_u = if screen_dist_u > MIN_SCREEN_DIST {
            tex_dist_u / screen_dist_u
        } else if tex_dist_u > 0.001 {
            MAX_FILTER
        } else {
            0.0
        };

        let filter_v = if screen_dist_v > MIN_SCREEN_DIST {
            tex_dist_v / screen_dist_v
        } else if tex_dist_v > 0.001 {
            MAX_FILTER
        } else {
            0.0
        };

        let filter_width = filter_u.max(filter_v);
        let displaced_slice = if use_displace_prepass {
            &scratch.predisplace_positions[..nverts]
        } else {
            &scratch.cam_positions[..nverts]
        };

        let mut shctx = ShaderContext {
            p: scratch.cam_positions[i],
            p_world: scratch.world_positions[i],
            n: scratch.cam_normals[i],
            i: scratch.cam_positions[i],
            cs: item.color,
            os: item.opacity,
            u: grid.s_coords[i],
            v: grid.t_coords[i],
            du: filter_width,
            dv: filter_width,
            ci: Color::BLACK,
            oi: Color::WHITE,
            lights: cam_lights,
            grid_id: bufs.grid_counter,
            vertex_index: i,
            primvars: &prim.primvars,
            ps: Vec3::ZERO,
            l_out: Vec3::ZERO,
            cl_out: Color::BLACK,
            transform_ctx: Some(&xform_ctx),
            displaced_grid: Some(displaced_slice),
            displaced_grid_size: grid_size,
        };

        if item.is_matte {
            shctx.ci = Color::BLACK;
            shctx.oi = Color::WHITE;
        } else {
            if let Some(shader) = &item.shader {
                shader.execute(&mut shctx, params.vm_callbacks);
            } else {
                shctx.ci = item.color;
                shctx.oi = shctx.os;
            }
            if let Some(atmo) = &item.atmosphere_shader {
                atmo.execute(&mut shctx, params.vm_callbacks);
            }
        }

        grid.colors[i] = shctx.ci;
        grid.opacities[i] = shctx.oi;
        scratch.cam_positions[i] = shctx.p;
    }

    if item.displace_bound > 0.0 {
        for i in 0..nverts {
            if scratch.cam_positions[i].z < params.near_clip {
                scratch.screen_pos[i] = Vec3::new(-1e9, -1e9, 1e30);
            } else {
                let ndc = proj.mul_point(scratch.cam_positions[i]);
                let rx = (ndc.x + 1.0) * 0.5 * (params.ss_xres as f32);
                let ry = (1.0 - (ndc.y + 1.0) * 0.5) * (params.ss_yres as f32);
                scratch.screen_pos[i] = Vec3::new(rx, ry, scratch.cam_positions[i].z);
            }
        }
    }

    let screen_t1 = has_motion.then_some(&scratch.screen_pos_t1[..nverts]);
    grid_to_mpolys_motion(
        &grid,
        &scratch.screen_pos[..nverts],
        screen_t1,
        item,
        out_mpolys,
        &mut bufs.stats,
    );

    bufs.grid_counter += 1;
}

fn grid_to_mpolys_motion(
    grid: &MicroGrid,
    screen_pos: &[Vec3],
    screen_pos_t1: Option<&[Vec3]>,
    item: &RenderItem,
    out_list: &mut Vec<Micropolygon>,
    stats: &mut RenderStats,
) {
    let w = grid.width;
    let h = grid.height;

    for j in 0..(h - 1) {
        for i in 0..(w - 1) {
            let i00 = j * w + i;
            let i10 = j * w + (i + 1);
            let i01 = (j + 1) * w + i;
            let i11 = (j + 1) * w + (i + 1);

            let v0 = screen_pos[i00];
            let v1 = screen_pos[i10];
            let v2 = screen_pos[i11];
            let v3 = screen_pos[i01];

            if v0.x < -1e8 || v1.x < -1e8 || v2.x < -1e8 || v3.x < -1e8 {
                continue;
            }

            let v = [v0, v1, v2, v3];
            let v_t1 = if let Some(t1) = screen_pos_t1 {
                [t1[i00], t1[i10], t1[i11], t1[i01]]
            } else {
                v
            };

            let c = [
                grid.colors[i00],
                grid.colors[i10],
                grid.colors[i11],
                grid.colors[i01],
            ];
            let o = [
                grid.opacities[i00],
                grid.opacities[i10],
                grid.opacities[i11],
                grid.opacities[i01],
            ];

            let center = Color::new(
                (c[0].r + c[1].r + c[2].r + c[3].r) * 0.25,
                (c[0].g + c[1].g + c[2].g + c[3].g) * 0.25,
                (c[0].b + c[1].b + c[2].b + c[3].b) * 0.25,
            );
            let center_opacity = Color::new(
                (o[0].r + o[1].r + o[2].r + o[3].r) * 0.25,
                (o[0].g + o[1].g + o[2].g + o[3].g) * 0.25,
                (o[0].b + o[1].b + o[2].b + o[3].b) * 0.25,
            );

            let mut min_x = v[0].x;
            let mut max_x = v[0].x;
            let mut min_y = v[0].y;
            let mut max_y = v[0].y;
            for pt in &v[1..] {
                min_x = min_x.min(pt.x);
                max_x = max_x.max(pt.x);
                min_y = min_y.min(pt.y);
                max_y = max_y.max(pt.y);
            }
            if item.has_motion {
                for pt in &v_t1 {
                    min_x = min_x.min(pt.x);
                    max_x = max_x.max(pt.x);
                    min_y = min_y.min(pt.y);
                    max_y = max_y.max(pt.y);
                }
            }

            stats.total_micropolygons += 1;
            stats.mpolys_this_bucket += 1;

            out_list.push(Micropolygon {
                v,
                v_t1,
                has_motion: item.has_motion,
                motion_t0: item.motion_t0,
                motion_t1: item.motion_t1,
                c,
                o,
                center,
                center_opacity,
                min_x: min_x.floor() as i32,
                min_y: min_y.floor() as i32,
                max_x: max_x.ceil() as i32,
                max_y: max_y.ceil() as i32,
                orientation_flipped: item.orientation_flipped,
                sides: item.sides,
                is_matte: item.is_matte,
            });
        }
    }
}

#[inline]
fn edge_function(v0: Vec3, v1: Vec3, px: f32, py: f32) -> f32 {
    (px - v0.x) * (v1.y - v0.y) - (py - v0.y) * (v1.x - v0.x)
}

#[inline]
fn spatial_jitter(x: i32, y: i32) -> (f32, f32) {
    let hash = (x as u32).wrapping_mul(127_717) ^ (y as u32).wrapping_mul(94_531);
    let jx = ((hash & 0xffff) as f32 / 65_536.0) - 0.5;
    let jy = (((hash >> 16) & 0xffff) as f32 / 65_536.0) - 0.5;
    (jx, jy)
}

#[inline]
fn temporal_hash(x: i32, y: i32, ss_x: i32, ss_y: i32, jitter_enabled: bool) -> f32 {
    let sub_x = x.rem_euclid(ss_x);
    let sub_y = y.rem_euclid(ss_y);
    let total_samples = ss_x * ss_y;

    let tile_x = x.div_euclid(ss_x);
    let tile_y = y.div_euclid(ss_y);
    let tile_hash =
        (tile_x as u32).wrapping_mul(73_856_093) ^ (tile_y as u32).wrapping_mul(19_349_663);

    let base_idx = sub_y * ss_x + sub_x;
    let sample_idx = (base_idx + (tile_hash % (total_samples as u32)) as i32) % total_samples;

    let jitter = if jitter_enabled {
        let pixel_hash = (x as u32).wrapping_mul(127_717) ^ (y as u32).wrapping_mul(94_531);
        (pixel_hash & 0xffff) as f32 / 65_536.0
    } else {
        0.5
    };

    (sample_idx as f32 + jitter) / (total_samples as f32)
}

#[inline]
fn get_time_slice_idx(x: i32, y: i32, ss_x: i32, ss_y: i32) -> usize {
    let sub_x = x.rem_euclid(ss_x);
    let sub_y = y.rem_euclid(ss_y);
    let total_samples = ss_x * ss_y;

    let tile_x = x.div_euclid(ss_x);
    let tile_y = y.div_euclid(ss_y);
    let tile_hash =
        (tile_x as u32).wrapping_mul(73_856_093) ^ (tile_y as u32).wrapping_mul(19_349_663);

    let base_idx = sub_y * ss_x + sub_x;
    ((base_idx + (tile_hash % (total_samples as u32)) as i32) % total_samples) as usize
}

fn precompute_motion_cache(
    mpoly: &Micropolygon,
    ss_x: i32,
    ss_y: i32,
    shutter_open: f32,
    shutter_close: f32,
) -> Vec<TimeSlice> {
    let total_samples = ((ss_x * ss_y) as usize).min(MAX_MOTION_TIME_SAMPLES);
    let motion_range = mpoly.motion_t1 - mpoly.motion_t0;
    let degenerate_motion = motion_range.abs() < 1e-6;
    let mut slices = Vec::with_capacity(total_samples);

    for slice_idx in 0..total_samples {
        let pixel_t = (slice_idx as f32 + 0.5) / (total_samples as f32);
        let world_time = shutter_open + pixel_t * (shutter_close - shutter_open);
        let t = if degenerate_motion {
            0.0
        } else {
            ((world_time - mpoly.motion_t0) / motion_range).clamp(0.0, 1.0)
        };

        let v = [
            mpoly.v[0].lerp(mpoly.v_t1[0], t),
            mpoly.v[1].lerp(mpoly.v_t1[1], t),
            mpoly.v[2].lerp(mpoly.v_t1[2], t),
            mpoly.v[3].lerp(mpoly.v_t1[3], t),
        ];

        let area1 = edge_function(v[0], v[1], v[3].x, v[3].y);
        let area2 = edge_function(v[1], v[2], v[3].x, v[3].y);

        let mut min_x = v[0].x;
        let mut max_x = v[0].x;
        let mut min_y = v[0].y;
        let mut max_y = v[0].y;
        for pt in &v[1..] {
            min_x = min_x.min(pt.x);
            max_x = max_x.max(pt.x);
            min_y = min_y.min(pt.y);
            max_y = max_y.max(pt.y);
        }

        slices.push(TimeSlice {
            v,
            area1,
            area2,
            min_x: min_x.floor() as i32,
            min_y: min_y.floor() as i32,
            max_x: max_x.ceil() as i32,
            max_y: max_y.ceil() as i32,
        });
    }

    slices
}

fn sample_mpoly(
    raster: &mut Rasterizer,
    bucket_samples: &mut BucketSamples,
    mpoly: &Micropolygon,
    clip_min_x: i32,
    clip_min_y: i32,
    clip_max_x: i32,
    clip_max_y: i32,
    params: &RenderParams<'_>,
) {
    let x0 = mpoly.min_x.max(clip_min_x);
    let y0 = mpoly.min_y.max(clip_min_y);
    let x1 = mpoly.max_x.min(clip_max_x);
    let y1 = mpoly.max_y.min(clip_max_y);
    if x0 > x1 || y0 > y1 {
        return;
    }

    let has_motion = mpoly.has_motion && params.shutter_close > params.shutter_open;
    let ss_x = params.pixel_samples_x.max(1);
    let ss_y = params.pixel_samples_y.max(1);
    let use_jitter = params.hider_jitter;

    let cached_slices = if has_motion && !use_jitter {
        Some(precompute_motion_cache(
            mpoly,
            ss_x,
            ss_y,
            params.shutter_open,
            params.shutter_close,
        ))
    } else {
        None
    };

    let v0_base = mpoly.v[0];
    let v1_base = mpoly.v[1];
    let v2_base = mpoly.v[2];
    let v3_base = mpoly.v[3];

    let (area1_static, area2_static) = if has_motion {
        (0.0, 0.0)
    } else {
        (
            edge_function(v0_base, v1_base, v3_base.x, v3_base.y),
            edge_function(v1_base, v2_base, v3_base.x, v3_base.y),
        )
    };

    let motion_range = mpoly.motion_t1 - mpoly.motion_t0;
    let inv_motion_range = if motion_range.abs() < 1e-6 {
        0.0
    } else {
        1.0 / motion_range
    };
    let shutter_range = params.shutter_close - params.shutter_open;
    let bucket_w = (clip_max_x - clip_min_x + 1) as usize;
    let bucket_h = (clip_max_y - clip_min_y + 1) as usize;

    for y in y0..=y1 {
        for x in x0..=x1 {
            let mut px = x as f32 + 0.5;
            let mut py = y as f32 + 0.5;
            if use_jitter {
                let (jx, jy) = spatial_jitter(x, y);
                px += jx;
                py += jy;
            }

            let (v0, v1, v2, v3, area1, area2) = if has_motion {
                if let Some(slices) = cached_slices.as_ref() {
                    let slice_idx = get_time_slice_idx(x, y, ss_x, ss_y).min(slices.len() - 1);
                    let slice = &slices[slice_idx];
                    if x < slice.min_x || x > slice.max_x || y < slice.min_y || y > slice.max_y {
                        continue;
                    }
                    (
                        slice.v[0],
                        slice.v[1],
                        slice.v[2],
                        slice.v[3],
                        slice.area1,
                        slice.area2,
                    )
                } else {
                    let pixel_t = temporal_hash(x, y, ss_x, ss_y, true);
                    let world_time = params.shutter_open + pixel_t * shutter_range;
                    let t = if inv_motion_range == 0.0 {
                        0.0
                    } else {
                        ((world_time - mpoly.motion_t0) * inv_motion_range).clamp(0.0, 1.0)
                    };

                    let nv0 = mpoly.v[0].lerp(mpoly.v_t1[0], t);
                    let nv1 = mpoly.v[1].lerp(mpoly.v_t1[1], t);
                    let nv2 = mpoly.v[2].lerp(mpoly.v_t1[2], t);
                    let nv3 = mpoly.v[3].lerp(mpoly.v_t1[3], t);

                    let bbox_min_x = nv0.x.min(nv1.x).min(nv2.x.min(nv3.x));
                    let bbox_max_x = nv0.x.max(nv1.x).max(nv2.x.max(nv3.x));
                    let bbox_min_y = nv0.y.min(nv1.y).min(nv2.y.min(nv3.y));
                    let bbox_max_y = nv0.y.max(nv1.y).max(nv2.y.max(nv3.y));
                    if px < bbox_min_x || px > bbox_max_x || py < bbox_min_y || py > bbox_max_y {
                        continue;
                    }

                    (
                        nv0,
                        nv1,
                        nv2,
                        nv3,
                        edge_function(nv0, nv1, nv3.x, nv3.y),
                        edge_function(nv1, nv2, nv3.x, nv3.y),
                    )
                }
            } else {
                (
                    v0_base,
                    v1_base,
                    v2_base,
                    v3_base,
                    area1_static,
                    area2_static,
                )
            };

            let front1 = (area1 > 0.0) ^ mpoly.orientation_flipped;
            let front2 = (area2 > 0.0) ^ mpoly.orientation_flipped;
            if mpoly.sides == 1 && !front1 && !front2 {
                continue;
            }

            let mut drawn = false;
            if area1.abs() > 1e-6 && (mpoly.sides == 2 || front1) {
                let mut w0 = edge_function(v1, v3, px, py);
                let mut w1 = edge_function(v3, v0, px, py);
                let mut w2 = edge_function(v0, v1, px, py);

                let inside = if area1 > 0.0 {
                    w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0
                } else {
                    w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0
                };
                if inside {
                    let inv_area = 1.0 / area1;
                    w0 *= inv_area;
                    w1 *= inv_area;
                    w2 *= inv_area;

                    let z = w0 * v0.z + w1 * v1.z + w2 * v3.z;
                    let (final_color, final_opacity) = match params.shading_mode {
                        ShadingMode::Center => (mpoly.center, mpoly.center_opacity),
                        ShadingMode::Vertex => (
                            Color::new(
                                w0 * mpoly.c[0].r + w1 * mpoly.c[1].r + w2 * mpoly.c[3].r,
                                w0 * mpoly.c[0].g + w1 * mpoly.c[1].g + w2 * mpoly.c[3].g,
                                w0 * mpoly.c[0].b + w1 * mpoly.c[1].b + w2 * mpoly.c[3].b,
                            ),
                            Color::new(
                                w0 * mpoly.o[0].r + w1 * mpoly.o[1].r + w2 * mpoly.o[3].r,
                                w0 * mpoly.o[0].g + w1 * mpoly.o[1].g + w2 * mpoly.o[3].g,
                                w0 * mpoly.o[0].b + w1 * mpoly.o[1].b + w2 * mpoly.o[3].b,
                            ),
                        ),
                    };

                    if params.display_mode == DisplayMode::Z {
                        let idx = (y as usize) * raster.width + (x as usize);
                        if z < raster.zbuffer[idx] {
                            raster.zbuffer[idx] = z;
                        }
                    }

                    let local_x = (x - clip_min_x) as usize;
                    let local_y = (y - clip_min_y) as usize;
                    if local_x < bucket_w && local_y < bucket_h {
                        bucket_samples.lists[local_y * bucket_w + local_x].insert(
                            z,
                            final_color,
                            final_opacity,
                            mpoly.is_matte,
                            params.far_clip,
                            params.opacity_threshold,
                        );
                    }
                    drawn = true;
                }
            }

            if !drawn && area2.abs() > 1e-6 && (mpoly.sides == 2 || front2) {
                let mut u0 = edge_function(v2, v3, px, py);
                let mut u1 = edge_function(v3, v1, px, py);
                let mut u2 = edge_function(v1, v2, px, py);

                let inside2 = if area2 > 0.0 {
                    u0 >= 0.0 && u1 >= 0.0 && u2 >= 0.0
                } else {
                    u0 <= 0.0 && u1 <= 0.0 && u2 <= 0.0
                };
                if inside2 {
                    let inv_area = 1.0 / area2;
                    u0 *= inv_area;
                    u1 *= inv_area;
                    u2 *= inv_area;

                    let z = u0 * v1.z + u1 * v2.z + u2 * v3.z;
                    let (final_color, final_opacity) = match params.shading_mode {
                        ShadingMode::Center => (mpoly.center, mpoly.center_opacity),
                        ShadingMode::Vertex => (
                            Color::new(
                                u0 * mpoly.c[1].r + u1 * mpoly.c[2].r + u2 * mpoly.c[3].r,
                                u0 * mpoly.c[1].g + u1 * mpoly.c[2].g + u2 * mpoly.c[3].g,
                                u0 * mpoly.c[1].b + u1 * mpoly.c[2].b + u2 * mpoly.c[3].b,
                            ),
                            Color::new(
                                u0 * mpoly.o[1].r + u1 * mpoly.o[2].r + u2 * mpoly.o[3].r,
                                u0 * mpoly.o[1].g + u1 * mpoly.o[2].g + u2 * mpoly.o[3].g,
                                u0 * mpoly.o[1].b + u1 * mpoly.o[2].b + u2 * mpoly.o[3].b,
                            ),
                        ),
                    };

                    if params.display_mode == DisplayMode::Z {
                        let idx = (y as usize) * raster.width + (x as usize);
                        if z < raster.zbuffer[idx] {
                            raster.zbuffer[idx] = z;
                        }
                    }

                    let local_x = (x - clip_min_x) as usize;
                    let local_y = (y - clip_min_y) as usize;
                    if local_x < bucket_w && local_y < bucket_h {
                        bucket_samples.lists[local_y * bucket_w + local_x].insert(
                            z,
                            final_color,
                            final_opacity,
                            mpoly.is_matte,
                            params.far_clip,
                            params.opacity_threshold,
                        );
                    }
                }
            }
        }
    }
}

fn screen_area_from_bounds(b: &rhayes_core::Bounds3, mvp: &Mat4, xres: i32, yres: i32) -> f32 {
    let corners = [
        Vec3::new(b.min.x, b.min.y, b.min.z),
        Vec3::new(b.max.x, b.min.y, b.min.z),
        Vec3::new(b.min.x, b.max.y, b.min.z),
        Vec3::new(b.max.x, b.max.y, b.min.z),
        Vec3::new(b.min.x, b.min.y, b.max.z),
        Vec3::new(b.max.x, b.min.y, b.max.z),
        Vec3::new(b.min.x, b.max.y, b.max.z),
        Vec3::new(b.max.x, b.max.y, b.max.z),
    ];
    let mut min_x = 1e30_f32;
    let mut max_x = -1e30_f32;
    let mut min_y = 1e30_f32;
    let mut max_y = -1e30_f32;
    for c in corners {
        let ndc = mvp.mul_point(c);
        let rx = (ndc.x + 1.0) * 0.5 * (xres as f32);
        let ry = (1.0 - (ndc.y + 1.0) * 0.5) * (yres as f32);
        min_x = min_x.min(rx);
        max_x = max_x.max(rx);
        min_y = min_y.min(ry);
        max_y = max_y.max(ry);
    }
    let w = (max_x - min_x).max(0.0);
    let h = (max_y - min_y).max(0.0);
    w * h
}

fn compute_screen_area(prim: &Primitive, mvp: &Mat4, xres: i32, yres: i32) -> f32 {
    let mut min_x = 1e30_f32;
    let mut max_x = -1e30_f32;
    let mut min_y = 1e30_f32;
    let mut max_y = -1e30_f32;

    for j in 0..=2 {
        let v = prim.v_min + (prim.v_max - prim.v_min) * (j as f32 / 2.0);
        for i in 0..=2 {
            let u = prim.u_min + (prim.u_max - prim.u_min) * (i as f32 / 2.0);
            let pos_obj = prim.eval_point(u, v);
            let p_ndc = mvp.mul_point(pos_obj);
            let rx = (p_ndc.x + 1.0) * 0.5 * (xres as f32);
            let ry = (1.0 - (p_ndc.y + 1.0) * 0.5) * (yres as f32);
            min_x = min_x.min(rx);
            max_x = max_x.max(rx);
            min_y = min_y.min(ry);
            max_y = max_y.max(ry);
        }
    }

    let width = (max_x - min_x).max(0.0);
    let height = (max_y - min_y).max(0.0);
    width * height
}

fn compute_grid_size(screen_area: f32, shading_rate: f32) -> usize {
    let sr = if shading_rate <= 0.0 {
        1.0
    } else {
        shading_rate
    };
    let target_cells = screen_area / sr;
    let grid_size = (target_cells.sqrt() + 1.5) as usize;
    grid_size.clamp(MIN_GRID_SIZE, MAX_GRID_SIZE)
}

fn downsample_with_filter(
    ss_image: &Image,
    xres: usize,
    yres: usize,
    sx: usize,
    sy: usize,
    filter: PixelFilter,
    filter_width_x: f32,
    filter_width_y: f32,
) -> Image {
    let mut final_image = Image::new(xres, yres);
    for py in 0..yres {
        for px in 0..xres {
            let mut r = 0.0_f32;
            let mut g = 0.0_f32;
            let mut b = 0.0_f32;
            let mut or_ = 0.0_f32;
            let mut og = 0.0_f32;
            let mut ob = 0.0_f32;
            let mut weight_sum = 0.0_f32;

            for ssy in 0..sy {
                for ssx in 0..sx {
                    let src_x = px * sx + ssx;
                    let src_y = py * sy + ssy;

                    let rel_x = ((ssx as f32 + 0.5) / sx as f32 - 0.5) * filter_width_x;
                    let rel_y = ((ssy as f32 + 0.5) / sy as f32 - 0.5) * filter_width_y;
                    let w = filter.eval(rel_x, rel_y, filter_width_x, filter_width_y);

                    let c = ss_image.get_pixel(src_x, src_y);
                    r += c.r * w;
                    g += c.g * w;
                    b += c.b * w;

                    let o = ss_image.opacities[src_y * ss_image.width + src_x];
                    or_ += o.r * w;
                    og += o.g * w;
                    ob += o.b * w;

                    weight_sum += w;
                }
            }

            if weight_sum > 0.0 {
                r /= weight_sum;
                g /= weight_sum;
                b /= weight_sum;
                or_ /= weight_sum;
                og /= weight_sum;
                ob /= weight_sum;
            }

            final_image.set_pixel_with_opacity(
                px,
                py,
                Color::new(r, g, b),
                Color::new(or_, og, ob),
            );
        }
    }
    final_image
}

fn print_progress(current: usize, total: usize, start_time: Instant) {
    if total == 0 {
        return;
    }
    let pct = (current as f64 / total as f64) * 100.0;
    let elapsed = start_time.elapsed().as_secs_f64();
    let eta = if current > 0 {
        (elapsed / current as f64) * (total - current) as f64
    } else {
        0.0
    };
    const BAR_WIDTH: usize = 40;
    let filled = BAR_WIDTH * current / total;

    eprint!("\r[");
    for i in 0..BAR_WIDTH {
        eprint!("{}", if i < filled { '#' } else { '.' });
    }
    eprint!(
        "] {current}/{total} ({pct:.1}%) {:02}:{:02} ETA {:02}:{:02}",
        (elapsed / 60.0) as u64,
        (elapsed as u64) % 60,
        (eta / 60.0) as u64,
        (eta as u64) % 60,
    );
    let _ = std::io::stderr().flush();
}
