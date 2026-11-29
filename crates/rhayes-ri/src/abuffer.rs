//! A-buffer subpixel sample lists and Hierarchical Z-buffer (Hi-Z) occlusion culling.

use rhayes_core::Color;

/// Maximum number of mipmap levels in [`HiZBuffer`].
pub const MAX_HIZ_LEVELS: usize = 8;

/// Single depth-sorted fragment sample in an A-buffer subpixel list.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    pub(crate) z: f32,
    pub(crate) color: Color,
    pub(crate) opacity: Color,
    pub(crate) is_matte: bool,
}

/// Depth-sorted (front-to-back) sample list for one subpixel in a bucket.
#[derive(Debug, Clone)]
pub(crate) struct SubpixelList {
    pub(crate) samples: Vec<Sample>,
    pub(crate) opaque_z: f32,
}

impl SubpixelList {
    pub(crate) fn new(far_clip: f32) -> Self {
        Self {
            samples: Vec::new(),
            opaque_z: far_clip,
        }
    }

    pub(crate) fn insert(
        &mut self,
        z: f32,
        color: Color,
        opacity: Color,
        is_matte: bool,
        far_clip: f32,
        othresh: f32,
    ) -> bool {
        if z > far_clip {
            return false;
        }

        let insert_pos = self
            .samples
            .iter()
            .position(|s| z < s.z)
            .unwrap_or(self.samples.len());

        let mut vis_r = 1.0_f32;
        let mut vis_g = 1.0_f32;
        let mut vis_b = 1.0_f32;
        for s in &self.samples[..insert_pos] {
            vis_r *= 1.0 - s.opacity.r;
            vis_g *= 1.0 - s.opacity.g;
            vis_b *= 1.0 - s.opacity.b;
        }

        let min_vis = vis_r.min(vis_g.min(vis_b));
        if min_vis < (1.0 - othresh) {
            return false;
        }

        self.samples.insert(
            insert_pos,
            Sample {
                z,
                color,
                opacity,
                is_matte,
            },
        );

        self.opaque_z = far_clip;
        let mut trans_r = 1.0_f32;
        let mut trans_g = 1.0_f32;
        let mut trans_b = 1.0_f32;
        for s in &self.samples {
            trans_r *= 1.0 - s.opacity.r;
            trans_g *= 1.0 - s.opacity.g;
            trans_b *= 1.0 - s.opacity.b;
            let min_trans = trans_r.min(trans_g.min(trans_b));
            if min_trans < (1.0 - othresh) {
                self.opaque_z = s.z;
                break;
            }
        }

        true
    }

    pub(crate) fn composite(&self) -> (Color, Color) {
        let mut color = Color::BLACK;
        let mut trans_r = 1.0_f32;
        let mut trans_g = 1.0_f32;
        let mut trans_b = 1.0_f32;

        for s in &self.samples {
            if s.is_matte {
                break;
            }
            color.r += trans_r * s.color.r;
            color.g += trans_g * s.color.g;
            color.b += trans_b * s.color.b;

            trans_r *= 1.0 - s.opacity.r;
            trans_g *= 1.0 - s.opacity.g;
            trans_b *= 1.0 - s.opacity.b;
        }

        (
            color,
            Color::new(1.0 - trans_r, 1.0 - trans_g, 1.0 - trans_b),
        )
    }
}

/// Per-bucket A-buffer subpixel list grid.
#[derive(Debug, Clone)]
pub(crate) struct BucketSamples {
    pub(crate) lists: Vec<SubpixelList>,
    pub(crate) samples_x: usize,
    pub(crate) samples_y: usize,
}

impl BucketSamples {
    pub(crate) fn new(
        bucket_width: usize,
        bucket_height: usize,
        samples_x: usize,
        samples_y: usize,
        far_clip: f32,
    ) -> Self {
        let num_lists = bucket_width * bucket_height * samples_x * samples_y;
        Self {
            lists: vec![SubpixelList::new(far_clip); num_lists],
            samples_x,
            samples_y,
        }
    }
}

/// Hierarchical Z-buffer pyramid for conservative occlusion culling.
#[derive(Debug, Clone)]
pub(crate) struct HiZBuffer {
    levels: Vec<Vec<f32>>,
    widths: Vec<usize>,
    heights: Vec<usize>,
    base_offset_x: i32,
    base_offset_y: i32,
}

impl HiZBuffer {
    pub(crate) fn new(
        width: usize,
        height: usize,
        offset_x: i32,
        offset_y: i32,
        far_clip: f32,
    ) -> Self {
        let mut levels = Vec::with_capacity(MAX_HIZ_LEVELS);
        let mut widths = Vec::with_capacity(MAX_HIZ_LEVELS);
        let mut heights = Vec::with_capacity(MAX_HIZ_LEVELS);

        let mut w = width;
        let mut h = height;
        for _ in 0..MAX_HIZ_LEVELS {
            let lw = w.max(1);
            let lh = h.max(1);
            widths.push(lw);
            heights.push(lh);
            levels.push(vec![far_clip; lw * lh]);
            if w <= 1 && h <= 1 {
                break;
            }
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }

        Self {
            levels,
            widths,
            heights,
            base_offset_x: offset_x,
            base_offset_y: offset_y,
        }
    }

    pub(crate) fn test_occluded(
        &self,
        min_x: i32,
        min_y: i32,
        max_x: i32,
        max_y: i32,
        min_depth: f32,
    ) -> bool {
        if self.levels.is_empty() {
            return false;
        }
        let w0 = self.widths[0] as i32;
        let h0 = self.heights[0] as i32;

        let lmin_x = (min_x - self.base_offset_x).max(0);
        let lmin_y = (min_y - self.base_offset_y).max(0);
        let lmax_x = (max_x - self.base_offset_x).min(w0 - 1);
        let lmax_y = (max_y - self.base_offset_y).min(h0 - 1);

        if lmin_x > lmax_x || lmin_y > lmax_y {
            return false;
        }

        let w = lmax_x - lmin_x + 1;
        let h = lmax_y - lmin_y + 1;
        let size = w.max(h);

        let mut level = 0usize;
        while level < self.levels.len() - 1 && (1 << (level + 1)) <= size {
            level += 1;
        }

        let level_min_x = (lmin_x >> level) as usize;
        let level_max_x = (lmax_x >> level) as usize;
        let level_min_y = (lmin_y >> level) as usize;
        let level_max_y = (lmax_y >> level) as usize;

        let mut max_hiz_depth = -1e30_f32;
        let curr_w = self.widths[level];
        let curr_h = self.heights[level];
        for cy in level_min_y..=level_max_y {
            if cy >= curr_h {
                continue;
            }
            for cx in level_min_x..=level_max_x {
                if cx < curr_w {
                    let val = self.levels[level][cy * curr_w + cx];
                    if val > max_hiz_depth {
                        max_hiz_depth = val;
                    }
                }
            }
        }

        let epsilon = (max_hiz_depth * 0.001).max(0.1);
        min_depth > max_hiz_depth + epsilon
    }

    pub(crate) fn update_from_abuffer(
        &mut self,
        bs: &BucketSamples,
        min_x: i32,
        min_y: i32,
        max_x: i32,
        max_y: i32,
        clip_min_x: i32,
        clip_min_y: i32,
        clip_max_x: i32,
        clip_max_y: i32,
    ) {
        if self.levels.is_empty() {
            return;
        }

        let x0 = min_x.max(clip_min_x);
        let y0 = min_y.max(clip_min_y);
        let x1 = max_x.min(clip_max_x);
        let y1 = max_y.min(clip_max_y);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let bucket_w = (clip_max_x - clip_min_x + 1) as usize;
        let w0 = self.widths[0] as i32;
        let h0 = self.heights[0] as i32;

        for y in y0..=y1 {
            for x in x0..=x1 {
                let local_x = (x - clip_min_x) as usize;
                let local_y = (y - clip_min_y) as usize;

                let mut max_opaque_z = -1e30_f32;
                for sy in 0..bs.samples_y {
                    for sx in 0..bs.samples_x {
                        let list_idx = ((local_y * bucket_w + local_x) * bs.samples_y + sy)
                            * bs.samples_x
                            + sx;
                        if let Some(list) = bs.lists.get(list_idx)
                            && list.opaque_z > max_opaque_z
                        {
                            max_opaque_z = list.opaque_z;
                        }
                    }
                }

                let hiz_x = x - self.base_offset_x;
                let hiz_y = y - self.base_offset_y;
                if hiz_x >= 0 && hiz_x < w0 && hiz_y >= 0 && hiz_y < h0 {
                    let idx = (hiz_y as usize) * self.widths[0] + (hiz_x as usize);
                    if max_opaque_z < self.levels[0][idx] {
                        self.levels[0][idx] = max_opaque_z;
                    }
                }
            }
        }

        let mut lx0 = (x0 - self.base_offset_x).max(0) as usize;
        let mut ly0 = (y0 - self.base_offset_y).max(0) as usize;
        let mut lx1 = (x1 - self.base_offset_x).max(0) as usize;
        let mut ly1 = (y1 - self.base_offset_y).max(0) as usize;

        for level in 0..self.levels.len().saturating_sub(1) {
            let next_lx0 = lx0 >> 1;
            let next_ly0 = ly0 >> 1;
            let next_lx1 = lx1 >> 1;
            let next_ly1 = ly1 >> 1;

            let curr_w = self.widths[level];
            let curr_h = self.heights[level];
            let next_w = self.widths[level + 1];
            let next_h = self.heights[level + 1];

            for py in next_ly0..=next_ly1.min(next_h.saturating_sub(1)) {
                for px in next_lx0..=next_lx1.min(next_w.saturating_sub(1)) {
                    let mut m = -1e30_f32;
                    let start_x = px << 1;
                    let start_y = py << 1;
                    for dy in 0..2 {
                        let cy = start_y + dy;
                        if cy >= curr_h {
                            continue;
                        }
                        for dx in 0..2 {
                            let cx = start_x + dx;
                            if cx < curr_w {
                                let val = self.levels[level][cy * curr_w + cx];
                                if val > m {
                                    m = val;
                                }
                            }
                        }
                    }
                    self.levels[level + 1][py * next_w + px] = m;
                }
            }

            lx0 = next_lx0;
            ly0 = next_ly0;
            lx1 = next_lx1;
            ly1 = next_ly1;
        }
    }
}
