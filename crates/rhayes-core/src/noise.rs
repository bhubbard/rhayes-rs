//! Improved Perlin noise (Ken Perlin, 2002), periodic noise, and cell noise.

const PERM: [u8; 512] = [
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103, 30, 69,
    142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148, 247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219,
    203, 117, 35, 11, 32, 57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175,
    74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122, 60, 211, 133, 230,
    220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25, 63, 161, 1, 216, 80, 73, 209, 76,
    132, 187, 208, 89, 18, 169, 200, 196, 135, 130, 116, 188, 159, 86, 164, 100, 109, 198, 173,
    186, 3, 64, 52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212, 207, 206,
    59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44, 154, 163,
    70, 221, 153, 101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232,
    178, 185, 112, 104, 218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162,
    241, 81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157, 184, 84, 204,
    176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222, 114, 67, 29, 24, 72, 243, 141,
    128, 195, 78, 66, 215, 61, 156, 180, // repeat
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103, 30, 69,
    142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148, 247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219,
    203, 117, 35, 11, 32, 57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175,
    74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122, 60, 211, 133, 230,
    220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25, 63, 161, 1, 216, 80, 73, 209, 76,
    132, 187, 208, 89, 18, 169, 200, 196, 135, 130, 116, 188, 159, 86, 164, 100, 109, 198, 173,
    186, 3, 64, 52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212, 207, 206,
    59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44, 154, 163,
    70, 221, 153, 101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232,
    178, 185, 112, 104, 218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162,
    241, 81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157, 184, 84, 204,
    176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222, 114, 67, 29, 24, 72, 243, 141,
    128, 195, 78, 66, 215, 61, 156, 180,
];

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(t: f32, a: f32, b: f32) -> f32 {
    a + t * (b - a)
}

#[inline]
fn grad1(hash: u8, x: f32) -> f32 {
    if (hash & 1) != 0 { -x } else { x }
}

#[inline]
fn grad2(hash: u8, x: f32, y: f32) -> f32 {
    let h = hash & 3;
    let u = if h < 2 { x } else { y };
    let v = if h < 2 { y } else { x };
    (if (h & 1) != 0 { -u } else { u }) + (if (h & 2) != 0 { -v } else { v })
}

#[inline]
fn grad3(hash: u8, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if (h & 1) != 0 { -u } else { u }) + (if (h & 2) != 0 { -v } else { v })
}

/// 1D Perlin noise remapped to `[0, 1]`.
pub fn noise1(x: f32) -> f32 {
    let xf = x.floor();
    let xi = (xf as i32 & 255) as usize;
    let x = x - xf;
    let u = fade(x);
    let g0 = grad1(PERM[xi], x);
    let g1 = grad1(PERM[xi + 1], x - 1.0);
    lerp(u, g0, g1) * 0.5 + 0.5
}

/// 2D Perlin noise remapped to `[0, 1]`.
pub fn noise2(x: f32, y: f32) -> f32 {
    let xf = x.floor();
    let yf = y.floor();
    let xi = (xf as i32 & 255) as usize;
    let yi = (yf as i32 & 255) as usize;
    let x = x - xf;
    let y = y - yf;
    let u = fade(x);
    let v = fade(y);
    let a = usize::from(PERM[xi]) + yi;
    let b = usize::from(PERM[xi + 1]) + yi;
    let g00 = grad2(PERM[a], x, y);
    let g10 = grad2(PERM[b], x - 1.0, y);
    let g01 = grad2(PERM[a + 1], x, y - 1.0);
    let g11 = grad2(PERM[b + 1], x - 1.0, y - 1.0);
    let r = lerp(v, lerp(u, g00, g10), lerp(u, g01, g11));
    r * 0.5 + 0.5
}

/// 3D Perlin noise remapped to `[0, 1]`.
pub fn noise3(x: f32, y: f32, z: f32) -> f32 {
    let xf = x.floor();
    let yf = y.floor();
    let zf = z.floor();
    let xi = (xf as i32 & 255) as usize;
    let yi = (yf as i32 & 255) as usize;
    let zi = (zf as i32 & 255) as usize;
    let x = x - xf;
    let y = y - yf;
    let z = z - zf;
    let u = fade(x);
    let v = fade(y);
    let w = fade(z);
    let a = usize::from(PERM[xi]) + yi;
    let aa = usize::from(PERM[a]) + zi;
    let ab = usize::from(PERM[a + 1]) + zi;
    let b = usize::from(PERM[xi + 1]) + yi;
    let ba = usize::from(PERM[b]) + zi;
    let bb = usize::from(PERM[b + 1]) + zi;
    let r = lerp(
        w,
        lerp(
            v,
            lerp(u, grad3(PERM[aa], x, y, z), grad3(PERM[ba], x - 1.0, y, z)),
            lerp(
                u,
                grad3(PERM[ab], x, y - 1.0, z),
                grad3(PERM[bb], x - 1.0, y - 1.0, z),
            ),
        ),
        lerp(
            v,
            lerp(
                u,
                grad3(PERM[aa + 1], x, y, z - 1.0),
                grad3(PERM[ba + 1], x - 1.0, y, z - 1.0),
            ),
            lerp(
                u,
                grad3(PERM[ab + 1], x, y - 1.0, z - 1.0),
                grad3(PERM[bb + 1], x - 1.0, y - 1.0, z - 1.0),
            ),
        ),
    );
    r * 0.5 + 0.5
}

/// 1D periodic Perlin noise remapped to `[0, 1]`.
pub fn pnoise1(x: f32, period: f32) -> f32 {
    let period = period.max(1.0);
    let ip = period as i32;
    let xf = x.floor();
    let mut xi = (xf as i32) % ip;
    if xi < 0 {
        xi += ip;
    }
    let x1 = (xi + 1) % ip;
    let fx = x - xf;
    let u = fade(fx);
    let g0 = grad1(PERM[(xi & 255) as usize], fx);
    let g1 = grad1(PERM[(x1 & 255) as usize], fx - 1.0);
    lerp(u, g0, g1) * 0.5 + 0.5
}

/// 1D cell noise returning a deterministic value in `[0, 1]`.
pub fn cellnoise1(x: f32) -> f32 {
    let ix = x.floor() as i32;
    let mut n = ix as u32;
    n = (n << 13) ^ n;
    n = n
        .wrapping_mul(n.wrapping_mul(n).wrapping_mul(15731).wrapping_add(789_221))
        .wrapping_add(1_376_312_589);
    (n & 0x7fff_ffff) as f32 / (0x7fff_ffff_u32 as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_ranges_and_periodicity() {
        for i in -10..10 {
            let x = i as f32 * 0.37;
            let n1 = noise1(x);
            let n2 = noise2(x, x * 1.3);
            let n3 = noise3(x, x * 1.3, x * -0.7);
            let c1 = cellnoise1(x);
            assert!((0.0..=1.0).contains(&n1), "noise1({x}) = {n1}");
            assert!((0.0..=1.0).contains(&n2), "noise2 = {n2}");
            assert!((0.0..=1.0).contains(&n3), "noise3 = {n3}");
            assert!((0.0..=1.0).contains(&c1), "cellnoise1 = {c1}");
        }
        assert!((pnoise1(0.3, 4.0) - pnoise1(4.3, 4.0)).abs() < 1e-6);
    }
}
