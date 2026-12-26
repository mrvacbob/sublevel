//! Small pixel and colour helpers shared by the texture filters, detectors and review sheets.

pub(crate) fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// sRGB-encoded value (0..1) to linear light.
pub(crate) fn to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Hue in degrees, saturation and value of an sRGB pixel.
pub(crate) fn hsv(p: &[u8]) -> (f32, f32, f32) {
    let [r, g, b] = [p[0], p[1], p[2]].map(|v| v as f32 / 255.0);
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let s = if mx > 0.0 { d / mx } else { 0.0 };
    let h = if d <= 1e-6 {
        0.0
    } else if mx == r {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if mx == g {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    (h, s, mx)
}

/// Index of texel (x, y) in a `w`x`h` image that tiles in both directions.
pub(crate) fn wrap(w: usize, h: usize, x: isize, y: isize) -> usize {
    (y.rem_euclid(h as isize) as usize) * w + x.rem_euclid(w as isize) as usize
}

/// Reads a tiling `w`x`h` plane by (x, y).
pub(crate) fn wrapped<T: Copy>(v: &[T], w: usize, h: usize) -> impl Fn(isize, isize) -> T {
    move |x, y| v[wrap(w, h, x, y)]
}

/// The texels within `r` of texel `i` (itself included), row by row, wrapping.
pub(crate) fn around(w: usize, h: usize, i: usize, r: isize) -> impl Iterator<Item = usize> {
    let (x, y) = ((i % w) as isize, (i / w) as isize);
    (-r..=r).flat_map(move |dy| (-r..=r).map(move |dx| wrap(w, h, x + dx, y + dy)))
}

/// Sobel gradient at (x, y), unnormalised (8 times the slope per texel), y pointing down.
pub(crate) fn sobel(at: impl Fn(isize, isize) -> f32, x: isize, y: isize) -> (f32, f32) {
    let gx = at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2.0 * at(x - 1, y) - at(x - 1, y + 1);
    let gy = at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1);
    (gx, gy)
}

/// A one-byte-per-texel mask as opaque grey RGBA8.
pub(crate) fn gray_rgba(mask: &[u8]) -> Vec<u8> {
    mask.iter().flat_map(|&m| [m, m, m, 255]).collect()
}

/// Set pixel (x, y) of an RGBA8 image `w` wide.
pub(crate) fn put(img: &mut [u8], w: usize, x: usize, y: usize, rgba: [u8; 4]) {
    img[(y * w + x) * 4..][..4].copy_from_slice(&rgba);
}
