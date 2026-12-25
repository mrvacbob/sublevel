//! Import-time texture enhancement (`sl-import --enhance`): deterministic, offline image filters
//! that make 64/128-texel palette textures hold up on a modern screen without changing what
//! they depict.
//!
//! Pipeline for one wall / floor texture (wrapping at the edges, since textures tile):
//! 1. [`dedither`]: a weak edge-preserving 3x3 filter that only acts on checkerboard (Nyquist)
//!    energy, so ordered dither is evened out while grain, panel lines and lettering stay.
//! 2. [`upscale_to`]: directional cubic interpolation (DCCI, Zhou et al. 2012) to twice the
//!    output size gives the shape of every edge; each texel then snaps to the nearby *source*
//!    colours closest to it, so edges come out hard and flats keep their palette colours instead
//!    of a soft ramp; averaging 2x2 antialiases the contours.
//! 3. [`add_grain`]: fine detail below the source's texel size, taken from the texture's own
//!    high-pass at a quarter of the scale, as strong as the grain already at that spot. Flat
//!    paint, screens and lettering get none.
//! 4. [`back_project`]: corrections until the result, box-filtered down, is the source again. At
//!    normal viewing distance (where mips take over) the enhanced set therefore looks like the
//!    original, neither softer nor duller.
//! 5. [`height_map`] and [`normal_map`]: a band-pass of the structure layer's luminance (dark
//!    seams become grooves, bright panels raised) as a tangent-space normal map, OpenGL convention.
//!
//! Exceptions: speckle such as gravel or grass ([`noisiness`]) has no edges to trace and is
//! interpolated evenly instead; lit parts (the glow mask) get hard contours with no ramps; screens
//! full of text and icons are only repeated texel by texel; sprites ([`enhance_sprite`]) don't wrap.
//!
//! Cutout textures bleed colour into their transparent texels first and threshold alpha after.
//! Skies ([`enhance_sky`]) are panoramas of dithered gradients: the dither is removed with a wide
//! joint filter that keeps silhouettes and stars, then they are resampled to a square layer.
//!
//! Images here are straight-alpha sRGB values in 0..1.

/// RGBA image, sRGB-encoded channels in 0..1, straight alpha.
#[derive(Debug, Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[f32; 4]>,
}

/// How a texture is used, which picks the filter strengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Opaque tiling texture.
    Opaque,
    /// Alpha-tested (portal middles, `_t` layers).
    Cutout,
    /// Sky panorama: wraps horizontally only, gentle treatment.
    Sky,
}

impl Img {
    pub fn from_rgba8(w: usize, h: usize, rgba: &[u8]) -> Img {
        let px = rgba.chunks_exact(4).take(w * h).map(|p| [p[0], p[1], p[2], p[3]].map(|v| v as f32 / 255.0)).collect();
        Img { w, h, px }
    }

    pub fn to_rgba8(&self) -> Vec<u8> {
        self.px.iter().flat_map(|p| p.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)).collect()
    }

    fn idx(&self, x: isize, y: isize, wrap_y: bool) -> usize {
        let (w, h) = (self.w as isize, self.h as isize);
        let xx = x.rem_euclid(w);
        let yy = if wrap_y { y.rem_euclid(h) } else { y.clamp(0, h - 1) };
        (yy * w + xx) as usize
    }

    fn at(&self, x: isize, y: isize, wrap_y: bool) -> [f32; 4] {
        self.px[self.idx(x, y, wrap_y)]
    }

    /// Bilinear sample at texel coordinates (0 = centre of the first texel).
    fn bilinear(&self, x: f32, y: f32, wrap_y: bool) -> [f32; 4] {
        let (x0, y0) = (x.floor(), y.floor());
        let (tx, ty) = (x - x0, y - y0);
        let (x0, y0) = (x0 as isize, y0 as isize);
        let q = [self.at(x0, y0, wrap_y), self.at(x0 + 1, y0, wrap_y), self.at(x0, y0 + 1, wrap_y), self.at(x0 + 1, y0 + 1, wrap_y)];
        std::array::from_fn(|k| (q[0][k] * (1.0 - tx) + q[1][k] * tx) * (1.0 - ty) + (q[2][k] * (1.0 - tx) + q[3][k] * tx) * ty)
    }
}

fn luma(p: [f32; 4]) -> f32 {
    0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fill the colour of transparent texels from their opaque neighbours (a few rings deep), so
/// filters that mix neighbours don't pull dark fringes in from the (arbitrary) colour under
/// alpha 0. Alpha is unchanged.
pub fn bleed(img: &mut Img, wrap_y: bool) {
    let mut known: Vec<bool> = img.px.iter().map(|p| p[3] >= 0.5).collect();
    if known.iter().all(|&k| k) || !known.iter().any(|&k| k) {
        return;
    }
    for _ in 0..16 {
        let mut changed = false;
        let mut next = known.clone();
        let snapshot = img.px.clone();
        for y in 0..img.h as isize {
            for x in 0..img.w as isize {
                let i = img.idx(x, y, wrap_y);
                if known[i] {
                    continue;
                }
                let (mut acc, mut n) = ([0f32; 3], 0f32);
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                    let j = img.idx(x + dx, y + dy, wrap_y);
                    if known[j] {
                        for k in 0..3 {
                            acc[k] += snapshot[j][k];
                        }
                        n += 1.0;
                    }
                }
                if n > 0.0 {
                    let a = img.px[i][3];
                    img.px[i] = [acc[0] / n, acc[1] / n, acc[2] / n, a];
                    next[i] = true;
                    changed = true;
                }
            }
        }
        known = next;
        if !changed {
            break;
        }
    }
}

/// Undo palette dithering: per texel, a 3x3 bilateral filter whose range sigma grows with the
/// local share of checkerboard energy (the 2x2 Haar diagonal coefficient against the two edge
/// coefficients). Smooth gradients drawn with ordered dither come out smooth; edges with real
/// contrast, which carry their energy in the edge coefficients, stay put. Two passes.
/// `strength` scales the sigma.
pub fn dedither(img: &Img, strength: f32, wrap_y: bool) -> Img {
    bilateral(img, 0.01 * strength, 0.08 * strength, 2, wrap_y)
}

/// The filter behind [`dedither`]: range sigma `base + boost * checker share`, `passes` times.
/// With a larger `base` it also strips fine grain, leaving the structure (panels, seams).
pub fn bilateral(img: &Img, base: f32, boost: f32, passes: usize, wrap_y: bool) -> Img {
    let mut cur = img.clone();
    for _ in 0..passes {
        let l: Vec<f32> = cur.px.iter().map(|&p| luma(p)).collect();
        let li = |x: isize, y: isize| l[cur.idx(x, y, wrap_y)];
        let (w, h) = (cur.w as isize, cur.h as isize);
        let ratio: Vec<f32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                let (a, b, c, d) = (li(x, y), li(x + 1, y), li(x, y + 1), li(x + 1, y + 1));
                let en = (a - b - c + d).abs();
                let eg = (a + c - b - d).abs() + (a + b - c - d).abs();
                en / (en + eg + 1e-3)
            })
            .collect();
        let mut out = cur.clone();
        for y in 0..h {
            for x in 0..w {
                let mut r = 0.0;
                for dy in -1..=0 {
                    for dx in -1..=0 {
                        r += ratio[cur.idx(x + dx, y + dy, wrap_y)];
                    }
                }
                r *= 0.25;
                let sigma = base + boost * smoothstep(0.22, 0.5, r);
                if sigma <= 1e-4 {
                    continue;
                }
                let c = cur.at(x, y, wrap_y);
                if c[3] < 0.5 {
                    continue;
                }
                let (mut acc, mut wsum) = ([0f32; 3], 0f32);
                for dy in -1..=1isize {
                    for dx in -1..=1isize {
                        let p = cur.at(x + dx, y + dy, wrap_y);
                        if p[3] < 0.5 {
                            continue;
                        }
                        let spatial = [1.0, 2.0, 1.0][(dx + 1) as usize] * [1.0, 2.0, 1.0][(dy + 1) as usize];
                        let d = (p[0] - c[0]).abs().max((p[1] - c[1]).abs()).max((p[2] - c[2]).abs()) / sigma;
                        let wgt = spatial * (-d * d).exp();
                        for k in 0..3 {
                            acc[k] += p[k] * wgt;
                        }
                        wsum += wgt;
                    }
                }
                let o = &mut out.px[cur.idx(x, y, wrap_y)];
                for k in 0..3 {
                    o[k] = acc[k] / wsum;
                }
            }
        }
        cur = out;
    }
    cur
}

fn cubic(a: [f32; 4], b: [f32; 4], c: [f32; 4], d: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|k| (-a[k] + 9.0 * b[k] + 9.0 * c[k] - d[k]) / 16.0)
}

fn mix4(a: [f32; 4], b: [f32; 4], wa: f32, wb: f32) -> [f32; 4] {
    std::array::from_fn(|k| (a[k] * wa + b[k] * wb) / (wa + wb))
}

fn clamp_to(v: [f32; 4], ns: [[f32; 4]; 4]) -> [f32; 4] {
    std::array::from_fn(|k| {
        let lo = ns.iter().map(|n| n[k]).fold(f32::MAX, f32::min);
        let hi = ns.iter().map(|n| n[k]).fold(f32::MIN, f32::max);
        v[k].clamp(lo, hi)
    })
}

/// Choose between two directional interpolations from their gradient sums (in 0..255 luma
/// units): along the smoother direction if one is clearly smoother, else a weighted blend.
fn pick(d_a: f32, d_b: f32, along_a: [f32; 4], along_b: [f32; 4]) -> [f32; 4] {
    // d_a is the gradient sum along direction a: small means a runs along an edge.
    if (1.0 + d_b) / (1.0 + d_a) > 1.15 {
        along_a
    } else if (1.0 + d_a) / (1.0 + d_b) > 1.15 {
        along_b
    } else {
        let wa = 1.0 / (1.0 + d_a.powi(5));
        let wb = 1.0 / (1.0 + d_b.powi(5));
        if wa + wb <= 0.0 { mix4(along_a, along_b, 1.0, 1.0) } else { mix4(along_a, along_b, wa, wb) }
    }
}

/// One DCCI 2x pass. Output texel (2i, 2j) is input (i, j); the rest are interpolated.
pub fn upscale2(src: &Img, wrap_y: bool) -> Img {
    let (w, h) = (src.w as isize, src.h as isize);
    let (ow, oh) = (2 * w, 2 * h);
    let mut g = Img { w: ow as usize, h: oh as usize, px: vec![[0.0; 4]; (ow * oh) as usize] };
    let lum: Vec<f32> = src.px.iter().map(|&p| luma(p) * 255.0).collect();
    let l = |x: isize, y: isize| lum[src.idx(x, y, wrap_y)];
    let p = |x: isize, y: isize| src.at(x, y, wrap_y);
    for j in 0..h {
        for i in 0..w {
            g.px[((2 * j) * ow + 2 * i) as usize] = p(i, j);
        }
    }
    // Diagonal pass: texel (2i+1, 2j+1), centred between source (i..i+1, j..j+1).
    for j in 0..h {
        for i in 0..w {
            let (mut d_dr, mut d_ur) = (0.0, 0.0);
            for y in j - 1..=j + 1 {
                for x in i - 1..=i + 1 {
                    d_dr += (l(x, y) - l(x + 1, y + 1)).abs();
                    d_ur += (l(x, y + 1) - l(x + 1, y)).abs();
                }
            }
            let dr = cubic(p(i - 1, j - 1), p(i, j), p(i + 1, j + 1), p(i + 2, j + 2));
            let ur = cubic(p(i - 1, j + 2), p(i, j + 1), p(i + 1, j), p(i + 2, j - 1));
            let v = pick(d_dr, d_ur, dr, ur);
            let v = clamp_to(v, [p(i, j), p(i + 1, j), p(i, j + 1), p(i + 1, j + 1)]);
            g.px[((2 * j + 1) * ow + 2 * i + 1) as usize] = v;
        }
    }
    // Axis pass: texels with x + y odd, from the (now known) texels with x + y even.
    let known = g.clone();
    let gl: Vec<f32> = known.px.iter().map(|&q| luma(q) * 255.0).collect();
    let q = |x: isize, y: isize| known.at(x, y, wrap_y);
    let ql = |x: isize, y: isize| gl[known.idx(x, y, wrap_y)];
    for y in 0..oh {
        for x in 0..ow {
            if (x + y) % 2 == 0 {
                continue;
            }
            let mut d_h = 0.0;
            let mut d_v = 0.0;
            for a in [-3, -1, 1] {
                d_h += (ql(x + a, y) - ql(x + a + 2, y)).abs();
                d_v += (ql(x, y + a) - ql(x, y + a + 2)).abs();
            }
            for b in [-1, 1] {
                for a in [-2, 0] {
                    d_h += (ql(x + a, y + b) - ql(x + a + 2, y + b)).abs();
                    d_v += (ql(x + b, y + a) - ql(x + b, y + a + 2)).abs();
                }
            }
            let hz = cubic(q(x - 3, y), q(x - 1, y), q(x + 1, y), q(x + 3, y));
            let vt = cubic(q(x, y - 3), q(x, y - 1), q(x, y + 1), q(x, y + 3));
            let v = pick(d_h, d_v, hz, vt);
            let v = clamp_to(v, [q(x - 1, y), q(x + 1, y), q(x, y - 1), q(x, y + 1)]);
            let i = g.idx(x, y, wrap_y);
            g.px[i] = v;
        }
    }
    g
}

fn roll(img: &Img, dx: isize, dy: isize, wrap_y: bool) -> Img {
    let mut out = img.clone();
    for y in 0..img.h as isize {
        for x in 0..img.w as isize {
            out.px[(y as usize) * img.w + x as usize] = img.at(x - dx, y - dy, wrap_y);
        }
    }
    out
}

/// Longest edge of an enhanced texture (the renderer's largest layer).
pub const MAX_OUT: usize = 1024;

/// Output scale for a `w`x`h` wall or floor texture: 4x, less for textures that are already
/// large, so nothing is written that the renderer would only scale down again.
pub fn scale_for(w: usize, h: usize) -> usize {
    match w.max(h) {
        0..=256 => 4,
        257..=512 => 2,
        _ => 1,
    }
}

/// What a texture's picture is, beyond its [`Mode`]: how its fine detail should be treated.
#[derive(Debug, Clone, Copy, Default)]
pub struct Detail<'a> {
    /// Scales the synthesised fine grain (0 = none).
    pub grain: f32,
    /// Glow mask, one byte per source texel: lit parts get hard edges.
    pub glow: Option<&'a [u8]>,
    /// The lit parts are lava or the like, not lamps.
    pub molten: bool,
    /// Text and icons: keep the source's texels as they are.
    pub pixels: bool,
}

/// Colour for one texture and the structure layer its height map is built from (upscaled, no
/// grain: grime and grain make lumpy relief, seams and panels don't). Same size for both,
/// [`scale_for`] times the source.
pub fn enhance_layers(src: &Img, mode: Mode, detail: &Detail) -> (Img, Img) {
    if mode == Mode::Sky {
        let s = enhance_sky(src);
        return (s.clone(), s);
    }
    let f = scale_for(src.w, src.h);
    let mut s = src.clone();
    bleed(&mut s, true);
    let d = dedither(&s, 0.5, true);
    let structure = upscale_smooth(&bilateral(&d, 0.07, 0.05, 3, true), f, true);
    if detail.pixels {
        return (nearest(&s, f), structure);
    }
    let mut up = upscale_colour(&d, f, detail);
    if mode == Mode::Cutout {
        for p in &mut up.px {
            p[3] = if p[3] >= 0.5 { 1.0 } else { 0.0 };
        }
    }
    (up, structure)
}

/// Every texel as an `f`x`f` block.
pub fn nearest(src: &Img, f: usize) -> Img {
    let (w, h) = (src.w * f, src.h * f);
    Img { w, h, px: (0..w * h).map(|i| src.px[(i / w / f) * src.w + (i % w) / f]).collect() }
}

/// Steps 2 to 4 of the module docs, with the exceptions for noise and for lit parts.
fn upscale_colour(d: &Img, f: usize, detail: &Detail) -> Img {
    if f <= 1 {
        return d.clone();
    }
    let mut up = upscale_to(d, f, Snap::Soft, true);
    // Speckle has no edges to follow: tracing "edges" from grain to grain draws worms.
    let noise = noisiness(d);
    if noise.iter().any(|&n| n > 0.0) {
        blend(&mut up, &upscale_even(d, f), d, f, &noise);
    }
    back_project(&mut up, d, f);
    add_grain(&mut up, d, f, detail.grain);
    back_project(&mut up, d, f);
    // Lamps and lava keep their bite: contours cut between source colours, no ramps.
    if let Some(m) = detail.glow.filter(|m| m.len() == d.px.len()) {
        let lit: Vec<f32> = m.iter().map(|&v| smoothstep(0.1, 0.4, v as f32 / 255.0)).collect();
        // One texel further, so the edge around a lit part is inside.
        let at = |x: usize, y: usize| lit[(y % d.h) * d.w + x % d.w];
        let grown: Vec<f32> = (0..lit.len())
            .map(|i| (0..9).map(|k| at(i % d.w + d.w + k % 3 - 1, i / d.w + d.h + k / 3 - 1)).fold(0.0, f32::max))
            .collect();
        blend(&mut up, &upscale_to(d, f, Snap::Hard(if detail.molten { MOLTEN_LEAN } else { 0.0 }), true), d, f, &grown);
    }
    up
}

/// Mix `other` into `up` (both `f` times `src`) by a weight per source texel.
fn blend(up: &mut Img, other: &Img, src: &Img, f: usize, weight: &[f32]) {
    let wt = Img { w: src.w, h: src.h, px: weight.iter().map(|&v| [v, 0.0, 0.0, 0.0]).collect() };
    for (i, (o, q)) in up.px.iter_mut().zip(&other.px).enumerate() {
        let (x, y) = (i % other.w, i / other.w);
        let t = wt.bilinear((x as f32 + 0.5) / f as f32 - 0.5, (y as f32 + 0.5) / f as f32 - 0.5, true)[0];
        for k in 0..3 {
            o[k] += (q[k] - o[k]) * t;
        }
    }
}

/// How much each texel's surroundings are speckle, 0..1: many texels lighter or darker than all
/// their neighbours, and no common direction.
pub fn noisiness(img: &Img) -> Vec<f32> {
    let (w, h) = (img.w, img.h);
    let l: Vec<f32> = img.px.iter().map(|&p| luma(p)).collect();
    let at = |x: isize, y: isize| l[(y.rem_euclid(h as isize) as usize) * w + x.rem_euclid(w as isize) as usize];
    let n = w * h;
    let (mut ext, mut jxx, mut jyy, mut jxy) = (vec![0f32; n], vec![0f32; n], vec![0f32; n], vec![0f32; n]);
    for i in 0..n {
        let (x, y) = ((i % w) as isize, (i / w) as isize);
        let c = l[i];
        let ring = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)].map(|(dx, dy)| at(x + dx, y + dy));
        let (lo, hi) = ring.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        ext[i] = (c > hi + 0.012 || c < lo - 0.012) as u32 as f32;
        let (gx, gy) = (at(x + 1, y) - at(x - 1, y), at(x, y + 1) - at(x, y - 1));
        (jxx[i], jyy[i], jxy[i]) = (gx * gx, gy * gy, gx * gy);
    }
    let [ext, jxx, jyy, jxy] = [ext, jxx, jyy, jxy].map(|v| blur(&v, w, h, 3));
    (0..n)
        .map(|i| {
            let tr = jxx[i] + jyy[i];
            let coherence = if tr > 1e-9 { ((jxx[i] - jyy[i]).powi(2) + 4.0 * jxy[i] * jxy[i]).sqrt() / tr } else { 1.0 };
            smoothstep(NOISE_LO, NOISE_HI, ext[i]) * (1.0 - smoothstep(0.4, 0.65, coherence))
        })
        .collect()
}

/// Share of texels that are local extremes where speckle starts, and where it is certain
/// (white noise has 2/9).
const NOISE_LO: f32 = 0.06;
const NOISE_HI: f32 = 0.11;

/// Direction-free cubic (Catmull-Rom) upscale by `f`, wrapping.
fn upscale_even(src: &Img, f: usize) -> Img {
    let taps: Vec<[f32; 4]> = (0..f)
        .map(|i| {
            let t = ((i as f32 + 0.5) / f as f32 - 0.5).rem_euclid(1.0);
            let (t2, t3) = (t * t, t * t * t);
            [0.5 * (-t3 + 2.0 * t2 - t), 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0), 0.5 * (-3.0 * t3 + 4.0 * t2 + t), 0.5 * (t3 - t2)]
        })
        .collect();
    let base = |i: usize| (i / f) as isize - (i % f < f / 2) as isize;
    let run = |img: &Img, w: usize, h: usize, horizontal: bool| -> Img {
        let px = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let t = &taps[if horizontal { x } else { y } % f];
                let mut acc = [0f32; 4];
                for (k, g) in t.iter().enumerate() {
                    let o = k as isize - 1;
                    let p = if horizontal { img.at(base(x) + o, y as isize, true) } else { img.at(x as isize, base(y) + o, true) };
                    for c in 0..4 {
                        acc[c] += p[c] * g;
                    }
                }
                acc.map(|v| v.clamp(0.0, 1.0))
            })
            .collect();
        Img { w, h, px }
    };
    run(&run(src, src.w * f, src.h, true), src.w * f, src.h * f, false)
}

/// DCCI to `2^passes` times the size, rolled so source texel centres land within a sixteenth of
/// a source texel (8x) of where they were.
fn dcci(src: &Img, passes: u32, wrap_y: bool) -> Img {
    let mut up = src.clone();
    for _ in 0..passes {
        up = upscale2(&up, wrap_y);
    }
    let r = (1isize << passes) / 2 - 1;
    if r > 0 { roll(&up, r, r, wrap_y) } else { up }
}

/// Average 2x2 blocks (plain, all channels).
fn half(img: &Img) -> Img {
    let (w, h) = (img.w / 2, img.h / 2);
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let i = 2 * y * img.w + 2 * x;
            let q = [img.px[i], img.px[i + 1], img.px[i + img.w], img.px[i + img.w + 1]];
            px.push(std::array::from_fn(|k| (q[0][k] + q[1][k] + q[2][k] + q[3][k]) * 0.25));
        }
    }
    Img { w, h, px }
}

/// Smooth edge-directed upscale by `f` (1, 2 or 4).
pub fn upscale_smooth(src: &Img, f: usize, wrap_y: bool) -> Img {
    if f <= 1 {
        return src.clone();
    }
    half(&dcci(src, f.trailing_zeros() + 1, wrap_y))
}

/// Colour distance (0..1 units) at which palette snapping lets go: steps well above it become
/// hard edges, steps below it stay smooth ramps.
const SNAP_SIGMA: f32 = 0.055;
/// The same for lit parts, where every palette step is an edge.
const HARD_SIGMA: f32 = 0.02;
/// How far the contours of molten rock lean toward the source's square texels: fully traced, its
/// small bright flecks melt into drops.
const MOLTEN_LEAN: f32 = 0.45;

/// How [`upscale_to`] pulls texels to source colours.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Snap {
    /// Near ones snap, mixes stay smooth ramps.
    Soft,
    /// Every texel takes the closest source colour, so there are no ramps at all; the shapes lean
    /// this far (0..1) toward the source's square texels.
    Hard(f32),
}

/// Edge-directed upscale by `f` (1, 2 or 4) that keeps the source's hard edges and colours: see
/// the module docs, step 2. See [`Snap`] for `snap`.
pub fn upscale_to(src: &Img, f: usize, snap: Snap, wrap_y: bool) -> Img {
    if f <= 1 {
        return src.clone();
    }
    let k = 2 * f;
    let mut hi = dcci(src, k.trailing_zeros(), wrap_y);
    let spatial: Vec<[f32; 3]> = (0..k)
        .map(|i| {
            let c = (i as f32 + 0.5) / k as f32 - 0.5;
            [-1.0f32, 0.0, 1.0].map(|o| (-(c - o) * (c - o) / 0.7).exp())
        })
        .collect();
    let (hard, lean) = match snap {
        Snap::Soft => (false, 0.0),
        Snap::Hard(lean) => (true, lean),
    };
    let sigma = if hard { HARD_SIGMA } else { SNAP_SIGMA };
    let inv = 1.0 / (2.0 * sigma * sigma);
    let w = hi.w;
    for sy in 0..src.h {
        for sx in 0..src.w {
            let nb: [[f32; 4]; 9] =
                std::array::from_fn(|i| src.at(sx as isize + (i % 3) as isize - 1, sy as isize + (i / 3) as isize - 1, wrap_y));
            for y in 0..k {
                for x in 0..k {
                    let o = &mut hi.px[(sy * k + y) * w + sx * k + x];
                    let (mut acc, mut sum) = ([0f32; 3], 1e-12f32);
                    for ch in 0..3 {
                        o[ch] += (nb[4][ch] - o[ch]) * lean;
                    }
                    let d2 = nb.map(|c| (c[0] - o[0]).powi(2) + (c[1] - o[1]).powi(2) + (c[2] - o[2]).powi(2));
                    let closest = if hard { d2.iter().copied().fold(f32::MAX, f32::min) } else { 0.0 };
                    for (i, c) in nb.iter().enumerate() {
                        let wgt = spatial[x][i % 3] * spatial[y][i / 3] * ((closest - d2[i]) * inv).exp();
                        for ch in 0..3 {
                            acc[ch] += c[ch] * wgt;
                        }
                        sum += wgt;
                    }
                    // Mixes far from every source colour keep the smooth value.
                    let t = if hard { 1.0 } else { smoothstep(0.0, 0.02, sum) };
                    for ch in 0..3 {
                        o[ch] += (acc[ch] / sum - o[ch]) * t;
                    }
                }
            }
        }
    }
    half(&hi)
}

fn to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// Nudge `up` (`f` times `src`, wrapping) until its linear-light box average over every source
/// texel matches the source, staying inside the range of the 3x3 source texels around (plus a
/// little for grain), so there are no halos.
pub fn back_project(up: &mut Img, src: &Img, f: usize) {
    let (w, h) = (src.w, src.h);
    let n = 1.0 / (f * f) as f32;
    let range: Vec<([f32; 3], [f32; 3])> = (0..w * h)
        .map(|i| {
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let p = src.at((i % w) as isize + dx, (i / w) as isize + dy, true);
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k] - 0.08 * p[k]);
                        hi[k] = hi[k].max(p[k] + 0.06 * p[k]);
                    }
                }
            }
            (lo, hi)
        })
        .collect();
    for _ in 0..3 {
        let mut err = Img { w, h, px: vec![[0.0; 4]; w * h] };
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0f32; 3];
                for dy in 0..f {
                    for dx in 0..f {
                        let p = up.px[(y * f + dy) * up.w + x * f + dx];
                        for k in 0..3 {
                            acc[k] += to_linear(p[k]);
                        }
                    }
                }
                let s = src.px[y * w + x];
                err.px[y * w + x] = [s[0] - to_srgb(acc[0] * n), s[1] - to_srgb(acc[1] * n), s[2] - to_srgb(acc[2] * n), 0.0];
            }
        }
        for y in 0..up.h {
            for x in 0..up.w {
                // Part per texel (exact), part spread so corrections don't draw squares.
                let e0 = err.px[(y / f) * w + x / f];
                let e1 = err.bilinear((x as f32 + 0.5) / f as f32 - 0.5, (y as f32 + 0.5) / f as f32 - 0.5, true);
                let (lo, hi) = range[(y / f) * w + x / f];
                let o = &mut up.px[y * w * f + x];
                for k in 0..3 {
                    o[k] = (o[k] + 0.3 * e0[k] + 0.7 * e1[k]).clamp(lo[k], hi[k]).clamp(0.0, 1.0);
                }
            }
        }
    }
}

/// Largest luma step the grain exemplar may contain: larger ones are drawing (seams, letters),
/// not surface grain.
const GRAIN_CLIP: f32 = 0.07;

/// Synthesise detail finer than the source's texels: the source's own high-pass, read one source
/// texel per output texel (so rock gets rock grain, brushed metal gets streaks, and it tiles),
/// scaled by how grainy the source is at that spot and averaging zero over each source texel.
pub fn add_grain(up: &mut Img, src: &Img, f: usize, gain: f32) {
    if gain <= 0.0 {
        return;
    }
    let (w, h) = (src.w, src.h);
    let l: Vec<f32> = src.px.iter().map(|&p| luma(p)).collect();
    let low = blur(&l, w, h, 1);
    let hp: Vec<f32> = l
        .iter()
        .zip(&low)
        .map(|(a, b)| {
            let d = a - b;
            // Fade steps out past the clip instead of saturating, so seams leave no trace.
            d * (1.0 - smoothstep(GRAIN_CLIP, 2.0 * GRAIN_CLIP, d.abs()))
        })
        .collect();
    let rms = (hp.iter().map(|v| v * v).sum::<f32>() / hp.len().max(1) as f32).sqrt();
    if rms < 1e-4 {
        return;
    }
    let act = blur(&hp.iter().map(|v| v.abs()).collect::<Vec<_>>(), w, h, 2);
    let act = Img { w, h, px: act.into_iter().map(|a| [a, 0.0, 0.0, 0.0]).collect() };
    let uw = up.w;
    let mut block = vec![0f32; f * f];
    for y in 0..h {
        for x in 0..w {
            for (i, b) in block.iter_mut().enumerate() {
                // Shift each quarter-size copy so the exemplar's layout doesn't show as a grid.
                let (gx, gy) = (x * f + i % f, y * f + i / f);
                let (cx, cy) = (gx / w, gy / h);
                *b = hp[((gy + cx * 37 + cy * 11) % h) * w + (gx + cy * 53 + cx * 17) % w];
            }
            let mean = block.iter().sum::<f32>() / (f * f) as f32;
            for (i, b) in block.iter().enumerate() {
                let (gx, gy) = (x * f + i % f, y * f + i / f);
                let a = act.bilinear((gx as f32 + 0.5) / f as f32 - 0.5, (gy as f32 + 0.5) / f as f32 - 0.5, true)[0];
                let d = gain * (b - mean) * (a / rms).min(1.5);
                let o = &mut up.px[gy * uw + gx];
                // Multiplicative, so grain keeps the hue and vanishes in black; none on lamps.
                let l = luma(*o);
                let k = 1.0 + (d * (1.0 - smoothstep(0.85, 0.97, l)) / l.max(0.12)).clamp(-0.35, 0.35);
                for ch in 0..3 {
                    o[ch] = (o[ch] * k).clamp(0.0, 1.0);
                }
            }
        }
    }
}

/// Resample to `w`x`h` with a triangle filter as wide as the larger texel (antialiased both
/// ways), wrapping in x and clamping in y.
fn resize(img: &Img, w: usize, h: usize) -> Img {
    let taps = |n: usize, m: usize| -> Vec<Vec<(isize, f32)>> {
        let s = n as f32 / m as f32;
        let r = s.max(1.0);
        (0..m)
            .map(|i| {
                let c = (i as f32 + 0.5) * s - 0.5;
                let v: Vec<(isize, f32)> = ((c - r).ceil() as isize..=(c + r).floor() as isize)
                    .map(|j| (j, 1.0 - (j as f32 - c).abs() / r))
                    .filter(|t| t.1 > 0.0)
                    .collect();
                let sum: f32 = v.iter().map(|t| t.1).sum();
                v.into_iter().map(|(j, g)| (j, g / sum)).collect()
            })
            .collect()
    };
    let run = |src: &Img, taps: &[Vec<(isize, f32)>], horizontal: bool| -> Img {
        let (ow, oh) = if horizontal { (taps.len(), src.h) } else { (src.w, taps.len()) };
        let mut px = Vec::with_capacity(ow * oh);
        for y in 0..oh {
            for x in 0..ow {
                let mut acc = [0f32; 4];
                for &(j, g) in &taps[if horizontal { x } else { y }] {
                    let p = if horizontal { src.at(j, y as isize, false) } else { src.at(x as isize, j, false) };
                    for k in 0..4 {
                        acc[k] += p[k] * g;
                    }
                }
                px.push(acc);
            }
        }
        Img { w: ow, h: oh, px }
    };
    run(&run(img, &taps(img.w, w), true), &taps(img.h, h), false)
}

/// Sky panoramas: remove the palette dither completely (the texture is stretched over a quarter
/// turn, so leftover speckle turns into streaks), keep silhouettes and stars, and resample to at
/// most [`MAX_OUT`] square so the renderer has nothing left to stretch by pixel repetition.
pub fn enhance_sky(src: &Img) -> Img {
    let d = smooth_sky(src);
    let (w, h) = ((4 * src.w).min(MAX_OUT), (4 * src.h).min(MAX_OUT));
    // By the longer side: the filters work at twice this scale, so a huge sheet must not grow.
    let f = match src.w.max(src.h) {
        n if n >= 2 * MAX_OUT => 1,
        n if n >= MAX_OUT => 2,
        _ => 4,
    };
    // Hard edges where there is contrast (ridges, buildings, stars), smooth ramps elsewhere.
    let mut up = upscale_smooth(&d, f, false);
    if f > 1 {
        let crisp = upscale_to(&d, f, Snap::Soft, false);
        for y in 0..up.h {
            for x in 0..up.w {
                let (sx, sy) = ((x / f) as isize, (y / f) as isize);
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                for (dx, dy) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let l = luma(d.at(sx + dx, sy + dy, false));
                    lo = lo.min(l);
                    hi = hi.max(l);
                }
                let t = smoothstep(0.03, 0.1, hi - lo);
                let i = y * up.w + x;
                let c = crisp.px[i];
                for k in 0..3 {
                    up.px[i][k] += (c[k] - up.px[i][k]) * t;
                }
            }
        }
    }
    let mut out = resize(&up, w, h);
    // One 8-bit step of noise, so slow gradients don't band after quantisation.
    for (i, p) in out.px.iter_mut().enumerate() {
        let n = (i as u32).wrapping_mul(0x9E37_79B1);
        let n = (n ^ (n >> 15)).wrapping_mul(0x85EB_CA6B);
        let n = (((n ^ (n >> 13)) >> 8) as f32 / 16_777_215.0 - 0.5) / 255.0;
        for v in p.iter_mut().take(3) {
            *v = (*v + n).clamp(0.0, 1.0);
        }
    }
    out
}

/// Share of the mid-size detail lost to dither removal that is put back.
const SKY_DETAIL: f32 = 1.0;

/// Dither removal for skies: a 7x7 average weighted by similarity in a blurred guide (so dither
/// doesn't count as contrast but silhouettes do), with isolated bright outliers (stars) put back.
fn smooth_sky(src: &Img) -> Img {
    let (w, h) = (src.w as isize, src.h as isize);
    let gather = |img: &Img, r: isize, sigma: f32, guide: Option<&Img>| -> Img {
        let mut px = Vec::with_capacity(img.px.len());
        for y in 0..h {
            for x in 0..w {
                let g0 = guide.map(|g| g.at(x, y, false));
                // Palette steps, and so both dither and drawing, are finer in the dark.
                let range = 0.045 * g0.map_or(1.0, |c| (luma(c) / 0.25).clamp(0.3, 1.0));
                let (mut acc, mut sum) = ([0f32; 3], 0f32);
                for dy in -r..=r {
                    for dx in -r..=r {
                        let p = img.at(x + dx, y + dy, false);
                        let mut wgt = (-((dx * dx + dy * dy) as f32) / (2.0 * sigma * sigma)).exp();
                        if let (Some(g), Some(c)) = (guide, g0) {
                            let q = g.at(x + dx, y + dy, false);
                            let d2 = (0..3).map(|k| (q[k] - c[k]).powi(2)).sum::<f32>();
                            wgt *= (-d2 / (2.0 * range * range)).exp();
                        }
                        for k in 0..3 {
                            acc[k] += p[k] * wgt;
                        }
                        sum += wgt;
                    }
                }
                px.push([acc[0] / sum, acc[1] / sum, acc[2] / sum, img.at(x, y, false)[3]]);
            }
        }
        Img { w: img.w, h: img.h, px }
    };
    let guide = gather(src, 2, 1.0, None);
    let mut out = gather(src, 3, 1.8, Some(&guide));
    let dev: Vec<f32> = src.px.iter().zip(&out.px).map(|(a, b)| luma(*a) - luma(*b)).collect();
    for y in 0..h {
        for x in 0..w {
            let i = src.idx(x, y, false);
            if dev[i] < 0.025 {
                continue;
            }
            let (mut s, mut n) = (0.0, 0.0);
            for dy in -3..=3isize {
                for dx in -3..=3isize {
                    if dx.abs().max(dy.abs()) > 1 {
                        s += dev[src.idx(x + dx, y + dy, false)].abs();
                        n += 1.0;
                    }
                }
            }
            // Dense star fields have no quiet surroundings to stand out from: on dark sky, any
            // texel far brighter than its neighbourhood counts too.
            let dark = 1.0 - smoothstep(0.06, 0.14, luma(out.px[i]));
            let t = smoothstep(3.0, 5.0, dev[i] / (s / n + 0.003)).max(dark * smoothstep(0.035, 0.08, dev[i]));
            for k in 0..3 {
                out.px[i][k] += (src.px[i][k] - out.px[i][k]) * t;
            }
        }
    }
    // Put back drawing the filter took for dither (craters, cloud texture): what it removed,
    // blurred just enough that checkerboards cancel, where that leaves something.
    let removed = Img { w: src.w, h: src.h, px: src.px.iter().zip(&out.px).map(|(a, b)| std::array::from_fn(|k| a[k] - b[k])).collect() };
    let detail = gather(&removed, 1, 0.75, None);
    for (o, d) in out.px.iter_mut().zip(&detail.px) {
        let t = SKY_DETAIL * smoothstep(0.004, 0.016, luma(*d).abs());
        for k in 0..3 {
            o[k] = (o[k] + d[k] * t).clamp(0.0, 1.0);
        }
    }
    out
}

/// Sprites (billboards cut out by alpha, no wrapping): the same upscale by the largest factor that
/// keeps both sides within [`MAX_OUT`].
pub fn enhance_sprite(src: &Img) -> Img {
    // An empty border, so opposite edges don't see each other through the wrap.
    const PAD: usize = 4;
    let f = [4, 2].into_iter().find(|f| src.w.max(src.h) * f <= MAX_OUT).unwrap_or(1);
    if f == 1 || src.w == 0 || src.h == 0 {
        return src.clone();
    }
    let (w, h) = (src.w + 2 * PAD, src.h + 2 * PAD);
    let mut s = Img { w, h, px: vec![[0.0; 4]; w * h] };
    for y in 0..src.h {
        let to = (y + PAD) * w + PAD;
        s.px[to..to + src.w].copy_from_slice(&src.px[y * src.w..(y + 1) * src.w]);
    }
    // The outline is traced from the alpha alone: the colours next to it would pull it about.
    let mask = Img { w, h, px: s.px.iter().map(|p| [p[3]; 4]).collect() };
    let mask = upscale_smooth(&mask, f, true);
    bleed(&mut s, true);
    let up = upscale_colour(&dedither(&s, 0.5, true), f, &Detail { grain: 0.5, ..Default::default() });
    let (ow, oh) = (src.w * f, src.h * f);
    let px = (0..ow * oh)
        .map(|i| {
            let at = (i / ow + PAD * f) * up.w + i % ow + PAD * f;
            let p = up.px[at];
            [p[0], p[1], p[2], if mask.px[at][3] >= 0.5 { 1.0 } else { 0.0 }]
        })
        .collect();
    Img { w: ow, h: oh, px }
}

/// Upscale a 0..255 glow mask the same way as the lit parts of the texture (so it stays
/// registered): hard contours, or whole texels with `pixels`.
pub fn upscale_mask(w: usize, h: usize, mask: &[u8], f: usize, pixels: bool) -> Vec<u8> {
    let img = Img { w, h, px: mask.iter().map(|&m| [m as f32 / 255.0, m as f32 / 255.0, m as f32 / 255.0, 1.0]).collect() };
    let up = if pixels { nearest(&img, f) } else { upscale_to(&img, f, Snap::Hard(0.0), true) };
    up.px.iter().map(|p| (p[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect()
}

/// Separable box blur of radius `r` (wrapping), applied three times (close to a Gaussian with
/// sigma about `r`).
fn blur(v: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return v.to_vec();
    }
    let mut cur = v.to_vec();
    let mut tmp = vec![0f32; v.len()];
    let n = (2 * r + 1) as f32;
    // -r, wrapped (r may exceed a narrow texture's size).
    let (rw, rh) = (w - r % w, h - r % h);
    for _ in 0..3 {
        for y in 0..h {
            let row = &cur[y * w..(y + 1) * w];
            let mut s: f32 = (0..=2 * r).map(|k| row[(k + rw) % w]).sum();
            for x in 0..w {
                tmp[y * w + x] = s / n;
                s += row[(x + r + 1) % w] - row[(x + rw) % w];
            }
        }
        for x in 0..w {
            let mut s: f32 = (0..=2 * r).map(|k| tmp[((k + rh) % h) * w + x]).sum();
            for y in 0..h {
                cur[y * w + x] = s / n;
                s += tmp[((y + r + 1) % h) * w + x] - tmp[((y + rh) % h) * w + x];
            }
        }
    }
    cur
}

/// Height map from luminance (0 = mid height): a band-pass, fine detail plus panel-scale
/// structure, normalised so the strongest 2% of the texture reaches about +-1 (but low-contrast
/// textures are not boosted past a floor). `gate` 0..1 keeps relief only where the structure
/// is coherent (straight seams, panel edges), for man-made materials; 0 (rock) keeps all large
/// relief but drops the fine detail. Dark seams and
/// recesses come out low, bright panels high. Sizes are in texels of `img` relative to 512.
pub fn height_map(img: &Img, gate: f32) -> Vec<f32> {
    let (w, h) = (img.w, img.h);
    let s = (w.max(h) as f32 / 512.0).max(0.125);
    let l: Vec<f32> = img.px.iter().map(|&p| luma(p) * p[3] + 0.5 * (1.0 - p[3])).collect();
    let r = |x: f32| (x * s).round().max(1.0) as usize;
    // Rock and concrete: only lumps several source texels wide, or every grain becomes a bump
    // that sparkles under a moving light.
    let coarse = 1.0 - gate;
    let b1 = blur(&l, w, h, r(1.0 + 2.0 * coarse));
    let b2 = blur(&l, w, h, r(4.0 + 2.0 * coarse));
    let b3 = blur(&l, w, h, r(14.0));
    // Edge coherence from the smoothed structure tensor: 1 along straight seams and panel
    // edges, low on blotches and speckle. Relief is kept where structure is coherent.
    let at = |x: isize, y: isize| b1[(y.rem_euclid(h as isize) as usize) * w + x.rem_euclid(w as isize) as usize];
    let (mut jxx, mut jyy, mut jxy) = (vec![0f32; l.len()], vec![0f32; l.len()], vec![0f32; l.len()]);
    for y in 0..h as isize {
        for x in 0..w as isize {
            let gx = at(x + 1, y) - at(x - 1, y);
            let gy = at(x, y + 1) - at(x, y - 1);
            let i = y as usize * w + x as usize;
            jxx[i] = gx * gx;
            jyy[i] = gy * gy;
            jxy[i] = gx * gy;
        }
    }
    let (jxx, jyy, jxy) = (blur(&jxx, w, h, r(3.0)), blur(&jyy, w, h, r(3.0)), blur(&jxy, w, h, r(3.0)));
    let coherence = |i: usize| {
        let tr = jxx[i] + jyy[i];
        if tr <= 1e-9 {
            return 0.0;
        }
        let d = ((jxx[i] - jyy[i]).powi(2) + 4.0 * jxy[i] * jxy[i]).sqrt();
        (d / tr).powi(2)
    };
    let mut hm: Vec<f32> = (0..l.len())
        .map(|i| ((0.6 - 0.3 * coarse) * (b1[i] - b2[i]) + (b2[i] - b3[i])) * (1.0 - gate + gate * smoothstep(0.3, 0.75, coherence(i))))
        .collect();
    let mut mags: Vec<f32> = hm.iter().map(|v| v.abs()).collect();
    mags.sort_by(f32::total_cmp);
    let p98 = mags[(mags.len() * 98 / 100).min(mags.len() - 1)].max(0.07);
    // Soft threshold: low-contrast blotches (grime, stains) give no relief at all; only clear
    // seams, panel edges and raised parts do.
    for v in &mut hm {
        let x = *v / p98;
        *v = (x.signum() * (x.abs() - HEIGHT_THRESHOLD).max(0.0) / (1.0 - HEIGHT_THRESHOLD)).clamp(-1.5, 1.5);
    }
    blur(&hm, w, h, r(0.75 + 1.25 * coarse))
}

/// Share of the normalised height band-pass treated as flat (see [`height_map`]).
pub const HEIGHT_THRESHOLD: f32 = 0.4;

/// Tangent-space normal map (OpenGL convention: +x right, +y up the image, +z out) from a height
/// map, as RGBA8 with the height in alpha. `strength` is the slope gain: 0 is flat.
pub fn normal_map(hm: &[f32], w: usize, h: usize, strength: f32) -> Vec<u8> {
    let s = strength * w.max(h) as f32 / 512.0;
    let at = |x: isize, y: isize| hm[(y.rem_euclid(h as isize) as usize) * w + x.rem_euclid(w as isize) as usize];
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h as isize {
        for x in 0..w as isize {
            // Sobel, per texel.
            let gx = (at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2.0 * at(x - 1, y) - at(x - 1, y + 1)) / 8.0;
            let gy = (at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)) / 8.0;
            // Height rising to the right tilts the normal left; rising downward (image y)
            // tilts it up the image, which is +y here.
            let n = [-gx * s, gy * s, 1.0];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let enc = |v: f32| ((v / len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let hgt = ((at(x, y) * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out.extend_from_slice(&[enc(n[0]), enc(n[1]), enc(n[2]), hgt]);
        }
    }
    out
}

/// 64-bit FNV-1a, for the content-hash cache.
pub fn fnv1a(parts: &[&[u8]]) -> u64 {
    let mut hsh = 0xcbf2_9ce4_8422_2325u64;
    for p in parts {
        for &b in *p {
            hsh ^= b as u64;
            hsh = hsh.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hsh ^= 0xff;
        hsh = hsh.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hsh
}

/// Box-filter `img` down by an integer factor in linear light (alpha-weighted).
pub fn downsample(img: &Img, f: usize) -> Img {
    if f <= 1 {
        return img.clone();
    }
    let (w, h) = (img.w / f, img.h / f);
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0f32; 4];
            for dy in 0..f {
                for dx in 0..f {
                    let p = img.px[(y * f + dy) * img.w + x * f + dx];
                    for k in 0..3 {
                        acc[k] += to_linear(p[k]) * p[3];
                    }
                    acc[3] += p[3];
                }
            }
            let a = acc[3] / (f * f) as f32;
            let un = |v: f32| if acc[3] > 1e-6 { to_srgb(v / acc[3]) } else { 0.0 };
            px.push([un(acc[0]), un(acc[1]), un(acc[2]), a]);
        }
    }
    Img { w, h, px }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiling two-tone panel with a seam: the 4x result keeps the size contract, tiles, stays inside the source's
    /// value range (no ringing), and a checkerboard dither is flattened.
    #[test]
    fn upscale_tiles_without_ringing_and_dedither_flattens_checkers() {
        let (w, h) = (16, 16);
        let px: Vec<[f32; 4]> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let v = if x == 0 || y == 8 { 0.1 } else if x < 8 { 0.6 } else { 0.8 };
                [v, v, v, 1.0]
            })
            .collect();
        let img = Img { w, h, px };
        let up = enhance_layers(&img, Mode::Opaque, &Detail { grain: 1.0, ..Default::default() }).0;
        assert_eq!((up.w, up.h), (64, 64));
        for p in &up.px {
            assert!(p[0] >= 0.1 * 0.92 - 1e-4 && p[0] <= 0.8 * 1.06 + 1e-4, "ringing: {}", p[0]);
        }
        // Tiling: scrolling the source by some texels only scrolls the result, so the wrap seam is
        // treated like any other place.
        let plain = enhance_layers(&img, Mode::Opaque, &Detail { grain: 0.0, ..Default::default() }).0;
        let moved = roll(&enhance_layers(&roll(&img, 5, 3, true), Mode::Opaque, &Detail { grain: 0.0, ..Default::default() }).0, -20, -12, true);
        assert!(plain.px.iter().zip(&moved.px).all(|(a, b)| (a[0] - b[0]).abs() < 1e-3));

        let checker = Img {
            w: 8,
            h: 8,
            px: (0..64).map(|i| if (i % 8 + i / 8) % 2 == 0 { [0.40; 4] } else { [0.48; 4] }).map(|mut p| { p[3] = 1.0; p }).collect(),
        };
        let d = dedither(&checker, 1.0, true);
        let spread = d.px.iter().map(|p| p[0]).fold(f32::MIN, f32::max) - d.px.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
        assert!(spread < 0.02, "checker spread after dedither {spread}");
    }

    /// Sprites grow by a whole factor within the renderer's limit, and the arbitrary colour under
    /// their transparent texels never shows up in opaque ones.
    #[test]
    fn sprites_fit_the_limit_without_key_fringe() {
        let disc = |w: usize, h: usize| Img {
            w,
            h,
            px: (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w) as f32 / w as f32 - 0.5, (i / w) as f32 / h as f32 - 0.5);
                    if x * x + y * y < 0.2 { [0.8, 0.4, 0.1, 1.0] } else { [0.0, 0.0, 1.0, 0.0] }
                })
                .collect(),
        };
        for (w, h, f) in [(20, 30, 4), (300, 10, 2), (513, 8, 1)] {
            let up = enhance_sprite(&disc(w, h));
            assert_eq!((up.w, up.h), (w * f, h * f));
            assert!(up.px.iter().all(|p| p[3] < 0.5 || p[2] < 0.15));
        }
    }

    /// Seen from far enough for mips, the enhanced texture is the original: averaging each 4x4
    /// block (in linear light) gives the source back, grain and all.
    #[test]
    fn enhanced_texture_averages_back_to_the_source() {
        let (w, h) = (32, 32);
        let px = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let grain = fnv1a(&[&[x as u8, y as u8]]) % 64;
                let v = if x % 16 == 3 || y == 20 { 0.12 } else { 0.4 + grain as f32 / 640.0 };
                [v, v * 0.9, v * 0.7, 1.0]
            })
            .collect();
        let img = Img { w, h, px };
        let back = downsample(&enhance_layers(&img, Mode::Opaque, &Detail { grain: 1.0, ..Default::default() }).0, 4);
        let err = back.px.iter().zip(&img.px).map(|(a, b)| (a[0] - b[0]).abs()).sum::<f32>() / (w * h) as f32;
        assert!(err < 0.015, "mean error {err}");
    }
}
