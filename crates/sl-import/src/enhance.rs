//! Import-time texture enhancement (`sl-import --enhance`): deterministic, offline image filters
//! that make 64/128-texel palette textures hold up on a modern screen without changing what
//! they depict.
//!
//! Pipeline for one texture (all wrapping at the edges, since textures tile):
//! 1. [`dedither`]: an edge-preserving 3x3 filter whose strength follows a local measure of
//!    checkerboard (Nyquist) energy, so ordered dither and palette speckle are smoothed while
//!    panel lines and real detail, which have most of their energy at lower frequencies, stay.
//! 2. [`upscale4`]: two passes of directional cubic convolution interpolation (DCCI, Zhou et
//!    al. 2012): each new texel is interpolated along the local edge direction instead of
//!    across it, and clamped to its nearest source texels, so there is no ringing.
//! 3. [`crisp`]: a clamped unsharp mask (never leaves the local 3x3 min/max), so panel lines are
//!    crisp without halos. Skipped for skies, which only get light dedithering and no upscale.
//!    Cutout textures bleed colour into their transparent texels first and threshold alpha
//!    after, so edges stay clean.
//! 4. [`height_map`] and [`normal_map`]: a band-pass of luminance (dark seams become grooves,
//!    bright panels raised) turned into a tangent-space normal map, OpenGL convention.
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
/// `strength` scales the sigma (1 = walls, about 0.5 for skies).
pub fn dedither(img: &Img, strength: f32, wrap_y: bool) -> Img {
    bilateral(img, 0.02 * strength, 0.08 * strength, 2, wrap_y)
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

/// Two DCCI passes, then a one-texel roll so texel centres line up with the source's (each pass
/// puts source texel i at output 2i, which is a quarter source texel off-centre; after two
/// passes the error is 3/8 of a source texel, and rolling by one output texel leaves 1/8).
pub fn upscale4(src: &Img, wrap_y: bool) -> Img {
    let up = upscale2(&upscale2(src, wrap_y), wrap_y);
    roll(&up, 1, if wrap_y { 1 } else { 0 })
}

fn roll(img: &Img, dx: isize, dy: isize) -> Img {
    let mut out = img.clone();
    for y in 0..img.h as isize {
        for x in 0..img.w as isize {
            out.px[(y as usize) * img.w + x as usize] = img.at(x - dx, y - dy, true);
        }
    }
    out
}

/// Clamped unsharp mask: `p + k (p - blur3x3(p))`, kept inside the 3x3 min/max of the input, so
/// edges get steeper without overshooting into halos. Alpha passes through.
pub fn crisp(img: &Img, k: f32, wrap_y: bool) -> Img {
    let mut out = img.clone();
    for y in 0..img.h as isize {
        for x in 0..img.w as isize {
            let c = img.at(x, y, wrap_y);
            let mut blur = [0f32; 3];
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for dy in -1..=1isize {
                for dx in -1..=1isize {
                    let p = img.at(x + dx, y + dy, wrap_y);
                    let wgt = [1.0, 2.0, 1.0][(dx + 1) as usize] * [1.0, 2.0, 1.0][(dy + 1) as usize] / 16.0;
                    for ch in 0..3 {
                        blur[ch] += p[ch] * wgt;
                        lo[ch] = lo[ch].min(p[ch]);
                        hi[ch] = hi[ch].max(p[ch]);
                    }
                }
            }
            let o = &mut out.px[img.idx(x, y, wrap_y)];
            for ch in 0..3 {
                o[ch] = (c[ch] + k * (c[ch] - blur[ch])).clamp(lo[ch], hi[ch]);
            }
        }
    }
    out
}

/// The full colour pipeline for one texture. Returns the enhanced image (4x for opaque and
/// cutout textures, same size for skies).
pub fn enhance(src: &Img, mode: Mode) -> Img {
    enhance_layers(src, mode).0
}

/// [`enhance`], also returning the upscaled structure layer (no grain), which is what the
/// height map should be built from: grime and grain make lumpy relief, seams and panels don't.
pub fn enhance_layers(src: &Img, mode: Mode) -> (Img, Img) {
    match mode {
        Mode::Sky => {
            let d = dedither(src, 1.0, false);
            (d.clone(), d)
        }
        Mode::Opaque => two_layer(&dedither(src, 1.0, true)),
        Mode::Cutout => {
            let mut s = src.clone();
            bleed(&mut s, true);
            let (mut up, st) = two_layer(&dedither(&s, 1.0, true));
            for p in &mut up.px {
                p[3] = if p[3] >= 0.5 { 1.0 } else { 0.0 };
            }
            (up, st)
        }
    }
}

/// Fraction of the fine grain (texture minus its structure layer) added back after upscaling.
pub const DETAIL_GAIN: f32 = 0.75;

/// Structure / detail split: edge-directed upscaling of isolated grain specks turns them into
/// rounded blobs (the "oil paint" look), so only the structure layer (a stronger bilateral:
/// panels, seams, lamps) goes through DCCI and the crisp filter; the grain residual is
/// upscaled bilinearly and added back at [`DETAIL_GAIN`], so it reads as soft surface grain.
fn two_layer(d: &Img) -> (Img, Img) {
    let st = bilateral(d, 0.07, 0.05, 3, true);
    let up_st = crisp(&upscale4(&st, true), 0.8, true);
    let mut up = up_st.clone();
    let (w, h) = (d.w as isize, d.h as isize);
    for y in 0..up.h {
        for x in 0..up.w {
            // Centre-aligned source coordinate of this output texel.
            let fx = (x as f32 + 0.5) / 4.0 - 0.5;
            let fy = (y as f32 + 0.5) / 4.0 - 0.5;
            let (x0, y0) = (fx.floor() as isize, fy.floor() as isize);
            let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
            let r = |xx: isize, yy: isize, k: usize| {
                let i = (yy.rem_euclid(h) * w + xx.rem_euclid(w)) as usize;
                d.px[i][k] - st.px[i][k]
            };
            let o = &mut up.px[y * d.w * 4 + x];
            for k in 0..3 {
                let v = (r(x0, y0, k) * (1.0 - tx) + r(x0 + 1, y0, k) * tx) * (1.0 - ty)
                    + (r(x0, y0 + 1, k) * (1.0 - tx) + r(x0 + 1, y0 + 1, k) * tx) * ty;
                o[k] = (o[k] + DETAIL_GAIN * v).clamp(0.0, 1.0);
            }
        }
    }
    (up, up_st)
}

/// Upscale a 0/255 mask the same way as the texture (so it stays registered), thresholded.
pub fn upscale_mask(w: usize, h: usize, mask: &[u8]) -> Vec<u8> {
    let img = Img { w, h, px: mask.iter().map(|&m| [m as f32 / 255.0, m as f32 / 255.0, m as f32 / 255.0, 1.0]).collect() };
    upscale4(&img, true).px.iter().map(|p| if p[0] >= 0.5 { 255 } else { 0 }).collect()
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
    for _ in 0..3 {
        for y in 0..h {
            let row = &cur[y * w..(y + 1) * w];
            let mut s: f32 = (0..=2 * r).map(|k| row[(k + w * 4 - r) % w]).sum();
            for x in 0..w {
                tmp[y * w + x] = s / n;
                s += row[(x + r + 1) % w] - row[(x + w * 4 - r) % w];
            }
        }
        for x in 0..w {
            let mut s: f32 = (0..=2 * r).map(|k| tmp[((k + h * 4 - r) % h) * w + x]).sum();
            for y in 0..h {
                cur[y * w + x] = s / n;
                s += tmp[((y + r + 1) % h) * w + x] - tmp[((y + h * 4 - r) % h) * w + x];
            }
        }
    }
    cur
}

/// Height map from luminance (0 = mid height): a band-pass, fine detail plus panel-scale
/// structure, normalised so the strongest 2% of the texture reaches about +-1 (but low-contrast
/// textures are not boosted past a floor). `gate` 0..1 keeps relief only where the structure
/// is coherent (straight seams, panel edges), for man-made materials; rock keeps its grain. Dark seams and
/// recesses come out low, bright panels high. Sizes are in texels of `img` relative to 512.
pub fn height_map(img: &Img, gate: f32) -> Vec<f32> {
    let (w, h) = (img.w, img.h);
    let s = (w.max(h) as f32 / 512.0).max(0.125);
    let l: Vec<f32> = img.px.iter().map(|&p| luma(p) * p[3] + 0.5 * (1.0 - p[3])).collect();
    let r = |x: f32| (x * s).round().max(1.0) as usize;
    let b1 = blur(&l, w, h, r(1.0));
    let b2 = blur(&l, w, h, r(4.0));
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
        .map(|i| (0.6 * (b1[i] - b2[i]) + (b2[i] - b3[i])) * (1.0 - gate + gate * smoothstep(0.3, 0.75, coherence(i))))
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
    blur(&hm, w, h, r(0.75))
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
    let lin = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    let enc = |c: f32| {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
    };
    let (w, h) = (img.w / f, img.h / f);
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0f32; 4];
            for dy in 0..f {
                for dx in 0..f {
                    let p = img.px[(y * f + dy) * img.w + x * f + dx];
                    for k in 0..3 {
                        acc[k] += lin(p[k]) * p[3];
                    }
                    acc[3] += p[3];
                }
            }
            let a = acc[3] / (f * f) as f32;
            let un = |v: f32| if acc[3] > 1e-6 { enc(v / acc[3]) } else { 0.0 };
            px.push([un(acc[0]), un(acc[1]), un(acc[2]), a]);
        }
    }
    Img { w, h, px }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiling two-tone panel with a seam: the 4x result keeps the size contract, tiles (left
    /// and right columns match as well as interior neighbours do), stays inside the source's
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
        let up = enhance(&img, Mode::Opaque);
        assert_eq!((up.w, up.h), (64, 64));
        for p in &up.px {
            assert!(p[0] >= 0.1 - 1e-4 && p[0] <= 0.8 + 1e-4, "ringing: {}", p[0]);
        }
        // Wrap seam: the jump between the last and first column is no bigger than the biggest
        // jump anywhere else in that row.
        let row = 20;
        let jump = |a: usize, b: usize| (up.px[row * 64 + a][0] - up.px[row * 64 + b][0]).abs();
        let inner = (0..63).map(|x| jump(x, x + 1)).fold(0.0f32, f32::max);
        assert!(jump(63, 0) <= inner + 1e-4);

        let checker = Img {
            w: 8,
            h: 8,
            px: (0..64).map(|i| if (i % 8 + i / 8) % 2 == 0 { [0.40; 4] } else { [0.48; 4] }).map(|mut p| { p[3] = 1.0; p }).collect(),
        };
        let d = dedither(&checker, 1.0, true);
        let spread = d.px.iter().map(|p| p[0]).fold(f32::MIN, f32::max) - d.px.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
        assert!(spread < 0.02, "checker spread after dedither {spread}");
    }
}
