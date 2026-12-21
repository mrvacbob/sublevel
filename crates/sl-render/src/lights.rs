//! Inferred light sources ("--lights inferred"): emitters derived from the level at load time,
//! so lamps light their surroundings and outdoor areas get a sun. Pure CPU data, no GPU types.
//!
//! Levels only carry a flat authored brightness per surface. From that and the art we infer:
//! - glow-mask blobs (lamps, screens) on every surface using the material, one emitter per
//!   texture repeat that falls on the surface (capped per surface), coloured by the masked albedo;
//!   surfaces with an emissive material get emitters too;
//! - a sun / moon direction and colour from the sky panorama's brightest region, plus a sky
//!   ambient for cells that see sky;
//! - emissive liquids (lava) emitting upward;
//! - invisible fill lights near the ceiling of cells the above leaves darker than authored.
//!
//! The authored light stays the target: a solve scales emitter strengths so each cell's average
//! (over a few floor and wall sample points) lands near its authored intensity. A share of the
//! authored light is kept as flat, per-surface "bounce" ambient (animated with the surface's
//! light). Emitters remember the authored light they belong to, and the shader scales them with
//! its animation.
//!
//! Light reaches other cells only through portals (breadth-first, a few steps, within range);
//! each (cell, emitter) entry remembers the last portal the light enters the cell through, and the
//! shader requires the segment from fragment to emitter to pass through it, so light does not
//! leak through walls even without shadow rays.
//!
//! The shading model is mirrored in `scene.wgsl` (`inferred_light`); keep [`emitter_contrib`]
//! and [`portal_pass`] in step with it.

use glam::{Vec2, Vec3};
use sl_map::{Cell, Level, Light, SurfaceMode, UNITS};

use crate::textures::{Image, LevelTextures};

/// Most emitters a cell's list may hold (its own and those reaching it through portals).
pub const MAX_PER_CELL: usize = 16;
/// Most emitters placed on one surface from one material; more repeats are thinned out evenly
/// (the kept ones get the dropped ones' power).
pub const MAX_PER_SURFACE: usize = 6;
/// Most emitters in a level.
pub const MAX_EMITTERS: usize = 16384;
/// Portal steps light may travel from its cell.
pub const REACH_DEPTH: u32 = 3;
/// `CellLights::portal` / entry portal value for "own cell, no portal".
pub const NO_PORTAL: u32 = u32::MAX;
/// Emitter `light` value for "not animated".
pub const NO_LIGHT: u32 = u32::MAX;

/// Inferred lights replace the camera fill light, which used to make even authored-black rooms
/// readable near the player; the authored light is lifted by this much toward full before it
/// becomes the target: `lift(x) = LIFT + (1 - LIFT) * x`.
pub const LIFT: f32 = 0.5;

pub fn lift(x: f32) -> f32 {
    LIFT + (1.0 - LIFT) * x
}

/// Ambient "bounce" share of the authored light indoors and in sky cells.
pub const AMBIENT_INDOOR: f32 = 0.28;
pub const AMBIENT_SKY: f32 = 0.12;
/// Sky fill and sun strengths (times the surface's authored light) in sky cells.
pub const SKY_K: f32 = 0.42;
pub const SUN_K: f32 = 0.95;
/// Distance of glow / emissive emitters in front of their surface (world units).
const SURFACE_OFFSET: f32 = 0.12;
/// Sky panorama layout, as in `scene.wgsl`.
const SKY_REPEATS: f32 = 4.0;
const SKY_SPAN: f32 = 1.85;
/// Fallback sun direction (normalised): the old fixed key's azimuth, 42 degrees up.
const FALLBACK_SUN: [f32; 3] = [0.5528, 0.6691, 0.4966];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitterKind {
    /// A glow-mask blob or emissive surface.
    Fixture,
    /// Upward emitter at a lava (or other emissive liquid) surface.
    Liquid,
    /// Invisible light near the ceiling making up for missing fixtures.
    Fill,
}

#[derive(Debug, Clone, Copy)]
pub struct Emitter {
    /// World units.
    pub pos: Vec3,
    /// Contribution is zero beyond this distance (world units).
    pub range: f32,
    /// Linear colour, max channel 1.
    pub color: [f32; 3],
    /// Strength at the authored light's reference intensity (see [`light_ref`]).
    pub strength: f32,
    /// Softening radius squared in the inverse-square falloff (world units^2): bigger for
    /// broad sources.
    pub soft2: f32,
    /// Emission lobe: unit direction times how directional (0 = omni, 1 = cosine).
    pub lobe: Vec3,
    /// Authored light index the emitter animates with, or [`NO_LIGHT`].
    pub light: u32,
    pub cell: u32,
    pub kind: EmitterKind,
    /// Bounds the solve keeps the strength within.
    pub min_strength: f32,
    pub max_strength: f32,
}

/// A portal a cell's light enters through, world units: segment (a, b) in xz, heights lo..hi.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Portal {
    pub a: Vec2,
    pub b: Vec2,
    pub lo: f32,
    pub hi: f32,
}

#[derive(Debug, Clone, Default)]
pub struct CellLights {
    /// (emitter index, index into `portal_sets` or [`NO_PORTAL`] for the emitter's own cell),
    /// strongest first.
    pub entries: Vec<(u32, u32)>,
    /// How much sky the cell sees: 1 under a sky ceiling, less next to one, 0 indoors.
    pub sky: f32,
    /// Authored target (reference intensity of its floor and ceiling lights).
    pub target: f32,
    /// Solved average over the sample points (for checks).
    pub result: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Sun {
    /// Unit vector toward the sun, world space.
    pub dir: Vec3,
    pub color: [f32; 3],
    /// Whether it came from the sky image (false: the fixed fallback direction).
    pub from_sky: bool,
    /// Elevation in the sky image before clamping, degrees.
    pub found_elevation: f32,
}

#[derive(Debug, Clone)]
pub struct InferredLights {
    pub emitters: Vec<Emitter>,
    pub portals: Vec<Portal>,
    /// Portal index sets referenced by [`CellLights::entries`].
    pub portal_sets: Vec<Vec<u32>>,
    pub cells: Vec<CellLights>,
    /// Set when the level has sky surfaces.
    pub sun: Option<Sun>,
    pub sky_color: [f32; 3],
    /// Scale on [`SKY_K`] / [`SUN_K`] so sky cells average near their authored light.
    pub sky_scale: f32,
    pub stats: Stats,
}

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub fixtures: usize,
    pub liquids: usize,
    pub fills: usize,
    pub sky_cells: usize,
    /// Mean |result / target - 1| over cells with a target above 0.05.
    pub mean_error: f32,
    pub millis: f64,
}

/// Reference intensity of an authored light for the solve: the time average of animated lights
/// (so a blinking light that starts dark still gets emitters), its intensity otherwise.
pub fn light_ref(l: &Light) -> f32 {
    match &l.anim {
        Some(a) => 0.5 * (l.intensity + a.alt_intensity),
        None => l.intensity,
    }
}

pub(crate) fn lut() -> [f32; 256] {
    std::array::from_fn(|c| crate::textures::srgb_to_linear(c as u8))
}

/// Normalise to max channel 1 (black stays black).
pub(crate) fn norm_max(c: [f32; 3]) -> [f32; 3] {
    let m = c[0].max(c[1]).max(c[2]);
    if m <= 1e-6 { [0.0; 3] } else { c.map(|v| v / m) }
}

pub(crate) fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

/// A bright region of a glow mask, in image uv (0..1, v down).
#[derive(Debug, Clone, Copy)]
pub struct Blob {
    pub uv: Vec2,
    /// Mask-weighted share of the texture area.
    pub area: f32,
    /// Mean linear albedo under the mask, max channel 1.
    pub color: [f32; 3],
    /// Mean linear albedo luminance under the mask (how bright the lamp is).
    pub luma: f32,
}

/// Connected bright regions of `mask` (sampled on a `G`x`G` grid), with colour from `albedo`.
pub fn glow_blobs(mask: &Image, albedo: &Image) -> Vec<Blob> {
    const G: usize = 32;
    let lut = lut();
    let mut m = vec![0f32; G * G];
    let mut col = vec![[0f32; 3]; G * G];
    for gy in 0..G {
        for gx in 0..G {
            let (mut acc, mut n) = (0.0, 0);
            let mut c = [0f32; 3];
            let y0 = gy * mask.height as usize / G;
            let y1 = ((gy + 1) * mask.height as usize / G).max(y0 + 1);
            let x0 = gx * mask.width as usize / G;
            let x1 = ((gx + 1) * mask.width as usize / G).max(x0 + 1);
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = &mask.rgba[(y * mask.width as usize + x) * 4..][..4];
                    let v = p[0].max(p[1]).max(p[2]) as f32 / 255.0 * p[3] as f32 / 255.0;
                    acc += v;
                    n += 1;
                    // Albedo at the same uv.
                    let ax = (x * albedo.width as usize / mask.width as usize).min(albedo.width as usize - 1);
                    let ay = (y * albedo.height as usize / mask.height as usize).min(albedo.height as usize - 1);
                    let q = &albedo.rgba[(ay * albedo.width as usize + ax) * 4..][..4];
                    for k in 0..3 {
                        c[k] += lut[q[k] as usize] * v;
                    }
                }
            }
            m[gy * G + gx] = acc / n.max(1) as f32;
            col[gy * G + gx] = c.map(|v| v / n.max(1) as f32);
        }
    }
    let mut label = vec![usize::MAX; G * G];
    let mut blobs = Vec::new();
    for start in 0..G * G {
        if m[start] < 0.25 || label[start] != usize::MAX {
            continue;
        }
        let id = blobs.len();
        let mut stack = vec![start];
        label[start] = id;
        let (mut w, mut su, mut sv) = (0.0f32, 0.0f32, 0.0f32);
        let mut c = [0f32; 3];
        while let Some(i) = stack.pop() {
            let (x, y) = (i % G, i / G);
            w += m[i];
            su += m[i] * (x as f32 + 0.5);
            sv += m[i] * (y as f32 + 0.5);
            for k in 0..3 {
                c[k] += col[i][k];
            }
            let mut push = |j: usize| {
                if m[j] >= 0.25 && label[j] == usize::MAX {
                    label[j] = id;
                    stack.push(j);
                }
            };
            if x > 0 {
                push(i - 1);
            }
            if x + 1 < G {
                push(i + 1);
            }
            if y > 0 {
                push(i - G);
            }
            if y + 1 < G {
                push(i + G);
            }
        }
        let area = w / (G * G) as f32;
        let mean = c.map(|v| v / w.max(1e-6));
        let luma = 0.2126 * mean[0] + 0.7152 * mean[1] + 0.0722 * mean[2];
        blobs.push(Blob { uv: Vec2::new(su / w / G as f32, sv / w / G as f32), area, color: norm_max(mean), luma });
    }
    blobs.retain(|b| b.area >= 0.002);
    blobs.sort_by(|a, b| b.area.total_cmp(&a.area));
    blobs.truncate(6);
    blobs
}

/// The sun from the sky panorama: brightest region between 8 and 75 degrees up.
pub fn find_sun(sky: &Image) -> Sun {
    const W: usize = 64;
    const H: usize = 32;
    let lut = lut();
    let mut grid = vec![[0f32; 3]; W * H];
    for gy in 0..H {
        for gx in 0..W {
            let mut c = [0f32; 3];
            let y0 = gy * sky.height as usize / H;
            let y1 = ((gy + 1) * sky.height as usize / H).max(y0 + 1);
            let x0 = gx * sky.width as usize / W;
            let x1 = ((gx + 1) * sky.width as usize / W).max(x0 + 1);
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = &sky.rgba[(y * sky.width as usize + x) * 4..][..4];
                    for k in 0..3 {
                        c[k] += lut[p[k] as usize];
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as f32;
            grid[gy * W + gx] = c.map(|v| v / n);
        }
    }
    let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let row_of = |elev_deg: f32| ((0.5 - elev_deg.to_radians() / SKY_SPAN) * H as f32).clamp(0.0, H as f32 - 1.0) as usize;
    let (r0, r1) = (row_of(75.0), row_of(8.0));
    let blur = |x: usize, y: usize| -> f32 {
        let mut s = 0.0;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let yy = (y as i32 + dy).clamp(0, H as i32 - 1) as usize;
                let xx = (x as i32 + dx).rem_euclid(W as i32) as usize;
                s += luma(grid[yy * W + xx]);
            }
        }
        s / 9.0
    };
    let (mut best, mut bx, mut by, mut sum, mut n) = (0.0f32, 0, 0, 0.0f32, 0);
    for y in r0..=r1 {
        for x in 0..W {
            let b = blur(x, y);
            sum += b;
            n += 1;
            if b > best {
                (best, bx, by) = (b, x, y);
            }
        }
    }
    let mean = sum / n.max(1) as f32;
    if best < mean * 1.35 || best < 0.02 {
        return Sun { dir: Vec3::from(FALLBACK_SUN), color: [1.0, 0.93, 0.8], from_sky: false, found_elevation: f32::NAN };
    }
    let u = (bx as f32 + 0.5) / W as f32;
    let v = (by as f32 + 0.5) / H as f32;
    let elev = (0.5 - v) * SKY_SPAN;
    let found = elev.to_degrees();
    let elev = elev.clamp(28f32.to_radians(), 60f32.to_radians());
    let az = u / SKY_REPEATS * std::f32::consts::TAU;
    let dir = Vec3::new(az.sin() * elev.cos(), elev.sin(), -az.cos() * elev.cos());
    let mut c = [0f32; 3];
    for dy in -1i32..=1 {
        for dx in -1i32..=1 {
            let yy = (by as i32 + dy).clamp(0, H as i32 - 1) as usize;
            let xx = (bx as i32 + dx).rem_euclid(W as i32) as usize;
            for k in 0..3 {
                c[k] += grid[yy * W + xx][k];
            }
        }
    }
    Sun { dir, color: mix3(norm_max(c), [1.0, 0.94, 0.82], 0.35), from_sky: true, found_elevation: found }
}

/// Mean colour of the upper half of the sky panorama, normalised and nudged cool.
pub(crate) fn sky_ambient(sky: &Image) -> [f32; 3] {
    let lut = lut();
    let mut c = [0f64; 3];
    let rows = (sky.height / 2).max(1);
    for y in 0..rows {
        for x in 0..sky.width {
            let p = &sky.rgba[((y * sky.width + x) * 4) as usize..][..4];
            for k in 0..3 {
                c[k] += lut[p[k] as usize] as f64;
            }
        }
    }
    mix3(norm_max(c.map(|v| v as f32)), [0.72, 0.84, 1.0], 0.4)
}

/// Contribution factor (without colour) of `e` at point `x` with normal `n`: windowed, softened
/// inverse square, Lambert, emission lobe, strength. Mirrors `emitter_term` in `scene.wgsl`.
pub fn emitter_contrib(e: &Emitter, strength: f32, x: Vec3, n: Vec3) -> f32 {
    let d = e.pos - x;
    let d2 = d.length_squared();
    let r2 = e.range * e.range;
    if d2 >= r2 || d2 < 1e-8 {
        return 0.0;
    }
    let l = d / d2.sqrt();
    let ndl = n.dot(l).max(0.0);
    let q = d2 / r2;
    let win = (1.0 - q * q).max(0.0).powi(2);
    let lobe = 1.0 - e.lobe.length() + e.lobe.dot(-l).max(0.0);
    strength * win / (d2 + e.soft2) * lobe * ndl
}

/// Whether the segment from `x` to `p` passes through portal `pt` (2D crossing of its line
/// within the segment, height within its opening). Mirrors `portal_pass` in `scene.wgsl`.
pub fn portal_pass(pt: &Portal, x: Vec3, p: Vec3) -> bool {
    let x2 = Vec2::new(x.x, x.z);
    let p2 = Vec2::new(p.x, p.z);
    let d = p2 - x2;
    let e = pt.b - pt.a;
    let den = d.perp_dot(e);
    if den.abs() < 1e-6 {
        return false;
    }
    let ax = pt.a - x2;
    let t = ax.perp_dot(e) / den;
    let s = ax.perp_dot(d) / den;
    let y = x.y + (p.y - x.y) * t;
    (-0.02..=1.02).contains(&t) && (-0.02..=1.02).contains(&s) && y >= pt.lo - 0.02 && y <= pt.hi + 0.02
}

pub(crate) fn cell_points(level: &Level, cell: &Cell) -> Vec<Vec2> {
    cell.verts
        .iter()
        .map(|&v| {
            let [x, y] = level.vertices.get(v as usize).copied().unwrap_or([0, 0]);
            Vec2::new(x as f32, y as f32)
        })
        .collect()
}

/// Map xy (map units) and h to world.
fn w3(p: Vec2, h: f32) -> Vec3 {
    let u = UNITS as f32;
    Vec3::new(p.x / u, h / u, -p.y / u)
}

pub(crate) fn inside_convex(pts: &[Vec2], p: Vec2) -> bool {
    let n = pts.len();
    (0..n).all(|i| (pts[(i + 1) % n] - pts[i]).perp_dot(p - pts[i]) >= -1e-3)
}

pub(crate) fn centroid(pts: &[Vec2]) -> Vec2 {
    pts.iter().copied().sum::<Vec2>() / pts.len().max(1) as f32
}

/// One surface of a cell, enough to place emitters on it.
struct SurfaceGeo<'a> {
    s: &'a sl_map::Surface,
    /// Wall: (a, b) map edge (cell on the left), heights lo..hi (map units). None: floor/ceiling.
    wall: Option<(Vec2, Vec2, f32, f32)>,
    /// Floor / ceiling height (map units) and normal sign.
    flat: Option<(f32, f32)>,
}

fn surfaces<'a>(level: &Level, cell: &'a Cell, pts: &[Vec2]) -> Vec<SurfaceGeo<'a>> {
    let mut out = vec![
        SurfaceGeo { s: &cell.floor, wall: None, flat: Some((cell.floor_h as f32, 1.0)) },
        SurfaceGeo { s: &cell.ceiling, wall: None, flat: Some((cell.ceil_h as f32, -1.0)) },
    ];
    let n = pts.len();
    let (f, c) = (cell.floor_h as f32, cell.ceil_h as f32);
    for (i, e) in cell.edges.iter().enumerate().take(n) {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        match e.neighbor.and_then(|nb| level.cells.get(nb as usize)) {
            None => {
                if let Some(s) = &e.wall {
                    out.push(SurfaceGeo { s, wall: Some((a, b, f, c)), flat: None });
                }
            }
            Some(nb) => {
                let (lo, hi) = cell.opening(nb);
                let (lo, hi) = (lo as f32, hi as f32);
                if hi < c {
                    if let Some(s) = e.upper.as_ref().or(e.wall.as_ref()) {
                        out.push(SurfaceGeo { s, wall: Some((a, b, hi.max(f), c)), flat: None });
                    }
                }
                if lo > f {
                    if let Some(s) = e.lower.as_ref().or(e.wall.as_ref()) {
                        out.push(SurfaceGeo { s, wall: Some((a, b, f, lo.min(c))), flat: None });
                    }
                }
            }
        }
    }
    out
}

/// Positions (world), surface normal (world) and one emitter's share of the surface area
/// (world units^2) for every texture repeat of `uv` that lands on the surface; thinned to
/// [`MAX_PER_SURFACE`].
fn place_on_surface(sg: &SurfaceGeo, pts: &[Vec2], uv: Vec2) -> (Vec<Vec3>, Vec3, f32) {
    let u = UNITS as f32;
    let off = Vec2::new(sg.s.offset[0] as f32, sg.s.offset[1] as f32);
    let mut found: Vec<Vec3> = Vec::new();
    let normal;
    if let Some((h, sign)) = sg.flat {
        normal = Vec3::new(0.0, sign, 0.0);
        // uv = (p + offset) / 1024.
        let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        for &p in pts {
            let q = (p + off) / u;
            lo = lo.min(q);
            hi = hi.max(q);
        }
        if (hi - lo).x * (hi - lo).y > 4096.0 {
            return (Vec::new(), normal, 0.0);
        }
        for iy in lo.y.floor() as i32..=hi.y.ceil() as i32 {
            for ix in lo.x.floor() as i32..=hi.x.ceil() as i32 {
                let q = Vec2::new(ix as f32 + uv.x, iy as f32 + uv.y);
                let p = q * u - off;
                if inside_convex(pts, p) {
                    found.push(w3(p, h) + normal * SURFACE_OFFSET);
                }
            }
        }
    } else if let Some((a, b, lo, hi)) = sg.wall {
        let d = b - a;
        let len = d.length();
        let nm = Vec2::new(-d.y, d.x) / len.max(1e-6);
        normal = Vec3::new(nm.x, 0.0, -nm.y);
        if len < 1.0 || hi <= lo {
            return (Vec::new(), normal, 0.0);
        }
        // u runs from b toward a: along = u * 1024 - off.x; v down from hi: h = hi - (v * 1024 - off.y).
        let (u0, u1) = (off.x / u, (len + off.x) / u);
        let (v0, v1) = (off.y / u, (hi - lo + off.y) / u);
        if (u1 - u0) * (v1 - v0) > 4096.0 {
            return (Vec::new(), normal, 0.0);
        }
        for iv in v0.floor() as i32..=v1.ceil() as i32 {
            for iu in u0.floor() as i32..=u1.ceil() as i32 {
                let along = (iu as f32 + uv.x) * u - off.x;
                let h = hi - ((iv as f32 + uv.y) * u - off.y);
                if along >= 0.0 && along <= len && h >= lo && h <= hi {
                    let p = b + (a - b) / len * along;
                    found.push(w3(p, h) + normal * SURFACE_OFFSET);
                }
            }
        }
    } else {
        return (Vec::new(), Vec3::Y, 0.0);
    }
    let total = found.len();
    if total > MAX_PER_SURFACE {
        let kept: Vec<Vec3> = (0..MAX_PER_SURFACE).map(|k| found[(k * total + total / 2) / MAX_PER_SURFACE]).collect();
        let share = total as f32 / MAX_PER_SURFACE as f32;
        return (kept, normal, share);
    }
    (found, normal, 1.0)
}

/// Floor and wall sample points (world position, normal) of a cell, for the solve.
pub(crate) fn samples(level: &Level, cell: &Cell, pts: &[Vec2]) -> Vec<(Vec3, Vec3)> {
    let mut out = Vec::new();
    let c = centroid(pts);
    let fh = cell.floor_h as f32 + 0.03 * UNITS as f32;
    out.push((w3(c, fh), Vec3::Y));
    for p in pts.iter().take(4) {
        out.push((w3(c + (*p - c) * 0.6, fh), Vec3::Y));
    }
    let floor_n = out.len();
    let n = pts.len();
    let mid = (cell.floor_h + cell.ceil_h) as f32 * 0.5;
    for (i, e) in cell.edges.iter().enumerate().take(n) {
        let open = e.neighbor.and_then(|nb| level.cells.get(nb as usize)).map(|nb| cell.opening(nb));
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let d = b - a;
        if d.length() < 1.0 {
            continue;
        }
        let nm = Vec2::new(-d.y, d.x).normalize();
        let normal = Vec3::new(nm.x, 0.0, -nm.y);
        let h = match open {
            None => mid,
            Some((lo, hi)) if hi <= lo => mid,
            Some((lo, hi)) => {
                // Sample whichever wall piece exists (upper or lower), else skip the open edge.
                if (hi as f32) < cell.ceil_h as f32 - 64.0 {
                    (hi as f32 + cell.ceil_h as f32) * 0.5
                } else if (lo as f32) > cell.floor_h as f32 + 64.0 {
                    (lo as f32 + cell.floor_h as f32) * 0.5
                } else {
                    continue;
                }
            }
        };
        let p = (a + b) * 0.5 + nm * 8.0;
        out.push((w3(p, h), normal));
        if out.len() - floor_n >= 6 {
            break;
        }
    }
    out
}

/// Weighted mean helper: floors and walls count half each.
pub(crate) fn sample_weights(samples: &[(Vec3, Vec3)]) -> Vec<f32> {
    let nf = samples.iter().filter(|s| s.1.y > 0.5).count().max(1) as f32;
    let nw = samples.iter().filter(|s| s.1.y <= 0.5).count();
    let wall_share = if nw == 0 { 0.0 } else { 0.5 };
    samples
        .iter()
        .map(|s| if s.1.y > 0.5 { (1.0 - wall_share) / nf } else { wall_share / nw as f32 })
        .collect()
}

/// Base (non-emitter) light at a sample as a fraction of the surface's authored light.
fn base_factor(sky: f32, sun: Option<&Sun>, sky_scale: f32, n: Vec3) -> f32 {
    let amb = if sky >= 0.999 { AMBIENT_SKY } else { AMBIENT_INDOOR };
    let mut f = amb * (0.7 + 0.3 * n.dot(Vec3::from(KEY_DIR)));
    if sky > 0.0 {
        f += sky * SKY_K * sky_scale * (0.75 + 0.25 * n.y);
        if sky >= 0.999 {
            if let Some(s) = sun {
                f += SUN_K * sky_scale * n.dot(s.dir).max(0.0);
            }
        }
    }
    f
}

/// The fixed world key direction used by the authored look (and the ambient gradient here).
pub const KEY_DIR: [f32; 3] = [0.4468, 0.7745, 0.4170];

/// Derive emitters for `level`. `textures` supplies glow masks, albedo and the sky panorama
/// (CPU images); with [`LevelTextures::none`] only emissive materials, liquids, fills and a
/// fallback sun are used.
pub fn infer(level: &Level, textures: &LevelTextures) -> InferredLights {
    let t0 = std::time::Instant::now();
    let ncell = level.cells.len();
    let lref = |id: Option<u32>| id.and_then(|l| level.lights.get(l as usize)).map(light_ref);
    let anim_id = |id: Option<u32>| id.filter(|&l| (l as usize) < level.lights.len()).unwrap_or(NO_LIGHT);
    let pts_of: Vec<Vec<Vec2>> = level.cells.iter().map(|c| cell_points(level, c)).collect();

    // Glow blobs per texture image.
    let image_of = |m: u32| textures.material_layer.get(m as usize).copied().flatten();
    let blobs: Vec<Vec<Blob>> = (0..textures.images.len())
        .map(|i| match textures.glow.get(i).and_then(|g| g.as_ref()) {
            Some(g) => glow_blobs(g, &textures.images[i]),
            None => Vec::new(),
        })
        .collect();
    let mean_albedo: Vec<[f32; 3]> = textures
        .images
        .iter()
        .map(|img| {
            let lut = lut();
            let mut c = [0f64; 3];
            let step = ((img.width * img.height) as usize / 4096).max(1);
            let mut n = 0;
            for p in img.rgba.chunks_exact(4).step_by(step) {
                for k in 0..3 {
                    c[k] += lut[p[k] as usize] as f64;
                }
                n += 1;
            }
            c.map(|v| (v / n.max(1) as f64) as f32)
        })
        .collect();

    // Sky: sun and ambient colour from the first textured sky surface.
    let is_sky_cell: Vec<bool> = level.cells.iter().map(|c| c.ceiling.mode == SurfaceMode::Sky).collect();
    let any_sky = level.cells.iter().any(|c| {
        c.ceiling.mode == SurfaceMode::Sky
            || c.floor.mode == SurfaceMode::Sky
            || c.edges.iter().flat_map(|e| [&e.wall, &e.upper, &e.lower]).flatten().any(|s| s.mode == SurfaceMode::Sky)
    });
    let sky_img = crate::sky_material_layer(level, &textures.material_layer).and_then(|l| textures.images.get(l as usize));
    let sun = any_sky.then(|| match sky_img {
        Some(img) => find_sun(img),
        None => Sun { dir: Vec3::from(FALLBACK_SUN), color: [1.0, 0.93, 0.8], from_sky: false, found_elevation: f32::NAN },
    });
    let sky_color = sky_img.map_or([0.72, 0.84, 1.0], sky_ambient);

    // Sky amount per cell: 1 under sky, halving per portal step for two steps.
    let mut sky = vec![0f32; ncell];
    let mut frontier: Vec<usize> = (0..ncell).filter(|&c| is_sky_cell[c]).collect();
    for &c in &frontier {
        sky[c] = 1.0;
    }
    for step in 1..=2 {
        let amt = 0.5f32.powi(step);
        let mut next = Vec::new();
        for &c in &frontier {
            let cell = &level.cells[c];
            for e in &cell.edges {
                let Some(nb) = e.neighbor else { continue };
                let Some(nc) = level.cells.get(nb as usize) else { continue };
                let (lo, hi) = cell.opening(nc);
                if hi > lo && sky[nb as usize] < amt {
                    sky[nb as usize] = amt;
                    next.push(nb as usize);
                }
            }
        }
        frontier = next;
    }

    // Emitters.
    let mut emitters: Vec<Emitter> = Vec::new();
    let mut stats = Stats::default();
    for (ci, cell) in level.cells.iter().enumerate() {
        let pts = &pts_of[ci];
        if pts.len() < 3 {
            continue;
        }
        for sg in surfaces(level, cell, pts) {
            if sg.s.mode == SurfaceMode::Sky || emitters.len() >= MAX_EMITTERS {
                continue;
            }
            let Some(mat) = level.materials.get(sg.s.material as usize) else { continue };
            let img = image_of(sg.s.material);
            let mut placed: Vec<(Vec2, f32, [f32; 3], f32)> = Vec::new(); // uv, area share, colour, brightness
            if let Some(i) = img {
                for b in &blobs[i as usize] {
                    placed.push((b.uv, b.area, b.color, b.luma.max(0.15)));
                }
            }
            let em = mat.emissive;
            let emissive = em[0].max(em[1]).max(em[2]);
            let surface_area;
            {
                // World area of the surface, for emissive surfaces.
                let u = UNITS as f32;
                surface_area = match (sg.flat, sg.wall) {
                    (Some(_), _) => {
                        let n = pts.len();
                        (0..n).map(|k| pts[k].perp_dot(pts[(k + 1) % n])).sum::<f32>().abs() * 0.5 / (u * u)
                    }
                    (_, Some((a, b, lo, hi))) => (b - a).length() * (hi - lo) / (u * u),
                    _ => 0.0,
                };
            }
            // Faintly self-lit paint is not a lamp.
            if emissive > 0.25 && placed.is_empty() {
                let tex = img.map_or([1.0; 3], |i| mean_albedo[i as usize]);
                let c = std::array::from_fn(|k| em[k] * tex[k]);
                let lum = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).clamp(0.1, 1.2);
                // One emitter per repeat at the centre, or at the surface centre for flat colour.
                if img.is_some() && surface_area > 2.0 {
                    placed.push((Vec2::splat(0.5), 1.0, norm_max(c), lum));
                } else {
                    placed.push((Vec2::splat(f32::NAN), surface_area, norm_max(c), lum));
                }
            }
            for (uv, area, color, lum) in placed {
                let (positions, normal, share) = if uv.x.is_nan() {
                    // Surface centre.
                    let p = match (sg.flat, sg.wall) {
                        (Some((h, sign)), _) => (w3(centroid(pts), h) + Vec3::new(0.0, sign, 0.0) * SURFACE_OFFSET, Vec3::new(0.0, sign, 0.0)),
                        (_, Some((a, b, lo, hi))) => {
                            let d = b - a;
                            let nm = Vec2::new(-d.y, d.x).normalize_or_zero();
                            let n3 = Vec3::new(nm.x, 0.0, -nm.y);
                            (w3((a + b) * 0.5, (lo + hi) * 0.5) + n3 * SURFACE_OFFSET, n3)
                        }
                        _ => continue,
                    };
                    (vec![p.0], p.1, 1.0)
                } else {
                    place_on_surface(&sg, pts, uv)
                };
                let area_w = if uv.x.is_nan() { area } else { area * share };
                for p in positions {
                    if emitters.len() >= MAX_EMITTERS {
                        break;
                    }
                    // Physical-ish estimate: power ~ area times brightness.
                    // Exaggerated for small sources (sqrt of area) so lamps visibly pool.
                    let s0 = (8.0 * area_w.clamp(0.005, 3.0).sqrt() * lum).max(0.05);
                    let size = area_w.clamp(0.01, 4.0).sqrt();
                    emitters.push(Emitter {
                        pos: p,
                        range: (3.5 + 5.0 * size).min(10.0),
                        color: mix3(color, [1.0, 0.95, 0.85], 0.35),
                        strength: s0,
                        soft2: (0.25 + 0.5 * size).powi(2),
                        lobe: normal * 0.7,
                        light: anim_id(sg.s.light),
                        cell: ci as u32,
                        kind: EmitterKind::Fixture,
                        min_strength: 0.3 * s0,
                        max_strength: 3.0 * s0,
                    });
                    stats.fixtures += 1;
                }
            }
        }
        // Emissive liquids.
        if let Some(med) = cell.medium.and_then(|m| level.media.get(m as usize)) {
            let mat_em = med.material.and_then(|m| level.materials.get(m as usize)).map_or(0.0, |m| m.emissive[0].max(m.emissive[1]).max(m.emissive[2]));
            if (med.kind == "lava" || mat_em > 0.01) && med.height > cell.floor_h && emitters.len() < MAX_EMITTERS {
                let h = med.height.min(cell.ceil_h) as f32 + 0.1 * UNITS as f32;
                let c = centroid(pts);
                let u = UNITS as f32;
                let n = pts.len();
                let area = (0..n).map(|k| pts[k].perp_dot(pts[(k + 1) % n])).sum::<f32>().abs() * 0.5 / (u * u);
                let s0 = 1.2 * area.clamp(0.5, 12.0).sqrt();
                emitters.push(Emitter {
                    pos: w3(c, h),
                    range: (4.0 + area.sqrt()).min(10.0),
                    color: mix3(norm_max(med.color), [1.0, 0.5, 0.15], 0.3),
                    strength: s0,
                    soft2: (0.5 + 0.3 * area.sqrt()).powi(2),
                    lobe: Vec3::Y * 0.6,
                    light: anim_id(cell.floor.light),
                    cell: ci as u32,
                    kind: EmitterKind::Liquid,
                    min_strength: 0.7 * s0,
                    max_strength: 3.0 * s0,
                });
                stats.liquids += 1;
            }
        }
    }

    // Portal geometry (shared), and per-cell reach lists.
    let mut portals: Vec<Portal> = Vec::new();
    // portal_id[cell][edge]
    let mut portal_id: Vec<Vec<u32>> = Vec::with_capacity(ncell);
    for (ci, cell) in level.cells.iter().enumerate() {
        let pts = &pts_of[ci];
        let n = pts.len();
        let mut ids = vec![NO_PORTAL; cell.edges.len()];
        for (i, e) in cell.edges.iter().enumerate().take(n) {
            let Some(nc) = e.neighbor.and_then(|nb| level.cells.get(nb as usize)) else { continue };
            let (lo, hi) = cell.opening(nc);
            if hi <= lo {
                continue;
            }
            let u = UNITS as f32;
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            ids[i] = portals.len() as u32;
            portals.push(Portal { a: Vec2::new(a.x / u, -a.y / u), b: Vec2::new(b.x / u, -b.y / u), lo: lo as f32 / u, hi: hi as f32 / u });
        }
        portal_id.push(ids);
    }
    // Sets of portals a cell's light may enter through: every portal of the reached cell that
    // leads to another cell the light reached.
    let mut portal_sets: Vec<Vec<u32>> = Vec::new();
    let reach = |e: &Emitter, lists: &mut Vec<Vec<(u32, u32)>>, sets: &mut Vec<Vec<u32>>, idx: u32| {
        let mut seen: Vec<(usize, u32)> = vec![(e.cell as usize, NO_PORTAL)];
        lists[e.cell as usize].push((idx, NO_PORTAL));
        let mut frontier = vec![e.cell as usize];
        for _ in 0..REACH_DEPTH {
            let mut next = Vec::new();
            for &c in &frontier {
                for (i, ed) in level.cells[c].edges.iter().enumerate() {
                    let pid = portal_id[c][i];
                    if pid == NO_PORTAL {
                        continue;
                    }
                    let nb = ed.neighbor.unwrap() as usize;
                    if seen.iter().any(|s| s.0 == nb) {
                        continue;
                    }
                    let pt = &portals[pid as usize];
                    // Distance from the emitter to the portal rectangle.
                    let p2 = Vec2::new(e.pos.x, e.pos.z);
                    let ab = pt.b - pt.a;
                    let t = ((p2 - pt.a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
                    let q = pt.a + ab * t;
                    let y = e.pos.y.clamp(pt.lo, pt.hi);
                    let dist = Vec3::new(q.x - e.pos.x, y - e.pos.y, q.y - e.pos.z).length();
                    if dist >= e.range {
                        continue;
                    }
                    // Lobe: nothing behind the emitter's surface.
                    let to = Vec3::new(q.x, y, q.y) - e.pos;
                    if e.lobe.length() > 0.5 && e.lobe.dot(to) < -0.05 {
                        continue;
                    }
                    seen.push((nb, pid));
                    next.push(nb);
                }
            }
            frontier = next;
        }
        for &(c, _) in seen.iter().skip(1) {
            let set: Vec<u32> = level.cells[c]
                .edges
                .iter()
                .enumerate()
                .filter(|(j, ed)| portal_id[c][*j] != NO_PORTAL && ed.neighbor.is_some_and(|nb| seen.iter().any(|s| s.0 == nb as usize)))
                .map(|(j, _)| portal_id[c][j])
                .collect();
            lists[c].push((idx, sets.len() as u32));
            sets.push(set);
        }
    };
    let mut lists: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ncell];
    for (i, e) in emitters.iter().enumerate() {
        reach(e, &mut lists, &mut portal_sets, i as u32);
    }

    let samp: Vec<Vec<(Vec3, Vec3)>> = level.cells.iter().enumerate().map(|(ci, c)| if pts_of[ci].len() < 3 { Vec::new() } else { samples(level, c, &pts_of[ci]) }).collect();
    let weights: Vec<Vec<f32>> = samp.iter().map(|s| sample_weights(s)).collect();
    let target: Vec<f32> = level
        .cells
        .iter()
        .map(|c| match (lref(c.floor.light), lref(c.ceiling.light)) {
            (Some(a), Some(b)) => 0.5 * (a + b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => 1.0,
        })
        .map(lift)
        .collect();

    // Sky scale: sky cells' base light averages 1 (times authored).
    let mut sky_scale = 1.0;
    if sun.is_some() {
        let (mut acc, mut n) = (0.0, 0);
        for c in (0..ncell).filter(|&c| is_sky_cell[c]) {
            for (s, w) in samp[c].iter().zip(&weights[c]) {
                acc += w * base_factor(1.0, sun.as_ref(), 1.0, s.1);
            }
            n += 1;
        }
        if n > 0 {
            sky_scale = (1.0 / (acc / n as f32).max(0.1)).clamp(0.8, 1.6);
        }
        stats.sky_cells = n;
    }
    let base: Vec<f32> = (0..ncell)
        .map(|c| samp[c].iter().zip(&weights[c]).map(|(s, w)| w * base_factor(sky[c], sun.as_ref(), sky_scale, s.1)).sum::<f32>() * target[c])
        .collect();

    // Unit contribution (strength 1) of each list entry, averaged over the cell's samples.
    let unit = |e: &Emitter, c: usize, set: u32, sets: &Vec<Vec<u32>>| -> f32 {
        samp[c]
            .iter()
            .zip(&weights[c])
            .map(|((x, n), w)| {
                if set != NO_PORTAL && !sets[set as usize].iter().any(|&p| portal_pass(&portals[p as usize], *x, e.pos)) {
                    return 0.0;
                }
                w * emitter_contrib(e, 1.0, *x, *n)
            })
            .sum()
    };
    let mut units: Vec<Vec<f32>> = (0..ncell).map(|c| lists[c].iter().map(|&(i, p)| unit(&emitters[i as usize], c, p, &portal_sets)).collect()).collect();

    let solve = |emitters: &mut Vec<Emitter>, lists: &Vec<Vec<(u32, u32)>>, units: &Vec<Vec<f32>>, iters: usize| -> Vec<f32> {
        let mut result = vec![0f32; ncell];
        for it in 0..=iters {
            for c in 0..ncell {
                result[c] = base[c] + lists[c].iter().zip(&units[c]).map(|(&(i, _), u)| u * emitters[i as usize].strength).sum::<f32>();
            }
            if it == iters {
                break;
            }
            let mut num = vec![0f32; emitters.len()];
            let mut den = vec![0f32; emitters.len()];
            for c in 0..ncell {
                let ratio = (target[c].max(0.02) / result[c].max(1e-3)).clamp(0.25, 4.0).ln();
                for (&(i, _), u) in lists[c].iter().zip(&units[c]) {
                    let w = u * emitters[i as usize].strength;
                    num[i as usize] += w * ratio;
                    den[i as usize] += w;
                }
            }
            for (i, e) in emitters.iter_mut().enumerate() {
                if den[i] > 1e-9 {
                    e.strength = (e.strength * (0.85 * num[i] / den[i]).exp()).clamp(e.min_strength, e.max_strength);
                }
            }
        }
        result
    };
    let result = solve(&mut emitters, &lists, &units, 24);

    // Fill lights where fixtures leave cells well below their authored light. Neighbouring
    // short cells of one room (same floor and ceiling, similar light) share a regular grid of
    // fills, like ceiling fixtures, instead of one light per (often sliver-shaped) cell.
    let first_fill = emitters.len();
    let u = UNITS as f32;
    let needs: Vec<bool> = (0..ncell)
        .map(|c| {
            let deficit = target[c] - result[c];
            pts_of[c].len() >= 3 && level.cells[c].ceil_h - level.cells[c].floor_h > 64 && deficit >= 0.06 && deficit >= 0.15 * target[c]
        })
        .collect();
    let mut room = vec![usize::MAX; ncell];
    let mut rooms: Vec<Vec<usize>> = Vec::new();
    for c0 in 0..ncell {
        if !needs[c0] || room[c0] != usize::MAX {
            continue;
        }
        let id = rooms.len();
        let mut members = vec![c0];
        room[c0] = id;
        let mut k = 0;
        while k < members.len() {
            let c = members[k];
            k += 1;
            let cell = &level.cells[c];
            for ed in &cell.edges {
                let Some(nb) = ed.neighbor.map(|n| n as usize) else { continue };
                let Some(nc) = level.cells.get(nb) else { continue };
                let same = (nc.floor_h - cell.floor_h).abs() <= 128 && (nc.ceil_h - cell.ceil_h).abs() <= 128;
                if needs[nb] && room[nb] == usize::MAX && same && (target[nb] - target[c]).abs() <= 0.2 && is_sky_cell[nb] == is_sky_cell[c] {
                    room[nb] = id;
                    members.push(nb);
                }
            }
        }
        rooms.push(members);
    }
    for members in &rooms {
        if emitters.len() >= MAX_EMITTERS {
            break;
        }
        let cells: Vec<&Cell> = members.iter().map(|&c| &level.cells[c]).collect();
        let height = cells.iter().map(|c| (c.ceil_h - c.floor_h) as f32).sum::<f32>() / cells.len() as f32 / u;
        let spacing = (2.2 * height).clamp(2.5, 7.0) * u;
        let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        for &c in members {
            for p in &pts_of[c] {
                lo = lo.min(*p);
                hi = hi.max(*p);
            }
        }
        let ext = hi - lo;
        let nx = (ext.x / spacing).ceil().max(1.0) as i32;
        let ny = (ext.y / spacing).ceil().max(1.0) as i32;
        let mut spots: Vec<(usize, Vec2)> = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let p = lo + Vec2::new((ix as f32 + 0.5) * ext.x / nx as f32, (iy as f32 + 0.5) * ext.y / ny as f32);
                if let Some(&c) = members.iter().find(|&&c| inside_convex(&pts_of[c], p)) {
                    spots.push((c, p));
                }
            }
        }
        // Cells the grid missed (narrow corridors, odd shapes) get their own fill when no spot
        // is near their centre.
        for &c in members {
            let ctr = centroid(&pts_of[c]);
            if !spots.is_empty() && spots.iter().all(|(_, p)| (*p - ctr).length() > 0.4 * spacing) {
                spots.push((c, ctr));
            }
        }
        if spots.is_empty() {
            // Thin or scattered room: one fill at the centre of its biggest cell.
            let area = |c: usize| {
                let pts = &pts_of[c];
                let n = pts.len();
                (0..n).map(|k| pts[k].perp_dot(pts[(k + 1) % n])).sum::<f32>().abs()
            };
            let c = *members.iter().max_by(|&&a, &&b| area(a).total_cmp(&area(b))).unwrap();
            spots.push((c, centroid(&pts_of[c])));
        }
        for (c, p) in spots {
            let cell = &level.cells[c];
            let h_cell = (cell.ceil_h - cell.floor_h) as f32 / u;
            let h = cell.ceil_h as f32 / u - (0.3 * h_cell).min(0.6);
            let drop = (h - cell.floor_h as f32 / u).max(0.2);
            let mut e = Emitter {
                pos: Vec3::new(p.x / u, h, -p.y / u),
                range: (spacing / u * 1.6).max(h_cell * 1.8).clamp(3.0, 14.0),
                color: [1.0, 0.95, 0.86],
                strength: 1.0,
                soft2: (0.5 * drop + 0.25 * spacing / u).powi(2),
                lobe: Vec3::NEG_Y * 0.85,
                light: anim_id(cell.ceiling.light.or(cell.floor.light)),
                cell: c as u32,
                kind: EmitterKind::Fill,
                min_strength: 0.0,
                max_strength: 400.0,
            };
            let u0 = unit(&e, c, NO_PORTAL, &portal_sets);
            if u0 <= 1e-6 || emitters.len() >= MAX_EMITTERS {
                continue;
            }
            e.strength = ((target[c] - result[c]).max(0.05) / u0).min(400.0);
            emitters.push(e);
            stats.fills += 1;
        }
    }
    for i in first_fill..emitters.len() {
        let e = emitters[i];
        let before: Vec<usize> = lists.iter().map(|l| l.len()).collect();
        reach(&e, &mut lists, &mut portal_sets, i as u32);
        for c in 0..ncell {
            for k in before[c]..lists[c].len() {
                let (ei, p) = lists[c][k];
                units[c].push(unit(&emitters[ei as usize], c, p, &portal_sets));
            }
        }
    }
    solve(&mut emitters, &lists, &units, 24);

    // Cap the lists by contribution, then settle the strengths for the capped lists.
    for c in 0..ncell {
        if lists[c].len() > MAX_PER_CELL {
            let mut order: Vec<usize> = (0..lists[c].len()).collect();
            let score = |k: usize| units[c][k] * emitters[lists[c][k].0 as usize].strength + if lists[c][k].1 == NO_PORTAL { 1e-3 } else { 0.0 };
            order.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
            order.truncate(MAX_PER_CELL);
            lists[c] = order.iter().map(|&k| lists[c][k]).collect();
            units[c] = order.iter().map(|&k| units[c][k]).collect();
        } else {
            let mut order: Vec<usize> = (0..lists[c].len()).collect();
            order.sort_by(|&a, &b| (units[c][b] * emitters[lists[c][b].0 as usize].strength).total_cmp(&(units[c][a] * emitters[lists[c][a].0 as usize].strength)));
            lists[c] = order.iter().map(|&k| lists[c][k]).collect();
            units[c] = order.iter().map(|&k| units[c][k]).collect();
        }
    }
    let result = solve(&mut emitters, &lists, &units, 12);

    let (mut err, mut n) = (0.0, 0);
    for c in 0..ncell {
        if target[c] > 0.05 && !samp[c].is_empty() {
            err += (result[c] / target[c] - 1.0).abs();
            n += 1;
        }
    }
    stats.mean_error = err / n.max(1) as f32;
    let cells = (0..ncell).map(|c| CellLights { entries: lists[c].clone(), sky: sky[c], target: target[c], result: result[c] }).collect();
    stats.millis = t0.elapsed().as_secs_f64() * 1000.0;
    // SL_LIGHTS_DEBUG=<cell>: print what the solve did there.
    if let Some(c) = std::env::var("SL_LIGHTS_DEBUG").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&c| c < ncell) {
        eprintln!("cell {c}: target {:.2} base {:.2} result {:.2} sky {:.2}", target[c], base[c], result[c], sky[c]);
        for (k, &(e, p)) in lists[c].iter().enumerate() {
            let em = &emitters[e as usize];
            eprintln!("  {:?} #{e} cell {} pos {:.1},{:.1},{:.1} s {:.2} unit {:.3} range {:.1} portals {}", em.kind, em.cell, em.pos.x, em.pos.y, em.pos.z, em.strength, units[c][k], em.range, if p == NO_PORTAL { 0 } else { portal_sets[p as usize].len() });
        }
    }
    InferredLights { emitters, portals, portal_sets, cells, sun, sky_color, sky_scale, stats }
}

/// GPU layouts (std430 storage, all vec4-sized).
impl InferredLights {
    /// Four vec4 per emitter: (pos, range), (colour * strength, soft2), (lobe, light id bits),
    /// (1 / reference intensity of the light, 0, 0, 0).
    pub fn emitter_words(&self, level: &Level) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity(self.emitters.len() * 4 + 4);
        for e in &self.emitters {
            let r = level.lights.get(e.light as usize).map_or(1.0, |l| light_ref(l).max(1e-3));
            let s = e.strength;
            out.push([e.pos.x, e.pos.y, e.pos.z, e.range]);
            out.push([e.color[0] * s, e.color[1] * s, e.color[2] * s, e.soft2]);
            out.push([e.lobe.x, e.lobe.y, e.lobe.z, f32::from_bits(e.light)]);
            out.push([1.0 / r, 0.0, 0.0, 0.0]);
        }
        if out.is_empty() {
            out.resize(4, [0.0; 4]);
        }
        out
    }

    /// Per cell: (first entry, entry count | flags << 16 (1 sky cell, 2 next to one) | shadow ray
    /// mask << 24 (from `rt::overlap_layers`), sky amount bits, lifted authored target bits);
    /// entries (emitter, portal refs: offset << 4 | count into the third list, or NO_PORTAL);
    /// portal refs.
    pub fn cell_words(&self, ray_masks: &[u8]) -> (Vec<[u32; 4]>, Vec<[u32; 2]>, Vec<u32>) {
        let mut cells = Vec::with_capacity(self.cells.len().max(1));
        let mut entries = Vec::new();
        let mut refs: Vec<u32> = Vec::new();
        let mut placed = vec![u32::MAX; self.portal_sets.len()];
        for (ci, c) in self.cells.iter().enumerate() {
            let flags = if c.sky >= 0.999 { 1 } else if c.sky > 0.0 { 2 } else { 0 };
            let mask = ray_masks.get(ci).copied().unwrap_or(0xff) as u32;
            cells.push([entries.len() as u32, c.entries.len().min(0xffff) as u32 | flags << 16 | mask << 24, c.sky.to_bits(), c.target.max(1e-3).to_bits()]);
            for &(e, set) in &c.entries {
                if set == NO_PORTAL {
                    entries.push([e, NO_PORTAL]);
                    continue;
                }
                let ps = &self.portal_sets[set as usize];
                if placed[set as usize] == u32::MAX {
                    placed[set as usize] = refs.len() as u32;
                    refs.extend(ps.iter().take(15));
                }
                entries.push([e, placed[set as usize] << 4 | ps.len().min(15) as u32]);
            }
        }
        if cells.is_empty() {
            cells.push([0; 4]);
        }
        if entries.is_empty() {
            entries.push([0; 2]);
        }
        if refs.is_empty() {
            refs.push(0);
        }
        (cells, entries, refs)
    }

    /// Two vec4 per portal: (a.x, a.z, b.x, b.z), (lo, hi, 0, 0).
    pub fn portal_words(&self) -> Vec<[f32; 4]> {
        let mut out: Vec<[f32; 4]> = self.portals.iter().flat_map(|p| [[p.a.x, p.a.y, p.b.x, p.b.y], [p.lo, p.hi, 0.0, 0.0]]).collect();
        if out.is_empty() {
            out.resize(2, [0.0; 4]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Emitters sit inside (or within their surface offset of) their cell, counts stay bounded,
    /// and lists only reference real emitters and portals.
    #[test]
    fn emitters_lie_in_their_cells_and_counts_are_bounded() {
        let level = Level::from_json(include_str!("../../../levels/hangar.json")).unwrap();
        let inf = infer(&level, &LevelTextures::none(&level));
        assert!(!inf.emitters.is_empty());
        assert!(inf.emitters.len() <= MAX_EMITTERS);
        let u = UNITS as f32;
        for (i, e) in inf.emitters.iter().enumerate() {
            let cell = &level.cells[e.cell as usize];
            let pts = cell_points(&level, cell);
            let p = Vec2::new(e.pos.x * u, -e.pos.z * u);
            // Inside the footprint, allowing for the surface offset (and fills at the centroid).
            let n = pts.len();
            let slack = SURFACE_OFFSET * u + 1.0;
            let inside = (0..n).all(|k| {
                let (a, b) = (pts[k], pts[(k + 1) % n]);
                (b - a).perp_dot(p - a) / (b - a).length() >= -slack
            });
            assert!(inside, "emitter {i} ({:?}) outside cell {}", e.kind, e.cell);
            let h = e.pos.y * u;
            assert!(h >= cell.floor_h as f32 - slack && h <= cell.ceil_h as f32 + slack, "emitter {i} height {h}");
            assert!(e.strength.is_finite() && e.strength >= 0.0);
        }
        for c in &inf.cells {
            assert!(c.entries.len() <= MAX_PER_CELL);
            for &(e, p) in &c.entries {
                assert!((e as usize) < inf.emitters.len());
                assert!(p == NO_PORTAL || inf.portal_sets[p as usize].iter().all(|&q| (q as usize) < inf.portals.len()));
            }
        }
        // The solve lands most cells near their authored light.
        assert!(inf.stats.mean_error < 0.35, "mean error {}", inf.stats.mean_error);
    }

    /// Light from a cell reaches a neighbour only through the shared portal: a point behind a
    /// wall (segment misses the opening) is rejected.
    #[test]
    fn portal_test_blocks_light_around_corners() {
        let pt = Portal { a: Vec2::new(0.0, 0.0), b: Vec2::new(0.0, 1.0), lo: 0.0, hi: 2.0 };
        let light = Vec3::new(-1.0, 1.0, 0.5);
        assert!(portal_pass(&pt, Vec3::new(1.0, 1.0, 0.5), light));
        assert!(!portal_pass(&pt, Vec3::new(1.0, 1.0, 3.0), light));
        assert!(!portal_pass(&pt, Vec3::new(1.0, 3.5, 0.5), Vec3::new(-1.0, 3.5, 0.5)));
    }
}
