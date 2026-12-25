//! Ray-traced inferred lighting ("GI"): `--lights inferred` on adapters with ray queries.
//! CPU side: lightmap atlas, area emitters, per-cell emitter lists, the exposure fit. GPU side in
//! `gi_gpu.rs` / `gi.wgsl`; the scene shader reads the result in `scene_gi.wgsl`.
//!
//! Lightmap: every opaque, non-sky polygon gets a chart in one atlas, a world-aligned grid of
//! [`TEXEL`]-sized texels (floors and ceilings on the world xz grid, walls on (along the wall
//! line, height)), with a one-texel border. Coplanar polygons of neighbouring cells therefore
//! sample the same world points, so lighting is continuous across cell boundaries. A compute
//! pass updates the texels every frame with ray queries and keeps a moving average:
//! - direct light from area emitters: the unshadowed irradiance of each emitter polygon is exact
//!   (Lambert's polygon formula, clipped to the texel's horizon); shadow rays to random points
//!   on emitters picked by that irradiance give the visible fraction (soft penumbrae);
//! - sun visibility (for bounce and to tell the scene shader where shadow edges are);
//! - one cosine-weighted bounce ray: a hit reads the previous frame's lightmap at the hit (so
//!   bounces add up over frames into multi-bounce light), a miss sees the sky.
//!
//! Emitters, trusted first: the level's fixtures ([`level_fixtures`], spheres), emissive surfaces
//! (their real polygons), glow-mask blobs (small quads where the mask is bright), emissive
//! liquids. Small, strong emitters are "hard": the scene shader evaluates them exactly per pixel,
//! bands them and traces crisp shadows at their penumbrae (cartoony, clean edges); the rest are
//! "soft" and stay in the lightmap, smooth and unbanded.
//!
//! Rooms the emitters do not light enough get no invented light source: after a calibration
//! accumulation the lightmap is measured per cell, and cells far below their authored light get
//! a measured ambient term in the authored light's colour ([`ambient_texels`]), blended smoothly
//! across cell boundaries and darkened by ambient occlusion in the scene shader. It has no shape
//! of its own (no pools or arcs on walls).
//!
//! Strength: emitter radiance is the surface's display emission times one global gain fitted to
//! the authored per-cell light (log-space median), then gently corrected per emitter (a bounded
//! factor) - never per cell, so cell boundaries never show as steps.

use std::collections::HashMap;

use glam::{Vec2, Vec3};
use sl_map::{CellId, Level, SurfaceMode, UNITS};

use crate::lights::{self, Sun};
use crate::mesh::{INFO_LAYER_MASK, INFO_MODE_SHIFT, LevelMesh, MODE_LIQUID, MODE_SKY, NO_LAYER};
use crate::textures::LevelTextures;

/// Lightmap texel edge, world units.
pub const TEXEL: f32 = 0.125;
/// Atlas budget; the texel grows until the level fits.
pub const MAX_TEXELS: usize = 4 << 20;
pub const MAX_ATLAS_DIM: u32 = 8192;
/// Most emitters in one cell's list (the compute shader's array size).
pub const MAX_LIST: usize = 64;
pub const MAX_EMITTERS: usize = 1 << 16;
/// Most vertices of one emitter polygon (bigger polygons are split).
pub const MAX_VERTS: usize = 8;
pub const NO_CHART: u32 = u32::MAX;
pub const NO_LIGHT: u32 = u32::MAX;
/// Glow-mask texels are drawn at this multiple of their albedo (`Look::glow_gain`).
const GLOW_GAIN: f32 = 2.0;
/// Most glow emitters per polygon and mask blob (evenly thinned; the kept ones get the power).
const MAX_GLOW_PER_POLY: usize = 6;
/// Lift of the authored light toward full before it becomes the target.
pub const LIFT: f32 = 0.1;
/// Share of the target expected from direct light; the bounce adds the rest.
const DIRECT_SHARE: f32 = 0.72;
/// Irradiance ("lit" units: what multiplies albedo) below which an emitter is out of range.
const RANGE_EPS: f32 = 0.0025;

/// Emitters at most this big (bounding radius, world units) can be hard (spheres always can).
const HARD_RADIUS: f32 = 0.45;
/// ... and must reach this much light ("lit" units) somewhere.
const HARD_PEAK: f32 = 0.12;
/// A hard emitter is in a cell's per-pixel list where it reaches at least this much.
const PIXEL_EPS: f32 = 0.006;
/// Most hard emitters per cell (`GI_PIXEL_MAX` in scene_gi.wgsl).
pub const PIXEL_MAX: usize = 6;

/// Saturation kept in the light cast by guessed emitters, and by the sky.
pub const LIGHT_SATURATION: f32 = 0.2;

pub fn lift(x: f32) -> f32 {
    LIFT + (1.0 - LIFT) * x
}

pub(crate) fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// An explicit light fixture, trusted as given (the level format will carry these).
#[derive(Debug, Clone, Copy)]
pub struct Fixture {
    /// World units.
    pub pos: Vec3,
    pub cell: CellId,
    /// Linear colour.
    pub color: [f32; 3],
    /// Light ("lit" units, what multiplies albedo) on a surface facing it one world unit away.
    pub intensity: f32,
    /// Radius of the glowing ball, world units (soft shadows grow with it).
    pub radius: f32,
    /// Authored light it animates with.
    pub light: Option<u32>,
}

/// Light ("lit" units) one world unit from a level fixture of intensity 1.
pub const FIXTURE_LIGHT: f32 = 3.5;
/// `glow` fixtures at least this big (world units) are decorative suns and skies, not lamps.
const DECOR_GLOW_RADIUS: f32 = 0.5;

/// The level's own fixtures (`Level::fixtures`) as trusted emitters. Fixtures in missing cells,
/// with non-finite numbers or no light, and big decorative `glow`s are skipped.
pub fn level_fixtures(level: &Level) -> Vec<Fixture> {
    level
        .fixtures
        .iter()
        .filter_map(|f| {
            let cell = level.cells.get(f.cell as usize)?;
            if f.kind == "glow" && f.radius >= DECOR_GLOW_RADIUS {
                return None;
            }
            let color = f.color.map(|c| if c.is_finite() { c.clamp(0.0, 16.0) } else { 0.0 });
            let intensity = if f.intensity.is_finite() { f.intensity.clamp(0.0, 16.0) } else { 0.0 };
            if intensity <= 0.0 || lum(color) <= 1e-4 {
                return None;
            }
            let [x, y, h] = f.pos;
            let pos = crate::mesh::map_to_world(x as f64, y as f64, cell.floor_h as f64 + h as f64);
            // At least a quarter unit: the inverse square law of a tiny ball blows out the wall it stands by.
            let radius = if f.radius.is_finite() { f.radius.clamp(0.25, 1.0) } else { 0.25 };
            Some(Fixture { pos, cell: f.cell, color, intensity: intensity * FIXTURE_LIGHT, radius, light: f.light })
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct Chart {
    /// Unit axes of the chart grid and the plane normal; grid point (s, t) is
    /// `u * s + v * t + n * d` in world units.
    pub u: Vec3,
    pub v: Vec3,
    pub n: Vec3,
    pub d: f32,
    /// Grid index of the chart's first texel (texel i covers s in [i, i + 1] * texel).
    pub i0: i32,
    pub j0: i32,
    pub w: u32,
    pub h: u32,
    /// Atlas position of the first texel.
    pub off: [u32; 2],
    /// Mesh polygon the chart was made for.
    pub poly: usize,
}

impl Chart {
    fn new(mesh: &LevelMesh, pi: usize, texel: f32) -> Option<Chart> {
        let p = &mesh.polys[pi];
        let n = p.normal.normalize_or_zero();
        if n == Vec3::ZERO || p.count < 3 {
            return None;
        }
        let (u, v) = if n.y.abs() > 0.5 { (Vec3::X, Vec3::Z) } else { (Vec3::new(-n.z, 0.0, n.x).normalize(), Vec3::Y) };
        let (mut s0, mut s1, mut t0, mut t1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for k in 0..p.count {
            let q = Vec3::from(mesh.vertices[(p.first + k) as usize].pos);
            let (s, t) = (q.dot(u) / texel, q.dot(v) / texel);
            (s0, s1, t0, t1) = (s0.min(s), s1.max(s), t0.min(t), t1.max(t));
        }
        if s1 - s0 < 1e-4 || t1 - t0 < 1e-4 {
            return None;
        }
        let i0 = s0.floor() as i32 - 1;
        let j0 = t0.floor() as i32 - 1;
        let w = (s1.ceil() as i32 + 1 - i0) as u32;
        let h = (t1.ceil() as i32 + 1 - j0) as u32;
        let d = Vec3::from(mesh.vertices[p.first as usize].pos).dot(n);
        Some(Chart { u, v, n, d, i0, j0, w, h, off: [0, 0], poly: pi })
    }

    /// Atlas texel coordinates (texel centres at .5) of world point `p`, clamped to the chart.
    pub fn lm(&self, p: Vec3, texel: f32) -> [f32; 2] {
        let s = p.dot(self.u) / texel - self.i0 as f32;
        let t = p.dot(self.v) / texel - self.j0 as f32;
        [self.off[0] as f32 + s.clamp(0.5, self.w as f32 - 0.5), self.off[1] as f32 + t.clamp(0.5, self.h as f32 - 0.5)]
    }
}

/// Lightmap layout.
#[derive(Debug, Clone)]
pub struct Atlas {
    pub width: u32,
    pub height: u32,
    pub texel: f32,
    pub charts: Vec<Chart>,
    /// Chart of each mesh polygon at build time ([`NO_CHART`]: none).
    pub poly_chart: Vec<u32>,
    by_key: HashMap<u64, u32>,
    /// Key of every build-mesh polygon.
    keys: Vec<u64>,
}

/// Polygons that get a lightmap: opaque-pass and glass geometry, not sky, not liquid.
fn lightmapped(mesh: &LevelMesh, pi: usize) -> bool {
    let p = &mesh.polys[pi];
    let info = mesh.vertices[p.first as usize].info;
    let mode = (info >> INFO_MODE_SHIFT) & 3;
    mode != MODE_SKY && mode != MODE_LIQUID
}

/// Coarsest texel [`Atlas::build`] tries before giving up (world units).
const MAX_TEXEL: f32 = 2.0;

impl Atlas {
    /// `None` when even [`MAX_TEXEL`] texels exceed the budget (a level with so many polygons
    /// that their one-texel borders alone fill it): the renderer then keeps the old inferred path.
    pub fn build(mesh: &LevelMesh) -> Option<Atlas> {
        Atlas::build_with(mesh, TEXEL, MAX_TEXELS)
    }

    /// [`Atlas::build`] with a finest texel size and a texel budget of the caller's choice.
    pub fn build_with(mesh: &LevelMesh, finest: f32, max_texels: usize) -> Option<Atlas> {
        let mut texel = finest;
        loop {
            if texel > MAX_TEXEL {
                return None;
            }
            let mut charts: Vec<Chart> = (0..mesh.polys.len()).filter(|&pi| lightmapped(mesh, pi)).filter_map(|pi| Chart::new(mesh, pi, texel)).collect();
            let total: usize = charts.iter().map(|c| (c.w * c.h) as usize).sum();
            if total > max_texels {
                texel *= 1.25;
                continue;
            }
            let max_w = charts.iter().map(|c| c.w).max().unwrap_or(1);
            let width = (((total as f32 * 1.1).sqrt() as u32).max(max_w).max(64)).div_ceil(64) * 64;
            let mut order: Vec<usize> = (0..charts.len()).collect();
            order.sort_by(|&a, &b| charts[b].h.cmp(&charts[a].h).then(charts[b].w.cmp(&charts[a].w)));
            let (mut x, mut y, mut row) = (0u32, 0u32, 0u32);
            for &k in &order {
                let c = &mut charts[k];
                if x + c.w > width {
                    y += row;
                    x = 0;
                    row = 0;
                }
                c.off = [x, y];
                x += c.w;
                row = row.max(c.h);
            }
            let height = (y + row).max(1);
            if width > MAX_ATLAS_DIM || height > MAX_ATLAS_DIM {
                texel *= 1.25;
                continue;
            }
            let mut poly_chart = vec![NO_CHART; mesh.polys.len()];
            let mut by_key = HashMap::new();
            for (k, c) in charts.iter().enumerate() {
                poly_chart[c.poly] = k as u32;
                by_key.insert(mesh.polys[c.poly].key, k as u32);
            }
            let keys = mesh.polys.iter().map(|p| p.key).collect();
            return Some(Atlas { width, height, texel, charts, poly_chart, by_key, keys });
        }
    }

    /// Set `Vertex::lm` for every polygon of `mesh` (the build mesh, or a rebuilt one after moving
    /// geometry: polygons are matched by key and clamped to their old chart).
    pub fn assign(&self, mesh: &mut LevelMesh) {
        for p in &mesh.polys {
            let chart = self.by_key.get(&p.key).map(|&k| &self.charts[k as usize]).filter(|c| c.n.dot(p.normal) > 0.99);
            for k in p.first..p.first + p.count {
                let v = &mut mesh.vertices[k as usize];
                v.lm = chart.map_or([-1.0, -1.0], |c| c.lm(Vec3::from(v.pos), self.texel));
            }
        }
    }

    /// Chart of the polygon with this key, if it still faces the way the chart does.
    pub fn chart_of(&self, key: u64, normal: Vec3) -> Option<u32> {
        self.by_key.get(&key).copied().filter(|&k| self.charts[k as usize].n.dot(normal) > 0.99)
    }

    pub fn texels(&self) -> usize {
        self.charts.iter().map(|c| (c.w * c.h) as usize).sum()
    }

    /// Polygon key a chart was made for.
    pub fn key_of(&self, c: &Chart) -> u64 {
        self.keys[c.poly]
    }
}

/// One lightmap texel to update: where to sample, and where it lives in the atlas.
#[derive(Debug, Clone, Copy)]
pub struct Texel {
    pub pos: Vec3,
    pub normal: Vec3,
    pub cell: u32,
    /// `(y * width + x)` in the atlas.
    pub index: u32,
    /// Jitter extent (world vectors spanning the texel's footprint; zero at polygon borders).
    pub ju: Vec3,
    pub jv: Vec3,
}

fn poly2(mesh: &LevelMesh, c: &Chart) -> Vec<Vec2> {
    let p = &mesh.polys[c.poly];
    (p.first..p.first + p.count)
        .map(|k| {
            let q = Vec3::from(mesh.vertices[k as usize].pos);
            Vec2::new(q.dot(c.u), q.dot(c.v))
        })
        .collect()
}

fn inside2(pts: &[Vec2], sign: f32, p: Vec2, eps: f32) -> bool {
    let n = pts.len();
    (0..n).all(|i| {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let e = b - a;
        sign * e.perp_dot(p - a) >= eps * e.length()
    })
}

fn closest_on_boundary(pts: &[Vec2], p: Vec2) -> Vec2 {
    let n = pts.len();
    let mut best = pts[0];
    let mut bd = f32::MAX;
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
        let q = a + ab * t;
        let d = (q - p).length_squared();
        if d < bd {
            bd = d;
            best = q;
        }
    }
    best
}

/// Texels of every chart, in chart order.
pub fn texels(mesh: &LevelMesh, atlas: &Atlas) -> Vec<Texel> {
    let mut out = Vec::with_capacity(atlas.texels());
    for c in &atlas.charts {
        chart_texels(mesh, atlas, c, c.poly, &mut out);
    }
    out
}

/// Texels of chart `c` on mesh polygon `pi` (the chart's own, or the same polygon in a rebuilt
/// mesh after geometry moved: the grid stays, points are clamped into the polygon as it is now).
pub fn chart_texels(mesh: &LevelMesh, atlas: &Atlas, c: &Chart, pi: usize, out: &mut Vec<Texel>) {
    let h = atlas.texel;
    let c = &Chart { poly: pi, d: Vec3::from(mesh.vertices[mesh.polys[pi].first as usize].pos).dot(c.n), ..c.clone() };
    let pts = poly2(mesh, c);
    let area: f32 = (0..pts.len()).map(|i| pts[i].perp_dot(pts[(i + 1) % pts.len()])).sum();
    let sign = area.signum();
    let ctr = pts.iter().copied().sum::<Vec2>() / pts.len() as f32;
    let cell = mesh.polys[c.poly].cell;
    for j in 0..c.h {
        for i in 0..c.w {
            let s = (c.i0 + i as i32) as f32 * h + 0.5 * h;
            let t = (c.j0 + j as i32) as f32 * h + 0.5 * h;
            let mut p = Vec2::new(s, t);
            let full = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].iter().all(|&(a, b)| inside2(&pts, sign, p + Vec2::new(a, b) * 0.5 * h, 0.002));
            if !full && !inside2(&pts, sign, p, 0.002) {
                let q = closest_on_boundary(&pts, p);
                let to_c = ctr - q;
                p = q + to_c.normalize_or_zero() * to_c.length().min(0.01);
            }
            let jit = if full { h } else { 0.0 };
            out.push(Texel {
                pos: c.u * p.x + c.v * p.y + c.n * c.d,
                normal: c.n,
                cell,
                index: (c.off[1] + j) * atlas.width + c.off[0] + i,
                ju: c.u * jit,
                jv: c.v * jit,
            });
        }
    }
}

/// Ambient blends between neighbouring cells over this distance (world units).
pub const AMB_BLEND: f32 = 1.0;

/// f32 to IEEE half (round to nearest, no denormals: tiny values flush to zero).
pub fn f32_to_half(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if x.is_nan() {
        return 0x7e00;
    }
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        return sign;
    }
    let m = (b & 0x7f_ffff) + 0x1000;
    if m & 0x80_0000 != 0 {
        return if e + 1 >= 31 { sign | 0x7bff } else { sign | (((e + 1) as u16) << 10) };
    }
    sign | ((e as u16) << 10) | (m >> 13) as u16
}

/// Measured ambient per lightmap texel (rgba16f words, atlas `width` x `height`): each cell's
/// ambient `amb` (linear rgb), blended with its portal neighbours' over [`AMB_BLEND`] so cell
/// boundaries never show, slightly stronger on up-facing surfaces (light from above).
/// `texels`: (atlas index, cell, position, normal).
pub fn ambient_texels(level: &Level, texels: &[(u32, u32, Vec3, Vec3)], amb: &[[f32; 3]], width: u32, height: u32) -> Vec<[u16; 4]> {
    let mut out = vec![[0u16; 4]; (width * height) as usize];
    let ncell = level.cells.len();
    if amb.iter().all(|a| a.iter().all(|&x| x <= 0.0)) {
        return out;
    }
    let u = UNITS as f32;
    let pts: Vec<Vec<Vec2>> = level.cells.iter().map(|c| lights::cell_points(level, c).into_iter().map(|p| p / u).collect()).collect();
    let span: Vec<(f32, f32)> = level.cells.iter().map(|c| (c.floor_h as f32 / u, c.ceil_h as f32 / u)).collect();
    let bounds: Vec<(Vec2, Vec2)> = pts.iter().map(|p| p.iter().fold((Vec2::splat(f32::MAX), Vec2::splat(f32::MIN)), |(lo, hi), q| (lo.min(*q), hi.max(*q)))).collect();
    // Portal neighbours within reach (bounding boxes), breadth first.
    let near: Vec<Vec<usize>> = (0..ncell)
        .map(|c| {
            let mut seen = vec![c];
            let mut k = 0;
            while k < seen.len() && seen.len() < 24 {
                let a = seen[k];
                k += 1;
                for nb in level.cells[a].edges.iter().filter_map(|e| e.neighbor).map(|n| n as usize) {
                    if nb >= ncell || seen.contains(&nb) || pts[nb].len() < 3 {
                        continue;
                    }
                    let gap = (bounds[nb].0 - bounds[c].1).max(bounds[c].0 - bounds[nb].1).max(Vec2::ZERO).length();
                    if gap < AMB_BLEND {
                        seen.push(nb);
                    }
                }
            }
            seen
        })
        .collect();
    let dist = |j: usize, p: Vec3| -> f32 {
        let q = Vec2::new(p.x, -p.z);
        let poly = &pts[j];
        let n = poly.len();
        let inside = (0..n).all(|i| (poly[(i + 1) % n] - poly[i]).perp_dot(q - poly[i]) >= -1e-4);
        let d2 = if inside { 0.0 } else { closest_on_boundary(poly, q).distance(q) };
        let dy = (span[j].0 - p.y).max(p.y - span[j].1).max(0.0);
        (d2 * d2 + dy * dy).sqrt()
    };
    let zero = |a: &[f32; 3]| a.iter().all(|&x| x <= 0.0);
    for &(index, cell, pos, normal) in texels {
        let c = cell as usize;
        let Some(cand) = near.get(c) else { continue };
        if cand.iter().all(|&j| zero(&amb[j])) {
            continue;
        }
        let (mut sw, mut sa) = (0.0, [0.0f32; 3]);
        for &j in cand {
            let w = if j == c {
                1.0
            } else {
                let t = (dist(j, pos) / AMB_BLEND).clamp(0.0, 1.0);
                1.0 - t * t * (3.0 - 2.0 * t)
            };
            sw += w;
            for k in 0..3 {
                sa[k] += w * amb[j][k];
            }
        }
        let dirk = 0.85 + 0.15 * normal.y;
        if let Some(o) = out.get_mut(index as usize) {
            *o = [f32_to_half(sa[0] / sw * dirk), f32_to_half(sa[1] / sw * dirk), f32_to_half(sa[2] / sw * dirk), 0];
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitterKind {
    /// Explicit fixture (trusted).
    Fixture,
    /// Emissive surface polygon.
    Surface,
    /// Glow-mask blob on a textured surface.
    Glow,
    /// Emissive liquid surface.
    Liquid,
    /// Path-traced mode only: a lamp strip invented for a lampless room (see `pt.rs`).
    Lamp,
    /// Path-traced mode only: a sky surface seen as an area light.
    Sky,
}

#[derive(Debug, Clone)]
pub struct AreaEmitter {
    /// Convex polygon, world units, at most [`MAX_VERTS`]; empty for a sphere.
    pub verts: Vec<Vec3>,
    /// Sphere radius (fixtures), 0 for polygons.
    pub sphere: f32,
    pub center: Vec3,
    /// Emitting side (polygons are one-sided).
    pub normal: Vec3,
    /// Radiance at the authored light's reference intensity, before the gain.
    pub radiance: [f32; 3],
    /// Gain from the fit (1 for trusted emitters).
    pub scale: f32,
    pub light: u32,
    pub cell: u32,
    pub area: f32,
    /// Bounding radius around `center`.
    pub radius: f32,
    /// Contribution windowed to zero at this distance (beyond `radius`).
    pub range: f32,
    pub kind: EmitterKind,
    /// 1 / the reference intensity of `light` (its animation scales the emitter by current / ref).
    pub inv_ref: f32,
}

impl AreaEmitter {
    pub(crate) fn polygon(verts: Vec<Vec3>, normal: Vec3, radiance: [f32; 3], light: u32, cell: u32, kind: EmitterKind) -> AreaEmitter {
        let center = verts.iter().copied().sum::<Vec3>() / verts.len() as f32;
        let area = (1..verts.len() - 1).map(|k| (verts[k] - verts[0]).cross(verts[k + 1] - verts[0]).length() * 0.5).sum();
        let radius = verts.iter().map(|v| (*v - center).length()).fold(0.0, f32::max);
        AreaEmitter { verts, sphere: 0.0, center, normal, radiance, scale: 1.0, light, cell, area, radius, range: 1.0, kind, inv_ref: 1.0 }
    }

    fn power(&self) -> f32 {
        lum(self.radiance) * self.scale * self.area
    }
}

/// Smooth range window, mirrored in `gi.wgsl`.
fn window(e: &AreaEmitter, x: Vec3) -> f32 {
    let q = ((x - e.center).length() - e.radius).max(0.0) / e.range;
    if q >= 1.0 {
        return 0.0;
    }
    let w = 1.0 - q * q * q * q;
    w * w
}

/// Fraction of the cosine-weighted hemisphere above `x` (normal `n`) covered by the convex
/// polygon `verts`: its unshadowed irradiance / pi per unit radiance (Lambert's formula, the
/// polygon clipped to the horizon). Mirrored in `gi.wgsl`.
pub fn form_factor(x: Vec3, n: Vec3, verts: &[Vec3]) -> f32 {
    const EPS: f32 = 1e-4;
    let mut q: Vec<Vec3> = Vec::with_capacity(verts.len() + 1);
    let m = verts.len();
    for i in 0..m {
        let a = verts[(i + m - 1) % m] - x;
        let b = verts[i] - x;
        let (da, db) = (a.dot(n), b.dot(n));
        if (da >= EPS) != (db >= EPS) {
            q.push(a + (b - a) * ((EPS - da) / (db - da)));
        }
        if db >= EPS {
            q.push(b);
        }
    }
    if q.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..q.len() {
        let a = q[i].normalize();
        let b = q[(i + 1) % q.len()].normalize();
        let c = a.cross(b);
        let l = c.length();
        if l > 1e-7 {
            s += l.atan2(a.dot(b)) * c.dot(n) / l;
        }
    }
    s.abs() / (2.0 * std::f32::consts::PI)
}

/// Unshadowed light (lit units, per unit radiance and gain) from `e` at `x`, normal `n`.
pub(crate) fn unit_light(e: &AreaEmitter, x: Vec3, n: Vec3) -> f32 {
    let w = window(e, x);
    if w <= 0.0 {
        return 0.0;
    }
    if e.sphere > 0.0 {
        let d = e.center - x;
        let d2 = d.length_squared().max(e.sphere * e.sphere);
        return w * e.sphere * e.sphere / d2 * n.dot(d.normalize_or_zero()).max(0.0);
    }
    if (x - e.center).dot(e.normal) <= 1e-4 {
        return 0.0;
    }
    w * form_factor(x, n, &e.verts)
}

#[derive(Debug, Clone, Default)]
pub struct GiStats {
    pub texels: usize,
    pub atlas: (u32, u32),
    pub texel: f32,
    pub charts: usize,
    pub fixtures: usize,
    pub surfaces: usize,
    pub glows: usize,
    pub liquids: usize,
    /// Hard emitters (per-pixel, banded, crisp shadows).
    pub hard: usize,
    /// Cells whose list hit [`MAX_LIST`].
    pub full_lists: usize,
    pub gain: f32,
    /// Mean |log(result / target)| over lit, non-sky cells (unshadowed direct + expected bounce).
    pub mean_log_error: f32,
    pub millis: f64,
}

/// Everything the GPU needs, CPU side.
#[derive(Debug, Clone)]
pub struct GiScene {
    pub atlas: Atlas,
    pub texels: Vec<Texel>,
    pub emitters: Vec<AreaEmitter>,
    /// Emitter indices per cell, strongest first.
    pub lists: Vec<Vec<u32>>,
    pub sky_cell: Vec<bool>,
    pub sun: Option<Sun>,
    /// Sun light ("lit" units on a surface facing it) and colour.
    pub sun_k: f32,
    /// Radiance gain for bounce rays that see the sky; untextured sky colour (linear).
    pub sky_gain: f32,
    pub sky_color: [f32; 3],
    /// Texture layer of the sky panorama.
    pub sky_layer: Option<u32>,
    pub any_sky: bool,
    /// Per mesh triangle: (albedo, chart or NO_CHART), for bounce hits.
    pub tri_albedo: Vec<([f32; 3], u32)>,
    /// Per cell: the light the authored level asks for (lifted), and whether the exposure fit
    /// counts the cell.
    pub target: Vec<f32>,
    pub fit_cell: Vec<bool>,
    /// Per cell: hard emitters at the head of its list (evaluated per pixel).
    pub npix: Vec<u32>,
    /// Per cell: authored light (reference intensity, unlifted) and its colour (max channel 1).
    pub authored: Vec<f32>,
    pub light_color: Vec<[f32; 3]>,
    pub stats: GiStats,
}

/// What the lightmap build needs from the level's textures (small: kept so the build can wait
/// for the first use of ray-traced lighting).
#[derive(Debug, Clone, Default)]
pub struct GiTex {
    /// Mean linear albedo per texture image.
    pub albedo: Vec<[f32; 3]>,
    /// Glow-mask blobs per texture image.
    pub blobs: Vec<Vec<lights::Blob>>,
    /// The sky panorama and its texture layer.
    pub sky: Option<crate::textures::Image>,
    pub sky_layer: Option<u32>,
}

impl GiTex {
    pub fn new(level: &Level, textures: &LevelTextures, material_layer: &[Option<u32>]) -> GiTex {
        let blobs = (0..textures.images.len())
            .map(|i| match textures.glow.get(i).and_then(|g| g.as_ref()) {
                Some(g) => lights::glow_blobs(g, &textures.images[i]),
                None => Vec::new(),
            })
            .collect();
        let sky_layer = crate::sky_material_layer(level, material_layer).filter(|&l| (l as usize) < textures.images.len());
        GiTex { albedo: mean_albedo(textures), blobs, sky: sky_layer.map(|l| textures.images[l as usize].clone()), sky_layer }
    }
}

/// Mean linear albedo of every texture image.
fn mean_albedo(textures: &LevelTextures) -> Vec<[f32; 3]> {
    let lut = lights::lut();
    textures
        .images
        .iter()
        .map(|img| {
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
        .collect()
}

/// Split a convex polygon into fans of at most [`MAX_VERTS`] vertices.
pub(crate) fn split(verts: &[Vec3]) -> Vec<Vec<Vec3>> {
    if verts.len() <= MAX_VERTS {
        return vec![verts.to_vec()];
    }
    let mut out = Vec::new();
    let mut k = 1;
    while k + 1 < verts.len() {
        let end = (k + MAX_VERTS - 1).min(verts.len());
        let mut p = vec![verts[0]];
        p.extend_from_slice(&verts[k..end]);
        out.push(p);
        k = end - 1;
    }
    out
}

/// Per mesh triangle: (albedo, chart or [`NO_CHART`]), for bounce hits.
fn tri_albedo(mesh: &LevelMesh, atlas: &Atlas, gt: &GiTex) -> Vec<([f32; 3], u32)> {
    let mut out = vec![([0.0; 3], NO_CHART); mesh.indices.len() / 3];
    for p in &mesh.polys {
        let v = &mesh.vertices[p.first as usize];
        let layer = v.info & INFO_LAYER_MASK;
        let albedo = match (layer != NO_LAYER).then(|| gt.albedo.get(layer as usize)).flatten() {
            Some(a) => *a,
            None => v.color,
        };
        let chart = atlas.by_key.get(&p.key).copied().filter(|&k| atlas.charts[k as usize].n.dot(p.normal) > 0.99).unwrap_or(NO_CHART);
        let t0 = p.first_index / 3;
        for t in t0..t0 + p.count.saturating_sub(2) {
            if let Some(slot) = out.get_mut(t as usize) {
                *slot = (albedo, chart);
            }
        }
    }
    out
}

/// The level's own light sources as area emitters (gain 1): `fixtures`, emissive surfaces and
/// liquids, glow-mask blobs. Counts them in `stats`.
pub(crate) fn extract_emitters(level: &Level, mesh: &LevelMesh, gt: &GiTex, fixtures: &[Fixture], stats: &mut GiStats) -> Vec<AreaEmitter> {
    let albedo_img = &gt.albedo;
    let mut emitters: Vec<AreaEmitter> = Vec::new();
    for f in fixtures {
        let r = f.radius.max(0.02);
        emitters.push(AreaEmitter {
            verts: Vec::new(),
            sphere: r,
            center: f.pos,
            normal: Vec3::Y,
            radiance: f.color.map(|c| c * f.intensity / (r * r)),
            scale: 1.0,
            light: f.light.filter(|&l| (l as usize) < level.lights.len()).unwrap_or(NO_LIGHT),
            cell: f.cell,
            area: std::f32::consts::PI * r * r,
            radius: r,
            range: 1.0,
            kind: EmitterKind::Fixture,
            inv_ref: 1.0,
        });
        stats.fixtures += 1;
    }
    let blobs = &gt.blobs;
    for p in mesh.polys.iter() {
        if emitters.len() >= MAX_EMITTERS {
            break;
        }
        let v0 = &mesh.vertices[p.first as usize];
        let mode = (v0.info >> INFO_MODE_SHIFT) & 3;
        let kind = (p.key >> 24) & 0xff;
        // Glass copies duplicate their opaque middles.
        if mode == MODE_SKY || kind == 6 || p.count < 3 {
            continue;
        }
        let verts: Vec<Vec3> = (p.first..p.first + p.count).map(|k| Vec3::from(mesh.vertices[k as usize].pos)).collect();
        let light = if v0.light == crate::mesh::NO_LIGHT { NO_LIGHT } else { v0.light };
        let cell = p.cell;
        if mode == MODE_LIQUID {
            // Up-facing surface of lava or an emissive medium.
            if p.normal.y < 0.5 {
                continue;
            }
            let Some(med) = level.cells.get(cell as usize).and_then(|c| c.medium).and_then(|m| level.media.get(m as usize)) else { continue };
            let mat_em = med.material.and_then(|m| level.materials.get(m as usize)).map_or(0.0, |m| m.emissive[0].max(m.emissive[1]).max(m.emissive[2]));
            if med.kind != "lava" && mat_em <= 0.01 {
                continue;
            }
            let c = lights::norm_max(med.color);
            let rad = lights::mix3(c, [1.0, 0.45, 0.12], 0.3).map(|x| x * 1.2);
            for part in split(&verts) {
                emitters.push(AreaEmitter::polygon(part, Vec3::Y, rad, light, cell, EmitterKind::Liquid));
                stats.liquids += 1;
            }
            continue;
        }
        let layer = (v0.info & INFO_LAYER_MASK != NO_LAYER).then_some(v0.info & INFO_LAYER_MASK).filter(|&l| (l as usize) < gt.albedo.len());
        let Some(mat) = level.materials.get(v0.material as usize) else { continue };
        let em = mat.emissive;
        if em[0].max(em[1]).max(em[2]) > 0.25 {
            // Emissive surface: its polygon is the light.
            let tex = layer.map_or([1.0; 3], |l| albedo_img[l as usize]);
            let rad: [f32; 3] = std::array::from_fn(|k| em[k] * tex[k]);
            if lum(rad) > 0.02 {
                for part in split(&verts) {
                    emitters.push(AreaEmitter::polygon(part, p.normal, rad, light, cell, EmitterKind::Surface));
                    stats.surfaces += 1;
                }
                continue;
            }
        }
        // Glow-mask blobs: a small quad per texture repeat that lands on the polygon.
        let Some(l) = layer.filter(|&l| !blobs[l as usize].is_empty()) else { continue };
        let uvs: Vec<Vec2> = (p.first..p.first + p.count).map(|k| Vec2::from(mesh.vertices[k as usize].uv)).collect();
        // Affine uv -> world from the best-conditioned corner.
        let (du1, du2, dp1, dp2) = (uvs[1] - uvs[0], uvs[2] - uvs[0], verts[1] - verts[0], verts[2] - verts[0]);
        let det = du1.perp_dot(du2);
        if det.abs() < 1e-6 {
            continue;
        }
        // p = p0 + a * dpdu + b * dpdv with [du1; du2] [dpdu; dpdv] = [dp1; dp2].
        let dpdu = (dp1 * du2.y - dp2 * du1.y) / det;
        let dpdv = (dp2 * du1.x - dp1 * du2.x) / det;
        let to_world = |uv: Vec2| verts[0] + dpdu * (uv.x - uvs[0].x) + dpdv * (uv.y - uvs[0].y);
        let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        for q in &uvs {
            lo = lo.min(*q);
            hi = hi.max(*q);
        }
        if (hi - lo).x * (hi - lo).y > 4096.0 {
            continue;
        }
        let area_uv: f32 = (0..uvs.len()).map(|i| uvs[i].perp_dot(uvs[(i + 1) % uvs.len()])).sum();
        let sign = area_uv.signum();
        for b in &blobs[l as usize] {
            let mut found = Vec::new();
            for iv in lo.y.floor() as i32..=hi.y.ceil() as i32 {
                for iu in lo.x.floor() as i32..=hi.x.ceil() as i32 {
                    let q = Vec2::new(iu as f32 + b.uv.x, iv as f32 + b.uv.y);
                    if inside2(&uvs, sign, q, 0.0) {
                        found.push(q);
                    }
                }
            }
            let total = found.len();
            if total == 0 {
                continue;
            }
            let keep = total.min(MAX_GLOW_PER_POLY);
            let share = total as f32 / keep as f32;
            // Mean albedo under the mask (the blob colour is normalised).
            let l0 = lum(b.color).max(1e-3);
            let rad = b.color.map(|c| c * b.luma / l0 * GLOW_GAIN * share);
            let half = 0.5 * b.area.max(0.0004).sqrt();
            let (au, av) = (dpdu * half, dpdv * half);
            for k in 0..keep {
                let q = found[(k * total + total / 2) / keep];
                let c = to_world(q);
                let mut quad = vec![c - au - av, c + au - av, c + au + av, c - au + av];
                // Wind counter-clockwise seen from the front.
                if (quad[1] - quad[0]).cross(quad[2] - quad[0]).dot(p.normal) < 0.0 {
                    quad.reverse();
                }
                if emitters.len() < MAX_EMITTERS {
                    emitters.push(AreaEmitter::polygon(quad, p.normal, rad, light, cell, EmitterKind::Glow));
                    stats.glows += 1;
                }
            }
        }
    }
    emitters
}

impl GiScene {
    /// Geometry moved: per-triangle albedo and charts for the rebuilt `mesh`.
    pub fn set_mesh(&mut self, mesh: &LevelMesh, gt: &GiTex) {
        self.tri_albedo = tri_albedo(mesh, &self.atlas, gt);
    }

    /// `prim_tris`: mesh triangle of every acceleration-structure primitive (see
    /// `rt::RayScene::prim_tris`). `fixtures` are trusted and used as given.
    pub fn build(level: &Level, mesh: &LevelMesh, atlas: Atlas, gt: &GiTex, fixtures: &[Fixture]) -> GiScene {
        let t0 = std::time::Instant::now();
        let ncell = level.cells.len();
        let mut stats = GiStats { atlas: (atlas.width, atlas.height), texel: atlas.texel, charts: atlas.charts.len(), ..Default::default() };
        let texels = texels(mesh, &atlas);
        stats.texels = texels.len();
        let lref = |l: u32| level.lights.get(l as usize).map_or(1.0, |l| 1.0 / lights::light_ref(l).max(1e-3));

        let tri_albedo = tri_albedo(mesh, &atlas, gt);

        let mut emitters = extract_emitters(level, mesh, gt, fixtures, &mut stats);

        // ---- Sky and sun -----------------------------------------------------------------
        let sky_cell: Vec<bool> = level.cells.iter().map(|c| c.ceiling.mode == SurfaceMode::Sky).collect();
        let any_sky = level.cells.iter().any(|c| {
            c.ceiling.mode == SurfaceMode::Sky || c.floor.mode == SurfaceMode::Sky || c.edges.iter().flat_map(|e| [&e.wall, &e.upper, &e.lower]).flatten().any(|s| s.mode == SurfaceMode::Sky)
        });
        let sky_layer = gt.sky_layer;
        let sky_img = gt.sky.as_ref();
        let sky_mat_color = level
            .cells
            .iter()
            .flat_map(|c| [&c.ceiling, &c.floor])
            .find(|s| s.mode == SurfaceMode::Sky)
            .and_then(|s| level.materials.get(s.material as usize))
            .map_or([0.3, 0.4, 0.6], |m| m.color);
        // Mean sky radiance over the upper hemisphere (as the bounce rays see it, before gain).
        let sky_mean = match sky_img {
            Some(img) => {
                let lut = lights::lut();
                let rows = (img.height / 2).max(1);
                let mut c = 0f64;
                for y in 0..rows {
                    for x in 0..img.width {
                        let p = &img.rgba[((y * img.width + x) * 4) as usize..][..4];
                        c += (0.2126 * lut[p[0] as usize] + 0.7152 * lut[p[1] as usize] + 0.0722 * lut[p[2] as usize]) as f64;
                    }
                }
                (c / (rows * img.width) as f64) as f32
            }
            None => lum(sky_mat_color) * 0.6,
        }
        .max(0.01);
        let sky_tint = sky_img.map_or([0.72, 0.84, 1.0], lights::sky_ambient);
        let sun = any_sky.then(|| match sky_img {
            Some(img) => lights::find_sun(img),
            None => Sun { dir: Vec3::new(0.5528, 0.6691, 0.4966), color: lights::mix3(sky_tint, [1.0, 0.95, 0.85], 0.4), from_sky: false, found_elevation: f32::NAN },
        });

        // ---- Lists: emitters reach cells through portals, within range -------------------
        // Generous ranges for the fit (gain unknown yet); trimmed afterwards.
        for e in emitters.iter_mut() {
            let p = e.power().max(1e-6) * if e.kind == EmitterKind::Fixture { 1.0 } else { 6.0 };
            e.range = ((p / (std::f32::consts::PI * RANGE_EPS)).sqrt()).clamp(1.5, 40.0);
        }
        let pts_of: Vec<Vec<Vec2>> = level.cells.iter().map(|c| lights::cell_points(level, c)).collect();
        let u = UNITS as f32;
        // Emitters reach every cell in range whose rays see the emitter's overlap layer; what is
        // in the way is up to the shadow rays. (No portal walk: a list that changes from one cell
        // to the next would draw the cell boundary into the light.)
        let (layer, ray_mask) = crate::rt::overlap_layers(level);
        let bounds: Vec<(Vec3, Vec3)> = level
            .cells
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                for p in &pts_of[ci] {
                    lo = lo.min(Vec3::new(p.x / u, c.floor_h as f32 / u, -p.y / u));
                    hi = hi.max(Vec3::new(p.x / u, c.ceil_h as f32 / u, -p.y / u));
                }
                (lo, hi)
            })
            .collect();
        let reach = |e: &AreaEmitter| -> Vec<usize> {
            let start = e.cell as usize;
            if start >= ncell {
                return Vec::new();
            }
            let bit = 1u8 << layer[start];
            let candidates: Vec<usize> = (0..ncell).collect();
            candidates
                .into_iter()
                .filter(|&c| {
                    let (lo, hi) = bounds[c];
                    if c != start && (ray_mask[c] & bit == 0 || lo.x > hi.x) {
                        return false;
                    }
                    if c == start {
                        return true;
                    }
                    let near = e.center.clamp(lo, hi);
                    if (near - e.center).length() - e.radius >= e.range {
                        return false;
                    }
                    // Some corner of the cell in front of a one-sided emitter.
                    e.sphere != 0.0 || (0..8).any(|k| {
                        let q = Vec3::new(if k & 1 == 0 { lo.x } else { hi.x }, if k & 2 == 0 { lo.y } else { hi.y }, if k & 4 == 0 { lo.z } else { hi.z });
                        (q - e.center).dot(e.normal) > -0.02
                    })
                })
                .collect()
        };

        // Solve samples and targets.
        let samp: Vec<Vec<(Vec3, Vec3)>> = level.cells.iter().enumerate().map(|(ci, c)| if pts_of[ci].len() < 3 { Vec::new() } else { lights::samples(level, c, &pts_of[ci]) }).collect();
        let weights: Vec<Vec<f32>> = samp.iter().map(|s| lights::sample_weights(s)).collect();
        let cell_area: Vec<f32> = pts_of
            .iter()
            .map(|pts| {
                let n = pts.len();
                ((0..n).map(|k| pts[k].perp_dot(pts[(k + 1) % n])).sum::<f32>().abs() * 0.5 / (u * u)).max(0.01)
            })
            .collect();
        let lref_opt = |id: Option<u32>| id.and_then(|l| level.lights.get(l as usize)).map(lights::light_ref);
        let target: Vec<f32> = level
            .cells
            .iter()
            .map(|c| match (lref_opt(c.floor.light), lref_opt(c.ceiling.light)) {
                (Some(a), Some(b)) => 0.5 * (a + b),
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => 1.0,
            })
            .map(lift)
            .collect();
        for e in emitters.iter_mut() {
            e.inv_ref = lref(e.light);
        }

        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); ncell];
        let mut units: Vec<Vec<f32>> = vec![Vec::new(); ncell];
        let unit_at = |e: &AreaEmitter, c: usize| -> f32 { samp[c].iter().zip(&weights[c]).map(|((x, n), w)| w * unit_light(e, *x, *n)).sum::<f32>() * lum(e.radiance) };
        let add_lists = |lists: &mut Vec<Vec<u32>>, units: &mut Vec<Vec<f32>>, emitters: &Vec<AreaEmitter>, range: std::ops::Range<usize>| {
            for i in range {
                for c in reach(&emitters[i]) {
                    lists[c].push(i as u32);
                    units[c].push(unit_at(&emitters[i], c));
                }
            }
        };
        add_lists(&mut lists, &mut units, &emitters, 0..emitters.len());

        // ---- Fit: one gain for all guessed emitters, then a bounded per-emitter correction --
        let trusted = |e: &AreaEmitter| e.kind == EmitterKind::Fixture;
        let direct_of = |c: usize, emitters: &Vec<AreaEmitter>, lists: &Vec<Vec<u32>>, units: &Vec<Vec<f32>>, gain: f32| -> f32 {
            lists[c].iter().zip(&units[c]).map(|(&i, u)| u * if trusted(&emitters[i as usize]) { 1.0 } else { gain * emitters[i as usize].scale }).sum()
        };
        let lit_cells: Vec<usize> = (0..ncell).filter(|&c| !sky_cell[c] && !samp[c].is_empty()).collect();
        let mut logs: Vec<(f32, f32)> = Vec::new();
        for &c in &lit_cells {
            let tr = direct_of(c, &emitters, &lists, &units, 0.0);
            let guess = direct_of(c, &emitters, &lists, &units, 1.0) - tr;
            let want = DIRECT_SHARE * target[c] - tr;
            if guess > 1e-4 && want > 0.01 {
                logs.push(((want / guess).ln(), cell_area[c]));
            }
        }
        let gain = if logs.is_empty() {
            1.0
        } else {
            logs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let total: f32 = logs.iter().map(|l| l.1).sum();
            let mut acc = 0.0;
            let mut med = logs[0].0;
            for l in &logs {
                acc += l.1;
                med = l.0;
                if acc >= 0.5 * total {
                    break;
                }
            }
            med.exp().clamp(0.25, 24.0)
        };
        stats.gain = gain;
        for e in emitters.iter_mut().filter(|e| !trusted(e)) {
            e.scale = gain;
        }
        // Gentle correction toward the targets, per emitter, bounded.
        let base_scale: Vec<f32> = emitters.iter().map(|e| e.scale).collect();
        for _ in 0..16 {
            let mut num = vec![0f32; emitters.len()];
            let mut den = vec![0f32; emitters.len()];
            for &c in &lit_cells {
                let r = direct_of(c, &emitters, &lists, &units, 1.0);
                if r < 1e-4 {
                    continue;
                }
                let ratio = (DIRECT_SHARE * target[c].max(0.02) / r).clamp(0.25, 4.0).ln();
                for (&i, u) in lists[c].iter().zip(&units[c]) {
                    let w = u * emitters[i as usize].scale * cell_area[c].sqrt();
                    num[i as usize] += w * ratio;
                    den[i as usize] += w;
                }
            }
            for (i, e) in emitters.iter_mut().enumerate() {
                if den[i] > 1e-9 && !trusted(e) {
                    e.scale = (e.scale * (0.5 * num[i] / den[i]).exp()).clamp(0.6 * base_scale[i], 1.7 * base_scale[i]);
                }
            }
        }

        // ---- Final ranges and lists --------------------------------------------------------
        // Hard emitters: small (fixture balls, lamp blobs) and strong somewhere. Evaluated per
        // pixel, wherever they reach noticeably, so a hard emitter never switches to the soft
        // path at a cell boundary (only where its light is negligible).
        let hard_radius = std::env::var("SL_GI_HARD_RADIUS").ok().and_then(|v| v.parse().ok()).unwrap_or(HARD_RADIUS);
        let peak_at = |e: &AreaEmitter, c: usize| -> f32 { samp[c].iter().map(|(x, n)| unit_light(e, *x, *n)).fold(0.0, f32::max) * lum(e.radiance) * e.scale };
        let mut peak = vec![0f32; emitters.len()];
        let mut peaks: Vec<Vec<f32>> = vec![Vec::new(); ncell];
        for c in 0..ncell {
            peaks[c] = lists[c].iter().map(|&i| peak_at(&emitters[i as usize], c)).collect();
            for (&i, &p) in lists[c].iter().zip(&peaks[c]) {
                peak[i as usize] = peak[i as usize].max(p);
            }
        }
        let hard: Vec<bool> = emitters
            .iter()
            .enumerate()
            .map(|(i, e)| e.kind != EmitterKind::Liquid && (e.sphere > 0.0 || e.radius <= hard_radius) && peak[i] >= HARD_PEAK)
            .collect();
        stats.hard = hard.iter().filter(|&&h| h).count();
        let mut final_lists: Vec<Vec<u32>> = vec![Vec::new(); ncell];
        let mut npix = vec![0u32; ncell];
        for c in 0..ncell {
            let mut pix: Vec<(f32, u32)> = Vec::new();
            let mut order: Vec<(f32, u32)> = Vec::new();
            for ((&i, u), &p) in lists[c].iter().zip(&units[c]).zip(&peaks[c]) {
                if hard[i as usize] && p >= PIXEL_EPS {
                    pix.push((p, i));
                } else {
                    order.push((u * emitters[i as usize].scale, i));
                }
            }
            pix.sort_by(|a, b| b.0.total_cmp(&a.0));
            if pix.len() > PIXEL_MAX {
                // Too many: the weakest go soft (lightmap).
                for &(p, i) in &pix[PIXEL_MAX..] {
                    order.push((p, i));
                }
                pix.truncate(PIXEL_MAX);
            }
            order.sort_by(|a, b| b.0.total_cmp(&a.0));
            // Drop negligible entries (their light is below the range epsilon everywhere).
            order.retain(|(s, i)| *s > 0.25 * RANGE_EPS || emitters[*i as usize].cell == c as u32);
            if pix.len() + order.len() > MAX_LIST {
                stats.full_lists += 1;
                order.truncate(MAX_LIST - pix.len());
            }
            npix[c] = pix.len() as u32;
            final_lists[c] = pix.into_iter().chain(order).map(|(_, i)| i).collect();
        }

        // Error report: direct (unshadowed) plus the expected bounce share.
        let (mut err, mut n) = (0.0, 0);
        for &c in &lit_cells {
            let r = direct_of(c, &emitters, &lists, &units, 1.0) / DIRECT_SHARE;
            if target[c] > 0.05 && r > 1e-4 {
                err += (r / target[c]).ln().abs();
                n += 1;
            }
        }
        stats.mean_log_error = err / n.max(1) as f32;

        // Sky gain and sun strength from the sky cells' targets.
        let sky_cells: Vec<usize> = (0..ncell).filter(|&c| sky_cell[c] && !samp[c].is_empty()).collect();
        let t_sky = if sky_cells.is_empty() { 0.5 } else { sky_cells.iter().map(|&c| target[c]).sum::<f32>() / sky_cells.len() as f32 };
        let (sun_share, sky_share) = match &sun {
            Some(s) if s.from_sky => (0.55, 0.38),
            _ => (0.4, 0.5),
        };
        let sun_k = sun.as_ref().map_or(0.0, |s| sun_share * t_sky / s.dir.y.max(0.35));
        let sky_gain = sky_share * t_sky / sky_mean / 0.8;
        stats.millis = t0.elapsed().as_secs_f64() * 1000.0;
        let fit_cell = (0..ncell).map(|c| !samp[c].is_empty() && !sky_cell[c]).collect();
        // Authored light per cell (unlifted, for the exposure match) and its colour (max channel 1).
        let authored: Vec<f32> = level
            .cells
            .iter()
            .map(|c| match (lref_opt(c.floor.light), lref_opt(c.ceiling.light)) {
                (Some(a), Some(b)) => 0.5 * (a + b),
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => 1.0,
            })
            .collect();
        let light_color: Vec<[f32; 3]> = level
            .cells
            .iter()
            .map(|c| {
                c.floor.light.or(c.ceiling.light).and_then(|l| level.lights.get(l as usize)).map_or([1.0; 3], |l| {
                    let m = l.color[0].max(l.color[1]).max(l.color[2]);
                    if m > 1e-3 { l.color.map(|x| (x / m).max(0.0)) } else { [1.0; 3] }
                })
            })
            .collect();
        GiScene {
            npix,
            authored,
            light_color,
            fit_cell,
            atlas,
            texels,
            emitters,
            lists: final_lists,
            sky_cell,
            sun,
            sun_k,
            sky_gain,
            sky_color: sky_mat_color,
            sky_layer,
            any_sky,
            tri_albedo,
            target,
            stats,
        }
    }

    /// Debug dump for one cell (SL_GI_DEBUG=<cell>).
    pub fn debug_cell(&self, c: usize) {
        let Some(list) = self.lists.get(c) else { return };
        eprintln!("gi cell {c}: {} emitters in list", list.len());
        let mut ids = list.clone();
        ids.sort();
        eprintln!("  ids {ids:?} sky {}", self.sky_cell.get(c).copied().unwrap_or(false));
        for &i in list.iter().take(12) {
            let e = &self.emitters[i as usize];
            eprintln!("  #{i} {:?} cell {} centre {:.1},{:.1},{:.1} area {:.2} rad {:.2},{:.2},{:.2} scale {:.2} range {:.1}", e.kind, e.cell, e.center.x, e.center.y, e.center.z, e.area, e.radiance[0], e.radiance[1], e.radiance[2], e.scale, e.range);
        }
    }
}

/// GPU layouts (all vec4-sized words; see `gi.wgsl`).
impl GiScene {
    /// Geometry words: emitters (4 vec4 each), emitter vertices (1 each), primitives (2 each,
    /// in acceleration-structure order), charts (3 each). Returns the words and the offsets
    /// (in vec4s) of vertices, primitives and charts.
    pub fn geo_words(&self, prim_tris: &[u32], tri_normal: &dyn Fn(u32) -> Vec3) -> (Vec<[f32; 4]>, [u32; 3]) {
        let mut out: Vec<[f32; 4]> = Vec::new();
        let nverts: usize = self.emitters.iter().map(|e| e.verts.len()).sum();
        let vert_base = (self.emitters.len() * 4) as u32;
        let mut vk = vert_base;
        for e in &self.emitters {
            let kind = if e.sphere > 0.0 { 1u32 } else { 0 };
            let bits = kind | (e.verts.len() as u32) << 4 | vk << 8;
            vk += e.verts.len() as u32;
            let r = e.inv_ref;
            let s = e.scale;
            out.push([e.center.x, e.center.y, e.center.z, e.range]);
            out.push([e.normal.x, e.normal.y, e.normal.z, f32::from_bits(bits)]);
            // Guessed emitters light with a paler colour than they show (same luminance): a red
            // warning strip tints the room, it doesn't paint it red.
            let c = if e.kind == EmitterKind::Fixture { e.radiance } else { lights::mix3([lum(e.radiance); 3], e.radiance, LIGHT_SATURATION) };
            out.push([c[0] * s, c[1] * s, c[2] * s, f32::from_bits(e.light)]);
            out.push([r, e.area, e.radius.max(e.sphere), e.sphere]);
        }
        for e in &self.emitters {
            for v in &e.verts {
                out.push([v.x, v.y, v.z, 0.0]);
            }
        }
        debug_assert_eq!(out.len(), vert_base as usize + nverts);
        let prim_base = out.len() as u32;
        for &t in prim_tris {
            let (a, chart) = self.tri_albedo.get(t as usize).copied().unwrap_or(([0.0; 3], NO_CHART));
            let n = tri_normal(t);
            out.push([a[0], a[1], a[2], f32::from_bits(chart)]);
            out.push([n.x, n.y, n.z, 0.0]);
        }
        let chart_base = out.len() as u32;
        let h = self.atlas.texel;
        for c in &self.atlas.charts {
            let cx = c.off[0] as f32 - c.i0 as f32;
            let cy = c.off[1] as f32 - c.j0 as f32;
            out.push([c.u.x / h, c.u.y / h, c.u.z / h, cx]);
            out.push([c.v.x / h, c.v.y / h, c.v.z / h, cy]);
            out.push([c.off[0] as f32 + 0.5, c.off[1] as f32 + 0.5, (c.off[0] + c.w) as f32 - 0.5, (c.off[1] + c.h) as f32 - 0.5]);
        }
        if out.is_empty() {
            out.push([0.0; 4]);
        }
        (out, [vert_base, prim_base, chart_base])
    }

    /// Per cell four words (first list entry, count, shadow ray mask, sky cell | hard count << 8), then
    /// the list entries.
    pub fn list_words(&self, ray_masks: &[u8]) -> Vec<u32> {
        let n = self.lists.len();
        let mut out = Vec::with_capacity(n * 4 + self.lists.iter().map(|l| l.len()).sum::<usize>());
        let mut first = (n * 4) as u32;
        for (c, l) in self.lists.iter().enumerate() {
            out.extend_from_slice(&[first, l.len() as u32, ray_masks.get(c).copied().unwrap_or(0xff) as u32, self.sky_cell[c] as u32 | self.npix[c] << 8]);
            first += l.len() as u32;
        }
        for l in &self.lists {
            out.extend_from_slice(l);
        }
        if out.is_empty() {
            out.push(0);
        }
        out
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// The polygon formula: a huge emitter above fills the hemisphere (1), a small square far
    /// away follows the inverse square law, an emitter behind the horizon gives nothing.
    #[test]
    fn form_factor_matches_known_cases() {
        let sq = |h: f32, s: f32| vec![Vec3::new(-s, h, -s), Vec3::new(s, h, -s), Vec3::new(s, h, s), Vec3::new(-s, h, s)];
        let f = form_factor(Vec3::ZERO, Vec3::Y, &sq(1.0, 1e4));
        assert!((f - 1.0).abs() < 1e-3, "{f}");
        let f = form_factor(Vec3::ZERO, Vec3::Y, &sq(10.0, 0.05));
        let expect = 0.01 / (std::f32::consts::PI * 100.0);
        assert!((f / expect - 1.0).abs() < 0.02, "{f} vs {expect}");
        assert_eq!(form_factor(Vec3::ZERO, Vec3::Y, &sq(-1.0, 1.0)), 0.0);
        // Half above the horizon: half the full-hemisphere value of the whole plane above.
        let wall = vec![Vec3::new(1.0, -100.0, -100.0), Vec3::new(1.0, -100.0, 100.0), Vec3::new(1.0, 100.0, 100.0), Vec3::new(1.0, 100.0, -100.0)];
        let f = form_factor(Vec3::ZERO, Vec3::Y, &wall);
        assert!((f - 0.5).abs() < 0.02, "{f}");
    }

    /// Lightmap texels of coplanar neighbouring polygons share grid points (no seams at cell
    /// boundaries), every texel lies on its chart's plane, and the hangar's emissive strips
    /// become area emitters, with no invented ones.
    #[test]
    fn atlas_is_world_aligned_and_hangar_uses_its_own_lights() {
        let level = Level::from_json(include_str!("../../../levels/hangar.json")).unwrap();
        let mut mesh = LevelMesh::build(&level);
        let atlas = Atlas::build(&mesh).expect("hangar fits the atlas");
        atlas.assign(&mut mesh);
        for c in &atlas.charts {
            assert!(c.off[0] + c.w <= atlas.width && c.off[1] + c.h <= atlas.height);
        }
        let tex = LevelTextures::none(&level);
        let scene = GiScene::build(&level, &mesh, atlas.clone(), &GiTex::new(&level, &tex, &[]), &[]);
        let h = atlas.texel;
        for t in &scene.texels {
            let s = t.pos.dot(if t.normal.y.abs() > 0.5 { Vec3::X } else { Vec3::new(-t.normal.z, 0.0, t.normal.x) });
            // Interior texel centres sit on the global grid.
            if t.ju != Vec3::ZERO {
                let k = s / h - 0.5;
                assert!((k - k.round()).abs() < 1e-2, "texel off grid: {s}");
            }
            assert!((t.index as usize) < (atlas.width * atlas.height) as usize);
        }
        assert!(scene.stats.surfaces > 10, "{:?}", scene.stats);
        // No invented emitters: every emitter is one of the level's own.
        assert_eq!(scene.emitters.len(), scene.stats.surfaces + scene.stats.glows + scene.stats.liquids + scene.stats.fixtures, "{:?}", scene.stats);
        for (l, &np) in scene.lists.iter().zip(&scene.npix) {
            assert!(l.len() <= MAX_LIST && l.iter().all(|&i| (i as usize) < scene.emitters.len()));
            assert!(np as usize <= PIXEL_MAX.min(l.len()));
        }
        for v in &mesh.vertices {
            assert!(v.lm[0] < atlas.width as f32 && v.lm[1] < atlas.height as f32);
        }
    }
}
