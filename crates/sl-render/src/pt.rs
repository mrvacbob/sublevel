//! Path-traced lighting (`--lights traced`), CPU side: what the GPU passes in `pt_gpu.rs` /
//! `pt.wgsl` need to know about a level.
//!
//! - **Ray layers.** Rooms may overlap, so rays must follow portals, not positions. Cells are
//!   coloured so that cells sharing space never share a layer ([`ray_layers`]); every layer is its
//!   own instance (mask bit) in the acceleration structure. Where a portal joins two layers, an
//!   invisible portal quad sits in the structure: a ray that hits it continues in the layer behind
//!   it. A ray therefore only ever meets the room it is really in. Sky surfaces are in the
//!   structure too (a ray that hits one has escaped), so nothing outside a room can shadow it.
//! - **Lights.** The level's own (fixtures, emissive surfaces and liquids, glow-mask blobs; shared
//!   with `gi.rs`), sky surfaces as area lights for indoor cells, the sun, and invented lamps.
//! - **Lamps.** Bright rooms no light reaches get a few small strips along a wall
//!   ([`invent_lamps`]): sources one can point at, that throw shadows and leave the far end of the
//!   room dark. The authored brightness decides where and how strong; it is not matched.
//! - **Per-cell light lists.** A light is listed in every cell a straight line from it can reach
//!   through portals ([`Flood`], with doors taken as open) unless even its unshadowed light
//!   there is negligible.

use glam::{Vec2, Vec3};
use sl_map::{Level, SurfaceMode, UNITS};

use crate::gi::{self, AreaEmitter, Atlas, EmitterKind, Fixture, GiStats, GiTex, NO_CHART, NO_LIGHT, Texel, lum};
use crate::lights::{self, Sun};
use crate::mesh::{INFO_ALPHA_TEST, INFO_BLEND, INFO_LAYER_MASK, INFO_MODE_SHIFT, LevelMesh, MODE_LIQUID, MODE_SKY, NO_LAYER};
use crate::rt::{self, LayerGeometry};

/// Radiance-cache texel edge (world units; grows until the level fits [`CACHE_TEXELS`]).
pub const CACHE_TEXEL: f32 = 0.25;
pub const CACHE_TEXELS: usize = 1 << 20;
/// Most lights in one cell's list.
pub const MAX_LIST: usize = 256;
/// Most list entries of a level; past it every cell's list is cut to fit.
const MAX_ENTRIES: usize = 4 << 20;
/// Most invented lamps.
const MAX_LAMPS: usize = 2048;
/// Light ("lit" units: 1 is the authored full brightness) below which a light is not listed.
const LIST_EPS: f32 = 0.002;
/// Bit in a primitive's info word: a portal quad (its target layer in bits 28..31).
pub const PRIM_PORTAL: u32 = 1 << 31;

/// Cells at least this bright (authored, 0..1) may get a lamp; see [`invent_lamps`].
const LAMP_MIN: f32 = 0.12;
const LAMP_MAX: f32 = 0.45;
/// A cell counts as lit once light worth this share of its authored brightness reaches it.
const LAMP_ENOUGH: f32 = 0.30;
/// A cell with this much light has a lit place to look at; unlit stretches further than
/// [`LAMP_SPACING`] (world units, along portals) from one get a waymark lamp.
const LAMP_SEEN: f32 = 0.05;
/// Less direct light than this is none.
const UNLIT: f32 = 0.005;
const LAMP_SPACING: f32 = 5.0;
/// Lamp strength: light at the reference distance (about the room's height) per unit of authored
/// brightness.
const LAMP_GAIN: f32 = 1.35;
/// Lamps are never weaker than for this authored brightness (a lamp nobody notices is no lamp).
const LAMP_LEAST: f32 = 0.35;
/// Colour of invented lamps (times the authored light's colour): warm, against the cool sky.
const LAMP_COLOR: [f32; 3] = [1.0, 0.80, 0.55];
/// Strip half width, and the largest half length.
const LAMP_HALF_W: f32 = 0.07;
const LAMP_HALF_L: f32 = 0.9;

/// Least radius fixtures light with (world units).
const FIXTURE_BALL: f32 = 0.45;
/// One light on a surface levels off toward this (`LIGHT_CAP` in pt_common.wgsl).
const LIGHT_CAP: f32 = 5.0;

/// Sun light on a surface facing it, and mean sky light, per unit of the outdoor cells' authored
/// brightness (which is taken as at least [`SKY_MIN`]).
const SUN_LIGHT: f32 = 2.0;
const SKY_LIGHT: f32 = 0.42;
const SKY_MIN: f32 = 0.4;
/// Mean brightness (linear) of a panorama that counts as full day. Darker ones light the level less,
/// by the square root (eyes and film would open up too), down to [`SKY_DARKEST`] of a day.
const SKY_DAY: f32 = 0.10;
const SKY_DARKEST: f32 = 0.2;
const SUN_DARKEST: f32 = 0.25;
/// Radiance every sky has besides its picture: a star field averages to nothing, but still gives a
/// faint cool light. Also what tints near-black skies.
pub const STARLIGHT: [f32; 3] = [0.0011, 0.0015, 0.0024];

/// How far surfaces are moved toward the room in the acceleration structure (world units).
const NUDGE: f32 = 0.0003;

const U: f32 = UNITS as f32;

/// The lowest floor and highest ceiling a cell can have (moving platforms at either end).
pub fn envelope(level: &Level, c: usize) -> (i32, i32) {
    let cell = &level.cells[c];
    let (mut lo, mut hi) = (cell.floor_h, cell.ceil_h);
    if let Some(p) = &cell.platform {
        if let Some(f) = p.floor_to {
            lo = lo.min(f);
        }
        if let Some(c) = p.ceil_to {
            hi = hi.max(c);
        }
    }
    (lo, hi)
}

/// Ray layer (0..=7) of every cell: cells that share space get different layers. Grown through
/// portals so that connected cells share one where they can (fewer layer changes along a ray).
/// Also returns the number of overlapping pairs left in one layer (0 unless more than eight
/// cells share one spot).
pub fn ray_layers(level: &Level) -> (Vec<u8>, usize) {
    let n = level.cells.len();
    let over = rt::overlaps(level, &|c| envelope(level, c));
    let mut layer = vec![u8::MAX; n];
    let mut queue = std::collections::VecDeque::new();
    for start in 0..n {
        if layer[start] != u8::MAX {
            continue;
        }
        queue.push_back((start, 0u8));
        while let Some((c, want)) = queue.pop_front() {
            if layer[c] != u8::MAX {
                continue;
            }
            let used = over[c].iter().filter(|&&j| layer[j] < 8).fold(0u8, |m, &j| m | 1 << layer[j]);
            let l = if used & (1 << want) == 0 { want } else { (0..8).find(|&l| used & (1 << l) == 0).unwrap_or(7) };
            layer[c] = l;
            for nb in level.cells[c].edges.iter().filter_map(|e| e.neighbor) {
                if (nb as usize) < n && layer[nb as usize] == u8::MAX {
                    queue.push_back((nb as usize, l));
                }
            }
        }
    }
    let clashes = (0..n).map(|c| over[c].iter().filter(|&&j| j > c && layer[j] == layer[c]).count()).sum();
    (layer, clashes)
}

/// Portal opening `i` of cell `c` in map units: edge ends and height range, if it can ever be open.
fn opening(level: &Level, c: usize, i: usize, heights: &dyn Fn(usize) -> (i32, i32)) -> Option<(usize, Vec2, Vec2, f32, f32)> {
    let cell = &level.cells[c];
    let nb = cell.edges.get(i)?.neighbor? as usize;
    if nb >= level.cells.len() || cell.verts.len() < 3 || i >= cell.verts.len() {
        return None;
    }
    let (a, b) = (heights(c), heights(nb));
    let (lo, hi) = (a.0.max(b.0), a.1.min(b.1));
    let v = |k: usize| level.vertices.get(cell.verts[k % cell.verts.len()] as usize).map(|p| Vec2::new(p[0] as f32, p[1] as f32));
    (hi > lo).then_some((nb, v(i)?, v(i + 1)?, lo as f32, hi as f32))
}

fn w3(p: Vec2, h: f32) -> Vec3 {
    Vec3::new(p.x / U, h / U, -p.y / U)
}

/// Which cells a point sees through portals: exact wedge narrowing in plan, conservative slope
/// ranges in height. Doors count as open.
pub struct Flood<'a> {
    level: &'a Level,
    portals: Vec<Vec<(u32, Vec2, Vec2, f32, f32)>>,
}

/// Most portal steps of one flood (a safety net for pathological levels).
const FLOOD_STEPS: usize = 6000;

impl<'a> Flood<'a> {
    pub fn new(level: &'a Level) -> Flood<'a> {
        let env: Vec<(i32, i32)> = (0..level.cells.len()).map(|c| envelope(level, c)).collect();
        let portals = (0..level.cells.len())
            .map(|c| {
                (0..level.cells[c].edges.len())
                    .filter_map(|i| opening(level, c, i, &|c| env[c]).map(|(nb, a, b, lo, hi)| (nb as u32, a / U, b / U, lo / U, hi / U)))
                    .collect()
            })
            .collect();
        Flood { level, portals }
    }

    /// Mark in `seen` (and push to `out`) every cell reached from world point `p` in `cell`, only
    /// along directions on the front side of `facing` (zero: all directions).
    pub fn from_point(&self, p: Vec3, cell: usize, facing: Vec3, seen: &mut [bool], out: &mut Vec<u32>) {
        if cell >= self.level.cells.len() {
            return;
        }
        let o = Vec2::new(p.x, -p.z);
        let f2 = Vec2::new(facing.x, -facing.z);
        let slope0 = if facing.y < -0.9 { (f32::NEG_INFINITY, 0.0) } else if facing.y > 0.9 { (0.0, f32::INFINITY) } else { (f32::NEG_INFINITY, f32::INFINITY) };
        struct Step {
            cell: u32,
            from: u32,
            /// Right and left edge of the view wedge (`None`: everything).
            wedge: Option<(Vec2, Vec2)>,
            slope: (f32, f32),
        }
        let mut stack = vec![Step { cell: cell as u32, from: u32::MAX, wedge: None, slope: slope0 }];
        let mut steps = 0;
        const EPS: f32 = 1e-4;
        while let Some(s) = stack.pop() {
            steps += 1;
            if !seen[s.cell as usize] {
                seen[s.cell as usize] = true;
                out.push(s.cell);
            }
            if steps > FLOOD_STEPS {
                return;
            }
            for &(nb, a, b, lo, hi) in &self.portals[s.cell as usize] {
                if nb == s.from {
                    continue;
                }
                // Seen from inside, `a` is the right end and `b` the left end.
                let (mut ra, mut rb) = (a - o, b - o);
                if f2 != Vec2::ZERO && ra.dot(f2) <= EPS && rb.dot(f2) <= EPS {
                    continue;
                }
                let area = ra.perp_dot(rb);
                // The point lies in the portal's plane (it sits in the opening): everything goes.
                let edge = rb - ra;
                let closest = ra + edge * (-ra.dot(edge) / edge.length_squared().max(1e-12)).clamp(0.0, 1.0);
                let on_plane = closest.length() < 0.02;
                if area <= 1e-7 && !on_plane {
                    continue;
                }
                let mut wedge = s.wedge;
                if !on_plane {
                    if let Some((r, l)) = s.wedge {
                        if r.perp_dot(ra) < 0.0 {
                            ra = clip_to(ra, rb, r);
                        }
                        if rb.perp_dot(l) < 0.0 {
                            rb = clip_to(rb, ra, l);
                        }
                        if ra.perp_dot(rb) <= 1e-9 || r.perp_dot(rb) <= 0.0 || ra.perp_dot(l) <= 0.0 {
                            continue;
                        }
                    }
                    wedge = Some((ra, rb));
                }
                let e = rb - ra;
                let t = (-ra.dot(e) / e.length_squared().max(1e-12)).clamp(0.0, 1.0);
                let near = (ra + e * t).length().max(1e-3);
                let far = ra.length().max(rb.length()).max(1e-3);
                let (dl, dh) = (lo - p.y, hi - p.y);
                let sl = if on_plane { f32::NEG_INFINITY } else { dl / if dl > 0.0 { far } else { near } };
                let sh = if on_plane { f32::INFINITY } else { dh / if dh > 0.0 { near } else { far } };
                let slope = (s.slope.0.max(sl), s.slope.1.min(sh));
                if slope.0 > slope.1 + EPS {
                    continue;
                }
                stack.push(Step { cell: nb, from: s.cell, wedge, slope });
            }
        }
    }
}

/// Where the segment `p`..`q` (relative to the eye) crosses the ray along `d`.
fn clip_to(p: Vec2, q: Vec2, d: Vec2) -> Vec2 {
    let e = q - p;
    let den = e.perp_dot(d);
    if den.abs() < 1e-9 {
        return p;
    }
    p + e * (-p.perp_dot(d) / den).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Default)]
pub struct PtStats {
    pub lights: usize,
    pub fixtures: usize,
    pub emissive: usize,
    pub lamps: usize,
    pub sky: usize,
    pub entries: usize,
    pub longest_list: usize,
    pub cut_lists: usize,
    /// Indoor cells high enough to stand in that no light reaches directly, and how many of those
    /// the level's author lit (above [`LAMP_MIN`]).
    pub dark_cells: usize,
    pub dark_but_authored: usize,
    pub layers: u32,
    pub layer_clashes: usize,
    pub gain: f32,
    pub texels: usize,
    pub texel: f32,
    pub millis: f64,
}

pub struct PtScene {
    pub atlas: Atlas,
    pub texels: Vec<Texel>,
    pub lights: Vec<AreaEmitter>,
    pub lists: Vec<Vec<u32>>,
    pub layer: Vec<u8>,
    /// Per cell: bit 0 open to the sky (bounce rays gather it), bit 1 the sun may reach it.
    pub flags: Vec<u8>,
    /// Invented lamp on a surface of the cell (index into `lights`).
    pub lamp: Vec<Option<u32>>,
    pub sun: Option<Sun>,
    pub sun_light: f32,
    pub sky_gain: f32,
    pub sky_color: [f32; 3],
    /// Texture layer of the panorama.
    pub sky_layer: Option<u32>,
    pub any_sky: bool,
    pub stats: PtStats,
}

/// 1 / the light's reference intensity; negative for animated lights, whose swing the shader
/// softens (at full contrast a flickering lamp makes the whole room strobe).
fn inv_ref(level: &Level, light: u32) -> f32 {
    level.lights.get(light as usize).map_or(1.0, |l| if l.anim.is_some() { -1.0 } else { 1.0 } / lights::light_ref(l).max(1e-3))
}

/// Points of a light to flood from.
fn flood_points(e: &AreaEmitter) -> (Vec<Vec3>, Vec3) {
    if e.sphere > 0.0 {
        return (vec![e.center], Vec3::ZERO);
    }
    let mut v = vec![e.center + e.normal * 0.01];
    if e.radius > 0.15 {
        v.extend(e.verts.iter().map(|&q| e.center + (q - e.center) * 0.97 + e.normal * 0.01));
    }
    (v, e.normal)
}

/// Largest unshadowed light from `e` anywhere in the box `lo`..`hi`.
fn upper_bound(e: &AreaEmitter, lo: Vec3, hi: Vec3) -> f32 {
    let l = lum(e.radiance) * e.scale;
    if e.sphere > 0.0 {
        let d2 = (e.center.clamp(lo, hi) - e.center).length_squared().max(e.sphere * e.sphere);
        return l * e.sphere * e.sphere / d2;
    }
    let d = ((e.center.clamp(lo, hi) - e.center).length() - e.radius).max(0.0);
    l * (e.area / (std::f32::consts::PI * d * d).max(1e-6)).min(1.0)
}

/// Mean light at a cell's sample points, unshadowed.
fn mean_light(e: &AreaEmitter, samples: &[(Vec3, Vec3)], weights: &[f32]) -> f32 {
    let l = lum(e.radiance) * e.scale;
    samples
        .iter()
        .zip(weights)
        .map(|(&(x, n), w)| {
            let v = gi::unit_light(e, x, n) * l;
            w * v / (1.0 + v / LIGHT_CAP)
        })
        .sum()
}

/// Per-cell facts the light setup keeps asking for.
struct Cells {
    samples: Vec<Vec<(Vec3, Vec3)>>,
    weights: Vec<Vec<f32>>,
    lo: Vec<Vec3>,
    hi: Vec<Vec3>,
    area: Vec<f32>,
    /// Authored brightness (of floor and ceiling, mostly the brighter one).
    authored: Vec<f32>,
}

fn cells(level: &Level) -> Cells {
    let lref = |id: Option<u32>| id.and_then(|l| level.lights.get(l as usize)).map(lights::light_ref);
    let mut out = Cells { samples: vec![], weights: vec![], lo: vec![], hi: vec![], area: vec![], authored: vec![] };
    for (ci, c) in level.cells.iter().enumerate() {
        let pts = lights::cell_points(level, c);
        let s = if pts.len() < 3 { Vec::new() } else { lights::samples(level, c, &pts) };
        out.weights.push(lights::sample_weights(&s));
        out.samples.push(s);
        let (f, h) = envelope(level, ci);
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &p in &pts {
            lo = lo.min(w3(p, f as f32));
            hi = hi.max(w3(p, h as f32));
        }
        if lo.x > hi.x {
            (lo, hi) = (Vec3::ZERO, Vec3::ZERO);
        }
        out.lo.push(lo);
        out.hi.push(hi.max(lo));
        let n = pts.len();
        out.area.push(((0..n).map(|k| pts[k].perp_dot(pts[(k + 1) % n])).sum::<f32>().abs() * 0.5 / (U * U)).max(0.01));
        out.authored.push(
            match (lref(c.floor.light), lref(c.ceiling.light)) {
                (Some(a), Some(b)) => 0.65 * a.max(b) + 0.35 * a.min(b),
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => 1.0,
            }
            .clamp(0.0, 2.0),
        );
    }
    out
}

/// Cells each light reaches, with its mean light there; lights spread over threads.
fn reach(flood: &Flood, cells: &Cells, lights: &[AreaEmitter]) -> Vec<Vec<(u32, f32)>> {
    let n = cells.area.len();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(12);
    let chunk = lights.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let jobs: Vec<_> = lights
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    let mut seen = vec![false; n];
                    let mut hit = Vec::new();
                    part.iter()
                        .map(|e| {
                            hit.clear();
                            let (pts, facing) = flood_points(e);
                            for p in pts {
                                flood.from_point(p, e.cell as usize, facing, &mut seen, &mut hit);
                            }
                            for &c in &hit {
                                seen[c as usize] = false;
                            }
                            hit.iter()
                                .filter(|&&c| upper_bound(e, cells.lo[c as usize], cells.hi[c as usize]) >= LIST_EPS)
                                .map(|&c| (c, mean_light(e, &cells.samples[c as usize], &cells.weights[c as usize])))
                                .collect()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap_or_default()).collect()
    })
}

/// Lamp strip for cell `c`: a rectangle and its normal, or `None` if there is no good place.
/// Low rooms get a strip on the ceiling close to the longest wall, tall ones a strip on that wall.
fn lamp_strip(level: &Level, c: usize) -> Option<([Vec3; 4], Vec3, Option<u32>)> {
    let cell = &level.cells[c];
    let pts = lights::cell_points(level, cell);
    let n = pts.len();
    let h = (cell.ceil_h - cell.floor_h) as f32 / U;
    if n < 3 || h < 0.5 || cell.platform.is_some() {
        return None;
    }
    // Longest solid stretch of wall: (edge, wall bottom, wall top).
    let mut best: Option<(f32, usize, f32, f32, bool)> = None;
    for i in 0..n {
        let len = (pts[(i + 1) % n] - pts[i]).length() / U;
        let nb = cell.edges.get(i).and_then(|e| e.neighbor).and_then(|nb| level.cells.get(nb as usize));
        let moving = nb.is_some_and(|nb| nb.platform.is_some());
        let (lo, solid) = match nb {
            None => (cell.floor_h as f32, true),
            Some(nb) if !moving && nb.ceil_h < cell.ceil_h => (nb.ceil_h.max(cell.floor_h) as f32, false),
            Some(_) => continue,
        };
        let surf = cell.edges.get(i).and_then(|e| if solid { e.wall.as_ref() } else { e.upper.as_ref().or(e.wall.as_ref()) });
        if surf.is_some_and(|s| s.mode == SurfaceMode::Sky) {
            continue;
        }
        let score = len.min(3.0) * if solid { 1.0 } else { 0.6 };
        if best.is_none_or(|b| score > b.0) {
            best = Some((score, i, lo, cell.ceil_h as f32, solid));
        }
    }
    let on_wall = best.filter(|&(_, _, lo, hi, solid)| h > 3.0 && solid && hi - lo > 1.5 * U);
    if let Some((_, i, lo, hi, _)) = on_wall {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let d = (b - a).normalize_or_zero();
        let len = (b - a).length() / U;
        let half = (0.3 * len).min(LAMP_HALF_L);
        if half >= 0.12 {
            let nm = Vec2::new(-d.y, d.x);
            let mid = (a + b) * 0.5 + nm * 0.01 * U;
            let y = (lo + (2.3 * U).min(0.6 * (hi - lo))).min(hi - 0.3 * U);
            // Counter-clockwise from inside the room (`b` is on the left).
            let (l, r) = (mid + d * half * U, mid - d * half * U);
            let w = LAMP_HALF_W * U;
            let light = cell.edges[i].wall.as_ref().and_then(|s| s.light);
            return Some(([w3(l, y - w), w3(r, y - w), w3(r, y + w), w3(l, y + w)], Vec3::new(nm.x, 0.0, -nm.y), light));
        }
    }
    if cell.ceiling.mode == SurfaceMode::Sky {
        return None;
    }
    // On the ceiling, parallel to the wall (or, with no wall, to the longest edge through the
    // middle), as long as fits.
    let (i, wall) = match best {
        Some((_, i, ..)) => (i, true),
        None => ((0..n).max_by(|&i, &j| (pts[(i + 1) % n] - pts[i]).length().total_cmp(&(pts[(j + 1) % n] - pts[j]).length()))?, false),
    };
    let (a, b) = (pts[i], pts[(i + 1) % n]);
    let d = (b - a).normalize_or_zero();
    let nm = Vec2::new(-d.y, d.x);
    let depth = pts.iter().map(|p| (*p - a).dot(nm)).fold(0.0, f32::max);
    let off = if wall { (0.3 * U).min(0.3 * depth) } else { 0.5 * depth };
    let len = (b - a).length();
    let w = (LAMP_HALF_W * U).min(0.12 * depth);
    for k in [0.32f32, 0.22, 0.14] {
        let half = (k * len).min(LAMP_HALF_L * U);
        if half < 0.1 * U || w < 0.02 * U {
            break;
        }
        let mid = (a + b) * 0.5 + nm * off;
        let q = [mid - d * half - nm * w, mid + d * half - nm * w, mid + d * half + nm * w, mid - d * half + nm * w];
        if q.iter().all(|&p| lights::inside_convex(&pts, p)) {
            let y = cell.ceil_h as f32 - 0.004 * U;
            // Counter-clockwise seen from below: map order reversed.
            return Some(([w3(q[3], y), w3(q[2], y), w3(q[1], y), w3(q[0], y)], -Vec3::Y, cell.ceiling.light));
        }
    }
    None
}

/// Invent lamps for bright rooms the level's own lights leave dark. `got[c]` is the light cell
/// `c` receives so far and is updated. The brightest, least lit, biggest cells go first; each
/// lamp's light then counts for every cell it reaches, so one lamp usually settles a room. Cells
/// darker than the level's typical brightness get nothing of their own.
fn invent_lamps(level: &Level, flood: &Flood, cells: &Cells, outdoor: &[bool], got: &mut [f32]) -> Vec<AreaEmitter> {
    let n = level.cells.len();
    let mut by: Vec<(f32, f32)> = (0..n).filter(|&c| !outdoor[c]).map(|c| (cells.authored[c], cells.area[c])).collect();
    by.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f32 = by.iter().map(|b| b.1).sum();
    let mut acc = 0.0;
    let mut typical = 0.0;
    for b in &by {
        acc += b.1;
        typical = b.0;
        if acc >= 0.5 * total {
            break;
        }
    }
    let bright = (0.8 * typical).clamp(LAMP_MIN, LAMP_MAX);
    let need = |c: usize, got: &[f32]| -> f32 {
        let t = cells.authored[c];
        if outdoor[c] || t < bright || got[c] >= LAMP_ENOUGH * t { 0.0 } else { t * (1.0 - got[c] / (LAMP_ENOUGH * t)) }
    };
    let mut lamps = Vec::new();
    let mut tried = vec![false; n];
    let strips: Vec<_> = (0..n).map(|c| if outdoor[c] { None } else { lamp_strip(level, c) }).collect();
    let place = |c: usize, least: f32, got: &mut [f32], lamps: &mut Vec<AreaEmitter>| {
        let Some((quad, normal, light)) = strips[c] else { return };
        let h = (level.cells[c].ceil_h - level.cells[c].floor_h) as f32 / U;
        let d = h.clamp(1.4, 3.0);
        let area = (quad[1] - quad[0]).length() * (quad[3] - quad[0]).length();
        let k = cells.authored[c].max(least) * LAMP_GAIN * std::f32::consts::PI * d * d / area.max(1e-3);
        let light = light.filter(|&l| (l as usize) < level.lights.len());
        let tint = light.map_or([1.0; 3], |l| lights::norm_max(level.lights[l as usize].color.map(|x| if x.is_finite() { x.max(0.0) } else { 1.0 })));
        let mut col: [f32; 3] = std::array::from_fn(|i| LAMP_COLOR[i] * tint[i].max(0.05));
        let y = lum(col).max(1e-3);
        col = col.map(|x| x / y * k.min(400.0));
        let e = AreaEmitter::polygon(quad.to_vec(), normal, col, light.unwrap_or(NO_LIGHT), c as u32, EmitterKind::Lamp);
        for (j, m) in reach(flood, cells, std::slice::from_ref(&e)).remove(0) {
            got[j as usize] += m;
        }
        got[c] = got[c].max(LAMP_ENOUGH * cells.authored[c]).max(LAMP_SEEN);
        lamps.push(e);
    };
    let length = |c: usize| strips[c].as_ref().map_or(0.0, |s| (s.0[1] - s.0[0]).length().max(0.2));
    while lamps.len() < MAX_LAMPS {
        let score = |c: usize| need(c, got) * cells.area[c].min(12.0).sqrt() * length(c);
        let Some(c) = (0..n).filter(|&c| !tried[c] && strips[c].is_some() && need(c, got) > 0.0).max_by(|&a, &b| score(a).total_cmp(&score(b))) else { break };
        tried[c] = true;
        place(c, LAMP_LEAST, got, &mut lamps);
    }
    // Waymarks: long unlit stretches get a lamp every so often, in their brightest cell, so that
    // there is always a lit place in sight or around the corner, and darkness in between.
    let centre: Vec<Vec3> = (0..n).map(|c| (cells.lo[c] + cells.hi[c]) * 0.5).collect();
    while lamps.len() < MAX_LAMPS {
        let mut dist = vec![f32::MAX; n];
        let mut heap: std::collections::BinaryHeap<(std::cmp::Reverse<u32>, usize)> = Default::default();
        let mm = |d: f32| std::cmp::Reverse((d * 1000.0).min(4e9) as u32);
        for c in 0..n {
            if outdoor[c] || got[c] >= LAMP_SEEN {
                dist[c] = 0.0;
                heap.push((mm(0.0), c));
            }
        }
        while let Some((std::cmp::Reverse(d), c)) = heap.pop() {
            if d as f32 / 1000.0 > dist[c] + 0.01 {
                continue;
            }
            for nb in level.cells[c].edges.iter().filter_map(|e| e.neighbor).map(|x| x as usize).filter(|&x| x < n) {
                let nd = dist[c] + (centre[nb] - centre[c]).length();
                if nd + 0.002 < dist[nb] {
                    dist[nb] = nd;
                    heap.push((mm(nd), nb));
                }
            }
        }
        let score = |c: usize| (cells.authored[c] + 0.03) * cells.area[c].min(8.0).sqrt() * length(c);
        let Some(c) = (0..n)
            .filter(|&c| !tried[c] && strips[c].is_some() && dist[c] > LAMP_SPACING && cells.authored[c] > 0.02)
            .max_by(|&a, &b| score(a).total_cmp(&score(b)))
        else {
            break;
        };
        tried[c] = true;
        place(c, LAMP_LEAST, got, &mut lamps);
    }
    // Rooms the author lit, if dimly for this level, that still get nothing: a lamp there, or in
    // the nearest cell with a place for one (lifts, thin slivers and low cells have none). As dim
    // as the room was meant to be.
    let mut left: Vec<usize> = (0..n).filter(|&c| !outdoor[c] && cells.authored[c] >= LAMP_MIN && stands(level, c)).collect();
    left.sort_by(|&a, &b| (cells.authored[b] * cells.area[b]).total_cmp(&(cells.authored[a] * cells.area[a])));
    for c in left {
        if lamps.len() >= MAX_LAMPS {
            break;
        }
        if got[c] >= UNLIT {
            continue;
        }
        let mut near = vec![c];
        let mut k = 0;
        while k < near.len() && near.len() < 24 {
            for nb in level.cells[near[k]].edges.iter().filter_map(|e| e.neighbor).map(|x| x as usize) {
                if nb < n && !near.contains(&nb) {
                    near.push(nb);
                }
            }
            k += 1;
        }
        // Up to three tries: a neighbour's lamp may not see around the corner.
        for host in near.into_iter().filter(|&h| !tried[h] && strips[h].is_some()).take(3).collect::<Vec<_>>() {
            tried[host] = true;
            place(host, LAMP_MIN, got, &mut lamps);
            if got[c] >= UNLIT || lamps.len() >= MAX_LAMPS {
                break;
            }
        }
    }
    lamps
}

/// Whether the player fits under the ceiling.
fn stands(level: &Level, c: usize) -> bool {
    (level.cells[c].ceil_h - level.cells[c].floor_h) as f32 > 0.75 * U
}

impl PtScene {
    pub fn build(level: &Level, mesh: &LevelMesh, gt: &GiTex, fixtures: &[Fixture]) -> Option<PtScene> {
        let t0 = std::time::Instant::now();
        let n = level.cells.len();
        let mut stats = PtStats::default();
        let atlas = Atlas::build_with(mesh, CACHE_TEXEL, CACHE_TEXELS).filter(|a| a.width <= 4095 && a.height <= 4095)?;
        let texels = gi::texels(mesh, &atlas);
        (stats.texels, stats.texel) = (texels.len(), atlas.texel);
        let (layer, clashes) = ray_layers(level);
        stats.layer_clashes = clashes;
        let flood = Flood::new(level);
        let cl = cells(level);

        // Sky and sun.
        let outdoor: Vec<bool> = level.cells.iter().map(|c| c.ceiling.mode == SurfaceMode::Sky).collect();
        let (mut wsum, mut asum) = (0.0, 0.0);
        for c in (0..n).filter(|&c| outdoor[c]) {
            wsum += cl.authored[c] * cl.area[c];
            asum += cl.area[c];
        }
        let outside = if asum > 0.0 { wsum / asum } else { 0.5 }.max(SKY_MIN);
        let is_sky = |p: &crate::mesh::Poly| (mesh.vertices[p.first as usize].info >> INFO_MODE_SHIFT) & 3 == MODE_SKY;
        let any_sky = mesh.polys.iter().any(is_sky);
        let sky_color = mesh.polys.iter().find(|p| is_sky(p)).map_or([0.3, 0.4, 0.6], |p| mesh.vertices[p.first as usize].color);
        let sky_img = gt.sky.as_ref();
        let sky_mean = match sky_img {
            Some(img) => {
                let lut = lights::lut();
                let mut c = [0f64; 3];
                let rows = (img.height / 2).max(1);
                for p in img.rgba.chunks_exact(4).take((rows * img.width) as usize) {
                    for k in 0..3 {
                        c[k] += lut[p[k] as usize] as f64;
                    }
                }
                c.map(|x| (x / (rows * img.width).max(1) as f64) as f32)
            }
            None => sky_color.map(|x| x * 0.6),
        };
        let day = (lum(sky_mean) / SKY_DAY).sqrt();
        let sky_all: [f32; 3] = std::array::from_fn(|k| sky_mean[k] + STARLIGHT[k]);
        let sky_gain = SKY_LIGHT * outside * day.clamp(SKY_DARKEST, 1.3) / lum(sky_all);
        let sun_light = SUN_LIGHT * outside * day.clamp(SUN_DARKEST, 1.0);
        let sun = any_sky.then(|| match sky_img {
            Some(img) => lights::find_sun(img),
            None => Sun { dir: Vec3::new(0.5528, 0.6691, 0.4966), color: [1.0, 0.86, 0.66], from_sky: false, found_elevation: f32::NAN },
        });

        // The level's own lights, with one gain bringing the rooms they reach to about the
        // authored brightness.
        let mut gs = GiStats::default();
        let mut own = gi::extract_emitters(level, mesh, gt, fixtures, &mut gs);
        for e in own.iter_mut() {
            // Lamps hang close to walls: a bigger ball (same light further off) keeps the wall
            // behind from burning out.
            if e.sphere > 0.0 && e.sphere < FIXTURE_BALL {
                let k = (e.sphere / FIXTURE_BALL).powi(2);
                e.radiance = e.radiance.map(|x| x * k);
                (e.sphere, e.radius) = (FIXTURE_BALL, FIXTURE_BALL);
            }
            // No range window: lists are cut by visibility and strength instead.
            e.range = 1e6;
            e.inv_ref = inv_ref(level, e.light);
        }
        let mut reached = reach(&flood, &cl, &own);
        let mut got = vec![[0f32; 2]; n];
        for (e, r) in own.iter().zip(&reached) {
            for &(c, m) in r {
                got[c as usize][(e.kind != EmitterKind::Fixture) as usize] += m;
            }
        }
        let mut logs: Vec<(f32, f32)> = (0..n)
            .filter(|&c| !outdoor[c] && cl.authored[c] > 0.05 && got[c][1] > 2e-3)
            .map(|c| (((cl.authored[c] - got[c][0]).max(0.05) / got[c][1]).ln(), cl.area[c]))
            .collect();
        logs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half = 0.5 * logs.iter().map(|l| l.1).sum::<f32>();
        let mut acc = 0.0;
        let gain = logs
            .iter()
            .find(|l| {
                acc += l.1;
                acc >= half
            })
            .map_or(1.0, |l| l.0.exp().clamp(0.5, 16.0));
        stats.gain = gain;
        for e in own.iter_mut().filter(|e| e.kind != EmitterKind::Fixture) {
            e.scale = gain;
        }
        // Again with the final strengths: a stronger light is listed in more cells.
        if gain > 1.0 {
            reached = reach(&flood, &cl, &own);
        }

        // Sky surfaces as area lights, for cells without a sky of their own.
        let mut lights_all = own;
        let sky_from = lights_all.len();
        for p in mesh.polys.iter().filter(|p| is_sky(p) && p.count >= 3 && p.normal.y < 0.5) {
            let verts: Vec<Vec3> = (p.first..p.first + p.count).map(|k| Vec3::from(mesh.vertices[k as usize].pos)).collect();
            for part in gi::split(&verts) {
                let mut e = AreaEmitter::polygon(part, p.normal, sky_all.map(|x| x * sky_gain), NO_LIGHT, p.cell, EmitterKind::Sky);
                e.range = 1e6;
                if e.area > 1e-4 {
                    lights_all.push(e);
                }
            }
        }
        reached.extend(reach(&flood, &cl, &lights_all[sky_from..]));
        stats.sky = lights_all.len() - sky_from;
        let mut flags: Vec<u8> = outdoor.iter().map(|&o| if o { 3 } else { 0 }).collect();
        for r in &reached[sky_from..] {
            for &(c, _) in r {
                flags[c as usize] |= 2;
            }
        }

        // Invented lamps.
        let mut total: Vec<f32> = vec![0.0; n];
        for r in &reached {
            for &(c, m) in r {
                total[c as usize] += m;
            }
        }
        let lamps = if std::env::var_os("SL_PT_NO_LAMPS").is_some() { Vec::new() } else { invent_lamps(level, &flood, &cl, &outdoor, &mut total) };
        let mut lamp = vec![None; n];
        for mut e in lamps {
            e.range = 1e6;
            e.inv_ref = inv_ref(level, e.light);
            lamp[e.cell as usize] = Some(lights_all.len() as u32);
            reached.extend(reach(&flood, &cl, std::slice::from_ref(&e)));
            lights_all.push(e);
            stats.lamps += 1;
        }

        // Per-cell lists, strongest first.
        let mut lists: Vec<Vec<(f32, u32)>> = vec![Vec::new(); n];
        for (i, r) in reached.iter().enumerate() {
            let sky = lights_all[i].kind == EmitterKind::Sky;
            for &(c, m) in r {
                if !(sky && outdoor[c as usize]) {
                    lists[c as usize].push((m, i as u32));
                }
            }
        }
        if let Ok(v) = std::env::var("SL_PT_DEBUG") {
            for c in v.split(',').filter_map(|c| c.parse::<usize>().ok()).filter(|&c| c < n) {
                let k = &level.cells[c];
                eprintln!(
                    "cell {c}: authored {:.2}, area {:.1}, height {:.2}, light {:.3}, lamp {:?}, strongest {:?}",
                    cl.authored[c],
                    cl.area[c],
                    (k.ceil_h - k.floor_h) as f32 / U,
                    lists[c].iter().map(|l| l.0).sum::<f32>(),
                    lamp[c],
                    {
                        let mut l = lists[c].clone();
                        l.sort_by(|a, b| b.0.total_cmp(&a.0));
                        l.iter().take(3).map(|&(m, i)| (m, lights_all[i as usize].kind, lights_all[i as usize].cell)).collect::<Vec<_>>()
                    }
                );
            }
        }
        for c in (0..n).filter(|&c| !outdoor[c] && stands(level, c)) {
            if lists[c].iter().map(|l| l.0).sum::<f32>() < UNLIT {
                stats.dark_cells += 1;
                stats.dark_but_authored += (cl.authored[c] >= LAMP_MIN) as usize;
            }
        }
        let entries: usize = lists.iter().map(|l| l.len()).sum();
        let cap = if entries > MAX_ENTRIES { (MAX_ENTRIES / n.max(1)).clamp(8, MAX_LIST) } else { MAX_LIST };
        let lists: Vec<Vec<u32>> = lists
            .into_iter()
            .map(|mut l| {
                l.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                stats.longest_list = stats.longest_list.max(l.len());
                if l.len() > cap {
                    stats.cut_lists += 1;
                    l.truncate(cap);
                }
                l.into_iter().map(|(_, i)| i).collect()
            })
            .collect();
        // Debug: SL_PT_BRUTE lists every light in every cell (sky ones only indoors), to check that
        // the lists above miss nothing.
        let lists = if std::env::var_os("SL_PT_BRUTE").is_some() && lights_all.len() * n < MAX_ENTRIES {
            (0..n).map(|c| (0..lights_all.len() as u32).filter(|&i| !(outdoor[c] && lights_all[i as usize].kind == EmitterKind::Sky)).collect()).collect()
        } else {
            lists
        };
        stats.entries = lists.iter().map(|l| l.len()).sum();
        stats.fixtures = gs.fixtures;
        stats.emissive = gs.surfaces + gs.glows + gs.liquids;
        stats.lights = lights_all.len();
        stats.layers = (0..8u8).filter(|l| layer.contains(l)).count() as u32;
        stats.millis = t0.elapsed().as_secs_f64() * 1000.0;
        Some(PtScene { atlas, texels, lights: lights_all, lists, layer, flags, lamp, sun, sun_light, sky_gain, sky_color, sky_layer: gt.sky_layer, any_sky, stats })
    }

    /// Acceleration-structure geometry per layer: opaque and sky triangles of `mesh`, and portal
    /// quads where a portal leads into another layer. The third list holds, for every triangle,
    /// its mesh triangle, or [`PRIM_PORTAL`] with the target layer in bits 28..31 and the
    /// portal's normal (index into the returned list) below.
    pub fn ray_geometry(&self, level: &Level, mesh: &LevelMesh) -> (Vec<(u8, LayerGeometry)>, Vec<Vec3>) {
        let mut normals = Vec::new();
        let mut out: Vec<(u8, LayerGeometry)> = (0..8).map(|l| (l, Default::default())).collect();
        for (ci, c) in mesh.cells.iter().enumerate() {
            let Some(&l) = self.layer.get(ci) else { continue };
            let (pos, idx, tris) = &mut out[l as usize].1;
            for (k, tri) in mesh.indices[c.indices.start as usize..c.indices.end as usize].chunks_exact(3).enumerate() {
                let v = &mesh.vertices[tri[0] as usize];
                if v.info & (INFO_ALPHA_TEST | INFO_BLEND) != 0 || (v.info >> INFO_MODE_SHIFT) & 3 == MODE_LIQUID {
                    continue;
                }
                // Every surface sits a hair in front of itself: walls of two rooms back to back would
                // otherwise tie, and a ray could take the far room's.
                for &i in tri {
                    let v = &mesh.vertices[i as usize];
                    idx.push(pos.len() as u32);
                    pos.push((Vec3::from(v.pos) + Vec3::from(v.normal) * NUDGE).to_array());
                }
                tris.push(c.indices.start / 3 + k as u32);
            }
            let Some(cell) = level.cells.get(ci) else { continue };
            for i in 0..cell.edges.len() {
                let heights = |c: usize| (level.cells[c].floor_h, level.cells[c].ceil_h);
                let Some((nb, a, b, lo, hi)) = opening(level, ci, i, &heights) else { continue };
                let to = self.layer[nb];
                if to == l {
                    continue;
                }
                let base = pos.len() as u32;
                // Same winding as `LevelMesh::wall`: facing into this cell.
                let d = (b - a).normalize_or_zero();
                let nm = Vec3::new(-d.y, 0.0, -d.x);
                let n = nm * NUDGE;
                pos.extend([w3(b, lo), w3(a, lo), w3(a, hi), w3(b, hi)].map(|p| (p + n).to_array()));
                idx.extend([0, 1, 2, 0, 2, 3].map(|k| base + k));
                tris.extend([PRIM_PORTAL | (to as u32) << 28 | normals.len() as u32 & 0x0fff_ffff; 2]);
                normals.push(nm);
            }
        }
        out.retain(|(_, g)| !g.1.is_empty());
        (out, normals)
    }

    /// Geometry words for the GPU: lights (4 vec4 each), light vertices, primitives (5 each, in
    /// acceleration-structure order), charts (3 each). Returns the words and the bases (in vec4)
    /// of primitives and charts. Layouts are described in `pt_common.wgsl`.
    pub fn geo_words(&self, mesh: &LevelMesh, gt: &GiTex, prim_tris: &[u32], portal_normals: &[Vec3]) -> (Vec<[f32; 4]>, [u32; 2]) {
        let bits = f32::from_bits;
        let mut out: Vec<[f32; 4]> = Vec::new();
        let mut vk = (self.lights.len() * 4) as u32;
        for e in &self.lights {
            let kind = match (e.sphere > 0.0, e.kind) {
                (true, _) => 1u32,
                (_, EmitterKind::Sky) => 2,
                _ => 0,
            };
            // Fixtures light like a ball of `sphere`, but shadow like a small bulb: crisp edges.
            let shadow_r = (e.sphere * 0.35).min(0.09);
            // Guessed lamp colours light paler than they look (a red strip tints the room, it does
            // not paint it red).
            let c = match e.kind {
                EmitterKind::Glow | EmitterKind::Surface => lights::mix3([lum(e.radiance); 3], e.radiance, 0.55),
                _ => e.radiance,
            };
            out.push([e.center.x, e.center.y, e.center.z, shadow_r]);
            out.push([e.normal.x, e.normal.y, e.normal.z, bits(kind | (e.verts.len() as u32) << 4 | vk << 8)]);
            out.push([c[0] * e.scale, c[1] * e.scale, c[2] * e.scale, bits(e.light)]);
            out.push([e.inv_ref, e.area, e.radius, e.sphere]);
            vk += e.verts.len() as u32;
        }
        for v in self.lights.iter().flat_map(|e| &e.verts) {
            out.push([v.x, v.y, v.z, 0.0]);
        }
        let mut poly_of = vec![u32::MAX; mesh.indices.len() / 3];
        for (i, p) in mesh.polys.iter().enumerate() {
            let t0 = (p.first_index / 3) as usize;
            for t in t0..(t0 + p.count.saturating_sub(2) as usize).min(poly_of.len()) {
                poly_of[t] = i as u32;
            }
        }
        let prim_base = out.len() as u32;
        for &t in prim_tris {
            if t & PRIM_PORTAL != 0 {
                let n = portal_normals.get((t & 0x0fff_ffff) as usize).copied().unwrap_or(Vec3::ZERO);
                out.extend([[0.0, 0.0, 0.0, bits(NO_CHART)], [n.x, n.y, n.z, 0.0], [0.0; 4], [0.0; 4], [0.0, 0.0, 0.0, bits(t)]]);
                continue;
            }
            let Some(p) = poly_of.get(t as usize).and_then(|&i| mesh.polys.get(i as usize)) else {
                out.extend([[0.0, 0.0, 0.0, bits(NO_CHART)], [0.0; 4], [0.0; 4], [0.0; 4], [0.0, 0.0, 0.0, bits(NO_LAYER)]]);
                continue;
            };
            let v = &mesh.vertices[p.first as usize];
            let layer = v.info & INFO_LAYER_MASK;
            let albedo = if layer != NO_LAYER { gt.albedo.get(layer as usize).copied().unwrap_or(v.color) } else { v.color };
            let chart = self.atlas.chart_of(p.key, p.normal).unwrap_or(NO_CHART);
            let tu = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            let tv = p.normal.cross(tu) * v.tangent[3];
            let q = Vec3::from(v.pos);
            out.push([albedo[0], albedo[1], albedo[2], bits(chart)]);
            out.push([p.normal.x, p.normal.y, p.normal.z, bits(p.cell)]);
            out.push([tu.x, tu.y, tu.z, v.uv[0] - tu.dot(q)]);
            out.push([tv.x, tv.y, tv.z, v.uv[1] - tv.dot(q)]);
            out.push([v.emissive[0], v.emissive[1], v.emissive[2], bits(v.info & 0x0fff_ffff)]);
        }
        let chart_base = out.len() as u32;
        let h = self.atlas.texel;
        for c in &self.atlas.charts {
            out.push([c.u.x / h, c.u.y / h, c.u.z / h, c.off[0] as f32 - c.i0 as f32]);
            out.push([c.v.x / h, c.v.y / h, c.v.z / h, c.off[1] as f32 - c.j0 as f32]);
            out.push([c.off[0] as f32 + 0.5, c.off[1] as f32 + 0.5, (c.off[0] + c.w) as f32 - 0.5, (c.off[1] + c.h) as f32 - 0.5]);
        }
        if out.is_empty() {
            out.push([0.0; 4]);
        }
        (out, [prim_base, chart_base])
    }

    /// Per cell four words (first list entry, count, layer | flags << 8, lamp light or `u32::MAX`),
    /// then the list entries.
    pub fn cell_words(&self) -> Vec<u32> {
        let n = self.lists.len();
        let mut out = Vec::with_capacity(n * 4 + self.stats.entries);
        let mut first = (n * 4) as u32;
        for (c, l) in self.lists.iter().enumerate() {
            out.extend([first, l.len() as u32, self.layer[c] as u32 | (self.flags[c] as u32) << 8, self.lamp[c].unwrap_or(u32::MAX)]);
            first += l.len() as u32;
        }
        for l in &self.lists {
            out.extend_from_slice(l);
        }
        if out.is_empty() {
            out.extend([0; 4]);
        }
        out
    }

    /// Lights on floors and ceilings ride along when those move from heights `old` to `new`.
    pub fn move_lights(&mut self, old: &[(i32, i32)], new: &[(i32, i32)]) {
        for e in self.lights.iter_mut().filter(|e| e.sphere == 0.0 && e.normal.y.abs() > 0.5) {
            let (Some(a), Some(b)) = (old.get(e.cell as usize), new.get(e.cell as usize)) else { continue };
            let dy = if e.normal.y > 0.0 { b.0 - a.0 } else { b.1 - a.1 };
            if dy == 0 || e.kind == EmitterKind::Liquid {
                continue;
            }
            let d = Vec3::Y * (dy as f32 / U);
            e.center += d;
            e.verts.iter_mut().for_each(|v| *v += d);
        }
    }

    /// First cache texel of every cell (texels are in chart order, charts in cell order for the
    /// opaque mesh), plus the total: cell `c` owns `out[c]..out[c + 1]`.
    pub fn cell_texels(&self) -> Vec<u32> {
        let n = self.lists.len();
        let mut count = vec![0u32; n + 1];
        for t in &self.texels {
            count[(t.cell as usize).min(n)] += 1;
        }
        let mut out = Vec::with_capacity(n + 1);
        let mut first = 0;
        for c in count.iter().take(n) {
            out.push(first);
            first += c;
        }
        out.push(first);
        out
    }

    /// Sort texels by cell (glass copies come after all opaque polygons in the mesh).
    pub fn sort_texels(&mut self) {
        self.texels.sort_by_key(|t| (t.cell, t.index));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two rooms share the same space in overlap.json (cells 12-14 and 15-17): their geometry must
    /// be in different ray layers, and light starting in one must never reach the other except
    /// around through the corridor.
    #[test]
    fn overlapping_rooms_stay_apart() {
        let json = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../levels/overlap.json")).expect("level");
        let level = Level::from_json(&json).expect("parses");
        let (layer, clashes) = ray_layers(&level);
        assert_eq!(clashes, 0);
        for a in 12..15 {
            for b in 15..18 {
                assert_ne!(layer[a], layer[b], "cells {a} and {b} overlap");
            }
        }
        let flood = Flood::new(&level);
        for (from, others) in [(13usize, 15..18u32), (16, 12..15)] {
            let c = &level.cells[from];
            let pts = lights::cell_points(&level, c);
            let mid = pts.iter().copied().sum::<Vec2>() / pts.len() as f32;
            let p = w3(mid, c.floor_h as f32 + 2000.0);
            let mut seen = vec![false; level.cells.len()];
            let mut out = Vec::new();
            flood.from_point(p, from, Vec3::ZERO, &mut seen, &mut out);
            assert!(out.len() > 1, "light leaves cell {from}");
            assert!(!out.iter().any(|c| others.contains(c)), "light from cell {from} reaches {out:?}");
        }
    }
}
