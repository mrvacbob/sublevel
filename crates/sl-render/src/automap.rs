//! Map mode: a top-down drawing of the known cells, over the finished frame.
//!
//! Geometry is built once from the level; its lines are redone when a lift comes to rest at a
//! new height. Per frame only a uniform block changes,
//! and when exploration or the player's cell changes, one state byte per cell.
//!
//! **Layers** (where cells share floor area): flood out from the player's cell through passable
//! portals in order of walking distance, height changes counting extra. Each known cell claims
//! its floor area; a cell whose area a nearer one already holds is on another layer and the flood
//! does not go on through it. Cells the flood did not reach that way are then added where the
//! area is still free. Other-layer cells get no floor, only thin dim walls, shifted a few
//! pixels (violet, up and right, if higher than the player; teal, down and left, if lower).
//!
//! **Tidying** (drawing only): no line between cells whose floors are within [`SAME_FLOOR`] and
//! hold the same medium; slivers and tiny cells get no step lines and cannot push a larger cell
//! off the player's layer. Low steps that are not part of a flight of stairs (rough ground,
//! kerbs) are drawn much fainter than stairs and real ledges.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use bytemuck::{Pod, Zeroable};
use sl_map::{Cell, CellId, Level, SurfaceMode, UNITS};
use wgpu::util::DeviceExt;

/// Input flags per cell (as `sl_sim::explore`).
const SEEN: u8 = 1;
const VISITED: u8 = 2;
/// Added by [`layer_states`].
pub const CURRENT: u8 = 4;
pub const ABOVE: u8 = 8;
/// Two bits on other layers' cells: height from the player in steps of 4 world units, 0 to 3.
const AWAY_SHIFT: u32 = 4;

/// Cells whose floor areas overlap by less than this (map units) only touch.
const TOUCH: f64 = 8.0;
/// Floor height differences up to this (map units) are not drawn.
pub const SAME_FLOOR: i32 = 96;
/// A cell is tiny below this area (square world units) or mean width (world units).
const TINY_AREA: f64 = 0.2;
const TINY_WIDTH: f64 = 0.16;
/// Walking-distance cost of a height change, per unit of height.
const CLIMB_COST: f64 = 3.0;
/// The same for getting on or off a platform.
const LIFT_COST: f64 = 4.0 * UNITS as f64;
/// How much nearer (walking distance) a cell must be to take floor area from one shown before.
const STICKY: u64 = 8 * UNITS as u64;
/// Most overlap partners remembered per cell (degenerate levels stack everything).
const MAX_OVERLAPS: usize = 256;
const STATE_WIDTH: u32 = 1024;
const NONE: u32 = u32::MAX;

const WALL: u32 = 0;
const STEP: u32 = 1;
const OPEN: u32 = 2;
const BLOCKS: u32 = 3;
const DOOR: u32 = 4;
const SWITCH: u32 = 5;
const FIXTURE: u32 = 6;
const TELEPORT: u32 = 7;
const PASSABLE: u32 = 0x100;
/// A step low enough to take in stride: drawn fainter, so stairs and rough ground stay quiet.
const LOW: u32 = 0x200;
const LOW_STEP: i64 = UNITS as i64 * 3 / 8;
/// A low step that is not a stair.
const QUIET: u32 = 0x400;
/// Deepest stair tread (map units).
const TREAD: f64 = UNITS as f64 * 1.25;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FillVertex {
    pos: [f32; 2],
    cell: u32,
    tint: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Line {
    a: [f32; 2],
    b: [f32; 2],
    cell: u32,
    neighbor: u32,
    kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    screen: [f32; 2],
    screen_centre: [f32; 2],
    centre: [f32; 2],
    rot: [f32; 2],
    player: [f32; 2],
    heading: [f32; 2],
    scale: f32,
    ui: f32,
    radius: f32,
    full: f32,
    encode: f32,
    pad: [f32; 3],
}

/// What to show this frame.
#[derive(Debug, Clone, Copy)]
pub struct MapView<'a> {
    /// One byte per cell: 1 seen, 2 visited.
    pub known: &'a [u8],
    /// Changes whenever `known` does.
    pub version: u64,
    /// The player's cell.
    pub cell: CellId,
    /// Player position, map units.
    pub pos: [f64; 2],
    pub yaw: f32,
    /// Full-screen map (else the overlay around the player).
    pub full: bool,
    /// Rotate so the player faces up (else north, +Y, is up).
    pub heading_up: bool,
    /// 1 is the default framing.
    pub zoom: f32,
}

/// Per-cell facts for layering, fixed for a level.
pub struct Plan {
    /// Cells whose floor areas overlap this one.
    pub overlaps: Vec<Vec<CellId>>,
    /// Slivers and specks.
    pub tiny: Vec<bool>,
    /// (neighbour, walking cost, passable).
    ways: Vec<Vec<(u32, u32, bool)>>,
}

fn polygon(level: &Level, verts: &[u32]) -> Vec<[f64; 2]> {
    verts.iter().filter_map(|&v| level.vertices.get(v as usize)).map(|p| [p[0] as f64, p[1] as f64]).collect()
}

fn bounds(points: impl Iterator<Item = [f64; 2]>) -> [f64; 4] {
    points.fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, p| {
        [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])]
    })
}

fn centroid(p: &[[f64; 2]]) -> [f64; 2] {
    let n = p.len().max(1) as f64;
    p.iter().fold([0.0, 0.0], |s, v| [s[0] + v[0] / n, s[1] + v[1] / n])
}

fn is_tiny(p: &[[f64; 2]]) -> bool {
    if p.len() < 3 {
        return true;
    }
    let u = UNITS as f64;
    let (mut twice, mut around) = (0.0, 0.0);
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        // Relative to the first vertex, so far-off coordinates keep their precision.
        twice += (a[0] - p[0][0]) * (b[1] - p[0][1]) - (b[0] - p[0][0]) * (a[1] - p[0][1]);
        around += (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    let area = twice.abs() * 0.5;
    area < TINY_AREA * u * u || 2.0 * area / around.max(1.0) < TINY_WIDTH * u * 0.5
}

/// Whether an edge of `a` separates the two convex polygons.
fn separated(a: &[[f64; 2]], b: &[[f64; 2]]) -> bool {
    (0..a.len()).any(|i| {
        let (p, q) = (a[i], a[(i + 1) % a.len()]);
        let n = [q[1] - p[1], p[0] - q[0]];
        let len = n[0].hypot(n[1]);
        if len < 1e-9 {
            return false;
        }
        let range = |poly: &[[f64; 2]]| {
            poly.iter().map(|v| (v[0] * n[0] + v[1] * n[1]) / len).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), d| (lo.min(d), hi.max(d)))
        };
        let (a, b) = (range(a), range(b));
        a.1.min(b.1) - a.0.max(b.0) <= TOUCH
    })
}

fn overlaps(polys: &[Vec<[f64; 2]>]) -> Vec<Vec<CellId>> {
    let boxes: Vec<[f64; 4]> = polys.iter().map(|p| bounds(p.iter().copied())).collect();
    let mut order: Vec<usize> = (0..polys.len()).filter(|&i| polys[i].len() >= 3).collect();
    order.sort_by(|&a, &b| boxes[a][0].total_cmp(&boxes[b][0]));
    let mut out = vec![Vec::new(); polys.len()];
    for (k, &i) in order.iter().enumerate() {
        for &j in &order[k + 1..] {
            let (a, b) = (boxes[i], boxes[j]);
            if b[0] >= a[2] - TOUCH {
                break;
            }
            if b[1] >= a[3] - TOUCH || a[1] >= b[3] - TOUCH || separated(&polys[i], &polys[j]) || separated(&polys[j], &polys[i]) {
                continue;
            }
            if out[i].len() < MAX_OVERLAPS {
                out[i].push(j as CellId);
            }
            if out[j].len() < MAX_OVERLAPS {
                out[j].push(i as CellId);
            }
        }
    }
    out
}

/// Standing room through a portal, or a platform that may make some.
fn room(c: &Cell, n: &Cell) -> bool {
    let (lo, hi) = c.opening(n);
    let sky = c.ceiling.mode == SurfaceMode::Sky && n.ceiling.mode == SurfaceMode::Sky;
    c.platform.is_some() || n.platform.is_some() || sky || hi as i64 - lo as i64 > UNITS as i64 / 2
}

impl Plan {
    pub fn new(level: &Level) -> Plan {
        let polys: Vec<Vec<[f64; 2]>> = level.cells.iter().map(|c| polygon(level, &c.verts)).collect();
        let centres: Vec<[f64; 2]> = polys.iter().map(|p| centroid(p)).collect();
        let ways = level
            .cells
            .iter()
            .enumerate()
            .map(|(i, c)| {
                c.edges
                    .iter()
                    .filter_map(|e| {
                        let id = e.neighbor? as usize;
                        let n = level.cells.get(id)?;
                        let d = (centres[i][0] - centres[id][0]).hypot(centres[i][1] - centres[id][1]);
                        // A lift's rest height says little about where the player rides it.
                        let lift = c.platform.is_some() || n.platform.is_some();
                        let climb = if lift { LIFT_COST } else { CLIMB_COST * (c.floor_h as f64 - n.floor_h as f64).abs() };
                        let cost = d + climb;
                        Some((id as u32, cost.min(u32::MAX as f64) as u32, !e.blocks && room(c, n)))
                    })
                    .collect()
            })
            .collect();
        Plan { overlaps: overlaps(&polys), tiny: polys.iter().map(|p| is_tiny(p)).collect(), ways }
    }
}

/// `known` with [`CURRENT`] set on the known cells of the player's layer and [`ABOVE`] on the
/// other layers' cells that are higher than the player's.
pub fn layer_states(level: &Level, plan: &Plan, known: &[u8], start: CellId) -> Vec<u8> {
    layers_after(level, plan, known, start, &[])
}

/// The layers as shown over time: cells already on the player's layer give way only to ones
/// nearer by a [`STICKY`] margin, so pacing over a threshold does not swap storeys to and fro.
#[derive(Debug, Clone, Default)]
pub struct LayerMemo(Vec<u8>);

impl LayerMemo {
    pub fn update(&mut self, level: &Level, plan: &Plan, known: &[u8], start: CellId) -> &[u8] {
        self.0 = layers_after(level, plan, known, start, &self.0);
        &self.0
    }
}

fn layers_after(level: &Level, plan: &Plan, known: &[u8], start: CellId, before: &[u8]) -> Vec<u8> {
    let was_current = |c: usize| before.get(c).is_some_and(|s| s & CURRENT != 0);
    let n = level.cells.len();
    let mut state: Vec<u8> = (0..n).map(|i| known.get(i).copied().unwrap_or(0) & (SEEN | VISITED)).collect();
    let base = level.cells.get(start as usize).map_or(0, |c| c.floor_h);
    let mut done = vec![false; n];
    // Least first: (0 = reached on foot, 1 = otherwise), distance, cell, whether the distance
    // already includes the margin.
    let mut queue = BinaryHeap::new();
    if (start as usize) < n {
        queue.push(Reverse((0u8, 0u64, start, false)));
    }
    let mut next_root = 0;
    loop {
        let Some(Reverse((stage, dist, c, late))) = queue.pop() else {
            // Parts not connected to the player by portals (teleporter destinations).
            while next_root < n && done[next_root] {
                next_root += 1;
            }
            if next_root == n {
                break;
            }
            queue.push(Reverse((1, 0, next_root as u32, false)));
            continue;
        };
        let c = c as usize;
        if done[c] {
            continue;
        }
        // Never makes the player's own cell wait.
        if !late && dist > 0 && state[c] != 0 && !was_current(c) && plan.overlaps[c].iter().any(|&p| was_current(p as usize) && !done[p as usize]) {
            queue.push(Reverse((stage, dist + STICKY, c as u32, true)));
            continue;
        }
        done[c] = true;
        let mut rejected = false;
        if state[c] != 0 {
            let claimed = plan.overlaps[c].iter().any(|&p| {
                state[p as usize] & CURRENT != 0 && (plan.tiny[c] || !plan.tiny[p as usize])
            });
            if !claimed {
                state[c] |= CURRENT;
            } else {
                rejected = true;
                let rise = level.cells[c].floor_h as i64 - base as i64;
                if rise > 0 {
                    state[c] |= ABOVE;
                }
                state[c] |= ((rise.unsigned_abs() / (4 * UNITS as u64)).min(3) as u8) << AWAY_SHIFT;
            }
        }
        for &(nb, cost, passable) in &plan.ways[c] {
            if !done[nb as usize] {
                let on_foot = stage == 0 && passable && !rejected;
                queue.push(Reverse((!on_foot as u8, dist + cost as u64, nb, late)));
            }
        }
    }
    state
}

/// Whether a cell is one tread of a flight of stairs: a low step up and a low step down on
/// opposite, parallel edges not far apart. Rough ground rarely lines up like that.
fn is_tread(level: &Level, c: &Cell, poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    let steps: Vec<(i64, [f64; 2], [f64; 2])> = c
        .edges
        .iter()
        .enumerate()
        .take(n)
        .filter_map(|(i, e)| {
            let rise = level.cells.get(e.neighbor? as usize)?.floor_h as i64 - c.floor_h as i64;
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            let step = rise.abs() > SAME_FLOOR as i64 && rise.abs() <= LOW_STEP && len > 1.0;
            step.then(|| (rise, a, [(b[0] - a[0]) / len, (b[1] - a[1]) / len]))
        })
        .collect();
    steps.iter().filter(|s| s.0 > 0).any(|(_, a, d)| {
        steps.iter().filter(|s| s.0 < 0).any(|(_, b, e)| {
            let apart = (b[0] - a[0]) * d[1] - (b[1] - a[1]) * d[0];
            d[0] * e[0] + d[1] * e[1] < -0.98 && apart.abs() < TREAD
        })
    })
}

/// Static geometry: floor triangles and edge/marker instances, relative to `origin`.
fn geometry(level: &Level, plan: &Plan, origin: [f64; 2]) -> (Vec<FillVertex>, Vec<Line>) {
    let u = UNITS as f64;
    let rel = |p: [f64; 2]| [((p[0] - origin[0]) / u) as f32, ((p[1] - origin[1]) / u) as f32];
    let (mut fills, mut lines) = (Vec::new(), Vec::new());
    let medium = |c: &Cell| c.medium.and_then(|m| level.media.get(m as usize)).filter(|m| m.height > c.floor_h);
    // No space at all and nothing that could open it: a solid block, drawn only as the walls
    // around it.
    let solid = |c: &Cell| c.platform.is_none() && c.ceiling.mode != SurfaceMode::Sky && c.ceil_h as i64 - c.floor_h as i64 <= 32;
    let treads: Vec<bool> = level
        .cells
        .iter()
        .map(|c| {
            let poly = polygon(level, &c.verts);
            poly.len() >= 3 && poly.len() == c.verts.len() && is_tread(level, c, &poly)
        })
        .collect();
    for (ci, c) in level.cells.iter().enumerate() {
        let poly = polygon(level, &c.verts);
        let n = poly.len();
        if n < 3 || n != c.verts.len() || solid(c) {
            continue;
        }
        let cell = ci as u32;
        let tint = match (medium(c), &c.platform) {
            (Some(m), _) => {
                // Stretch to a full-brightness hue: authored medium colours can be very dark.
                let top = m.color.iter().copied().fold(0.01f32, f32::max);
                let [r, g, b] = m.color.map(|v| (v / top).clamp(0.0, 1.0));
                [r, g, b, 1.0]
            }
            (None, Some(p)) if !p.is_door => [0.0, 0.0, 0.0, 0.5],
            _ => [0.0; 4],
        };
        for i in 1..n - 1 {
            fills.extend([poly[0], poly[i], poly[i + 1]].map(|p| FillVertex { pos: rel(p), cell, tint }));
        }
        let centre = centroid(&poly);
        let marker = |p: [f64; 2], kind: u32| Line { a: rel(p), b: rel(p), cell, neighbor: NONE, kind };
        if c.teleport.is_some() {
            lines.push(marker(centre, TELEPORT));
        }
        for (i, e) in c.edges.iter().enumerate().take(n) {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            let nb = e.neighbor.and_then(|id| level.cells.get(id as usize).map(|nc| (id, nc)));
            let (neighbor, kind) = match nb {
                None => (NONE, WALL),
                Some((_, nc)) if solid(nc) => (NONE, WALL),
                Some((id, nc)) => {
                    let back = nc.edges.iter().any(|x| x.neighbor == Some(cell) && x.blocks);
                    let door = |c: &Cell| c.platform.as_ref().is_some_and(|p| p.is_door);
                    let same = (c.floor_h as i64 - nc.floor_h as i64).abs() <= SAME_FLOOR as i64
                        && medium(c).map(|m| &m.kind) == medium(nc).map(|m| &m.kind);
                    let (lo, hi) = c.opening(nc);
                    let open = hi > lo || c.platform.is_some() || nc.platform.is_some();
                    let passable = if room(c, nc) { PASSABLE } else { 0 };
                    let kind = if e.blocks || back {
                        BLOCKS
                    } else if door(c) || door(nc) {
                        DOOR
                    } else if same {
                        OPEN | passable
                    } else if !open {
                        WALL
                    } else if plan.tiny[ci] || plan.tiny[id as usize] {
                        OPEN | passable
                    } else {
                        let low = if (c.floor_h as i64 - nc.floor_h as i64).abs() <= LOW_STEP {
                            if treads[ci] || treads[id as usize] { LOW } else { LOW | QUIET }
                        } else {
                            0
                        };
                        STEP | passable | low
                    };
                    (id, kind)
                }
            };
            lines.push(Line { a: rel(a), b: rel(b), cell, neighbor, kind });
            if e.switch.is_some() {
                // Just inside the wall, so it reads as belonging to this room.
                let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                let d = [centre[0] - mid[0], centre[1] - mid[1]];
                let t = (0.2 * u / d[0].hypot(d[1]).max(1.0)).min(0.5);
                lines.push(marker([mid[0] + d[0] * t, mid[1] + d[1] * t], SWITCH));
            }
        }
    }
    for f in &level.fixtures {
        if (f.cell as usize) < level.cells.len() {
            let p = [f.pos[0] as f64, f.pos[1] as f64];
            lines.push(Line { a: rel(p), b: rel(p), cell: f.cell, neighbor: NONE, kind: FIXTURE });
        }
    }
    // Draw order: what matters goes on top.
    lines.sort_by_key(|l| match l.kind & 0xff {
        OPEN => 0,
        STEP => 1,
        FIXTURE => 2,
        WALL => 3,
        BLOCKS => 4,
        DOOR => 5,
        _ => 6,
    });
    (fills, lines)
}

fn floors(level: &Level, cells: &[CellId]) -> Vec<i32> {
    cells.iter().map(|&c| level.cells[c as usize].floor_h).collect()
}

pub struct Automap {
    back: wgpu::RenderPipeline,
    fill: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    player: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
    state_tex: wgpu::Texture,
    fill_buf: wgpu::Buffer,
    fill_count: u32,
    line_buf: wgpu::Buffer,
    line_count: u32,
    encode: bool,
    origin: [f64; 2],
    boxes: Vec<[f64; 4]>,
    plan: Plan,
    /// Lift cells, their floors when the lines were made, and their floors last frame.
    lifts: Vec<CellId>,
    lifts_drawn: Vec<i32>,
    lifts_last: Vec<i32>,
    states: Vec<u8>,
    layers: LayerMemo,
    /// (version, player cell) the states were computed for.
    key: Option<(u64, CellId)>,
}

impl Automap {
    /// `format` is that of the views passed to [`Automap::draw`].
    pub fn new(device: &wgpu::Device, level: &Level, format: wgpu::TextureFormat) -> Automap {
        let boxes: Vec<[f64; 4]> = level.cells.iter().map(|c| bounds(polygon(level, &c.verts).into_iter())).collect();
        let all = bounds(level.vertices.iter().map(|p| [p[0] as f64, p[1] as f64]));
        let origin = if all[0] <= all[2] { [(all[0] + all[2]) * 0.5, (all[1] + all[3]) * 0.5] } else { [0.0; 2] };
        let plan = Plan::new(level);
        let (fills, lines) = geometry(level, &plan, origin);
        let lifts: Vec<CellId> =
            (0..level.cells.len()).filter(|&i| level.cells[i].platform.as_ref().is_some_and(|p| !p.is_door)).map(|i| i as CellId).collect();
        let lifts_drawn = floors(level, &lifts);
        let buffer = |label, data: &[u8]| {
            // wgpu rejects empty buffers.
            let data = if data.is_empty() { &[0u8; 64][..] } else { data };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST })
        };
        let fill_buf = buffer("map floors", bytemuck::cast_slice(&fills));
        let line_buf = buffer("map lines", bytemuck::cast_slice(&lines));
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("map uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rows = (level.cells.len() as u32).div_ceil(STATE_WIDTH).clamp(1, device.limits().max_texture_dimension_2d);
        let state_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("map cell states"),
            size: wgpu::Extent3d { width: STATE_WIDTH, height: rows, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("map"),
            entries: &[
                super::uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("map"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&state_tex.create_view(&Default::default())) },
            ],
        });
        let module = device.create_shader_module(wgpu::include_wgsl!("automap.wgsl"));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("map"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = |vs: &str, fs: &str, buffers: &[Option<wgpu::VertexBufferLayout>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let fill_attrs = wgpu::vertex_attr_array![0 => Float32x2, 1 => Uint32, 2 => Float32x4];
        let line_attrs = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Uint32, 3 => Uint32, 4 => Uint32];
        Automap {
            back: pipeline("vs_back", "fs_back", &[]),
            fill: pipeline(
                "vs_fill",
                "fs_fill",
                &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<FillVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &fill_attrs,
                })],
            ),
            line: pipeline(
                "vs_line",
                "fs_line",
                &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Line>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &line_attrs,
                })],
            ),
            player: pipeline("vs_player", "fs_player", &[]),
            bind,
            uniforms,
            state_tex,
            fill_buf,
            fill_count: fills.len() as u32,
            line_buf,
            line_count: lines.len() as u32,
            encode: !matches!(format, wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba16Float),
            origin,
            plan,
            boxes,
            lifts,
            lifts_last: lifts_drawn.clone(),
            lifts_drawn,
            states: Vec::new(),
            layers: LayerMemo::default(),
            key: None,
        }
    }

    fn uniforms_for(&self, view: &MapView, (w, h): (u32, u32)) -> Uniforms {
        let u = UNITS as f64;
        let (w, h) = (w.max(1) as f32, h.max(1) as f32);
        let ui = (h / 720.0).max(1.0);
        let angle = if view.heading_up { std::f32::consts::FRAC_PI_2 - view.yaw } else { 0.0 };
        let (s, c) = angle.sin_cos();
        let player = [((view.pos[0] - self.origin[0]) / u) as f32, ((view.pos[1] - self.origin[1]) / u) as f32];
        let zoom = view.zoom.clamp(0.05, 40.0);
        let (mut centre, mut scale) = (player, h / 26.0 * zoom);
        if view.full {
            // Fit what is drawn, as rotated.
            let turned = |x: f64, y: f64| {
                let (x, y) = (((x - self.origin[0]) / u) as f32, ((y - self.origin[1]) / u) as f32);
                [(c * x - s * y) as f64, (s * x + c * y) as f64]
            };
            let known = self.boxes.iter().zip(&self.states).filter(|(b, s)| **s != 0 && b[0] <= b[2]);
            let fit = bounds(known.flat_map(|(b, _)| [turned(b[0], b[1]), turned(b[2], b[1]), turned(b[2], b[3]), turned(b[0], b[3])]));
            if fit[0] <= fit[2] {
                let size = [(fit[2] - fit[0]).max(1.0) as f32, (fit[3] - fit[1]).max(1.0) as f32];
                scale = (w * 0.9 / size[0]).min(h * 0.9 / size[1]).min(h / 10.0) * zoom;
                // Zoomed in, follow the player instead.
                if zoom <= 1.01 {
                    let mid = [((fit[0] + fit[2]) * 0.5) as f32, ((fit[1] + fit[3]) * 0.5) as f32];
                    centre = [c * mid[0] + s * mid[1], -s * mid[0] + c * mid[1]];
                }
            }
        }
        let (ys, yc) = (view.yaw + angle).sin_cos();
        Uniforms {
            screen: [w, h],
            screen_centre: [w * 0.5, h * 0.5],
            centre,
            rot: [c, s],
            player,
            heading: [yc, -ys],
            scale,
            ui,
            radius: h * 0.47,
            full: view.full as u32 as f32,
            encode: self.encode as u32 as f32,
            pad: [0.0; 3],
        }
    }

    /// Draw over `output` (already holding the frame). Records into `encoder`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        size: (u32, u32),
        level: &Level,
        view: &MapView,
    ) {
        if !self.lifts.is_empty() {
            let now = floors(level, &self.lifts);
            if now == self.lifts_last && now != self.lifts_drawn {
                let (_, lines) = geometry(level, &self.plan, self.origin);
                // Moving a lift never adds or removes a line.
                if lines.len() as u32 == self.line_count {
                    queue.write_buffer(&self.line_buf, 0, bytemuck::cast_slice(&lines));
                }
                self.lifts_drawn.clone_from(&now);
                // Which layers are above or below may have changed too.
                self.key = None;
            }
            self.lifts_last = now;
        }
        if self.key != Some((view.version, view.cell)) {
            self.key = Some((view.version, view.cell));
            let states = self.layers.update(level, &self.plan, view.known, view.cell);
            if states != self.states {
                let rows = self.state_tex.height();
                let mut texels = states.to_vec();
                texels.resize((STATE_WIDTH * rows) as usize, 0);
                queue.write_texture(
                    self.state_tex.as_image_copy(),
                    &texels,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(STATE_WIDTH), rows_per_image: Some(rows) },
                    self.state_tex.size(),
                );
                self.states = states.to_vec();
            }
        }
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&self.uniforms_for(view, size)));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("map"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_pipeline(&self.back);
        pass.draw(0..3, 0..1);
        // Floors, then other layers' faint walls (over the floors, or they would be hidden),
        // then the player's layer's lines.
        pass.set_pipeline(&self.fill);
        pass.set_vertex_buffer(0, self.fill_buf.slice(..));
        pass.draw(0..self.fill_count, 0..1);
        pass.set_pipeline(&self.line);
        pass.set_vertex_buffer(0, self.line_buf.slice(..));
        pass.draw(0..6, 0..self.line_count);
        pass.draw(6..12, 0..self.line_count);
        pass.set_pipeline(&self.player);
        pass.draw(0..6, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// In the level with two rooms over the same floor area, standing in either one keeps that
    /// room on the player's layer and puts the other on another.
    #[test]
    fn overlapping_rooms_are_on_different_layers() {
        let level = Level::from_json(include_str!("../../../levels/overlap.json")).unwrap();
        let plan = Plan::new(&level);
        let known = vec![SEEN; level.cells.len()];
        for (mine, other) in [(12, 15), (15, 12)] {
            assert!(plan.overlaps[mine].contains(&(other as u32)), "{:?}", plan.overlaps[mine]);
            let s = layer_states(&level, &plan, &known, mine as u32);
            assert!(s[mine] & CURRENT != 0 && s[other] & CURRENT == 0, "from {mine}: {s:?}");
        }
    }
}
