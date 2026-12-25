//! Raw level records -> native `sl_map::Level`.
//!
//! Coordinates: the source has +Y pointing down the page; we negate Y so the result keeps the
//! original handedness under the native "+Y forward" convention. Polygons come out
//! counter-clockwise, with edge data permuted to match when a polygon has to be reversed.

use crate::raw::{RawLevel, RawObject, RawPoly, RawSide, Tex, LINE_SOLID, NONE, SIDE_PANEL, UNONE};
use sl_map::{
    Cell, Edge, Fixture, Level, Light, LightAnim, LightAnimKind, Material, Medium, Platform, Prop, Spawn, Surface,
    SurfaceMode, Switch, SwitchKind, Trigger, TriggerEffect, FORMAT_VERSION,
};
use crate::scenery::{Catalog, SpriteImage};
use crate::tex::{Orient, Rendered, TexKey, TextureSource};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Leave doors closed at rest instead of open.
    pub closed_doors: bool,
    /// Shapes-file bitmaps to export as textures; without it materials are flat colours.
    pub textures: Option<Rc<TextureSource>>,
    /// Old contract: wall u along the edge from its first vertex (right to left seen from
    /// inside), which needs mirrored wall images. Default is the current contract, u left to
    /// right seen from inside, with upright images.
    pub legacy_mirrored_walls: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Report {
    /// Polygons that could not be converted: (source index, reason).
    pub skipped: Vec<(usize, String)>,
    /// Counts of anything odd that was repaired or approximated.
    pub counts: BTreeMap<&'static str, usize>,
    pub notes: Vec<String>,
    /// Textures this level's materials refer to, one entry per file.
    pub textures: Vec<Rc<Rendered>>,
    /// Scenery catalog used for this level (needs a shapes file), with how many objects of each
    /// scenery type were placed, and how many of those hang from the ceiling: `(total, hanging)`.
    pub catalog: Option<Rc<Catalog>>,
    pub scenery_used: BTreeMap<i16, (usize, usize)>,
    /// Sprite pictures the level's props refer to, one entry per file.
    pub sprites: Vec<Rc<SpriteImage>>,
    /// How the map itself uses each texture (borrowed surfaces not counted).
    pub usage: crate::material::Authored,
}

impl Report {
    fn bump(&mut self, key: &'static str) {
        *self.counts.entry(key).or_insert(0) += 1;
    }
}

// Static platform flag bits.
const PF_INITIALLY_ACTIVE: u32 = 1 << 0;
const PF_INITIALLY_EXTENDED: u32 = 1 << 1;
const PF_ACTIVATES_ADJACENT_ON_DEACTIVATE: u32 = 1 << 4;
const PF_FLOOR_TO_CEILING: u32 = 1 << 5;
const PF_FROM_FLOOR: u32 = 1 << 6;
const PF_FROM_CEILING: u32 = 1 << 7;
const PF_ONCE: u32 = 1 << 10;
const PF_ACTIVATES_LIGHT: u32 = 1 << 11;
const PF_PLAYER_CONTROLLABLE: u32 = 1 << 13;
const PF_NATIVE_HEIGHTS: u32 = 1 << 17;
const PF_ACTIVATES_ADJACENT: u32 = 1 << 19;
const PF_ACTIVATES_ADJACENT_EACH_LEVEL: u32 = 1 << 23;
const PF_IS_DOOR: u32 = 1 << 26;

const TICKS_PER_SECOND: i32 = 30;
const POLY_IS_PLATFORM: i16 = 5;
const OBJ_PLAYER: i16 = 3;

const LANDSCAPE_XFERS: [i16; 2] = [9, 21];

struct Materials {
    list: Vec<Material>,
    by_key: HashMap<String, u32>,
}

impl Materials {
    /// Material for `name`; `make` builds it on first use.
    fn get(&mut self, name: &str, make: impl FnOnce() -> Material) -> u32 {
        if let Some(&id) = self.by_key.get(name) {
            return id;
        }
        let id = self.list.len() as u32;
        self.list.push(make());
        self.by_key.insert(name.to_string(), id);
        id
    }

    fn flat(&mut self, desc: u16) -> u32 {
        let name = if desc == UNONE {
            "tex_none".to_string()
        } else {
            format!("tex_c{}_b{}", (desc >> 8) & 31, desc & 255)
        };
        let color = if desc == UNONE { [0.35, 0.35, 0.35] } else { name_color(&name) };
        self.get(&name.clone(), || Material { name, color, texture: None, emissive: [0.0; 3], glow: None, ..Default::default() })
    }
}

/// Where a surface sits, which decides how its texture is oriented.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Floor,
    Wall { cutout: bool },
}

const WORLD: i32 = 1024;

/// A descriptor that names no picture: unset, or the "no bitmap" index within a collection.
fn blank(desc: u16) -> bool {
    desc & 0xff == 0xff
}

/// Stable muted colour from a name (FNV-1a hash -> HSV).
pub fn name_color(name: &str) -> [f32; 3] {
    let mut h: u32 = 0x811c9dc5;
    for b in name.bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    let hue = (h & 0xffff) as f32 / 65536.0;
    let sat = 0.20 + ((h >> 16) & 0xff) as f32 / 255.0 * 0.20;
    let val = 0.45 + ((h >> 24) & 0xff) as f32 / 255.0 * 0.25;
    let i = (hue * 6.0).floor();
    let f = hue * 6.0 - i;
    let p = val * (1.0 - sat);
    let q = val * (1.0 - sat * f);
    let t = val * (1.0 - sat * (1.0 - f));
    match (i as i32) % 6 {
        0 => [val, t, p],
        1 => [q, val, p],
        2 => [p, val, t],
        3 => [p, q, val],
        4 => [t, p, val],
        _ => [val, p, q],
    }
}

fn mode_for(xfer: i16) -> SurfaceMode {
    if LANDSCAPE_XFERS.contains(&xfer) {
        SurfaceMode::Sky
    } else if matches!(xfer, 4..=6 | 15..=22) {
        SurfaceMode::Animated
    } else {
        SurfaceMode::Normal
    }
}

struct Ctx<'a> {
    raw: &'a RawLevel,
    mats: Materials,
    rep: Report,
    tex: Option<Rc<TextureSource>>,
    /// Length of the edge whose wall surfaces are being built, in map units.
    edge_len: f64,
    /// Wall images for this edge are mirrored relative to the stored bitmap.
    edge_mirrored: bool,
    legacy_mirrored_walls: bool,
    /// Polygon (floor, ceiling) heights as the engine sees them while it sets platforms up in
    /// polygon order: earlier platforms already stand in their initial state.
    cur: Vec<(i32, i32)>,
    /// What [`Ctx::solid`] found for walls the source leaves without a main picture, by cell and
    /// edge ends. Put in place last, so it doesn't sway what counts surfaces before that.
    layers: Vec<((usize, [u32; 2]), Surface)>,
}

fn unordered(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

impl Ctx<'_> {
    fn light(&mut self, idx: i16) -> Option<u32> {
        if idx == NONE {
            None
        } else if (idx as usize) < self.raw.lights.len() && idx >= 0 {
            Some(idx as u32)
        } else {
            self.rep.bump("light_index_out_of_range");
            None
        }
    }

    fn surface(&mut self, tex: u16, offset: [i16; 2], light: i16, xfer: i16, place: Place) -> Surface {
        let mut mode = mode_for(xfer);
        if mode != SurfaceMode::Sky && tex != UNONE && self.tex.as_ref().is_some_and(|t| t.is_panorama(tex)) {
            mode = SurfaceMode::Sky;
            self.rep.bump("panorama_surface_made_sky");
        }
        let (material, offset) = self.material(tex, offset, mode, place);
        Surface { material, offset, light: self.light(light), mode }
    }

    /// Material and native texture offset for a source descriptor and offset.
    ///
    /// Source conventions, from the engine's rasteriser: a wall's texture column grows from the
    /// line's first endpoint (source order) by `x0`, its row grows downward from the top of the
    /// wall piece by `y0`; a floor samples stored column `world_y + oy`, position `world_x + ox`.
    /// Native: u grows left to right as seen from inside, i.e. from the edge's second vertex
    /// toward its first; floor uv = (x, y) with +y north. Native edges run against the source
    /// line in practice (source polygons are clockwise), so walls keep the upright image and
    /// `u0 = x0`. Edges that kept the source direction (never seen) get a mirrored image and
    /// `u0 = -(len + x0)`. Floors get a transposed image and `v0 = -oy`; everything mod 1024.
    fn material(&mut self, tex: u16, offset: [i16; 2], mode: SurfaceMode, place: Place) -> (u32, [i32; 2]) {
        let raw = [offset[0] as i32, offset[1] as i32];
        let Some(src) = self.tex.clone().filter(|_| tex != UNONE) else {
            return (self.mats.flat(tex), raw);
        };
        let orient = match (mode, place) {
            (SurfaceMode::Sky, _) => Orient::Sky,
            (_, Place::Floor) => Orient::Floor,
            (_, Place::Wall { .. }) if self.edge_mirrored => Orient::Wall,
            _ => Orient::WallPlain,
        };
        let cutout = matches!(place, Place::Wall { cutout: true });
        let key = TexKey { desc: tex, orient, cutout };
        let (x, y) = (raw[0], raw[1]);
        let off = match orient {
            Orient::Wall => [-(self.edge_len.round() as i32 + x), y],
            Orient::WallPlain => [x, y],
            Orient::Floor => [x, -y],
            Orient::Sky => raw,
        }
        .map(|v| v.rem_euclid(WORLD));
        match src.get(key) {
            Ok(r) => {
                let id = self.mats.get(&r.name, || Material {
                    name: r.name.clone(),
                    color: r.average,
                    texture: Some(r.path.clone()),
                    emissive: [0.0; 3],
                    glow: r.glow.as_ref().map(|g| g.path.clone()),
                    ..Default::default()
                });
                if !self.rep.textures.iter().any(|t| t.name == r.name) {
                    self.rep.textures.push(r);
                }
                (id, off)
            }
            Err(why) => {
                self.rep.bump("texture_unavailable");
                if self.rep.notes.len() < 20 && !self.rep.notes.contains(&why) {
                    self.rep.notes.push(why);
                }
                (self.mats.flat(tex), raw)
            }
        }
    }

    fn from_tex(&mut self, t: Tex, light: i16, xfer: i16, cutout: bool) -> Surface {
        self.surface(t.texture, [t.x0, t.y0], light, xfer, Place::Wall { cutout })
    }

    /// Primary texture, falling back to the secondary if the primary is unset.
    fn primary(&mut self, s: &RawSide) -> Surface {
        if s.primary.texture == UNONE && s.secondary.texture != UNONE {
            self.from_tex(s.secondary, s.secondary_light, s.secondary_xfer, false)
        } else {
            self.from_tex(s.primary, s.primary_light, s.primary_xfer, false)
        }
    }

    /// A solid wall. With nothing in its primary or secondary, the side's transparent layer is
    /// what the source draws there, and failing that the other face of the line may have one.
    /// Such a find goes to `layers`.
    fn solid(&mut self, s: &RawSide, opposite: Option<RawSide>, at: (usize, [u32; 2])) -> Surface {
        let main = self.primary(s);
        if !blank(s.primary.texture) || !blank(s.secondary.texture) {
            return main;
        }
        for s in std::iter::once(*s).chain(opposite) {
            let parts = [
                (s.primary, s.primary_light, s.primary_xfer),
                (s.secondary, s.secondary_light, s.secondary_xfer),
                (s.transparent, s.transparent_light, s.transparent_xfer),
            ];
            if let Some((t, light, xfer)) = parts.into_iter().find(|p| !blank(p.0.texture)) {
                let found = self.from_tex(t, light, xfer, false);
                self.layers.push((at, found));
                break;
            }
        }
        main
    }

    /// First textured part among the given sides, in order primary then secondary of each.
    fn borrow(&mut self, sides: &[RawSide]) -> Option<Surface> {
        for s in sides {
            if s.primary.texture != UNONE {
                return Some(self.from_tex(s.primary, s.primary_light, s.primary_xfer, false));
            }
            if s.secondary.texture != UNONE {
                return Some(self.from_tex(s.secondary, s.secondary_light, s.secondary_xfer, false));
            }
        }
        None
    }

    /// An upper or lower piece of a portal edge. The source only textures what is visible at the
    /// stored heights, but platforms move, so an untextured piece borrows from the same side, then
    /// from the opposite face of the line.
    fn piece(&mut self, s: &RawSide, opposite: Option<RawSide>, want_secondary: bool) -> Surface {
        let own = if want_secondary { s.secondary } else { s.primary };
        if own.texture != UNONE {
            return if want_secondary {
                self.from_tex(s.secondary, s.secondary_light, s.secondary_xfer, false)
            } else {
                self.from_tex(s.primary, s.primary_light, s.primary_xfer, false)
            };
        }
        let mut order = vec![*s];
        order.extend(opposite);
        match self.borrow(&order) {
            Some(b) => {
                self.rep.bump("piece_borrowed_texture");
                b
            }
            None => self.none_surface(),
        }
    }

    /// Last resort for portal pieces still on `tex_none`: the cell's most common wall material.
    fn fill_untextured(&mut self, edges: &mut [Edge]) {
        let Some(&none) = self.mats.by_key.get("tex_none") else { return };
        let Some((material, light, mode)) = commonest(&*edges, none) else { return };
        for e in edges.iter_mut().filter(|e| e.neighbor.is_some()) {
            for sf in [&mut e.upper, &mut e.lower].into_iter().flatten() {
                if sf.material == none {
                    sf.material = material;
                    sf.light = light;
                    sf.mode = mode;
                    self.rep.bump("piece_filled_from_cell");
                }
            }
        }
    }

    fn none_surface(&mut self) -> Surface {
        self.surface(UNONE, [0, 0], NONE, 0, Place::Wall { cutout: false })
    }
}

/// The most common wall material (other than `none`) and light on `edges`, with the mode those
/// surfaces mostly have: a sky panorama must not end up stretched over a wall as a plain texture.
fn commonest<'a>(edges: impl IntoIterator<Item = &'a Edge>, none: u32) -> Option<(u32, Option<u32>, SurfaceMode)> {
    const MODES: [SurfaceMode; 3] = [SurfaceMode::Normal, SurfaceMode::Sky, SurfaceMode::Animated];
    let mut counts: HashMap<(u32, Option<u32>), [usize; 3]> = HashMap::new();
    for sf in edges.into_iter().flat_map(|e| [&e.wall, &e.upper, &e.lower]).flatten().filter(|sf| sf.material != none) {
        let m = MODES.iter().position(|&m| m == sf.mode).unwrap_or(0);
        counts.entry((sf.material, sf.light)).or_default()[m] += 1;
    }
    let ((material, light), by_mode) = counts.into_iter().max_by_key(|&(k, c)| (c.iter().sum::<usize>(), std::cmp::Reverse(k)))?;
    let m = (0..3).max_by_key(|&m| (by_mode[m], std::cmp::Reverse(m)))?;
    Some((material, light, MODES[m]))
}

fn area2(pts: &[[i64; 2]]) -> i64 {
    let n = pts.len();
    (0..n)
        .map(|i| {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum()
}

fn is_convex_ccw(pts: &[[i64; 2]]) -> bool {
    let n = pts.len();
    (0..n).all(|i| {
        let (a, b, c) = (pts[i], pts[(i + 1) % n], pts[(i + 2) % n]);
        (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) >= 0
    })
}

/// Default (flags, speed) for a platform type when the level has no record for it.
fn default_platform(ptype: i16) -> (u32, i16) {
    let door = PF_FLOOR_TO_CEILING | PF_INITIALLY_EXTENDED | PF_IS_DOOR;
    let lift = PF_INITIALLY_ACTIVE | PF_INITIALLY_EXTENDED | PF_FROM_FLOOR;
    match ptype {
        0 | 6 => (door | PF_FROM_CEILING, 34),
        1 | 2 => (door | PF_FROM_FLOOR | PF_FROM_CEILING, 17),
        5 => (door | PF_FROM_CEILING, 17),
        3 | 4 | 7 | 8 => (lift, 17),
        _ => (door | PF_FROM_FLOOR | PF_FROM_CEILING, 17),
    }
}

struct Poly {
    /// Valid, convertible polygon.
    ok: bool,
    /// Reverse the vertex order to make it counter-clockwise.
    reverse: bool,
    cell: u32,
}

pub fn convert(raw: &RawLevel, opts: &Options) -> (Level, Report) {
    let mut cx = Ctx {
        raw,
        mats: Materials { list: Vec::new(), by_key: HashMap::new() },
        rep: Report::default(),
        tex: opts.textures.clone(),
        edge_len: 0.0,
        edge_mirrored: false,
        legacy_mirrored_walls: opts.legacy_mirrored_walls,
        layers: Vec::new(),
        cur: raw.polys.iter().map(|p| (p.floor_h as i32, p.ceil_h as i32)).collect(),
    };
    let np = raw.polys.len();

    // Phase 1: validate each polygon's indices, winding and convexity.
    let mut polys: Vec<Poly> = Vec::with_capacity(np);
    for (pi, p) in raw.polys.iter().enumerate() {
        let (ok, reverse) = match check_poly(raw, p) {
            Ok(rev) => (true, rev),
            Err(why) => {
                cx.rep.skipped.push((pi, why));
                (false, false)
            }
        };
        polys.push(Poly { ok, reverse, cell: 0 });
    }
    let mut next = 0;
    for p in polys.iter_mut().filter(|p| p.ok) {
        p.cell = next;
        next += 1;
    }

    // Edges are matched by endpoint pair; the stored line indexes are only trusted when they
    // agree with the endpoints (a few shipped maps have polygons whose line lists are scrambled).
    let mut pair_lines: HashMap<(i16, i16), usize> = HashMap::new();
    for (li, l) in raw.lines.iter().enumerate() {
        pair_lines.entry((l.ep[0].min(l.ep[1]), l.ep[0].max(l.ep[1]))).or_insert(li);
    }
    let mut pair_users: HashMap<(i16, i16), Vec<usize>> = HashMap::new();
    let mut edge_line: Vec<[Option<usize>; 8]> = vec![[None; 8]; np];
    for (pi, p) in raw.polys.iter().enumerate().filter(|(i, _)| polys[*i].ok) {
        let n = p.nverts as usize;
        for e in 0..n {
            let (a, b) = (p.ep[e], p.ep[(e + 1) % n]);
            let key = (a.min(b), a.max(b));
            pair_users.entry(key).or_default().push(pi);
            let stored = usize::try_from(p.lines[e]).ok().filter(|&li| {
                raw.lines.get(li).is_some_and(|l| (l.ep[0].min(l.ep[1]), l.ep[0].max(l.ep[1])) == key)
            });
            edge_line[pi][e] = if stored.is_some() {
                stored
            } else {
                cx.rep.bump("edge_line_index_disagrees_with_endpoints");
                pair_lines.get(&key).copied()
            };
        }
    }
    let neighbor_of = |pi: usize, e: usize, cx: &mut Ctx| -> Option<usize> {
        let p = &raw.polys[pi];
        let n = p.nverts as usize;
        let (a, b) = (p.ep[e], p.ep[(e + 1) % n]);
        let others: Vec<usize> = pair_users[&(a.min(b), a.max(b))].iter().copied().filter(|&q| q != pi).collect();
        match others.len() {
            0 => None,
            1 => Some(others[0]),
            _ => {
                cx.rep.bump("edge_shared_by_3_or_more");
                None
            }
        }
    };
    let adjacent: Vec<Vec<usize>> = (0..np)
        .map(|pi| {
            if !polys[pi].ok {
                return Vec::new();
            }
            let n = raw.polys[pi].nverts as usize;
            let mut v = Vec::new();
            for e in 0..n {
                let (a, b) = (raw.polys[pi].ep[e], raw.polys[pi].ep[(e + 1) % n]);
                v.extend(pair_users[&(a.min(b), a.max(b))].iter().copied().filter(|&q| q != pi));
            }
            v
        })
        .collect();

    // Lights and media.
    let lights: Vec<Light> = raw
        .lights
        .iter()
        .map(|l| {
            let anim = (l.anim != 0 && (l.rest - l.alt).abs() > 1e-3).then(|| LightAnim {
                kind: match l.anim {
                    1 => LightAnimKind::Smooth,
                    2 => LightAnimKind::Blink,
                    _ => LightAnimKind::Flicker,
                },
                alt_intensity: l.alt,
                period: l.period_ticks.max(3) as f32 / TICKS_PER_SECOND as f32,
                phase: 0.0,
            });
            // The loaded look is the initial state; flipping goes to the other state's intensity.
            let off = !l.initially_active;
            Light {
                intensity: l.rest,
                color: [1.0; 3],
                anim: if off { None } else { anim },
                channel: l.tag.max(0) as u32,
                flip_to: ((l.rest - l.alt).abs() > 1e-3).then_some(l.alt),
                starts_off: off,
            }
        })
        .collect();
    let media: Vec<Medium> = raw
        .media
        .iter()
        .map(|m| {
            let height = match raw.lights.get(m.light_index.max(0) as usize) {
                Some(l) if m.light_index >= 0 => {
                    (m.low as f32 + (m.high as f32 - m.low as f32) * l.rest).round() as i32
                }
                _ => m.height as i32,
            };
            let (kind, color) = match m.kind {
                0 => ("water", [0.10, 0.25, 0.50]),
                1 => ("lava", [0.80, 0.25, 0.05]),
                2 => ("goo", [0.35, 0.50, 0.15]),
                3 => ("sewage", [0.35, 0.30, 0.12]),
                4 => ("jjaro", [0.30, 0.45, 0.50]),
                _ => ("liquid", [0.30, 0.30, 0.40]),
            };
            Medium { kind: kind.to_string(), height, color, material: None }
        })
        .collect();

    // Vertices actually used, compacted; distinct endpoints at identical coordinates share one.
    let mut vmap: HashMap<[i32; 2], u32> = HashMap::new();
    let mut vertices: Vec<[i32; 2]> = Vec::new();
    let mut vid = |ep: i16, vmap: &mut HashMap<[i32; 2], u32>| -> u32 {
        let pt = raw.points[ep as usize];
        let pos = [pt[0] as i32, -(pt[1] as i32)];
        *vmap.entry(pos).or_insert_with(|| {
            vertices.push(pos);
            (vertices.len() - 1) as u32
        })
    };

    let nlights = lights.len();

    // Phase 2: cells.
    let mut cells: Vec<Cell> = Vec::with_capacity(next as usize);
    for (pi, p) in raw.polys.iter().enumerate().filter(|(i, _)| polys[*i].ok) {
        let n = p.nverts as usize;
        let verts: Vec<u32> = (0..n).map(|i| vid(p.ep[i], &mut vmap)).collect();
        let mut edges: Vec<Edge> = Vec::with_capacity(n);
        for e in 0..n {
            // The side facing this polygon: clockwise side if the edge runs with the line.
            let side = edge_line[pi][e].and_then(|li| {
                let line = &raw.lines[li];
                let idx = if line.ep == [p.ep[e], p.ep[(e + 1) % n]] { line.cw_side } else { line.ccw_side };
                usize::try_from(idx).ok().and_then(|i| raw.sides.get(i)).copied()
            });
            if side.is_none() {
                cx.rep.bump("edges_without_side");
            }
            let nb = neighbor_of(pi, e, &mut cx).map(|q| polys[q].cell);
            {
                let (a, b) = (raw.points[p.ep[e] as usize], raw.points[p.ep[(e + 1) % n] as usize]);
                cx.edge_len = ((a[0] as f64 - b[0] as f64).hypot(a[1] as f64 - b[1] as f64)).max(0.0);
                cx.edge_mirrored = polys[pi].reverse == cx.legacy_mirrored_walls;
            }
            let mut edge = Edge::default();
            match (nb, side) {
                (None, Some(s)) => {
                    let opposite = edge_line[pi][e].and_then(|li| {
                        let line = &raw.lines[li];
                        let idx = if line.ep == [p.ep[e], p.ep[(e + 1) % n]] { line.ccw_side } else { line.cw_side };
                        usize::try_from(idx).ok().and_then(|i| raw.sides.get(i)).copied()
                    });
                    edge.wall = Some(cx.solid(&s, opposite, (cells.len(), unordered(verts[e], verts[(e + 1) % n]))));
                }
                (None, None) => edge.wall = Some(cx.none_surface()),
                (Some(c), s) => {
                    edge.neighbor = Some(c);
                    match s {
                        Some(s) => {
                            let opposite = edge_line[pi][e].and_then(|li| {
                                let line = &raw.lines[li];
                                let idx = if line.ep == [p.ep[e], p.ep[(e + 1) % n]] { line.ccw_side } else { line.cw_side };
                                usize::try_from(idx).ok().and_then(|i| raw.sides.get(i)).copied()
                            });
                            edge.upper = Some(cx.piece(&s, opposite, s.stype == 2));
                            edge.lower = Some(cx.piece(&s, opposite, s.stype == 4));
                            if s.transparent.texture != UNONE {
                                edge.wall = Some(cx.from_tex(s.transparent, s.transparent_light, s.transparent_xfer, true));
                            }
                        }
                        None => {
                            edge.upper = Some(cx.none_surface());
                            edge.lower = Some(cx.none_surface());
                        }
                    }
                }
            }
            // A solid line that is also a portal with a transparent side (window, forcefield):
            // see-through but not walkable.
            if nb.is_some() {
                if let Some(li) = edge_line[pi][e] {
                    let line = &raw.lines[li];
                    let transparent = [line.cw_side, line.ccw_side]
                        .iter()
                        .filter_map(|&i| usize::try_from(i).ok().and_then(|i| raw.sides.get(i)))
                        .any(|s| s.transparent.texture != UNONE);
                    if line.flags & LINE_SOLID != 0 && transparent {
                        edge.blocks = true;
                        cx.rep.bump("blocking_portal_edges");
                    }
                }
            }
            if let Some(s) = side {
                edge.switch = switch_for(&mut cx, raw, &s, &polys, nlights);
            }
            edges.push(edge);
        }
        cx.fill_untextured(&mut edges);

        // Heights and platform.
        let (mut floor_h, mut ceil_h) = (p.floor_h as i32, p.ceil_h as i32);
        let mut platform = None;
        if p.ptype == POLY_IS_PLATFORM {
            match platform_for(&mut cx, pi, p, &adjacent[pi], opts) {
                Some((f, c, plat)) => {
                    floor_h = f;
                    ceil_h = c;
                    platform = Some(plat);
                }
                None => cx.rep.bump("platform_that_does_not_move"),
            }
        }
        if ceil_h <= floor_h {
            cx.rep.bump("cell_with_no_headroom_fixed");
            cx.rep.notes.push(format!(
                "polygon {pi} has ceiling {ceil_h} <= floor {floor_h} (type {}, platform: {}); ceiling raised by 1",
                p.ptype,
                platform.is_some()
            ));
            ceil_h = floor_h + 1;
        }

        let medium = (p.media_index >= 0 && (p.media_index as usize) < media.len()).then_some(p.media_index as u32);
        if p.media_index >= 0 && medium.is_none() {
            cx.rep.bump("media_index_out_of_range");
        }
        let floor = cx.surface(p.floor_tex, p.floor_origin, p.floor_light, p.floor_xfer, Place::Floor);
        let ceiling = cx.surface(p.ceil_tex, p.ceil_origin, p.ceil_light, p.ceil_xfer, Place::Floor);
        let mut verts = verts;
        if polys[pi].reverse {
            cx.rep.bump("polygons_reversed_to_ccw");
            // Edge k of the reversed polygon runs v[n-1-k] -> v[n-2-k], the old edge n-2-k.
            verts.reverse();
            edges = (0..n).map(|k| edges[(2 * n - 2 - k) % n].clone()).collect();
        }
        // Distinct source endpoints at one position were merged above, which can leave a vertex
        // repeated consecutively (a zero-length edge). Drop the repeat and its edge: edge k-1
        // then runs to the same position. A reciprocal edge in the neighbour is dropped the same
        // way, since it uses the same merged vertices.
        let mut k = 0;
        while verts.len() > 3 && k < verts.len() {
            if verts[k] == verts[(k + 1) % verts.len()] {
                verts.remove(k);
                edges.remove(k);
                cx.rep.bump("zero_length_edges_dropped");
            } else {
                k += 1;
            }
        }
        let mut tags = Vec::new();
        if platform.as_ref().is_some_and(|p| p.is_door) {
            tags.push("door".to_string());
        }
        let mut teleport = None;
        let kind = match p.ptype {
            1 => Some("item_impassable"),
            2 => Some("monster_impassable"),
            3 => Some("hill"),
            4 => Some("base"),
            6 => Some("light_on_trigger"),
            7 => Some("platform_trigger"),
            8 => Some("light_off_trigger"),
            9 => Some("platform_off_trigger"),
            10 => Some("teleporter"),
            11 => Some("zone_border"),
            12 => Some("goal"),
            13 | 14 | 15 => Some("monster_trigger"),
            16 => Some("item_trigger"),
            17 => Some("must_be_explored"),
            18 => Some("exit"),
            19 => Some("minor_ouch"),
            20 => Some("major_ouch"),
            21 | 22 | 23 => Some("glue"),
            _ => None,
        };
        if let Some(k) = kind {
            tags.push(k.to_string());
        }
        if p.ptype == 10 {
            // Destination is a polygon index; anything else (negative: another level) is an exit.
            match usize::try_from(p.permutation).ok().filter(|&d| d < np) {
                Some(d) if polys[d].ok => {
                    teleport = Some(polys[d].cell);
                    cx.rep.bump("teleporter");
                }
                Some(_) => cx.rep.bump("teleporter_destination_skipped"),
                None => {
                    tags.push("exit".to_string());
                    cx.rep.bump("teleporter_exit");
                }
            }
        }
        let trigger = trigger_for(&mut cx, p, &polys, np, nlights);
        cells.push(Cell { verts, edges, floor_h, ceil_h, floor, ceiling, medium, platform, teleport, trigger, tags });
    }

    // Cells whose every edge is a portal have nothing to copy from; use their neighbours.
    if let Some(&none) = cx.mats.by_key.get("tex_none") {
        for ci in 0..cells.len() {
            let has_none = cells[ci].edges.iter().any(|e| {
                e.neighbor.is_some() && [&e.upper, &e.lower].into_iter().flatten().any(|sf| sf.material == none)
            });
            if !has_none {
                continue;
            }
            let around = cells[ci].edges.iter().filter_map(|e| e.neighbor).flat_map(|nb| &cells[nb as usize].edges);
            let Some((material, light, mode)) = commonest(around, none) else { continue };
            for e in cells[ci].edges.iter_mut().filter(|e| e.neighbor.is_some()) {
                for sf in [&mut e.upper, &mut e.lower].into_iter().flatten() {
                    if sf.material == none {
                        sf.material = material;
                        sf.light = light;
                        sf.mode = mode;
                        cx.rep.bump("piece_filled_from_neighbours");
                    }
                }
            }
        }
    }

    resolve_operation(&mut cells, &mut cx.rep);

    // Spawn.
    let mut level = Level {
        version: FORMAT_VERSION,
        name: if raw.name.is_empty() { "imported".to_string() } else { raw.name.clone() },
        vertices,
        cells,
        materials: Vec::new(),
        lights,
        media,
        spawns: Vec::new(),
        fixtures: Vec::new(),
        props: Vec::new(),
    };
    if let Some(sp) = make_spawn(&mut cx, &level, &polys) {
        level.spawns.push(sp);
    }
    place_scenery(&mut cx, &mut level, &polys);
    level.materials = std::mem::take(&mut cx.mats.list);
    if cx.tex.is_some() {
        // Borrowed surfaces say nothing about what a texture is, so count uses before them.
        cx.rep.usage = crate::material::usage(&level);
        for ((c, ends), s) in std::mem::take(&mut cx.layers) {
            let cell = &mut level.cells[c];
            let n = cell.verts.len();
            for k in 0..n {
                let e = &mut cell.edges[k];
                if e.neighbor.is_none() && ends == unordered(cell.verts[k], cell.verts[(k + 1) % n]) {
                    e.wall = Some(s.clone());
                }
            }
        }
        let mut poor: Vec<bool> = level.materials.iter().map(|m| m.glow.is_some()).collect();
        for t in cx.rep.textures.iter().filter(|t| t.see_through) {
            if let Some(&i) = cx.mats.by_key.get(&t.name) {
                poor[i as usize] = true;
            }
        }
        let (filled, removed) = crate::fill::fill(&level.vertices, &mut level.cells, &level.materials, &poor, !cx.legacy_mirrored_walls);
        for (key, n) in [("untextured_surfaces_borrowed", filled), ("untextured_middles_removed", removed)] {
            if n > 0 {
                cx.rep.counts.insert(key, n);
            }
        }
    }

    (level, cx.rep)
}

/// Control panel classes, as the engine numbers them: 0-3 rechargers (oxygen, 1x/2x/3x shield),
/// 4 light switch, 5 platform switch, 6 tag switch, 7 pattern buffer, 8 terminal.
/// `control_panel_type` indexes a fixed table of panel definitions (one block per wall
/// collection), not the side's texture, so one table per map generation is enough.
/// Second-generation table: water, then lava, sewage, pfhor and jjaro blocks of 11.
const PANEL_CLASS: [u8; 54] = [
    0, 1, 2, 6, 4, 5, 6, 7, 8, 6, // water (3: chip slot, 9: destroyable wires; both tag switches)
    1, 2, 3, 4, 5, 6, 7, 8, 0, 6, 6, // lava
    1, 2, 3, 4, 5, 6, 7, 8, 0, 6, 6, // sewage
    1, 2, 3, 4, 5, 6, 7, 8, 0, 6, 6, // pfhor
    1, 2, 3, 4, 5, 6, 7, 8, 0, 6, 6, // jjaro
];
/// First-generation table (as the compatibility scripts for those maps define it).
const M1_PANEL_CLASS: [u8; 14] = [0, 1, 2, 3, 4, 5, 7, 6, 8, 6, 2, 3, 5, 7];

/// The native switch for a control panel on `s`, if it has one. Targets are validated here only
/// for range; whether a platform target really moves is checked once all cells exist.
/// (The side's "repair" flag marks a switch that must be flipped to finish the level; it does not
/// change what the panel is.)
fn switch_for(cx: &mut Ctx, raw: &RawLevel, s: &RawSide, polys: &[Poly], nlights: usize) -> Option<Switch> {
    if s.flags & SIDE_PANEL == 0 {
        return None;
    }
    let perm = s.panel_perm;
    let table: &[u8] = if raw.data_version == 0 { &M1_PANEL_CLASS } else { &PANEL_CLASS };
    #[derive(PartialEq)]
    enum Class {
        Platform,
        Light,
        Channel,
        Terminal,
        Recharger,
        Other,
    }
    let class = match usize::try_from(s.panel_type).ok().and_then(|t| table.get(t)) {
        Some(0..=3) => Class::Recharger,
        Some(4) => Class::Light,
        Some(5) => Class::Platform,
        Some(6) => Class::Channel,
        Some(8) => Class::Terminal,
        _ => Class::Other,
    };
    let switch = match class {
        Class::Platform => match usize::try_from(perm).ok().and_then(|d| polys.get(d)).filter(|p| p.ok) {
            Some(p) => Switch { kind: SwitchKind::Platform, target: p.cell },
            None => {
                cx.rep.bump("switch_platform_target_invalid");
                return None;
            }
        },
        Class::Light => {
            if usize::try_from(perm).is_ok_and(|l| l < nlights) {
                Switch { kind: SwitchKind::Light, target: perm as u32 }
            } else {
                cx.rep.bump("switch_light_target_invalid");
                return None;
            }
        }
        Class::Channel => {
            if perm <= 0 {
                cx.rep.bump("switch_channel_zero");
                return None;
            }
            Switch { kind: SwitchKind::Channel, target: perm as u32 }
        }
        Class::Terminal => Switch { kind: SwitchKind::Terminal, target: 0 },
        Class::Recharger => Switch { kind: SwitchKind::Recharger, target: 0 },
        Class::Other => Switch { kind: SwitchKind::Other, target: 0 },
    };
    cx.rep.bump(match switch.kind {
        SwitchKind::Platform => "switches_platform",
        SwitchKind::Light => "switches_light",
        SwitchKind::Channel => "switches_channel",
        SwitchKind::Terminal => "switches_terminal",
        SwitchKind::Recharger => "switches_recharger",
        SwitchKind::Other => "switches_other",
    });
    Some(switch)
}

/// Trigger polygons: types 7/9 name the platform polygon to start/stop, 6/8 the light to
/// switch on/off (all through the polygon's permutation).
fn trigger_for(cx: &mut Ctx, p: &RawPoly, polys: &[Poly], np: usize, nlights: usize) -> Option<Trigger> {
    let (effect, light, name) = match p.ptype {
        6 => (TriggerEffect::LightOn, true, "triggers_light_on"),
        7 => (TriggerEffect::PlatformOn, false, "triggers_platform_on"),
        8 => (TriggerEffect::LightOff, true, "triggers_light_off"),
        9 => (TriggerEffect::PlatformOff, false, "triggers_platform_off"),
        _ => return None,
    };
    let d = usize::try_from(p.permutation).ok()?;
    let target = if light {
        (d < nlights).then_some(d as u32)
    } else {
        (d < np).then(|| polys[d].ok.then_some(polys[d].cell)).flatten()
    };
    match target {
        Some(target) => {
            cx.rep.bump(name);
            Some(Trigger { effect, target })
        }
        None => {
            cx.rep.bump("trigger_target_invalid");
            None
        }
    }
}

/// Drop switch and trigger targets that turned out not to be platforms, and count platforms that
/// are not player-controllable and that no switch, trigger, channel or chain reaches.
fn resolve_operation(cells: &mut [Cell], rep: &mut Report) {
    let n = cells.len();
    let is_plat: Vec<bool> = cells.iter().map(|c| c.platform.is_some()).collect();
    let mut operated = vec![false; n];
    let mut channels: Vec<u32> = Vec::new();
    for c in cells.iter_mut() {
        for e in &mut c.edges {
            if let Some(sw) = e.switch {
                match sw.kind {
                    SwitchKind::Platform if !is_plat.get(sw.target as usize).copied().unwrap_or(false) => {
                        e.switch = None;
                        rep.bump("switch_platform_target_not_a_platform");
                    }
                    SwitchKind::Platform => operated[sw.target as usize] = true,
                    SwitchKind::Channel => channels.push(sw.target),
                    _ => {}
                }
            }
        }
        if let Some(t) = c.trigger {
            let platform_effect = matches!(t.effect, TriggerEffect::PlatformOn | TriggerEffect::PlatformOff);
            if platform_effect && !is_plat.get(t.target as usize).copied().unwrap_or(false) {
                c.trigger = None;
                rep.bump("trigger_target_not_a_platform");
            } else if platform_effect {
                operated[t.target as usize] = true;
            }
        }
    }
    for (i, c) in cells.iter().enumerate() {
        if c.platform.as_ref().is_some_and(|p| p.channel != 0 && channels.contains(&p.channel)) {
            operated[i] = true;
        }
    }
    // Chains: an operated (or self-operating) platform starts its neighbours.
    for _ in 0..4 {
        for i in 0..n {
            let Some(p) = &cells[i].platform else { continue };
            if p.chain && (p.auto || operated[i]) {
                for nb in cells[i].edges.iter().filter_map(|e| e.neighbor) {
                    operated[nb as usize] = true;
                }
            }
        }
    }
    for (i, c) in cells.iter_mut().enumerate() {
        if let Some(p) = &mut c.platform {
            if !p.auto && !operated[i] {
                // Data stays as authored; the sim's Explore rules keep such platforms usable.
                rep.bump("platform_unoperated_by_anything");
            } else if !p.auto {
                rep.bump("platform_needs_switch_or_trigger");
            }
        }
    }
}

fn check_poly(raw: &RawLevel, p: &RawPoly) -> Result<bool, String> {
    let n = p.nverts as usize;
    if !(3..=8).contains(&n) {
        return Err(format!("{n} vertices (need 3..=8)"));
    }
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let ep = p.ep[i];
        let pt = raw
            .points
            .get(usize::try_from(ep).map_err(|_| "negative endpoint index".to_string())?)
            .ok_or("endpoint index out of range")?;
        pts.push([pt[0] as i64, -(pt[1] as i64)]);
    }
    let mut seen = p.ep[..n].to_vec();
    seen.sort_unstable();
    seen.dedup();
    if seen.len() != n {
        return Err("repeated endpoint".into());
    }
    let a = area2(&pts);
    if a == 0 {
        return Err("zero area".into());
    }
    let reverse = a < 0;
    if reverse {
        pts.reverse();
    }
    if !is_convex_ccw(&pts) {
        return Err("not convex".into());
    }
    Ok(reverse)
}

/// Rest floor/ceiling plus the moving-part description for a platform polygon.
fn platform_for(cx: &mut Ctx, pi: usize, p: &RawPoly, adj: &[usize], opts: &Options) -> Option<(i32, i32, Platform)> {
    let raw = cx.raw;
    let rec = raw.plats.iter().find(|r| r.polygon as usize == pi && r.polygon >= 0);
    let (flags, speed, user_min, user_max, ptype) = match rec {
        Some(r) => (r.flags, r.speed, r.min_height, r.max_height, r.ptype),
        None => {
            cx.rep.bump("platform_without_record_defaulted");
            let (f, s) = default_platform(1);
            (f, s, NONE, NONE, 1)
        }
    };
    let mut flags = flags;
    if raw.data_version == 0 && matches!(ptype, 0 | 3) {
        flags |= PF_IS_DOOR;
    }
    let (fh, ch) = (p.floor_h as i32, p.ceil_h as i32);
    let from_floor = flags & PF_FROM_FLOOR != 0;
    let from_ceil = flags & PF_FROM_CEILING != 0;
    if !from_floor && !from_ceil {
        return None;
    }
    let extended = flags & PF_INITIALLY_EXTENDED != 0;
    // (min_floor, max_floor, min_ceil, max_ceil)
    let (min_f, max_f, min_c, max_c);
    if let Some([a, b, c, d]) = rec.and_then(|r| r.extents) {
        // Shipped maps store the extents the engine computed.
        (min_f, max_f, min_c, max_c) = (a as i32, b as i32, c as i32, d as i32);
    } else {
        // Same procedure as the engine, which sets platforms up in polygon order: adjacent
        // platforms that come earlier already stand in their initial state.
        let (mut lo_f, mut hi_f, mut lo_c, mut hi_c) = (fh, fh, ch, ch);
        for &qi in adj {
            let (qf, qc) = cx.cur[qi];
            lo_f = lo_f.min(qf);
            hi_f = hi_f.max(qf);
            lo_c = lo_c.min(qc);
            hi_c = hi_c.max(qc);
        }
        if flags & PF_FLOOR_TO_CEILING != 0 {
            hi_f = hi_f.max(ch);
            lo_c = lo_c.min(fh);
        }
        let user = |v: i16, d: i32| if v == NONE { d } else { v as i32 };
        if from_floor && from_ceil {
            min_f = user(user_min, lo_f);
            max_c = user(user_max, hi_c);
            max_f = (min_f + max_c) / 2;
            min_c = max_f;
        } else if from_floor {
            if flags & PF_NATIVE_HEIGHTS != 0 {
                if fh < lo_f || flags & PF_FLOOR_TO_CEILING != 0 {
                    lo_f = fh;
                } else {
                    hi_f = fh;
                }
            }
            min_f = user(user_min, lo_f);
            max_f = user(user_max, hi_f);
            min_c = ch;
            max_c = ch;
        } else {
            if flags & PF_NATIVE_HEIGHTS != 0 {
                if ch > hi_c || flags & PF_FLOOR_TO_CEILING != 0 {
                    hi_c = ch;
                } else {
                    lo_c = ch;
                }
            }
            min_c = user(user_min, lo_c);
            max_c = user(user_max, hi_c);
            min_f = fh;
            max_f = fh;
        }
    }
    // Initial state in the engine, which later platforms see as their neighbour.
    cx.cur[pi] = (
        if !from_floor { fh } else if extended { max_f } else { min_f },
        if !from_ceil { ch } else if extended { min_c } else { max_c },
    );

    let is_door = flags & PF_IS_DOOR != 0;
    // "Extended" is closed for doors; for lifts it is the raised floor.
    let ext = (if from_floor { max_f } else { fh }, if from_ceil { min_c } else { ch });
    let con = (if from_floor { min_f } else { fh }, if from_ceil { max_c } else { ch });
    let mut swapped = false;
    let (mut rest, mut other) = if is_door && !opts.closed_doors {
        (con, ext)
    } else if extended {
        (ext, con)
    } else {
        (con, ext)
    };
    if rest.1 <= rest.0 && other.1 > other.0 && !is_door {
        // A lift whose initial state fills the room: rest at the other end instead.
        cx.rep.bump("platform_rest_swapped_for_headroom");
        std::mem::swap(&mut rest, &mut other);
        // It starts shut and opens when operated: a door in all but name.
        swapped = true;
    }
    let plat = Platform {
        floor_to: from_floor.then_some(other.0),
        ceil_to: from_ceil.then_some(other.1),
        speed: speed as i32 * TICKS_PER_SECOND,
        is_door: is_door || swapped,
        // Filled in below once the whole level is known.
        auto: flags & PF_PLAYER_CONTROLLABLE != 0,
        start_active: flags & PF_INITIALLY_ACTIVE != 0,
        channel: cx.raw.plats.iter().find(|r| r.polygon as usize == pi && r.polygon >= 0).map_or(0, |r| r.tag.max(0) as u32),
        chain: flags & (PF_ACTIVATES_ADJACENT | PF_ACTIVATES_ADJACENT_ON_DEACTIVATE | PF_ACTIVATES_ADJACENT_EACH_LEVEL) != 0,
        once: flags & PF_ONCE != 0,
        drives_light: flags & PF_ACTIVATES_LIGHT != 0,
    };
    Some((rest.0, rest.1, plat))
}

fn inside(level: &Level, cell: usize, x: i64, y: i64) -> bool {
    inside_by(level, cell, x, y, 0)
}

/// Point-in-cell with every edge's cross product required to be at least `min`.
fn inside_by(level: &Level, cell: usize, x: i64, y: i64, min: i64) -> bool {
    let c = &level.cells[cell];
    let n = c.verts.len();
    (0..n).all(|i| {
        let a = level.vertices[c.verts[i] as usize];
        let b = level.vertices[c.verts[(i + 1) % n] as usize];
        (b[0] as i64 - a[0] as i64) * (y - a[1] as i64) - (b[1] as i64 - a[1] as i64) * (x - a[0] as i64) >= min
    })
}

/// A point on an edge (or vertex) of its cell moved toward the cell's centre until it is
/// strictly inside; `None` if it is already strictly inside or no such move was found.
fn nudge_inside(level: &Level, cell: usize, x: i64, y: i64) -> Option<(i64, i64)> {
    if inside_by(level, cell, x, y, 1) {
        return None;
    }
    let c = &level.cells[cell];
    let n = c.verts.len() as f64;
    let (cx, cy) = c.verts.iter().fold((0.0, 0.0), |a, &v| {
        (a.0 + level.vertices[v as usize][0] as f64 / n, a.1 + level.vertices[v as usize][1] as f64 / n)
    });
    let mut t = 1.0 / 512.0;
    while t <= 1.0 {
        let p = ((x as f64 + (cx - x as f64) * t).round() as i64, (y as f64 + (cy - y as f64) * t).round() as i64);
        if inside_by(level, cell, p.0, p.1, 1) {
            return Some(p);
        }
        t *= 2.0;
    }
    None
}

fn make_spawn(cx: &mut Ctx, level: &Level, polys: &[Poly]) -> Option<Spawn> {
    if level.cells.is_empty() {
        return None;
    }
    let pick: Option<&RawObject> = cx.raw.objects.iter().find(|o| o.otype == OBJ_PLAYER);
    let (x, y, yaw, hint) = match pick {
        Some(o) => (
            o.x as i64,
            -(o.y as i64),
            -(o.facing.rem_euclid(512) as f32) * std::f32::consts::TAU / 512.0,
            (o.polygon >= 0 && (o.polygon as usize) < polys.len() && polys[o.polygon as usize].ok)
                .then(|| polys[o.polygon as usize].cell as usize),
        ),
        None => {
            cx.rep.notes.push("no player start found; spawning at the first cell's centre".into());
            let c = &level.cells[0];
            let (sx, sy) = c.verts.iter().fold((0i64, 0i64), |a, &v| {
                (a.0 + level.vertices[v as usize][0] as i64, a.1 + level.vertices[v as usize][1] as i64)
            });
            let n = c.verts.len() as i64;
            (sx / n, sy / n, 0.0, Some(0))
        }
    };
    let cell = match hint.filter(|&c| inside(level, c, x, y)) {
        Some(c) => c,
        None => match (0..level.cells.len()).find(|&c| inside(level, c, x, y)) {
            Some(c) => {
                cx.rep.bump("spawn_cell_corrected");
                c
            }
            None => {
                cx.rep.bump("spawn_not_inside_any_cell");
                hint.unwrap_or(0)
            }
        },
    };
    let (x, y) = match nudge_inside(level, cell, x, y).filter(|_| inside(level, cell, x, y)) {
        Some(p) => {
            cx.rep.bump("spawn_nudged_off_cell_edge");
            p
        }
        None => (x, y),
    };
    Some(Spawn { kind: "player".into(), cell: cell as u32, pos: [x as i32, y as i32, 0], yaw })
}

const OBJ_SCENERY: i16 = 1;
const OBJ_HANGING: u16 = 0x0002;
const OBJ_INVISIBLE: u16 = 0x0001;

/// Scenery objects become props (every one with a known picture) and fixtures (those whose
/// sprite is a light). Needs the shapes file; without it there is nothing to classify. Heights:
/// the object's z is a delta from the ceiling (hanging objects) or the floor, and is stored as
/// a height above the cell floor. Fixtures sit at the centre of the lit part of the sprite.
fn place_scenery(cx: &mut Ctx, level: &mut Level, polys: &[Poly]) {
    let Some(tex) = cx.tex.clone() else { return };
    let catalog = tex.scenery(cx.raw.data_version == 0);
    cx.rep.catalog = Some(catalog.clone());
    let mut sprites: Vec<Rc<SpriteImage>> = Vec::new();
    for o in cx.raw.objects.iter().filter(|o| o.otype == OBJ_SCENERY) {
        let Some(ty) = catalog.get(o.index) else {
            cx.rep.bump("scenery_unknown_type");
            continue;
        };
        if o.flags & OBJ_INVISIBLE != 0 {
            cx.rep.bump("scenery_invisible_skipped");
            continue;
        }
        let (x, y) = (o.x as i64, -(o.y as i64));
        let hint = usize::try_from(o.polygon).ok().and_then(|p| polys.get(p)).filter(|p| p.ok).map(|p| p.cell as usize);
        let cell = match hint.filter(|&c| inside(level, c, x, y)) {
            Some(c) => c,
            None => match (0..level.cells.len()).find(|&c| inside(level, c, x, y)) {
                Some(c) => c,
                None => {
                    cx.rep.bump("scenery_outside_cells");
                    continue;
                }
            },
        };
        let (px, py) = nudge_inside(level, cell, x, y).unwrap_or((x, y));
        let c = &level.cells[cell];
        let height = (c.ceil_h - c.floor_h) as i64;
        let hanging = o.flags & OBJ_HANGING != 0;
        let z = if hanging { height + o.z as i64 } else { o.z as i64 };
        let facing = -(o.facing.rem_euclid(512) as f32) * std::f32::consts::TAU / 512.0;
        let u = cx.rep.scenery_used.entry(o.index).or_insert((0, 0));
        u.0 += 1;
        u.1 += hanging as usize;
        if let Some(sp) = &ty.sprite {
            if !sprites.iter().any(|s| s.name == sp.name) {
                sprites.push(sp.clone());
            }
            level.props.push(Prop {
                cell: cell as u32,
                pos: [px as i32, py as i32, z.clamp(i32::MIN as i64, i32::MAX as i64) as i32],
                facing,
                sprite: Some(sp.path.clone()),
                extent: Some(ty.extent),
            });
        }
        if let Some(kind) = ty.fixture_kind(hanging) {
            let lamp = ty.lamp.as_ref().expect("kind implies lamp");
            let [_, _, bottom, top] = ty.extent;
            let lit = z as f32 + (top - lamp.y_frac * (top - bottom)) * 1024.0;
            // Keep the light point inside the room, at least its own radius off floor and ceiling.
            let room = height.max(0);
            let margin = ((lamp.radius * 1024.0) as i64).max(16).min(room / 2);
            let h = (lit.round() as i64).clamp(margin, room - margin) as i32;
            let light = if hanging { c.ceiling.light } else { c.floor.light };
            level.fixtures.push(Fixture {
                cell: cell as u32,
                pos: [px as i32, py as i32, h],
                kind: kind.to_string(),
                color: lamp.color,
                intensity: lamp.intensity,
                radius: lamp.radius,
                light,
            });
        }
    }
    cx.rep.sprites = sprites;
}

/// Verify the spawn sits inside its cell (used by the sanity check).
pub fn spawn_inside(level: &Level, s: &Spawn) -> bool {
    (s.cell as usize) < level.cells.len() && inside(level, s.cell as usize, s.pos[0] as i64, s.pos[1] as i64)
}
