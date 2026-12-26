//! Raw level records -> native `sl_map::Level`.
//!
//! Coordinates: the source has +Y pointing down the page; we negate Y so the result keeps the
//! original handedness under the native "+Y forward" convention. Polygons come out
//! counter-clockwise, with edge data permuted to match when a polygon has to be reversed.

use crate::raw::{Layer, RawLevel, RawLight, RawMedia, RawObject, RawPlat, RawPoly, RawSide, LINE_SOLID, NONE, SIDE_PANEL, UNONE};
use crate::scenery::{Catalog, SpriteImage};
use crate::tex::{Orient, Rendered, TexKey, TextureSource};
use sl_map::{
    Cell, Edge, Fixture, Level, Light, LightAnim, LightAnimKind, Material, Medium, Platform, Prop, Spawn, Surface,
    SurfaceMode, Switch, SwitchKind, Trigger, TriggerEffect, FORMAT_VERSION,
};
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
        self.bump_by(key, 1);
    }

    fn bump_by(&mut self, key: &'static str, n: usize) {
        if n > 0 {
            *self.counts.entry(key).or_default() += n;
        }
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
const POLY_IS_TELEPORTER: i16 = 10;
const OBJ_PLAYER: i16 = 3;

const LANDSCAPE_XFERS: [i16; 2] = [9, 21];

#[derive(Default)]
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
        self.get(&name.clone(), || Material { name, color, ..Default::default() })
    }
}

/// Where a surface sits, which decides how its texture is oriented.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Floor,
    Wall { cutout: bool },
}

pub(crate) const WORLD: i32 = 1024;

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

fn unordered<T: Ord + Copy>(a: T, b: T) -> [T; 2] {
    [a.min(b), a.max(b)]
}

impl Ctx<'_> {
    fn light_id(&self, idx: i16) -> Option<u32> {
        usize::try_from(idx).is_ok_and(|i| i < self.raw.lights.len()).then_some(idx as u32)
    }

    fn light(&mut self, idx: i16) -> Option<u32> {
        let light = self.light_id(idx);
        if light.is_none() && idx != NONE {
            self.rep.bump("light_index_out_of_range");
        }
        light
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
        let [x, y] = raw;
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

    fn wall_surface(&mut self, l: Layer, cutout: bool) -> Surface {
        self.surface(l.tex.texture, [l.tex.x0, l.tex.y0], l.light, l.xfer, Place::Wall { cutout })
    }

    /// Primary texture, falling back to the secondary if the primary is unset.
    fn primary(&mut self, s: &RawSide) -> Surface {
        let unset = s.primary.texture == UNONE && s.secondary.texture != UNONE;
        self.wall_surface(if unset { s.secondary() } else { s.primary() }, false)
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
            if let Some(layer) = [s.primary(), s.secondary(), s.transparent()].into_iter().find(|l| !blank(l.tex.texture)) {
                let found = self.wall_surface(layer, false);
                self.layers.push((at, found));
                break;
            }
        }
        main
    }

    /// An upper or lower piece of a portal edge. The source only textures what is visible at the
    /// stored heights, but platforms move, so an untextured piece borrows from the same side, then
    /// from the opposite face of the line.
    fn piece(&mut self, s: &RawSide, opposite: Option<RawSide>, want_secondary: bool) -> Surface {
        let own = if want_secondary { s.secondary() } else { s.primary() };
        if own.tex.texture != UNONE {
            return self.wall_surface(own, false);
        }
        let borrowed = std::iter::once(*s)
            .chain(opposite)
            .flat_map(|s| [s.primary(), s.secondary()])
            .find(|l| l.tex.texture != UNONE);
        match borrowed {
            Some(l) => {
                self.rep.bump("piece_borrowed_texture");
                self.wall_surface(l, false)
            }
            None => self.none_surface(),
        }
    }

    /// Last resort for portal pieces still on `tex_none`: the cell's most common wall material.
    fn fill_untextured(&mut self, edges: &mut [Edge]) {
        let Some(&none) = self.mats.by_key.get("tex_none") else { return };
        let Some(look) = commonest(&*edges, none) else { return };
        self.rep.bump_by("piece_filled_from_cell", fill_pieces(edges, none, look));
    }

    /// Cells whose every edge is a portal have nothing to copy from; use their neighbours.
    fn fill_from_neighbours(&mut self, cells: &mut [Cell]) {
        let Some(&none) = self.mats.by_key.get("tex_none") else { return };
        for ci in 0..cells.len() {
            let has_none = cells[ci].edges.iter().any(|e| {
                e.neighbor.is_some() && [&e.upper, &e.lower].into_iter().flatten().any(|sf| sf.material == none)
            });
            if !has_none {
                continue;
            }
            let around = cells[ci].edges.iter().filter_map(|e| e.neighbor).flat_map(|nb| &cells[nb as usize].edges);
            let Some(look) = commonest(around, none) else { continue };
            self.rep.bump_by("piece_filled_from_neighbours", fill_pieces(&mut cells[ci].edges, none, look));
        }
    }

    fn none_surface(&mut self) -> Surface {
        self.surface(UNONE, [0, 0], NONE, 0, Place::Wall { cutout: false })
    }
}

/// What a surface shows apart from the offset: material, light and mode.
type Look = (u32, Option<u32>, SurfaceMode);

/// Gives the upper and lower pieces of `edges` with material `none` the look given; returns how
/// many there were.
fn fill_pieces(edges: &mut [Edge], none: u32, (material, light, mode): Look) -> usize {
    let mut n = 0;
    for e in edges.iter_mut().filter(|e| e.neighbor.is_some()) {
        for sf in [&mut e.upper, &mut e.lower].into_iter().flatten().filter(|sf| sf.material == none) {
            (sf.material, sf.light, sf.mode) = (material, light, mode);
            n += 1;
        }
    }
    n
}

/// The most common wall material (other than `none`) and light on `edges`, with the mode those
/// surfaces mostly have: a sky panorama must not end up stretched over a wall as a plain texture.
fn commonest<'a>(edges: impl IntoIterator<Item = &'a Edge>, none: u32) -> Option<Look> {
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

/// Flags and speed for a platform polygon the level has no record for: a slow door that closes
/// from both ends.
const DEFAULT_PLATFORM: (u32, i16) =
    (PF_FLOOR_TO_CEILING | PF_INITIALLY_EXTENDED | PF_IS_DOOR | PF_FROM_FLOOR | PF_FROM_CEILING, 17);

#[derive(Clone, Copy)]
struct Poly {
    /// The cell this polygon becomes; `None` if it is skipped.
    cell: Option<u32>,
    /// Reverse the vertex order to make it counter-clockwise.
    reverse: bool,
}

/// The cell of polygon `index`, if that names a converted polygon.
fn cell_of(polys: &[Poly], index: i16) -> Option<u32> {
    polys.get(usize::try_from(index).ok()?)?.cell
}

/// Validates each polygon's indices, winding and convexity, and numbers the cells.
fn check_polys(raw: &RawLevel, rep: &mut Report) -> Vec<Poly> {
    let mut next = 0;
    let mut polys = Vec::with_capacity(raw.polys.len());
    for (pi, p) in raw.polys.iter().enumerate() {
        polys.push(match check_poly(raw, p) {
            Ok(reverse) => {
                next += 1;
                Poly { cell: Some(next - 1), reverse }
            }
            Err(why) => {
                rep.skipped.push((pi, why));
                Poly { cell: None, reverse: false }
            }
        });
    }
    polys
}

/// The endpoints of edge `e` of a polygon, in its stored direction.
fn edge_ends(p: &RawPoly, e: usize) -> [i16; 2] {
    [p.ep[e], p.ep[(e + 1) % p.nverts as usize]]
}

/// Which polygons and lines meet at the edges of the convertible polygons. Edges are matched by
/// endpoint pair; the stored line indexes are only trusted when they agree with the endpoints (a
/// few shipped maps have polygons whose line lists are scrambled).
struct Topology {
    /// Polygons using each (unordered) endpoint pair.
    users: HashMap<[i16; 2], Vec<usize>>,
    /// Line index per polygon and edge.
    lines: Vec<[Option<usize>; 8]>,
}

impl Topology {
    fn new(raw: &RawLevel, polys: &[Poly], rep: &mut Report) -> Topology {
        let mut by_pair: HashMap<[i16; 2], usize> = HashMap::new();
        for (li, l) in raw.lines.iter().enumerate() {
            by_pair.entry(unordered(l.ep[0], l.ep[1])).or_insert(li);
        }
        let mut users: HashMap<[i16; 2], Vec<usize>> = HashMap::new();
        let mut lines = vec![[None; 8]; polys.len()];
        for (pi, p) in raw.polys.iter().enumerate().filter(|(i, _)| polys[*i].cell.is_some()) {
            for e in 0..p.nverts as usize {
                let [a, b] = edge_ends(p, e);
                let key = unordered(a, b);
                users.entry(key).or_default().push(pi);
                let stored = usize::try_from(p.lines[e])
                    .ok()
                    .filter(|&li| raw.lines.get(li).is_some_and(|l| unordered(l.ep[0], l.ep[1]) == key));
                lines[pi][e] = stored.or_else(|| {
                    rep.bump("edge_line_index_disagrees_with_endpoints");
                    by_pair.get(&key).copied()
                });
            }
        }
        Topology { users, lines }
    }

    /// The other polygons on edge `e` of (convertible) polygon `pi`.
    fn across(&self, raw: &RawLevel, pi: usize, e: usize) -> impl Iterator<Item = usize> {
        let [a, b] = edge_ends(&raw.polys[pi], e);
        self.users[&unordered(a, b)].iter().copied().filter(move |&q| q != pi)
    }

    /// The other polygons on any edge of (convertible) polygon `pi`.
    fn adjacent(&self, raw: &RawLevel, pi: usize) -> impl Iterator<Item = usize> {
        (0..raw.polys[pi].nverts as usize).flat_map(move |e| self.across(raw, pi, e))
    }

    /// The polygon that edge `e` of polygon `pi` opens to.
    fn neighbor(&self, cx: &mut Ctx, pi: usize, e: usize) -> Option<usize> {
        let mut others = self.across(cx.raw, pi, e);
        let first = others.next()?;
        if others.next().is_some() {
            cx.rep.bump("edge_shared_by_3_or_more");
            return None;
        }
        Some(first)
    }
}

fn convert_light(l: &RawLight) -> Light {
    let differs = (l.rest - l.alt).abs() > 1e-3;
    // The loaded look is the initial state; flipping goes to the other state's intensity.
    let anim = (l.anim != 0 && differs && l.initially_active).then(|| LightAnim {
        kind: match l.anim {
            1 => LightAnimKind::Smooth,
            2 => LightAnimKind::Blink,
            _ => LightAnimKind::Flicker,
        },
        alt_intensity: l.alt,
        period: l.period_ticks.max(3) as f32 / TICKS_PER_SECOND as f32,
        phase: 0.0,
    });
    Light {
        intensity: l.rest,
        color: [1.0; 3],
        anim,
        channel: l.tag.max(0) as u32,
        flip_to: differs.then_some(l.alt),
        starts_off: !l.initially_active,
    }
}

fn convert_medium(m: &RawMedia, lights: &[RawLight]) -> Medium {
    let height = match usize::try_from(m.light_index).ok().and_then(|i| lights.get(i)) {
        Some(l) => (m.low as f32 + (m.high as f32 - m.low as f32) * l.rest).round() as i32,
        None => m.height as i32,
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
}

/// Tag for the polygon types that mean something to the source game.
fn poly_tag(ptype: i16) -> Option<&'static str> {
    Some(match ptype {
        1 => "item_impassable",
        2 => "monster_impassable",
        3 => "hill",
        4 => "base",
        6 => "light_on_trigger",
        7 => "platform_trigger",
        8 => "light_off_trigger",
        9 => "platform_off_trigger",
        10 => "teleporter",
        11 => "zone_border",
        12 => "goal",
        13..=15 => "monster_trigger",
        16 => "item_trigger",
        17 => "must_be_explored",
        18 => "exit",
        19 => "minor_ouch",
        20 => "major_ouch",
        21..=23 => "glue",
        _ => return None,
    })
}

/// Edge `e` of polygon `pi`, in the stored direction. `at` is the edge's cell and native vertices.
fn convert_edge(cx: &mut Ctx, topo: &Topology, polys: &[Poly], pi: usize, e: usize, at: (usize, [u32; 2])) -> Edge {
    let raw = cx.raw;
    let ends = edge_ends(&raw.polys[pi], e);
    let line = topo.lines[pi][e].map(|li| &raw.lines[li]);
    let side_at = |index: i16| usize::try_from(index).ok().and_then(|i| raw.sides.get(i)).copied();
    // The side facing this polygon (the clockwise one if the edge runs with the line), and the
    // other face of the line.
    let (side, opposite) = match line {
        Some(l) if l.ep == ends => (side_at(l.cw_side), side_at(l.ccw_side)),
        Some(l) => (side_at(l.ccw_side), side_at(l.cw_side)),
        None => (None, None),
    };
    if side.is_none() {
        cx.rep.bump("edges_without_side");
    }
    let neighbor = topo.neighbor(cx, pi, e).and_then(|q| polys[q].cell);
    let [a, b] = ends.map(|ep| raw.points[ep as usize]);
    cx.edge_len = (a[0] as f64 - b[0] as f64).hypot(a[1] as f64 - b[1] as f64);
    cx.edge_mirrored = polys[pi].reverse == cx.legacy_mirrored_walls;

    let mut edge = Edge { neighbor, ..Default::default() };
    match (neighbor, side) {
        (None, Some(s)) => edge.wall = Some(cx.solid(&s, opposite, at)),
        (None, None) => edge.wall = Some(cx.none_surface()),
        (Some(_), Some(s)) => {
            edge.upper = Some(cx.piece(&s, opposite, s.stype == 2));
            edge.lower = Some(cx.piece(&s, opposite, s.stype == 4));
            if s.transparent.texture != UNONE {
                edge.wall = Some(cx.wall_surface(s.transparent(), true));
            }
        }
        (Some(_), None) => {
            edge.upper = Some(cx.none_surface());
            edge.lower = Some(cx.none_surface());
        }
    }
    // A solid line that is also a portal with a transparent side (window, forcefield):
    // see-through but not walkable.
    let transparent = [side, opposite].iter().flatten().any(|s| s.transparent.texture != UNONE);
    if neighbor.is_some() && transparent && line.is_some_and(|l| l.flags & LINE_SOLID != 0) {
        edge.blocks = true;
        cx.rep.bump("blocking_portal_edges");
    }
    edge.switch = side.and_then(|s| switch_for(cx, &s, polys));
    edge
}

/// The cell for polygon `pi`, which becomes number `index`; `verts` are its native vertices in
/// the stored order.
fn convert_cell(cx: &mut Ctx, topo: &Topology, polys: &[Poly], pi: usize, index: usize, mut verts: Vec<u32>, opts: &Options) -> Cell {
    let p = &cx.raw.polys[pi];
    let n = verts.len();
    let mut edges: Vec<Edge> =
        (0..n).map(|e| convert_edge(cx, topo, polys, pi, e, (index, unordered(verts[e], verts[(e + 1) % n])))).collect();
    cx.fill_untextured(&mut edges);

    // Heights and platform.
    let (mut floor_h, mut ceil_h) = (p.floor_h as i32, p.ceil_h as i32);
    let mut platform = None;
    if p.ptype == POLY_IS_PLATFORM {
        match platform_for(cx, pi, p, topo, opts) {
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

    let medium = usize::try_from(p.media_index).is_ok_and(|i| i < cx.raw.media.len()).then_some(p.media_index as u32);
    if p.media_index >= 0 && medium.is_none() {
        cx.rep.bump("media_index_out_of_range");
    }
    let floor = cx.surface(p.floor_tex, p.floor_origin, p.floor_light, p.floor_xfer, Place::Floor);
    let ceiling = cx.surface(p.ceil_tex, p.ceil_origin, p.ceil_light, p.ceil_xfer, Place::Floor);
    if polys[pi].reverse {
        cx.rep.bump("polygons_reversed_to_ccw");
        // Edge k of the reversed polygon runs v[n-1-k] -> v[n-2-k], the old edge n-2-k.
        verts.reverse();
        edges.reverse();
        edges.rotate_left(1);
    }
    // Distinct source endpoints at one position share a native vertex, which can leave a vertex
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
    tags.extend(poly_tag(p.ptype).map(String::from));
    let mut teleport = None;
    if p.ptype == POLY_IS_TELEPORTER {
        // Destination is a polygon index; anything else (negative: another level) is an exit.
        match usize::try_from(p.permutation).ok().and_then(|d| polys.get(d)) {
            Some(d) => {
                teleport = d.cell;
                cx.rep.bump(if teleport.is_some() { "teleporter" } else { "teleporter_destination_skipped" });
            }
            None => {
                tags.push("exit".to_string());
                cx.rep.bump("teleporter_exit");
            }
        }
    }
    let trigger = trigger_for(cx, p, polys);
    Cell { verts, edges, floor_h, ceil_h, floor, ceiling, medium, platform, teleport, trigger, tags }
}

pub fn convert(raw: &RawLevel, opts: &Options) -> (Level, Report) {
    let mut cx = Ctx {
        raw,
        mats: Materials::default(),
        rep: Report::default(),
        tex: opts.textures.clone(),
        edge_len: 0.0,
        edge_mirrored: false,
        legacy_mirrored_walls: opts.legacy_mirrored_walls,
        layers: Vec::new(),
        cur: raw.polys.iter().map(|p| (p.floor_h as i32, p.ceil_h as i32)).collect(),
    };
    let polys = check_polys(raw, &mut cx.rep);
    let topo = Topology::new(raw, &polys, &mut cx.rep);

    // Vertices actually used, compacted; distinct endpoints at identical coordinates share one.
    let mut vertex_ids: HashMap<[i32; 2], u32> = HashMap::new();
    let mut vertices: Vec<[i32; 2]> = Vec::new();
    let mut cells: Vec<Cell> = Vec::new();
    for (pi, p) in raw.polys.iter().enumerate().filter(|(i, _)| polys[*i].cell.is_some()) {
        let verts = p.ep[..p.nverts as usize]
            .iter()
            .map(|&ep| {
                let [x, y] = raw.points[ep as usize];
                let pos = [x as i32, -(y as i32)];
                *vertex_ids.entry(pos).or_insert_with(|| {
                    vertices.push(pos);
                    (vertices.len() - 1) as u32
                })
            })
            .collect();
        cells.push(convert_cell(&mut cx, &topo, &polys, pi, cells.len(), verts, opts));
    }
    cx.fill_from_neighbours(&mut cells);
    resolve_operation(&mut cells, &mut cx.rep);

    let mut level = Level {
        version: FORMAT_VERSION,
        name: if raw.name.is_empty() { "imported".to_string() } else { raw.name.clone() },
        vertices,
        cells,
        materials: Vec::new(),
        lights: raw.lights.iter().map(convert_light).collect(),
        media: raw.media.iter().map(|m| convert_medium(m, &raw.lights)).collect(),
        spawns: Vec::new(),
        fixtures: Vec::new(),
        props: Vec::new(),
    };
    level.spawns.extend(make_spawn(&mut cx, &level, &polys));
    place_scenery(&mut cx, &mut level, &polys);
    level.materials = std::mem::take(&mut cx.mats.list);
    if cx.tex.is_some() {
        finish_textures(&mut cx, &mut level);
    }
    (level, cx.rep)
}

/// Records how the map uses its textures, then gives the surfaces it leaves bare one.
fn finish_textures(cx: &mut Ctx, level: &mut Level) {
    // Borrowed surfaces say nothing about what a texture is, so count uses before them.
    cx.rep.usage = crate::material::usage(level);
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
    cx.rep.bump_by("untextured_surfaces_borrowed", filled);
    cx.rep.bump_by("untextured_middles_removed", removed);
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
fn switch_for(cx: &mut Ctx, s: &RawSide, polys: &[Poly]) -> Option<Switch> {
    if s.flags & SIDE_PANEL == 0 {
        return None;
    }
    let perm = s.panel_perm;
    let table: &[u8] = if cx.raw.data_version == 0 { &M1_PANEL_CLASS } else { &PANEL_CLASS };
    let (kind, name, target) = match usize::try_from(s.panel_type).ok().and_then(|t| table.get(t)) {
        Some(0..=3) => (SwitchKind::Recharger, "switches_recharger", Ok(0)),
        Some(4) => (SwitchKind::Light, "switches_light", cx.light_id(perm).ok_or("switch_light_target_invalid")),
        Some(5) => (SwitchKind::Platform, "switches_platform", cell_of(polys, perm).ok_or("switch_platform_target_invalid")),
        Some(6) => (SwitchKind::Channel, "switches_channel", if perm > 0 { Ok(perm as u32) } else { Err("switch_channel_zero") }),
        Some(8) => (SwitchKind::Terminal, "switches_terminal", Ok(0)),
        _ => (SwitchKind::Other, "switches_other", Ok(0)),
    };
    cx.rep.bump(target.err().unwrap_or(name));
    Some(Switch { kind, target: target.ok()? })
}

/// Trigger polygons: types 7/9 name the platform polygon to start/stop, 6/8 the light to
/// switch on/off (all through the polygon's permutation).
fn trigger_for(cx: &mut Ctx, p: &RawPoly, polys: &[Poly]) -> Option<Trigger> {
    let (effect, light, name) = match p.ptype {
        6 => (TriggerEffect::LightOn, true, "triggers_light_on"),
        7 => (TriggerEffect::PlatformOn, false, "triggers_platform_on"),
        8 => (TriggerEffect::LightOff, true, "triggers_light_off"),
        9 => (TriggerEffect::PlatformOff, false, "triggers_platform_off"),
        _ => return None,
    };
    if p.permutation < 0 {
        return None;
    }
    let target = if light { cx.light_id(p.permutation) } else { cell_of(polys, p.permutation) };
    cx.rep.bump(if target.is_some() { name } else { "trigger_target_invalid" });
    Some(Trigger { effect, target: target? })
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
    // Data stays as authored; the sim's Explore rules keep unoperated platforms usable.
    for (c, operated) in cells.iter().zip(operated) {
        if c.platform.as_ref().is_some_and(|p| !p.auto) {
            rep.bump(if operated { "platform_needs_switch_or_trigger" } else { "platform_unoperated_by_anything" });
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

/// The heights a platform's floor and ceiling move between.
#[derive(Clone, Copy)]
struct Extents {
    min_floor: i32,
    max_floor: i32,
    min_ceil: i32,
    max_ceil: i32,
}

/// Same procedure as the engine, which sets platforms up in polygon order: `adjacent` platforms
/// that come earlier already stand in their initial state in `cur`.
fn platform_extents(p: &RawPoly, flags: u32, user_min: i16, user_max: i16, cur: &[(i32, i32)], adjacent: impl Iterator<Item = usize>) -> Extents {
    let (fh, ch) = (p.floor_h as i32, p.ceil_h as i32);
    let (mut lo_f, mut hi_f, mut lo_c, mut hi_c) = (fh, fh, ch, ch);
    for qi in adjacent {
        let (qf, qc) = cur[qi];
        lo_f = lo_f.min(qf);
        hi_f = hi_f.max(qf);
        lo_c = lo_c.min(qc);
        hi_c = hi_c.max(qc);
    }
    let floor_to_ceiling = flags & PF_FLOOR_TO_CEILING != 0;
    if floor_to_ceiling {
        hi_f = hi_f.max(ch);
        lo_c = lo_c.min(fh);
    }
    let native_heights = flags & PF_NATIVE_HEIGHTS != 0;
    let user = |v: i16, d: i32| if v == NONE { d } else { v as i32 };
    match (flags & PF_FROM_FLOOR != 0, flags & PF_FROM_CEILING != 0) {
        (true, true) => {
            let (min_floor, max_ceil) = (user(user_min, lo_f), user(user_max, hi_c));
            let middle = (min_floor + max_ceil) / 2;
            Extents { min_floor, max_floor: middle, min_ceil: middle, max_ceil }
        }
        (true, false) => {
            if native_heights {
                *(if fh < lo_f || floor_to_ceiling { &mut lo_f } else { &mut hi_f }) = fh;
            }
            Extents { min_floor: user(user_min, lo_f), max_floor: user(user_max, hi_f), min_ceil: ch, max_ceil: ch }
        }
        _ => {
            if native_heights {
                *(if ch > hi_c || floor_to_ceiling { &mut hi_c } else { &mut lo_c }) = ch;
            }
            Extents { min_floor: fh, max_floor: fh, min_ceil: user(user_min, lo_c), max_ceil: user(user_max, hi_c) }
        }
    }
}

/// Rest floor/ceiling plus the moving-part description for a platform polygon.
fn platform_for(cx: &mut Ctx, pi: usize, p: &RawPoly, topo: &Topology, opts: &Options) -> Option<(i32, i32, Platform)> {
    let raw = cx.raw;
    let rec: Option<&RawPlat> = raw.plats.iter().find(|r| usize::try_from(r.polygon) == Ok(pi));
    if rec.is_none() {
        cx.rep.bump("platform_without_record_defaulted");
    }
    let (mut flags, speed) = rec.map_or(DEFAULT_PLATFORM, |r| (r.flags, r.speed));
    if raw.data_version == 0 && rec.is_some_and(|r| matches!(r.ptype, 0 | 3)) {
        flags |= PF_IS_DOOR;
    }
    let (fh, ch) = (p.floor_h as i32, p.ceil_h as i32);
    let from_floor = flags & PF_FROM_FLOOR != 0;
    let from_ceil = flags & PF_FROM_CEILING != 0;
    if !from_floor && !from_ceil {
        return None;
    }
    let extended = flags & PF_INITIALLY_EXTENDED != 0;
    let ext = match rec.and_then(|r| r.extents) {
        // Shipped maps store the extents the engine computed.
        Some(e) => {
            let [min_floor, max_floor, min_ceil, max_ceil] = e.map(i32::from);
            Extents { min_floor, max_floor, min_ceil, max_ceil }
        }
        None => {
            let (user_min, user_max) = rec.map_or((NONE, NONE), |r| (r.min_height, r.max_height));
            platform_extents(p, flags, user_min, user_max, &cx.cur, topo.adjacent(raw, pi))
        }
    };
    // The two end states. "Extended" is closed for doors; for lifts it is the raised floor.
    let out = (if from_floor { ext.max_floor } else { fh }, if from_ceil { ext.min_ceil } else { ch });
    let back = (if from_floor { ext.min_floor } else { fh }, if from_ceil { ext.max_ceil } else { ch });
    // Initial state in the engine, which later platforms see as their neighbour.
    cx.cur[pi] = if extended { out } else { back };

    let is_door = flags & PF_IS_DOOR != 0;
    let mut swapped = false;
    let (mut rest, mut other) = if extended && (!is_door || opts.closed_doors) { (out, back) } else { (back, out) };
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
        auto: flags & PF_PLAYER_CONTROLLABLE != 0,
        start_active: flags & PF_INITIALLY_ACTIVE != 0,
        channel: rec.map_or(0, |r| r.tag.max(0) as u32),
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

/// The cell to place an object at (x, y) in: `hint` if the point is inside it, else the first
/// cell that contains the point.
fn cell_at(level: &Level, hint: Option<usize>, x: i64, y: i64) -> Option<usize> {
    hint.into_iter().chain(0..level.cells.len()).find(|&c| inside(level, c, x, y))
}

/// Native yaw (counter-clockwise, radians) for a source facing (clockwise, 512 to the turn).
fn yaw_of(o: &RawObject) -> f32 {
    -(o.facing.rem_euclid(512) as f32) * std::f32::consts::TAU / 512.0
}

fn make_spawn(cx: &mut Ctx, level: &Level, polys: &[Poly]) -> Option<Spawn> {
    if level.cells.is_empty() {
        return None;
    }
    let (x, y, yaw, hint) = match cx.raw.objects.iter().find(|o| o.otype == OBJ_PLAYER) {
        Some(o) => (
            o.x as i64,
            -(o.y as i64),
            yaw_of(o),
            cell_of(polys, o.polygon).map(|c| c as usize),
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
    let found = cell_at(level, hint, x, y);
    if found.is_none() {
        cx.rep.bump("spawn_not_inside_any_cell");
    } else if found != hint {
        cx.rep.bump("spawn_cell_corrected");
    }
    let cell = found.or(hint).unwrap_or(0);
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
        let Some(cell) = cell_at(level, cell_of(polys, o.polygon).map(|c| c as usize), x, y) else {
            cx.rep.bump("scenery_outside_cells");
            continue;
        };
        let (px, py) = nudge_inside(level, cell, x, y).unwrap_or((x, y));
        let c = &level.cells[cell];
        let height = (c.ceil_h - c.floor_h) as i64;
        let hanging = o.flags & OBJ_HANGING != 0;
        let z = if hanging { height + o.z as i64 } else { o.z as i64 };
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
                facing: yaw_of(o),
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
