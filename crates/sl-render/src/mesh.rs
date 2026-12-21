//! CPU-side conversion of an `sl_map::Level` into one vertex/index list with an index range per
//! cell. Pure data, no GPU types, so it can be tested and reused (e.g. by capture tools).
//!
//! Lighting and albedo stay separate: a vertex carries its material's flat colour, emissive,
//! texture layer and light id; the shader combines them (so lights can animate and textures can
//! be toggled without rebuilding the mesh). UVs follow the texture contract in AGENTS.md, in
//! texture repeats (1 repeat = 1024 map units).

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use sl_map::{Cell, CellId, Level, Surface, SurfaceMode, UNITS};

/// Colour used when a surface is missing or names a material that does not exist.
const FALLBACK_COLOR: [f32; 3] = [0.8, 0.1, 0.8];

/// `Vertex::light` for surfaces with no light: full intensity, white.
pub const NO_LIGHT: u32 = u32::MAX;
/// `Vertex::info` layer bits value for "no texture".
pub const NO_LAYER: u32 = 0xFFFF;
pub const INFO_LAYER_MASK: u32 = 0xFFFF;
pub const INFO_MODE_SHIFT: u32 = 16;
pub const MODE_NORMAL: u32 = 0;
pub const MODE_SKY: u32 = 1;
pub const MODE_ANIMATED: u32 = 2;
/// Liquid surface (transparent pass only); `Vertex::pbr` holds the [`LIQUIDS`] index.
pub const MODE_LIQUID: u32 = 3;
/// Alpha-tested see-through surface (the middle `wall` of a portal edge).
pub const INFO_ALPHA_TEST: u32 = 1 << 18;
/// Set on the opaque copy of a blended surface (glass, translucent texture): the opaque pass
/// skips it while the transparent pass is on, which draws the copy in `CellMesh::glass`.
pub const INFO_BLEND: u32 = 1 << 19;

/// `Medium.kind` names in the order the shader indexes them; anything else is [`LIQUIDS`]`.len()`.
pub const LIQUIDS: [&str; 5] = ["water", "lava", "sewage", "goo", "jjaro"];

/// Index of a medium kind in [`LIQUIDS`] (unknown kinds get `LIQUIDS.len()`).
pub fn liquid_index(kind: &str) -> u32 {
    LIQUIDS.iter().position(|&k| k == kind).unwrap_or(LIQUIDS.len()) as u32
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    /// World units, (x, h, -y).
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// Texture coordinates in repeats, per the texture contract.
    pub uv: [f32; 2],
    /// Material flat colour, linear RGB (albedo when textures are off or missing).
    pub color: [f32; 3],
    /// Material emissive multiplier, linear RGB.
    pub emissive: [f32; 3],
    /// Index into `Level::lights`, or [`NO_LIGHT`].
    pub light: u32,
    /// Bits 0..16 texture layer ([`NO_LAYER`] = none), 16..18 surface mode, bit 18 alpha test.
    pub info: u32,
    /// Owning cell, for cell-ID captures and debugging.
    pub cell: u32,
    /// Tangent frame for normal maps: xyz is the world direction of +u, w the sign such that
    /// the +v direction (down the image) is `cross(normal, tangent) * w`.
    pub tangent: [f32; 4],
    /// Material shading parameters, see [`pack_pbr`].
    pub pbr: u32,
    /// Index into `Level::materials` (`u32::MAX` if none), for captures.
    pub material: u32,
    /// Lightmap texel coordinates (atlas texels, not normalised) for ray-traced lighting, set by
    /// `gi::Atlas::assign`; negative when the polygon has no lightmap chart.
    pub lm: [f32; 2],
}

/// One planar polygon of the mesh (a fan of `count - 2` triangles).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Poly {
    /// First vertex in `LevelMesh::vertices`; the polygon's vertices are consecutive.
    pub first: u32,
    pub count: u32,
    /// First index in `LevelMesh::indices` (3 * (count - 2) indices follow).
    pub first_index: u32,
    pub normal: Vec3,
    pub cell: CellId,
    /// Stable identity across geometry refreshes: see [`poly_key`].
    pub key: u64,
}

/// Key of a polygon: cell, [`SurfaceKind`] (or 6 glass copy, 7 liquid), edge, facing.
pub fn poly_key(cell: CellId, kind: u32, edge: u32, down: bool) -> u64 {
    (cell as u64) << 32 | (kind as u64) << 24 | ((edge as u64) & 0x7f_ffff) << 1 | down as u64
}

/// Kind names in `Material.kind`, in the order the shader indexes them (0 = unknown / other).
pub const KINDS: [&str; 9] = ["other", "bare_metal", "painted_metal", "stone", "concrete", "organic", "glass", "liquid", "screen"];

/// `Vertex::pbr` bit set when the material carries any of kind / roughness / metalness.
pub const PBR_PRESENT: u32 = 1 << 20;

/// Pack a material's optional shading fields: bits 0..8 roughness, 8..16 metalness, 16..20
/// kind index in [`KINDS`], bit 20 [`PBR_PRESENT`]. Missing roughness defaults to 0.8 and
/// missing metalness to 0 (a dull dielectric, close to the classic look).
pub fn pack_pbr(m: &sl_map::Material) -> u32 {
    let present = m.kind.is_some() || m.roughness.is_some() || m.metalness.is_some();
    let r = (m.roughness.unwrap_or(0.8).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let mt = (m.metalness.unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let k = m.kind.as_deref().and_then(|k| KINDS.iter().position(|&n| n == k)).unwrap_or(0) as u32;
    r | (mt << 8) | (k << 16) | if present { PBR_PRESENT } else { 0 }
}

/// What kind of surface a quad came from. Kept per cell for tests and tooling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceKind {
    Floor,
    Ceiling,
    Wall,
    Upper,
    Lower,
    /// See-through middle of a portal edge (grating, glass).
    Middle,
}

#[derive(Debug, Clone, Default)]
pub struct CellMesh {
    /// Range into `LevelMesh::indices`: opaque and alpha-tested geometry.
    pub indices: Range<u32>,
    /// Blended see-through middles (glass, translucent textures), for the transparent pass.
    pub glass: Range<u32>,
    /// Liquid surface at the cell's medium height (one polygon facing up, one facing down), for
    /// the transparent pass. Empty when the cell has no medium or it is not between floor and
    /// ceiling.
    pub liquid: Range<u32>,
    /// (kind, edge index or u32::MAX for floor/ceiling) for each emitted polygon.
    pub parts: Vec<(SurfaceKind, u32)>,
}

#[derive(Debug, Clone, Default)]
pub struct LevelMesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub cells: Vec<CellMesh>,
    pub polys: Vec<Poly>,
}

/// Map (x, y, h) in map units to world (x, h, -y) in world units.
pub fn map_to_world(x: f64, y: f64, h: f64) -> Vec3 {
    let s = 1.0 / UNITS as f64;
    Vec3::new((x * s) as f32, (h * s) as f32, (-y * s) as f32)
}

/// World position back to map units (x, y, h).
pub fn world_to_map(p: Vec3) -> [f64; 3] {
    let s = UNITS as f64;
    [p.x as f64 * s, -p.z as f64 * s, p.y as f64 * s]
}

/// Linear colour of a surface lit by its static light: material colour times light intensity and
/// colour, plus emissive. For tools that want one flat colour per surface; the renderer itself
/// keeps these terms apart.
pub fn surface_color(level: &Level, surface: Option<&Surface>) -> [f32; 3] {
    let Some(s) = surface else { return FALLBACK_COLOR };
    let Some(mat) = level.materials.get(s.material as usize) else { return FALLBACK_COLOR };
    let (intensity, lcol) = match s.light.and_then(|l| level.lights.get(l as usize)) {
        Some(l) => (l.intensity, l.color),
        None => (1.0, [1.0; 3]),
    };
    std::array::from_fn(|i| mat.color[i] * intensity * lcol[i] + mat.emissive[i])
}

/// Per-surface vertex attributes other than position, normal and uv.
#[derive(Clone, Copy)]
struct Attr {
    pbr: u32,
    material: u32,
    color: [f32; 3],
    emissive: [f32; 3],
    light: u32,
    info: u32,
    offset: Vec2,
}

impl LevelMesh {
    /// Mesh with no textures (every surface uses its flat colour).
    pub fn build(level: &Level) -> LevelMesh {
        LevelMesh::build_textured(level, &[])
    }

    /// `material_layer[m]` is the texture array layer of material `m`, if it has one.
    pub fn build_textured(level: &Level, material_layer: &[Option<u32>]) -> LevelMesh {
        LevelMesh::build_with(level, material_layer, &[])
    }

    /// Like [`LevelMesh::build_textured`]; `translucent_layer[l]` says texture layer `l` has real
    /// partial alpha. Portal middles whose material is `kind: glass` or uses such a layer are
    /// blended: they get [`INFO_BLEND`] in the opaque range and a copy in `CellMesh::glass`.
    /// Opaque ranges come first in the index buffer and are the same as without blending.
    pub fn build_with(level: &Level, material_layer: &[Option<u32>], translucent_layer: &[bool]) -> LevelMesh {
        let blend: Vec<bool> = level
            .materials
            .iter()
            .enumerate()
            .map(|(i, mat)| {
                let layer = material_layer.get(i).copied().flatten();
                mat.kind.as_deref() == Some("glass") || layer.is_some_and(|l| translucent_layer.get(l as usize).copied().unwrap_or(false))
            })
            .collect();
        let mut m = LevelMesh::default();
        for (id, cell) in level.cells.iter().enumerate() {
            let start = m.indices.len() as u32;
            let mut parts = Vec::new();
            m.add_cell(level, material_layer, &blend, id as CellId, cell, &mut parts);
            let end = m.indices.len() as u32;
            m.cells.push(CellMesh { indices: start..end, glass: end..end, liquid: end..end, parts });
        }
        for (id, cell) in level.cells.iter().enumerate() {
            let start = m.indices.len() as u32;
            m.add_glass(level, material_layer, &blend, id as CellId, cell);
            let mid = m.indices.len() as u32;
            m.add_liquid(level, material_layer, id as CellId, cell);
            let end = m.indices.len() as u32;
            m.cells[id].glass = start..mid;
            m.cells[id].liquid = mid..end;
        }
        m
    }

    fn cell_points(level: &Level, cell: &Cell) -> Vec<Vec2> {
        cell.verts
            .iter()
            .map(|&v| {
                let [x, y] = level.vertices.get(v as usize).copied().unwrap_or([0, 0]);
                Vec2::new(x as f32, y as f32)
            })
            .collect()
    }

    /// Blended portal middles of `cell` (see [`LevelMesh::build_with`]), textured or not.
    fn add_glass(&mut self, level: &Level, layers: &[Option<u32>], blend: &[bool], id: CellId, cell: &Cell) {
        let pts = Self::cell_points(level, cell);
        let n = pts.len();
        if n < 3 {
            return;
        }
        for (i, edge) in cell.edges.iter().enumerate().take(n) {
            let (Some(nb), Some(s)) = (edge.neighbor.and_then(|nb| level.cells.get(nb as usize)), edge.wall.as_ref()) else { continue };
            if !blend.get(s.material as usize).copied().unwrap_or(false) {
                continue;
            }
            let (lo, hi) = cell.opening(nb);
            let at = Self::attr(level, layers, Some(s), true);
            self.wall(pts[i], pts[(i + 1) % n], lo as f64, hi as f64, &at, id, poly_key(id, 6, i as u32, false));
        }
    }

    /// Liquid surface of `cell` at its medium's height, facing up and down.
    fn add_liquid(&mut self, level: &Level, layers: &[Option<u32>], id: CellId, cell: &Cell) {
        let Some(med) = cell.medium.and_then(|m| level.media.get(m as usize)) else { return };
        if med.height <= cell.floor_h || med.height >= cell.ceil_h {
            return;
        }
        let pts = Self::cell_points(level, cell);
        if pts.len() < 3 {
            return;
        }
        let mat = med.material.and_then(|m| level.materials.get(m as usize).map(|mat| (m, mat)));
        let layer = med.material.and_then(|m| layers.get(m as usize).copied().flatten()).map_or(NO_LAYER, |l| l.min(NO_LAYER - 1));
        let at = Attr {
            pbr: liquid_index(&med.kind),
            material: mat.map_or(u32::MAX, |(m, _)| m),
            color: med.color,
            emissive: mat.map_or([0.0; 3], |(_, mat)| mat.emissive),
            light: cell.floor.light.filter(|&l| (l as usize) < level.lights.len()).unwrap_or(NO_LIGHT),
            info: layer | (MODE_LIQUID << INFO_MODE_SHIFT),
            offset: Vec2::ZERO,
        };
        let h = med.height as f64;
        let u = UNITS as f32;
        let ring: Vec<(Vec3, [f32; 2])> = pts.iter().map(|&p| (map_to_world(p.x as f64, p.y as f64, h), (p / u).to_array())).collect();
        self.polygon(&ring, Vec3::Y, [1.0, 0.0, 0.0, 1.0], &at, id, poly_key(id, 7, 0, false));
        let rev: Vec<(Vec3, [f32; 2])> = ring.iter().rev().copied().collect();
        self.polygon(&rev, -Vec3::Y, [1.0, 0.0, 0.0, -1.0], &at, id, poly_key(id, 7, 0, true));
    }

    pub fn cell_range(&self, id: CellId) -> Option<Range<u32>> {
        self.cells.get(id as usize).map(|c| c.indices.clone())
    }

    fn attr(level: &Level, layers: &[Option<u32>], s: Option<&Surface>, alpha_test: bool) -> Attr {
        let none = Attr { pbr: 0, material: u32::MAX, color: FALLBACK_COLOR, emissive: [0.0; 3], light: NO_LIGHT, info: NO_LAYER, offset: Vec2::ZERO };
        let Some(s) = s else { return none };
        let Some(mat) = level.materials.get(s.material as usize) else { return none };
        let layer = layers.get(s.material as usize).copied().flatten().map_or(NO_LAYER, |l| l.min(NO_LAYER - 1));
        let mode = match s.mode {
            SurfaceMode::Normal => MODE_NORMAL,
            SurfaceMode::Sky => MODE_SKY,
            SurfaceMode::Animated => MODE_ANIMATED,
        };
        let light = s.light.filter(|&l| (l as usize) < level.lights.len()).unwrap_or(NO_LIGHT);
        let info = layer | (mode << INFO_MODE_SHIFT) | if alpha_test { INFO_ALPHA_TEST } else { 0 };
        Attr { pbr: pack_pbr(mat), material: s.material, color: mat.color, emissive: mat.emissive, light, info, offset: Vec2::new(s.offset[0] as f32, s.offset[1] as f32) }
    }

    fn add_cell(&mut self, level: &Level, layers: &[Option<u32>], blend: &[bool], id: CellId, cell: &Cell, parts: &mut Vec<(SurfaceKind, u32)>) {
        let pts = Self::cell_points(level, cell);
        let n = pts.len();
        if n < 3 {
            return;
        }
        let (f, c) = (cell.floor_h as f64, cell.ceil_h as f64);
        let u = UNITS as f32;
        let flat_uv = |p: Vec2, at: &Attr| ((p + at.offset) / u).to_array();

        // Floor: CCW from above, so a fan is front-facing from above.
        let at = Self::attr(level, layers, Some(&cell.floor), false);
        let ring: Vec<(Vec3, [f32; 2])> = pts.iter().map(|&p| (map_to_world(p.x as f64, p.y as f64, f), flat_uv(p, &at))).collect();
        self.polygon(&ring, Vec3::Y, [1.0, 0.0, 0.0, 1.0], &at, id, poly_key(id, SurfaceKind::Floor as u32, 0, false));
        parts.push((SurfaceKind::Floor, u32::MAX));

        // Ceiling: reversed winding, facing down.
        let at = Self::attr(level, layers, Some(&cell.ceiling), false);
        let ring: Vec<(Vec3, [f32; 2])> =
            pts.iter().rev().map(|&p| (map_to_world(p.x as f64, p.y as f64, c), flat_uv(p, &at))).collect();
        self.polygon(&ring, -Vec3::Y, [1.0, 0.0, 0.0, -1.0], &at, id, poly_key(id, SurfaceKind::Ceiling as u32, 0, false));
        parts.push((SurfaceKind::Ceiling, u32::MAX));

        for (i, edge) in cell.edges.iter().enumerate().take(n) {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let attr = |s: Option<&Surface>, alpha: bool| Self::attr(level, layers, s, alpha);
            match edge.neighbor.and_then(|nb| level.cells.get(nb as usize)) {
                None => {
                    // Solid wall (or a portal to a missing cell, drawn solid so holes are obvious).
                    if self.wall(a, b, f, c, &attr(edge.wall.as_ref(), false), id, poly_key(id, SurfaceKind::Wall as u32, i as u32, false)) {
                        parts.push((SurfaceKind::Wall, i as u32));
                    }
                }
                Some(nb) => {
                    let (lo, hi) = cell.opening(nb);
                    let (lo, hi) = (lo as f64, hi as f64);
                    if hi < c {
                        let s = edge.upper.as_ref().or(edge.wall.as_ref());
                        if self.wall(a, b, hi.max(f), c, &attr(s, false), id, poly_key(id, SurfaceKind::Upper as u32, i as u32, false)) {
                            parts.push((SurfaceKind::Upper, i as u32));
                        }
                    }
                    if lo > f {
                        let s = edge.lower.as_ref().or(edge.wall.as_ref());
                        if self.wall(a, b, f, lo.min(c), &attr(s, false), id, poly_key(id, SurfaceKind::Lower as u32, i as u32, false)) {
                            parts.push((SurfaceKind::Lower, i as u32));
                        }
                    }
                    // See-through middle: alpha-tested, and only when textured (a flat-colour
                    // middle would hide the portal entirely, so it is skipped).
                    if let Some(s) = edge.wall.as_ref() {
                        let mut at = attr(Some(s), true);
                        if blend.get(s.material as usize).copied().unwrap_or(false) {
                            at.info |= INFO_BLEND;
                        }
                        if at.info & INFO_LAYER_MASK != NO_LAYER && self.wall(a, b, lo, hi, &at, id, poly_key(id, SurfaceKind::Middle as u32, i as u32, false)) {
                            parts.push((SurfaceKind::Middle, i as u32));
                        }
                    }
                }
            }
        }
    }

    fn polygon(&mut self, ring: &[(Vec3, [f32; 2])], normal: Vec3, tangent: [f32; 4], at: &Attr, cell: CellId, key: u64) {
        let base = self.vertices.len() as u32;
        self.polys.push(Poly { first: base, count: ring.len() as u32, first_index: self.indices.len() as u32, normal, cell, key });
        for &(p, uv) in ring {
            self.vertices.push(Vertex {
                pos: p.into(),
                normal: normal.into(),
                uv,
                color: at.color,
                emissive: at.emissive,
                light: at.light,
                info: at.info,
                cell,
                tangent,
                pbr: at.pbr,
                material: at.material,
                lm: [-1.0, -1.0],
            });
        }
        for k in 1..ring.len() as u32 - 1 {
            self.indices.extend_from_slice(&[base, base + k, base + k + 1]);
        }
    }

    /// Wall quad along map edge a->b (cell interior on the left), between heights lo..hi.
    /// u runs from `b` toward `a` (left to right seen from inside the cell), v runs down from
    /// `hi`, both plus the surface offset.
    /// Returns false if the quad is degenerate and was skipped.
    #[allow(clippy::too_many_arguments)]
    fn wall(&mut self, a: Vec2, b: Vec2, lo: f64, hi: f64, at: &Attr, cell: CellId, key: u64) -> bool {
        if hi <= lo || a == b {
            return false;
        }
        let d = b - a;
        let len = d.length();
        // Inward normal in map space is the left perpendicular (-dy, dx).
        let nm = Vec2::new(-d.y, d.x) / len;
        let normal = Vec3::new(nm.x, 0.0, -nm.y);
        let w = |p: Vec2, h: f64| map_to_world(p.x as f64, p.y as f64, h);
        let u = UNITS as f32;
        let uv = |along: f32, h: f64| [(along + at.offset.x) / u, ((hi - h) as f32 + at.offset.y) / u];
        // Seen from inside, facing the wall, `a` is on the right and `b` on the left; this order
        // is counter-clockwise from that side.
        let ring = [(w(b, lo), uv(0.0, lo)), (w(a, lo), uv(len, lo)), (w(a, hi), uv(len, hi)), (w(b, hi), uv(0.0, hi))];
        // +u runs from b toward a; +v runs down, and cross(normal, t) is up, so w = -1.
        let t = (w(a, lo) - w(b, lo)).normalize_or_zero();
        self.polygon(&ring, normal, [t.x, t.y, t.z, -1.0], at, cell, key);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_cell_has_geometry_and_step_walls_only_where_needed() {
        let json = include_str!("../../sl-app/testdata/rooms.json");
        let level = Level::from_json(json).unwrap();
        let mesh = LevelMesh::build(&level);
        assert_eq!(mesh.cells.len(), level.cells.len());
        for idx in &mesh.indices {
            assert!((*idx as usize) < mesh.vertices.len());
        }
        for (id, (cell, cm)) in level.cells.iter().zip(&mesh.cells).enumerate() {
            assert!(!cm.indices.is_empty(), "cell {id} has no indices");
            for (i, e) in cell.edges.iter().enumerate() {
                let has = |k| cm.parts.contains(&(k, i as u32));
                match e.neighbor {
                    None => assert!(has(SurfaceKind::Wall)),
                    Some(nb) => {
                        let nb = &level.cells[nb as usize];
                        assert!(!has(SurfaceKind::Wall));
                        assert_eq!(has(SurfaceKind::Upper), nb.ceil_h < cell.ceil_h, "cell {id} edge {i}");
                        assert_eq!(has(SurfaceKind::Lower), nb.floor_h > cell.floor_h, "cell {id} edge {i}");
                    }
                }
            }
        }
    }

    /// Transparent geometry is appended after every opaque range: liquids only where a medium
    /// lies between floor and ceiling (an up and a down copy), glass only on blended middles.
    #[test]
    fn transparent_ranges_follow_media_and_glass() {
        let mut level = Level::from_json(include_str!("../../sl-app/testdata/rooms.json")).unwrap();
        let (f, c) = (level.cells[0].floor_h, level.cells[0].ceil_h);
        level.media = vec![
            sl_map::Medium { kind: "water".into(), height: (f + c) / 2, color: [0.1, 0.2, 0.4], material: None },
            sl_map::Medium { kind: "lava".into(), height: f - 10, color: [0.8, 0.2, 0.0], material: None },
        ];
        level.cells[0].medium = Some(0);
        level.cells[1].medium = Some(1);
        let mesh = LevelMesh::build(&level);
        let opaque_end = mesh.cells.iter().map(|c| c.indices.end).max().unwrap();
        let tris = 3 * (level.cells[0].verts.len() as u32 - 2);
        for (id, cm) in mesh.cells.iter().enumerate() {
            assert!(cm.glass.is_empty(), "rooms.json has no glass");
            if id == 0 {
                assert_eq!(cm.liquid.len() as u32, 2 * tris);
                assert!(cm.liquid.start >= opaque_end);
                for &i in &mesh.indices[cm.liquid.start as usize..cm.liquid.end as usize] {
                    let v = &mesh.vertices[i as usize];
                    assert_eq!((v.info >> INFO_MODE_SHIFT) & 3, MODE_LIQUID);
                    assert_eq!(v.pos[1], (f + c) as f32 / 2.0 / UNITS as f32);
                }
            } else {
                assert!(cm.liquid.is_empty(), "cell {id}: medium below the floor draws nothing");
            }
        }
        // The hangar's observation window is blended glass, and only it.
        let hangar = Level::from_json(include_str!("../../../levels/hangar.json")).unwrap();
        let mesh = LevelMesh::build(&hangar);
        let glass = hangar.materials.iter().position(|m| m.name == "observation_glass").unwrap() as u32;
        let with_glass: Vec<usize> = (0..hangar.cells.len())
            .filter(|&i| hangar.cells[i].edges.iter().any(|e| e.neighbor.is_some() && e.wall.as_ref().is_some_and(|w| w.material == glass)))
            .collect();
        assert!(!with_glass.is_empty());
        for (i, cm) in mesh.cells.iter().enumerate() {
            assert_eq!(!cm.glass.is_empty(), with_glass.contains(&i), "cell {i}");
        }
    }

    /// UVs follow the texture contract: floors use (x, y) / 1024 + offset; walls run u from the
    /// edge's second vertex toward its first (left to right seen from inside), v down from the
    /// top of the piece, plus offset.
    #[test]
    fn uvs_follow_texture_contract() {
        let level = Level::from_json(include_str!("../../sl-app/testdata/rooms.json")).unwrap();
        let mesh = LevelMesh::build(&level);
        let r = mesh.cell_range(0).unwrap();
        let verts: Vec<&Vertex> = mesh.indices[r.start as usize..r.end as usize].iter().map(|&i| &mesh.vertices[i as usize]).collect();
        let find = |x: f64, y: f64, h: f64, n: [f32; 3]| -> [f32; 2] {
            let p: [f32; 3] = map_to_world(x, y, h).into();
            verts.iter().find(|v| v.pos == p && v.normal == n).unwrap_or_else(|| panic!("no vertex at {x},{y},{h} {n:?}")).uv
        };
        // Floor of cell 0 (offset 0) at map (8192, 3072).
        assert_eq!(find(8192.0, 3072.0, 0.0, [0.0, 1.0, 0.0]), [8.0, 3.0]);
        // Cell 0 edge 1 runs (8192, 0) -> (8192, 3072), heights 0..3072, offset [512, 0],
        // inward normal -x. Second vertex is u = 0.5 (offset), first is 3 + 0.5; top is v = 0.
        let n = [-1.0, 0.0, 0.0];
        assert_eq!(find(8192.0, 3072.0, 3072.0, n), [0.5, 0.0]);
        assert_eq!(find(8192.0, 0.0, 3072.0, n), [3.5, 0.0]);
        assert_eq!(find(8192.0, 0.0, 0.0, n), [3.5, 3.0]);
    }
}
