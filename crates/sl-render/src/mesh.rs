//! CPU-side conversion of an `sl_map::Level` into one vertex/index list with an index range per
//! cell. Pure data, no GPU types, so it can be tested and reused (e.g. by capture tools).

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use sl_map::{Cell, CellId, Level, Surface, UNITS};

/// Colour used when a surface is missing or names a material that does not exist.
const FALLBACK_COLOR: [f32; 3] = [0.8, 0.1, 0.8];

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    /// World units, (x, h, -y).
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// Linear RGB: material colour times light intensity and colour, plus emissive.
    pub color: [f32; 3],
    /// Owning cell, for cell-ID captures and debugging.
    pub cell: u32,
}

/// What kind of surface a quad came from. Kept per cell for tests and tooling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceKind {
    Floor,
    Ceiling,
    Wall,
    Upper,
    Lower,
}

#[derive(Debug, Clone, Default)]
pub struct CellMesh {
    /// Range into `LevelMesh::indices`.
    pub indices: Range<u32>,
    /// (kind, edge index or u32::MAX for floor/ceiling) for each emitted polygon.
    pub parts: Vec<(SurfaceKind, u32)>,
}

#[derive(Debug, Clone, Default)]
pub struct LevelMesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub cells: Vec<CellMesh>,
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

/// Linear colour of a surface: material colour times light intensity and colour, plus emissive.
pub fn surface_color(level: &Level, surface: Option<&Surface>) -> [f32; 3] {
    let Some(s) = surface else { return FALLBACK_COLOR };
    let Some(mat) = level.materials.get(s.material as usize) else { return FALLBACK_COLOR };
    let (intensity, lcol) = match s.light.and_then(|l| level.lights.get(l as usize)) {
        Some(l) => (l.intensity, l.color),
        None => (1.0, [1.0; 3]),
    };
    std::array::from_fn(|i| mat.color[i] * intensity * lcol[i] + mat.emissive[i])
}

impl LevelMesh {
    pub fn build(level: &Level) -> LevelMesh {
        let mut m = LevelMesh::default();
        for (id, cell) in level.cells.iter().enumerate() {
            let start = m.indices.len() as u32;
            let mut parts = Vec::new();
            m.add_cell(level, id as CellId, cell, &mut parts);
            let end = m.indices.len() as u32;
            m.cells.push(CellMesh { indices: start..end, parts });
        }
        m
    }

    pub fn cell_range(&self, id: CellId) -> Option<Range<u32>> {
        self.cells.get(id as usize).map(|c| c.indices.clone())
    }

    fn add_cell(&mut self, level: &Level, id: CellId, cell: &Cell, parts: &mut Vec<(SurfaceKind, u32)>) {
        let pts: Vec<Vec2> = cell
            .verts
            .iter()
            .map(|&v| {
                let [x, y] = level.vertices.get(v as usize).copied().unwrap_or([0, 0]);
                Vec2::new(x as f32, y as f32)
            })
            .collect();
        let n = pts.len();
        if n < 3 {
            return;
        }
        let (f, c) = (cell.floor_h as f64, cell.ceil_h as f64);

        // Floor: CCW from above, so a fan is front-facing from above.
        let col = surface_color(level, Some(&cell.floor));
        let ring: Vec<Vec3> = pts.iter().map(|p| map_to_world(p.x as f64, p.y as f64, f)).collect();
        self.polygon(&ring, Vec3::Y, col, id);
        parts.push((SurfaceKind::Floor, u32::MAX));

        // Ceiling: reversed winding, facing down.
        let col = surface_color(level, Some(&cell.ceiling));
        let ring: Vec<Vec3> = pts.iter().rev().map(|p| map_to_world(p.x as f64, p.y as f64, c)).collect();
        self.polygon(&ring, -Vec3::Y, col, id);
        parts.push((SurfaceKind::Ceiling, u32::MAX));

        for (i, edge) in cell.edges.iter().enumerate().take(n) {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            match edge.neighbor.and_then(|nb| level.cells.get(nb as usize)) {
                None => {
                    // Solid wall (or a portal to a missing cell, drawn solid so holes are obvious).
                    let col = surface_color(level, edge.wall.as_ref());
                    if self.wall(a, b, f, c, col, id) {
                        parts.push((SurfaceKind::Wall, i as u32));
                    }
                }
                Some(nb) => {
                    let (lo, hi) = cell.opening(nb);
                    let (lo, hi) = (lo as f64, hi as f64);
                    if hi < c {
                        let s = edge.upper.as_ref().or(edge.wall.as_ref());
                        if self.wall(a, b, hi.max(f), c, surface_color(level, s), id) {
                            parts.push((SurfaceKind::Upper, i as u32));
                        }
                    }
                    if lo > f {
                        let s = edge.lower.as_ref().or(edge.wall.as_ref());
                        if self.wall(a, b, f, lo.min(c), surface_color(level, s), id) {
                            parts.push((SurfaceKind::Lower, i as u32));
                        }
                    }
                    // TODO: see-through middle `edge.wall` on portals (grating/glass) needs a
                    // blended pass; not drawn yet.
                }
            }
        }
    }

    fn push(&mut self, pos: Vec3, normal: Vec3, color: [f32; 3], cell: CellId) -> u32 {
        let i = self.vertices.len() as u32;
        self.vertices.push(Vertex { pos: pos.into(), normal: normal.into(), color, cell });
        i
    }

    fn polygon(&mut self, ring: &[Vec3], normal: Vec3, color: [f32; 3], cell: CellId) {
        let base: Vec<u32> = ring.iter().map(|&p| self.push(p, normal, color, cell)).collect();
        for k in 1..base.len() - 1 {
            self.indices.extend_from_slice(&[base[0], base[k], base[k + 1]]);
        }
    }

    /// Wall quad along map edge a->b (cell interior on the left), between heights lo..hi.
    /// Returns false if the quad is degenerate and was skipped.
    fn wall(&mut self, a: Vec2, b: Vec2, lo: f64, hi: f64, color: [f32; 3], cell: CellId) -> bool {
        if hi <= lo || a == b {
            return false;
        }
        let d = b - a;
        // Inward normal in map space is the left perpendicular (-dy, dx).
        let nm = Vec2::new(-d.y, d.x).normalize();
        let normal = Vec3::new(nm.x, 0.0, -nm.y);
        let w = |p: Vec2, h: f64| map_to_world(p.x as f64, p.y as f64, h);
        // Seen from inside, facing the wall, `a` is on the right and `b` on the left; this order
        // is counter-clockwise from that side.
        let ring = [w(b, lo), w(a, lo), w(a, hi), w(b, hi)];
        self.polygon(&ring, normal, color, cell);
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
}
