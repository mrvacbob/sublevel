//! A small level-construction helper: shared vertices, flat-colour materials, cells with a
//! per-cell style, and `connect` which wires reciprocal portals and fills upper/lower walls.

use std::collections::HashMap;

use sl_map::{
    Cell, CellId, Edge, FORMAT_VERSION, Fixture, Level, Light, LightAnim, LightId, Material, MaterialId,
    Spawn, Surface, SurfaceMode, UNITS, VertexId,
};

/// World units (f64) to map units.
pub fn u(wu: f64) -> i32 {
    (wu * UNITS as f64).round() as i32
}

/// Surfaces and tags a cell is built with. Walls, portal upper/lower fills and light come
/// from here too.
#[derive(Clone, Debug)]
pub struct Style {
    pub floor: MaterialId,
    pub ceiling: MaterialId,
    pub wall: MaterialId,
    pub light: Option<LightId>,
    pub tags: Vec<String>,
}

impl Style {
    pub fn new(floor: MaterialId, ceiling: MaterialId, wall: MaterialId) -> Style {
        Style { floor, ceiling, wall, light: None, tags: vec![] }
    }
    pub fn lit(mut self, l: LightId) -> Style {
        self.light = Some(l);
        self
    }
    pub fn floor(mut self, m: MaterialId) -> Style {
        self.floor = m;
        self
    }
    pub fn ceil(mut self, m: MaterialId) -> Style {
        self.ceiling = m;
        self
    }
    pub fn wall(mut self, m: MaterialId) -> Style {
        self.wall = m;
        self
    }
    pub fn tag(mut self, t: &str) -> Style {
        self.tags.push(t.to_string());
        self
    }
}

fn surf(material: MaterialId, light: Option<LightId>) -> Surface {
    Surface { material, offset: [0, 0], light, mode: SurfaceMode::Normal }
}

pub struct LevelBuilder {
    name: String,
    vertices: Vec<[i32; 2]>,
    vert_lookup: HashMap<[i32; 2], VertexId>,
    cells: Vec<Cell>,
    styles: Vec<Style>,
    materials: Vec<Material>,
    mat_lookup: HashMap<String, MaterialId>,
    lights: Vec<Light>,
    light_lookup: HashMap<(i32, [i32; 3]), LightId>,
    spawns: Vec<Spawn>,
    fixtures: Vec<Fixture>,
}

/// Which wall of a cell (by direction of travel of its counter-clockwise edges). For an
/// axis-aligned rectangle: `S` is the low-y edge, `E` the high-x edge, `N` the high-y edge, `W` the low-x edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    S,
    E,
    N,
    W,
    Any,
}

/// Which surface of an edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Wall,
    Upper,
    Lower,
}

impl LevelBuilder {
    pub fn new(name: &str) -> LevelBuilder {
        LevelBuilder {
            name: name.to_string(),
            vertices: vec![],
            vert_lookup: HashMap::new(),
            cells: vec![],
            styles: vec![],
            materials: vec![],
            mat_lookup: HashMap::new(),
            lights: vec![],
            light_lookup: HashMap::new(),
            spawns: vec![],
            fixtures: vec![],
        }
    }

    /// Flat-colour material; asking again for the same name returns the existing id.
    pub fn material(&mut self, name: &str, color: [f32; 3]) -> MaterialId {
        self.emissive_material(name, color, [0.0; 3])
    }

    pub fn emissive_material(&mut self, name: &str, color: [f32; 3], emissive: [f32; 3]) -> MaterialId {
        if let Some(&id) = self.mat_lookup.get(name) {
            return id;
        }
        let id = self.materials.len() as MaterialId;
        self.materials.push(Material { name: name.to_string(), color, texture: None, emissive, glow: None, ..Default::default() });
        self.mat_lookup.insert(name.to_string(), id);
        id
    }

    pub fn light(&mut self, intensity: f32, color: [f32; 3]) -> LightId {
        self.lights.push(Light { intensity, color, anim: None, channel: 0, flip_to: None, starts_off: false });
        (self.lights.len() - 1) as LightId
    }

    /// Like [`light`], but quantises intensity to 1/100 and reuses an identical earlier light.
    pub fn light_cached(&mut self, intensity: f32, color: [f32; 3]) -> LightId {
        let key = (
            (intensity * 100.0).round() as i32,
            [(color[0] * 100.0).round() as i32, (color[1] * 100.0).round() as i32, (color[2] * 100.0).round() as i32],
        );
        if let Some(&id) = self.light_lookup.get(&key) {
            return id;
        }
        let id = self.light(key.0 as f32 / 100.0, color);
        self.light_lookup.insert(key, id);
        id
    }

    pub fn light_anim(&mut self, intensity: f32, color: [f32; 3], anim: LightAnim) -> LightId {
        self.lights.push(Light { intensity, color, anim: Some(anim), channel: 0, flip_to: None, starts_off: false });
        (self.lights.len() - 1) as LightId
    }

    /// Shared vertex at world-unit coordinates.
    pub fn vertex(&mut self, x: f64, y: f64) -> VertexId {
        let p = [u(x), u(y)];
        if let Some(&id) = self.vert_lookup.get(&p) {
            return id;
        }
        let id = self.vertices.len() as VertexId;
        self.vertices.push(p);
        self.vert_lookup.insert(p, id);
        id
    }

    /// Convex cell from world-unit points, counter-clockwise from above. Every edge starts
    /// as a solid wall in the style's wall material.
    pub fn cell(&mut self, pts: &[(f64, f64)], floor_h: f64, ceil_h: f64, style: &Style) -> CellId {
        let verts: Vec<VertexId> = pts.iter().map(|&(x, y)| self.vertex(x, y)).collect();
        let edges = verts
            .iter()
            .map(|_| Edge { wall: Some(surf(style.wall, style.light)), ..Edge::default() })
            .collect();
        self.cells.push(Cell {
            verts,
            edges,
            floor_h: u(floor_h),
            ceil_h: u(ceil_h),
            floor: surf(style.floor, style.light),
            ceiling: surf(style.ceiling, style.light),
            medium: None,
            platform: None,
            teleport: None,
            trigger: None,
            tags: style.tags.clone(),
        });
        self.styles.push(style.clone());
        (self.cells.len() - 1) as CellId
    }

    /// Axis-aligned rectangle cell from (x0,y0) to (x1,y1), x0<x1, y0<y1.
    pub fn rect(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, floor_h: f64, ceil_h: f64, style: &Style) -> CellId {
        assert!(x0 < x1 && y0 < y1, "rect must have x0<x1 and y0<y1");
        self.cell(&[(x0, y0), (x1, y0), (x1, y1), (x0, y1)], floor_h, ceil_h, style)
    }

    pub fn cell_mut(&mut self, id: CellId) -> &mut Cell {
        &mut self.cells[id as usize]
    }

    /// Make the edge of `a` that runs along the same two vertices as an edge of `b` (reversed)
    /// into a reciprocal portal. Walls are cleared; upper/lower fills appear on whichever side
    /// is taller/higher, using that cell's wall material. Panics if no edge is shared.
    pub fn connect(&mut self, a: CellId, b: CellId) {
        let (ia, ib) = self
            .shared_edge(a, b)
            .unwrap_or_else(|| panic!("cells {a} and {b} share no edge"));
        for (x, ix, y) in [(a, ia, b), (b, ib, a)] {
            let (xf, xc) = (self.cells[x as usize].floor_h, self.cells[x as usize].ceil_h);
            let (yf, yc) = (self.cells[y as usize].floor_h, self.cells[y as usize].ceil_h);
            let st = self.styles[x as usize].clone();
            let e = &mut self.cells[x as usize].edges[ix];
            *e = Edge { neighbor: Some(y), ..Edge::default() };
            if yc < xc {
                e.upper = Some(surf(st.wall, st.light));
            }
            if yf > xf {
                e.lower = Some(surf(st.wall, st.light));
            }
        }
    }

    fn shared_edge(&self, a: CellId, b: CellId) -> Option<(usize, usize)> {
        let (ca, cb) = (&self.cells[a as usize], &self.cells[b as usize]);
        for i in 0..ca.verts.len() {
            let (p, q) = (ca.verts[i], ca.verts[(i + 1) % ca.verts.len()]);
            for j in 0..cb.verts.len() {
                if cb.verts[j] == q && cb.verts[(j + 1) % cb.verts.len()] == p {
                    return Some((i, j));
                }
            }
        }
        None
    }

    fn vert_at(&mut self, p: [i32; 2]) -> VertexId {
        if let Some(&id) = self.vert_lookup.get(&p) {
            return id;
        }
        let id = self.vertices.len() as VertexId;
        self.vertices.push(p);
        self.vert_lookup.insert(p, id);
        id
    }

    /// Centre of a cell's vertices, in world units.
    pub fn center(&self, id: CellId) -> (f64, f64) {
        let c = &self.cells[id as usize];
        let n = c.verts.len() as f64;
        let (sx, sy) = c.verts.iter().fold((0.0, 0.0), |(sx, sy), &v| {
            let p = self.vertices[v as usize];
            (sx + p[0] as f64, sy + p[1] as f64)
        });
        (sx / n / UNITS as f64, sy / n / UNITS as f64)
    }

    pub fn cell_ref(&self, id: CellId) -> &Cell {
        &self.cells[id as usize]
    }

    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Replace the light on every surface of a cell.
    pub fn set_light(&mut self, id: CellId, light: LightId) {
        let c = &mut self.cells[id as usize];
        let mut all: Vec<&mut Surface> = vec![&mut c.floor, &mut c.ceiling];
        for e in &mut c.edges {
            all.extend([e.wall.as_mut(), e.upper.as_mut(), e.lower.as_mut()].into_iter().flatten());
        }
        for s in all {
            s.light = Some(light);
        }
    }

    fn side_edges(&self, id: CellId, side: Side) -> Vec<usize> {
        let c = &self.cells[id as usize];
        let n = c.verts.len();
        (0..n)
            .filter(|&i| {
                let (p, q) = (self.vertices[c.verts[i] as usize], self.vertices[c.verts[(i + 1) % n] as usize]);
                let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
                match side {
                    Side::S => dy == 0 && dx > 0,
                    Side::E => dx == 0 && dy > 0,
                    Side::N => dy == 0 && dx < 0,
                    Side::W => dx == 0 && dy < 0,
                    Side::Any => true,
                }
            })
            .collect()
    }

    /// Change the material of an existing surface on the matching edges of a cell. Edges
    /// without that surface are left alone.
    pub fn paint(&mut self, id: CellId, side: Side, part: Part, material: MaterialId) {
        for i in self.side_edges(id, side) {
            let e = &mut self.cells[id as usize].edges[i];
            let s = match part {
                Part::Wall => e.wall.as_mut(),
                Part::Upper => e.upper.as_mut(),
                Part::Lower => e.lower.as_mut(),
            };
            if let Some(s) = s {
                s.material = material;
            }
        }
    }

    /// Wire a portal between every pair of cells `allow` accepts whose edges run along each
    /// other in opposite directions. Where the overlap is only part of an edge (a T-junction,
    /// e.g. a small niche in a long wall) the longer edges are split with collinear vertices
    /// first, so each portal still covers exactly one edge on both sides. Panics if a cell
    /// would need more than 8 vertices.
    pub fn link_all(&mut self, allow: impl Fn(&Cell, &Cell) -> bool) {
        let n = self.cells.len();
        let pt = |s: &LevelBuilder, c: usize, i: usize| {
            let cell = &s.cells[c];
            let m = cell.verts.len();
            (s.vertices[cell.verts[i] as usize], s.vertices[cell.verts[(i + 1) % m] as usize])
        };
        let mut pairs = vec![];
        let mut cuts: Vec<Vec<[i32; 2]>> = vec![vec![]; n];
        for a in 0..n {
            for b in a + 1..n {
                if !allow(&self.cells[a], &self.cells[b]) {
                    continue;
                }
                let mut hit = false;
                for i in 0..self.cells[a].verts.len() {
                    let (p, q) = pt(self, a, i);
                    let d = [(q[0] - p[0]) as i64, (q[1] - p[1]) as i64];
                    let len2 = d[0] * d[0] + d[1] * d[1];
                    if len2 == 0 {
                        continue;
                    }
                    for j in 0..self.cells[b].verts.len() {
                        let (r, s) = pt(self, b, j);
                        let e = [(s[0] - r[0]) as i64, (s[1] - r[1]) as i64];
                        let cr = |x: [i32; 2]| d[0] * (x[1] - p[1]) as i64 - d[1] * (x[0] - p[0]) as i64;
                        if d[0] * e[0] + d[1] * e[1] >= 0 || cr(r) != 0 || cr(s) != 0 {
                            continue;
                        }
                        let t = |x: [i32; 2]| d[0] * (x[0] - p[0]) as i64 + d[1] * (x[1] - p[1]) as i64;
                        let (lo, hi) = (t(s).max(0), t(r).min(len2));
                        if hi <= lo {
                            continue;
                        }
                        hit = true;
                        for pnt in [if t(s) > 0 { s } else { p }, if t(r) < len2 { r } else { q }] {
                            cuts[a].push(pnt);
                            cuts[b].push(pnt);
                        }
                    }
                }
                if hit {
                    pairs.push((a as CellId, b as CellId));
                }
            }
        }
        for c in 0..n {
            if cuts[c].is_empty() {
                continue;
            }
            let cell = self.cells[c].clone();
            let m = cell.verts.len();
            let (mut verts, mut edges) = (vec![], vec![]);
            for i in 0..m {
                let (p, q) = (self.vertices[cell.verts[i] as usize], self.vertices[cell.verts[(i + 1) % m] as usize]);
                let d = [(q[0] - p[0]) as i64, (q[1] - p[1]) as i64];
                let len2 = d[0] * d[0] + d[1] * d[1];
                let mut mids: Vec<(i64, [i32; 2])> = cuts[c]
                    .iter()
                    .filter(|&&x| {
                        let t = d[0] * (x[0] - p[0]) as i64 + d[1] * (x[1] - p[1]) as i64;
                        d[0] * (x[1] - p[1]) as i64 - d[1] * (x[0] - p[0]) as i64 == 0 && t > 0 && t < len2
                    })
                    .map(|&x| (d[0] * (x[0] - p[0]) as i64 + d[1] * (x[1] - p[1]) as i64, x))
                    .collect();
                mids.sort();
                mids.dedup();
                verts.push(cell.verts[i]);
                edges.push(cell.edges[i].clone());
                for (_, x) in mids {
                    verts.push(self.vert_at(x));
                    edges.push(cell.edges[i].clone());
                }
            }
            assert!(verts.len() <= 8, "cell {c} needs {} vertices after splitting", verts.len());
            self.cells[c].verts = verts;
            self.cells[c].edges = edges;
        }
        for (a, b) in pairs {
            self.connect(a, b);
        }
    }

    pub fn spawn(&mut self, kind: &str, cell: CellId, x: f64, y: f64, h: f64, yaw: f32) {
        self.spawns.push(Spawn { kind: kind.to_string(), cell, pos: [u(x), u(y), u(h)], yaw });
    }

    /// A point-light fixture at world `(x, y)`, `h` world units above the cell's floor. It animates
    /// with the light of the cell's ceiling (hanging kinds) or floor, as assigned at this point.
    #[allow(clippy::too_many_arguments)]
    pub fn fixture(&mut self, kind: &str, cell: CellId, x: f64, y: f64, h: f64, color: [f32; 3], intensity: f32, radius: f32) {
        let c = &self.cells[cell as usize];
        let light = if kind == "ceiling_lamp" { c.ceiling.light } else { c.floor.light };
        self.fixtures.push(Fixture { cell, pos: [u(x), u(y), u(h)], kind: kind.to_string(), color, intensity, radius, light });
    }

    pub fn finish(self) -> Level {
        Level {
            version: FORMAT_VERSION,
            name: self.name,
            vertices: self.vertices,
            cells: self.cells,
            materials: self.materials,
            lights: self.lights,
            media: vec![],
            spawns: self.spawns,
            fixtures: self.fixtures,
            ..Default::default()
        }
    }
}
