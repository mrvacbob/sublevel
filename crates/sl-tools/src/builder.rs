//! A small level-construction helper: shared vertices, flat-colour materials, cells with a
//! per-cell style, and `connect` which wires reciprocal portals and fills upper/lower walls.

use std::collections::HashMap;

use sl_map::{
    Cell, CellId, Edge, FORMAT_VERSION, Fixture, Level, Light, LightAnim, LightId, Material, MaterialId,
    Spawn, Surface, SurfaceMode, UNITS, VertexId,
};

type Point = [i32; 2];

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

pub(crate) fn surf(material: MaterialId, light: Option<LightId>) -> Surface {
    Surface { material, offset: [0, 0], light, mode: SurfaceMode::Normal }
}

pub struct LevelBuilder {
    name: String,
    vertices: Vec<[i32; 2]>,
    vert_lookup: HashMap<[i32; 2], VertexId>,
    cells: Vec<Cell>,
    /// Per cell, the surface that solid walls and portal upper/lower fills are made of.
    wall_surfs: Vec<Surface>,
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
            wall_surfs: vec![],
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
        self.materials.push(Material { name: name.to_string(), color, emissive, ..Default::default() });
        self.mat_lookup.insert(name.to_string(), id);
        id
    }

    pub fn light(&mut self, intensity: f32, color: [f32; 3]) -> LightId {
        self.push_light(intensity, color, None)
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
        self.push_light(intensity, color, Some(anim))
    }

    fn push_light(&mut self, intensity: f32, color: [f32; 3], anim: Option<LightAnim>) -> LightId {
        self.lights.push(Light { intensity, color, anim, channel: 0, flip_to: None, starts_off: false });
        (self.lights.len() - 1) as LightId
    }

    /// Shared vertex at map-unit coordinates.
    fn vertex(&mut self, p: Point) -> VertexId {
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
        let verts: Vec<VertexId> = pts.iter().map(|&(x, y)| self.vertex([u(x), u(y)])).collect();
        let wall = surf(style.wall, style.light);
        let edges = vec![Edge { wall: Some(wall.clone()), ..Edge::default() }; verts.len()];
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
        self.wall_surfs.push(wall);
        (self.cells.len() - 1) as CellId
    }

    /// Axis-aligned rectangle cell from (x0,y0) to (x1,y1), x0<x1, y0<y1.
    #[allow(clippy::too_many_arguments)]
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
            let (near, far) = (&self.cells[x as usize], &self.cells[y as usize]);
            let fill = &self.wall_surfs[x as usize];
            let edge = Edge {
                neighbor: Some(y),
                upper: (far.ceil_h < near.ceil_h).then(|| fill.clone()),
                lower: (far.floor_h > near.floor_h).then(|| fill.clone()),
                ..Edge::default()
            };
            self.cells[x as usize].edges[ix] = edge;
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
        let edge_surfs = c.edges.iter_mut().flat_map(|e| [&mut e.wall, &mut e.upper, &mut e.lower]).flatten();
        for s in [&mut c.floor, &mut c.ceiling].into_iter().chain(edge_surfs) {
            s.light = Some(light);
        }
    }

    /// End points of edge `i` of a cell, in map units.
    fn edge_points(&self, cell: &Cell, i: usize) -> (Point, Point) {
        let at = |k: usize| self.vertices[cell.verts[k % cell.verts.len()] as usize];
        (at(i), at(i + 1))
    }

    fn side_edges(&self, id: CellId, side: Side) -> Vec<usize> {
        let c = &self.cells[id as usize];
        (0..c.verts.len())
            .filter(|&i| {
                let (p, q) = self.edge_points(c, i);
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
        let mut pairs = vec![];
        let mut cuts: Vec<Vec<Point>> = vec![vec![]; n];
        for a in 0..n {
            for b in a + 1..n {
                if !allow(&self.cells[a], &self.cells[b]) {
                    continue;
                }
                let ends = self.overlap_ends(&self.cells[a], &self.cells[b]);
                if !ends.is_empty() {
                    cuts[a].extend(&ends);
                    cuts[b].extend(&ends);
                    pairs.push((a as CellId, b as CellId));
                }
            }
        }
        for (c, cuts) in cuts.iter().enumerate() {
            if !cuts.is_empty() {
                self.split_edges(c, cuts);
            }
        }
        for (a, b) in pairs {
            self.connect(a, b);
        }
    }

    /// Both end points of every stretch where an edge of `a` runs along an opposed edge of `b`.
    fn overlap_ends(&self, a: &Cell, b: &Cell) -> Vec<Point> {
        let mut ends = vec![];
        for i in 0..a.verts.len() {
            let (p, q) = self.edge_points(a, i);
            let len2 = dot(p, q, q);
            if len2 == 0 {
                continue;
            }
            for j in 0..b.verts.len() {
                let (r, s) = self.edge_points(b, j);
                let opposed = dot(p, q, s) < dot(p, q, r);
                if !opposed || cross(p, q, r) != 0 || cross(p, q, s) != 0 {
                    continue;
                }
                // `b` runs backwards along `a`, so the shared stretch starts at `s` or `p`.
                let (ts, tr) = (dot(p, q, s), dot(p, q, r));
                if tr.min(len2) <= ts.max(0) {
                    continue;
                }
                ends.push(if ts > 0 { s } else { p });
                ends.push(if tr < len2 { r } else { q });
            }
        }
        ends
    }

    /// Insert a vertex into cell `c` at every one of `cuts` that falls inside one of its edges.
    /// The pieces of a split edge keep its surfaces.
    fn split_edges(&mut self, c: usize, cuts: &[Point]) {
        let cell = self.cells[c].clone();
        let (mut verts, mut edges) = (vec![], vec![]);
        for (i, edge) in cell.edges.iter().enumerate() {
            let (p, q) = self.edge_points(&cell, i);
            let len2 = dot(p, q, q);
            let mut mids: Vec<(i64, Point)> = cuts
                .iter()
                .map(|&x| (dot(p, q, x), x))
                .filter(|&(t, x)| cross(p, q, x) == 0 && t > 0 && t < len2)
                .collect();
            mids.sort();
            mids.dedup();
            verts.push(cell.verts[i]);
            edges.push(edge.clone());
            for (_, x) in mids {
                verts.push(self.vertex(x));
                edges.push(edge.clone());
            }
        }
        assert!(verts.len() <= 8, "cell {c} needs {} vertices after splitting", verts.len());
        self.cells[c].verts = verts;
        self.cells[c].edges = edges;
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
            spawns: self.spawns,
            fixtures: self.fixtures,
            ..Default::default()
        }
    }
}

/// Dot product of `q - p` and `x - p`: how far along the line `p -> q` the point `x` lies.
fn dot(p: Point, q: Point, x: Point) -> i64 {
    (q[0] - p[0]) as i64 * (x[0] - p[0]) as i64 + (q[1] - p[1]) as i64 * (x[1] - p[1]) as i64
}

/// Cross product of `q - p` and `x - p`: zero when `x` is on the line through `p` and `q`.
fn cross(p: Point, q: Point, x: Point) -> i64 {
    (q[0] - p[0]) as i64 * (x[1] - p[1]) as i64 - (q[1] - p[1]) as i64 * (x[0] - p[0]) as i64
}
