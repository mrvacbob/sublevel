//! A small level-construction helper: shared vertices, flat-colour materials, cells with a
//! per-cell style, and `connect` which wires reciprocal portals and fills upper/lower walls.

use std::collections::HashMap;

use sl_map::{
    Cell, CellId, Edge, FORMAT_VERSION, Level, Light, LightAnim, LightId, Material, MaterialId,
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
    spawns: Vec<Spawn>,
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
            spawns: vec![],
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
        self.materials.push(Material { name: name.to_string(), color, texture: None, emissive, glow: None });
        self.mat_lookup.insert(name.to_string(), id);
        id
    }

    pub fn light(&mut self, intensity: f32, color: [f32; 3]) -> LightId {
        self.lights.push(Light { intensity, color, anim: None });
        (self.lights.len() - 1) as LightId
    }

    pub fn light_anim(&mut self, intensity: f32, color: [f32; 3], anim: LightAnim) -> LightId {
        self.lights.push(Light { intensity, color, anim: Some(anim) });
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

    pub fn spawn(&mut self, kind: &str, cell: CellId, x: f64, y: f64, h: f64, yaw: f32) {
        self.spawns.push(Spawn { kind: kind.to_string(), cell, pos: [u(x), u(y), u(h)], yaw });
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
        }
    }
}
