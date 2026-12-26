//! The official validator. Tools may add stricter checks of their own (e.g. "has a player
//! spawn"), but geometry and index rules live here only.
//!
//! Errors make a level unusable: bad indices, non-reciprocal portals, non-convex or clockwise
//! cells, zero area, a spawn outside its cell. Warnings are tolerated by the engine but should
//! be fixed by whoever produced the level: zero-length edges, missing wall surfaces, a spawn
//! above its ceiling.
//!
//! Convexity is non-strict: collinear vertices (e.g. a portal between two solid pieces of the
//! same straight wall) are fine.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Issue {
    pub severity: Severity,
    pub cell: Option<CellId>,
    pub message: String,
}

impl std::fmt::Display for Issue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let sev = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };
        match self.cell {
            Some(c) => write!(f, "{sev}: cell {c}: {}", self.message),
            None => write!(f, "{sev}: {}", self.message),
        }
    }
}

fn cross(o: [i32; 2], a: [i32; 2], b: [i32; 2]) -> i128 {
    (a[0] as i128 - o[0] as i128) * (b[1] as i128 - o[1] as i128)
        - (a[1] as i128 - o[1] as i128) * (b[0] as i128 - o[0] as i128)
}

/// Every vertex lies on or left of every directed edge, with positive area. This also rejects
/// stars and polygons that wind more than once. Coincident consecutive points must be removed
/// by the caller; any remaining repeated point is a failure.
fn convex(points: &[[i32; 2]]) -> bool {
    let n = points.len();
    if n < 3 {
        return false;
    }
    let mut positive = false;
    for i in 0..n {
        let (a, b) = (points[i], points[(i + 1) % n]);
        if points[..i].contains(&a) {
            return false;
        }
        for &p in points {
            let c = cross(a, b, p);
            if c < 0 {
                return false;
            }
            positive |= c > 0;
        }
    }
    positive
}

/// Whether map point `p` lies inside or on the boundary of cell `c` (CCW, convex).
pub fn cell_contains(level: &Level, c: &Cell, p: [i32; 2]) -> bool {
    let n = c.verts.len();
    let vertex = |i: usize| level.vertices.get(c.verts[i % n] as usize);
    (0..n).all(|i| matches!((vertex(i), vertex(i + 1)), (Some(&a), Some(&b)) if cross(a, b, p) >= 0))
}

/// Collects issues in the order the checks find them.
#[derive(Default)]
struct Report(Vec<Issue>);

impl Report {
    fn error(&mut self, cell: Option<CellId>, message: impl Into<String>) {
        self.0.push(Issue { severity: Severity::Error, cell, message: message.into() })
    }
    fn warn(&mut self, cell: Option<CellId>, message: impl Into<String>) {
        self.0.push(Issue { severity: Severity::Warning, cell, message: message.into() })
    }
}

impl Level {
    pub fn validate(&self) -> Vec<Issue> {
        let mut r = Report::default();
        if self.version != FORMAT_VERSION {
            r.error(None, format!("unsupported version {}", self.version))
        }
        for (i, m) in self.media.iter().enumerate() {
            if m.material.is_some_and(|id| id as usize >= self.materials.len()) {
                r.error(None, format!("medium {i}: invalid material"))
            }
        }
        self.check_spawns(&mut r);
        self.check_fixtures(&mut r);
        self.check_props(&mut r);
        for (i, c) in self.cells.iter().enumerate() {
            self.check_cell(i as CellId, c, &mut r);
        }
        r.0
    }

    /// False only when `c` is well formed enough to test and `pos` is outside its outline; a
    /// cell with mismatched edges is reported on its own.
    fn inside_outline(&self, c: &Cell, pos: [i32; 3]) -> bool {
        c.verts.len() != c.edges.len() || cell_contains(self, c, [pos[0], pos[1]])
    }

    fn check_spawns(&self, r: &mut Report) {
        for (i, s) in self.spawns.iter().enumerate() {
            let Some(c) = self.cells.get(s.cell as usize) else {
                r.error(None, format!("spawn {i}: invalid cell {}", s.cell));
                continue;
            };
            if !self.inside_outline(c, s.pos) {
                r.error(Some(s.cell), format!("spawn {i} lies outside its cell"))
            }
            if s.pos[2] < 0 || c.floor_h as i64 + s.pos[2] as i64 >= c.ceil_h as i64 {
                r.warn(Some(s.cell), format!("spawn {i}: height {} is outside the cell's headroom", s.pos[2]))
            }
        }
    }

    fn check_fixtures(&self, r: &mut Report) {
        for (i, f) in self.fixtures.iter().enumerate() {
            let mut values = f.color.iter().chain([&f.intensity, &f.radius]);
            if !values.all(|v| v.is_finite() && *v >= 0.0) {
                r.error(None, format!("fixture {i}: colour, intensity and radius must be finite and non-negative"))
            }
            if f.light.is_some_and(|l| l as usize >= self.lights.len()) {
                r.error(Some(f.cell), format!("fixture {i}: invalid light"))
            }
            let Some(c) = self.cells.get(f.cell as usize) else {
                r.error(None, format!("fixture {i}: invalid cell {}", f.cell));
                continue;
            };
            if !self.inside_outline(c, f.pos) {
                r.warn(Some(f.cell), format!("fixture {i} lies outside its cell"))
            }
            if f.pos[2] < 0 || c.floor_h as i64 + f.pos[2] as i64 > c.ceil_h as i64 {
                r.warn(Some(f.cell), format!("fixture {i}: height {} is outside the cell's floor-to-ceiling range", f.pos[2]))
            }
        }
    }

    fn check_props(&self, r: &mut Report) {
        for (i, p) in self.props.iter().enumerate() {
            if p.cell as usize >= self.cells.len() {
                r.error(None, format!("prop {i}: invalid cell {}", p.cell));
            }
            if !p.facing.is_finite() || p.extent.is_some_and(|e| e.iter().any(|v| !v.is_finite())) {
                r.error(Some(p.cell), format!("prop {i}: facing and extent must be finite"))
            }
        }
    }

    fn check_cell(&self, index: CellId, c: &Cell, r: &mut Report) {
        let id = Some(index);
        let n = c.verts.len();
        if !(3..=8).contains(&n) {
            r.error(id, format!("expected 3..=8 vertices, found {n}"))
        }
        if n != c.edges.len() {
            r.error(id, "edge count differs from vertex count");
            return;
        }
        if c.platform.is_none() && c.ceil_h <= c.floor_h {
            r.error(id, "ceiling must be above floor")
        }
        if c.teleport.is_some_and(|t| t as usize >= self.cells.len()) {
            r.error(id, "invalid teleport destination")
        }
        if c.medium.is_some_and(|m| m as usize >= self.media.len()) {
            r.error(id, "invalid medium")
        }
        self.check_targets(index, c, r);
        self.check_outline(index, c, r);
        self.check_surfaces(index, c, r);
        for (j, e) in c.edges.iter().enumerate() {
            match e.neighbor {
                Some(k) => self.check_portal(index, c, j, k, r),
                None => {
                    if e.wall.is_none() {
                        r.warn(id, format!("edge {j}: solid edge has no wall surface"))
                    }
                    if e.blocks {
                        r.warn(id, format!("edge {j}: `blocks` set on a solid edge (no neighbour)"))
                    }
                }
            }
        }
    }

    /// What the cell's trigger and switches point at.
    fn check_targets(&self, index: CellId, c: &Cell, r: &mut Report) {
        let id = Some(index);
        let platform_cell = |t: u32| self.cells.get(t as usize).is_some_and(|x| x.platform.is_some());
        let light = |t: u32| (t as usize) < self.lights.len();
        if let Some(t) = c.trigger {
            let ok = match t.effect {
                TriggerEffect::PlatformOn | TriggerEffect::PlatformOff => platform_cell(t.target),
                TriggerEffect::LightOn | TriggerEffect::LightOff => light(t.target),
            };
            if !ok {
                r.error(id, format!("trigger target {} is not a valid {:?} target", t.target, t.effect))
            }
        }
        for (j, sw) in c.edges.iter().enumerate().filter_map(|(j, e)| Some((j, e.switch?))) {
            let ok = match sw.kind {
                SwitchKind::Platform => platform_cell(sw.target),
                SwitchKind::Light => light(sw.target),
                SwitchKind::Channel => sw.target != 0,
                _ => true,
            };
            if !ok {
                r.error(id, format!("edge {j}: switch target {} is invalid for {:?}", sw.target, sw.kind))
            }
        }
    }

    /// Vertex indices, then the shape of the polygon they make.
    fn check_outline(&self, index: CellId, c: &Cell, r: &mut Report) {
        let id = Some(index);
        let n = c.verts.len();
        let mut points = vec![];
        for &v in &c.verts {
            if let Some(&p) = self.vertices.get(v as usize) {
                points.push(p)
            } else {
                r.error(id, format!("invalid vertex {v}"))
            }
        }
        if !(3..=8).contains(&n) || points.len() != n {
            return;
        }
        // Coincident consecutive points: a zero-length edge. Harmless, but a sign that the
        // producer should have merged the vertices.
        points.dedup();
        if points.len() > 1 && points.first() == points.last() {
            points.pop();
        }
        if points.len() != n {
            r.warn(id, format!("{} zero-length edge(s)", n - points.len()))
        }
        if !convex(&points) {
            r.error(id, "expected a convex counter-clockwise polygon with positive area")
        }
    }

    /// Material and light indices of every surface.
    fn check_surfaces(&self, index: CellId, c: &Cell, r: &mut Report) {
        let id = Some(index);
        let walls = c.edges.iter().flat_map(|e| [&e.wall, &e.upper, &e.lower]).flatten();
        for s in [&c.floor, &c.ceiling].into_iter().chain(walls) {
            if s.material as usize >= self.materials.len() {
                r.error(id, format!("invalid material {}", s.material))
            }
            if let Some(l) = s.light.filter(|&l| l as usize >= self.lights.len()) {
                r.error(id, format!("invalid light {l}"))
            }
        }
    }

    /// Edge `j` of `c` leads to cell `k`, which must lead back.
    fn check_portal(&self, index: CellId, c: &Cell, j: usize, k: CellId, r: &mut Report) {
        let id = Some(index);
        let e = &c.edges[j];
        let (start, end) = (c.verts[j], c.verts[(j + 1) % c.verts.len()]);
        let missing = format!("edge {j}: missing reciprocal portal in cell {k}");
        let Some(other) = self.cells.get(k as usize) else {
            r.error(id, missing);
            return;
        };
        // Edges of `other` that start where this one ends and point back here.
        let returning = || {
            other.verts.iter().enumerate().filter_map(|(t, &v)| {
                let back = other.edges.get(t).filter(|back| v == end && back.neighbor == id)?;
                Some((t, back))
            })
        };
        if !returning().any(|(t, _)| other.verts[(t + 1) % other.verts.len()] == start) {
            r.error(id, missing);
            return;
        }
        if e.blocks != returning().any(|(_, back)| back.blocks) {
            r.warn(id, format!("edge {j}: `blocks` differs from the reciprocal edge in cell {k}"))
        }
        if other.ceil_h < c.ceil_h && e.upper.is_none() {
            r.warn(id, format!("edge {j}: portal needs an upper wall surface"))
        }
        if other.floor_h > c.floor_h && e.lower.is_none() {
            r.warn(id, format!("edge {j}: portal needs a lower wall surface"))
        }
    }
}
