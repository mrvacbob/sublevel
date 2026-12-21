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
    (0..n).all(|i| {
        match (level.vertices.get(c.verts[i] as usize), level.vertices.get(c.verts[(i + 1) % n] as usize)) {
            (Some(&a), Some(&b)) => cross(a, b, p) >= 0,
            _ => false,
        }
    })
}

impl Level {
    pub fn validate(&self) -> Vec<Issue> {
        let mut issues = vec![];
        let mut push = |severity, cell, message: String| issues.push(Issue { severity, cell, message });
        use Severity::{Error, Warning};
        if self.version != FORMAT_VERSION {
            push(Error, None, format!("unsupported version {}", self.version))
        }
        for (i, m) in self.media.iter().enumerate() {
            if m.material.is_some_and(|id| id as usize >= self.materials.len()) {
                push(Error, None, format!("medium {i}: invalid material"))
            }
        }
        for (i, s) in self.spawns.iter().enumerate() {
            let Some(c) = self.cells.get(s.cell as usize) else {
                push(Error, None, format!("spawn {i}: invalid cell {}", s.cell));
                continue;
            };
            if c.verts.len() == c.edges.len() && !cell_contains(self, c, [s.pos[0], s.pos[1]]) {
                push(Error, Some(s.cell), format!("spawn {i} lies outside its cell"))
            }
            if s.pos[2] < 0 || c.floor_h as i64 + s.pos[2] as i64 >= c.ceil_h as i64 {
                push(Warning, Some(s.cell), format!("spawn {i}: height {} is outside the cell's headroom", s.pos[2]))
            }
        }
        for (i, f) in self.fixtures.iter().enumerate() {
            let finite = f.color.iter().chain([f.intensity, f.radius].iter()).all(|v| v.is_finite());
            if !finite || f.color.iter().any(|&v| v < 0.0) || f.intensity < 0.0 || f.radius < 0.0 {
                push(Error, None, format!("fixture {i}: colour, intensity and radius must be finite and non-negative"))
            }
            if f.light.is_some_and(|l| l as usize >= self.lights.len()) {
                push(Error, Some(f.cell), format!("fixture {i}: invalid light"))
            }
            let Some(c) = self.cells.get(f.cell as usize) else {
                push(Error, None, format!("fixture {i}: invalid cell {}", f.cell));
                continue;
            };
            if c.verts.len() == c.edges.len() && !cell_contains(self, c, [f.pos[0], f.pos[1]]) {
                push(Warning, Some(f.cell), format!("fixture {i} lies outside its cell"))
            }
            if f.pos[2] < 0 || c.floor_h as i64 + f.pos[2] as i64 > c.ceil_h as i64 {
                push(Warning, Some(f.cell), format!("fixture {i}: height {} is outside the cell's floor-to-ceiling range", f.pos[2]))
            }
        }
        for (i, p) in self.props.iter().enumerate() {
            if self.cells.get(p.cell as usize).is_none() {
                push(Error, None, format!("prop {i}: invalid cell {}", p.cell));
            }
            if !p.facing.is_finite() || p.extent.is_some_and(|e| e.iter().any(|v| !v.is_finite())) {
                push(Error, Some(p.cell), format!("prop {i}: facing and extent must be finite"))
            }
        }
        for (i, c) in self.cells.iter().enumerate() {
            let id = Some(i as CellId);
            let n = c.verts.len();
            if !(3..=8).contains(&n) {
                push(Error, id, format!("expected 3..=8 vertices, found {n}"))
            }
            if n != c.edges.len() {
                push(Error, id, "edge count differs from vertex count".into());
                continue;
            }
            if c.platform.is_none() && c.ceil_h <= c.floor_h {
                push(Error, id, "ceiling must be above floor".into())
            }
            if c.teleport.is_some_and(|t| t as usize >= self.cells.len()) {
                push(Error, id, "invalid teleport destination".into())
            }
            if c.medium.is_some_and(|m| m as usize >= self.media.len()) {
                push(Error, id, "invalid medium".into())
            }
            let platform_cell = |t: u32| self.cells.get(t as usize).is_some_and(|x| x.platform.is_some());
            if let Some(t) = c.trigger {
                let ok = match t.effect {
                    TriggerEffect::PlatformOn | TriggerEffect::PlatformOff => platform_cell(t.target),
                    TriggerEffect::LightOn | TriggerEffect::LightOff => (t.target as usize) < self.lights.len(),
                };
                if !ok {
                    push(Error, id, format!("trigger target {} is not a valid {:?} target", t.target, t.effect))
                }
            }
            for (j, sw) in c.edges.iter().enumerate().filter_map(|(j, e)| Some((j, e.switch?))) {
                let ok = match sw.kind {
                    SwitchKind::Platform => platform_cell(sw.target),
                    SwitchKind::Light => (sw.target as usize) < self.lights.len(),
                    SwitchKind::Channel => sw.target != 0,
                    _ => true,
                };
                if !ok {
                    push(Error, id, format!("edge {j}: switch target {} is invalid for {:?}", sw.target, sw.kind))
                }
            }
            let mut points = vec![];
            for &v in &c.verts {
                if let Some(&p) = self.vertices.get(v as usize) {
                    points.push(p)
                } else {
                    push(Error, id, format!("invalid vertex {v}"))
                }
            }
            if (3..=8).contains(&n) && points.len() == n {
                // Coincident consecutive points: a zero-length edge. Harmless, but a sign that the
                // producer should have merged the vertices.
                let mut distinct = points.clone();
                distinct.dedup();
                if distinct.len() > 1 && distinct.first() == distinct.last() {
                    distinct.pop();
                }
                if distinct.len() != n {
                    push(Warning, id, format!("{} zero-length edge(s)", n - distinct.len()))
                }
                if !convex(&distinct) {
                    push(Error, id, "expected a convex counter-clockwise polygon with positive area".into())
                }
            }
            let walls = c.edges.iter().flat_map(|e| [&e.wall, &e.upper, &e.lower]).flatten();
            for s in [&c.floor, &c.ceiling].into_iter().chain(walls) {
                if s.material as usize >= self.materials.len() {
                    push(Error, id, format!("invalid material {}", s.material))
                }
                if let Some(l) = s.light.filter(|&l| l as usize >= self.lights.len()) {
                    push(Error, id, format!("invalid light {l}"))
                }
            }
            for (j, e) in c.edges.iter().enumerate() {
                let Some(k) = e.neighbor else {
                    if e.wall.is_none() {
                        push(Warning, id, format!("edge {j}: solid edge has no wall surface"))
                    }
                    if e.blocks {
                        push(Warning, id, format!("edge {j}: `blocks` set on a solid edge (no neighbour)"))
                    }
                    continue;
                };
                let other = self.cells.get(k as usize);
                let valid = other.is_some_and(|other| {
                    other.verts.iter().enumerate().any(|(t, &v)| {
                        v == c.verts[(j + 1) % n]
                            && other.verts[(t + 1) % other.verts.len()] == c.verts[j]
                            && other.edges.get(t).is_some_and(|back| back.neighbor == id)
                    })
                });
                if !valid {
                    push(Error, id, format!("edge {j}: missing reciprocal portal in cell {k}"));
                    continue;
                }
                let other = other.unwrap();
                let back_blocks = other.verts.iter().enumerate().any(|(t, &v)| {
                    v == c.verts[(j + 1) % n] && other.edges.get(t).is_some_and(|b| b.neighbor == id && b.blocks)
                });
                if e.blocks != back_blocks {
                    push(Warning, id, format!("edge {j}: `blocks` differs from the reciprocal edge in cell {k}"))
                }
                if other.ceil_h < c.ceil_h && e.upper.is_none() {
                    push(Warning, id, format!("edge {j}: portal needs an upper wall surface"))
                }
                if other.floor_h > c.floor_h && e.lower.is_none() {
                    push(Warning, id, format!("edge {j}: portal needs a lower wall surface"))
                }
            }
        }
        issues
    }
}
