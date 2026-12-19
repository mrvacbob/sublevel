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

// Every vertex must lie on or left of every directed edge. This also rejects stars.
// Promote only when extreme i32 coordinates overflow an i64 determinant.
fn convex(points: &[[i32; 2]]) -> bool {
    let mut positive = false;
    for (i, &[x, y]) in points.iter().enumerate() {
        let [u, v] = points[(i + 1) % points.len()];
        if points[..i].contains(&[x, y]) {
            return false;
        }
        let dx = u as i64 - x as i64;
        let dy = v as i64 - y as i64;
        for &[a, b] in points {
            let ax = a as i64 - x as i64;
            let by = b as i64 - y as i64;
            let cross = dx
                .checked_mul(by)
                .and_then(|p| p.checked_sub(dy.checked_mul(ax)?))
                .unwrap_or_else(|| {
                    (dx as i128 * by as i128 - dy as i128 * ax as i128).signum() as i64
                });
            if cross < 0 {
                return false;
            }
            positive |= cross > 0;
        }
    }
    positive
}

impl Level {
    pub fn validate(&self) -> Vec<Issue> {
        let mut issues = vec![];
        let mut error = |cell, message: String| {
            issues.push(Issue {
                severity: Severity::Error,
                cell,
                message,
            })
        };
        if self.version != FORMAT_VERSION {
            error(None, format!("unsupported version {}", self.version))
        }
        for (i, m) in self.media.iter().enumerate() {
            if m.material
                .is_some_and(|id| id as usize >= self.materials.len())
            {
                error(None, format!("medium {i}: invalid material"))
            }
        }
        for (i, s) in self.spawns.iter().enumerate() {
            if s.cell as usize >= self.cells.len() {
                error(None, format!("spawn {i}: invalid cell {}", s.cell))
            }
        }
        for (i, c) in self.cells.iter().enumerate() {
            let id = Some(i as CellId);
            let n = c.verts.len();
            if !(3..=8).contains(&n) {
                error(id, format!("expected 3..=8 vertices, found {n}"))
            }
            if n != c.edges.len() {
                error(id, "edge count differs from vertex count".into())
            }
            if c.platform.is_none() && c.ceil_h <= c.floor_h {
                error(id, "ceiling must be above floor".into())
            }
            if c.medium.is_some_and(|m| m as usize >= self.media.len()) {
                error(id, "invalid medium".into())
            }
            let mut points = vec![];
            for &v in &c.verts {
                if let Some(&p) = self.vertices.get(v as usize) {
                    points.push(p)
                } else {
                    error(id, format!("invalid vertex {v}"))
                }
            }
            if (3..=8).contains(&n) && points.len() == n && !convex(&points) {
                error(id, "expected a convex counter-clockwise polygon".into())
            }
            let walls = c
                .edges
                .iter()
                .flat_map(|e| [&e.wall, &e.upper, &e.lower])
                .flatten();
            for s in [&c.floor, &c.ceiling].into_iter().chain(walls) {
                if s.material as usize >= self.materials.len() {
                    error(id, format!("invalid material {}", s.material))
                }
                if let Some(l) = s.light.filter(|&l| l as usize >= self.lights.len()) {
                    error(id, format!("invalid light {l}"))
                }
            }
            for (j, e) in c.edges.iter().enumerate() {
                let Some(k) = e.neighbor else { continue };
                let valid = j < n
                    && self.cells.get(k as usize).is_some_and(|other| {
                        other.verts.iter().enumerate().any(|(t, &v)| {
                            v == c.verts[(j + 1) % n]
                                && other.verts[(t + 1) % other.verts.len()] == c.verts[j]
                                && other.edges.get(t).is_some_and(|back| back.neighbor == id)
                        })
                    });
                if !valid {
                    error(
                        id,
                        format!("edge {j}: missing reciprocal portal in cell {k}"),
                    )
                }
            }
        }
        issues
    }
}
