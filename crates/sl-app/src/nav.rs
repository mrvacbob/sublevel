//! Camera cell tracking by portal-edge crossings, and a stand-in visibility walk.
//! All positions here are map units (f64).

use std::collections::VecDeque;

use sl_map::{CellId, Level, SurfaceMode, UNITS};

/// Keep the camera this far from floors, ceilings and solid walls (map units).
pub const MARGIN: f64 = UNITS as f64 * 0.08;

fn vert(level: &Level, id: u32) -> [f64; 2] {
    let [x, y] = level.vertices[id as usize];
    [x as f64, y as f64]
}

fn cross(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Signed distance of `p` from edge a->b, positive on the left (inside a CCW cell).
fn side(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt().max(1e-9);
    cross(a, b, p) / len
}

/// Vertical opening between two cells, see `sl_map::Cell::opening`.
/// For movement, a sky ceiling has no height: the fly camera may rise through it (staying in
/// the cell's footprint) and cross portals between sky cells up there.
fn ceiling_for_movement(c: &sl_map::Cell) -> f64 {
    if c.ceiling.mode == SurfaceMode::Sky { f64::INFINITY } else { c.ceil_h as f64 }
}

/// Vertical opening between two cells for movement: `sl_map::Cell::opening`, except that sky
/// ceilings do not limit it (see `ceiling_for_movement`).
fn opening(level: &Level, a: CellId, b: CellId) -> (f64, f64) {
    let (ca, cb) = (&level.cells[a as usize], &level.cells[b as usize]);
    let (lo, _) = ca.opening(cb);
    (lo as f64, ceiling_for_movement(ca).min(ceiling_for_movement(cb)))
}

/// Move from `from` to `to` at eye height `h`, starting in `cell`. Crossing a portal edge whose
/// opening contains `h` changes cell; anything else is a wall, and the move slides along it.
/// Returns the new cell and the (possibly clipped) end position.
pub fn move_point(level: &Level, mut cell: CellId, from: [f64; 2], mut to: [f64; 2], h: f64) -> (CellId, [f64; 2]) {
    let p0 = from;
    let mut came_from: Option<CellId> = None;
    for _ in 0..16 {
        let c = &level.cells[cell as usize];
        let n = c.verts.len();
        // Find the first edge (along the motion) that the segment leaves through. Edges may be
        // collinear (a portal between two solid pieces of the same wall), so a crossing only counts
        // for an edge if the hit point lies within that edge's extent. `any` is a fallback that
        // ignores extents, so numerical corner cases still never let the point escape the cell.
        let mut best: Option<(f64, usize)> = None;
        let mut any: Option<(f64, usize)> = None;
        for i in 0..n {
            let a = vert(level, c.verts[i]);
            let b = vert(level, c.verts[(i + 1) % n]);
            let s0 = side(a, b, p0);
            let s1 = side(a, b, to);
            let nb = c.edges.get(i).and_then(|e| e.neighbor);
            let solid = match nb {
                Some(nb) => {
                    let (lo, hi) = opening(level, cell, nb);
                    !(h > lo + MARGIN && h < hi - MARGIN)
                }
                None => true,
            };
            // Solid edges are kept MARGIN away; portals are crossed at the line itself.
            let limit = if solid { MARGIN } else { 0.0 };
            // Skip the portal we just came through (p0 lies behind it).
            if nb.is_some() && nb == came_from && !solid {
                continue;
            }
            if s1 >= limit || s0 < s1 {
                continue;
            }
            let t = if (s0 - s1).abs() < 1e-12 { 0.0 } else { ((s0 - limit) / (s0 - s1)).clamp(0.0, 1.0) };
            if any.is_none_or(|(bt, _)| t < bt) {
                any = Some((t, i));
            }
            let hit = [p0[0] + (to[0] - p0[0]) * t, p0[1] + (to[1] - p0[1]) * t];
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let len2 = (ex * ex + ey * ey).max(1e-9);
            let u = ((hit[0] - a[0]) * ex + (hit[1] - a[1]) * ey) / len2;
            // Solid edges get a margin of slack at their ends so door jambs keep clearance.
            let tol = if solid { 2.0 * MARGIN / len2.sqrt() } else { 1e-6 };
            if (-tol..=1.0 + tol).contains(&u) && best.is_none_or(|(bt, _)| t < bt) {
                best = Some((t, i));
            }
        }
        let Some((_, i)) = best.or(any) else { return (cell, to) };
        let a = vert(level, c.verts[i]);
        let b = vert(level, c.verts[(i + 1) % n]);
        let nb = c.edges[i].neighbor;
        let passable = nb.is_some_and(|nb| {
            let (lo, hi) = opening(level, cell, nb);
            h > lo + MARGIN && h < hi - MARGIN
        });
        if passable {
            // Cells are convex, so the edge with the smallest exit parameter is the one actually
            // crossed; the rest of the segment is handled from the neighbour.
            came_from = Some(cell);
            cell = nb.unwrap();
        } else {
            // Slide: push the end point back inside the wall line.
            let s1 = side(a, b, to);
            let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt().max(1e-9);
            let inward = [-(b[1] - a[1]) / len, (b[0] - a[0]) / len];
            let push = MARGIN - s1 + 1e-3;
            to = [to[0] + inward[0] * push, to[1] + inward[1] * push];
        }
    }
    (cell, to)
}

/// Clamp an eye height to a cell's vertical extent.
pub fn clamp_height(level: &Level, cell: CellId, h: f64) -> f64 {
    let c = &level.cells[cell as usize];
    let (lo, hi) = (c.floor_h as f64 + MARGIN, ceiling_for_movement(c) - MARGIN);
    if lo > hi { (lo + hi) * 0.5 } else { h.clamp(lo, hi) }
}

/// Breadth-first walk over open portals, at most `depth` portals from `start`.
/// A placeholder for clip-region visibility from sl-vis.
pub fn bfs_cells(level: &Level, start: CellId, depth: u32) -> Vec<CellId> {
    let mut seen = vec![false; level.cells.len()];
    let mut out = Vec::new();
    let mut q = VecDeque::new();
    if (start as usize) < level.cells.len() {
        seen[start as usize] = true;
        q.push_back((start, 0));
    }
    while let Some((c, d)) = q.pop_front() {
        out.push(c);
        if d >= depth {
            continue;
        }
        for e in &level.cells[c as usize].edges {
            let Some(nb) = e.neighbor else { continue };
            if (nb as usize) >= level.cells.len() || seen[nb as usize] {
                continue;
            }
            let (lo, hi) = opening(level, c, nb);
            if hi <= lo {
                continue;
            }
            seen[nb as usize] = true;
            q.push_back((nb, d + 1));
        }
    }
    out
}

/// Centroid of a cell's vertices, map units.
pub fn cell_centroid(level: &Level, cell: CellId) -> [f64; 2] {
    let c = &level.cells[cell as usize];
    let mut s = [0.0, 0.0];
    for &v in &c.verts {
        let p = vert(level, v);
        s[0] += p[0];
        s[1] += p[1];
    }
    let n = c.verts.len().max(1) as f64;
    [s[0] / n, s[1] / n]
}

/// `p` moved toward the cell centroid until it is at least `MARGIN` inside every edge (or as
/// far in as the cell allows). Imported spawns often sit exactly on a polygon edge, where the
/// view straight ahead is degenerate.
pub fn nudge_inside(level: &Level, cell: CellId, p: [f64; 2]) -> [f64; 2] {
    let c = &level.cells[cell as usize];
    let n = c.verts.len();
    let centre = cell_centroid(level, cell);
    let depth = |q: [f64; 2]| {
        (0..n)
            .map(|i| side(vert(level, c.verts[i]), vert(level, c.verts[(i + 1) % n]), q))
            .fold(f64::INFINITY, f64::min)
    };
    let mut best = (depth(p), p);
    for k in 1..=20 {
        let t = k as f64 / 20.0;
        let q = [p[0] + (centre[0] - p[0]) * t, p[1] + (centre[1] - p[1]) * t];
        let d = depth(q);
        if d >= MARGIN {
            return if best.0 >= MARGIN { best.1 } else { q };
        }
        if d > best.0 {
            best = (d, q);
        }
    }
    best.1
}

/// Whether `p` lies inside the cell's polygon (used only to sanity-check a `--pos` without `--cell`).
pub fn cell_contains(level: &Level, cell: CellId, p: [f64; 2]) -> bool {
    let c = &level.cells[cell as usize];
    let n = c.verts.len();
    (0..n).all(|i| side(vert(level, c.verts[i]), vert(level, c.verts[(i + 1) % n]), p) >= 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walking_through_portals_tracks_cells_and_walls_block() {
        let level = Level::from_json(include_str!("../testdata/rooms.json")).unwrap();
        let u = UNITS as f64;
        // Room 0 -> corridor 1 -> room 2, at an eye height that fits every opening on the way.
        let h = 1.5 * u;
        let (c, p) = move_point(&level, 0, [6.0 * u, 4.0 * u], [10.0 * u, 4.0 * u], h);
        assert_eq!((c, p), (1, [10.0 * u, 4.0 * u]));
        let (c, _) = move_point(&level, c, p, [16.0 * u, 4.0 * u], 2.0 * u);
        assert_eq!(c, 2);
        // Through a solid wall: stays in room 0, clipped inside.
        let (c, p) = move_point(&level, 0, [4.0 * u, 1.0 * u], [4.0 * u, -3.0 * u], h);
        assert_eq!(c, 0);
        assert!(p[1] > 0.0);
        // Too high for the corridor opening (corridor ceiling 2.5): blocked.
        let (c, _) = move_point(&level, 0, [6.0 * u, 4.0 * u], [10.0 * u, 4.0 * u], 2.8 * u);
        assert_eq!(c, 0);
        // Sky ceilings do not stop the fly camera: no height clamp, and portals between two sky
        // cells stay passable above the ceilings.
        let mut sky = level.clone();
        for c in [0, 1] {
            sky.cells[c].ceiling.mode = sl_map::SurfaceMode::Sky;
        }
        assert_eq!(clamp_height(&sky, 0, 10.0 * u), 10.0 * u);
        assert!(clamp_height(&level, 0, 10.0 * u) < 3.0 * u);
        let (c, _) = move_point(&sky, 0, [6.0 * u, 4.0 * u], [10.0 * u, 4.0 * u], 10.0 * u);
        assert_eq!(c, 1);
    }
}
