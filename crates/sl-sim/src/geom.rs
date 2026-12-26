//! Small geometry helpers over the level: points in map XY, cell heights and edges.
use glam::DVec2 as V;
use sl_map::{Cell, CellId, Level, SurfaceMode};

/// A map XY position as a vector.
pub(crate) fn point(p: [i32; 2]) -> V {
    V::from_array(p.map(f64::from))
}

/// The end points of edge `i` of `c` (cells wind counter-clockwise).
pub fn edge(l: &Level, c: &Cell, i: usize) -> (V, V) {
    let (a, b) = l.edge_points(c, i);
    (point(a), point(b))
}

/// Unit vector for a view yaw (0 = +X, toward +Y).
pub(crate) fn heading(yaw: f64) -> V {
    V::new(yaw.cos(), yaw.sin())
}

/// Unit normal of edge `a`-`b` pointing into its cell (cells wind counter-clockwise).
pub(crate) fn inward(a: V, b: V) -> V {
    (b - a).perp().normalize_or_zero()
}

/// Ceiling height for collision: a sky is no ceiling.
pub fn roof(c: &Cell) -> f64 {
    if c.ceiling.mode == SurfaceMode::Sky {
        f64::INFINITY
    } else {
        c.ceil_h as f64
    }
}

/// The edges of `c` as segments, with the cell one can walk into through each.
pub(crate) fn segments<'a>(l: &'a Level, c: &'a Cell) -> impl Iterator<Item = (V, V, Option<CellId>)> + 'a {
    c.edges.iter().enumerate().map(move |(i, e)| {
        let (a, b) = edge(l, c, i);
        // A `blocks` portal (observation window, forcefield) is see-through but solid.
        (a, b, if e.blocks { None } else { e.neighbor })
    })
}

/// Liquid surface height in `c`, if there is liquid above its floor.
pub fn surface(l: &Level, c: &Cell) -> Option<f64> {
    let m = l.media.get(c.medium? as usize)?;
    (m.height > c.floor_h).then_some(m.height as f64)
}

/// The point of segment `a`-`b` closest to `p`.
pub(crate) fn nearest(p: V, a: V, b: V) -> V {
    let e = b - a;
    a + e * ((p - a).dot(e) / e.length_squared().max(1.)).clamp(0., 1.)
}

/// Centre of a cell: the mean of its vertices (cells are convex).
pub fn cell_centroid(l: &Level, c: &Cell) -> V {
    let n = c.verts.len().max(1) as f64;
    c.verts.iter().filter_map(|&v| l.vertices.get(v as usize)).fold(V::ZERO, |a, &p| a + point(p)) / n
}
