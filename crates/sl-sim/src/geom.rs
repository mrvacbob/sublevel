//! Small geometry helpers over the level: points in map XY, cell heights and edges.
use glam::DVec2 as V;
use sl_map::{Cell, CellId, Level, SurfaceMode, VertexId};

pub(crate) fn vertex(l: &Level, v: VertexId) -> V {
    V::from_array(l.vertices[v as usize].map(f64::from))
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
pub(crate) fn roof(c: &Cell) -> f64 {
    if c.ceiling.mode == SurfaceMode::Sky {
        f64::INFINITY
    } else {
        c.ceil_h as f64
    }
}

/// The edges of `c` as segments, with the cell one can walk into through each.
pub(crate) fn segments<'a>(l: &'a Level, c: &'a Cell) -> impl Iterator<Item = (V, V, Option<CellId>)> + 'a {
    let point = |i: usize| vertex(l, c.verts[i % c.verts.len()]);
    c.edges.iter().enumerate().map(move |(i, e)| {
        // A `blocks` portal (observation window, forcefield) is see-through but solid.
        (point(i), point(i + 1), if e.blocks { None } else { e.neighbor })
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
    c.verts.iter().filter_map(|&v| l.vertices.get(v as usize)).fold(V::ZERO, |a, p| a + V::from_array(p.map(f64::from))) / n
}
