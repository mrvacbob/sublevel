//! What the player has seen and stood in, for the map and for a future guide to unexplored
//! areas. Plain per-cell flags that live for the session; `flags` / `from_flags` are all a save
//! file would need.

use sl_map::{Cell, CellId, Level, SurfaceMode, UNITS};

use crate::geom::roof;
use crate::{CLIMB, HEIGHT, REACH, SWIM_DEPTH, surface};

/// The cell has been in view.
pub const SEEN: u8 = 1;
/// The player has been in the cell (implies seen).
pub const VISITED: u8 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exploration {
    flags: Vec<u8>,
    version: u64,
}

impl Exploration {
    pub fn new(cells: usize) -> Self {
        Self { flags: vec![0; cells], version: 0 }
    }

    pub fn from_flags(flags: Vec<u8>) -> Self {
        Self { flags, version: 0 }
    }

    /// One byte of [`SEEN`] / [`VISITED`] per cell.
    pub fn flags(&self) -> &[u8] {
        &self.flags
    }

    /// Changes whenever a flag does.
    pub fn version(&self) -> u64 {
        self.version
    }

    fn set(&mut self, cell: CellId, bits: u8) {
        if let Some(f) = self.flags.get_mut(cell as usize)
            && *f & bits != bits
        {
            *f |= bits;
            self.version += 1;
        }
    }

    pub fn see(&mut self, cell: CellId) {
        self.set(cell, SEEN);
    }

    pub fn visit(&mut self, cell: CellId) {
        self.set(cell, SEEN | VISITED);
    }

    pub fn known(&self, cell: CellId) -> bool {
        self.flags.get(cell as usize).is_some_and(|&f| f != 0)
    }

    pub fn seen(&self) -> impl Iterator<Item = CellId> + '_ {
        self.cells_with(u8::MAX)
    }

    pub fn visited(&self) -> impl Iterator<Item = CellId> + '_ {
        self.cells_with(VISITED)
    }

    /// Cells that have any of `bits` set.
    fn cells_with(&self, bits: u8) -> impl Iterator<Item = CellId> + '_ {
        self.flags.iter().enumerate().filter(move |(_, f)| **f & bits != 0).map(|(i, _)| i as CellId)
    }

    /// Known cells with an unknown neighbour through a passable portal (or teleporter): where
    /// there is still somewhere new to go.
    pub fn frontier(&self, level: &Level) -> Vec<CellId> {
        (0..level.cells.len() as CellId)
            .filter(|&c| self.known(c) && ways_on(level, c).any(|n| !self.known(n)))
            .collect()
    }
}

/// Whether the player could go through edge `edge` out of `cell` into its neighbour, by the
/// walker's rules: not `blocks`, wide enough to matter, with standing room, and no higher than a
/// jump (or a climb out of deep liquid). A platform counts as passable if either end of its
/// travel leaves room; whether anything operates it is not considered. One-way: dropping off a
/// ledge is fine, getting back up may not be.
pub fn passable(level: &Level, cell: CellId, edge: usize) -> bool {
    let Some(c) = level.cells.get(cell as usize) else { return false };
    let Some(e) = c.edges.get(edge) else { return false };
    let Some(n) = e.neighbor.and_then(|n| level.cells.get(n as usize)) else { return false };
    if e.blocks {
        return false;
    }
    let vertex = |i: usize| c.verts.get(i % c.verts.len().max(1)).and_then(|&v| level.vertices.get(v as usize));
    let (Some(a), Some(b)) = (vertex(edge), vertex(edge + 1)) else { return false };
    if (a[0] as f64 - b[0] as f64).hypot(a[1] as f64 - b[1] as f64) < MIN_WIDTH {
        return false;
    }
    if c.platform.is_some() || n.platform.is_some() {
        return opens(c) && opens(n);
    }
    let floor = c.floor_h.max(n.floor_h) as f64;
    let rise = n.floor_h as f64 - c.floor_h as f64;
    let climbs = surface(level, c).is_some_and(|s| s - c.floor_h as f64 > SWIM_DEPTH && n.floor_h as f64 <= s + CLIMB);
    roof(c).min(roof(n)) - floor >= HEIGHT && (rise <= REACH || climbs)
}

/// Portals narrower than this (map units) are slivers. Runs of short collinear ones still count.
const MIN_WIDTH: f64 = 0.1 * UNITS as f64;

/// Not a platform, or one with standing room now or at the far end of its travel.
fn opens(c: &Cell) -> bool {
    c.platform.as_ref().is_none_or(|p| {
        let far = if c.ceiling.mode == SurfaceMode::Sky { f64::INFINITY } else { p.ceil_to.unwrap_or(c.ceil_h) as f64 };
        p.is_door || roof(c) - c.floor_h as f64 >= HEIGHT || far - p.floor_to.unwrap_or(c.floor_h) as f64 >= HEIGHT
    })
}

/// Cells reachable in one step from `cell`.
pub fn ways_on(level: &Level, cell: CellId) -> impl Iterator<Item = CellId> + '_ {
    level.cells.get(cell as usize).into_iter().flat_map(move |c| {
        (0..c.edges.len()).filter(move |&i| passable(level, cell, i)).filter_map(|i| c.edges[i].neighbor).chain(c.teleport.filter(|&t| (t as usize) < level.cells.len()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sl_map::{Edge, Surface};

    /// A row of three cells; the frontier follows what is known and stops at blocked portals.
    #[test]
    fn frontier_is_where_unknown_cells_start() {
        let mut level = Level { vertices: vec![[0, 0], [1024, 0], [1024, 1024], [0, 1024]], ..Default::default() };
        let s = Surface { material: 0, offset: [0; 2], light: None, mode: SurfaceMode::Normal };
        for i in 0..3u32 {
            let mut edges = vec![Edge::default(); 4];
            edges[1].neighbor = (i < 2).then(|| i + 1);
            edges[3].neighbor = i.checked_sub(1);
            level.cells.push(Cell {
                verts: vec![0, 1, 2, 3],
                edges,
                floor_h: 0,
                ceil_h: 2048,
                floor: s.clone(),
                ceiling: s.clone(),
                medium: None,
                platform: None,
                teleport: None,
                trigger: None,
                tags: vec![],
            });
        }
        let mut e = Exploration::new(3);
        assert!(e.frontier(&level).is_empty());
        e.visit(0);
        assert_eq!(e.frontier(&level), [0]);
        e.see(1);
        assert_eq!(e.frontier(&level), [1]);
        // A ledge above jump reach is no way on, but dropping off it is.
        level.cells[2].floor_h = 1800;
        level.cells[2].ceil_h = 4096;
        level.cells[1].ceil_h = 4096;
        assert!(e.frontier(&level).is_empty());
        assert!(passable(&level, 2, 3));
        level.cells[2].floor_h = 0;
        assert_eq!(e.frontier(&level), [1]);
        level.cells[1].edges[1].blocks = true;
        assert!(e.frontier(&level).is_empty());
        assert_eq!((e.seen().count(), e.visited().count()), (2, 1));
    }
}
