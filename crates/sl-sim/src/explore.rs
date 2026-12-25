//! What the player has seen and stood in, for the map and for a future guide to unexplored
//! areas. Plain per-cell flags that live for the session; `flags` / `from_flags` are all a save
//! file would need.

use sl_map::{Cell, CellId, Level, SurfaceMode};

use crate::HEIGHT;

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
        self.flags.iter().enumerate().filter(|(_, f)| **f != 0).map(|(i, _)| i as CellId)
    }

    pub fn visited(&self) -> impl Iterator<Item = CellId> + '_ {
        self.flags.iter().enumerate().filter(|(_, f)| **f & VISITED != 0).map(|(i, _)| i as CellId)
    }

    /// Known cells with an unknown neighbour through a passable portal (or teleporter): where
    /// there is still somewhere new to go.
    pub fn frontier(&self, level: &Level) -> Vec<CellId> {
        (0..level.cells.len() as CellId)
            .filter(|&c| self.known(c) && ways_on(level, c).any(|n| !self.known(n)))
            .collect()
    }
}

/// Whether edge `edge` of `cell` is a portal the player could go through: not `blocks`, and with
/// standing room, or next to a platform (which may make room). Step height is not considered.
pub fn passable(level: &Level, cell: CellId, edge: usize) -> bool {
    let Some(c) = level.cells.get(cell as usize) else { return false };
    let Some(e) = c.edges.get(edge) else { return false };
    let Some(n) = e.neighbor.and_then(|n| level.cells.get(n as usize)) else { return false };
    let roof = |c: &Cell| if c.ceiling.mode == SurfaceMode::Sky { f64::INFINITY } else { c.ceil_h as f64 };
    !e.blocks && (c.platform.is_some() || n.platform.is_some() || roof(c).min(roof(n)) - c.floor_h.max(n.floor_h) as f64 >= HEIGHT)
}

/// Cells reachable in one step from `cell`.
pub fn ways_on(level: &Level, cell: CellId) -> impl Iterator<Item = CellId> + '_ {
    level.cells.get(cell as usize).into_iter().flat_map(move |c| {
        (0..c.edges.len()).filter(move |&i| passable(level, cell, i)).filter_map(|i| c.edges[i].neighbor).chain(c.teleport)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sl_map::{Edge, Surface};

    /// A row of three cells; the frontier follows what is known and stops at blocked portals.
    #[test]
    fn frontier_is_where_unknown_cells_start() {
        let mut level = Level { vertices: vec![[0, 0]; 4], ..Default::default() };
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
        level.cells[1].edges[1].blocks = true;
        assert!(e.frontier(&level).is_empty());
        assert_eq!((e.seen().count(), e.visited().count()), (2, 1));
    }
}
