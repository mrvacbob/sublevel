//! Last pass over a converted level: surfaces the source left without a usable texture borrow
//! one from their surroundings. The original never showed them (no side on the line, or a door
//! cell's floor and ceiling with the door shut); we open doors, so they come into view.

use sl_map::{Cell, Edge, Material, Surface, SurfaceMode};

const WORLD: i32 = 1024;

/// A wall surface's place: cell, edge, and which of `wall`, `upper`, `lower`.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Wall,
    Upper,
    Lower,
}

fn get(e: &Edge, p: Part) -> Option<&Surface> {
    match p {
        Part::Wall => e.wall.as_ref(),
        Part::Upper => e.upper.as_ref(),
        Part::Lower => e.lower.as_ref(),
    }
}

struct Level<'a> {
    vertices: &'a [[i32; 2]],
    cells: &'a [Cell],
    materials: &'a [Material],
    /// Per material: a donor of last choice (see [`second_choice`]).
    second: &'a [bool],
    /// Offsets may be carried across a corner (false with mirrored wall images).
    continue_u: bool,
}

impl Level<'_> {
    fn usable(&self, s: &Surface) -> bool {
        self.materials.get(s.material as usize).is_some_and(|m| m.texture.is_some())
    }

    fn sky_ceiling(&self, c: usize) -> bool {
        self.cells[c].ceiling.mode == SurfaceMode::Sky
    }

    fn ends(&self, c: usize, k: usize) -> (u32, u32) {
        let v = &self.cells[c].verts;
        (v[k], v[(k + 1) % v.len()])
    }

    fn len(&self, c: usize, k: usize) -> i32 {
        let (a, b) = self.ends(c, k);
        let (a, b) = (self.vertices[a as usize], self.vertices[b as usize]);
        f64::from(a[0] - b[0]).hypot(f64::from(a[1] - b[1])).round() as i32
    }

    /// World height that a wall surface's v runs down from.
    fn top(&self, c: usize, k: usize, p: Part) -> i32 {
        match (p, self.cells[c].edges[k].neighbor) {
            (Part::Lower, Some(n)) => self.cells[n as usize].floor_h,
            _ => self.cells[c].ceil_h,
        }
    }

    /// The donor surface at `(c, k, p)` moved to the target: rows stay level with the donor's,
    /// and if the two edges meet at a corner the columns carry on round it.
    fn moved(&self, donor: (usize, usize, Part), to: (usize, usize, Part)) -> Option<Surface> {
        let (dc, dk, dp) = donor;
        let (c, k, p) = to;
        let mut s = get(&self.cells[dc].edges[dk], dp)?.clone();
        s.offset[1] = (s.offset[1] + self.top(dc, dk, dp) - self.top(c, k, p)).rem_euclid(WORLD);
        let ((a, b), (da, db)) = (self.ends(c, k), self.ends(dc, dk));
        // u is `offset` at an edge's second vertex and `offset + length` at its first.
        let shared = [a, b].into_iter().find(|&v| v == da || v == db);
        if let (true, Some(v)) = (self.continue_u && (a, b) != (da, db) && (a, b) != (db, da), shared) {
            let at = s.offset[0] + if v == da { self.len(dc, dk) } else { 0 };
            s.offset[0] = (at - if v == a { self.len(c, k) } else { 0 }).rem_euclid(WORLD);
        }
        Some(s)
    }

    /// The best donor among `from`: the first plain one, else (with `any`) the first usable one,
    /// switch panels last. Plain excludes [`second_choice`] pictures, the edge a switch is on
    /// (a copy looks like a switch that does not work), and sky unless the target stands under it.
    fn pick(&self, c: usize, from: &[(usize, usize, Part)], any: bool) -> Option<(usize, usize, Part)> {
        from.iter()
            .copied()
            .filter_map(|(dc, dk, dp)| {
                let e = &self.cells[dc].edges[dk];
                let s = get(e, dp).filter(|s| self.usable(s))?;
                let sky = s.mode == SurfaceMode::Sky && !self.sky_ceiling(c);
                Some(((e.switch.is_some(), sky, self.is_second(s)), (dc, dk, dp)))
            })
            .filter(|&(rank, _)| any || rank == (false, false, false))
            .min_by_key(|&(rank, _)| rank)
            .map(|(_, d)| d)
    }

    fn is_second(&self, s: &Surface) -> bool {
        self.second.get(s.material as usize).copied().unwrap_or(false)
    }

    fn wall(&self, c: usize, k: usize, p: Part, stage: Stage) -> Option<Surface> {
        let cell = &self.cells[c];
        let n = cell.edges.len();
        // An upper piece between two open skies is sky.
        if let (Part::Upper, Some(nb)) = (p, cell.edges[k].neighbor)
            && self.sky_ceiling(c)
            && self.sky_ceiling(nb as usize)
            && self.usable(&cell.ceiling)
        {
            return Some(cell.ceiling.clone());
        }
        // This cell's other edges, nearest first.
        let around: Vec<usize> = (1..=n / 2).flat_map(|d| [(k + d) % n, (k + n - d) % n]).collect();
        let neighbours: Vec<usize> = cell.edges.iter().filter_map(|e| e.neighbor).map(|x| x as usize).collect();
        let solid = |dc: usize, dk: usize| self.cells[dc].edges[dk].neighbor.is_none();

        let own: Vec<_> = [Part::Upper, Part::Lower].into_iter().filter(|&q| q != p).map(|q| (c, k, q)).collect();
        let walls: Vec<_> = around.iter().filter(|&&j| solid(c, j)).map(|&j| (c, j, Part::Wall)).collect();
        let (a, b) = self.ends(c, k);
        let meets = |dc: usize, dk: usize| {
            let (x, y) = self.ends(dc, dk);
            [x, y].iter().any(|&v| v == a || v == b)
        };
        let all_walls: Vec<_> = neighbours
            .iter()
            .flat_map(|&dc| (0..self.cells[dc].edges.len()).map(move |dk| (dc, dk)))
            .flat_map(|(dc, dk)| {
                let parts: &[Part] = if solid(dc, dk) { &[Part::Wall] } else { &[Part::Upper, Part::Lower] };
                parts.iter().map(move |&q| (dc, dk, q))
            })
            .collect();
        let corner: Vec<_> = all_walls.iter().copied().filter(|&(dc, dk, q)| q == Part::Wall && meets(dc, dk)).collect();
        let pieces: Vec<_> = around
            .iter()
            .filter(|&&j| !solid(c, j))
            .flat_map(|&j| [(c, j, Part::Upper), (c, j, Part::Lower)])
            .collect();

        for group in [own, walls, corner, pieces, all_walls] {
            if let Some(d) = self.pick(c, &group, stage != Stage::Plain) {
                return self.moved(d, (c, k, p));
            }
        }
        // Last resort: the floor or ceiling picture, rows fixed to world height.
        if stage != Stage::Crossed {
            return None;
        }
        let top = self.top(c, k, p);
        [&cell.floor, &cell.ceiling].into_iter().find(|s| self.usable(s) && s.mode != SurfaceMode::Sky).map(|s| Surface {
            offset: [0, (-top).rem_euclid(WORLD)],
            ..s.clone()
        })
    }

    /// A floor or ceiling: the same surface of an adjoining cell (their uv are world positions,
    /// so the offset carries over unchanged).
    fn flat(&self, c: usize, ceiling: bool, stage: Stage) -> Option<Surface> {
        let cell = &self.cells[c];
        let of = |x: &Cell| if ceiling { x.ceiling.clone() } else { x.floor.clone() };
        cell.edges
            .iter()
            .filter_map(|e| e.neighbor)
            .map(|n| &self.cells[n as usize])
            .filter_map(|n| {
                let s = of(n);
                // A low ceiling beside an open sky is a lintel, not more sky.
                let lintel = s.mode == SurfaceMode::Sky && cell.ceil_h < n.ceil_h;
                (self.usable(&s) && !lintel && (stage != Stage::Plain || !self.is_second(&s))).then_some(s)
            })
            .min_by_key(|s| (s.mode == SurfaceMode::Sky, self.is_second(s)))
    }

    /// A floor or ceiling with no neighbour to copy: the nearest of this cell's walls.
    fn flat_from_walls(&self, c: usize, ceiling: bool) -> Option<Surface> {
        let n = self.cells[c].edges.len();
        let from: Vec<_> = (0..n).flat_map(|k| [Part::Wall, Part::Upper, Part::Lower].map(|p| (c, k, p))).collect();
        let from: Vec<_> = from.into_iter().filter(|&(_, k, p)| p != Part::Wall || self.cells[c].edges[k].neighbor.is_none()).collect();
        let (dc, dk, dp) = self.pick(c, &from, true)?;
        let s = get(&self.cells[dc].edges[dk], dp)?;
        // Walls that are all sky make a slot of sky, but never a floor of it.
        (ceiling || s.mode != SurfaceMode::Sky).then(|| Surface { offset: [0, 0], ..s.clone() })
    }
}

/// How far the search for donors has relaxed. Each stage runs until nothing more spreads.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    /// Plain wall pictures on walls, plain floors on floors.
    Plain,
    /// Lamps, panels, gratings and stray sky too.
    Any,
    /// A wall picture on a floor, or the reverse.
    Crossed,
}

/// Materials that repeat badly over a surface they were not drawn for: `poor` ones (the caller's
/// list: lit or see-through pictures) and those used mostly on switches.
fn second_choice(cells: &[Cell], poor: &[bool]) -> Vec<bool> {
    let (mut on_switch, mut all) = (vec![0u32; poor.len()], vec![0u32; poor.len()]);
    for e in cells.iter().flat_map(|c| &c.edges) {
        for s in [&e.wall, &e.upper, &e.lower].into_iter().flatten() {
            let i = s.material as usize;
            if i < poor.len() {
                all[i] += 1;
                on_switch[i] += e.switch.is_some() as u32;
            }
        }
    }
    poor.iter().enumerate().map(|(i, &p)| p || on_switch[i] * 2 > all[i]).collect()
}

/// Gives every texture-less surface a donor where one can be found, spreading outward through
/// runs of untextured cells. `poor` marks materials to borrow only when nothing plain offers.
/// Returns (surfaces filled, see-through middles removed).
pub(crate) fn fill(vertices: &[[i32; 2]], cells: &mut [Cell], materials: &[Material], poor: &[bool], continue_u: bool) -> (usize, usize) {
    let (mut filled, mut removed) = (0, 0);
    // A see-through middle with no picture is an opening, not a wall.
    let hole = |s: &Surface| materials.get(s.material as usize).is_none_or(|m| m.texture.is_none());
    for e in cells.iter_mut().flat_map(|c| &mut c.edges).filter(|e| e.neighbor.is_some()) {
        if e.wall.as_ref().is_some_and(hole) {
            e.wall = None;
            removed += 1;
        }
    }
    let second = second_choice(cells, poor);
    let bare = |c: &Cell| {
        hole(&c.floor) || hole(&c.ceiling) || c.edges.iter().any(|e| [&e.wall, &e.upper, &e.lower].into_iter().flatten().any(hole))
    };
    for stage in [Stage::Plain, Stage::Any, Stage::Crossed] {
        // Each round reads the previous round's result, so the order of cells does not matter,
        // and looks only at cells near something that changed, so a long run of bare cells costs
        // no more than its length.
        let mut active: Vec<usize> = (0..cells.len()).filter(|&c| bare(&cells[c])).collect();
        while !active.is_empty() {
            let lv = Level { vertices, cells, materials, second: &second, continue_u };
            let mut walls: Vec<(usize, usize, Part, Surface)> = Vec::new();
            let mut flats: Vec<(usize, bool, Surface)> = Vec::new();
            for &c in &active {
                let cell = &lv.cells[c];
                for (k, e) in cell.edges.iter().enumerate() {
                    for p in [Part::Wall, Part::Upper, Part::Lower] {
                        if get(e, p).is_some_and(|s| !lv.usable(s)) {
                            walls.extend(lv.wall(c, k, p, stage).map(|s| (c, k, p, s)));
                        }
                    }
                }
                for (ceiling, s) in [(false, &cell.floor), (true, &cell.ceiling)] {
                    if !lv.usable(s) {
                        let donor = lv.flat(c, ceiling, stage).or_else(|| if stage == Stage::Crossed { lv.flat_from_walls(c, ceiling) } else { None });
                        flats.extend(donor.map(|d| (c, ceiling, d)));
                    }
                }
            }
            filled += walls.len() + flats.len();
            let mut near: Vec<usize> = walls.iter().map(|w| w.0).chain(flats.iter().map(|f| f.0)).collect();
            near.dedup();
            let around: Vec<usize> = near.iter().flat_map(|&c| &cells[c].edges).filter_map(|e| e.neighbor).map(|n| n as usize).collect();
            near.extend(around);
            near.sort_unstable();
            near.dedup();
            for (c, k, p, s) in walls {
                let e = &mut cells[c].edges[k];
                match p {
                    Part::Wall => e.wall = Some(s),
                    Part::Upper => e.upper = Some(s),
                    Part::Lower => e.lower = Some(s),
                }
            }
            for (c, ceiling, s) in flats {
                let cell = &mut cells[c];
                *(if ceiling { &mut cell.ceiling } else { &mut cell.floor }) = s;
            }
            active = near.into_iter().filter(|&c| bare(&cells[c])).collect();
        }
    }
    (filled, removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_wall_carries_on_from_its_corner() {
        let mat = |texture: Option<&str>| Material { texture: texture.map(String::from), ..Default::default() };
        let surface = |material, offset| Surface { material, offset, light: None, mode: SurfaceMode::Normal };
        let wall = |material, offset| Edge { wall: Some(surface(material, offset)), ..Default::default() };
        let mut cells = vec![Cell {
            verts: vec![0, 1, 2, 3],
            edges: vec![wall(0, [0, 0]), wall(1, [100, 7]), wall(0, [0, 0]), wall(0, [0, 0])],
            floor_h: 0,
            ceil_h: 1024,
            floor: surface(0, [0, 0]),
            ceiling: surface(1, [0, 0]),
            medium: None,
            platform: None,
            teleport: None,
            trigger: None,
            tags: Vec::new(),
        }];
        let vertices = [[0, 0], [300, 0], [300, 300], [0, 300]];
        let (filled, _) = fill(&vertices, &mut cells, &[mat(None), mat(Some("a.png"))], &[false; 2], true);
        assert_eq!(filled, 4);
        // Edge 0 lies to the right of edge 1, which is 300 long.
        assert_eq!(cells[0].edges[0].wall, Some(surface(1, [400, 7])));
        assert!(cells[0].edges.iter().all(|e| e.wall.as_ref().unwrap().material == 1) && cells[0].floor.material == 1);

        // A lamp is passed over for the plain wall further round.
        cells[0].edges = vec![wall(0, [0, 0]), wall(2, [0, 0]), wall(1, [0, 0]), wall(2, [0, 0])];
        fill(&vertices, &mut cells, &[mat(None), mat(Some("a.png")), mat(Some("lamp.png"))], &[false, false, true], true);
        assert_eq!(cells[0].edges[0].wall.as_ref().unwrap().material, 1);
    }
}
