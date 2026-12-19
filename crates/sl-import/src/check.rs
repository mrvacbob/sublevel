//! Post-conversion sanity checks on a native level.

use crate::convert::spawn_inside;
use sl_map::Level;

#[derive(Debug, Default)]
pub struct Check {
    pub problems: Vec<String>,
    pub cells: usize,
    pub portal_edges: usize,
    pub wall_edges: usize,
    pub platforms: usize,
    pub doors: usize,
    pub floor_range: (i32, i32),
    pub ceil_range: (i32, i32),
    pub spawn_inside: Option<bool>,
}

pub fn check(level: &Level) -> Check {
    let mut c = Check { cells: level.cells.len(), ..Default::default() };
    let (nv, nc) = (level.vertices.len() as u32, level.cells.len() as u32);
    let mut fr = (i32::MAX, i32::MIN);
    let mut cr = (i32::MAX, i32::MIN);
    let bad = |c: &mut Check, msg: String| {
        if c.problems.len() < 50 {
            c.problems.push(msg);
        }
    };
    for (ci, cell) in level.cells.iter().enumerate() {
        let n = cell.verts.len();
        if !(3..=8).contains(&n) || cell.edges.len() != n {
            bad(&mut c, format!("cell {ci}: {n} verts, {} edges", cell.edges.len()));
            continue;
        }
        if cell.verts.iter().any(|&v| v >= nv) {
            bad(&mut c, format!("cell {ci}: vertex index out of range"));
            continue;
        }
        if cell.ceil_h <= cell.floor_h {
            bad(&mut c, format!("cell {ci}: ceiling not above floor"));
        }
        fr = (fr.0.min(cell.floor_h), fr.1.max(cell.floor_h));
        cr = (cr.0.min(cell.ceil_h), cr.1.max(cell.ceil_h));
        let p: Vec<[i64; 2]> = cell
            .verts
            .iter()
            .map(|&v| [level.vertices[v as usize][0] as i64, level.vertices[v as usize][1] as i64])
            .collect();
        let area: i64 = (0..n).map(|i| p[i][0] * p[(i + 1) % n][1] - p[(i + 1) % n][0] * p[i][1]).sum();
        if area <= 0 {
            bad(&mut c, format!("cell {ci}: not counter-clockwise"));
        }
        if !(0..n).all(|i| {
            let (a, b, d) = (p[i], p[(i + 1) % n], p[(i + 2) % n]);
            (b[0] - a[0]) * (d[1] - b[1]) - (b[1] - a[1]) * (d[0] - b[0]) >= 0
        }) {
            bad(&mut c, format!("cell {ci}: not convex"));
        }
        if let Some(m) = cell.medium {
            if m as usize >= level.media.len() {
                bad(&mut c, format!("cell {ci}: medium index out of range"));
            }
        }
        if let Some(pl) = &cell.platform {
            c.platforms += 1;
            c.doors += pl.is_door as usize;
        }
        for s in [&cell.floor, &cell.ceiling] {
            if s.material as usize >= level.materials.len() || s.light.is_some_and(|l| l as usize >= level.lights.len()) {
                bad(&mut c, format!("cell {ci}: bad surface index"));
            }
        }
        for (i, e) in cell.edges.iter().enumerate() {
            for s in [&e.wall, &e.upper, &e.lower].into_iter().flatten() {
                if s.material as usize >= level.materials.len()
                    || s.light.is_some_and(|l| l as usize >= level.lights.len())
                {
                    bad(&mut c, format!("cell {ci} edge {i}: bad surface index"));
                }
            }
            match e.neighbor {
                None => c.wall_edges += 1,
                Some(nb) if nb >= nc => bad(&mut c, format!("cell {ci} edge {i}: neighbour out of range")),
                Some(nb) => {
                    c.portal_edges += 1;
                    let other = &level.cells[nb as usize];
                    let (a, b) = (cell.verts[i], cell.verts[(i + 1) % n]);
                    let m = other.verts.len();
                    let back = (0..m.min(other.edges.len())).any(|j| {
                        other.edges[j].neighbor == Some(ci as u32)
                            && other.verts[j] == b
                            && other.verts[(j + 1) % m] == a
                    });
                    if !back {
                        bad(&mut c, format!("cell {ci} edge {i}: portal to {nb} is not reciprocal"));
                    }
                }
            }
        }
    }
    c.floor_range = fr;
    c.ceil_range = cr;
    if level.spawns.is_empty() {
        bad(&mut c, "no spawn".into());
    }
    for s in &level.spawns {
        let ok = spawn_inside(level, s);
        c.spawn_inside = Some(ok);
        if !ok {
            bad(&mut c, format!("spawn '{}' is not inside cell {}", s.kind, s.cell));
        }
    }
    c
}
