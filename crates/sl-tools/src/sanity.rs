//! Private sanity pass for generated levels (the official validator lives in sl-map).
//! Integer arithmetic only; returns every problem found rather than stopping at the first.

use sl_map::Level;

fn cross(o: [i32; 2], a: [i32; 2], b: [i32; 2]) -> i64 {
    (a[0] - o[0]) as i64 * (b[1] - o[1]) as i64 - (a[1] - o[1]) as i64 * (b[0] - o[0]) as i64
}

pub fn check(level: &Level) -> Result<(), Vec<String>> {
    let mut errs = vec![];
    let nv = level.vertices.len();
    let nc = level.cells.len();
    let mut err = |s: String| errs.push(format!("{}: {s}", level.name));

    for (ci, c) in level.cells.iter().enumerate() {
        let n = c.verts.len();
        if !(3..=8).contains(&n) {
            err(format!("cell {ci}: {n} vertices"));
            continue;
        }
        if c.edges.len() != n {
            err(format!("cell {ci}: {} edges for {n} vertices", c.edges.len()));
            continue;
        }
        if c.verts.iter().any(|&v| v as usize >= nv) {
            err(format!("cell {ci}: vertex index out of range"));
            continue;
        }
        if c.ceil_h <= c.floor_h {
            err(format!("cell {ci}: ceiling not above floor"));
        }
        let p: Vec<[i32; 2]> = c.verts.iter().map(|&v| level.vertices[v as usize]).collect();
        // CCW and convex: no right turns anywhere, and positive area. Collinear runs are allowed.
        let mut area2 = 0i64;
        for i in 0..n {
            let (a, b, d) = (p[i], p[(i + 1) % n], p[(i + 2) % n]);
            if a == b {
                err(format!("cell {ci}: zero-length edge {i}"));
            }
            if cross(a, b, d) < 0 {
                err(format!("cell {ci}: reflex or clockwise at vertex {}", (i + 1) % n));
            }
            area2 += a[0] as i64 * b[1] as i64 - b[0] as i64 * a[1] as i64;
        }
        if area2 <= 0 {
            err(format!("cell {ci}: non-positive area"));
        }
        for (i, e) in c.edges.iter().enumerate() {
            let Some(nb) = e.neighbor else {
                if e.wall.is_none() {
                    err(format!("cell {ci} edge {i}: solid edge with no wall surface"));
                }
                continue;
            };
            if nb as usize >= nc {
                err(format!("cell {ci} edge {i}: neighbour {nb} out of range"));
                continue;
            }
            let (p0, p1) = (c.verts[i], c.verts[(i + 1) % n]);
            let other = &level.cells[nb as usize];
            let m = other.verts.len();
            let back = (0..m).any(|j| {
                other.verts[j] == p1
                    && other.verts[(j + 1) % m] == p0
                    && other.edges.get(j).and_then(|e| e.neighbor) == Some(ci as u32)
            });
            if !back {
                err(format!("cell {ci} edge {i}: neighbour {nb} has no reciprocal reversed edge"));
            }
            let other_floor = other.floor_h;
            let other_ceil = other.ceil_h;
            if other_ceil < c.ceil_h && e.upper.is_none() {
                err(format!("cell {ci} edge {i}: missing upper wall"));
            }
            if other_floor > c.floor_h && e.lower.is_none() {
                err(format!("cell {ci} edge {i}: missing lower wall"));
            }
        }
        let nm = level.materials.len();
        let nl = level.lights.len();
        let surfaces = c
            .edges
            .iter()
            .flat_map(|e| [&e.wall, &e.upper, &e.lower])
            .flatten()
            .chain([&c.floor, &c.ceiling]);
        for s in surfaces {
            if s.material as usize >= nm {
                err(format!("cell {ci}: material {} out of range", s.material));
            }
            if s.light.is_some_and(|l| l as usize >= nl) {
                err(format!("cell {ci}: light out of range"));
            }
        }
    }

    if !level.spawns.iter().any(|s| s.kind == "player") {
        err("no player spawn".into());
    }
    for (si, s) in level.spawns.iter().enumerate() {
        let Some(c) = level.cells.get(s.cell as usize) else {
            err(format!("spawn {si}: cell out of range"));
            continue;
        };
        if c.verts.iter().any(|&v| v as usize >= nv) {
            continue;
        }
        let pt = [s.pos[0], s.pos[1]];
        let n = c.verts.len();
        let inside = (0..n).all(|i| {
            cross(level.vertices[c.verts[i] as usize], level.vertices[c.verts[(i + 1) % n] as usize], pt) >= 0
        });
        if !inside {
            err(format!("spawn {si}: outside its cell"));
        }
        if c.floor_h + s.pos[2] >= c.ceil_h {
            err(format!("spawn {si}: above the ceiling"));
        }
    }
    if errs.is_empty() { Ok(()) } else { Err(errs) }
}
