//! Headless auto-walker: `cargo run --release -p sl-sim --example walk -- LEVEL.json [...]`.
//!
//! From the player spawn, routes over the cell graph (Dijkstra on centroid distance, portals
//! wide and tall enough, climbs up to a jump) toward a few far cells and steers at successive
//! portals, jumping when it stops making progress. Prints how far each run got and why it
//! stopped. Asserts the walker never leaves its cell, sinks through a floor, or goes NaN.
use glam::DVec2 as V;
use sl_map::{CellId, Level, UNITS};
use sl_sim::{EYE, HEIGHT, R, REACH, Walker};
use std::collections::BinaryHeap;

const U: f64 = UNITS as f64;

fn pt(l: &Level, id: u32) -> V {
    V::from_array(l.vertices[id as usize].map(f64::from))
}
fn centroid(l: &Level, c: CellId) -> V {
    let c = &l.cells[c as usize];
    c.verts.iter().map(|&v| pt(l, v)).sum::<V>() / c.verts.len().max(1) as f64
}
/// (a, b, neighbour) for every portal edge of `c`.
fn portals(l: &Level, c: CellId) -> Vec<(V, V, CellId)> {
    let cell = &l.cells[c as usize];
    let n = cell.verts.len();
    (0..n)
        .filter_map(|i| {
            let nb = cell.edges[i].neighbor?;
            Some((pt(l, cell.verts[i]), pt(l, cell.verts[(i + 1) % n]), nb))
        })
        .collect()
}
fn walkable(l: &Level, a: CellId, b: CellId, p: V, q: V) -> bool {
    let (c, n) = (&l.cells[a as usize], &l.cells[b as usize]);
    if p.distance(q) < 0.1 * U {
        return false; // collinear runs of short portals still count
    }
    if c.platform.is_some() || n.platform.is_some() {
        return true; // assume it can be operated
    }
    let (lo, hi) = c.opening(n);
    (hi - lo) as f64 >= HEIGHT && (n.floor_h - c.floor_h) as f64 <= REACH
}
/// Remaining route length from every cell to `goal` (reverse Dijkstra), or with `forward` the
/// route length from `goal` to every cell.
fn dist_to(l: &Level, goal: CellId, forward: bool, blocked: &[(CellId, CellId)]) -> Vec<f64> {
    let n = l.cells.len();
    let mut back: Vec<Vec<(CellId, f64)>> = vec![vec![]; n];
    for a in 0..n as CellId {
        for (p, q, b) in portals(l, a) {
            if walkable(l, a, b, p, q) && !blocked.contains(&(a, b)) {
                let w = centroid(l, a).distance(centroid(l, b));
                if forward { back[a as usize].push((b, w)) } else { back[b as usize].push((a, w)) }
            }
        }
    }
    // A teleporter is an edge to its destination; the player waits there briefly.
    for a in 0..n as CellId {
        if let Some(b) = l.cells[a as usize].teleport.filter(|b| !blocked.contains(&(a, *b))) {
            let w = U;
            if forward { back[a as usize].push((b, w)) } else { back[b as usize].push((a, w)) }
        }
    }
    let mut d = vec![f64::INFINITY; n];
    let mut heap = BinaryHeap::new();
    d[goal as usize] = 0.;
    heap.push((std::cmp::Reverse(0u64), goal));
    while let Some((std::cmp::Reverse(k), c)) = heap.pop() {
        if (k as f64) > d[c as usize] + 1. {
            continue;
        }
        for &(a, w) in &back[c as usize] {
            let nd = d[c as usize] + w;
            if nd < d[a as usize] {
                d[a as usize] = nd;
                heap.push((std::cmp::Reverse(nd as u64), a));
            }
        }
    }
    d
}

struct Run {
    reached: bool,
    route: f64,
    best: f64,
    seconds: f64,
    cells: usize,
    jumps: usize,
    why: String,
}

fn walk(level: &Level, goal: CellId) -> Run {
    let mut l = level.clone();
    let mut blocked = vec![];
    let mut d = dist_to(&l, goal, false, &blocked);
    let s = l.spawns.iter().find(|s| s.kind == "player").unwrap_or(&l.spawns[0]);
    let eye = [s.pos[0] as f64, s.pos[1] as f64, (l.cells[s.cell as usize].floor_h + s.pos[2]) as f64 + EYE];
    let mut w = Walker::new(&l, s.cell, eye);
    let route = d[s.cell as usize];
    let (mut best, mut since, mut visited, mut stops) = (route, 0usize, vec![s.cell], Vec::<String>::new());
    let mut best_ever = route;
    let mut jumps = 0;
    let limit = ((route / U / 3.2 * 2. + 30.) * 120.) as usize;
    for tick in 0..limit {
        let here = w.cell;
        // Next cell: neighbour with the shortest remaining route; aim inside its portal.
        let tele = l.cells[here as usize]
            .teleport
            .filter(|&t| !blocked.contains(&(here, t)) && d[t as usize] < d[here as usize]);
        let best_portal = portals(&l, here)
            .into_iter()
            .filter(|&(p, q, b)| walkable(&l, here, b, p, q) && !blocked.contains(&(here, b)) && d[b as usize] < d[here as usize])
            .map(|(_, _, b)| d[b as usize])
            .fold(f64::INFINITY, f64::min);
        let tele = tele.filter(|&t| d[t as usize] <= best_portal);
        let next = portals(&l, here)
            .into_iter()
            .filter(|&(p, q, b)| tele.is_none() && walkable(&l, here, b, p, q) && !blocked.contains(&(here, b)) && d[b as usize] < d[here as usize])
            .min_by(|x, y| {
                let k = |&(p, q, b): &(V, V, CellId)| d[b as usize] + w.xy.distance((p + q) / 2.);
                k(x).total_cmp(&k(y))
            });
        let (dir, aim) = match next {
            None if tele.is_some() => {
                // Stand in the teleporter until it fires.
                let c = centroid(&l, here);
                ((c - w.xy).normalize_or_zero() * (c.distance(w.xy) / U).min(1.), Some((c, tele.unwrap())))
            }
            None if here == goal => {
                return Run { reached: true, route, best: 0., seconds: tick as f64 / 120., cells: visited.len(), jumps, why: stops.join("\n      ") };
            }
            None => (V::ZERO, None),
            Some((p, q, b)) => {
                let e = (q - p).normalize_or_zero();
                let m = (R + 0.05 * U).min(p.distance(q) / 2.);
                let (p2, q2) = (p + e * m, q - e * m);
                let t = ((w.xy - p2).dot(q2 - p2) / (q2 - p2).length_squared().max(1.)).clamp(0., 1.);
                let on = p2.lerp(q2, t);
                let into = -e.perp() * 0.4 * U; // cells wind CCW, so -perp points out of `here`
                ((on + into - w.xy).normalize_or_zero(), Some((on, b)))
            }
        };
        let rem = match aim {
            Some((on, b)) => d[b as usize] + w.xy.distance(on),
            None => d[here as usize],
        };
        best_ever = best_ever.min(rem);
        if rem < best - 0.02 * U {
            best = rem;
            since = 0;
        } else {
            since += 1;
        }
        let platform_near = aim.is_some_and(|(_, b)| l.cells[b as usize].platform.is_some())
            || l.cells[here as usize].platform.is_some();
        let patience = if platform_near { 20 * 120 } else { 6 * 120 };
        if since > patience {
            let why = match aim {
                None => "no walkable portal toward goal".into(),
                Some((on, b)) => {
                    let (c, n) = (&l.cells[here as usize], &l.cells[b as usize]);
                    let (lo, hi) = c.opening(n);
                    format!(
                        "cell {here} ({:.2}..{:.2}) -> {b}{}: feet {:.2} next floor {:.2} opening {:.2} portal {:.2} away at {:.1?}",
                        c.floor_h as f64 / U,
                        c.ceil_h as f64 / U,
                        if n.platform.is_some() { " (platform)" } else { "" },
                        w.feet / U,
                        n.floor_h as f64 / U,
                        (hi - lo) as f64 / U,
                        w.xy.distance(on) / U,
                        (w.xy / U).to_array()
                    )
                }
            };
            stops.push(why);
            // Re-plan around the portal it could not get through.
            if let Some((_, b)) = aim {
                blocked.push((here, b));
                d = dist_to(&l, goal, false, &blocked);
            }
            if aim.is_none() || !d[here as usize].is_finite() || stops.len() >= 8 {
                let why = stops.join("\n      ");
                return Run { reached: false, route, best: (best_ever), seconds: tick as f64 / 120., cells: visited.len(), jumps, why };
            }
            best = f64::INFINITY;
            since = 0;
            continue;
        }
        let jump = since > 120 && since % 60 == 0;
        jumps += (jump && w.grounded()) as usize;
        w.tick(&mut l, dir, jump, false);
        if !visited.contains(&w.cell) {
            visited.push(w.cell);
        }
        // Invariants: finite, inside the current cell, not below its floor.
        let c = &l.cells[w.cell as usize];
        assert!(w.xy.is_finite() && w.feet.is_finite(), "NaN at tick {tick}");
        assert!(w.feet >= c.floor_h as f64 - 1., "below floor in cell {}", w.cell);
        let n = c.verts.len();
        for i in 0..n {
            let (a, b) = (pt(&l, c.verts[i]), pt(&l, c.verts[(i + 1) % n]));
            let len = a.distance(b);
            if len > 1. {
                assert!((b - a).perp_dot(w.xy - a) / len > -1., "left cell {} at {:?}", w.cell, w.xy / U);
            }
        }
    }
    stops.push("time limit".into());
    Run { reached: false, route, best: best_ever, seconds: limit as f64 / 120., cells: visited.len(), jumps, why: stops.join("\n      ") }
}

fn main() {
    for path in std::env::args().skip(1) {
        let l = Level::from_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let Some(s) = l.spawns.iter().find(|s| s.kind == "player").or(l.spawns.first()) else { continue };
        // Goals: the farthest reachable cell overall and in each quadrant around the spawn.
        let d = dist_to(&l, s.cell, true, &[]);
        let o = centroid(&l, s.cell);
        let mut goals: Vec<CellId> = vec![];
        for q in 0..5 {
            let far = (0..l.cells.len() as CellId)
                .filter(|&c| d[c as usize].is_finite())
                .filter(|&c| {
                    let v = centroid(&l, c) - o;
                    q == 0 || (v.y.atan2(v.x) / std::f64::consts::FRAC_PI_2).floor() as i32 + 3 == q
                })
                .max_by(|a, b| d[*a as usize].total_cmp(&d[*b as usize]));
            if let Some(f) = far
                && !goals.contains(&f)
                && d[f as usize] > 2. * U
            {
                goals.push(f);
            }
        }
        let name = std::path::Path::new(&path).file_stem().unwrap().to_string_lossy().into_owned();
        let reach = d.iter().filter(|x| x.is_finite()).count();
        println!("{name}: {} cells, spawn cell {}, {reach} on the route graph from it", l.cells.len(), s.cell);
        // Why the graph stops: portals leaving the reachable set, by reason.
        let (mut high, mut low, mut narrow) = (0, 0, 0);
        for a in (0..l.cells.len() as CellId).filter(|&a| d[a as usize].is_finite()) {
            for (p, q, b) in portals(&l, a) {
                if d[b as usize].is_finite() { continue }
                let (c, n) = (&l.cells[a as usize], &l.cells[b as usize]);
                let (lo, hi) = c.opening(n);
                if p.distance(q) < 2. * R { narrow += 1 } else if ((hi - lo) as f64) < HEIGHT { low += 1 } else { high += 1 }
            }
        }
        println!("  graph frontier: {high} ledges above jump reach, {low} openings too low, {narrow} too narrow");
        for g in goals {
            let r = walk(&l, g);
            println!(
                "  -> cell {g:5}: {} {:5.1}/{:5.1} wu in {:5.1}s, {} cells visited, {} jumps{}{}",
                if r.reached { "REACHED" } else { "stopped" },
                (r.route - r.best) / U,
                r.route / U,
                r.seconds,
                r.cells,
                r.jumps,
                if r.why.is_empty() { "" } else { "\n      " },
                r.why
            );
        }
    }
}
