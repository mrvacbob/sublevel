//! Headless auto-walker: `cargo run --release -p sl-sim --example walk -- LEVEL.json [...]`.
//!
//! From the player spawn, routes over the cell graph (Dijkstra on centroid distance, portals
//! wide and tall enough, climbs up to a jump or out of deep liquid; swimming up or diving on
//! the way) toward a few far cells and steers at successive
//! portals, jumping when it stops making progress. Prints how far each run got and why it
//! stopped. Asserts the walker never leaves its cell, sinks through a floor, or goes NaN.
use glam::DVec2 as V;
use sl_map::{CellId, Level, SwitchKind, TriggerEffect, UNITS};
use sl_sim::{CLIMB, EYE, HEIGHT, Input, R, REACH, Rules, SWIM_DEPTH, USE_REACH, Walker, surface};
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
            // `blocks` portals are solid to the walker (see sl_sim::segments).
            if cell.edges[i].blocks {
                return None;
            }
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
    // A deep pool can be swum up and climbed out of.
    let swim = surface(l, c).filter(|s| s - c.floor_h as f64 > SWIM_DEPTH);
    (hi - lo) as f64 >= HEIGHT
        && ((n.floor_h - c.floor_h) as f64 <= REACH || swim.is_some_and(|s| n.floor_h as f64 <= s + CLIMB))
}
/// Swimming controls toward cell `next`: dive under a low ceiling, otherwise swim up.
fn swim(l: &Level, w: &Walker, next: Option<CellId>, input: &mut Input) {
    if !w.swimming() {
        return;
    }
    let low = next.is_some_and(|b| {
        let n = &l.cells[b as usize];
        n.ceiling.mode != sl_map::SurfaceMode::Sky && (n.ceil_h as f64) < w.feet + HEIGHT
    });
    (input.jump, input.down) = (!low, low);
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

/// Something that starts a platform: stand in a trigger cell, or press a wall panel.
#[derive(Clone, Copy, PartialEq)]
struct Operator {
    cell: CellId,
    /// Panel edge end points, or `None` for a trigger cell.
    wall: Option<(V, V)>,
    /// Ticks spent pressing at the panel.
    pressing: u32,
    /// Ticks spent at the operator in all.
    spent: u32,
}

/// Portals into and out of platforms that nothing operates by itself: closed until a switch or
/// trigger is used, so routes to an operator must not lead through them.
fn manual_portals(l: &Level, w: &Walker) -> Vec<(CellId, CellId)> {
    let mut out = vec![];
    for (i, c) in l.cells.iter().enumerate() {
        // Out and passable: an open door, or a lift whose far end leaves room to stand.
        let passable_out = |p: &sl_map::Platform| {
            w.platform_out(i as CellId)
                && (p.is_door || (p.ceil_to.unwrap_or(c.ceil_h) - p.floor_to.unwrap_or(c.floor_h)) as f64 >= HEIGHT)
        };
        if c.platform.as_ref().is_some_and(|p| !p.auto && !passable_out(p)) {
            for nb in c.edges.iter().filter_map(|e| e.neighbor) {
                out.push((i as CellId, nb));
                out.push((nb, i as CellId));
            }
        }
    }
    out
}

/// Operators of the non-self-operating platform `p` (and of neighbours that chain into it),
/// reachable from `here`, nearest first, skipping `tried`.
fn operators(l: &Level, p: Option<CellId>, df: &[f64], tried: &[CellId]) -> Vec<Operator> {
    // `None`: any platform that needs operating (the one in the way may be behind another).
    let mut targets: Vec<CellId> = match p {
        Some(p) => vec![p],
        None => (0..l.cells.len() as CellId).filter(|&c| l.cells[c as usize].platform.as_ref().is_some_and(|q| !q.auto)).collect(),
    };
    let p = p.unwrap_or(0);
    for nb in l.cells[p as usize].edges.iter().filter_map(|e| e.neighbor) {
        if l.cells[nb as usize].platform.as_ref().is_some_and(|q| q.chain) && !targets.contains(&nb) {
            targets.push(nb);
        }
    }
    // Starting a platform that ends up shut (a pillar that rises to the ceiling, a door that
    // slams) is no help to someone who wants to get through.
    let opens = |t: CellId| {
        l.cells[t as usize].platform.as_ref().is_some_and(|q| {
            q.is_door || (q.ceil_to.unwrap_or(l.cells[t as usize].ceil_h) - q.floor_to.unwrap_or(l.cells[t as usize].floor_h)) as f64 >= HEIGHT
        })
    };
    let chans: Vec<u32> = targets.iter().filter_map(|&t| l.cells[t as usize].platform.as_ref().map(|q| q.channel)).filter(|&c| c != 0).collect();
    let mut out = vec![];
    for (ci, c) in l.cells.iter().enumerate() {
        let ci = ci as CellId;
        // Panels are pressed from their own cell or, for a niche too low to stand in, the next one.
        let stands = |ci: CellId| {
            std::iter::once(ci)
                .chain(l.cells[ci as usize].edges.iter().filter_map(|e| e.neighbor))
                .filter(|&s| df[s as usize].is_finite() && !tried.contains(&s))
                .min_by(|&x, &y| df[x as usize].total_cmp(&df[y as usize]))
        };
        if c.trigger.is_some_and(|t| t.effect == TriggerEffect::PlatformOn && targets.contains(&t.target) && opens(t.target))
            && df[ci as usize].is_finite()
            && !tried.contains(&ci)
        {
            out.push(Operator { cell: ci, wall: None, pressing: 0, spent: 0 });
        }
        let n = c.verts.len();
        for (i, e) in c.edges.iter().enumerate() {
            let Some(sw) = e.switch else { continue };
            let hit = match sw.kind {
                SwitchKind::Platform => targets.contains(&sw.target) && opens(sw.target),
                SwitchKind::Channel => chans.contains(&sw.target),
                _ => false,
            };
            if let (true, Some(stand)) = (hit, stands(ci)) {
                out.push(Operator { cell: stand, wall: Some((pt(l, c.verts[i]), pt(l, c.verts[(i + 1) % n]))), pressing: 0, spent: 0 });
            }
        }
    }
    out.sort_by(|a, b| df[a.cell as usize].total_cmp(&df[b.cell as usize]));
    out
}

/// The first platform on the way to `goal` that nothing operates by itself, following the plain
/// route (which assumes every platform works).
fn first_manual_on_route(l: &Level, d: &[f64], mut here: CellId) -> Option<CellId> {
    for _ in 0..l.cells.len() {
        if l.cells[here as usize].platform.as_ref().is_some_and(|p| !p.auto) {
            return Some(here);
        }
        let next = portals(l, here).into_iter().map(|(_, _, b)| b).chain(l.cells[here as usize].teleport).min_by(|&x, &y| d[x as usize].total_cmp(&d[y as usize]))?;
        if d[next as usize] >= d[here as usize] {
            return None;
        }
        here = next;
    }
    None
}

/// If the way to `goal` needs a platform that stays shut until operated, the nearest panel or
/// trigger that can open it (or, failing that, any), with its route length, the platform it is
/// for, and the list of closed portals to route around while going there.
fn pick_operator(
    l: &Level,
    w: &Walker,
    here: CellId,
    goal: CellId,
    blocked: &[(CellId, CellId)],
    tried: &[CellId],
    aim: Option<CellId>,
) -> Option<(Operator, f64, Option<CellId>, Vec<(CellId, CellId)>)> {
    let shut = [blocked, &manual_portals(l, w)].concat();
    if dist_to(l, goal, false, &shut)[here as usize].is_finite() {
        return None;
    }
    let manual = |c: CellId| l.cells[c as usize].platform.as_ref().is_some_and(|p| !p.auto);
    let plain = dist_to(l, goal, false, blocked);
    let wanted = aim.filter(|&b| manual(b)).or(manual(here).then_some(here)).or_else(|| first_manual_on_route(l, &plain, here));
    let df = dist_to(l, here, true, &shut);
    let op = wanted
        .and_then(|pc| operators(l, Some(pc), &df, tried).into_iter().next())
        .or_else(|| operators(l, None, &df, tried).into_iter().next())?;
    Some((op, df[op.cell as usize], wanted, shut))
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

fn walk(level: &Level, goal: CellId, strict: bool) -> Run {
    let mut l = level.clone();
    if !strict {
        // Explore rules: everything opens on approach, so the planner has nothing to operate.
        l.cells.iter_mut().filter_map(|c| c.platform.as_mut()).for_each(|p| p.auto = true);
    }
    let mut blocked = vec![];
    let mut d = dist_to(&l, goal, false, &blocked);
    let s = l.spawns.iter().find(|s| s.kind == "player").unwrap_or(&l.spawns[0]);
    let eye = [s.pos[0] as f64, s.pos[1] as f64, (l.cells[s.cell as usize].floor_h + s.pos[2]) as f64 + EYE];
    let mut w = Walker::new(&l, s.cell, eye);
    w.rules = if strict { Rules::Strict } else { Rules::Explore };
    let route = d[s.cell as usize];
    let (mut best, mut since, mut visited, mut stops) = (route, 0usize, vec![s.cell], Vec::<String>::new());
    let mut best_ever = route;
    let mut jumps = 0;
    let mut recheck = true;
    let mut limit = ((route / U / 3.2 * 2. + 30.) * 120.) as usize;
    // Current navigation target: the goal, or the switch or trigger cell being used to open a way.
    let (mut target, mut oper, mut tried, mut stuck) = (goal, None::<Operator>, Vec::<CellId>::new(), 0usize);
    for tick in 0.. {
        if tick >= limit {
            break;
        }
        let here = w.cell;
        if std::env::var("WALK_TRACE").is_ok_and(|v| tick % v.parse::<usize>().unwrap_or(60) == 0) {
            eprintln!("t={tick} cell {here} xy {:.1?} target {target} oper {} watch ceil {}", w.xy / U, oper.is_some(), l.cells.get(std::env::var("WALK_WATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(0)).map_or(0, |c| c.ceil_h));
        }
        if recheck && oper.is_none() && target == goal {
            recheck = false;
            // Before wandering off: if the way needs an operated platform, operate it first.
            if let Some((op, dist, wanted, shut)) = pick_operator(&l, &w, here, goal, &blocked, &tried, None) {
                stops.push(format!("  using the {} in cell {} ({:.1} wu away) for platform {wanted:?}", if op.wall.is_some() { "panel" } else { "trigger" }, op.cell, dist / U));
                tried.push(op.cell);
                oper = Some(op);
                target = op.cell;
                d = dist_to(&l, target, false, &shut);
                limit += ((dist / U / 3.2 * 2. + 40.) * 120.) as usize;
                (best, since) = (f64::INFINITY, 0);
            }
        }
        if let Some(op) = oper.as_mut().filter(|op| here == op.cell) {
            // At the operator: a trigger cell has fired by entering it; a panel is walked into
            // and pressed with the use key.
            let done = match op.wall {
                None => true,
                Some((a, b)) => {
                    op.spent += 1;
                    let e = b - a;
                    let q = a + e * ((w.xy - a).dot(e) / e.length_squared().max(1.)).clamp(0., 1.);
                    let to = (q - w.xy).normalize_or_zero();
                    // Press once within reach, then give the platform a moment to move.
                    let press = op.pressing == 0 && q.distance(w.xy) < 0.9 * USE_REACH;
                    if press || op.pressing > 0 {
                        op.pressing += 1;
                    }
                    let mut input = Input { direction: to, use_key: press, yaw: Some(to.y.atan2(to.x)), ..Default::default() };
                    swim(&l, &w, None, &mut input);
                    w.tick_input(&mut l, &input);
                    op.pressing > 60 || op.spent > 600
                }
            };
            if done {
                oper = None;
                recheck = true;
                target = goal;
                blocked.clear();
                d = dist_to(&l, goal, false, &blocked);
                (best, since) = (d[here as usize], 0);
            }
            continue;
        }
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
            None if here == goal && target == goal => {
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
        let manual_near = |c: CellId| l.cells[c as usize].platform.as_ref().is_some_and(|p| !p.auto);
        let manual = aim.is_some_and(|(_, b)| manual_near(b)) || manual_near(here);
        let patience = if platform_near && !manual { 20 * 120 } else { 6 * 120 };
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
            // Not auto-operated platform in the way: go and operate it, nearest operator first.
            if oper.is_some() {
                // The operator itself could not be reached; try another one next time.
                oper = None;
                target = goal;
                d = dist_to(&l, goal, false, &blocked);
                (best, since) = (f64::INFINITY, 0);
                continue;
            }
            if let Some((op, dist, wanted, shut)) = pick_operator(&l, &w, here, goal, &blocked, &tried, aim.map(|(_, b)| b)) {
                stops.push(format!(
                    "  using the {} in cell {} ({:.1} wu away) for platform {wanted:?}",
                    if op.wall.is_some() { "panel" } else { "trigger" },
                    op.cell,
                    dist / U
                ));
                tried.push(op.cell);
                oper = Some(op);
                target = op.cell;
                d = dist_to(&l, target, false, &shut);
                limit += ((dist / U / 3.2 * 2. + 40.) * 120.) as usize;
                (best, since) = (f64::INFINITY, 0);
                continue;
            }
            stuck += 1;
            // Re-plan around the portal it could not get through.
            if let Some((_, b)) = aim {
                blocked.push((here, b));
                d = dist_to(&l, goal, false, &blocked);
            }
            if aim.is_none() || !d[here as usize].is_finite() || stuck >= 8 {
                let why = stops.join("\n      ");
                return Run { reached: false, route, best: (best_ever), seconds: tick as f64 / 120., cells: visited.len(), jumps, why };
            }
            best = f64::INFINITY;
            since = 0;
            continue;
        }
        let jump = since > 120 && since % 60 == 0;
        jumps += (jump && w.grounded()) as usize;
        let mut input = Input { direction: dir, jump, ..Default::default() };
        swim(&l, &w, aim.map(|(_, b)| b), &mut input);
        w.tick_input(&mut l, &input);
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
    let strict = std::env::args().any(|a| a == "--strict");
    for path in std::env::args().skip(1).filter(|a| !a.starts_with("--")) {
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
            let r = walk(&l, g, strict);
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
