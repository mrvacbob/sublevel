//! Horizontal collision against the cell's walls, crossing portals, and teleporters.
use glam::DVec2 as V;
use sl_map::{Cell, Level};

use crate::geom::{cell_centroid, inward, nearest, roof, segments};
use crate::platforms::HOLD_SWITCH;
use crate::{DT, EYE, HEIGHT, R, STEP, U, Walker};

/// Seconds the player must stand still-ish in a teleporter before it fires.
const TELEPORT_DELAY: f64 = 0.5;

impl Walker {
    /// Whether the portal from `c` to `n` can be walked through at the current height.
    pub(crate) fn pass(&self, c: &Cell, n: &Cell) -> bool {
        let base = self.feet.max(c.floor_h.max(n.floor_h) as f64);
        base <= self.feet + STEP && base + HEIGHT <= roof(c).min(roof(n))
    }

    // Flood only portals touched by the footprint. Project against finite segments
    // (including jamb endpoints) and repeat since a push may expose another wall.
    // Returns the pushed-out position with the floor and ceiling under the footprint.
    fn slide(&self, l: &Level, mut p: V) -> (V, f64, f64) {
        let mut cells = vec![self.cell];
        let home = &l.cells[self.cell as usize];
        let start = (home.floor_h as f64, roof(home));
        let (mut floor, mut top) = start;
        for _ in 0..10 {
            cells.truncate(1);
            (floor, top) = start;
            let mut i = 0;
            let mut pushed = false;
            while i < cells.len() {
                let c = &l.cells[cells[i] as usize];
                i += 1;
                for (a, b, nb) in segments(l, c) {
                    let diff = p - nearest(p, a, b);
                    let dist = diff.length();
                    if dist >= R {
                        continue;
                    }
                    if let Some(id) = nb {
                        let n = &l.cells[id as usize];
                        if self.pass(c, n)
                            && floor.max(n.floor_h as f64) + HEIGHT <= top.min(roof(n))
                        {
                            if !cells.contains(&id) {
                                cells.push(id);
                                floor = floor.max(n.floor_h as f64);
                                top = top.min(roof(n));
                            }
                            continue;
                        }
                    }
                    let inward = inward(a, b);
                    let normal = if dist < 1e-8 || (i == 1 && diff.dot(inward) < 0.) {
                        inward
                    } else {
                        diff / dist
                    };
                    p += normal * (R - diff.dot(normal) + 1e-6);
                    pushed = true;
                }
            }
            if !pushed {
                break;
            }
        }
        (p, floor, top)
    }

    // Follow the centre separately, in order of exits from convex polygons.
    fn cross(&mut self, l: &Level, p: V) {
        let mut start = self.xy;
        let mut id = self.cell;
        for _ in 0..32 {
            let c = &l.cells[id as usize];
            let exit = segments(l, c)
                .filter_map(|(a, b, nb)| {
                    let side = |x: V| (b - a).perp_dot(x - a);
                    if side(p) >= -1e-7 {
                        return None;
                    }
                    let s = side(start).max(0.);
                    let t = s / (s - side(p));
                    // Split walls have collinear edges with the same t: take the one hit.
                    let hit = start.lerp(p, t);
                    Some((t, hit.distance_squared(nearest(hit, a, b)), nb))
                })
                .min_by(|a, b| {
                    if (a.0 - b.0).abs() < 1e-9 { a.1.total_cmp(&b.1) } else { a.0.total_cmp(&b.0) }
                });
            let Some((t, _, nb)) = exit else {
                self.xy = p;
                self.cell = id;
                return;
            };
            let Some(next) = nb else { return };
            if !self.pass(c, &l.cells[next as usize]) {
                return;
            }
            start = start.lerp(p, t);
            id = next;
        }
    }

    /// Move horizontally by one tick of velocity, stepping up onto higher ground. Returns the
    /// floor and ceiling heights under the footprint.
    pub(crate) fn advance(&mut self, l: &Level) -> (f64, f64) {
        let (p, mut floor, mut top) = self.slide(l, self.xy + self.velocity * DT);
        self.cross(l, p);
        if self.xy != p {
            (_, floor, top) = self.slide(l, self.xy);
        }
        self.eye_offset *= (-14. * DT).exp();
        if floor > self.feet {
            self.eye_offset = (self.eye_offset + self.feet - floor).max(-0.42 * U);
            self.feet = floor;
        }
        (floor, top)
    }

    /// Teleporters: grounded in the cell for a moment, then moved to the destination's centre.
    /// Having arrived, the player must leave teleport cells before another one fires.
    pub(crate) fn teleport(&mut self, l: &Level) {
        match l.cells[self.cell as usize].teleport {
            None => {
                self.tele_armed = true;
                self.tele_time = 0.;
            }
            // Never into a plain cell too low to stand in.
            Some(dest)
                if self.tele_armed
                    && (self.grounded || self.swimming)
                    && l.cells.get(dest as usize).is_some_and(|d| d.platform.is_some() || roof(d) - d.floor_h as f64 >= HEIGHT) =>
            {
                self.tele_time += DT;
                if self.tele_time >= TELEPORT_DELAY {
                    let d = &l.cells[dest as usize];
                    let at = cell_centroid(l, d);
                    let floor = d.floor_h as f64;
                    // A shut door or lift at the destination opens around the arriving player.
                    if let Some(i) = self.motor(dest)
                        && roof(d) - floor < HEIGHT
                    {
                        self.start(l, i, HOLD_SWITCH);
                    }
                    self.place(l, dest, [at.x, at.y, floor + EYE]);
                    self.tele_armed = false;
                    self.tele_time = 0.;
                }
            }
            Some(_) => {}
        }
    }
}
