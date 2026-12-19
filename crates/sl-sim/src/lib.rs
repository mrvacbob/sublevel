//! Fixed-step walking. Positions and velocities use map units and seconds.
use glam::DVec2 as V;
use sl_map::{Cell, CellId, Level, SurfaceMode, UNITS};

const U: f64 = UNITS as f64;
pub const DT: f64 = 1. / 120.;
pub const EYE: f64 = 0.66 * U;
/// 819 map units, as in the classic physics files (0.8 WU truncated), so 0.8 WU arches fit.
pub const HEIGHT: f64 = 819.;
pub const R: f64 = 0.24 * U;
pub const STEP: f64 = 0.335 * U;
const GRAVITY: f64 = 16. * U;
const JUMP: f64 = 5.1 * U;
/// Highest ledge a standing jump gets the feet onto: the apex plus a step.
pub const REACH: f64 = JUMP * JUMP / (2. * GRAVITY) + STEP;
/// Seconds a door stays open after the player leaves, and a lift waits at its far end.
const HOLD: f64 = 1.5;

fn roof(c: &Cell) -> f64 {
    if c.ceiling.mode == SurfaceMode::Sky {
        f64::INFINITY
    } else {
        c.ceil_h as f64
    }
}

fn segments<'a>(l: &'a Level, c: &'a Cell) -> impl Iterator<Item = (V, V, Option<CellId>)> + 'a {
    let point =
        |i: usize| V::from_array(l.vertices[c.verts[i % c.verts.len()] as usize].map(f64::from));
    c.edges
        .iter()
        .enumerate()
        .map(move |(i, e)| (point(i), point(i + 1), e.neighbor))
}
fn nearest(p: V, a: V, b: V) -> V {
    let e = b - a;
    a + e * ((p - a).dot(e) / e.length_squared().max(1.)).clamp(0., 1.)
}

struct Motor {
    id: CellId,
    rest: [i32; 2],
    target: [i32; 2],
    travel: f64,
    phase: f64,
    /// +1 toward `target`, -1 toward `rest`.
    dir: f64,
    hold: f64,
    touched: bool,
}

pub struct Walker {
    pub cell: CellId,
    pub xy: V,
    pub feet: f64,
    velocity: V,
    vz: f64,
    grounded: bool,
    eye_offset: f64,
    motors: Vec<Motor>,
    /// Seconds spent grounded inside a teleport cell, and whether the next one may trigger.
    tele_time: f64,
    tele_armed: bool,
}

/// Seconds the player must stand still-ish in a teleporter before it fires.
const TELEPORT_DELAY: f64 = 0.5;

/// Centre of a cell: the mean of its vertices (cells are convex).
pub fn cell_centroid(l: &Level, c: &Cell) -> V {
    let n = c.verts.len().max(1) as f64;
    c.verts.iter().filter_map(|&v| l.vertices.get(v as usize)).fold(V::ZERO, |a, p| a + V::new(p[0] as f64, p[1] as f64)) / n
}

impl Walker {
    pub fn new(l: &Level, cell: CellId, eye: [f64; 3]) -> Self {
        let motors = l
            .cells
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let p = c.platform.as_ref()?;
                let rest = [c.floor_h, c.ceil_h];
                let target = [p.floor_to.unwrap_or(rest[0]), p.ceil_to.unwrap_or(rest[1])];
                let travel = (target[0] - rest[0]).abs().max((target[1] - rest[1]).abs()) as f64;
                Some(Motor {
                    id: i as _,
                    rest,
                    target,
                    travel: travel.max(1.),
                    phase: 0.,
                    dir: -1.,
                    hold: 0.,
                    touched: false,
                })
            })
            .collect();
        let mut w = Self {
            cell,
            xy: V::ZERO,
            feet: 0.,
            velocity: V::ZERO,
            vz: 0.,
            grounded: false,
            eye_offset: 0.,
            motors,
            tele_time: 0.,
            tele_armed: true,
        };
        w.place(l, cell, eye);
        w
    }
    pub fn place(&mut self, l: &Level, cell: CellId, eye: [f64; 3]) {
        self.cell = cell;
        self.xy = V::new(eye[0], eye[1]);
        let c = &l.cells[cell as usize];
        self.feet = (eye[2] - EYE).min(roof(c) - HEIGHT).max(c.floor_h as f64);
        self.grounded = self.feet == c.floor_h as f64;
        self.velocity = V::ZERO;
        self.vz = 0.;
        self.eye_offset = 0.;
    }
    pub fn grounded(&self) -> bool {
        self.grounded
    }
    pub fn eye(&self) -> [f64; 3] {
        [self.xy.x, self.xy.y, self.feet + EYE + self.eye_offset]
    }

    // Write live heights directly to the instance used for visibility and drawing.
    // Doors open while the player is near and close HOLD seconds after. Lifts run to their
    // other end when stepped on or walked into, wait HOLD seconds, and return.
    fn animate(&mut self, l: &mut Level) -> bool {
        let mut dirty = false;
        for m in &mut self.motors {
            let c = &l.cells[m.id as usize];
            let p = c.platform.as_ref().unwrap();
            // Only within the platform's height span, so stacked rooms don't trigger it.
            let span = m.rest[0].min(m.target[0]) as f64 - U..=m.rest[1].max(m.target[1]) as f64;
            let near = |reach: f64| {
                (span.contains(&self.feet) || span.contains(&(self.feet + HEIGHT)))
                    && (self.cell == m.id
                        || segments(l, c).any(|(a, b, _)| nearest(self.xy, a, b).distance(self.xy) < reach))
            };
            if p.is_door {
                m.hold = if near(1.5 * U) { HOLD } else { m.hold - DT };
                // Some maps encode the closed position as the extended endpoint.
                let reversed = m.target[1] - m.target[0] < m.rest[1] - m.rest[0];
                m.dir = if (m.hold > 0.) != reversed { 1. } else { -1. };
            } else {
                let touch = near(R + 0.1 * U);
                if touch && !m.touched {
                    (m.dir, m.hold) = (1., HOLD);
                }
                m.touched = touch;
                if m.phase == 1. {
                    m.hold -= DT;
                    if m.hold <= 0. {
                        m.dir = -1.;
                    }
                }
            }
            let speed = if p.speed > 0 { p.speed as f64 } else { U };
            let phase = (m.phase + m.dir * speed * DT / m.travel).clamp(0., 1.);
            if phase == m.phase {
                continue;
            }
            let at = |i: usize| (m.rest[i] as f64 + phase * (m.target[i] - m.rest[i]) as f64).round() as i32;
            let (floor, ceil) = (at(0), at(1));
            // Never squeeze the player: wait instead.
            if self.cell == m.id && c.ceiling.mode != SurfaceMode::Sky && ((ceil - floor) as f64) < HEIGHT {
                continue;
            }
            m.phase = phase;
            if self.cell == m.id && self.grounded {
                self.feet += (floor - c.floor_h) as f64;
            }
            dirty |= (floor, ceil) != (c.floor_h, c.ceil_h);
            let c = &mut l.cells[m.id as usize];
            c.floor_h = floor;
            c.ceil_h = ceil;
        }
        dirty
    }

    fn pass(&self, c: &Cell, n: &Cell) -> bool {
        let base = self.feet.max(c.floor_h.max(n.floor_h) as f64);
        base <= self.feet + STEP && base + HEIGHT <= roof(c).min(roof(n))
    }

    // Flood only portals touched by the footprint. Project against finite segments
    // (including jamb endpoints) and repeat since a push may expose another wall.
    fn slide(&self, l: &Level, mut p: V) -> (V, f64, f64) {
        let mut cells = vec![self.cell];
        let mut floor = l.cells[self.cell as usize].floor_h as f64;
        let mut top = roof(&l.cells[self.cell as usize]);
        for _ in 0..10 {
            cells.truncate(1);
            floor = l.cells[self.cell as usize].floor_h as f64;
            top = roof(&l.cells[self.cell as usize]);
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
                    let inward = (b - a).perp().normalize_or_zero();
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

    /// One tick. Direction is in map XY. Returns whether geometry changed.
    pub fn tick(&mut self, l: &mut Level, direction: V, jump: bool, run: bool) -> bool {
        let dirty = self.animate(l);
        let c = &l.cells[self.cell as usize];
        let wet = c
            .medium
            .is_some_and(|i| self.feet < (l.media[i as usize].height as f64));
        let speed = if run { 4.8 } else { 3.2 } * U * if wet { 0.55 } else { 1. };
        let wish = direction.clamp_length_max(1.) * speed;
        let accel = if self.grounded { 32. } else { 6. };
        self.velocity += (wish - self.velocity).clamp_length_max(accel * U * DT);
        let was_grounded = self.grounded && !jump;
        if jump && self.grounded {
            self.vz = JUMP;
        }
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
        self.vz -= GRAVITY * DT;
        self.feet += self.vz * DT;
        if self.feet + HEIGHT > top {
            self.feet = top - HEIGHT;
            self.vz = self.vz.min(0.);
        }
        // Walking down a step keeps contact; the eye catches up smoothly.
        self.grounded = self.feet <= floor || (was_grounded && self.feet - floor <= STEP);
        if self.grounded {
            self.eye_offset = (self.eye_offset + (self.feet - floor).max(0.)).min(0.42 * U);
            self.feet = floor;
            self.vz = 0.;
        }
        // Teleporters: grounded in the cell for a moment, then moved to the destination's centre.
        match l.cells[self.cell as usize].teleport {
            None => {
                self.tele_armed = true;
                self.tele_time = 0.;
            }
            // Never into a cell too low to stand in (a closed door opens once the player is in it).
            Some(dest)
                if self.tele_armed
                    && self.grounded
                    && l.cells.get(dest as usize).is_some_and(|d| d.platform.is_some() || roof(d) - d.floor_h as f64 >= HEIGHT) =>
            {
                self.tele_time += DT;
                if self.tele_time >= TELEPORT_DELAY {
                    let d = &l.cells[dest as usize];
                    let at = cell_centroid(l, d);
                    let floor = d.floor_h as f64;
                    self.place(l, dest, [at.x, at.y, floor + EYE]);
                    self.tele_armed = false;
                    self.tele_time = 0.;
                }
            }
            Some(_) => {
                if !self.tele_armed {
                    self.tele_time = 0.;
                }
            }
        }
        dirty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hangar() -> Level {
        Level::from_json(include_str!("../../../levels/hangar.json")).unwrap()
    }

    #[test]
    fn jump_respects_only_solid_ceilings() {
        let mut l = hangar();
        let id = l.spawns[0].cell;
        for mode in [SurfaceMode::Normal, SurfaceMode::Sky] {
            let c = &mut l.cells[id as usize];
            c.ceil_h = 1024;
            c.ceiling.mode = mode;
            let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
            let mut peak: f64 = 0.;
            for i in 0..120 {
                w.tick(&mut l, V::ZERO, i == 0, false);
                peak = peak.max(w.feet);
            }
            assert!(w.grounded);
            assert!(peak > 100.);
            assert_eq!(peak + HEIGHT > U, mode == SurfaceMode::Sky);
        }
    }

    #[test]
    fn lift_carries_rider_and_returns_after_delay() {
        let mut l = hangar();
        let id = l.spawns[0].cell;
        l.cells[id as usize].platform = Some(sl_map::Platform {
            floor_to: Some(512),
            ceil_to: None,
            speed: 1024,
            is_door: false,
        });
        let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
        for _ in 0..90 {
            w.tick(&mut l, V::ZERO, false, false);
        }
        assert_eq!(w.feet, 512.);
        w.place(&l, 54, [8500., 5300., EYE - 2048.]);
        for _ in 0..120 {
            w.tick(&mut l, V::ZERO, false, false);
        }
        assert_eq!(l.cells[id as usize].floor_h, 512);
        for _ in 0..150 {
            w.tick(&mut l, V::ZERO, false, false);
        }
        assert_eq!(l.cells[id as usize].floor_h, 0);
    }

    #[test]
    fn teleporter_fires_after_a_pause_and_does_not_retrigger() {
        let mut l = hangar();
        let id = l.spawns[0].cell;
        l.cells[id as usize].teleport = Some(54);
        l.cells[54].teleport = Some(id);
        let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
        for _ in 0..30 {
            w.tick(&mut l, V::ZERO, false, false);
        }
        assert_eq!(w.cell, id, "not yet");
        for _ in 0..60 {
            w.tick(&mut l, V::ZERO, false, false);
        }
        assert_eq!(w.cell, 54);
        for _ in 0..120 {
            w.tick(&mut l, V::ZERO, false, false);
        }
        assert_eq!(w.cell, 54, "armed again only after leaving a teleport cell");
    }
}
