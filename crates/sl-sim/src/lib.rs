//! Fixed-step walking. Positions and velocities use map units and seconds.
use glam::DVec2 as V;
use sl_map::{Cell, CellId, Level, SurfaceMode, UNITS};

const U: f64 = UNITS as f64;
pub const DT: f64 = 1. / 120.;
pub const EYE: f64 = 0.66 * U;
const HEIGHT: f64 = 0.8 * U;
const R: f64 = 0.24 * U;
const STEP: f64 = 0.335 * U;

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
    hold: f64,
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
                    hold: 0.,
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
    pub fn eye(&self) -> [f64; 3] {
        [self.xy.x, self.xy.y, self.feet + EYE + self.eye_offset]
    }

    // Write live heights directly to the instance used for visibility and drawing.
    fn animate(&mut self, l: &mut Level) -> bool {
        let mut dirty = false;
        for m in &mut self.motors {
            let c = &l.cells[m.id as usize];
            let p = c.platform.as_ref().unwrap();
            let riding = self.cell == m.id && self.grounded;
            let door = p.is_door;
            let active = if door {
                self.cell == m.id
                    || segments(l, c)
                        .any(|(a, b, _)| nearest(self.xy, a, b).distance(self.xy) < 1.5 * U)
            } else {
                riding
            };
            if active {
                m.hold = 1.5;
            } else {
                m.hold -= DT;
            }
            // Some maps encode the closed position as the extended endpoint.
            let reversed = door && m.target[1] - m.target[0] < m.rest[1] - m.rest[0];
            let extend = (m.hold > 0.) != reversed;
            let delta = if p.speed > 0 { p.speed as f64 } else { U } * DT / m.travel;
            let phase = (m.phase + if extend { delta } else { -delta }).clamp(0., 1.);
            if phase == m.phase {
                continue;
            }
            let at = |i: usize| {
                (m.rest[i] as f64 + phase * (m.target[i] - m.rest[i]) as f64).round() as i32
            };
            let (floor, ceil) = (at(0), at(1));
            if self.cell == m.id
                && c.ceiling.mode != SurfaceMode::Sky
                && ((ceil - floor) as f64) < HEIGHT
            {
                continue;
            }
            m.phase = phase;
            if riding {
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
                    // Split walls may have multiple collinear portal edges.
                    let hit = start.lerp(p, t);
                    (hit.distance_squared(nearest(hit, a, b)) < 1e-10).then_some((t, nb))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((t, nb)) = exit else {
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
        if jump && self.grounded {
            self.vz = 5.1 * U;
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
        self.vz -= 16. * U * DT;
        self.feet += self.vz * DT;
        if self.feet + HEIGHT > top {
            self.feet = top - HEIGHT;
            self.vz = self.vz.min(0.);
        }
        self.grounded = self.feet <= floor;
        if self.grounded {
            self.feet = floor;
            self.vz = 0.;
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
}
