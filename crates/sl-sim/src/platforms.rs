//! Doors and lifts: each cell with a platform has a motor that moves its floor and ceiling.
use sl_map::{Cell, CellId, Level, SurfaceMode};

use crate::geom::{nearest, segments};
use crate::{DT, HEIGHT, R, Rules, U, Walker};

/// Seconds a door stays open after the player leaves, and a lift waits at its far end.
pub(crate) const HOLD: f64 = 1.5;
/// Seconds a platform started by a switch, trigger or chain stays out before it returns.
pub(crate) const HOLD_SWITCH: f64 = 20.0;

pub(crate) struct Motor {
    id: CellId,
    rest: [i32; 2],
    target: [i32; 2],
    travel: f64,
    phase: f64,
    /// +1 toward `target`, -1 toward `rest`.
    dir: f64,
    hold: f64,
    touched: bool,
    /// Has been started at least once (for `once` platforms).
    used: bool,
    door: bool,
}

impl Motor {
    fn new(id: CellId, c: &Cell) -> Option<Self> {
        let p = c.platform.as_ref()?;
        let rest = [c.floor_h, c.ceil_h];
        let target = [p.floor_to.unwrap_or(rest[0]), p.ceil_to.unwrap_or(rest[1])];
        let travel = (target[0] - rest[0]).abs().max((target[1] - rest[1]).abs()) as f64;
        Some(Motor {
            id,
            rest,
            target,
            travel: travel.max(1.),
            phase: 0.,
            dir: -1.,
            hold: 0.,
            touched: false,
            used: false,
            door: p.is_door,
        })
    }

    /// Stay out for at least `hold` seconds; a platform that works once stays out for good.
    fn hold_out(&mut self, once: bool, hold: f64) {
        self.hold = if once { f64::INFINITY } else { self.hold.max(hold) };
    }

    /// Doors open while the player is near (`wanted`) and close HOLD seconds after.
    fn drive_door(&mut self, wanted: bool, once: bool) {
        if wanted {
            self.used = true;
            self.hold_out(once, HOLD);
        } else {
            self.hold -= DT;
        }
        // Some maps encode the closed position as the extended endpoint.
        let reversed = self.target[1] - self.target[0] < self.rest[1] - self.rest[0];
        self.dir = if (self.hold > 0.) != reversed { 1. } else { -1. };
    }

    /// Lifts run to their other end when stepped on or walked into (`touch`), wait HOLD
    /// seconds, and return.
    fn drive_lift(&mut self, touch: bool, once: bool) {
        if touch && !self.touched && !(once && self.used) {
            self.dir = 1.;
            self.used = true;
            self.hold_out(once, HOLD);
        }
        self.touched = touch;
        if self.phase == 1. {
            self.hold -= DT;
            if self.hold <= 0. {
                self.dir = -1.;
            }
        }
    }
}

/// The motors of all platforms, and the motor index by cell.
pub(crate) fn motors(l: &Level) -> (Vec<Motor>, Vec<Option<usize>>) {
    let motors: Vec<Motor> = l.cells.iter().enumerate().filter_map(|(i, c)| Motor::new(i as CellId, c)).collect();
    let mut motor_of = vec![None; l.cells.len()];
    for (i, m) in motors.iter().enumerate() {
        motor_of[m.id as usize] = Some(i);
    }
    (motors, motor_of)
}

impl Walker {
    /// The motor index of the platform in `cell`, if it has one.
    pub(crate) fn motor(&self, cell: CellId) -> Option<usize> {
        self.motor_of.get(cell as usize).copied().flatten()
    }

    /// Whether the platform in motor `i` is out of its rest state or about to leave it.
    fn away(&self, i: usize) -> bool {
        let m = &self.motors[i];
        // A door is out (open) exactly while it is held; its rest end may be either position.
        if m.door { m.hold > 0. } else { m.phase > 0. || m.hold > 0. || m.dir > 0. }
    }

    /// Whether the platform in `cell` is out at the moment: a door held open, a lift raised or
    /// on its way.
    pub fn platform_out(&self, cell: CellId) -> bool {
        self.motor(cell).is_some_and(|i| self.away(i))
    }

    /// Start the platforms that run by themselves from the outset.
    pub(crate) fn start_active(&mut self, l: &Level) {
        for i in 0..self.motors.len() {
            if l.cells[self.motors[i].id as usize].platform.as_ref().is_some_and(|p| p.start_active) {
                self.start(l, i, HOLD);
            }
        }
    }

    /// Start the platform of motor `i`, and, if it chains, those next to it. A door stays open
    /// for `hold` seconds, a lift waits that long at its far end.
    pub(crate) fn start(&mut self, l: &Level, i: usize, hold: f64) {
        let mut stack = vec![i];
        let mut seen = vec![];
        while let Some(i) = stack.pop() {
            if seen.contains(&i) {
                continue;
            }
            seen.push(i);
            let c = &l.cells[self.motors[i].id as usize];
            let Some(p) = c.platform.as_ref() else { continue };
            let m = &mut self.motors[i];
            let once = p.once && self.rules == Rules::Strict;
            if once && m.used {
                continue;
            }
            let idle = m.phase == 0. && m.hold <= 0.;
            m.used = true;
            // Explore: a lift started from afar returns at once, so it never strands anyone.
            let hold = if self.rules == Rules::Explore && !p.is_door { hold.min(HOLD) } else { hold };
            m.hold_out(once, hold);
            if !p.is_door {
                m.dir = 1.;
            }
            if p.drives_light {
                self.pending_lights.extend(c.floor.light.into_iter().chain(c.ceiling.light).map(|x| x as usize));
            }
            if p.chain && idle {
                stack.extend(c.edges.iter().filter_map(|e| e.neighbor).filter_map(|n| self.motor(n)));
            }
        }
    }

    /// Stop the platform of motor `i`: a door closes, a lift goes back to rest.
    pub(crate) fn stop(&mut self, i: usize) {
        let m = &mut self.motors[i];
        m.hold = 0.;
        m.dir = -1.;
    }

    /// A panel operating one platform.
    pub(crate) fn toggle(&mut self, l: &Level, i: usize) {
        if !self.away(i) {
            self.start(l, i, HOLD_SWITCH);
        } else if self.rules == Rules::Strict {
            // Explore: brushing a panel never sends away a platform the player may be riding.
            self.stop(i);
        }
    }

    /// A panel operating every platform on a channel together: if any is out they are all
    /// stopped (strict rules only), otherwise all started.
    pub(crate) fn toggle_channel(&mut self, l: &Level, channel: u32) {
        let on: Vec<usize> = (0..self.motors.len())
            .filter(|&i| l.cells[self.motors[i].id as usize].platform.as_ref().is_some_and(|p| p.channel == channel))
            .collect();
        if !on.iter().any(|&i| self.away(i)) {
            on.iter().for_each(|&i| self.start(l, i, HOLD_SWITCH));
        } else if self.rules == Rules::Strict {
            on.iter().for_each(|&i| self.stop(i));
        }
    }

    /// Advance every platform by one tick, writing live heights directly to the level used for
    /// visibility and drawing. Returns whether any height changed.
    pub(crate) fn animate(&mut self, l: &mut Level) -> bool {
        let mut dirty = false;
        let strict = self.rules == Rules::Strict;
        for m in &mut self.motors {
            let id = m.id;
            let c = &l.cells[id as usize];
            let p = c.platform.as_ref().unwrap();
            // Only within the platform's height span, so stacked rooms don't trigger it.
            let span = m.rest[0].min(m.target[0]) as f64 - U..=m.rest[1].max(m.target[1]) as f64;
            let auto = p.auto || !strict;
            let once = p.once && strict;
            let near = |reach: f64| {
                (span.contains(&self.feet) || span.contains(&(self.feet + HEIGHT)))
                    && (self.cell == id
                        || segments(l, c).any(|(a, b, _)| nearest(self.xy, a, b).distance(self.xy) < reach))
            };
            if p.is_door {
                m.drive_door(auto && !(once && m.used) && near(1.5 * U), once);
            } else {
                m.drive_lift(auto && near(R + 0.1 * U), once);
            }
            // Explore: a platform that is in the player's way (a lift raised to the ceiling,
            // started by a trigger) goes back after the short hold, not the long one.
            if !strict && m.hold > HOLD && !p.is_door && (c.ceil_h - c.floor_h) as f64 <= HEIGHT && near(1.5 * U) {
                m.hold = HOLD;
            }
            let speed = if p.speed > 0 { p.speed as f64 } else { U };
            let phase = (m.phase + m.dir * speed * DT / m.travel).clamp(0., 1.);
            if phase == m.phase {
                continue;
            }
            let at = |i: usize| (m.rest[i] as f64 + phase * (m.target[i] - m.rest[i]) as f64).round() as i32;
            let (floor, ceil) = (at(0), at(1));
            // Never squeeze the player: wait instead.
            // (Opening up around a player who is stuck in a closed platform is fine.)
            if self.cell == id
                && c.ceiling.mode != SurfaceMode::Sky
                && ((ceil - floor) as f64) < HEIGHT
                && (ceil - floor) < c.ceil_h - c.floor_h
            {
                continue;
            }
            m.phase = phase;
            if self.cell == id && self.grounded {
                self.feet += (floor - c.floor_h) as f64;
            }
            dirty |= (floor, ceil) != (c.floor_h, c.ceil_h);
            let c = &mut l.cells[id as usize];
            c.floor_h = floor;
            c.ceil_h = ceil;
        }
        dirty
    }
}
