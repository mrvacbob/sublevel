//! Vertical motion in liquid: floating, diving, steering by view and climbing out.
use glam::DVec2 as V;
use sl_map::Level;

use crate::geom::{heading, inward, nearest, roof, segments};
use crate::{CLIMB, DT, FLOAT_DEPTH, GRAVITY, HEIGHT, Input, R, STEP, U, Walker};

const SINK: f64 = 0.7 * U;
const SWIM_UP: f64 = 2.4 * U;
const DIVE: f64 = 2.4 * U;
/// Rate (per second) at which vertical speed approaches its target in liquid.
const DRAG: f64 = 8.;
/// Looking up or down less than `STEER_FROM` (radians) does not steer a swimmer vertically;
/// from `STEER_FULL` on, swimming forward rises or dives at full speed.
const STEER_FROM: f64 = 0.4;
const STEER_FULL: f64 = 0.85;
const CLIMB_SPEED: f64 = 2.8 * U;
/// Seconds a climb may take before it is given up.
const CLIMB_TIME: f64 = 1.5;

/// A climb out of liquid onto a ledge in progress.
pub(crate) struct Climb {
    /// Ledge floor height.
    top: f64,
    /// The push that started it; letting go or turning away drops back.
    dir: V,
    left: f64,
}

/// How hard the view steers up (1) or down (-1) while moving forward (reversed backward).
/// `direction` is the input direction clamped to unit length.
pub(crate) fn steer(input: &Input, direction: V) -> f64 {
    input.yaw.map_or(0., |y| direction.dot(heading(y)))
        * input.pitch.signum()
        * ((input.pitch.abs() - STEER_FROM) / (STEER_FULL - STEER_FROM)).clamp(0., 1.)
}

impl Walker {
    /// A climb ends on the ledge, on letting go or diving, or if it takes too long.
    pub(crate) fn update_climb(&mut self, l: &Level, input: &Input) {
        let floor = l.cells[self.cell as usize].floor_h as f64;
        if let Some(climb) = &mut self.climb {
            climb.left -= DT;
            if climb.left <= 0. || input.down || floor >= climb.top - 1. || input.direction.dot(climb.dir) <= 0.5 * climb.dir.length() {
                self.climb = None;
                self.vz = 0.;
            }
        }
    }

    /// Start (or raise) a climb if the swimmer is pushing against a ledge.
    pub(crate) fn seek_ledge(&mut self, l: &Level, direction: V, water: f64) {
        // Only from the top of the liquid (or as high as the ceiling lets the swimmer get).
        let high = (water - FLOAT_DEPTH).min(roof(&l.cells[self.cell as usize]) - HEIGHT);
        if self.feet >= high - 0.25 * U
            && let Some(top) = self.ledge(l, direction, water, high)
        {
            match &mut self.climb {
                // A narrow rim with a higher step behind it: carry on up.
                Some(climb) => climb.top = climb.top.max(top),
                None => self.climb = Some(Climb { top, dir: direction, left: CLIMB_TIME }),
            }
        }
    }

    /// The ledge a swimmer pushing toward `dir` is most squarely against, if it is one that
    /// floating will not carry them over (above `high` and the feet by more than a step) and is
    /// within climbing height of the water.
    fn ledge(&self, l: &Level, dir: V, water: f64, high: f64) -> Option<f64> {
        let dir = dir.normalize_or_zero();
        let mut cells = vec![self.cell];
        let mut best: Option<(f64, f64)> = None;
        let mut i = 0;
        while i < cells.len() {
            let c = &l.cells[cells[i] as usize];
            i += 1;
            for (a, b, nb) in segments(l, c) {
                let Some(id) = nb else { continue };
                if self.xy.distance(nearest(self.xy, a, b)) >= R + 0.06 * U {
                    continue;
                }
                let n = &l.cells[id as usize];
                if self.pass(c, n) {
                    if !cells.contains(&id) {
                        cells.push(id);
                    }
                    continue;
                }
                let top = n.floor_h as f64;
                let facing = dir.dot(-inward(a, b));
                if facing > 0.5
                    && top > self.feet.max(high) + STEP
                    && top <= water + CLIMB
                    && roof(c).min(roof(n)) - top >= HEIGHT
                    && best.is_none_or(|(f, _)| facing > f)
                {
                    best = Some((facing, top));
                }
            }
        }
        best.map(|(_, top)| top)
    }

    /// Set this tick's vertical speed: climbing, swimming (`water` is the surface height) or
    /// falling.
    pub(crate) fn accelerate_vertically(&mut self, input: &Input, steer: f64, water: Option<f64>) {
        if let Some(climb) = &self.climb {
            self.vz = ((climb.top + 0.05 * U - self.feet) * 10.).clamp(0., CLIMB_SPEED);
        } else if let (true, Some(water)) = (self.swimming, water) {
            let rise = ((water - FLOAT_DEPTH - self.feet) * 6.).clamp(-SINK, SWIM_UP);
            let target = if input.down {
                -DIVE
            } else if input.jump {
                rise
            } else {
                -SINK + (if steer > 0. { rise } else { -DIVE } + SINK) * steer.abs()
            };
            self.vz += (target - self.vz) * (1. - (-DRAG * DT).exp());
        } else {
            self.vz -= GRAVITY * DT;
        }
    }
}
