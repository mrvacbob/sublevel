//! Fixed-step walking. Positions and velocities use map units and seconds.
pub mod explore;
mod geom;
mod movement;
mod platforms;
mod swim;
mod switches;
#[cfg(test)]
mod tests;

use glam::DVec2 as V;
use sl_map::{CellId, Level, LightAnim, UNITS};

use geom::roof;
pub use geom::{cell_centroid, surface};
use platforms::Motor;
use swim::Climb;
use switches::Site;
pub use switches::USE_REACH;

const U: f64 = UNITS as f64;
pub const DT: f64 = 1. / 120.;
pub const EYE: f64 = 0.66 * U;
/// 819 map units, as in the classic physics files (0.8 WU truncated), so 0.8 WU arches fit.
pub const HEIGHT: f64 = 819.;
pub const R: f64 = 0.24 * U;
pub const STEP: f64 = 0.335 * U;
const GRAVITY: f64 = 16. * U;
const JUMP: f64 = 5.5 * U;
/// Highest ledge a standing jump gets the feet onto: the apex plus a step.
pub const REACH: f64 = JUMP * JUMP / (2. * GRAVITY) + STEP;
// Liquids. The surface is the cell medium's static height, the same value the renderer draws and
// tints with (the format has no tide or current).
/// Liquid deeper than this over the feet (about the waist) floats the walker; less is wading.
pub const SWIM_DEPTH: f64 = 0.48 * U;
/// Where the feet settle under the surface while holding jump: the eye stays 0.14 WU clear.
pub const FLOAT_DEPTH: f64 = EYE - 0.14 * U;
/// Highest ledge above the surface a swimmer can climb onto.
pub const CLIMB: f64 = REACH;
/// Horizontal speed factors.
const WADE: f64 = 0.85;
const SWIM: f64 = 0.65;
const SWIM_ACCEL: f64 = 10. * U;
/// Fastest downward speed carried into liquid from a fall.
const PLUNGE: f64 = 5. * U;

/// How platforms are operated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rules {
    /// Every platform also works by stepping on or approaching it, whatever its `auto` flag;
    /// switches, triggers and channels work on top. `once` is ignored, and a platform that
    /// blocks the player lets go after the usual short hold. The viewer never gets less
    /// explorable than without switches.
    #[default]
    Explore,
    /// Platforms obey their flags: those that are not `auto` need a switch, trigger or channel.
    Strict,
}

/// One tick of player input.
#[derive(Debug, Clone, Copy, Default)]
pub struct Input {
    /// Desired movement in map XY, length 0..=1.
    pub direction: V,
    /// Level input: a jump needs a fresh press (false then true), holding does not repeat.
    /// While swimming, holding it swims up.
    pub jump: bool,
    /// Held to dive while swimming; ignored otherwise.
    pub down: bool,
    pub run: bool,
    /// View pitch in radians, up positive. Together with `yaw` it lets a swimmer moving forward
    /// follow a steep view up or down; `jump` and `down` win over it.
    pub pitch: f64,
    /// The "use" key is down. Acts on the press, not while held.
    pub use_key: bool,
    /// Where the player looks, radians (0 = +X, toward +Y), for aiming "use" at a panel. `None`
    /// means unknown: any panel within reach counts.
    pub yaw: Option<f64>,
}

pub struct Walker {
    pub cell: CellId,
    pub xy: V,
    pub feet: f64,
    velocity: V,
    vz: f64,
    grounded: bool,
    swimming: bool,
    climb: Option<Climb>,
    eye_offset: f64,
    motors: Vec<Motor>,
    /// Motor index by cell.
    motor_of: Vec<Option<usize>>,
    sites: Vec<Site>,
    /// Sites by cell.
    sites_in: Vec<Vec<usize>>,
    /// Sites the player touched last tick.
    touched_sites: Vec<usize>,
    /// Per light: whether it is on, and its other look (intensity, animation) to swap to.
    light_on: Vec<bool>,
    light_alt: Vec<(f32, Option<LightAnim>)>,
    pub rules: Rules,
    jump_held: bool,
    use_held: bool,
    last_cell: CellId,
    /// Lights to switch on at the next tick (platforms that drive a light).
    pending_lights: Vec<usize>,
    /// Seconds spent grounded inside a teleport cell, and whether the next one may trigger.
    tele_time: f64,
    tele_armed: bool,
}

impl Walker {
    pub fn new(l: &Level, cell: CellId, eye: [f64; 3]) -> Self {
        let (motors, motor_of) = platforms::motors(l);
        let (sites, sites_in) = switches::sites(l);
        let mut w = Self {
            cell,
            xy: V::ZERO,
            feet: 0.,
            velocity: V::ZERO,
            vz: 0.,
            grounded: false,
            swimming: false,
            climb: None,
            eye_offset: 0.,
            motors,
            motor_of,
            sites,
            sites_in,
            touched_sites: Vec::new(),
            light_on: l.lights.iter().map(|x| !x.starts_off).collect(),
            light_alt: l.lights.iter().map(|x| (x.flip_to.unwrap_or(0.), None)).collect(),
            rules: Rules::Explore,
            jump_held: false,
            use_held: false,
            last_cell: cell,
            pending_lights: Vec::new(),
            tele_time: 0.,
            tele_armed: true,
        };
        w.place(l, cell, eye);
        w.start_active(l);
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
        self.swimming = surface(l, c).is_some_and(|s| s - self.feet > SWIM_DEPTH);
        self.climb = None;
    }
    /// Deep enough in liquid to float (as of the last tick).
    pub fn swimming(&self) -> bool {
        self.swimming
    }
    pub fn grounded(&self) -> bool {
        self.grounded
    }
    pub fn eye(&self) -> [f64; 3] {
        [self.xy.x, self.xy.y, self.feet + EYE + self.eye_offset]
    }

    /// One tick without panels: direction is in map XY. Returns whether geometry or lights
    /// changed.
    pub fn tick(&mut self, l: &mut Level, direction: V, jump: bool, run: bool) -> bool {
        self.tick_input(l, &Input { direction, jump, run, ..Default::default() })
    }

    /// One tick. Returns whether geometry or lights changed (the renderer must pick it up).
    pub fn tick_input(&mut self, l: &mut Level, input: &Input) -> bool {
        // A jump needs a fresh press.
        let jump = input.jump && !self.jump_held;
        self.jump_held = input.jump;
        let mut dirty = false;
        for id in std::mem::take(&mut self.pending_lights) {
            dirty |= self.set_light(l, id, true);
        }
        if input.use_key && !self.use_held {
            dirty |= self.use_panel(l, input.yaw);
        }
        self.use_held = input.use_key;
        dirty |= self.animate(l);
        let water = surface(l, &l.cells[self.cell as usize]);
        let depth = water.map_or(0., |s| s - self.feet);
        self.update_climb(l, input);
        let swimming = depth > SWIM_DEPTH;
        if swimming && !self.swimming {
            // Splash: a fall is mostly stopped by the surface.
            self.vz = self.vz.max(-PLUNGE);
        }
        self.swimming = swimming;
        let afloat = swimming || self.climb.is_some();
        let factor = if afloat { SWIM } else if depth > 0. { WADE } else { 1. };
        let speed = if input.run { 4.4 } else { 2.8 } * U * factor;
        let direction = input.direction.clamp_length_max(1.);
        let wish = direction * speed;
        let accel = if afloat { SWIM_ACCEL } else if self.grounded { 32. * U } else { 6. * U };
        self.velocity += (wish - self.velocity).clamp_length_max(accel * DT);
        let was_grounded = self.grounded && !jump && !afloat;
        if jump && self.grounded && !afloat {
            self.vz = JUMP;
        }
        let (floor, top) = self.advance(l);
        let steer = swim::steer(input, direction);
        let diving = input.down || (!input.jump && steer < -0.5);
        if afloat
            && !diving
            && let Some(water) = water
        {
            self.seek_ledge(l, input.direction, water);
        }
        self.accelerate_vertically(input, steer, water);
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
        self.teleport(l);
        // Entering a trigger cell fires it; standing in it does not.
        if self.cell != self.last_cell {
            self.last_cell = self.cell;
            dirty |= self.fire_trigger(l, self.cell);
        }
        dirty |= self.touch_panels(l);
        dirty
    }
}
