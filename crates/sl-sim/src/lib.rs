//! Fixed-step walking. Positions and velocities use map units and seconds.
pub mod explore;

use glam::DVec2 as V;
use sl_map::{Cell, CellId, Level, LightAnim, Switch, SwitchKind, SurfaceMode, TriggerEffect, UNITS};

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
const SINK: f64 = 0.7 * U;
const SWIM_UP: f64 = 2.4 * U;
const DIVE: f64 = 2.4 * U;
/// Rate (per second) at which vertical speed approaches its target in liquid.
const DRAG: f64 = 8.;
/// Fastest downward speed carried into liquid from a fall.
const PLUNGE: f64 = 5. * U;
/// Looking up or down less than `STEER_FROM` (radians) does not steer a swimmer vertically;
/// from `STEER_FULL` on, swimming forward rises or dives at full speed.
const STEER_FROM: f64 = 0.4;
const STEER_FULL: f64 = 0.85;
const CLIMB_SPEED: f64 = 2.8 * U;
/// Seconds a climb may take before it is given up.
const CLIMB_TIME: f64 = 1.5;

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

/// Seconds a door stays open after the player leaves, and a lift waits at its far end.
const HOLD: f64 = 1.5;
/// Seconds a platform started by a switch, trigger or chain stays out before it returns.
const HOLD_SWITCH: f64 = 20.0;
/// How far from a wall panel "use" works, and how close touching it counts (plus the radius).
pub const USE_REACH: f64 = 1.1 * U;
const TOUCH: f64 = 0.12 * U;
/// Half-angle of the cone in front of the player within which a panel can be used.
const FACING_COS: f64 = 0.5;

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
        .map(move |(i, e)| {
            // A `blocks` portal (observation window, forcefield) is see-through but solid.
            (point(i), point(i + 1), if e.blocks { None } else { e.neighbor })
        })
}
/// Liquid surface height in `c`, if there is liquid above its floor.
pub fn surface(l: &Level, c: &Cell) -> Option<f64> {
    let m = l.media.get(c.medium? as usize)?;
    (m.height > c.floor_h).then_some(m.height as f64)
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
    /// Has been started at least once (for `once` platforms).
    used: bool,
    door: bool,
}

/// A wall panel: the cell and edge it is on, with the edge's end points.
struct Site {
    cell: CellId,
    a: V,
    b: V,
    switch: Switch,
    touching: bool,
}

/// A climb out of liquid onto a ledge in progress.
struct Climb {
    /// Ledge floor height.
    top: f64,
    /// The push that started it; letting go or turning away drops back.
    dir: V,
    left: f64,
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

/// Seconds the player must stand still-ish in a teleporter before it fires.
const TELEPORT_DELAY: f64 = 0.5;

/// Centre of a cell: the mean of its vertices (cells are convex).
pub fn cell_centroid(l: &Level, c: &Cell) -> V {
    let n = c.verts.len().max(1) as f64;
    c.verts.iter().filter_map(|&v| l.vertices.get(v as usize)).fold(V::ZERO, |a, p| a + V::new(p[0] as f64, p[1] as f64)) / n
}

impl Walker {
    pub fn new(l: &Level, cell: CellId, eye: [f64; 3]) -> Self {
        let motors: Vec<Motor> = l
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
                    used: false,
                    door: p.is_door,
                })
            })
            .collect();
        let mut motor_of = vec![None; l.cells.len()];
        for (i, m) in motors.iter().enumerate() {
            motor_of[m.id as usize] = Some(i);
        }
        let mut sites = Vec::new();
        let mut sites_in = vec![Vec::new(); l.cells.len()];
        for (ci, c) in l.cells.iter().enumerate() {
            let n = c.verts.len();
            for (i, e) in c.edges.iter().enumerate() {
                let Some(switch) = e.switch else { continue };
                let (Some(&a), Some(&b)) = (l.vertices.get(c.verts[i] as usize), l.vertices.get(c.verts[(i + 1) % n] as usize)) else {
                    continue;
                };
                sites_in[ci].push(sites.len());
                sites.push(Site { cell: ci as CellId, a: V::from_array(a.map(f64::from)), b: V::from_array(b.map(f64::from)), switch, touching: false });
            }
        }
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
        // Platforms that run by themselves start at once.
        for i in 0..w.motors.len() {
            if l.cells[w.motors[i].id as usize].platform.as_ref().is_some_and(|p| p.start_active) {
                w.start(l, i, HOLD);
            }
        }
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

    /// Whether the platform in motor `i` is out of its rest state or about to leave it.
    fn away(&self, i: usize) -> bool {
        let m = &self.motors[i];
        // A door is out (open) exactly while it is held; its rest end may be either position.
        if m.door { m.hold > 0. } else { m.phase > 0. || m.hold > 0. || m.dir > 0. }
    }

    /// Whether the platform in `cell` is out at the moment: a door held open, a lift raised or
    /// on its way.
    pub fn platform_out(&self, cell: CellId) -> bool {
        self.motor_of.get(cell as usize).copied().flatten().is_some_and(|i| self.away(i))
    }

    /// Start the platform of motor `i`, and, if it chains, those next to it. A door stays open
    /// for `hold` seconds, a lift waits that long at its far end.
    fn start(&mut self, l: &Level, i: usize, hold: f64) {
        let mut stack = vec![i];
        let mut seen = vec![];
        while let Some(i) = stack.pop() {
            if seen.contains(&i) {
                continue;
            }
            seen.push(i);
            let id = self.motors[i].id;
            let Some(p) = l.cells[id as usize].platform.as_ref() else { continue };
            let m = &mut self.motors[i];
            let once = p.once && self.rules == Rules::Strict;
            if once && m.used {
                continue;
            }
            let idle = m.phase == 0. && m.hold <= 0.;
            m.used = true;
            // Explore: a lift started from afar returns at once, so it never strands anyone.
            let hold = if self.rules == Rules::Explore && !p.is_door { hold.min(HOLD) } else { hold };
            // A platform that works once goes out and stays there.
            m.hold = if once { f64::INFINITY } else { m.hold.max(hold) };
            if !p.is_door {
                m.dir = 1.;
            }
            if p.drives_light {
                let c = &l.cells[id as usize];
                self.pending_lights.extend(c.floor.light.into_iter().chain(c.ceiling.light).map(|x| x as usize));
            }
            if p.chain && idle {
                let c = &l.cells[id as usize];
                stack.extend(c.edges.iter().filter_map(|e| e.neighbor).filter_map(|n| self.motor_of[n as usize]));
            }
        }
    }

    /// Stop the platform of motor `i`: a door closes, a lift goes back to rest.
    fn stop(&mut self, i: usize) {
        let m = &mut self.motors[i];
        m.hold = 0.;
        m.dir = -1.;
    }

    fn toggle(&mut self, l: &Level, i: usize) {
        // Explore: brushing a panel never sends away a platform the player may be riding.
        if self.away(i) && self.rules == Rules::Strict {
            self.stop(i)
        } else if !self.away(i) {
            self.start(l, i, HOLD_SWITCH)
        }
    }

    /// Put light `id` into the on or off state. Returns whether it changed.
    fn set_light(&mut self, l: &mut Level, id: usize, on: bool) -> bool {
        let (Some(state), Some(light)) = (self.light_on.get_mut(id), l.lights.get_mut(id)) else { return false };
        if *state == on {
            return false;
        }
        *state = on;
        let alt = &mut self.light_alt[id];
        std::mem::swap(&mut light.intensity, &mut alt.0);
        std::mem::swap(&mut light.anim, &mut alt.1);
        true
    }

    /// Whether light `id` is on.
    pub fn light_is_on(&self, id: usize) -> bool {
        self.light_on.get(id).copied().unwrap_or(false)
    }

    /// Operate a panel. Returns whether the level changed in a way the renderer must pick up.
    fn press(&mut self, l: &mut Level, switch: Switch) -> bool {
        match switch.kind {
            SwitchKind::Platform => {
                if let Some(i) = self.motor_of.get(switch.target as usize).copied().flatten() {
                    self.toggle(l, i);
                }
                false
            }
            SwitchKind::Light => {
                let on = !self.light_is_on(switch.target as usize);
                self.set_light(l, switch.target as usize, on)
            }
            SwitchKind::Channel => {
                let chan = switch.target;
                // Channel 0 means "none"; never let a bad switch flip every untagged platform.
                if chan == 0 {
                    return false;
                }
                let on: Vec<usize> = (0..self.motors.len())
                    .filter(|&i| l.cells[self.motors[i].id as usize].platform.as_ref().is_some_and(|p| p.channel == chan))
                    .collect();
                if on.iter().any(|&i| self.away(i)) {
                    if self.rules == Rules::Strict {
                        on.iter().for_each(|&i| self.stop(i));
                    }
                } else {
                    on.iter().for_each(|&i| self.start(l, i, HOLD_SWITCH));
                }
                let mut changed = false;
                for id in 0..l.lights.len() {
                    if l.lights[id].channel == chan {
                        let want = !self.light_is_on(id);
                        changed |= self.set_light(l, id, want);
                    }
                }
                changed
            }
            SwitchKind::Terminal | SwitchKind::Recharger | SwitchKind::Other => false,
        }
    }

    fn fire_trigger(&mut self, l: &mut Level, cell: CellId) -> bool {
        let Some(t) = l.cells[cell as usize].trigger else { return false };
        match t.effect {
            TriggerEffect::PlatformOn | TriggerEffect::PlatformOff => {
                if let Some(i) = self.motor_of.get(t.target as usize).copied().flatten() {
                    if t.effect == TriggerEffect::PlatformOn { self.start(l, i, HOLD_SWITCH) } else if self.rules == Rules::Strict { self.stop(i) }
                }
                false
            }
            TriggerEffect::LightOn | TriggerEffect::LightOff => self.set_light(l, t.target as usize, t.effect == TriggerEffect::LightOn),
        }
    }

    /// Panels the player could reach: those on this cell and on its portal neighbours.
    fn nearby_sites(&self, l: &Level) -> Vec<usize> {
        let mut out = self.sites_in[self.cell as usize].clone();
        for nb in l.cells[self.cell as usize].edges.iter().filter_map(|e| e.neighbor) {
            out.extend(&self.sites_in[nb as usize]);
        }
        out
    }

    /// Press the panel in front of the player, if any. Returns whether anything was pressed.
    pub fn use_panel(&mut self, l: &mut Level, yaw: Option<f64>) -> (bool, bool) {
        let facing = yaw.map(|y| V::new(y.cos(), y.sin()));
        // The panel nearest the crosshair wins (nearest by distance when the view is unknown).
        let best = self
            .nearby_sites(l)
            .into_iter()
            .filter_map(|i| {
                let st = &self.sites[i];
                let q = nearest(self.xy, st.a, st.b);
                let d = q.distance(self.xy);
                let dot = facing.map_or(1., |f| if d < 0.05 * U { 1. } else { (q - self.xy).normalize_or_zero().dot(f) });
                (d <= USE_REACH && dot >= FACING_COS).then_some((if facing.is_some() { -dot } else { d }, i))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        match best {
            Some((_, i)) => {
                let sw = self.sites[i].switch;
                (true, self.press(l, sw))
            }
            None => (false, false),
        }
    }

    /// Walking up to a panel presses it, once per approach.
    /// Only panels in the current cell can be touched, so only those and the ones touched last
    /// tick are looked at.
    fn touch_panels(&mut self, l: &mut Level) -> bool {
        let mut changed = false;
        // Left the cell: those panels count as let go (re-entering and touching presses again).
        for i in std::mem::take(&mut self.touched_sites) {
            if self.sites[i].cell != self.cell {
                self.sites[i].touching = false;
            }
        }
        for k in 0..self.sites_in[self.cell as usize].len() {
            let i = self.sites_in[self.cell as usize][k];
            let st = &self.sites[i];
            let touching = nearest(self.xy, st.a, st.b).distance(self.xy) < R + TOUCH;
            let rising = touching && !st.touching;
            let sw = st.switch;
            self.sites[i].touching = touching;
            if touching {
                self.touched_sites.push(i);
            }
            if rising && matches!(sw.kind, SwitchKind::Platform | SwitchKind::Light | SwitchKind::Channel) {
                changed |= self.press(l, sw);
            }
        }
        changed
    }

    // Write live heights directly to the instance used for visibility and drawing.
    // Doors open while the player is near and close HOLD seconds after. Lifts run to their
    // other end when stepped on or walked into, wait HOLD seconds, and return.
    fn animate(&mut self, l: &mut Level) -> bool {
        let mut dirty = false;
        let strict = self.rules == Rules::Strict;
        for m in &mut self.motors {
            let c = &l.cells[m.id as usize];
            let p = c.platform.as_ref().unwrap();
            // Only within the platform's height span, so stacked rooms don't trigger it.
            let span = m.rest[0].min(m.target[0]) as f64 - U..=m.rest[1].max(m.target[1]) as f64;
            let auto = p.auto || !strict;
            let once = p.once && strict;
            let near = |reach: f64| {
                (span.contains(&self.feet) || span.contains(&(self.feet + HEIGHT)))
                    && (self.cell == m.id
                        || segments(l, c).any(|(a, b, _)| nearest(self.xy, a, b).distance(self.xy) < reach))
            };
            if p.is_door {
                m.hold = if auto && !(once && m.used) && near(1.5 * U) {
                    m.used = true;
                    if once { f64::INFINITY } else { m.hold.max(HOLD) }
                } else {
                    m.hold - DT
                };
                // Some maps encode the closed position as the extended endpoint.
                let reversed = m.target[1] - m.target[0] < m.rest[1] - m.rest[0];
                m.dir = if (m.hold > 0.) != reversed { 1. } else { -1. };
            } else {
                let touch = auto && near(R + 0.1 * U);
                if touch && !m.touched && !(once && m.used) {
                    (m.dir, m.hold, m.used) = (1., if once { f64::INFINITY } else { m.hold.max(HOLD) }, true);
                }
                m.touched = touch;
                if m.phase == 1. {
                    m.hold -= DT;
                    if m.hold <= 0. {
                        m.dir = -1.;
                    }
                }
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
            if self.cell == m.id
                && c.ceiling.mode != SurfaceMode::Sky
                && ((ceil - floor) as f64) < HEIGHT
                && (ceil - floor) < c.ceil_h - c.floor_h
            {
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
                let facing = dir.dot(-(b - a).perp().normalize_or_zero());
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

    /// One tick without panels: direction is in map XY. Returns whether geometry or lights
    /// changed.
    pub fn tick(&mut self, l: &mut Level, direction: V, jump: bool, run: bool) -> bool {
        self.tick_input(l, &Input { direction, jump, run, ..Default::default() })
    }

    /// One tick. Returns whether geometry or lights changed (the renderer must pick it up).
    pub fn tick_input(&mut self, l: &mut Level, input: &Input) -> bool {
        let (direction, run) = (input.direction, input.run);
        // A jump needs a fresh press.
        let jump = input.jump && !self.jump_held;
        self.jump_held = input.jump;
        let mut dirty = false;
        for id in std::mem::take(&mut self.pending_lights) {
            dirty |= self.set_light(l, id, true);
        }
        if input.use_key && !self.use_held {
            dirty |= self.use_panel(l, input.yaw).1;
        }
        self.use_held = input.use_key;
        dirty |= self.animate(l);
        let water = surface(l, &l.cells[self.cell as usize]);
        let depth = water.map_or(0., |s| s - self.feet);
        let floor_here = l.cells[self.cell as usize].floor_h as f64;
        // A climb ends on the ledge, on letting go or diving, or if it takes too long.
        if let Some(climb) = &mut self.climb {
            climb.left -= DT;
            if climb.left <= 0. || input.down || floor_here >= climb.top - 1. || direction.dot(climb.dir) <= 0.5 * climb.dir.length() {
                self.climb = None;
                self.vz = 0.;
            }
        }
        let swimming = depth > SWIM_DEPTH;
        if swimming && !self.swimming {
            // Splash: a fall is mostly stopped by the surface.
            self.vz = self.vz.max(-PLUNGE);
        }
        self.swimming = swimming;
        let afloat = swimming || self.climb.is_some();
        let factor = if afloat { SWIM } else if depth > 0. { WADE } else { 1. };
        let speed = if run { 4.4 } else { 2.8 } * U * factor;
        let wish = direction.clamp_length_max(1.) * speed;
        let accel = if afloat { SWIM_ACCEL } else if self.grounded { 32. * U } else { 6. * U };
        self.velocity += (wish - self.velocity).clamp_length_max(accel * DT);
        let was_grounded = self.grounded && !jump && !afloat;
        if jump && self.grounded && !afloat {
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
        // How hard the view steers up (1) or down (-1) while moving forward (reversed backward).
        let steer = input.yaw.map_or(0., |y| direction.clamp_length_max(1.).dot(V::new(y.cos(), y.sin())))
            * input.pitch.signum()
            * ((input.pitch.abs() - STEER_FROM) / (STEER_FULL - STEER_FROM)).clamp(0., 1.);
        let diving = input.down || (!input.jump && steer < -0.5);
        if (swimming || self.climb.is_some()) && !diving && let Some(water) = water {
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
        if let Some(climb) = &self.climb {
            self.vz = ((climb.top + 0.05 * U - self.feet) * 10.).clamp(0., CLIMB_SPEED);
        } else if let (true, Some(water)) = (swimming, water) {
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
                    if let Some(i) = self.motor_of[dest as usize]
                        && roof(d) - floor < HEIGHT
                    {
                        self.start(l, i, HOLD_SWITCH);
                    }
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
        // Entering a trigger cell fires it; standing in it does not.
        if self.cell != self.last_cell {
            self.last_cell = self.cell;
            dirty |= self.fire_trigger(l, self.cell);
        }
        dirty |= self.touch_panels(l);
        dirty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hangar() -> Level {
        Level::from_json(include_str!("../../../levels/hangar.json")).unwrap()
    }

    /// Three square rooms in a row along +X, each 4 WU wide: a dry bank at height 0, a pool
    /// with the given floor and water surface, and a far bank at `bank`.
    fn pool(floor: i32, water: i32, bank: i32) -> Level {
        let s = sl_map::Surface { material: 0, offset: [0; 2], light: None, mode: SurfaceMode::Normal };
        let mut l = Level { version: sl_map::FORMAT_VERSION, name: "pool".into(), ..Default::default() };
        l.materials.push(Default::default());
        l.media.push(sl_map::Medium { kind: "water".into(), height: water, color: [0.; 3], material: None });
        l.vertices = (0..4).flat_map(|i| [[i * 4096, 0], [i * 4096, 4096]]).collect();
        for (i, floor_h) in [0, floor, bank].into_iter().enumerate() {
            let v = 2 * i as u32;
            let edge = |nb: Option<u32>| sl_map::Edge { neighbor: nb, ..Default::default() };
            let east = (i < 2).then_some(i as u32 + 1);
            let west = (i > 0).then(|| i as u32 - 1);
            l.cells.push(Cell {
                verts: vec![v, v + 2, v + 3, v + 1],
                edges: vec![edge(None), edge(east), edge(None), edge(west)],
                floor_h,
                ceil_h: 6144,
                floor: s.clone(),
                ceiling: s.clone(),
                medium: (i == 1).then_some(0),
                platform: None,
                teleport: None,
                trigger: None,
                tags: vec![],
            });
        }
        l
    }

    fn run(w: &mut Walker, l: &mut Level, seconds: f64, input: Input) {
        for _ in 0..(seconds / DT) as usize {
            w.tick_input(l, &input);
        }
    }

    #[test]
    fn deep_pool_floats_sinks_slowly_and_jump_reaches_the_surface() {
        let mut l = pool(-4096, -200, 0);
        // Dropped from well above the middle of the pool.
        let mut w = Walker::new(&l, 1, [6144., 2048., 1500. + EYE]);
        run(&mut w, &mut l, 1.0, Input::default());
        assert!(w.swimming() && !w.grounded());
        assert!(w.feet > -2500., "the surface stopped the fall: {}", w.feet);
        let before = w.feet;
        run(&mut w, &mut l, 0.5, Input::default());
        assert!(w.feet < before && before - w.feet < 0.6 * U, "slow sinking");
        run(&mut w, &mut l, 3.0, Input { jump: true, ..Default::default() });
        assert!(w.eye()[2] > -200., "eye above the surface: {}", w.eye()[2]);
        assert!(w.feet < -200., "but still in the water");
        run(&mut w, &mut l, 2.0, Input { down: true, ..Default::default() });
        assert!(w.grounded() && w.feet == -4096., "diving reaches the floor");
    }

    #[test]
    fn steep_view_steers_a_swimmer_but_a_shallow_one_does_not() {
        // Depth change over half a second of swimming forward from mid-water.
        let dz = |pitch: f64, jump: bool, start: f64| {
            let mut l = pool(-4096, -200, 0);
            let mut w = Walker::new(&l, 1, [5000., 2048., start + EYE]);
            run(&mut w, &mut l, 0.5, Input { direction: V::X, yaw: Some(0.), pitch, jump, ..Default::default() });
            w.feet - start
        };
        assert_eq!(dz(-0.3, false, -2000.), dz(0., false, -2000.));
        assert!(dz(-1., false, -2000.) < dz(0., false, -2000.) - 0.4 * U);
        assert!(dz(1., false, -2000.) > 0.4 * U);
        let float = -200. - FLOAT_DEPTH;
        assert!(dz(-1., true, float).abs() < 1., "holding jump stays at the surface whatever the view");
        assert!(dz(1., false, float).abs() < 0.05 * U, "looking up does not leave the water");
    }

    #[test]
    fn swimmer_climbs_out_onto_a_bank_above_the_water() {
        for (bank, out) in [(0, true), (700, true), (2000, false)] {
            let mut l = pool(-4096, -200, bank);
            let mut w = Walker::new(&l, 1, [6144., 2048., EYE - 2000.]);
            run(&mut w, &mut l, 5.0, Input { direction: V::X, jump: true, ..Default::default() });
            assert_eq!(w.cell == 2, out, "bank {bank}: cell {} feet {}", w.cell, w.feet);
            if out {
                assert!(w.grounded() && !w.swimming() && w.feet == bank as f64);
            }
        }
    }

    #[test]
    fn shallow_water_is_waded() {
        let mut l = pool(-300, -100, 0);
        let mut w = Walker::new(&l, 0, [2048., 2048., EYE]);
        let mut in_pool = 0;
        for _ in 0..600 {
            w.tick(&mut l, V::X, false, false);
            assert!(!w.swimming());
            if (4608. ..7680.).contains(&w.xy.x) {
                assert!(w.grounded() && w.feet == -300.);
                in_pool += 1;
            }
        }
        assert!(in_pool > 0 && w.cell == 2 && w.grounded(), "walked in, through and up the step");
    }

    #[test]
    fn blocks_portals_are_solid_but_other_portals_are_not() {
        let l = hangar();
        let (mut blocked, mut open) = (0, 0);
        for c in &l.cells {
            for (e, (_, _, nb)) in c.edges.iter().zip(segments(&l, c)) {
                if e.blocks {
                    assert!(e.neighbor.is_some() && nb.is_none());
                    blocked += 1;
                } else {
                    assert_eq!(nb, e.neighbor);
                    open += (nb.is_some()) as usize;
                }
            }
        }
        assert!(blocked > 0 && open > 0);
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
            auto: true,
            start_active: false,
            channel: 0,
            chain: false,
            once: false,
            drives_light: false,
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

    /// A lift in the spawn cell that only a switch (on the neighbouring cell's wall) or a
    /// trigger cell may start.
    fn manual_lift(l: &mut Level) -> CellId {
        let id = l.spawns[0].cell;
        l.cells[id as usize].platform = Some(sl_map::Platform {
            floor_to: Some(512),
            ceil_to: None,
            speed: 1024,
            is_door: false,
            auto: false,
            start_active: false,
            channel: 0,
            chain: false,
            once: false,
            drives_light: false,
        });
        id
    }

    #[test]
    fn manual_platform_ignores_stepping_and_obeys_switch_and_trigger() {
        let mut l = hangar();
        let id = manual_lift(&mut l);
        let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
        w.rules = Rules::Strict;
        for _ in 0..120 {
            w.tick(&mut l, V::ZERO, false, false);
        }
        assert_eq!(l.cells[id as usize].floor_h, 0, "standing on it does nothing");
        // A panel on one of its own walls: pressing "use" facing it starts the lift.
        let c = &mut l.cells[id as usize];
        let n = c.edges.len();
        let e = (0..n).find(|&i| c.edges[i].neighbor.is_none()).unwrap();
        c.edges[e].switch = Some(Switch { kind: SwitchKind::Platform, target: id });
        let (a, b) = {
            let c = &l.cells[id as usize];
            let p = |i: usize| V::from_array(l.vertices[c.verts[i % n] as usize].map(f64::from));
            (p(e), p(e + 1))
        };
        let mid = (a + b) / 2.;
        let mut w = Walker::new(&l, id, [mid.x, mid.y, EYE]);
        w.rules = Rules::Strict;
        // Step in from the wall a little so the walker is inside the cell, then face it.
        let inward = -(b - a).perp().normalize();
        let at = mid + inward * 0.5 * U;
        w.place(&l, id, [at.x, at.y, EYE]);
        let toward = mid - at;
        let input = Input { use_key: true, yaw: Some(toward.y.atan2(toward.x)), ..Default::default() };
        w.tick_input(&mut l, &input);
        for _ in 0..120 {
            w.tick(&mut l, V::ZERO, false, false);
        }
        assert!(l.cells[id as usize].floor_h > 0, "the switch started the lift");
        // Trigger: entering another cell with a platform_on trigger starts it too.
        let mut l = hangar();
        let id = manual_lift(&mut l);
        let from = (0..l.cells.len() as CellId).find(|&c| c != id && l.cells[c as usize].edges.iter().any(|e| e.neighbor == Some(id))).unwrap();
        l.cells[from as usize].trigger = Some(sl_map::Trigger { effect: TriggerEffect::PlatformOn, target: id });
        let at = cell_centroid(&l, &l.cells[from as usize]);
        let mut w = Walker::new(&l, id, [at.x, at.y, EYE]);
        w.rules = Rules::Strict;
        // Moving into the trigger cell (here by placement) fires it once.
        w.place(&l, from, [at.x, at.y, l.cells[from as usize].floor_h as f64 + EYE]);
        for _ in 0..120 {
            w.tick(&mut l, V::ZERO, false, false);
        }
        assert!(l.cells[id as usize].floor_h > 0, "the trigger started the lift");
    }

    #[test]
    fn jump_needs_a_fresh_press() {
        let mut l = hangar();
        let id = l.spawns[0].cell;
        let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
        let held = Input { jump: true, ..Default::default() };
        let mut jumps = 0;
        let mut was = true;
        for _ in 0..360 {
            w.tick_input(&mut l, &held);
            let g = w.grounded();
            jumps += (was && !g) as usize;
            was = g;
        }
        assert_eq!(jumps, 1, "holding the key jumps once");
    }

    #[test]
    fn teleporting_into_a_shut_door_opens_it_around_the_player() {
        let mut l = hangar();
        let id = l.spawns[0].cell;
        let dest = 54;
        // Make the destination a door at rest shut: ceiling down on the floor.
        l.cells[dest as usize].ceil_h = l.cells[dest as usize].floor_h + 100;
        l.cells[dest as usize].platform = Some(sl_map::Platform {
            floor_to: None,
            ceil_to: Some(l.cells[dest as usize].floor_h + 2048),
            speed: 2048,
            is_door: true,
            auto: false,
            start_active: false,
            channel: 0,
            chain: false,
            once: false,
            drives_light: false,
        });
        l.cells[id as usize].teleport = Some(dest);
        let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
        for _ in 0..240 {
            w.tick(&mut l, V::ZERO, false, false);
        }
        assert_eq!(w.cell, dest);
        let d = &l.cells[dest as usize];
        assert!((d.ceil_h - d.floor_h) as f64 >= HEIGHT, "the door opened: {}", d.ceil_h - d.floor_h);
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
