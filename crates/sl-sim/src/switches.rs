//! Wall panels, trigger cells and the lights they operate.
use glam::DVec2 as V;
use sl_map::{CellId, Level, Switch, SwitchKind, TriggerEffect};

use crate::geom::{heading, nearest};
use crate::platforms::HOLD_SWITCH;
use crate::{R, Rules, U, Walker};

/// How far from a wall panel "use" works.
pub const USE_REACH: f64 = 1.1 * U;
/// How close touching a panel counts (plus the radius).
const TOUCH: f64 = 0.12 * U;
/// Half-angle of the cone in front of the player within which a panel can be used.
const FACING_COS: f64 = 0.5;

/// A wall panel: the cell and edge it is on, with the edge's end points.
pub(crate) struct Site {
    cell: CellId,
    a: V,
    b: V,
    switch: Switch,
    touching: bool,
}

/// All wall panels, and their indices by cell.
pub(crate) fn sites(l: &Level) -> (Vec<Site>, Vec<Vec<usize>>) {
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
    (sites, sites_in)
}

impl Walker {
    /// Put light `id` into the on or off state. Returns whether it changed.
    pub(crate) fn set_light(&mut self, l: &mut Level, id: usize, on: bool) -> bool {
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
                if let Some(i) = self.motor(switch.target) {
                    self.toggle(l, i);
                }
                false
            }
            SwitchKind::Light => {
                let on = !self.light_is_on(switch.target as usize);
                self.set_light(l, switch.target as usize, on)
            }
            SwitchKind::Channel => {
                let channel = switch.target;
                // Channel 0 means "none"; never let a bad switch flip every untagged platform.
                if channel == 0 {
                    return false;
                }
                self.toggle_channel(l, channel);
                let mut changed = false;
                for id in 0..l.lights.len() {
                    if l.lights[id].channel == channel {
                        let want = !self.light_is_on(id);
                        changed |= self.set_light(l, id, want);
                    }
                }
                changed
            }
            SwitchKind::Terminal | SwitchKind::Recharger | SwitchKind::Other => false,
        }
    }

    /// Fire the trigger of `cell`, if it has one. Returns whether lights changed.
    pub(crate) fn fire_trigger(&mut self, l: &mut Level, cell: CellId) -> bool {
        let Some(t) = l.cells[cell as usize].trigger else { return false };
        match t.effect {
            TriggerEffect::PlatformOn => {
                if let Some(i) = self.motor(t.target) {
                    self.start(l, i, HOLD_SWITCH);
                }
                false
            }
            TriggerEffect::PlatformOff => {
                if self.rules == Rules::Strict
                    && let Some(i) = self.motor(t.target)
                {
                    self.stop(i);
                }
                false
            }
            TriggerEffect::LightOn => self.set_light(l, t.target as usize, true),
            TriggerEffect::LightOff => self.set_light(l, t.target as usize, false),
        }
    }

    /// Press the panel in front of the player, if any, looking on this cell and its portal
    /// neighbours. Returns whether the level changed, as `press` does.
    pub(crate) fn use_panel(&mut self, l: &mut Level, yaw: Option<f64>) -> bool {
        let facing = yaw.map(heading);
        let neighbours = l.cells[self.cell as usize].edges.iter().filter_map(|e| e.neighbor);
        // The panel nearest the crosshair wins (nearest by distance when the view is unknown).
        let best = std::iter::once(self.cell)
            .chain(neighbours)
            .flat_map(|c| &self.sites_in[c as usize])
            .filter_map(|&i| {
                let st = &self.sites[i];
                let q = nearest(self.xy, st.a, st.b);
                let d = q.distance(self.xy);
                let dot = facing.map_or(1., |f| if d < 0.05 * U { 1. } else { (q - self.xy).normalize_or_zero().dot(f) });
                (d <= USE_REACH && dot >= FACING_COS).then_some((if facing.is_some() { -dot } else { d }, i))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let Some((_, i)) = best else { return false };
        self.press(l, self.sites[i].switch)
    }

    /// Walking up to a panel presses it, once per approach. Only panels in the current cell can
    /// be touched, so only those and the ones touched last tick are looked at.
    pub(crate) fn touch_panels(&mut self, l: &mut Level) -> bool {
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
            let switch = st.switch;
            self.sites[i].touching = touching;
            if touching {
                self.touched_sites.push(i);
            }
            if rising {
                changed |= self.press(l, switch);
            }
        }
        changed
    }
}
