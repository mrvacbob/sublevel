//! Map mode: keys, flags, exploration tracking and the hooks into the window and screenshot
//! paths. Drawing is `sl_render::automap`.
//!
//! Window: Z cycles off / overlay / full screen, I switches the current one between
//! heading-up and north-up (overlay starts heading-up, full screen north-up), - and = zoom,
//! 0 reveals everything (debugging). Movement keeps working with the map open.
//!
//! Screenshots: `--map off|on|full` (overlay / full screen; `full` also reveals everything),
//! `--map-reveal on|off`, `--map-up heading|north`, `--map-zoom f`. The environment variable
//! `SL_MAP_WALK=n` explores n cells out from the camera's cell first (a walk over the cell
//! graph, not the physics walker) and shows only that.

use std::sync::Mutex;

use sl_map::{CellId, Level};
use sl_render::DrawCell;
use sl_render::automap::{Automap, MapView as Frame};
use sl_sim::explore::{Exploration, ways_on};
use winit::keyboard::KeyCode;

use crate::{Pose, VisMode, draw_list, nav};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Overlay,
    Full,
}

#[derive(Debug, Clone, Copy)]
struct Options {
    mode: Mode,
    reveal: Option<bool>,
    heading_up: Option<bool>,
    zoom: f32,
}

const DEFAULTS: Options = Options { mode: Mode::Off, reveal: None, heading_up: None, zoom: 1.0 };

/// Set while parsing the command line, read when a [`MapState`] is made.
static OPTIONS: Mutex<Options> = Mutex::new(DEFAULTS);

/// Parse one `--map*` flag. `false`: not understood.
pub fn flag(name: &str, value: Option<String>) -> bool {
    let Ok(mut o) = OPTIONS.lock() else { return false };
    let value = value.as_deref().unwrap_or("");
    match (name, value) {
        ("--map", "off") => o.mode = Mode::Off,
        ("--map", "on") => o.mode = Mode::Overlay,
        ("--map", "full") => o.mode = Mode::Full,
        ("--map-reveal", "on" | "off") => o.reveal = Some(value == "on"),
        ("--map-up", "heading" | "north") => o.heading_up = Some(value == "heading"),
        ("--map-zoom", _) => match value.parse::<f32>() {
            Ok(z) if z.is_finite() && z > 0.0 => o.zoom = z,
            _ => return false,
        },
        _ => return false,
    }
    true
}

pub struct MapState {
    pub explored: Exploration,
    drawer: Option<Automap>,
    mode: Mode,
    /// Per presentation: overlay, full.
    heading_up: [bool; 2],
    zoom: [f32; 2],
    reveal: bool,
    revealed: Vec<u8>,
}

impl MapState {
    pub fn new(level: &Level) -> MapState {
        let o = OPTIONS.lock().map_or(DEFAULTS, |o| *o);
        MapState {
            explored: Exploration::new(level.cells.len()),
            drawer: None,
            mode: o.mode,
            heading_up: [o.heading_up.unwrap_or(true), o.heading_up.unwrap_or(false)],
            zoom: [o.zoom; 2],
            reveal: o.reveal.unwrap_or(o.mode == Mode::Full),
            revealed: vec![1; level.cells.len()],
        }
    }

    /// For a single rendered view: what is visible from it is seen, plus `SL_MAP_WALK`.
    pub fn headless(level: &Level, pose: &Pose, size: (u32, u32)) -> MapState {
        let mut m = MapState::new(level);
        if m.mode == Mode::Off {
            return m;
        }
        if let Some(n) = std::env::var("SL_MAP_WALK").ok().and_then(|v| v.parse::<usize>().ok()) {
            m.reveal = false;
            walk(&mut m.explored, level, pose, size, n);
        }
        m.mark(pose, &draw_list(level, VisMode::Portal, pose, size));
        m
    }

    fn mark(&mut self, pose: &Pose, visible: &[DrawCell]) {
        for d in visible {
            self.explored.see(d.cell);
        }
        self.explored.visit(pose.cell);
    }

    /// Record what the player sees while walking (with correct visibility), map open or not.
    pub fn observe(&mut self, walking: bool, vis: VisMode, pose: &Pose, visible: &[DrawCell]) {
        if walking && vis == VisMode::Portal {
            self.mark(pose, visible);
        }
    }

    pub fn key(&mut self, code: KeyCode) {
        let i = (self.mode == Mode::Full) as usize;
        match code {
            KeyCode::KeyZ => {
                self.mode = match self.mode {
                    Mode::Off => Mode::Overlay,
                    Mode::Overlay => Mode::Full,
                    Mode::Full => Mode::Off,
                }
            }
            _ if self.mode == Mode::Off => {}
            KeyCode::KeyI => self.heading_up[i] = !self.heading_up[i],
            KeyCode::Minus => self.zoom[i] = (self.zoom[i] / 1.3).max(0.2),
            KeyCode::Equal => self.zoom[i] = (self.zoom[i] * 1.3).min(12.0),
            KeyCode::Digit0 => self.reveal = !self.reveal,
            _ => {}
        }
    }

    /// Draw over the finished frame in `output`; does nothing when the map is off.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        size: (u32, u32),
        format: wgpu::TextureFormat,
        level: &Level,
        pose: &Pose,
    ) {
        if self.mode == Mode::Off {
            return;
        }
        let full = self.mode == Mode::Full;
        // Revealing is a view of everything; it does not count as exploring.
        let (known, version) = if self.reveal {
            (&self.revealed[..], u64::MAX)
        } else {
            (self.explored.flags(), self.explored.version())
        };
        let view = Frame {
            known,
            version,
            cell: pose.cell,
            pos: [pose.pos[0], pose.pos[1]],
            yaw: pose.yaw,
            full,
            heading_up: self.heading_up[full as usize],
            zoom: self.zoom[full as usize],
        };
        self.drawer.get_or_insert_with(|| Automap::new(device, level, format)).draw(queue, encoder, output, size, level, &view);
    }
}

/// Depth-first over passable portals from the camera's cell, looking around in each, until `n`
/// cells have been stood in.
fn walk(explored: &mut Exploration, level: &Level, pose: &Pose, size: (u32, u32), n: usize) {
    let mut stack: Vec<CellId> = vec![pose.cell];
    let mut done = vec![false; level.cells.len()];
    let mut count = 0;
    while let Some(cell) = stack.pop() {
        if count >= n {
            break;
        }
        if done.get(cell as usize) != Some(&false) {
            continue;
        }
        done[cell as usize] = true;
        count += 1;
        explored.visit(cell);
        let c = &level.cells[cell as usize];
        let [x, y] = nav::cell_centroid(level, cell);
        let h = (c.floor_h as f64 + crate::EYE).min(c.ceil_h as f64);
        for k in 0..6 {
            let yaw = k as f32 * std::f32::consts::TAU / 6.0;
            for d in draw_list(level, VisMode::Portal, &Pose { cell, pos: [x, y, h], yaw, pitch: 0.0 }, size) {
                explored.see(d.cell);
            }
        }
        stack.extend(ways_on(level, cell));
    }
}
