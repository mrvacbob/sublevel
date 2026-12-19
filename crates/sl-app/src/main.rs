//! Sublevel viewer: fly through a level, or render one frame to PNG.
//!
//! cargo run -p sl-app -- <level.json> [--screenshot out.png] [--pos x,y,h --cell n --yaw r --pitch r]
//!                                     [--size WxH] [--depth N | --all]
//!
//! Positions on the command line and in the title bar are map units (h absolute, not above floor).

mod gpu;
mod nav;
mod screenshot;
mod window;

use sl_map::{CellId, Level, UNITS};

/// Eye height above the floor at spawn, map units.
pub const EYE: f64 = UNITS as f64 * 0.6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VisMode {
    All,
    Bfs(u32),
}

/// Camera state in map terms; the renderer camera is derived from it.
#[derive(Debug, Clone, Copy)]
pub struct Pose {
    pub cell: CellId,
    pub pos: [f64; 3],
    pub yaw: f32,
    pub pitch: f32,
}

impl Pose {
    pub fn camera(&self) -> sl_render::Camera {
        sl_render::Camera::from_map(self.pos[0], self.pos[1], self.pos[2], self.yaw, self.pitch)
    }

    /// Arguments that reproduce this view with `--screenshot`.
    pub fn args(&self) -> String {
        format!(
            "--pos {:.0},{:.0},{:.0} --cell {} --yaw {:.3} --pitch {:.3}",
            self.pos[0], self.pos[1], self.pos[2], self.cell, self.yaw, self.pitch
        )
    }
}

pub fn visible_cells(level: &Level, mode: VisMode, cell: CellId) -> Vec<CellId> {
    match mode {
        VisMode::All => (0..level.cells.len() as CellId).collect(),
        VisMode::Bfs(d) => nav::bfs_cells(level, cell, d),
    }
}

struct Args {
    level_path: String,
    screenshot: Option<String>,
    pos: Option<[f64; 3]>,
    yaw: Option<f32>,
    pitch: Option<f32>,
    cell: Option<CellId>,
    size: (u32, u32),
    vis: VisMode,
}

fn usage() -> ! {
    eprintln!(
        "usage: sl-app <level.json> [--screenshot out.png] [--pos x,y,h] [--cell n] [--yaw r] [--pitch r]\n\
         \x20             [--size WxH] [--depth N | --all]"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        level_path: String::new(),
        screenshot: None,
        pos: None,
        yaw: None,
        pitch: None,
        cell: None,
        size: (1280, 720),
        vis: VisMode::Bfs(8),
    };
    fn num<T: std::str::FromStr>(s: Option<String>) -> T {
        s.and_then(|s| s.parse().ok()).unwrap_or_else(|| usage())
    }
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--screenshot" => a.screenshot = Some(it.next().unwrap_or_else(|| usage())),
            "--pos" => {
                let s = it.next().unwrap_or_else(|| usage());
                let v: Vec<f64> = s.split(',').map(|x| x.trim().parse().unwrap_or_else(|_| usage())).collect();
                if v.len() != 3 {
                    usage();
                }
                a.pos = Some([v[0], v[1], v[2]]);
            }
            "--yaw" => a.yaw = Some(num(it.next())),
            "--pitch" => a.pitch = Some(num(it.next())),
            "--cell" => a.cell = Some(num(it.next())),
            "--depth" => a.vis = VisMode::Bfs(num(it.next())),
            "--all" => a.vis = VisMode::All,
            "--size" => {
                let s = it.next().unwrap_or_else(|| usage());
                let (w, h) = s.split_once('x').unwrap_or_else(|| usage());
                a.size = (num(Some(w.into())), num(Some(h.into())));
            }
            "-h" | "--help" => usage(),
            s if s.starts_with('-') => usage(),
            s if a.level_path.is_empty() => a.level_path = s.to_string(),
            _ => usage(),
        }
    }
    if a.level_path.is_empty() {
        usage();
    }
    a
}

/// Starting pose: explicit `--pos/--cell`, else first spawn, else the centroid of cell 0.
fn start_pose(level: &Level, a: &Args) -> Pose {
    let mut pose = if let Some(sp) = level.spawns.first() {
        let cell = &level.cells[sp.cell as usize];
        let h = cell.floor_h as f64 + sp.pos[2] as f64 + EYE;
        Pose { cell: sp.cell, pos: [sp.pos[0] as f64, sp.pos[1] as f64, h], yaw: sp.yaw, pitch: 0.0 }
    } else {
        let [x, y] = nav::cell_centroid(level, 0);
        Pose { cell: 0, pos: [x, y, level.cells[0].floor_h as f64 + EYE], yaw: 0.0, pitch: 0.0 }
    };
    if let Some(p) = a.pos {
        pose.pos = p;
        pose.cell = match a.cell {
            Some(c) => c,
            None => {
                // Ambiguous with overlapping cells; pick the first that contains the point.
                let found = (0..level.cells.len() as CellId).find(|&c| nav::cell_contains(level, c, [p[0], p[1]]));
                eprintln!("warning: --pos without --cell; guessing cell {found:?}");
                found.unwrap_or(pose.cell)
            }
        };
    } else if let Some(c) = a.cell {
        pose.cell = c;
        let [x, y] = nav::cell_centroid(level, c);
        pose.pos = [x, y, level.cells[c as usize].floor_h as f64 + EYE];
    }
    if let Some(y) = a.yaw {
        pose.yaw = y;
    }
    if let Some(p) = a.pitch {
        pose.pitch = p;
    }
    pose
}

fn main() {
    let args = parse_args();
    let json = std::fs::read_to_string(&args.level_path).unwrap_or_else(|e| {
        eprintln!("cannot read {}: {e}", args.level_path);
        std::process::exit(1)
    });
    let level = Level::from_json(&json).unwrap_or_else(|e| {
        eprintln!("cannot parse {}: {e}", args.level_path);
        std::process::exit(1)
    });
    if level.cells.is_empty() {
        eprintln!("level has no cells");
        std::process::exit(1);
    }
    let pose = start_pose(&level, &args);
    if (pose.cell as usize) >= level.cells.len() {
        eprintln!("cell {} out of range", pose.cell);
        std::process::exit(1);
    }

    let result = match &args.screenshot {
        Some(out) => screenshot::run(&level, pose, args.vis, args.size, out),
        None => window::run(level, pose, args.vis, args.size),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
