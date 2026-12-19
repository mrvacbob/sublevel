//! Sublevel viewer: fly through a level, or render one frame to PNG.
//!
//! cargo run -p sl-app -- <level.json> [--screenshot out.png] [--pos x,y,h --cell n --yaw r --pitch r]
//!                                     [--size WxH] [--portal | --depth N | --all] [--bench N]
//!
//! `--bench N` (with `--screenshot`) renders N extra frames, waiting for the GPU each time, and
//! prints the average frame time.
//!
//! Positions on the command line and in the title bar are map units (h absolute, not above floor).
//! Visibility defaults to sl-vis portal traversal with per-cell clip regions; `--depth N` is the
//! old breadth-first walk and `--all` draws every cell (both for debugging only: they are wrong
//! wherever cells overlap).

mod gpu;
mod nav;
mod screenshot;
mod window;

use sl_map::{CellId, Level, Severity, UNITS};
use sl_render::DrawCell;

/// Eye height above the floor at spawn, map units.
pub const EYE: f64 = UNITS as f64 * 0.6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VisMode {
    Portal,
    Bfs(u32),
    All,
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

/// What to draw this frame for a `w`x`h` target.
pub fn draw_list(level: &Level, mode: VisMode, pose: &Pose, (w, h): (u32, u32)) -> Vec<DrawCell> {
    match mode {
        VisMode::Portal => {
            let cam = pose.camera();
            let aspect = w.max(1) as f32 / h.max(1) as f32;
            let u = UNITS as f32;
            let vis_cam = sl_vis::Camera {
                pos: [pose.pos[0] as f32 / u, pose.pos[1] as f32 / u, pose.pos[2] as f32 / u],
                cell: pose.cell,
                yaw: pose.yaw,
                // sl-vis pitch is positive looking down.
                pitch: -pose.pitch,
                horizontal_fov: 2.0 * ((cam.fov_y * 0.5).tan() * aspect).atan(),
            };
            sl_vis::visible(level, vis_cam, w, h)
                .into_iter()
                .map(|v| DrawCell { cell: v.cell, clip: v.clip.iter().map(|p| [p.x as f32, p.y as f32]).collect() })
                .collect()
        }
        VisMode::Bfs(d) => nav::bfs_cells(level, pose.cell, d).into_iter().map(DrawCell::unclipped).collect(),
        VisMode::All => (0..level.cells.len() as CellId).map(DrawCell::unclipped).collect(),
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
    bench: u32,
}

fn usage() -> ! {
    eprintln!(
        "usage: sl-app <level.json> [--screenshot out.png] [--pos x,y,h] [--cell n] [--yaw r] [--pitch r]\n\
         \x20             [--size WxH] [--portal | --depth N | --all] [--bench N]"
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
        vis: VisMode::Portal,
        bench: 0,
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
            "--portal" => a.vis = VisMode::Portal,
            "--bench" => a.bench = num(it.next()),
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
/// Expects a level that passed `validate` without errors.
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
        if c as usize >= level.cells.len() {
            eprintln!("cell {c} out of range");
            std::process::exit(1);
        }
        pose.cell = c;
        let [x, y] = nav::cell_centroid(level, c);
        pose.pos = [x, y, level.cells[c as usize].floor_h as f64 + EYE];
    }
    if a.pos.is_none() {
        let [x, y] = nav::nudge_inside(level, pose.cell, [pose.pos[0], pose.pos[1]]);
        pose.pos = [x, y, nav::clamp_height(level, pose.cell, pose.pos[2])];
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
    let issues = level.validate();
    for i in issues.iter().take(10) {
        eprintln!("{}: {i}", args.level_path);
    }
    if issues.iter().any(|i| i.severity == Severity::Error) {
        eprintln!("{}: refusing to load a level with validation errors", args.level_path);
        std::process::exit(1);
    }
    let pose = start_pose(&level, &args);
    if (pose.cell as usize) >= level.cells.len() {
        eprintln!("cell {} out of range", pose.cell);
        std::process::exit(1);
    }

    let result = match &args.screenshot {
        Some(out) => screenshot::run(&level, pose, args.vis, args.size, out, args.bench),
        None => window::run(level, pose, args.vis, args.size),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Standing anywhere in one of two rooms that share the same volume, looking any way, portal
    /// visibility never yields a cell of the other room.
    #[test]
    fn overlapping_rooms_never_see_each_other() {
        let overlap = Level::from_json(include_str!("../../../levels/overlap.json")).unwrap();
        let rooms = Level::from_json(include_str!("../testdata/rooms.json")).unwrap();
        let cases: [(&Level, &[CellId], &[CellId]); 2] = [(&overlap, &[12, 13, 14], &[15, 16, 17]), (&rooms, &[3], &[5])];
        for (level, a, b) in cases {
            for (from, other) in [(a, b), (b, a)] {
                for &cell in from {
                    let c = &level.cells[cell as usize];
                    let [cx, cy] = nav::cell_centroid(level, cell);
                    let h = (c.floor_h + c.ceil_h) as f64 * 0.5;
                    for &v in &c.verts {
                        let [vx, vy] = level.vertices[v as usize].map(|x| x as f64);
                        // Points between the centroid and each corner.
                        for t in [0.0, 0.5, 0.9] {
                            let pos = [cx + (vx - cx) * t, cy + (vy - cy) * t, h];
                            for k in 0..16 {
                                let pose = Pose { cell, pos, yaw: k as f32 * std::f32::consts::TAU / 16.0, pitch: 0.0 };
                                let seen = draw_list(level, VisMode::Portal, &pose, (320, 180));
                                assert!(
                                    seen.iter().all(|d| !other.contains(&d.cell)),
                                    "{}: from cell {cell} at {pos:?} yaw step {k}, saw {:?}",
                                    level.name,
                                    seen.iter().map(|d| d.cell).collect::<Vec<_>>()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
