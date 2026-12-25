//! Sublevel viewer: fly through a level, or render one frame to PNG.
//!
//! cargo run -p sl-app -- <level.json> [--screenshot out.png] [--pos x,y,h --cell n --yaw r --pitch r]
//!                                     [--size WxH] [--portal | --depth N | --all] [--bench N]
//!                                     [--bands 3..8|off] [--bloom off|smooth|bands] [--desat on|off]
//!                                     [--textures on|off] [--bright-bands on|off]
//!                                     [--shadow-style on|off] [--glow on|off] [--time s]
//!                                     [--materials on|off] [--texset file|orig|enh|remake]
//!                                     [--transparent on|off] [--lights authored|inferred|traced]
//!                                     [--quality low|medium|high]
//!                                     [--shadows on|off] [--ao on|off] [--props on|off]
//!                                     [--light-floor 0..1] [--fill on|off]
//!                                     [--ego on|off] [--sky-light on|off]
//!                                     [--accumulate N] [--sdr] [--frames N]
//!                                     [--capture-set dir] [--path forward,right,yaw,frames]
//!
//! Window controls: click captures the mouse, Esc releases it or quits. WASD move, Shift faster,
//! F walk/fly, R platform rules, E use. Walking: Space jumps; in liquid hold Space to swim up
//! and climb out, C or Q to dive, or swim forward looking steeply up or down. Flying: Space/E up,
//! C/Q down.
//!
//! Map mode: M cycles off / overlay / full screen, I swaps heading-up and north-up, - and = zoom,
//! 0 reveals everything. `--map` and friends do the same for screenshots; see `map.rs`.
//!
//! Look flags match the window's keys (B bands, N bloom, G desaturation, T textures, H bright
//! bands, K shadow style, L glow masks, Z materials, O transparent pass, X texture set, J light
//! model: authored, inferred, traced, U shadow rays, Y ambient occlusion, V props,
//! / camera fill, . ego light, comma sky light); P prints
//! the full argument list for the current view. `--time` sets the light-animation clock for
//! screenshots. `--sdr` forces SDR output in the window (HDR is used when the surface offers
//! extended-range output). `--frames N` closes the window after N frames.
//!
//! `--accumulate N` (screenshots and capture sets, inferred lights with ray queries): run N full
//! lightmap updates at still-image quality before rendering, so the frame is converged and
//! deterministic (default 64; 0 renders what the first frame has).
//!
//! `--lights traced` lights every pixel with traced rays only: the level's own lamps, screens, sun
//! and sky, and lamps invented for bright rooms without any. It needs ray queries (authored light
//! is shown otherwise). `--quality` sets its rays per pixel, `--accumulate N` is the number of
//! frames averaged at the pose. Bands and distance desaturation are off by default in this mode
//! only; B and G (or the flags) turn them on.
//!
//! `--light-floor f`: least light inferred lights leave on a surface, as a share of its authored
//! light (0 none: rooms no lamp reaches go black). `--fill on` (key /) adds a faint light at the
//! camera in inferred and traced modes, for finding the way in the dark.
//!
//! Traced mode only, both on by default: `--ego` (key .) is a faint cool light carried beside the
//! eye that reaches a few steps; `--sky-light` (key ,) lets every sky surface and the sun light the
//! level, by the panorama's brightness and colour, down to starlight for star fields.
//!
//! `--path forward,right,yaw,frames` (with `--screenshot out.png`): after the picture, fly on by
//! that many map units and radians, writing every frame as out.001.png, ... for judging motion.
//!
//! `--bench N` (with `--screenshot`) renders N extra frames, waiting for the GPU each time, and
//! prints the average frame time.
//!
//! Positions on the command line and in the title bar are map units (h absolute, not above floor).
//! Visibility defaults to sl-vis portal traversal with per-cell clip regions; `--depth N` is the
//! old breadth-first walk and `--all` draws every cell (both for debugging only: they are wrong
//! wherever cells overlap).

mod capture;
mod gpu;
mod map;
mod nav;
mod screenshot;
mod window;

use sl_map::{CellId, Level, Severity, UNITS};
use sl_render::{BloomMode, DrawCell, LevelTextures, LightMode, Look};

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

/// Look flags reproducing `look`, in the same syntax `parse_args` accepts.
pub fn look_args(look: &Look) -> String {
    let onoff = |b: bool| if b { "on" } else { "off" };
    let bands = if look.bands_now() == 0 { "off".to_string() } else { look.bands_now().to_string() };
    format!(
        "--bands {bands} --bloom {} --desat {} --textures {} --bright-bands {} --shadow-style {} --glow {} --materials {} --transparent {} --lights {} --shadows {} --ao {} --light-floor {} --fill {} --ego {} --sky-light {} --quality {} --props {} --time {:.2}",
        look.bloom.name(),
        onoff(look.recede_now()),
        onoff(look.textures),
        onoff(look.bright_bands),
        onoff(look.shadow_style),
        onoff(look.glow),
        onoff(look.materials),
        onoff(look.transparent),
        look.lights.name(),
        onoff(look.shadows),
        onoff(look.ao),
        look.light_floor,
        onoff(look.fill),
        onoff(look.ego),
        onoff(look.sky_light),
        look.pt_quality.name(),
        onoff(look.props),
        look.time
    )
}

/// Which texture files to load. Imported levels may come with several sets side by side
/// (`textures/` original exports, `textures_enh/` from `sl-import --enhance`, `textures_remake/`
/// from `--remake`); a set swaps the directory of every texture, glow and normal path that
/// lives in a `textures*` directory, falling back per file to the path in the JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TexSet {
    /// Exactly the paths in the level file.
    File,
    Original,
    Enhanced,
    Remake,
}

impl TexSet {
    pub fn name(self) -> &'static str {
        match self {
            TexSet::File => "file",
            TexSet::Original => "orig",
            TexSet::Enhanced => "enh",
            TexSet::Remake => "remake",
        }
    }

    pub fn parse(s: &str) -> Option<TexSet> {
        [TexSet::File, TexSet::Original, TexSet::Enhanced, TexSet::Remake].into_iter().find(|t| t.name() == s)
    }

    /// X key order: original, enhanced, remake, original...
    pub fn next(self) -> TexSet {
        match self {
            TexSet::Original => TexSet::Enhanced,
            TexSet::Enhanced => TexSet::Remake,
            TexSet::File | TexSet::Remake => TexSet::Original,
        }
    }

    fn dir(self) -> Option<&'static str> {
        match self {
            TexSet::File => None,
            TexSet::Original => Some("textures"),
            TexSet::Enhanced => Some("textures_enh"),
            TexSet::Remake => Some("textures_remake"),
        }
    }

    /// Candidate paths for a material path, in order.
    pub fn candidates(self, path: &str) -> Vec<String> {
        let mut out = Vec::new();
        if let (Some(dir), Some((d, file))) = (self.dir(), path.rsplit_once('/')) {
            if d.starts_with("textures") && !d.contains('/') {
                out.push(format!("{dir}/{file}"));
            }
        }
        out.push(path.to_string());
        out
    }
}

/// Next band setting for the B key: 3, 4, ... 8, off, 3.
pub fn next_bands(b: u32) -> u32 {
    match b {
        0 => 3,
        8.. => 0,
        n => (n + 1).max(3),
    }
}

/// Load the level's textures relative to its file, reporting what was missing.
pub fn load_textures(level: &Level, level_path: &str, set: TexSet) -> LevelTextures {
    let base = std::path::Path::new(level_path).parent().unwrap_or(std::path::Path::new("."));
    let t = LevelTextures::load_mapped(level, base, &|p| set.candidates(p));
    let named = level.materials.iter().filter(|m| m.texture.is_some()).count();
    if named > 0 {
        eprintln!(
            "textures ({}): {} loaded for {named} textured materials, {} normal maps, {} missing",
            set.name(),
            t.images.len(),
            t.normal.iter().filter(|n| n.is_some()).count(),
            t.missing.len()
        );
        for (p, e) in t.missing.iter().take(5) {
            eprintln!("  missing {p}: {e}");
        }
    }
    t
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
        // Camera cell first: the renderer takes the first draw as the camera's cell (underwater).
        VisMode::All => std::iter::once(pose.cell)
            .filter(|&c| (c as usize) < level.cells.len())
            .chain((0..level.cells.len() as CellId).filter(|&c| c != pose.cell))
            .map(DrawCell::unclipped)
            .collect(),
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
    look: Look,
    sdr: bool,
    frames: u64,
    texset: TexSet,
    capture_set: Option<String>,
    accumulate: u32,
    path: Option<screenshot::PathMove>,
}

fn usage() -> ! {
    eprintln!(
        "usage: sl-app <level.json> [--screenshot out.png] [--pos x,y,h] [--cell n] [--yaw r] [--pitch r]\n\
         \x20             [--size WxH] [--portal | --depth N | --all] [--bench N]\n\
         \x20             [--bands 3..8|off] [--bloom off|smooth|bands] [--desat on|off] [--textures on|off]\n\
         \x20             [--bright-bands on|off] [--shadow-style on|off] [--glow on|off] [--materials on|off]\n\
         \x20             [--transparent on|off] [--texset file|orig|enh|remake] [--time s] [--sdr] [--frames N]\n\
         \x20             [--lights authored|inferred|traced] [--quality low|medium|high] [--shadows on|off] [--ao on|off] [--accumulate N]\n\
         \x20             [--props on|off] [--capture-set dir] [--path forward,right,yaw,frames]\n\
         \x20             [--light-floor 0..1] [--fill on|off] [--ego on|off] [--sky-light on|off]\n\
         \x20             [--map off|on|full] [--map-reveal on|off] [--map-up heading|north] [--map-zoom f]"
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
        look: Look::default(),
        sdr: false,
        frames: 0,
        texset: TexSet::File,
        capture_set: None,
        accumulate: 64,
        path: None,
    };
    fn num<T: std::str::FromStr>(s: Option<String>) -> T {
        s.and_then(|s| s.parse().ok()).unwrap_or_else(|| usage())
    }
    fn onoff(s: Option<String>) -> bool {
        match s.as_deref() {
            Some("on") => true,
            Some("off") => false,
            _ => usage(),
        }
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
            "--bands" => {
                a.look.bands = match it.next().as_deref() {
                    Some("off") => 0,
                    Some(n) => n.parse().ok().filter(|n| (3..=8).contains(n)).unwrap_or_else(|| usage()),
                    None => usage(),
                };
                a.look.bands_traced = a.look.bands;
            }
            "--bloom" => a.look.bloom = it.next().as_deref().and_then(BloomMode::parse).unwrap_or_else(|| usage()),
            "--desat" => {
                a.look.recede = onoff(it.next());
                a.look.recede_traced = a.look.recede;
            }
            "--textures" => a.look.textures = onoff(it.next()),
            "--bright-bands" => a.look.bright_bands = onoff(it.next()),
            "--shadow-style" => a.look.shadow_style = onoff(it.next()),
            "--glow" => a.look.glow = onoff(it.next()),
            "--materials" => a.look.materials = onoff(it.next()),
            "--transparent" => a.look.transparent = onoff(it.next()),
            "--lights" => a.look.lights = it.next().as_deref().and_then(LightMode::parse).unwrap_or_else(|| usage()),
            "--quality" => a.look.pt_quality = it.next().as_deref().and_then(sl_render::PtQuality::parse).unwrap_or_else(|| usage()),
            "--path" => {
                let s = it.next().unwrap_or_else(|| usage());
                let v: Vec<f64> = s.split(',').map(|x| x.trim().parse().unwrap_or_else(|_| usage())).collect();
                let &[forward, right, yaw, frames] = &v[..] else { usage() };
                a.path = Some(screenshot::PathMove { forward, right, yaw: yaw as f32, frames: frames.clamp(0.0, 10_000.0) as u32 });
            }
            "--shadows" => a.look.shadows = onoff(it.next()),
            "--light-floor" => a.look.light_floor = num::<f32>(it.next()).clamp(0.0, 1.0),
            "--fill" => a.look.fill = onoff(it.next()),
            "--ego" => a.look.ego = onoff(it.next()),
            "--sky-light" => a.look.sky_light = onoff(it.next()),
            "--ao" => a.look.ao = onoff(it.next()),
            "--props" => a.look.props = onoff(it.next()),
            "--texset" => a.texset = it.next().as_deref().and_then(TexSet::parse).unwrap_or_else(|| usage()),
            s if s.starts_with("--map") => {
                if !map::flag(s, it.next()) {
                    usage()
                }
            }
            "--capture-set" => a.capture_set = Some(it.next().unwrap_or_else(|| usage())),
            "--accumulate" => a.accumulate = num(it.next()),
            "--time" => a.look.time = num(it.next()),
            "--sdr" => a.sdr = true,
            "--frames" => a.frames = num(it.next()),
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

    let textures = load_textures(&level, &args.level_path, args.texset);
    let result = if let Some(dir) = &args.capture_set {
        capture::run_headless(&level, &args.level_path, &textures, args.look, pose, args.vis, args.size, std::path::Path::new(dir), args.accumulate)
    } else {
        match &args.screenshot {
            Some(out) => screenshot::run(&level, &textures, args.look, pose, args.vis, args.size, out, args.bench, args.accumulate, args.path),
            None => window::run(
                level,
                textures,
                window::Options {
                    look: args.look,
                    sdr: args.sdr,
                    frames: args.frames,
                    texset: args.texset,
                    level_path: args.level_path.clone(),
                },
                pose,
                args.vis,
                args.size,
            ),
        }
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
