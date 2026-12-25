use sl_import::tex::{contact_sheet, glow_sheet, Rendered};
use sl_import::{check, import_level, list_levels, svg, Options, Report, ShapesFile, TextureSource, WadFile};
use sl_import::material::Usage;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!(
        "usage: sl-import <map file> --list\n\
         \x20      sl-import <map file> --level N [--out file.json] [--svg file.svg] [--closed-doors] [--shapes file]\n\
         \x20      sl-import <map file> --all [--out dir] [--closed-doors] [--shapes file] [--contact-sheet file.png]\n\
         \x20      (texture options: --legacy-mirrored-walls, --glow-sheet file.png,\n\
         \x20       --enhance [--enhance-sprites on|off])"
    );
    ExitCode::from(2)
}

fn slug(s: &str) -> String {
    let t: String = s.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    t.trim_matches('_').to_string()
}

fn summarize(index: usize, level: &sl_map::Level, rep: &Report) -> bool {
    let c = check::check(level);
    println!(
        "level {index} '{}': {} cells, {} vertices, {} materials, {} lights, {} media; {} portal edges, {} wall edges, {} platforms ({} doors)",
        level.name, c.cells, level.vertices.len(), level.materials.len(), level.lights.len(), level.media.len(),
        c.portal_edges, c.wall_edges, c.platforms, c.doors
    );
    println!(
        "  floor heights {}..{}, ceiling heights {}..{} (map units); spawn inside its cell: {}",
        c.floor_range.0, c.floor_range.1, c.ceil_range.0, c.ceil_range.1,
        c.spawn_inside.map_or("n/a".to_string(), |b| b.to_string())
    );
    if !level.fixtures.is_empty() || !level.props.is_empty() {
        let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
        for f in &level.fixtures {
            *kinds.entry(f.kind.as_str()).or_default() += 1;
        }
        println!("  {} fixtures {:?}, {} props", level.fixtures.len(), kinds, level.props.len());
    } else if rep.catalog.is_some() {
        println!("  0 fixtures, 0 props");
    }
    if !rep.textures.is_empty() {
        println!("  {} textures exported", rep.textures.len());
    }
    for (i, why) in rep.skipped.iter().take(10) {
        println!("  SKIPPED polygon {i}: {why}");
    }
    if rep.skipped.len() > 10 {
        println!("  ... and {} more skipped polygons", rep.skipped.len() - 10);
    }
    for (k, v) in &rep.counts {
        println!("  note: {k}: {v}");
    }
    for n in &rep.notes {
        println!("  note: {n}");
    }
    for p in &c.problems {
        println!("  PROBLEM: {p}");
    }
    c.problems.is_empty() && rep.skipped.is_empty()
}

fn wad_is_empty(file: &WadFile, index: usize) -> bool {
    sl_import::raw::summary(file, index).is_ok_and(|(_, polys)| polys == 0)
}

fn write_file(path: &Path, text: &str) -> Result<(), String> {
    write_bytes(path, text.as_bytes())
}

fn write_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Textures written so far in this run, so each file is written once per output directory.
#[derive(Default)]
struct Written {
    paths: HashSet<PathBuf>,
    scenery: BTreeMap<i16, (usize, usize)>,
    catalog: Option<Rc<sl_import::scenery::Catalog>>,
    fixtures: BTreeMap<String, usize>,
    props: usize,
    sprites: Vec<Rc<sl_import::scenery::SpriteImage>>,
    all: Vec<Rc<Rendered>>,
    usage: HashMap<String, Usage>,
}

impl Written {
    fn write_scenery(&mut self, dir: &Path, level: &sl_map::Level, rep: &Report) -> Result<(), String> {
        for s in &rep.sprites {
            if self.paths.insert(dir.join(&s.path)) {
                write_bytes(&dir.join(&s.path), &s.png)?;
                self.sprites.push(s.clone());
            }
        }
        for (t, (n, h)) in &rep.scenery_used {
            let e = self.scenery.entry(*t).or_default();
            e.0 += n;
            e.1 += h;
        }
        for f in &level.fixtures {
            *self.fixtures.entry(f.kind.clone()).or_default() += 1;
        }
        self.props += level.props.len();
        if self.catalog.is_none() {
            self.catalog = rep.catalog.clone();
        }
        Ok(())
    }

    /// Scenario-wide scenery table and contact sheet.
    fn finish_scenery(&self, dir: &Path) -> Result<(), String> {
        let Some(cat) = &self.catalog else { return Ok(()) };
        println!("scenery types ({} fixtures, {} props placed; kinds {:?}):", self.fixtures.values().sum::<usize>(), self.props, self.fixtures);
        for l in sl_import::scenery::table_lines(cat, &self.scenery) {
            println!("{l}");
        }
        let path = dir.join("_scenery.png");
        write_bytes(&path, &sl_import::scenery::scenery_sheet(cat, &self.scenery, false))?;
        println!("wrote scenery sheet to {}", path.display());
        Ok(())
    }

    fn write(&mut self, dir: &Path, rep: &Report) -> Result<(), String> {
        for (k, u) in &rep.usage {
            self.usage.entry(k.clone()).or_default().add(u);
        }
        for t in &rep.textures {
            if self.paths.insert(dir.join(&t.path)) {
                write_bytes(&dir.join(&t.path), &t.png)?;
                if let Some(g) = &t.glow {
                    write_bytes(&dir.join(&g.path), &g.png)?;
                }
                if !self.all.iter().any(|a| a.name == t.name) {
                    self.all.push(t.clone());
                }
            }
        }
        Ok(())
    }
}

fn run() -> Result<bool, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(map) = args.first().filter(|a| !a.starts_with("--")) else { return Err("missing map file".into()) };
    let (mut list, mut all, mut level_n) = (false, false, None);
    let (mut out, mut svg_out, mut shapes_path, mut sheet) = (None, None, None, None);
    let mut glow_sheet_out: Option<PathBuf> = None;
    let mut post = sl_import::pipeline::Options::default();
    let mut opts = Options::default();
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].clone();
        let mut val = |what: &str| -> Result<String, String> {
            i += 1;
            args.get(i).cloned().ok_or(format!("{what} needs a value"))
        };
        match flag.as_str() {
            "--list" => list = true,
            "--all" => all = true,
            "--closed-doors" => opts.closed_doors = true,
            "--legacy-mirrored-walls" => opts.legacy_mirrored_walls = true,
            "--level" => level_n = Some(val("--level")?.parse::<usize>().map_err(|e| format!("--level: {e}"))?),
            "--out" => out = Some(PathBuf::from(val("--out")?)),
            "--svg" => svg_out = Some(PathBuf::from(val("--svg")?)),
            "--shapes" => shapes_path = Some(PathBuf::from(val("--shapes")?)),
            "--contact-sheet" => sheet = Some(PathBuf::from(val("--contact-sheet")?)),
            "--glow-sheet" => glow_sheet_out = Some(PathBuf::from(val("--glow-sheet")?)),
            "--enhance" => post.enhance = true,
            "--enhance-sprites" => {
                post.plain_sprites = match val("--enhance-sprites")?.as_str() {
                    "on" => false,
                    "off" => true,
                    v => return Err(format!("--enhance-sprites: on or off, not {v}")),
                }
            }
            "--remake" => post.remake = Some(PathBuf::from(val("--remake")?)),
            "--material-sheet" => post.sheet = Some(PathBuf::from(val("--material-sheet")?)),
            "--jobs" => post.jobs = val("--jobs")?.parse::<usize>().map_err(|e| format!("--jobs: {e}"))?,
            other => return Err(format!("unknown argument {other}")),
        }
        i += 1;
    }
    let bytes = std::fs::read(map).map_err(|e| format!("{map}: {e}"))?;
    let file = WadFile::parse(bytes).map_err(|e| format!("{map}: {e}"))?;
    if let Some(sp) = &shapes_path {
        let data = std::fs::read(sp).map_err(|e| format!("{}: {e}", sp.display()))?;
        let shapes = ShapesFile::parse(data).map_err(|e| format!("{}: {e}", sp.display()))?;
        opts.textures = Some(TextureSource::new(shapes));
    }
    let mut written = Written::default();

    if list {
        for l in list_levels(&file) {
            println!("{:3}  {:3} polygons  {}", l.index, l.polygons, l.name);
        }
        return Ok(true);
    }
    let mut clean = true;
    // Level JSON is written after scenario-wide texture post-processing, which may patch it.
    let mut pending: Vec<(PathBuf, sl_map::Level)> = Vec::new();
    let out_dir: PathBuf;
    if all {
        let dir = out.unwrap_or_else(|| PathBuf::from("import-cache").join(slug(&file.header.file_name)));
        for index in 0..file.len() {
            if wad_is_empty(&file, index) {
                continue;
            }
            match import_level(&file, index, &opts) {
                Ok((level, rep)) => {
                    clean &= summarize(index, &level, &rep);
                    written.write(&dir, &rep)?;
                    written.write_scenery(&dir, &level, &rep)?;
                    pending.push((dir.join(format!("{index:03}_{}.json", slug(&level.name))), level));
                }
                Err(e) => {
                    println!("level {index}: FAILED: {e}");
                    clean = false;
                }
            }
        }
        println!("converted levels for {}; {} textures", dir.display(), written.all.len());
        out_dir = dir;
    } else if let Some(n) = level_n {
        let (level, rep) = import_level(&file, n, &opts).map_err(|e| format!("level {n}: {e}"))?;
        let path = out.unwrap_or_else(|| PathBuf::from("import-cache").join(format!("{n:03}_{}.json", slug(&level.name))));
        clean = summarize(n, &level, &rep);
        written.write(path.parent().unwrap_or(Path::new(".")), &rep)?;
        written.write_scenery(path.parent().unwrap_or(Path::new(".")), &level, &rep)?;
        if let Some(sp) = svg_out {
            write_file(&sp, &svg::to_svg(&level))?;
            println!("wrote {}", sp.display());
        }
        out_dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        pending.push((path, level));
    } else {
        return Err("need --list, --level N or --all".into());
    }
    if post.enhance && !post.plain_sprites {
        let t = std::time::Instant::now();
        for (s, png) in written.sprites.iter().zip(sl_import::pipeline::enhance_sprites(&written.sprites, post.jobs)) {
            write_bytes(&out_dir.join(&s.path), &png)?;
        }
        println!("enhanced {} sprites in {:.2} s", written.sprites.len(), t.elapsed().as_secs_f64());
    }
    if post.enhance || post.remake.is_some() {
        let mut levels: Vec<sl_map::Level> = pending.iter().map(|(_, l)| l.clone()).collect();
        let s = sl_import::pipeline::process(&out_dir, &mut levels, &written.all, &written.usage, &post)?;
        for l in &s.lines {
            println!("{l}");
        }
        for ((_, l), new) in pending.iter_mut().zip(levels) {
            *l = new;
        }
    }
    for (path, level) in &pending {
        write_file(path, &level.to_json())?;
    }
    println!("wrote {} level file(s) to {}", pending.len(), out_dir.display());
    written.finish_scenery(&out_dir)?;
    if let Some(sp) = sheet {
        let mut items = written.all.clone();
        items.sort_by(|a, b| a.name.cmp(&b.name));
        write_bytes(&sp, &contact_sheet(&items, 8, 128))?;
        println!("wrote contact sheet of {} textures to {}", items.len(), sp.display());
    }
    if let Some(sp) = glow_sheet_out {
        // Up to 24 textures that got a mask, then the 24 brightest that did not (to check that
        // plain bright walls and skies are rejected).
        let luma = |t: &Rendered| 0.2126 * t.average[0] + 0.7152 * t.average[1] + 0.0722 * t.average[2];
        let mut with: Vec<_> = written.all.iter().filter(|t| t.glow.is_some()).cloned().collect();
        let mut without: Vec<_> = written.all.iter().filter(|t| t.glow.is_none()).cloned().collect();
        with.sort_by(|a, b| a.name.cmp(&b.name));
        without.sort_by(|a, b| luma(b).total_cmp(&luma(a)));
        let n_with = with.len();
        let mut items: Vec<_> = with.into_iter().take(24).collect();
        items.extend(without.into_iter().take(24));
        write_bytes(&sp, &glow_sheet(&items, 4, 96))?;
        println!("wrote glow sheet to {} ({n_with} of {} textures have a glow mask)", sp.display(), written.all.len());
    }
    Ok(clean)
}

fn main() -> ExitCode {
    match run() {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            if e.starts_with("missing") || e.starts_with("unknown") || e.starts_with("need") {
                return usage();
            }
            ExitCode::FAILURE
        }
    }
}
