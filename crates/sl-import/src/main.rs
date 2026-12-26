use sl_import::material::Authored;
use sl_import::pipeline::{self, write};
use sl_import::scenery::{self, Catalog, SpriteImage};
use sl_import::tex::{contact_sheet, glow_sheet, Rendered};
use sl_import::{check, import_level, list_levels, raw, svg, Options, Report, ShapesFile, TextureSource, WadFile};
use sl_map::Level;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;

fn usage() -> ExitCode {
    eprintln!(
        "usage: sl-import <map file> --list\n\
         \x20      sl-import <map file> --level N [--out file.json] [--svg file.svg] [--closed-doors] [--shapes file]\n\
         \x20      sl-import <map file> --all [--out dir] [--closed-doors] [--shapes file] [--contact-sheet file.png]\n\
         \x20      (texture options: --legacy-mirrored-walls, --glow-sheet file.png,\n\
         \x20       --enhance [--enhance-sprites on|off], --remake <plugin dir>,\n\
         \x20       --material-sheet file.png, --jobs N)"
    );
    ExitCode::from(2)
}

fn slug(s: &str) -> String {
    let t: String = s.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    t.trim_matches('_').to_string()
}

fn summarize(index: usize, level: &Level, rep: &Report) {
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
}

fn wad_is_empty(file: &WadFile, index: usize) -> bool {
    raw::summary(file, index).is_ok_and(|(_, polys)| polys == 0)
}

/// What a run has written so far, so each picture is written once, with scenario-wide tallies.
#[derive(Default)]
struct Written {
    paths: HashSet<PathBuf>,
    textures: Vec<Rc<Rendered>>,
    usage: Authored,
    sprites: Vec<Rc<SpriteImage>>,
    catalog: Option<Rc<Catalog>>,
    scenery: BTreeMap<i16, (usize, usize)>,
    fixtures: BTreeMap<String, usize>,
    props: usize,
}

impl Written {
    /// Write the pictures one level needs into `dir` and count what it uses.
    fn add(&mut self, dir: &Path, level: &Level, rep: &Report) -> Result<(), String> {
        self.usage.add(&rep.usage);
        for t in &rep.textures {
            if self.paths.insert(dir.join(&t.path)) {
                write(&dir.join(&t.path), &t.png)?;
                if let Some(g) = &t.glow {
                    write(&dir.join(&g.path), &g.png)?;
                }
                self.textures.push(t.clone());
            }
        }
        for s in &rep.sprites {
            if self.paths.insert(dir.join(&s.path)) {
                write(&dir.join(&s.path), &s.png)?;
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
        for l in scenery::table_lines(cat, &self.scenery) {
            println!("{l}");
        }
        let path = dir.join("_scenery.png");
        write(&path, &scenery::scenery_sheet(cat, &self.scenery))?;
        println!("wrote scenery sheet to {}", path.display());
        Ok(())
    }

    fn write_contact_sheet(&self, path: &Path) -> Result<(), String> {
        let mut items = self.textures.clone();
        items.sort_by(|a, b| a.name.cmp(&b.name));
        write(path, &contact_sheet(&items, 8, 128))?;
        println!("wrote contact sheet of {} textures to {}", items.len(), path.display());
        Ok(())
    }

    /// Up to 24 textures that got a glow mask, then the 24 brightest that did not (to check that
    /// plain bright walls and skies are rejected).
    fn write_glow_sheet(&self, path: &Path) -> Result<(), String> {
        let luma = |t: &Rendered| 0.2126 * t.average[0] + 0.7152 * t.average[1] + 0.0722 * t.average[2];
        let (mut with, mut without): (Vec<_>, Vec<_>) = self.textures.iter().cloned().partition(|t| t.glow.is_some());
        with.sort_by(|a, b| a.name.cmp(&b.name));
        without.sort_by(|a, b| luma(b).total_cmp(&luma(a)));
        let n_with = with.len();
        let items: Vec<_> = with.into_iter().take(24).chain(without.into_iter().take(24)).collect();
        write(path, &glow_sheet(&items, 4, 96))?;
        println!("wrote glow sheet to {} ({n_with} of {} textures have a glow mask)", path.display(), self.textures.len());
        Ok(())
    }
}

/// The command line.
#[derive(Default)]
struct Args {
    map: String,
    list: bool,
    all: bool,
    level: Option<usize>,
    out: Option<PathBuf>,
    svg: Option<PathBuf>,
    shapes: Option<PathBuf>,
    contact_sheet: Option<PathBuf>,
    glow_sheet: Option<PathBuf>,
    import: Options,
    post: pipeline::Options,
}

impl Args {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
        let map = args.next().filter(|a| !a.starts_with("--")).ok_or("missing map file")?;
        let mut a = Args { map, ..Default::default() };
        while let Some(flag) = args.next() {
            let mut val = || args.next().ok_or(format!("{flag} needs a value"));
            match flag.as_str() {
                "--list" => a.list = true,
                "--all" => a.all = true,
                "--closed-doors" => a.import.closed_doors = true,
                "--legacy-mirrored-walls" => a.import.legacy_mirrored_walls = true,
                "--level" => a.level = Some(val()?.parse().map_err(|e| format!("--level: {e}"))?),
                "--out" => a.out = Some(val()?.into()),
                "--svg" => a.svg = Some(val()?.into()),
                "--shapes" => a.shapes = Some(val()?.into()),
                "--contact-sheet" => a.contact_sheet = Some(val()?.into()),
                "--glow-sheet" => a.glow_sheet = Some(val()?.into()),
                "--enhance" => a.post.enhance = true,
                "--enhance-sprites" => {
                    a.post.plain_sprites = match val()?.as_str() {
                        "on" => false,
                        "off" => true,
                        v => return Err(format!("--enhance-sprites: on or off, not {v}")),
                    }
                }
                "--remake" => a.post.remake = Some(val()?.into()),
                "--material-sheet" => a.post.sheet = Some(val()?.into()),
                "--jobs" => a.post.jobs = val()?.parse().map_err(|e| format!("--jobs: {e}"))?,
                other => return Err(format!("unknown argument {other}")),
            }
        }
        Ok(a)
    }
}

fn run() -> Result<(), String> {
    let mut args = Args::parse(std::env::args().skip(1))?;
    let map = &args.map;
    let bytes = std::fs::read(map).map_err(|e| format!("{map}: {e}"))?;
    let file = WadFile::parse(bytes).map_err(|e| format!("{map}: {e}"))?;
    if let Some(sp) = &args.shapes {
        let data = std::fs::read(sp).map_err(|e| format!("{}: {e}", sp.display()))?;
        let shapes = ShapesFile::parse(data).map_err(|e| format!("{}: {e}", sp.display()))?;
        args.import.textures = Some(TextureSource::new(shapes));
    }
    if args.list {
        for l in list_levels(&file) {
            println!("{:3}  {:3} polygons  {}", l.index, l.polygons, l.name);
        }
        return Ok(());
    }

    let mut written = Written::default();
    // Level JSON is written after scenario-wide texture post-processing, which may patch it.
    let (mut paths, mut levels): (Vec<PathBuf>, Vec<Level>) = Default::default();
    let out_dir: PathBuf;
    if args.all {
        out_dir = args.out.unwrap_or_else(|| PathBuf::from("import-cache").join(slug(&file.header.file_name)));
        for index in (0..file.len()).filter(|&i| !wad_is_empty(&file, i)) {
            match import_level(&file, index, &args.import) {
                Ok((level, rep)) => {
                    summarize(index, &level, &rep);
                    written.add(&out_dir, &level, &rep)?;
                    paths.push(out_dir.join(format!("{index:03}_{}.json", slug(&level.name))));
                    levels.push(level);
                }
                Err(e) => println!("level {index}: FAILED: {e}"),
            }
        }
        println!("converted levels for {}; {} textures", out_dir.display(), written.textures.len());
    } else if let Some(n) = args.level {
        let (level, rep) = import_level(&file, n, &args.import).map_err(|e| format!("level {n}: {e}"))?;
        let path = args.out.unwrap_or_else(|| PathBuf::from("import-cache").join(format!("{n:03}_{}.json", slug(&level.name))));
        out_dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        summarize(n, &level, &rep);
        written.add(&out_dir, &level, &rep)?;
        if let Some(sp) = &args.svg {
            write(sp, svg::to_svg(&level).as_bytes())?;
            println!("wrote {}", sp.display());
        }
        paths.push(path);
        levels.push(level);
    } else {
        return Err("need --list, --level N or --all".into());
    }

    let post = &args.post;
    if post.enhance && !post.plain_sprites {
        let t = std::time::Instant::now();
        for (s, png) in written.sprites.iter().zip(pipeline::enhance_sprites(&written.sprites, post.jobs)) {
            write(&out_dir.join(&s.path), &png)?;
        }
        println!("enhanced {} sprites in {:.2} s", written.sprites.len(), t.elapsed().as_secs_f64());
    }
    if post.enhance || post.remake.is_some() {
        for l in pipeline::process(&out_dir, &mut levels, &written.textures, &written.usage, post)? {
            println!("{l}");
        }
    }
    for (path, level) in paths.iter().zip(&levels) {
        write(path, level.to_json().as_bytes())?;
    }
    println!("wrote {} level file(s) to {}", levels.len(), out_dir.display());
    written.finish_scenery(&out_dir)?;
    if let Some(sp) = &args.contact_sheet {
        written.write_contact_sheet(sp)?;
    }
    if let Some(sp) = &args.glow_sheet {
        written.write_glow_sheet(sp)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            if e.starts_with("missing") || e.starts_with("unknown") || e.starts_with("need") {
                return usage();
            }
            ExitCode::FAILURE
        }
    }
}
