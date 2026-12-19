use std::{fs, path::PathBuf};

use sl_tools::{levels, sanity, svg};

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (levels_dir, caps_dir) = (root.join("levels"), root.join("captures"));
    fs::create_dir_all(&levels_dir).unwrap();
    fs::create_dir_all(&caps_dir).unwrap();
    let mut failed = false;
    for (file, level) in levels::all() {
        if let Err(errs) = sanity::check(&level) {
            for e in errs {
                eprintln!("BROKEN: {e}");
            }
            failed = true;
            continue;
        }
        fs::write(levels_dir.join(format!("{file}.json")), level.to_json() + "\n").unwrap();
        fs::write(caps_dir.join(format!("{file}.svg")), svg::to_svg(&level)).unwrap();
        println!("{file}: {} cells, {} vertices", level.cells.len(), level.vertices.len());
    }
    if failed {
        eprintln!("sanity pass failed; nothing broken was written");
        std::process::exit(1);
    }
}
