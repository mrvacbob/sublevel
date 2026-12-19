//! Run the official validator (`sl_map::Level::validate`) over level files.
//! Prints a one-line summary per file plus the first few issues; exits non-zero on any error.

use sl_map::{Level, Severity};

fn main() {
    let mut failed = false;
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: validate <level.json>...");
        std::process::exit(2);
    }
    for path in paths {
        let level = match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|s| Level::from_json(&s).map_err(|e| e.to_string())) {
            Ok(l) => l,
            Err(e) => {
                println!("{path}: cannot load: {e}");
                failed = true;
                continue;
            }
        };
        let issues = level.validate();
        let errors = issues.iter().filter(|i| i.severity == Severity::Error).count();
        println!("{path}: {} cells, {errors} errors, {} warnings", level.cells.len(), issues.len() - errors);
        for i in issues.iter().take(8) {
            println!("  {:?} cell {:?}: {}", i.severity, i.cell, i.message);
        }
        failed |= errors > 0;
    }
    std::process::exit(failed as i32);
}
