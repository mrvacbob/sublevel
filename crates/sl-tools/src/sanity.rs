//! Sanity pass for generated levels. The official validator (`sl_map::Level::validate`) does
//! the real work; authored levels are held to a stricter bar: warnings count as failures and
//! there must be a player spawn.

use sl_map::Level;

pub fn check(level: &Level) -> Result<(), Vec<String>> {
    let mut errs: Vec<String> = level.validate().iter().map(|i| format!("{}: {i}", level.name)).collect();
    if !level.spawns.iter().any(|s| s.kind == "player") {
        errs.push(format!("{}: no player spawn", level.name));
    }
    if errs.is_empty() { Ok(()) } else { Err(errs) }
}
