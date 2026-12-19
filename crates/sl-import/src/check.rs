//! Post-conversion summary of a native level. Problems come from the official validator
//! (`sl_map::Level::validate`); this module only adds statistics and the "has a spawn" rule.

use crate::convert::spawn_inside;
use sl_map::Level;

#[derive(Debug, Default)]
pub struct Check {
    /// Validator errors and warnings (at most 50), plus import-specific problems.
    pub problems: Vec<String>,
    pub cells: usize,
    pub portal_edges: usize,
    pub wall_edges: usize,
    pub platforms: usize,
    pub doors: usize,
    pub floor_range: (i32, i32),
    pub ceil_range: (i32, i32),
    pub spawn_inside: Option<bool>,
}

pub fn check(level: &Level) -> Check {
    let mut c = Check { cells: level.cells.len(), ..Default::default() };
    c.problems = level.validate().iter().take(50).map(|i| i.to_string()).collect();
    let mut fr = (i32::MAX, i32::MIN);
    let mut cr = (i32::MAX, i32::MIN);
    for cell in &level.cells {
        fr = (fr.0.min(cell.floor_h), fr.1.max(cell.floor_h));
        cr = (cr.0.min(cell.ceil_h), cr.1.max(cell.ceil_h));
        if let Some(pl) = &cell.platform {
            c.platforms += 1;
            c.doors += pl.is_door as usize;
        }
        for e in &cell.edges {
            match e.neighbor {
                None => c.wall_edges += 1,
                Some(_) => c.portal_edges += 1,
            }
        }
    }
    c.floor_range = fr;
    c.ceil_range = cr;
    if level.spawns.is_empty() {
        c.problems.push("no spawn".into());
    }
    for s in &level.spawns {
        c.spawn_inside = Some(spawn_inside(level, s));
    }
    c
}
