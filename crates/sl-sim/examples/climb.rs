//! Headless pool exits: `cargo run --release -p sl-sim --example climb -- LEVEL.json [...]`.
//!
//! For every edge from deep liquid to a bank standing above the surface but within climbing
//! height, starts a swimmer in the pool cell, holds jump while pushing at the bank, and reports
//! whether it got out.
use glam::DVec2 as V;
use sl_map::{Level, UNITS};
use sl_sim::{CLIMB, DT, EYE, HEIGHT, Input, R, SWIM_DEPTH, Walker, cell_centroid, surface};

const U: f64 = UNITS as f64;

fn main() {
    for path in std::env::args().skip(1) {
        let level = Level::from_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let name = std::path::Path::new(&path).file_stem().unwrap().to_string_lossy().into_owned();
        let (mut out, mut failed, mut rim) = (Vec::new(), Vec::new(), 0);
        for (id, c) in level.cells.iter().enumerate() {
            let Some(water) = surface(&level, c).filter(|s| s - c.floor_h as f64 > SWIM_DEPTH) else { continue };
            let n = c.verts.len();
            for (i, e) in c.edges.iter().enumerate() {
                let Some(to) = e.neighbor.filter(|_| !e.blocks) else { continue };
                let bank = &level.cells[to as usize];
                let top = bank.floor_h as f64;
                let pt = |k: usize| V::from_array(level.vertices[c.verts[k % n] as usize].map(f64::from));
                let (a, b) = (pt(i), pt(i + 1));
                let (lo, hi) = c.opening(bank);
                // Still platforms only, and an opening a body fits through.
                if top <= water || top > water + CLIMB || ((hi - lo) as f64) < HEIGHT || a.distance(b) < 2. * R || c.platform.is_some() || bank.platform.is_some() {
                    continue;
                }
                let mut l = level.clone();
                let start = cell_centroid(&l, c);
                let feet = (water - 1.5 * U).max(c.floor_h as f64);
                let mut w = Walker::new(&l, id as u32, [start.x, start.y, feet + EYE]);
                let goal = (a + b) / 2. - (b - a).perp().normalize() * 0.6 * U;
                let mut got = false;
                for _ in 0..(8. / DT) as usize {
                    w.tick_input(&mut l, &Input { direction: (goal - w.xy).normalize_or_zero(), jump: true, ..Default::default() });
                    if w.cell != id as u32 && w.grounded() && !w.swimming() && w.feet >= top - 1. {
                        got = true;
                        break;
                    }
                }
                let entry = format!("{id}->{to} (+{:.2})", (top - water) / U);
                if got {
                    out.push(entry)
                } else if w.grounded() && !w.swimming() && w.feet >= top - 1. {
                    // Out of the water on a sliver too narrow for the centre to get onto.
                    rim += 1;
                } else { failed.push(format!("{entry} ended in {} feet {:.2} water {:.2}", w.cell, w.feet / U, water / U)) }
            }
        }
        println!("{name}: {}/{} pool exits climbed, {rim} more left standing on a narrow rim; e.g. {}", out.len(), out.len() + failed.len() + rim, out.iter().take(3).cloned().collect::<Vec<_>>().join(", "));
        for f in failed.iter().take(5) {
            println!("    failed {f}");
        }
    }
}
