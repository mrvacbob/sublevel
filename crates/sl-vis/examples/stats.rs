//! Run in release with level JSON paths. Optional CELL selects a one-degree yaw sweep.
//! Columns: level, cell, yaw degrees, entries, distinct cells, median ns, cell IDs.
use sl_map::{Level, UNITS};
use sl_vis::{Camera, visible};
use std::{collections::BTreeSet, time::Instant};
fn main() {
    let fixed = std::env::var("CELL")
        .ok()
        .map(|s| s.parse::<usize>().unwrap());
    for path in std::env::args().skip(1) {
        let l = Level::from_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut seed = 42u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let n = if fixed.is_some() { 360 } else { 512 };
        for i in 0..n {
            let id = fixed.unwrap_or_else(|| (rand() >> 8) as usize % l.cells.len());
            let c = &l.cells[id];
            if c.ceil_h <= c.floor_h {
                continue;
            }
            let mut pos = [0.; 3];
            for &v in &c.verts {
                for (x, a) in pos.iter_mut().zip(l.vertices[v as usize]) {
                    *x += a as f32 / (UNITS as f32 * c.verts.len() as f32)
                }
            }
            pos[2] = (c.floor_h + c.ceil_h) as f32 / (2. * UNITS as f32);
            let deg = if fixed.is_some() { i } else { (rand() >> 8) % 360 };
            let cam = Camera {
                pos,
                cell: id as u32,
                yaw: (deg as f32).to_radians(),
                pitch: 0.,
                horizontal_fov: std::f32::consts::FRAC_PI_2,
            };
            let run = || visible(&l, cam, 800, 450);
            let out = run();
            let cells = out.iter().map(|e| e.cell).collect::<BTreeSet<_>>();
            let mut times = [0; 9];
            for t in &mut times {
                let start = Instant::now();
                std::hint::black_box(run());
                *t = start.elapsed().as_nanos();
            }
            times.sort_unstable();
            println!(
                "{path} {id} {deg} {} {} {} {cells:?}",
                out.len(),
                cells.len(),
                times[4]
            );
        }
    }
}
