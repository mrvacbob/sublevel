use sl_map::Level;

use super::grid;
use crate::builder::{LevelBuilder, Style};

pub fn build() -> Level {
    let mut b = LevelBuilder::new("Stacked");

    let a_floor = b.material("cellar_floor_green_slate", [0.10, 0.20, 0.16]);
    let a_wall = b.material("cellar_wall_pale_green", [0.30, 0.42, 0.36]);
    let a_ceil = b.material("cellar_ceiling_dark", [0.08, 0.10, 0.09]);
    let b_floor = b.material("study_floor_oak", [0.34, 0.20, 0.10]);
    let b_wall = b.material("study_wall_cream", [0.55, 0.47, 0.34]);
    let b_ceil = b.material("study_ceiling_plaster", [0.40, 0.36, 0.30]);
    let tread = b.material("stair_tread_stone", [0.22, 0.22, 0.24]);
    let s_wall = b.material("stairwell_wall_brick", [0.36, 0.20, 0.16]);
    let s_ceil = b.material("stairwell_ceiling_soot", [0.07, 0.06, 0.06]);
    let a_strip = b.emissive_material("strip_cellar_green", [0.4, 1.0, 0.6], [0.6, 2.4, 1.2]);
    let b_strip = b.emissive_material("strip_study_warm", [1.0, 0.8, 0.5], [2.8, 2.0, 1.0]);
    let tread_glow = b.emissive_material("tread_marker_amber", [1.0, 0.55, 0.1], [2.8, 1.4, 0.2]);

    let l_a = b.light(0.50, [0.8, 1.0, 0.9]);
    let l_b = b.light(0.85, [1.0, 0.9, 0.75]);
    let l_s = b.light(0.42, [1.0, 0.75, 0.5]);

    // Two rooms with the same 12 x 10 footprint, one above the other.
    let xs = [0.0, 6.0, 12.0];
    let ys = [0.0, 6.0, 8.0, 10.0];
    let lower = grid(&mut b, &xs, &ys, |c, r| {
        let st = Style::new(a_floor, a_ceil, a_wall).lit(l_a).tag("lower_room");
        Some((0.0, 4.5, if (c + r) % 2 == 0 { st.ceil(a_strip) } else { st }))
    });
    let upper_floor = 5.75;
    let upper = grid(&mut b, &xs, &ys, |c, r| {
        let st = Style::new(b_floor, b_ceil, b_wall).lit(l_b).tag("upper_room");
        Some((upper_floor, 10.0, if (c + r) % 2 == 1 { st.ceil(b_strip) } else { st }))
    });

    // Square-spiral stair around a solid core (x 14..18, y 2..8), one lap, 0.25 per tread.
    // Starts at a landing off the lower room and comes back to the same XY, 5.75 higher,
    // as a landing off the upper room. Footprints are `[x0, y0, x1, y1]`, bottom to top.
    let landing = [12.0, 6.0, 14.0, 8.0];
    let mut treads: Vec<[f64; 4]> = vec![landing];
    treads.extend([5.0, 4.0, 3.0, 2.0].map(|y| [12.0, y, 14.0, y + 1.0])); // west leg, heading south
    treads.push([12.0, 0.0, 14.0, 2.0]); // SW corner
    treads.extend([14.0, 15.0, 16.0, 17.0].map(|x| [x, 0.0, x + 1.0, 2.0])); // south leg, heading east
    treads.push([18.0, 0.0, 20.0, 2.0]); // SE corner
    treads.extend([2.0, 3.0, 4.0, 5.0, 6.0, 7.0].map(|y| [18.0, y, 20.0, y + 1.0])); // east leg, heading north
    treads.push([18.0, 8.0, 20.0, 10.0]); // NE corner
    treads.extend([17.0, 16.0, 15.0, 14.0].map(|x| [x, 8.0, x + 1.0, 10.0])); // north leg, heading west
    treads.push([12.0, 8.0, 14.0, 10.0]); // NW corner
    treads.push(landing); // upper landing, above the lower one
    assert_eq!((treads.len() - 1) as f64 * 0.25, upper_floor);
    let path: Vec<_> = treads
        .into_iter()
        .enumerate()
        .map(|(k, [x0, y0, x1, y1])| {
            let f = 0.25 * k as f64;
            let mut st = Style::new(tread, s_ceil, s_wall).lit(l_s).tag("stairs");
            if k % 4 == 0 {
                st = st.floor(tread_glow);
            }
            b.rect(x0, y0, x1, y1, f, f + 3.0, &st)
        })
        .collect();
    for w in path.windows(2) {
        b.connect(w[0], w[1]);
    }
    b.connect(lower[1][1].unwrap(), path[0]);
    b.connect(upper[1][1].unwrap(), *path.last().unwrap());

    b.spawn("player", lower[0][0].unwrap(), 3.0, 3.0, 0.0, 0.0);
    b.spawn("player", upper[2][0].unwrap(), 3.0, 9.0, 0.0, 0.0);
    b.finish()
}
