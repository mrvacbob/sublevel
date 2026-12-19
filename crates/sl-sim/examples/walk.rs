//! cargo run -p sl-sim --example walk -- levels/hangar.json
use glam::DVec2;
use sl_map::{Level, UNITS};
use sl_sim::{EYE, Walker};
fn main() {
    let mut l = Level::from_json(
        &std::fs::read_to_string(std::env::args().nth(1).expect("level path")).unwrap(),
    )
    .unwrap();
    let s = l.spawns.iter().find(|s| s.kind == "player").unwrap();
    let [x, y, z] = s.pos;
    let mut w = Walker::new(
        &l,
        s.cell,
        [
            x as f64,
            y as f64,
            (l.cells[s.cell as usize].floor_h + z) as f64 + EYE,
        ],
    );
    let start = w.xy;
    let dir = DVec2::from_angle(s.yaw as f64);
    let u = UNITS as f64;
    let mut far: f64 = 0.;
    for tick in 0..720 {
        let input = match tick {
            0..360 => dir,
            360..540 => dir.perp(),
            _ => -dir,
        };
        w.tick(&mut l, input, tick == 120, false);
        let c = &l.cells[w.cell as usize];
        assert!(w.feet >= c.floor_h as f64);
        for i in 0..c.verts.len() {
            let v = |j: usize| {
                DVec2::from_array(l.vertices[c.verts[j % c.verts.len()] as usize].map(f64::from))
            };
            let edge = v(i + 1) - v(i);
            assert!(edge.perp_dot(w.xy - v(i)) >= -0.001);
        }
        far = far.max(w.xy.distance(start));
        if tick % 60 == 0 {
            println!(
                "{:.1}s cell {} xy {:.2} feet {:.2}",
                tick as f64 / 120.,
                w.cell,
                w.xy / u,
                w.feet / u
            );
        }
    }
    assert!(far > 0.5 * u, "no progress");
}
