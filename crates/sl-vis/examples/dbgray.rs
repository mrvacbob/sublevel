//! Debug: trace one pixel's ray through the cell graph and compare with `visible`.
//! args: level x y z cell yaw pitch_up w h px py
use glam::{DVec2, DVec3};
use sl_map::{Level, UNITS};
use sl_vis::{visible, Camera};
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let l = Level::from_json(&std::fs::read_to_string(&a[0]).unwrap()).unwrap();
    let f = |i: usize| a[i].parse::<f64>().unwrap();
    let u = UNITS as f64;
    let (w, h) = (f(7), f(8));
    let fov_y = 75f64.to_radians();
    let hfov = 2.0 * ((fov_y * 0.5).tan() * w / h).atan();
    let cam = Camera { pos: [(f(1) / u) as f32, (f(2) / u) as f32, (f(3) / u) as f32], cell: f(4) as u32, yaw: f(5) as f32, pitch: -f(6) as f32, horizontal_fov: hfov as f32 };
    let vis = visible(&l, cam, w as u32, h as u32);
    let (s, c) = (cam.yaw as f64).sin_cos();
    let (p, q) = (cam.pitch as f64).sin_cos();
    let right = DVec3::new(s, -c, 0.);
    let forward = DVec3::new(c * q, s * q, -p);
    let down = forward.cross(right);
    let focal = w * 0.5 / (hfov * 0.5).tan();
    let (px, py) = (f(9), f(10));
    let d = forward * focal + right * (px - w * 0.5) + down * (py - h * 0.5);
    let eye = DVec3::new(f(1) / u, f(2) / u, f(3) / u);
    let vtx = |id: u32| DVec2::new(l.vertices[id as usize][0] as f64 / u, l.vertices[id as usize][1] as f64 / u);
    let inside = |cell: u32| {
        let hits: Vec<_> = vis.iter().filter(|v| v.cell == cell).map(|v| {
            let n = v.clip.len();
            let ok = (0..n).all(|i| (v.clip[(i + 1) % n] - v.clip[i]).perp_dot(DVec2::new(px, py) - v.clip[i]) >= -0.5);
            (ok, n)
        }).collect();
        hits
    };
    let mut cur = cam.cell;
    let mut t0 = 0.0;
    for _ in 0..200 {
        let cell = &l.cells[cur as usize];
        println!("cell {cur} floor {} ceil {} tags {:?} windows {:?}", cell.floor_h, cell.ceil_h, cell.tags, inside(cur));
        let n = cell.verts.len();
        let mut best: Option<(f64, usize)> = None;
        for i in 0..n {
            let (a, b) = (vtx(cell.verts[i]), vtx(cell.verts[(i + 1) % n]));
            let e = b - a;
            let denom = e.perp_dot(d.truncate()); // >0 moving inward for CCW
            if denom >= 0.0 { continue; }
            let t = e.perp_dot(a - eye.truncate()) / denom;
            if t > t0 - 1e-9 && best.map_or(true, |(bt, _)| t < bt) { best = Some((t, i)); }
        }
        let Some((t, i)) = best else { println!("no exit"); break };
        let z = (eye.z + d.z * t) * u;
        if z < cell.floor_h as f64 || z > cell.ceil_h as f64 { println!("  hits floor/ceiling (z at exit {z:.0})"); break; }
        let Some(nb) = cell.edges[i].neighbor else { println!("  hits solid wall edge {i} z {z:.0}"); break };
        let (lo, hi) = cell.opening(&l.cells[nb as usize]);
        if z < lo as f64 || z > hi as f64 { println!("  hits upper/lower wall edge {i} to {nb}, z {z:.0} opening {lo}..{hi}"); break; }
        println!("  -> edge {i} to {nb} at z {z:.0} (opening {lo}..{hi})");
        cur = nb; t0 = t;
    }
}
