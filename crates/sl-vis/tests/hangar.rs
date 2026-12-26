//! Independent portal ray walk, written separately from the crate's own.
use glam::{DVec2, DVec3};
use sl_map::{Level, UNITS};
use sl_vis::{Camera, visible};

#[test]
fn upward_and_sideways_rays_stay_in_portal_windows() {
    let l = Level::from_json(include_str!("../../../levels/hangar.json")).unwrap();
    let spawn = &l.spawns[0];
    let u = UNITS as f64;
    let (w, h) = (640., 360.);
    let hfov = 2. * ((75f64.to_radians() * 0.5).tan() * w / h).atan();
    for k in 0..40 {
        let cam = Camera {
            cell: spawn.cell,
            pos: [
                spawn.pos[0] as f32 / UNITS as f32,
                spawn.pos[1] as f32 / UNITS as f32,
                l.cells[spawn.cell as usize].floor_h as f32 / UNITS as f32 + 0.6,
            ],
            yaw: (k % 10) as f32 * 0.35 - 1.575,
            pitch: -0.15 - (k / 10) as f32 * 0.27,
            horizontal_fov: hfov as f32,
        };
        let vis = visible(&l, cam, w as u32, h as u32);
        let (s, c) = (cam.yaw as f64).sin_cos();
        let (p, q) = (cam.pitch as f64).sin_cos();
        let right = DVec3::new(s, -c, 0.);
        let forward = DVec3::new(c * q, s * q, -p);
        let down = forward.cross(right);
        let focal = w * 0.5 / (cam.horizontal_fov as f64 * 0.5).tan();
        for y in (3..360).step_by(19) {
            for x in (4..640).step_by(23) {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let d = forward * focal + right * (px - w * 0.5) + down * (py - h * 0.5);
                let eye = DVec3::from_array(cam.pos.map(f64::from));
                let vtx = |id: u32| {
                    DVec2::new(
                        l.vertices[id as usize][0] as f64 / u,
                        l.vertices[id as usize][1] as f64 / u,
                    )
                };
                let mut cur = cam.cell;
                let mut t0 = 0.0;
                for _ in 0..200 {
                    let cell = &l.cells[cur as usize];
                    assert!(
                        vis.iter().filter(|v| v.cell == cur).any(|v| {
                            let poly = &v.clip;
                            (0..poly.len()).all(|i| {
                                let edge = poly[(i + 1) % poly.len()] - poly[i];
                                edge.perp_dot(DVec2::new(px, py) - poly[i]) >= -0.5 * edge.length()
                            })
                        }),
                        "pose {k} pixel {px},{py} missing cell {cur}"
                    );

                    let n = cell.verts.len();
                    let mut best: Option<(f64, usize)> = None;
                    for i in 0..n {
                        let (a, b) = (vtx(cell.verts[i]), vtx(cell.verts[(i + 1) % n]));
                        let e = b - a;
                        let denom = e.perp_dot(d.truncate()); // >0 moving inward for CCW
                        if denom >= 0.0 {
                            continue;
                        }
                        let t = e.perp_dot(a - eye.truncate()) / denom;
                        // Several portals can share a wall line. Select the segment hit.
                        let along = (eye.truncate() + t * d.truncate() - a).dot(e);
                        if (0.0..=e.length_squared()).contains(&along)
                            && t > t0 - 1e-9
                            && best.is_none_or(|(bt, _)| t < bt)
                        {
                            best = Some((t, i));
                        }
                    }
                    let Some((t, i)) = best else { break };
                    let z = (eye.z + d.z * t) * u;
                    if z < cell.floor_h as f64 || z > cell.ceil_h as f64 {
                        break;
                    }
                    let Some(nb) = cell.edges[i].neighbor else {
                        break;
                    };
                    let (lo, hi) = cell.opening(&l.cells[nb as usize]);
                    if z < lo as f64 || z > hi as f64 {
                        break;
                    }

                    cur = nb;
                    t0 = t;
                }
            }
        }
    }
}
