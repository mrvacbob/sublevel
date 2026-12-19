use sl_map::Level;

use super::grid;
use crate::builder::{LevelBuilder, Style};

/// A C-shaped corridor loop around a block of space. The north arm ends in a door to the
/// crimson room, the south arm in a door to the teal room, and both rooms occupy the same
/// XYZ volume (x 7..15, y 4..12, z 0..5): the corridor walls never let them meet.
pub fn build() -> Level {
    let mut b = LevelBuilder::new("Overlap");

    let c_floor = b.material("corridor_floor_grey", [0.20, 0.20, 0.21]);
    let c_wall = b.material("corridor_wall_concrete", [0.32, 0.32, 0.34]);
    let c_ceil = b.material("corridor_ceiling_dark", [0.09, 0.09, 0.10]);
    let x_floor = b.material("crimson_floor", [0.45, 0.06, 0.05]);
    let x_wall = b.material("rust_wall", [0.55, 0.16, 0.07]);
    let x_ceil = b.emissive_material("strip_crimson_amber", [1.0, 0.6, 0.15], [2.6, 1.1, 0.2]);
    let x_dais = b.material("crimson_dais_dark", [0.25, 0.03, 0.03]);
    let y_floor = b.material("teal_floor", [0.03, 0.30, 0.38]);
    let y_wall = b.material("ice_blue_wall", [0.12, 0.45, 0.58]);
    let y_ceil = b.emissive_material("strip_teal_cyan", [0.3, 0.9, 1.0], [0.2, 1.5, 2.6]);
    let y_pit = b.material("teal_sunken_floor", [0.02, 0.15, 0.24]);
    let door_x = b.emissive_material("doorframe_amber", [1.0, 0.6, 0.1], [3.0, 1.5, 0.2]);
    let door_y = b.emissive_material("doorframe_cyan", [0.2, 0.9, 1.0], [0.2, 1.8, 3.0]);
    let trim = b.emissive_material("corridor_trim_white", [0.9, 0.9, 0.9], [1.6, 1.6, 1.6]);

    let l_corr = b.light(0.42, [1.0, 1.0, 1.0]);
    let l_x = b.light(0.80, [1.0, 0.7, 0.5]);
    let l_y = b.light(0.80, [0.6, 0.85, 1.0]);

    let corr = |l| Style::new(c_floor, c_ceil, c_wall).lit(l).tag("corridor");

    // Lobby and hub.
    let lobby = b.rect(0.0, 6.0, 3.0, 10.0, 0.0, 3.5, &corr(l_corr).ceil(trim).tag("lobby"));
    let hub = b.rect(3.0, 6.0, 5.0, 10.0, 0.0, 3.5, &corr(l_corr).tag("hub"));
    b.connect(lobby, hub);

    // North arm (clockwise from the hub), ending in a low door cell with an amber frame.
    let n_arm = [
        b.rect(3.0, 10.0, 5.0, 12.0, 0.0, 3.5, &corr(l_corr)),
        b.rect(3.0, 12.0, 5.0, 14.0, 0.0, 3.5, &corr(l_corr)),
        b.rect(5.0, 12.0, 9.0, 14.0, 0.0, 3.5, &corr(l_corr).ceil(trim)),
        b.rect(9.0, 12.0, 13.0, 14.0, 0.0, 3.5, &corr(l_corr)),
        b.rect(13.0, 12.0, 15.0, 14.0, 0.0, 3.0, &corr(l_x).ceil(door_x).tag("door_crimson")),
    ];
    // South arm (counter-clockwise), ending at a cyan-framed door.
    let s_arm = [
        b.rect(3.0, 4.0, 5.0, 6.0, 0.0, 3.5, &corr(l_corr)),
        b.rect(3.0, 2.0, 5.0, 4.0, 0.0, 3.5, &corr(l_corr)),
        b.rect(5.0, 2.0, 9.0, 4.0, 0.0, 3.5, &corr(l_corr).ceil(trim)),
        b.rect(9.0, 2.0, 13.0, 4.0, 0.0, 3.5, &corr(l_corr)),
        b.rect(13.0, 2.0, 15.0, 4.0, 0.0, 3.0, &corr(l_y).ceil(door_y).tag("door_teal")),
    ];
    b.connect(hub, n_arm[0]);
    b.connect(hub, s_arm[0]);
    for arm in [&n_arm, &s_arm] {
        for w in arm.windows(2) {
            b.connect(w[0], w[1]);
        }
    }

    // Crimson room: raised west strip, mid hall, door strip.
    let x_cells = grid(&mut b, &[7.0, 9.0, 13.0, 15.0], &[4.0, 12.0], |c, _| {
        let st = Style::new(x_floor, x_ceil, x_wall).lit(l_x).tag("room_crimson");
        Some(match c {
            0 => (0.5, 5.0, st.floor(x_dais).tag("dais")),
            _ => (0.0, 5.0, st),
        })
    });
    b.connect(n_arm[4], x_cells[0][2].unwrap());

    // Teal room: same volume, different subdivision, sunken centre.
    let y_cells = grid(&mut b, &[7.0, 11.0, 13.0, 15.0], &[4.0, 12.0], |c, _| {
        let st = Style::new(y_floor, y_ceil, y_wall).lit(l_y).tag("room_teal");
        Some(match c {
            1 => (-0.5, 5.0, st.floor(y_pit).tag("sunken")),
            _ => (0.0, 5.0, st),
        })
    });
    b.connect(s_arm[4], y_cells[0][2].unwrap());

    b.spawn("player", lobby, 1.5, 8.0, 0.0, 0.0);
    b.finish()
}
