use sl_map::{Level, LightAnim, LightAnimKind};

use super::grid;
use crate::builder::{LevelBuilder, Style};

pub fn build() -> Level {
    let mut b = LevelBuilder::new("Hangar");

    // Materials (flat colours, descriptive names).
    let floor = b.material("hangar_floor_concrete", [0.20, 0.21, 0.23]);
    let floor_lt = b.material("hangar_floor_painted_lane", [0.30, 0.31, 0.30]);
    let wall = b.material("hangar_wall_panel", [0.34, 0.36, 0.40]);
    let truss = b.material("hangar_ceiling_truss", [0.10, 0.11, 0.13]);
    let deck = b.material("gantry_deck_steel", [0.26, 0.28, 0.31]);
    let gwall = b.material("gantry_wall_dark", [0.18, 0.20, 0.23]);
    let grating = b.material("pit_grating", [0.07, 0.07, 0.08]);
    let grime = b.material("pit_wall_grime", [0.16, 0.14, 0.10]);
    let dais = b.material("cargo_dais_olive", [0.22, 0.26, 0.17]);
    let bay_floor = b.material("bay_floor_slab", [0.16, 0.16, 0.18]);
    let bay_wall = b.material("bay_wall_ribbed", [0.26, 0.28, 0.33]);
    let bay_door = b.material("bay_door_blast_steel", [0.20, 0.23, 0.30]);
    let store_floor = b.material("storage_floor_timber", [0.30, 0.20, 0.12]);
    let store_wall = b.material("storage_wall_plaster", [0.42, 0.36, 0.28]);
    let ctrl_floor = b.material("control_floor_blue_tile", [0.08, 0.12, 0.20]);
    let ctrl_wall = b.material("control_wall_slate", [0.14, 0.17, 0.24]);
    let door_floor = b.material("doorway_sill", [0.12, 0.12, 0.12]);
    let step_dark = b.material("stair_tread_dark", [0.12, 0.12, 0.14]);
    let strip_white = b.emissive_material("strip_cool_white", [0.8, 0.9, 1.0], [3.0, 3.4, 3.8]);
    let strip_amber = b.emissive_material("strip_amber", [1.0, 0.55, 0.1], [3.0, 1.5, 0.2]);
    let strip_red = b.emissive_material("strip_warning_red", [1.0, 0.1, 0.05], [3.2, 0.2, 0.1]);
    let strip_green = b.emissive_material("strip_door_green", [0.1, 1.0, 0.3], [0.3, 2.6, 0.7]);
    let strip_blue = b.emissive_material("strip_screen_blue", [0.2, 0.5, 1.0], [0.4, 1.2, 3.0]);

    // Light intensities per area.
    let l_hall_dim = b.light(0.50, [0.85, 0.9, 1.0]);
    let l_hall = b.light(0.88, [0.9, 0.95, 1.0]);
    let l_east = b.light(0.68, [1.0, 0.95, 0.85]);
    let l_gantry = b.light(0.72, [1.0, 0.88, 0.7]);
    let l_stair = b.light(0.45, [1.0, 0.8, 0.55]);
    let l_pit = b.light_anim(
        0.38,
        [1.0, 0.65, 0.3],
        LightAnim { kind: LightAnimKind::Flicker, alt_intensity: 0.12, period: 1.7, phase: 0.0 },
    );
    let l_bay = b.light_anim(
        0.95,
        [1.0, 0.85, 0.7],
        LightAnim { kind: LightAnimKind::Smooth, alt_intensity: 0.55, period: 6.0, phase: 0.0 },
    );
    let l_door = b.light(0.35, [0.5, 1.0, 0.6]);
    let l_store = b.light(0.55, [1.0, 0.85, 0.6]);
    let l_ctrl = b.light(0.80, [0.6, 0.75, 1.0]);

    let hall = |l| Style::new(floor, truss, wall).lit(l).tag("hangar");

    // Hangar floor plan: 24 x 14, on a 5 x 5 grid of cut lines.
    //   cols x: 0-4, 4-7, 7-14, 14-21, 21-24      rows y: 0-2, 2-6, 6-8, 8-11.5, 11.5-14
    let xs = [0.0, 4.0, 7.0, 14.0, 21.0, 24.0];
    let ys = [0.0, 2.0, 6.0, 8.0, 11.5, 14.0];
    let g = grid(&mut b, &xs, &ys, |c, r| {
        match (c, r) {
            (1, 1) | (4, 3) => None, // pit stairwell and gantry stair tower, built by hand
            (_, 4) => {
                let st = Style::new(deck, truss, gwall).lit(l_gantry).tag("gantry");
                Some((2.0, 6.0, if c == 4 { st.tag("landing") } else { st }))
            }
            (2, 1) => Some((
                -2.0,
                6.0,
                Style::new(grating, truss, grime).lit(l_pit).tag("hangar").tag("pit"),
            )),
            (3, 1) => Some((0.5, 6.0, Style::new(dais, truss, wall).lit(l_hall).tag("hangar").tag("dais"))),
            // Emissive ceiling panels over a few bays.
            (2, 3) | (3, 0) => Some((0.0, 6.0, hall(l_hall).ceil(strip_white))),
            (1, 3) => Some((0.0, 6.0, hall(l_hall_dim).ceil(strip_amber))),
            (3, 2) => Some((0.0, 6.0, hall(l_hall).floor(floor_lt))),
            (2, 2) => Some((0.0, 6.0, hall(l_hall).floor(floor_lt))),
            (0, _) | (1, _) => Some((0.0, 6.0, hall(l_hall_dim))),
            (4, _) => Some((0.0, 6.0, hall(l_east))),
            _ => Some((0.0, 6.0, hall(l_hall))),
        }
    });
    let at = |c: usize, r: usize| g[r][c].expect("grid cell present");

    // Pit stairwell: 8 treads running east from x=4 down into the pit, walled both sides.
    let mut prev = at(0, 1);
    for j in 0..8 {
        let x0 = 4.0 + 0.375 * j as f64;
        let mut st = Style::new(step_dark, truss, grime).lit(l_stair).tag("pit").tag("stairs");
        if j % 2 == 1 {
            st = st.floor(strip_amber);
        }
        let s = b.rect(x0, 2.0, x0 + 0.375, 6.0, -0.25 * (j + 1) as f64, 3.5, &st);
        b.connect(prev, s);
        prev = s;
    }
    b.connect(prev, at(2, 1));

    // Gantry stair tower: 7 treads rising north from the hall at x 21..24 to the landing.
    let mut prev = at(4, 2);
    for j in 0..7 {
        let y0 = 8.0 + 0.5 * j as f64;
        let mut st = Style::new(step_dark, truss, wall).lit(l_stair).tag("stairs").tag("gantry");
        if j % 2 == 0 {
            st = st.floor(strip_white);
        }
        let s = b.rect(21.0, y0, 24.0, y0 + 0.5, 0.25 * (j + 1) as f64, 6.0, &st);
        b.connect(prev, s);
        prev = s;
    }
    b.connect(prev, at(4, 4));

    // Tall door bay on the south wall: two stepped-up cells and a huge blast door.
    let bay1 = b.rect(
        14.0, -3.0, 21.0, 0.0, 0.0, 8.0,
        &Style::new(bay_floor, truss, bay_wall).lit(l_bay).ceil(strip_red).tag("bay"),
    );
    let bay2 = b.rect(
        14.0, -7.0, 21.0, -3.0, 0.0, 10.5,
        &Style::new(bay_floor, truss, bay_wall).lit(l_bay).tag("bay").tag("door"),
    );
    b.connect(at(3, 0), bay1);
    b.connect(bay1, bay2);
    // Edge 0 of bay2 is its south wall: the door itself.
    b.cell_mut(bay2).edges[0].wall.as_mut().unwrap().material = bay_door;

    // West storage room through a doorway at the west wall, y 6..8.
    let door_w = b.rect(
        -1.5, 6.0, 0.0, 8.0, 0.0, 3.5,
        &Style::new(door_floor, strip_green, wall).lit(l_door).tag("doorway"),
    );
    b.connect(at(0, 2), door_w);
    let store = |st: Style| st.tag("side_room").tag("storage");
    let wg = grid(&mut b, &[-10.0, -6.0, -1.5], &[3.0, 6.0, 8.0, 11.0], |_, _| {
        Some((0.0, 4.5, store(Style::new(store_floor, truss, store_wall).lit(l_store))))
    });
    b.connect(door_w, wg[1][1].unwrap());

    // North control room off the gantry, up a doorway at gantry height.
    let door_n = b.rect(
        4.0, 14.0, 7.0, 15.0, 2.0, 4.5,
        &Style::new(door_floor, strip_green, gwall).lit(l_door).tag("doorway"),
    );
    b.connect(at(1, 4), door_n);
    let kg = grid(&mut b, &[0.0, 4.0, 7.0, 12.0], &[15.0, 20.0], |c, _| {
        let st = Style::new(ctrl_floor, truss, ctrl_wall).lit(l_ctrl).tag("side_room").tag("control");
        Some((2.0, 5.5, if c == 2 { st.ceil(strip_blue) } else { st }))
    });
    b.connect(door_n, kg[0][1].unwrap());

    b.spawn("player", at(2, 0), 10.0, 1.0, 0.0, std::f32::consts::FRAC_PI_2);
    b.spawn("player", at(2, 4), 10.0, 12.5, 0.0, -std::f32::consts::FRAC_PI_2);
    b.finish()
}
