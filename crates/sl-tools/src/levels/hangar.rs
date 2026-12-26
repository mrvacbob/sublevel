//! The hangar: a basilica-like nave (tall, with transverse ceiling beams and recessed light
//! troughs) flanked by low side aisles, a pit and cargo dais down the middle, a bridge
//! crossing the nave, and a tall blast-door bay at the east end. Architecture is cool and dim;
//! warm yellow marks everything you walk on or use.
//!
//! The control room looks out through a band of real glass (a blended portal middle) over a
//! sill into the night outside: an apron below with runway light lanes, and a sky.
//!
//! Cells are tiled region by region with free cut lines; `link_all` then splits the
//! T-junctions and wires portals, so regions with different grids can touch.

use sl_map::{Cell, CellId, Level, LightAnim, LightAnimKind, MaterialId, SurfaceMode, UNITS};

use super::{Tiles, tile};
use crate::builder::{LevelBuilder, Part, Side, Style, surf};

/// Distance from a point to an axis-aligned rectangle (0 inside).
fn dist_rect(p: (f64, f64), r: [f64; 4]) -> f64 {
    let dx = (r[0] - p.0).max(0.0).max(p.0 - r[1]);
    let dy = (r[2] - p.1).max(0.0).max(p.1 - r[3]);
    (dx * dx + dy * dy).sqrt()
}

pub fn build() -> Level {
    let mut b = LevelBuilder::new("Hangar");

    // Palette (linear). Architecture: blue-steel and charcoal. Accents: safety yellow.
    let steel = [0.14, 0.18, 0.24];
    let charcoal = [0.10, 0.11, 0.13];
    let yellow = [0.85, 0.58, 0.08];

    let floor_nave = b.material("hangar_floor_charcoal", [0.09, 0.10, 0.12]);
    let floor_lane = b.material("hangar_floor_walkway", [0.12, 0.14, 0.18]);
    let floor_aisle = b.material("aisle_floor_dark", [0.08, 0.09, 0.11]);
    let wall = b.material("hangar_wall_steel", steel);
    let wall_dark = b.material("hangar_wall_charcoal", charcoal);
    let ceil = b.material("hangar_ceiling_charcoal", [0.07, 0.08, 0.10]);
    let beam = b.material("ceiling_beam_steel", [0.12, 0.15, 0.20]);
    let trough_wall = b.material("light_trough_housing", [0.05, 0.055, 0.065]);
    let yel_floor = b.emissive_material("safety_yellow_paint", yellow, [0.16, 0.11, 0.015]);
    let yel_wall = b.emissive_material("safety_yellow_wall", [0.80, 0.54, 0.07], [0.15, 0.10, 0.012]);
    let pit_floor = b.material("pit_floor_black", [0.045, 0.05, 0.06]);
    let pit_wall = b.material("pit_wall_charcoal", [0.085, 0.095, 0.115]);
    let grating = b.material("pit_service_grating", [0.16, 0.17, 0.19]);
    let dais = b.material("cargo_dais_plate", [0.17, 0.20, 0.26]);
    let tread = b.material("stair_tread_dark", [0.07, 0.08, 0.10]);
    let bay_floor = b.material("bay_floor_slab", [0.11, 0.12, 0.15]);
    let bay_door = b.material("bay_door_blast_steel", [0.09, 0.11, 0.15]);
    let sill = b.material("doorway_sill", [0.07, 0.07, 0.08]);
    let ctrl_floor = b.material("control_floor_tile", [0.07, 0.10, 0.17]);
    let strip_white = b.emissive_material("strip_cool_white", [0.8, 0.9, 1.0], [3.5, 3.5, 3.5]);
    let strip_amber = b.emissive_material("strip_amber", [1.0, 0.55, 0.1], [3.4, 1.7, 0.2]);
    let strip_red = b.emissive_material("strip_warning_red", [1.0, 0.1, 0.05], [3.6, 0.25, 0.1]);
    // Real window glass (blended by the renderer's transparent pass) and the opaque smoked
    // clerestory panes along the nave, which have nothing behind them.
    let glass = b.material("observation_glass", [0.05, 0.11, 0.17]);
    let smoked = b.emissive_material("clerestory_glass_smoked", [0.05, 0.09, 0.15], [0.006, 0.014, 0.03]);
    let frame = b.material("window_frame_steel", [0.06, 0.07, 0.085]);
    let night = b.material("night_sky", [0.010, 0.016, 0.040]);
    let apron = b.material("apron_tarmac", [0.05, 0.055, 0.065]);
    let lane = b.emissive_material("apron_light_lane", [0.9, 0.7, 0.3], [3.2, 2.0, 0.45]);
    let tower_lit = b.emissive_material("apron_tower_lights", [0.06, 0.08, 0.12], [0.07, 0.12, 0.30]);

    let base = |f, c, w| Style::new(f, c, w).tag("hangar");

    // ---- Nave --------------------------------------------------------------------------------
    //   columns: 0 west bay | 1 beam | 2,3 pit stairs | 4 pit start | 5 beam | 6 pit | 7 beam | 8 dais |
    //            9,11 bridge aprons | 10 bridge | 12 dais | 13 east lane | 14 beam | 15 east end
    //   rows:    0 pier row | 1 | 2 trough | 3 | 4 ledge | 5 curb | 6 | 7 trough | 8 pier row
    let nx = [0.0, 3.0, 3.7, 5.7, 7.2, 8.0, 8.7, 13.3, 14.0, 16.8, 17.2, 18.8, 19.2, 21.0, 22.0, 22.7, 24.0];
    let ny = [2.0, 2.7, 3.4, 4.0, 4.8, 5.6, 6.0, 6.7, 7.3, 8.0];
    let nave = tile(&mut b, &nx, &ny, |c, r| {
        let beam_col = matches!(c, 1 | 5 | 7 | 14);
        if matches!(c, 1 | 9 | 10 | 11 | 14) && (r == 0 || r == 8) {
            return None; // buttress pillars and bridge piers
        }
        if (c == 2 || c == 3) && r <= 4 {
            return None; // stair treads (hand-built)
        }
        let pit = (4..=7).contains(&c);
        let on_dais = (8..=12).contains(&c) && r <= 4;
        let (mut floor, mut top) = (0.0, 9.2);
        let mut st = base(floor_nave, ceil, wall).tag("nave");
        if (5..=7).contains(&r) {
            st = st.floor(floor_lane);
        }
        if beam_col {
            top = 8.0;
            st = st.ceil(beam);
        } else if c == 9 || c == 11 {
            top = 6.2;
            st = st.ceil(beam);
        } else if c == 10 {
            top = 4.6;
            st = st.ceil(beam);
        } else if r == 2 || r == 7 {
            top = 10.0;
            st = st.ceil(strip_white).tag("trough");
        }
        if pit && r <= 4 {
            floor = -2.0;
            st = st.floor(pit_floor).wall(pit_wall).tag("pit");
            if c == 6 && r == 4 {
                floor = -1.0;
                st = st.floor(grating).tag("ledge");
            }
        } else if pit && r == 5 {
            floor = 0.3;
            st = st.floor(yel_floor).tag("curb");
        }
        if on_dais {
            floor = 0.5;
            st = st.floor(dais).tag("dais");
        }
        Some((floor, top, st))
    });
    let nv = |c: usize, r: usize| nave[r][c];

    // Pit stairs: 7 treads of 0.5, descending east from x=3.7, walled both sides.
    for j in 0..7 {
        let x0 = 3.7 + 0.5 * j as f64;
        let st = base(yel_floor, ceil, pit_wall).tag("nave").tag("stairs").tag("pit");
        let st = if j % 2 == 1 { st.floor(tread) } else { st };
        b.rect(x0, 2.0, x0 + 0.5, 5.6, -0.25 * (j + 1) as f64, 9.2, &st);
    }

    // ---- South aisle -------------------------------------------------------------------------
    let sx = [0.0, 3.0, 3.7, 5.7, 7.2, 10.5, 14.0, 19.0, 24.0];
    let sy = [0.0, 1.6, 2.0];
    let south = tile(&mut b, &sx, &sy, |c, r| {
        let mut st = base(floor_aisle, ceil, wall).tag("aisle");
        let mut floor = 0.0;
        if r == 1 && matches!(c, 4 | 5) {
            floor = 0.3;
            st = st.floor(yel_floor).tag("curb");
        }
        Some((floor, 5.5, st))
    });

    // ---- North aisle -------------------------------------------------------------------------
    let ax = [0.0, 3.0, 3.7, 7.2, 10.5, 14.0, 19.0, 21.0];
    let ay = [8.0, 9.6, 11.5];
    tile(&mut b, &ax, &ay, |_, _| Some((0.0, 5.5, base(floor_aisle, ceil, wall).tag("aisle"))));

    // ---- Gantry (raised, with a yellow lip step) and the stair tower to it -----------------------
    let gx = [0.0, 4.0, 7.0, 12.0, 17.0, 21.0, 24.0];
    let gy = [11.5, 11.8, 14.0];
    let gantry = tile(&mut b, &gx, &gy, |_, r| {
        let st = base(floor_lane, ceil, wall_dark).tag("gantry");
        Some(if r == 0 { (1.75, 6.0, st.floor(yel_floor).tag("lip")) } else { (2.0, 6.0, st) })
    });
    for j in 0..7 {
        let y0 = 8.0 + 0.5 * j as f64;
        let st = base(if j % 2 == 0 { yel_floor } else { tread }, ceil, wall).tag("tower").tag("stairs");
        b.rect(21.0, y0, 24.0, y0 + 0.5, 0.25 * (j + 1) as f64, 6.0, &st);
    }

    // ---- Tall blast-door bay at the east end -------------------------------------------------
    let bay = tile(&mut b, &[24.0, 28.0, 34.0], &[3.0, 4.6, 5.4, 7.0], |c, r| {
        let mut st = base(bay_floor, ceil, wall).tag("bay");
        if r == 1 {
            st = st.floor(yel_floor);
            if c == 0 {
                st = st.ceil(strip_amber);
            }
        }
        Some((0.0, if c == 0 { 9.2 } else { 10.5 }, st))
    });
    // Glowing seam down the middle of the door.
    let seam = b.rect(34.0, 4.75, 34.35, 5.25, 0.0, 10.5, &base(bay_floor, ceil, wall).tag("bay").tag("seam"));
    b.paint(seam, Side::E, Part::Wall, strip_red);

    // ---- Wall light pylons: narrow glowing niches --------------------------------------------
    let mut pylons: Vec<(f64, f64)> = vec![];
    let niche = |b: &mut LevelBuilder, r: [f64; 4], back: Side, floor_h: f64, ceil_h: f64| {
        let st = base(floor_aisle, ceil, wall_dark).tag("pylon");
        let id = b.rect(r[0], r[2], r[1], r[3], floor_h, ceil_h, &st);
        b.paint(id, back, Part::Wall, strip_amber);
    };
    for x in [5.0, 12.0, 20.5] {
        niche(&mut b, [x, x + 0.5, -0.35, 0.0], Side::S, 0.0, 5.5);
        pylons.push((x + 0.25, -0.2));
    }
    // The gantry niches are in the north wall, at gantry height.
    for x in [2.0, 10.0, 19.0] {
        niche(&mut b, [x, x + 0.5, 14.0, 14.35], Side::N, 2.0, 6.0);
        pylons.push((x + 0.25, 14.2));
    }
    // Two flank the bay mouth.
    for (y0, y1) in [(2.15, 2.65), (7.35, 7.85)] {
        niche(&mut b, [24.0, 24.5, y0, y1], Side::E, 0.0, 9.2);
        pylons.push((24.2, (y0 + y1) / 2.0));
    }

    // ---- Side rooms through door-height openings ------------------------------------------------
    // West storage room off the north aisle: 2.4 high door in a 5.5 high aisle.
    b.rect(-1.2, 8.4, 0.0, 9.9, 0.0, 2.4, &base(sill, ceil, wall_dark).tag("doorway"));
    tile(&mut b, &[-9.0, -5.0, -1.2], &[6.0, 8.4, 9.9, 12.5], |_, _| {
        Some((0.0, 3.4, base(floor_aisle, ceil, wall_dark).tag("side_room").tag("storage")))
    });
    // North control room off the gantry, up a doorway 2.4 above the gantry deck.
    b.rect(5.0, 14.0, 6.6, 14.8, 2.0, 4.4, &base(sill, ceil, wall_dark).tag("doorway"));
    let ctrl_x = [0.0, 5.0, 6.6, 12.0];
    let ctrl = tile(&mut b, &ctrl_x, &[14.8, 20.0], |c, _| {
        let st = base(ctrl_floor, ceil, wall_dark).tag("side_room").tag("control");
        Some((2.0, 5.0, if c == 1 { st.ceil(smoked) } else { st }))
    });
    // Window: a sill 0.4 above the control floor (above a step, below the eye) and a header just
    // under the ceiling, 0.3 deep; the glass sits on the room side.
    let window: Vec<CellId> = (0..3)
        .map(|c| b.rect(ctrl_x[c], 20.0, ctrl_x[c + 1], 20.3, 2.4, 4.7, &base(frame, frame, frame).tag("window")))
        .collect();
    // Outside: an apron 5 below with light lanes, two lit towers (solid holes), sky above and
    // around. Sky surfaces draw as backdrop.
    let ox = [-20.0, 0.0, 5.0, 6.6, 12.0, 16.0, 19.0, 34.0];
    let oy = [20.3, 36.0, 44.0, 44.6, 48.0, 52.0, 56.0, 56.6, 70.0];
    let outside = tile(&mut b, &ox, &oy, |c, r| {
        if (c == 5 || c == 1) && r == 4 {
            return None; // towers
        }
        let mut st = base(apron, night, night).tag("outside");
        if r == 2 || r == 6 {
            st = st.floor(lane);
        }
        Some((-3.0, 40.0, st))
    });

    // ---- Portals ------------------------------------------------------------------------------
    // Everything that touches along a wall line is open, except the tower's sides (a closed
    // stairwell: it opens only to the nave end, the gantry and itself).
    b.link_all(|a, c| {
        let tower = |x: &Cell| x.tags.iter().any(|t| t == "tower");
        let open = |x: &Cell| x.tags.iter().any(|t| t == "nave" || t == "gantry" || t == "tower");
        !((tower(a) && !open(c)) || (tower(c) && !open(a)))
    });

    // ---- Paint pass: yellow on everything you walk on or use, dim steel elsewhere -----------------
    // Pit rim: the drop faces under the curbs and the dais edge.
    paint_each(&mut b, (4..=7).map(|c| nv(c, 6)), Side::S, Part::Lower, yel_wall);
    paint_each(&mut b, (8..=12).map(|c| nv(c, 5)), Side::S, Part::Lower, yel_wall); // dais, north edge
    paint_each(&mut b, (0..=4).map(|r| nv(13, r)), Side::W, Part::Lower, yel_wall); // dais, east edge
    paint_each(&mut b, (0..=4).map(|r| nv(7, r)), Side::E, Part::Lower, yel_wall); // dais, pit-facing edge
    paint_each(&mut b, [south[1][6], south[1][7]], Side::N, Part::Lower, yel_wall); // dais, south edge
    // Curb nose on the aisle side of the south curb.
    paint_each(&mut b, [south[0][4], south[0][5]], Side::N, Part::Lower, yel_wall);
    // Gantry lip: the drop into the north aisle and the step up to the deck.
    paint_each(&mut b, gantry[0].iter().copied(), Side::N, Part::Lower, yel_wall);
    // Bridge fascia: the yellow band where the ceiling drops to the bridge underside.
    paint_each(&mut b, (1..=7).map(|r| nv(9, r)), Side::E, Part::Upper, yel_wall);
    paint_each(&mut b, (1..=7).map(|r| nv(11, r)), Side::W, Part::Upper, yel_wall);
    // Clerestory: the north face of the nave above the aisle roofline, smoked glass panes.
    paint_each(&mut b, nave[8].iter().copied(), Side::N, Part::Upper, smoked);
    glaze_window(&mut b, &ctrl[0], &window, glass);
    paint_outside(&mut b, &outside, tower_lit);
    // Trough housings are dark so only the emissive floor of the slot shines.
    for r in [2, 7] {
        paint_each(&mut b, nave[r].iter().copied(), Side::Any, Part::Upper, trough_wall);
    }
    // Blast door.
    paint_each(&mut b, bay.iter().map(|row| row[1]), Side::E, Part::Wall, bay_door);

    light_cells(&mut b, &pylons);

    // The dais lamp has no emissive surface of its own: two warm lamps hang from the bridge's
    // underside (ceiling 4.6, dais floor 0.5) and carry the dais pool's light.
    for (r, y) in [(1, 3.05), (3, 4.4)] {
        let id = nv(10, r).expect("under the bridge");
        let room = (b.cell_ref(id).ceil_h - b.cell_ref(id).floor_h) as f64 / UNITS as f64;
        b.fixture("ceiling_lamp", id, 18.0, y, room - 0.2, [1.0, 0.82, 0.55], 1.2, 0.12);
    }

    let spawn_cell = nave[4][0].expect("west bay");
    b.spawn("player", spawn_cell, 1.5, 5.0, 0.0, 0.0);
    b.spawn("player", gantry[1][2].expect("gantry"), 9.5, 12.9, 0.0, -std::f32::consts::FRAC_PI_2);
    let mut level = b.finish();
    for (m, rough) in [(glass, 0.05), (smoked, 0.1)] {
        let mat = &mut level.materials[m as usize];
        mat.kind = Some("glass".into());
        mat.roughness = Some(rough);
    }
    level
}

/// [`LevelBuilder::paint`] over the cells of a tiling, skipping holes.
fn paint_each(
    b: &mut LevelBuilder,
    ids: impl IntoIterator<Item = Option<CellId>>,
    side: Side,
    part: Part,
    material: MaterialId,
) {
    for id in ids.into_iter().flatten() {
        b.paint(id, side, part, material);
    }
}

/// The observation window proper: glass in the opening from each control-room cell to the sill
/// cell beyond it, blocking movement from both sides.
fn glaze_window(b: &mut LevelBuilder, rooms: &[Option<CellId>], sills: &[CellId], glass: MaterialId) {
    for (&room, &sill) in rooms.iter().zip(sills) {
        let Some(room) = room else { continue };
        for e in b.cell_mut(room).edges.iter_mut().filter(|e| e.neighbor == Some(sill)) {
            e.wall = Some(surf(glass, None));
            e.blocks = true;
        }
        // The sill cell's face of the same portal must agree.
        for e in b.cell_mut(sill).edges.iter_mut().filter(|e| e.neighbor == Some(room)) {
            e.blocks = true;
        }
    }
}

/// Outside: sky ceiling and far walls; tower faces lit.
fn paint_outside(b: &mut LevelBuilder, outside: &Tiles, tower_lit: MaterialId) {
    for &id in outside.iter().flatten().flatten() {
        let cell = b.cell_mut(id);
        cell.ceiling.mode = SurfaceMode::Sky;
        for w in cell.edges.iter_mut().filter(|e| e.neighbor.is_none()).filter_map(|e| e.wall.as_mut()) {
            w.mode = SurfaceMode::Sky;
        }
    }
    // `(col, row, side)` of the cells around the two tower holes.
    let faces = [
        (4, 4, Side::E),
        (6, 4, Side::W),
        (5, 3, Side::N),
        (5, 5, Side::S),
        (0, 4, Side::E),
        (2, 4, Side::W),
        (1, 3, Side::N),
        (1, 5, Side::S),
    ];
    for (c, r, side) in faces {
        let Some(id) = outside[r][c] else { continue };
        b.paint(id, side, Part::Wall, tower_lit);
        let walls = b.cell_mut(id).edges.iter_mut().filter(|e| e.neighbor.is_none()).filter_map(|e| e.wall.as_mut());
        for w in walls.filter(|w| w.material == tower_lit) {
            w.mode = SurfaceMode::Normal;
        }
    }
}

/// Bright pools under fixtures (trough slots, dais lamp, pylons), genuinely dim corners.
fn light_cells(b: &mut LevelBuilder, pylons: &[(f64, f64)]) {
    let mut rects: Vec<[f64; 4]> = vec![[0.3, 23.7, 3.4, 4.0], [0.3, 23.7, 6.7, 7.3], [14.0, 21.0, 2.0, 5.6]];
    rects.extend(pylons.iter().map(|&(x, y)| [x - 0.2, x + 0.2, y - 0.2, y + 0.2]));
    let bay_pulse = LightAnim { kind: LightAnimKind::Smooth, alt_intensity: 0.6, period: 6.0, phase: 0.0 };
    for id in 0..b.cell_count() as CellId {
        let tags = b.cell_ref(id).tags.clone();
        let has = |t: &str| tags.iter().any(|x| x == t);
        let (cx, cy) = b.center(id);
        let floor = b.cell_ref(id).floor_h as f64 / UNITS as f64;
        let mut d = rects.iter().map(|&r| dist_rect((cx, cy), r)).fold(f64::MAX, f64::min);
        if floor < 0.0 {
            d += -floor * 1.2; // pit: the light is a long way up
        }
        let mut brightness = 0.12 + 0.58 * (-(d / 2.6).powf(1.3)).exp();
        let mut color = [0.85, 0.92, 1.0];
        if has("bay") {
            brightness = 1.0;
            color = [1.0, 0.9, 0.75];
        } else if has("trough") {
            brightness = 1.0;
        } else if has("storage") {
            brightness = brightness.min(0.30);
            color = [0.95, 0.9, 0.8];
        } else if has("control") {
            brightness = 0.6;
            color = [0.55, 0.75, 1.0];
        } else if has("doorway") {
            brightness = 0.2;
        } else if has("window") {
            brightness = 0.5;
            color = [0.55, 0.75, 1.0];
        } else if has("outside") {
            brightness = 0.35;
            color = [0.6, 0.72, 1.0];
        }
        if has("dais") {
            brightness = brightness.max(0.8);
        }
        let brightness = ((brightness * 20.0).round() / 20.0) as f32;
        let light = if has("bay") && !has("seam") && !has("pylon") {
            b.light_anim(brightness, color, bay_pulse.clone())
        } else if has("pit") && !has("stairs") {
            // Steady: a whole pit flickering in unison strobes half the view.
            b.light_cached(brightness.min(0.45), [0.95, 0.9, 0.85])
        } else {
            b.light_cached(brightness, color)
        };
        b.set_light(id, light);
    }
}
