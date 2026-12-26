use glam::DVec2 as V;
use sl_map::{Cell, CellId, Level, Platform, Switch, SwitchKind, SurfaceMode, TriggerEffect};

use super::*;
use crate::geom::{segments, vertex};
fn hangar() -> Level {
    Level::from_json(include_str!("../../../levels/hangar.json")).unwrap()
}

/// Three square rooms in a row along +X, each 4 WU wide: a dry bank at height 0, a pool
/// with the given floor and water surface, and a far bank at `bank`.
fn pool(floor: i32, water: i32, bank: i32) -> Level {
    let s = sl_map::Surface { material: 0, offset: [0; 2], light: None, mode: SurfaceMode::Normal };
    let mut l = Level { version: sl_map::FORMAT_VERSION, name: "pool".into(), ..Default::default() };
    l.materials.push(Default::default());
    l.media.push(sl_map::Medium { kind: "water".into(), height: water, color: [0.; 3], material: None });
    l.vertices = (0..4).flat_map(|i| [[i * 4096, 0], [i * 4096, 4096]]).collect();
    for (i, floor_h) in [0, floor, bank].into_iter().enumerate() {
        let v = 2 * i as u32;
        let edge = |nb: Option<u32>| sl_map::Edge { neighbor: nb, ..Default::default() };
        let east = (i < 2).then_some(i as u32 + 1);
        let west = (i > 0).then(|| i as u32 - 1);
        l.cells.push(Cell {
            verts: vec![v, v + 2, v + 3, v + 1],
            edges: vec![edge(None), edge(east), edge(None), edge(west)],
            floor_h,
            ceil_h: 6144,
            floor: s.clone(),
            ceiling: s.clone(),
            medium: (i == 1).then_some(0),
            platform: None,
            teleport: None,
            trigger: None,
            tags: vec![],
        });
    }
    l
}

/// Tick `ticks` times with no input.
fn idle(w: &mut Walker, l: &mut Level, ticks: usize) {
    for _ in 0..ticks {
        w.tick(l, V::ZERO, false, false);
    }
}

/// A lift that rises to 512, operated by stepping on it if `auto`.
fn lift(auto: bool) -> Platform {
    Platform {
        floor_to: Some(512),
        ceil_to: None,
        speed: 1024,
        is_door: false,
        auto,
        start_active: false,
        channel: 0,
        chain: false,
        once: false,
        drives_light: false,
    }
}

fn run(w: &mut Walker, l: &mut Level, seconds: f64, input: Input) {
    for _ in 0..(seconds / DT) as usize {
        w.tick_input(l, &input);
    }
}

#[test]
fn deep_pool_floats_sinks_slowly_and_jump_reaches_the_surface() {
    let mut l = pool(-4096, -200, 0);
    // Dropped from well above the middle of the pool.
    let mut w = Walker::new(&l, 1, [6144., 2048., 1500. + EYE]);
    run(&mut w, &mut l, 1.0, Input::default());
    assert!(w.swimming() && !w.grounded());
    assert!(w.feet > -2500., "the surface stopped the fall: {}", w.feet);
    let before = w.feet;
    run(&mut w, &mut l, 0.5, Input::default());
    assert!(w.feet < before && before - w.feet < 0.6 * U, "slow sinking");
    run(&mut w, &mut l, 3.0, Input { jump: true, ..Default::default() });
    assert!(w.eye()[2] > -200., "eye above the surface: {}", w.eye()[2]);
    assert!(w.feet < -200., "but still in the water");
    run(&mut w, &mut l, 2.0, Input { down: true, ..Default::default() });
    assert!(w.grounded() && w.feet == -4096., "diving reaches the floor");
}

#[test]
fn steep_view_steers_a_swimmer_but_a_shallow_one_does_not() {
    // Depth change over half a second of swimming forward from mid-water.
    let dz = |pitch: f64, jump: bool, start: f64| {
        let mut l = pool(-4096, -200, 0);
        let mut w = Walker::new(&l, 1, [5000., 2048., start + EYE]);
        run(&mut w, &mut l, 0.5, Input { direction: V::X, yaw: Some(0.), pitch, jump, ..Default::default() });
        w.feet - start
    };
    assert_eq!(dz(-0.3, false, -2000.), dz(0., false, -2000.));
    assert!(dz(-1., false, -2000.) < dz(0., false, -2000.) - 0.4 * U);
    assert!(dz(1., false, -2000.) > 0.4 * U);
    let float = -200. - FLOAT_DEPTH;
    assert!(dz(-1., true, float).abs() < 1., "holding jump stays at the surface whatever the view");
    assert!(dz(1., false, float).abs() < 0.05 * U, "looking up does not leave the water");
}

#[test]
fn swimmer_climbs_out_onto_a_bank_above_the_water() {
    for (bank, out) in [(0, true), (700, true), (2000, false)] {
        let mut l = pool(-4096, -200, bank);
        let mut w = Walker::new(&l, 1, [6144., 2048., EYE - 2000.]);
        run(&mut w, &mut l, 5.0, Input { direction: V::X, jump: true, ..Default::default() });
        assert_eq!(w.cell == 2, out, "bank {bank}: cell {} feet {}", w.cell, w.feet);
        if out {
            assert!(w.grounded() && !w.swimming() && w.feet == bank as f64);
        }
    }
}

#[test]
fn shallow_water_is_waded() {
    let mut l = pool(-300, -100, 0);
    let mut w = Walker::new(&l, 0, [2048., 2048., EYE]);
    let mut in_pool = 0;
    for _ in 0..600 {
        w.tick(&mut l, V::X, false, false);
        assert!(!w.swimming());
        if (4608. ..7680.).contains(&w.xy.x) {
            assert!(w.grounded() && w.feet == -300.);
            in_pool += 1;
        }
    }
    assert!(in_pool > 0 && w.cell == 2 && w.grounded(), "walked in, through and up the step");
}

#[test]
fn blocks_portals_are_solid_but_other_portals_are_not() {
    let l = hangar();
    let (mut blocked, mut open) = (0, 0);
    for c in &l.cells {
        for (e, (_, _, nb)) in c.edges.iter().zip(segments(&l, c)) {
            if e.blocks {
                assert!(e.neighbor.is_some() && nb.is_none());
                blocked += 1;
            } else {
                assert_eq!(nb, e.neighbor);
                open += (nb.is_some()) as usize;
            }
        }
    }
    assert!(blocked > 0 && open > 0);
}

#[test]
fn jump_respects_only_solid_ceilings() {
    let mut l = hangar();
    let id = l.spawns[0].cell;
    for mode in [SurfaceMode::Normal, SurfaceMode::Sky] {
        let c = &mut l.cells[id as usize];
        c.ceil_h = 1024;
        c.ceiling.mode = mode;
        let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
        let mut peak: f64 = 0.;
        for i in 0..120 {
            w.tick(&mut l, V::ZERO, i == 0, false);
            peak = peak.max(w.feet);
        }
        assert!(w.grounded);
        assert!(peak > 100.);
        assert_eq!(peak + HEIGHT > U, mode == SurfaceMode::Sky);
    }
}

#[test]
fn lift_carries_rider_and_returns_after_delay() {
    let mut l = hangar();
    let id = l.spawns[0].cell;
    l.cells[id as usize].platform = Some(lift(true));
    let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
    idle(&mut w, &mut l, 90);
    assert_eq!(w.feet, 512.);
    w.place(&l, 54, [8500., 5300., EYE - 2048.]);
    idle(&mut w, &mut l, 120);
    assert_eq!(l.cells[id as usize].floor_h, 512);
    idle(&mut w, &mut l, 150);
    assert_eq!(l.cells[id as usize].floor_h, 0);
}

/// A lift in the spawn cell that only a switch (on the neighbouring cell's wall) or a
/// trigger cell may start.
fn manual_lift(l: &mut Level) -> CellId {
    let id = l.spawns[0].cell;
    l.cells[id as usize].platform = Some(lift(false));
    id
}

#[test]
fn manual_platform_ignores_stepping_and_obeys_switch_and_trigger() {
    let mut l = hangar();
    let id = manual_lift(&mut l);
    let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
    w.rules = Rules::Strict;
    idle(&mut w, &mut l, 120);
    assert_eq!(l.cells[id as usize].floor_h, 0, "standing on it does nothing");
    // A panel on one of its own walls: pressing "use" facing it starts the lift.
    let c = &mut l.cells[id as usize];
    let n = c.edges.len();
    let e = (0..n).find(|&i| c.edges[i].neighbor.is_none()).unwrap();
    c.edges[e].switch = Some(Switch { kind: SwitchKind::Platform, target: id });
    let (a, b) = {
        let c = &l.cells[id as usize];
        (vertex(&l, c.verts[e]), vertex(&l, c.verts[(e + 1) % n]))
    };
    let mid = (a + b) / 2.;
    let mut w = Walker::new(&l, id, [mid.x, mid.y, EYE]);
    w.rules = Rules::Strict;
    // Step in from the wall a little so the walker is inside the cell, then face it.
    let inward = -(b - a).perp().normalize();
    let at = mid + inward * 0.5 * U;
    w.place(&l, id, [at.x, at.y, EYE]);
    let toward = mid - at;
    let input = Input { use_key: true, yaw: Some(toward.y.atan2(toward.x)), ..Default::default() };
    w.tick_input(&mut l, &input);
    idle(&mut w, &mut l, 120);
    assert!(l.cells[id as usize].floor_h > 0, "the switch started the lift");
    // Trigger: entering another cell with a platform_on trigger starts it too.
    let mut l = hangar();
    let id = manual_lift(&mut l);
    let from = (0..l.cells.len() as CellId).find(|&c| c != id && l.cells[c as usize].edges.iter().any(|e| e.neighbor == Some(id))).unwrap();
    l.cells[from as usize].trigger = Some(sl_map::Trigger { effect: TriggerEffect::PlatformOn, target: id });
    let at = cell_centroid(&l, &l.cells[from as usize]);
    let mut w = Walker::new(&l, id, [at.x, at.y, EYE]);
    w.rules = Rules::Strict;
    // Moving into the trigger cell (here by placement) fires it once.
    w.place(&l, from, [at.x, at.y, l.cells[from as usize].floor_h as f64 + EYE]);
    idle(&mut w, &mut l, 120);
    assert!(l.cells[id as usize].floor_h > 0, "the trigger started the lift");
}

#[test]
fn jump_needs_a_fresh_press() {
    let mut l = hangar();
    let id = l.spawns[0].cell;
    let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
    let held = Input { jump: true, ..Default::default() };
    let mut jumps = 0;
    let mut was = true;
    for _ in 0..360 {
        w.tick_input(&mut l, &held);
        let g = w.grounded();
        jumps += (was && !g) as usize;
        was = g;
    }
    assert_eq!(jumps, 1, "holding the key jumps once");
}

#[test]
fn teleporting_into_a_shut_door_opens_it_around_the_player() {
    let mut l = hangar();
    let id = l.spawns[0].cell;
    let dest = 54;
    // Make the destination a door at rest shut: ceiling down on the floor.
    l.cells[dest as usize].ceil_h = l.cells[dest as usize].floor_h + 100;
    l.cells[dest as usize].platform = Some(Platform {
        floor_to: None,
        ceil_to: Some(l.cells[dest as usize].floor_h + 2048),
        speed: 2048,
        is_door: true,
        ..lift(false)
    });
    l.cells[id as usize].teleport = Some(dest);
    let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
    idle(&mut w, &mut l, 240);
    assert_eq!(w.cell, dest);
    let d = &l.cells[dest as usize];
    assert!((d.ceil_h - d.floor_h) as f64 >= HEIGHT, "the door opened: {}", d.ceil_h - d.floor_h);
}

#[test]
fn teleporter_fires_after_a_pause_and_does_not_retrigger() {
    let mut l = hangar();
    let id = l.spawns[0].cell;
    l.cells[id as usize].teleport = Some(54);
    l.cells[54].teleport = Some(id);
    let mut w = Walker::new(&l, id, [1536., 5300., EYE]);
    idle(&mut w, &mut l, 30);
    assert_eq!(w.cell, id, "not yet");
    idle(&mut w, &mut l, 60);
    assert_eq!(w.cell, 54);
    idle(&mut w, &mut l, 120);
    assert_eq!(w.cell, 54, "armed again only after leaving a teleport cell");
}
