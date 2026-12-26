//! Sublevel native map format. These types *are* the format spec (v1).
//!
//! Conventions
//! - Horizontal coordinates and heights are integers, `UNITS` (1024) per world unit.
//!   One world unit is roughly a tall doorway's half-height; a player is ~0.8 WU tall.
//! - +X right, +Y forward on the map plane, heights go up. Renderers map (x, y, h) -> (x, h, -y)
//!   or whatever they like, but the map itself is 2D + heights.
//! - A level is a set of convex cells. Cell vertices wind counter-clockwise seen from above.
//!   Edge `i` of a cell runs from `verts[i]` to `verts[(i + 1) % n]`.
//! - Cells may overlap in XY, and even in XYZ. Space is defined by connectivity through
//!   portals, never by position alone. Anything positioned in the world carries a `CellId`.
//! - Operation: platforms with `auto` (default) run when stepped on or approached. Others are started
//!   by a wall [`Switch`] on an edge, a [`Trigger`] cell, a [`Platform::channel`] shared with a
//!   `Channel` switch, or by a neighbour's [`Platform::chain`]. Lights flip the same way.
//! - `fixtures` (point lights) and `props` (billboard decoration) are optional lists; absent means none.
//! - On-disk form is JSON via serde (`Level::from_json` / `to_json`). Unknown fields are
//!   rejected so typos surface early; additions bump `FORMAT_VERSION`.

use serde::{Deserialize, Serialize};

pub const FORMAT_VERSION: u32 = 1;
pub const UNITS: i32 = 1024;

pub type CellId = u32;
pub type VertexId = u32;
pub type MaterialId = u32;
pub type LightId = u32;
pub type MediumId = u32;

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Level {
    pub version: u32,
    pub name: String,
    pub vertices: Vec<[i32; 2]>,
    pub cells: Vec<Cell>,
    #[serde(default)]
    pub materials: Vec<Material>,
    #[serde(default)]
    pub lights: Vec<Light>,
    #[serde(default)]
    pub media: Vec<Medium>,
    #[serde(default)]
    pub spawns: Vec<Spawn>,
    /// Point light sources placed in the world (lamps, torches, glowing things) that are not
    /// themselves emissive surfaces. Optional; a renderer may ignore them or use them to place
    /// real lights. See [`Fixture`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fixtures: Vec<Fixture>,
    /// Free-standing decoration (scenery sprites) for a renderer to draw as billboards. Optional
    /// and purely visual; collision does not use them. See [`Prop`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub props: Vec<Prop>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    /// Convex, counter-clockwise, 3..=8 vertices.
    pub verts: Vec<VertexId>,
    /// One per vertex; `edges[i]` is the edge leaving `verts[i]`.
    pub edges: Vec<Edge>,
    pub floor_h: i32,
    pub ceil_h: i32,
    pub floor: Surface,
    pub ceiling: Surface,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub medium: Option<MediumId>,
    /// A moving floor and/or ceiling (door, lift). `floor_h`/`ceil_h` hold the rest state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<Platform>,
    /// Teleporter: standing in this cell moves the player to the centre of the destination cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teleport: Option<CellId>,
    /// Trigger cell: when the player enters it, something else switches on or off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger: Option<Trigger>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

/// What entering a trigger cell does. Fires once per entry, not while standing in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trigger {
    pub effect: TriggerEffect,
    /// A [`CellId`] (a cell with a `platform`) for the platform effects, a [`LightId`] for the
    /// light effects.
    pub target: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerEffect {
    /// Start the target platform (a door opens, a lift runs).
    PlatformOn,
    /// Stop it: a door closes, a lift returns to rest.
    PlatformOff,
    LightOn,
    LightOff,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edge {
    /// The cell across this edge, if it is a portal. The neighbour must list a matching
    /// reversed edge pointing back. `None` is a solid wall. What can be seen or walked through
    /// is the shared vertical opening of the two cells, see [`Cell::opening`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neighbor: Option<CellId>,
    /// Solid edge: the whole wall. Portal edge: an optional see-through middle (grating, glass).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall: Option<Surface>,
    /// Portal edge: wall between this cell's ceiling and a lower neighbour ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<Surface>,
    /// Portal edge: wall between this cell's floor and a higher neighbour floor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<Surface>,
    /// A panel on this face of the wall (the face seen from inside this cell). The player
    /// operates it by pressing "use" within reach while facing it, or by walking up to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch: Option<Switch>,
    /// Portal edge only: you can see (and shoot) through it but not walk through it, like an
    /// observation window or a forcefield line. Collision treats it as a solid wall; visibility
    /// and rendering still treat it as a portal. Absent/false: an ordinary open portal.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub blocks: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Switch {
    pub kind: SwitchKind,
    /// `Platform`: a [`CellId`] of a cell with a `platform`. `Light`: a [`LightId`].
    /// `Channel`: the channel number (non-zero), see [`Platform::channel`] and [`Light::channel`].
    /// Other kinds: unused, 0.
    #[serde(default)]
    pub target: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwitchKind {
    /// Toggles one platform.
    Platform,
    /// Toggles one light.
    Light,
    /// Toggles every platform and light that carries the channel number.
    Channel,
    /// A terminal. Tagged only; nothing happens yet.
    Terminal,
    /// A health or oxygen recharger. Tagged only.
    Recharger,
    /// Any other panel (pattern buffer, unknown). Tagged only.
    Other,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Surface {
    pub material: MaterialId,
    /// Texture origin offset in map units.
    #[serde(default)]
    pub offset: [i32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<LightId>,
    #[serde(default)]
    pub mode: SurfaceMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceMode {
    #[default]
    Normal,
    /// Drawn as sky/backdrop, ignoring perspective.
    Sky,
    /// Texture scrolls or wobbles; renderer's choice of how.
    Animated,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub name: String,
    /// Fallback flat colour, linear RGB 0..1. Always present so maps render with no textures.
    pub color: [f32; 3],
    /// Path or cache key of an albedo texture, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture: Option<String>,
    /// Linear RGB radiance multiplier; non-zero makes the surface an emitter.
    #[serde(default)]
    pub emissive: [f32; 3],
    /// Optional glow mask for `texture`: a PNG path relative to the level JSON's directory, same
    /// size and uv layout as the texture. Grayscale, or RGBA where the mask is max(r, g, b)
    /// times alpha. Masked texels self-illuminate (lamps, screens): the renderer adds emissive
    /// proportional to their albedo, unaffected by surface light, and they feed bloom.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glow: Option<String>,
    /// Optional material type hint for shading, one of `bare_metal`, `painted_metal`, `stone`,
    /// `concrete`, `organic`, `glass`, `liquid`, `screen` (screens and lamps), `other`. Unknown
    /// values are treated as `other`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Optional surface roughness 0 (mirror) ..1 (chalk). Drives highlight size and strength.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f32>,
    /// Optional metalness 0..1: metals tint their highlight by the albedo and get less diffuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metalness: Option<f32>,
    /// Optional tangent-space normal map for `texture`: a PNG path relative to the level JSON's
    /// directory, same uv layout as the texture (any size). OpenGL convention: red is +u
    /// (rightward in the image), green is up in the image (-v), blue points out of the surface;
    /// alpha, if present, is a height map (unused by the renderer so far).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    /// Authored brightness 0..1 at rest. A composition control, not a physical quantity.
    pub intensity: f32,
    #[serde(default = "white")]
    pub color: [f32; 3],
    /// Optional animation between `intensity` and `alt_intensity`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim: Option<LightAnim>,
    /// Channel number (0 = none): a `Channel` switch with the same number flips this light.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub channel: u32,
    /// Intensity after a flip (light switch, trigger or channel); flipping again restores
    /// `intensity`. Absent: flipping goes to 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flip_to: Option<f32>,
    /// The light starts in its off state, so the first flip turns it on. `intensity` and `anim`
    /// describe the look as loaded.
    #[serde(default, skip_serializing_if = "is_false")]
    pub starts_off: bool,
}

fn is_zero(v: &u32) -> bool {
    *v == 0
}
fn is_false(v: &bool) -> bool {
    !*v
}
fn is_true(v: &bool) -> bool {
    *v
}
fn yes() -> bool {
    true
}

fn white() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightAnim {
    pub kind: LightAnimKind,
    pub alt_intensity: f32,
    /// Seconds for one full cycle.
    pub period: f32,
    #[serde(default)]
    pub phase: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightAnimKind {
    Smooth,
    Blink,
    Flicker,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Medium {
    pub kind: String,
    /// Surface height in map units.
    pub height: i32,
    pub color: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<MaterialId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Platform {
    /// Floor travels between `floor_h` (rest) and this, if set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor_to: Option<i32>,
    /// Ceiling travels between `ceil_h` (rest) and this, if set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ceil_to: Option<i32>,
    /// Map units per second.
    pub speed: i32,
    #[serde(default)]
    pub is_door: bool,
    /// Stepping on or walking up to it operates it by itself (the common door or lift).
    /// When false only switches, triggers, its channel and chaining operate it.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub auto: bool,
    /// Runs one cycle at level start without anyone touching it.
    #[serde(default, skip_serializing_if = "is_false")]
    pub start_active: bool,
    /// Channel number (0 = none), see [`SwitchKind::Channel`].
    #[serde(default, skip_serializing_if = "is_zero")]
    pub channel: u32,
    /// When it starts moving it also starts the platforms in cells next to it.
    #[serde(default, skip_serializing_if = "is_false")]
    pub chain: bool,
    /// Works once: the first time it is started it goes out (door open, lift up) and stays.
    #[serde(default, skip_serializing_if = "is_false")]
    pub once: bool,
    /// Starting or stopping it flips the light on its floor or ceiling surface.
    #[serde(default, skip_serializing_if = "is_false")]
    pub drives_light: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spawn {
    pub kind: String,
    pub cell: CellId,
    /// `[x, y, h]` in map units. `h` is the height of the feet above the cell's `floor_h`
    /// (0 = standing on the floor), not an absolute height and not eye height.
    pub pos: [i32; 3],
    /// Radians, 0 faces +X, increasing toward +Y.
    #[serde(default)]
    pub yaw: f32,
}

/// A light fixture: a small glowing object at a point. The glowing part is the fixture itself,
/// so a renderer should not let the fixture's own geometry shadow its light.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fixture {
    pub cell: CellId,
    /// `[x, y, h]` in map units, same convention as [`Spawn::pos`]: `h` is the height above the
    /// cell's `floor_h` (so a ceiling lamp has `h` close to `ceil_h - floor_h`). This is the
    /// centre of the glowing part. The point lies inside the cell horizontally; vertically it
    /// should lie between floor and ceiling (the validator warns otherwise).
    pub pos: [i32; 3],
    /// Our own generic names: `ceiling_lamp` (hangs from the ceiling), `floor_lamp` (stands on
    /// the floor), `torch`, `brazier` (open flame), `glow` (any other self-lit thing: screens,
    /// crystals, alien growths). Unknown names are treated as `glow`.
    pub kind: String,
    /// Linear RGB of the emitted light, 0..1 per channel (hue and saturation matter, not
    /// brightness: that is `intensity`).
    pub color: [f32; 3],
    /// Relative strength; 1.0 is an ordinary lamp.
    pub intensity: f32,
    /// Physical radius of the glowing part in world units (1 world unit = [`UNITS`] map units).
    pub radius: f32,
    /// The authored light this fixture should animate with (flicker, switch, blink), if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<LightId>,
}

/// A decorative object drawn as a camera-facing billboard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prop {
    pub cell: CellId,
    /// `[x, y, h]` in map units, same convention as [`Spawn::pos`]: the sprite's origin (for
    /// objects standing on the floor, where its feet are).
    pub pos: [i32; 3],
    /// Radians, 0 faces +X, increasing toward +Y (as [`Spawn::yaw`]).
    #[serde(default)]
    pub facing: f32,
    /// Path of an RGBA PNG relative to the level JSON's directory, e.g. `sprites/scn_c22_s5.png`.
    /// Upright and unmirrored; alpha marks the cut-out. Absent: no picture is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sprite: Option<String>,
    /// Where the picture sits relative to `pos`, in world units: `[left, right, bottom, top]`
    /// (left is negative when it extends to the viewer's left; `bottom` may be below `pos`).
    /// Absent: the renderer picks a size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extent: Option<[f32; 4]>,
}

impl Level {
    pub fn from_json(s: &str) -> Result<Level, serde_json::Error> {
        serde_json::from_str(s)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("level serialises")
    }

    /// The end points of edge `i` of `cell`, in winding order. Panics on an index out of range, which
    /// a level that passed validation does not have.
    pub fn edge_points(&self, cell: &Cell, i: usize) -> ([i32; 2], [i32; 2]) {
        let point = |k: usize| self.vertices[cell.verts[k % cell.verts.len()] as usize];
        (point(i), point(i + 1))
    }
}

impl Cell {
    /// The shared vertical opening `(lo, hi)` of this cell and the neighbour across a portal:
    /// the higher floor to the lower ceiling. Empty (`hi <= lo`) means the portal is closed,
    /// e.g. a door at rest or a step taller than the neighbour's headroom.
    pub fn opening(&self, neighbor: &Cell) -> (i32, i32) {
        (self.floor_h.max(neighbor.floor_h), self.ceil_h.min(neighbor.ceil_h))
    }
}

mod validate;
pub use validate::{Issue, Severity, cell_contains};

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> Level {
        let mut l = Level { version: FORMAT_VERSION, name: "t".into(), ..Default::default() };
        l.vertices = vec![[0, 0], [2048, 0], [2048, 2048], [0, 2048]];
        let s = Surface { material: 0, offset: [0; 2], light: None, mode: SurfaceMode::Normal };
        l.cells.push(Cell {
            verts: vec![0, 1, 2, 3],
            edges: vec![Edge::default(); 4],
            floor_h: 0,
            ceil_h: 2048,
            floor: s.clone(),
            ceiling: s,
            medium: None,
            platform: None,
            teleport: None,
            trigger: None,
            tags: vec![],
        });
        l.materials.push(Material::default());
        l
    }

    #[test]
    fn fixtures_and_props_round_trip_and_old_json_loads() {
        let mut l = square();
        // No fixtures or props: neither key is written, so old readers and files are unaffected.
        let plain = l.to_json();
        assert!(!plain.contains("fixtures") && !plain.contains("props"));
        assert_eq!(Level::from_json(&plain).unwrap(), l);
        l.fixtures.push(Fixture { cell: 0, pos: [1024, 1024, 1800], kind: "ceiling_lamp".into(), color: [1.0, 0.9, 0.7], intensity: 1.0, radius: 0.1, light: None });
        l.props.push(Prop { cell: 0, pos: [100, 100, 0], facing: 0.5, sprite: Some("sprites/a.png".into()), extent: Some([-0.1, 0.1, 0.0, 0.4]) });
        let back = Level::from_json(&l.to_json()).unwrap();
        assert_eq!(back, l);
        assert!(l.validate().iter().all(|i| !i.message.contains("fixture") && !i.message.contains("prop")));
    }

    #[test]
    fn validator_checks_fixtures() {
        let mut l = square();
        let f = Fixture { cell: 0, pos: [1024, 1024, 1024], kind: "glow".into(), color: [1.0; 3], intensity: 1.0, radius: 0.1, light: None };
        l.fixtures.push(Fixture { cell: 7, ..f.clone() }); // bad cell: error
        l.fixtures.push(Fixture { pos: [1024, 1024, 5000], ..f.clone() }); // above the ceiling: warning
        l.fixtures.push(Fixture { intensity: f32::NAN, ..f });
        let issues: Vec<_> = l.validate().into_iter().filter(|i| i.message.contains("fixture")).collect();
        let errors = issues.iter().filter(|i| i.severity == Severity::Error).count();
        let warnings = issues.iter().filter(|i| i.severity == Severity::Warning).count();
        assert_eq!((errors, warnings), (2, 1), "{issues:?}");
    }
}
