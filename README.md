# Sublevel

A small portal-cell 3D engine in Rust and wgpu, with a level viewer you can walk around in.

Levels are made of convex floor cells joined by portals, and rooms may overlap in space (two
rooms can occupy the same volume as long as you cannot see one from the other). The engine has
its own JSON level format, described in `crates/sl-map/src/lib.rs`, and three small original
levels in `levels/`.

It can also convert Marathon-format map and shapes files (Marathon 1, 2, Infinity and Aleph One
scenarios) that you already have on disk into its own format, so you can walk around them. No
game data is included or downloaded.

It is a viewer, not a game: there are no enemies, weapons, items or sound.

## What it does

- **Rendering:** portal visibility, textures, sky panoramas, liquids and see-through surfaces,
  billboard props, bloom, HDR output where the display offers it.
- **Three light modes:**
  - *authored*: the per-surface light levels stored in the level.
  - *inferred*: light sources guessed from the level (lamp textures, bright surfaces, sky
    openings), with ray-traced shadows and a bounce.
  - *traced*: path-traced, with those sources as the only light.

  Inferred and traced need hardware ray queries; authored does not.
- **Movement:** walking, running, jumping, swimming, fly mode, doors, lifts and switches.
- **Map:** an overlay or full-screen map that fills in as you explore.
- **Importer:** geometry, textures, lights, liquids, platforms and scenery sprites. Optional 4x
  texture upscaling with guessed material types, normal maps and glow masks.

Developed and run only on macOS (Apple silicon, Metal). Other platforms are untried.

## Running

```sh
cargo run --release -p sl-app -- levels/hangar.json
```

Importing a scenario you own, then opening one of its levels:

```sh
cargo run --release -p sl-import -- path/to/Map.sceA --all --shapes path/to/Shapes.shpA \
    --out import-cache/name --enhance
cargo run --release -p sl-app -- import-cache/name/000_level_name.json
```

Imported levels are for looking around. Scripted events and many triggers do not work, so some
levels cannot be finished.

## Keys

- **Move:** WASD and mouse, Shift run, Space jump or swim up, C or Q dive, E use, F walk/fly,
  R strict or relaxed door and lift rules.
- **Map:** M off / overlay / full screen, I heading-up or north-up, `-` and `=` zoom.
- **Light:** J authored / inferred / traced, U shadows, Y ambient occlusion, `/` camera fill,
  `.` light carried by the player, `,` sky light.
- **Look:** B light bands, N bloom, G distance desaturation, T textures, L glow, Z materials,
  V props, O see-through pass, X texture set (original / upscaled).
- **Other:** F12 saves a screenshot with albedo, emissive, normal, depth and cell-ID images;
  P prints the command line that reproduces the current view as a screenshot.

`crates/sl-app/src/main.rs` lists the command-line flags, including `--screenshot out.png`.

## Layout

- `sl-map`: level format, JSON reading and writing, validation
- `sl-vis`: portal visibility
- `sl-render`: renderer and shaders
- `sl-sim`: movement, collision, platforms, switches
- `sl-app`: window and input
- `sl-import`: the importer
- `sl-tools`: level generators and a validator

## How it was made

Almost all of the code was written by AI coding agents (Claude, Codex, Gemini) working from a
person's direction and review by eye. `AGENTS.md` holds the instructions they work to.

## Licence

MIT (see `LICENSE`), except the importer, `crates/sl-import`, which is GPL-3.0-or-later (see
`crates/sl-import/LICENSE`). The importer's knowledge of the Marathon file formats came from
reading the source of [Aleph One](https://alephone.lhowon.org/), which is under that licence.
No other crate depends on the importer.
