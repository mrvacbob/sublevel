# Sublevel

An original portal-cell shooter engine in Rust: convex floor cells joined by portals, rooms may
overlap. Own name, own format, own levels and art. `crates/sl-map/src/lib.rs` is the format spec.

## Crates and owners
- `sl-map` format types, JSON io, validation
- `sl-vis` portal visibility (CPU), capture of colour + cell-ID images
- `sl-render` wgpu/WGSL renderer; `sl-app` window, input, fly/walk camera
- `sl-sim` movement and collision (later)
- `sl-import` converts map/texture files the user already has on disk into the native format.
  Output goes to `import-cache/` (git-ignored). Never commit, bundle or download third-party game data.
- `sl-tools` level generators and CLI utilities; native levels live in `levels/*.json`

## Working rules
- Stay inside the crate(s) you were assigned. Need a format change? Say so in your report rather
  than editing `sl-map` types yourself (additive helper functions in your own crate are fine).
- Shared dependency versions go in the root `[workspace.dependencies]`; only add lines, don't reorder.
- `cargo build --workspace` and `cargo test --workspace` must pass before you report done.
- Commit on your own branch with a short message. Don't push, don't merge.

## Tests: keep it relaxed
- Test invariants, not pixels: valid indices, reciprocal portals, no leaks, expected cells visible.
- Image checks are loose (coverage / cell-ID overlap within a few percent). No golden-pixel diffs.
- A handful of tests per crate. Don't add more without a bug that motivates it.
- Captures are for a human to look at first, assertions second.

## Reports
End with: what works, what you looked at to check it, what's stubbed, any format change requests.

## Look (art direction)
- High contrast, HDR output where the display supports it, SDR tonemap as fallback.
- Foreground pops: interactive things get bright, saturated, cel-painted colour with a warm yellow key and hard 2-3 band shading.
- Background recedes: architecture is dimmer and less saturated, more so with distance.
- Dark areas use quantized light falloff: visible stepped bands, not a smooth gradient to black.
- Unusually bright areas may also step: quantized bands above the normal range, extending into HDR headroom.

## Texture contract
- `Material.texture` is a path relative to the level JSON's directory, e.g. `textures/tex_c17_b5.png` (sRGB PNG, may have alpha).
- One texture repeat spans one world unit (1024 map units). Floors/ceilings: uv = (x, y) / 1024 + offset / 1024.
  Walls: u runs left to right as seen from inside the cell (from the edge's second vertex toward its first, since cells
  wind counter-clockwise), v runs downward from the top of that wall piece; then add offset / 1024. Texture files are
  stored upright and unmirrored, so lettering reads correctly both in an image viewer and in the world.
- Sky (`SurfaceMode::Sky`) ignores surface uv: the texture is a panorama looked up by view direction, also stored
  upright and unmirrored (sky at the top, ground at the bottom). u increases as the view turns right (clockwise seen
  from above) and the image repeats a few times around the horizon; v runs down, centred on the horizon.
- A missing or unreadable texture falls back to `Material.color`.
- `Material.glow` (optional) is a glow mask PNG, path relative to the level JSON like `texture`, same size and uv layout
  as the texture: grayscale, or RGBA read as max(r, g, b) times alpha. Masked texels are self-lit (lamps, screens): the
  renderer adds emissive at about 2x their albedo, outside light banding and distance dimming, so they bloom. sl-import
  writes `<name>_glow.png` masks automatically for textures with lamp-like blobs; skies never get one.
- Optional `Material.kind` / `roughness` / `metalness` / `normal` (all may be absent): kind is one of `bare_metal`,
  `painted_metal`, `stone`, `concrete`, `organic`, `glass`, `liquid`, `screen`, `other`; `normal` is a tangent-space
  normal map PNG (OpenGL convention: red +u, green up the image, blue out; any size, same uv layout as the texture).
  `sl-import --enhance` writes 4x-upscaled textures to `textures_enh/` (normal maps `<name>_n.png`) and points
  materials there; the original exports stay in `textures/`, and the viewer can switch sets at run time.
