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
