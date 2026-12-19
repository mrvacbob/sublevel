//! Writes the procedural orientation-test textures used by `crates/sl-app/testdata/rooms.json`.
//!
//! cargo run -p sl-render --example testtex -- crates/sl-app/testdata/textures
//!
//! Each 64x64 texture is a 2x2 panel grid with seams, an arrow pointing to v = 0 (image top), and a
//! bright marker square in the top-left (u = 0, v = 0) panel so mirroring is visible.
//! `grate.png` has transparent holes for the see-through middle of a portal edge.

const N: usize = 64;

fn write(path: &std::path::Path, px: &[[u8; 4]]) {
    let file = std::fs::File::create(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), N as u32, N as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut w = enc.write_header().unwrap();
    w.write_image_data(bytemuck::cast_slice(px)).unwrap();
}

fn arrow(x: usize, y: usize) -> bool {
    let cx = 31.5f32;
    let dx = (x as f32 - cx).abs();
    let head = (10..24).contains(&y) && dx <= (y as f32 - 10.0) * 0.75 + 0.5;
    let shaft = (24..50).contains(&y) && dx <= 3.0;
    head || shaft
}

fn panel(base: [u8; 3]) -> Vec<[u8; 4]> {
    let shade = |c: [u8; 3], k: f32| -> [u8; 4] {
        let f = |v: u8| (v as f32 * k).clamp(0.0, 255.0) as u8;
        [f(c[0]), f(c[1]), f(c[2]), 255]
    };
    let mut px = vec![[0u8; 4]; N * N];
    for y in 0..N {
        for x in 0..N {
            let (lx, ly) = (x % 32, y % 32);
            let mut k = 1.0;
            // Bevel: light top/left, dark bottom/right edges of each panel.
            if lx == 0 || ly == 0 {
                k = 1.35;
            }
            if lx == 31 || ly == 31 {
                k = 0.45;
            }
            // Rivets.
            if (lx == 4 || lx == 27) && (ly == 4 || ly == 27) {
                k = 0.6;
            }
            // Slight per-panel variation so the grid reads at a distance.
            k *= 1.0 - 0.08 * (((x / 32) + (y / 32)) % 2) as f32;
            let mut c = shade(base, k);
            if (3..12).contains(&x) && (3..12).contains(&y) {
                c = [250, 250, 245, 255];
            }
            if arrow(x, y) {
                c = [20, 20, 24, 255];
            }
            px[y * N + x] = c;
        }
    }
    px
}

fn grate() -> Vec<[u8; 4]> {
    let mut px = vec![[0u8; 4]; N * N];
    for y in 0..N {
        for x in 0..N {
            let bar = x % 16 < 3 || y % 16 < 3 || x == 0 || y == 0;
            let c = if arrow(x, y) {
                [240, 200, 40, 255]
            } else if bar {
                let k = if x % 16 == 0 || y % 16 == 0 { 200 } else { 120 };
                [k, k, (k as f32 * 1.1) as u8, 255]
            } else {
                [0, 0, 0, 0]
            };
            px[y * N + x] = c;
        }
    }
    px
}

fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "crates/sl-app/testdata/textures".into()));
    std::fs::create_dir_all(&dir).unwrap();
    write(&dir.join("panel_orange.png"), &panel([210, 120, 40]));
    write(&dir.join("panel_teal.png"), &panel([50, 140, 140]));
    write(&dir.join("panel_grey.png"), &panel([130, 130, 135]));
    write(&dir.join("grate.png"), &grate());
    println!("wrote test textures to {}", dir.display());
}
