use sl_map::{Level, Severity, UNITS};
use sl_vis::{Camera, render};
use std::{error::Error, fs, path::Path};
const W: u32 = 800;
const H: u32 = 450;
fn save(path: &str, data: &[u8]) -> Result<(), Box<dyn Error>> {
    if let Some(dir) = Path::new(path).parent() {
        fs::create_dir_all(dir)?
    }
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(fs::File::create(path)?), W, H);
    encoder.set_color(png::ColorType::Rgba);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(data)?;
    writer.finish()?;
    Ok(())
}
fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let level = Level::from_json(&fs::read_to_string(
        args.next().ok_or("expected level.json")?,
    )?)?;
    for issue in level.validate() {
        if issue.severity == Severity::Error {
            return Err(format!("{issue:?}").into());
        }
    }
    let spawn = level.spawns.first();
    let mut cell = spawn.map(|s| s.cell);
    let mut pos = spawn.map(|s| {
        let mut p = s.pos.map(|v| v as f32 / UNITS as f32);
        p[2] += level.cells[s.cell as usize].floor_h as f32 / UNITS as f32;
        p
    });
    let mut yaw = spawn.map_or(0., |s| s.yaw);
    let mut pitch = 0.;
    let mut out = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or("missing argument value")?;
        match flag.as_str() {
            "--cell" => cell = Some(value.parse()?),
            "--pos" => {
                pos = Some(
                    value
                        .split(',')
                        .map(str::parse::<f32>)
                        .collect::<Result<Vec<_>, _>>()?
                        .try_into()
                        .map_err(|_| "expected x,y,z")?,
                )
            }
            "--yaw" => yaw = value.parse()?,
            "--pitch" => pitch = value.parse()?,
            "--out" => out = Some(value),
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let out = out.ok_or("missing --out")?;
    let cell = cell.ok_or("no spawn, supply --cell")?;
    if cell as usize >= level.cells.len() {
        return Err("invalid cell".into());
    }
    let camera = Camera {
        cell,
        pos: pos.ok_or("no spawn, supply --pos")?,
        yaw,
        pitch,
        horizontal_fov: std::f32::consts::FRAC_PI_2,
    };
    let frame = render(&level, camera, W, H);
    save(&format!("{out}.png"), &frame.rgba)?;
    let ids: Vec<_> = frame
        .ids
        .into_iter()
        .flat_map(|id| {
            if id == u32::MAX {
                return [0, 0, 0, 255];
            }
            let [_, r, g, b] = id.wrapping_add(1).wrapping_mul(0x9e3779b9).to_le_bytes();
            [r, g, b, 255]
        })
        .collect();
    save(&format!("{out}.ids.png"), &ids)
}
