//! Ray-query acceleration structures for shadow rays (wgpu `EXPERIMENTAL_RAY_QUERY`).
//!
//! Opaque level triangles at rest pose (sky surfaces, see-through portal middles and blended
//! glass are left out, so sunlight passes through sky ceilings and gratings) go into one BLAS
//! per overlap layer, each a TLAS instance with mask bit `1 << layer`. Overlapping ("5D") cells
//! occupy the same coordinates: cells that overlap another get layers 1..=7 (greedy colouring,
//! overlapping cells never share one), all others layer 0, and a cell's shadow rays skip the
//! layers of the cells overlapping it (see [`overlap_layers`]). Imperfect when more than seven
//! layers would be needed or a skipped layer also holds a real occluder elsewhere. Moving
//! platforms keep their rest-pose shadows.

use crate::mesh::{INFO_ALPHA_TEST, INFO_BLEND, INFO_MODE_SHIFT, LevelMesh, MODE_SKY};
use glam::Vec2;
use sl_map::Level;
use wgpu::util::DeviceExt;

/// Per cell: (layer 0..=7, ray mask). Two cells overlap when their footprints intersect with
/// area and their floor..ceiling ranges overlap.
pub fn overlap_layers(level: &Level) -> (Vec<u8>, Vec<u8>) {
    let n = level.cells.len();
    let overlaps = overlaps(level, &|c| (level.cells[c].floor_h, level.cells[c].ceil_h));
    let mut layer = vec![0u8; n];
    for i in 0..n {
        if overlaps[i].is_empty() {
            continue;
        }
        let used: u8 = overlaps[i].iter().filter(|&&j| j < i).fold(0, |m, &j| m | (1 << layer[j]));
        layer[i] = (1..8).find(|&l| used & (1 << l) == 0).unwrap_or(7);
    }
    let mask = (0..n).map(|i| overlaps[i].iter().fold(0xffu8, |m, &j| m & !(1 << layer[j])) | (1 << layer[i])).collect();
    (layer, mask)
}

/// For every cell, the cells it shares space with; `heights` gives a cell's floor and ceiling.
pub(crate) fn overlaps(level: &Level, heights: &dyn Fn(usize) -> (i32, i32)) -> Vec<Vec<usize>> {
    let n = level.cells.len();
    let polys: Vec<Vec<Vec2>> = level
        .cells
        .iter()
        .map(|c| c.verts.iter().map(|&v| level.vertices.get(v as usize).map_or(Vec2::ZERO, |p| Vec2::new(p[0] as f32, p[1] as f32))).collect())
        .collect();
    let bbox: Vec<(Vec2, Vec2)> = polys.iter().map(|p| p.iter().fold((Vec2::splat(f32::MAX), Vec2::splat(f32::MIN)), |(lo, hi), q| (lo.min(*q), hi.max(*q)))).collect();
    // Separating axis test with a tolerance, so cells sharing an edge do not count.
    let separated = |a: &[Vec2], b: &[Vec2]| -> bool {
        for poly in [a, b] {
            let m = poly.len();
            for i in 0..m {
                let e = poly[(i + 1) % m] - poly[i];
                let ax = Vec2::new(-e.y, e.x).normalize_or_zero();
                let (mut a0, mut a1, mut b0, mut b1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
                for p in a {
                    let d = ax.dot(*p);
                    (a0, a1) = (a0.min(d), a1.max(d));
                }
                for p in b {
                    let d = ax.dot(*p);
                    (b0, b1) = (b0.min(d), b1.max(d));
                }
                if a1 <= b0 + 4.0 || b1 <= a0 + 4.0 {
                    return true;
                }
            }
        }
        false
    };
    let mut overlaps: Vec<Vec<usize>> = vec![Vec::new(); n];
    // Sort by x so the pair search stays near linear.
    let mut order: Vec<usize> = (0..n).filter(|&i| polys[i].len() >= 3).collect();
    order.sort_by(|&a, &b| bbox[a].0.x.total_cmp(&bbox[b].0.x));
    for (k, &i) in order.iter().enumerate() {
        for &j in &order[k + 1..] {
            if bbox[j].0.x >= bbox[i].1.x {
                break;
            }
            if bbox[j].0.y >= bbox[i].1.y || bbox[i].0.y >= bbox[j].1.y {
                continue;
            }
            let (ci, cj) = (heights(i), heights(j));
            if ci.0.max(cj.0) >= ci.1.min(cj.1) {
                continue;
            }
            if !separated(&polys[i], &polys[j]) {
                overlaps[i].push(j);
                overlaps[j].push(i);
            }
        }
    }
    overlaps
}

pub struct RayScene {
    pub tlas: wgpu::Tlas,
    _blas: Vec<wgpu::Blas>,
    pub triangles: u32,
    /// Overlap layers with geometry (TLAS instances).
    pub layers: u32,
    pub millis: f64,
    /// For every primitive of every instance, in instance order, the mesh triangle it came from
    /// (index into `LevelMesh::indices` / 3). An instance's custom data is the offset of its
    /// first primitive here.
    pub prim_tris: Vec<u32>,
}

/// Positions and indices of the triangles that should cast shadows, for the cells in `layer`,
/// and the mesh triangle (index into `mesh.indices` / 3) of each.
pub fn shadow_geometry(mesh: &LevelMesh, layers: &[u8], layer: u8) -> (Vec<[f32; 3]>, Vec<u32>, Vec<u32>) {
    let mut pos = Vec::new();
    let mut idx = Vec::new();
    let mut tris = Vec::new();
    let mut remap = vec![u32::MAX; mesh.vertices.len()];
    for (ci, c) in mesh.cells.iter().enumerate() {
        if layers.get(ci).copied().unwrap_or(0) != layer {
            continue;
        }
        for (k, tri) in mesh.indices[c.indices.start as usize..c.indices.end as usize].chunks_exact(3).enumerate() {
            let v = &mesh.vertices[tri[0] as usize];
            let mode = (v.info >> INFO_MODE_SHIFT) & 3;
            if mode == MODE_SKY || v.info & (INFO_ALPHA_TEST | INFO_BLEND) != 0 {
                continue;
            }
            for &i in tri {
                if remap[i as usize] == u32::MAX {
                    remap[i as usize] = pos.len() as u32;
                    pos.push(mesh.vertices[i as usize].pos);
                }
                idx.push(remap[i as usize]);
            }
            tris.push(c.indices.start / 3 + k as u32);
        }
    }
    (pos, idx, tris)
}

/// Build and submit the structures. `None` if the device lacks ray queries or the level has
/// no shadow-casting triangles.
pub fn build(device: &wgpu::Device, queue: &wgpu::Queue, mesh: &LevelMesh, layers: &[u8]) -> Option<RayScene> {
    if !device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        return None;
    }
    let parts = (0..8u8).map(|layer| (layer, shadow_geometry(mesh, layers, layer))).collect();
    build_parts(device, queue, parts)
}

/// Positions, indices and mesh triangles of one layer (see [`shadow_geometry`]).
pub(crate) type LayerGeometry = (Vec<[f32; 3]>, Vec<u32>, Vec<u32>);

/// Acceleration structures from per-layer geometry (layer number is the instance's mask bit).
pub(crate) fn build_parts(device: &wgpu::Device, queue: &wgpu::Queue, geometry: Vec<(u8, LayerGeometry)>) -> Option<RayScene> {
    if !device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        return None;
    }
    let t0 = std::time::Instant::now();
    let limits = device.limits();
    struct Part {
        layer: u8,
        vbuf: wgpu::Buffer,
        ibuf: wgpu::Buffer,
        size: wgpu::BlasTriangleGeometrySizeDescriptor,
        blas: wgpu::Blas,
        first_prim: u32,
    }
    let mut parts = Vec::new();
    let mut triangles = 0u32;
    let mut prim_tris = Vec::new();
    for (layer, (pos, idx, tris)) in geometry {
        if idx.is_empty() {
            continue;
        }
        if (idx.len() / 3) as u32 > limits.max_blas_primitive_count {
            eprintln!("ray query: level too large for the acceleration structure limits; shadows off");
            return None;
        }
        triangles += (idx.len() / 3) as u32;
        let first_prim = prim_tris.len() as u32;
        prim_tris.extend_from_slice(&tris);
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow vertices"),
            contents: bytemuck::cast_slice(&pos),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow indices"),
            contents: bytemuck::cast_slice(&idx),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        });
        let size = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: pos.len() as u32,
            index_format: Some(wgpu::IndexFormat::Uint32),
            index_count: Some(idx.len() as u32),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let blas = device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("level layer"),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
        );
        parts.push(Part { layer, vbuf, ibuf, size, blas, first_prim });
    }
    if parts.is_empty() || limits.max_tlas_instance_count < parts.len() as u32 {
        return None;
    }
    let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: Some("level"),
        max_instances: parts.len() as u32,
        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
    });
    const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    for (k, p) in parts.iter().enumerate() {
        tlas[k] = Some(wgpu::TlasInstance::new(&p.blas, IDENTITY, p.first_prim, 1 << p.layer, 0, wgpu::AccelerationStructureInstanceFlags::empty()));
    }
    let entries: Vec<wgpu::BlasBuildEntry> = parts
        .iter()
        .map(|p| wgpu::BlasBuildEntry {
            blas: &p.blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                size: &p.size,
                vertex_buffer: &p.vbuf,
                first_vertex: 0,
                vertex_stride: 12,
                index_buffer: Some(&p.ibuf),
                first_index: Some(0),
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        })
        .collect();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("acceleration structures") });
    enc.build_acceleration_structures(entries.iter(), std::iter::once(&tlas));
    queue.submit([enc.finish()]);
    let layers_used = parts.len() as u32;
    Some(RayScene { tlas, _blas: parts.into_iter().map(|p| p.blas).collect(), triangles, layers: layers_used, millis: t0.elapsed().as_secs_f64() * 1000.0, prim_tris })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two rooms of overlap.json share coordinates: they land in different layers and each
    /// one's shadow rays skip the other's layer; ordinary cells stay in layer 0.
    #[test]
    fn overlapping_rooms_get_separate_shadow_layers() {
        let level = Level::from_json(include_str!("../../../levels/overlap.json")).unwrap();
        let (layer, mask) = overlap_layers(&level);
        for a in [12usize, 13, 14] {
            for b in [15usize, 16, 17] {
                assert_ne!(layer[a], layer[b], "cells {a} and {b}");
                assert_eq!(mask[a] & (1 << layer[b]), 0, "cell {a} would be shadowed by {b}");
            }
        }
        assert!(layer.iter().filter(|&&l| l == 0).count() > level.cells.len() / 2);
    }
}
