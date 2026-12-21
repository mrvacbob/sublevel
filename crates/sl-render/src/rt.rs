//! Ray-query acceleration structure for shadow rays (wgpu `EXPERIMENTAL_RAY_QUERY`).
//!
//! One BLAS holds every opaque level triangle at rest pose (sky surfaces, see-through portal
//! middles and blended glass are left out, so sunlight passes through sky ceilings and
//! gratings); one TLAS holds it untransformed. Overlapping ("5D") cells share coordinates, so a
//! single structure lets one room's walls shadow another occupying the same space: wrong on
//! overlap levels, accepted for the prototype. Moving platforms keep their rest-pose shadows.

use crate::mesh::{INFO_ALPHA_TEST, INFO_BLEND, INFO_MODE_SHIFT, LevelMesh, MODE_SKY};
use wgpu::util::DeviceExt;

pub struct RayScene {
    pub tlas: wgpu::Tlas,
    _blas: wgpu::Blas,
    pub triangles: u32,
    pub millis: f64,
}

/// Positions and indices of the triangles that should cast shadows.
pub fn shadow_geometry(mesh: &LevelMesh) -> (Vec<[f32; 3]>, Vec<u32>) {
    let mut pos = Vec::new();
    let mut idx = Vec::new();
    let mut remap = vec![u32::MAX; mesh.vertices.len()];
    for c in &mesh.cells {
        for tri in mesh.indices[c.indices.start as usize..c.indices.end as usize].chunks_exact(3) {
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
        }
    }
    (pos, idx)
}

/// Build and submit the structures. `None` if the device lacks ray queries or the level has
/// no shadow-casting triangles.
pub fn build(device: &wgpu::Device, queue: &wgpu::Queue, mesh: &LevelMesh) -> Option<RayScene> {
    if !device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        return None;
    }
    let t0 = std::time::Instant::now();
    let (pos, idx) = shadow_geometry(mesh);
    if idx.is_empty() {
        return None;
    }
    let limits = device.limits();
    if (idx.len() / 3) as u32 > limits.max_blas_primitive_count || limits.max_tlas_instance_count < 1 {
        eprintln!("ray query: level too large for the acceleration structure limits; shadows off");
        return None;
    }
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
            label: Some("level"),
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        },
        wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
    );
    let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: Some("level"),
        max_instances: 1,
        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
    });
    tlas[0] = Some(wgpu::TlasInstance::new(&blas, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 0, 0xff, 0, wgpu::AccelerationStructureInstanceFlags::empty()));
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("acceleration structures") });
    enc.build_acceleration_structures(
        std::iter::once(&wgpu::BlasBuildEntry {
            blas: &blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                size: &size,
                vertex_buffer: &vbuf,
                first_vertex: 0,
                vertex_stride: 12,
                index_buffer: Some(&ibuf),
                first_index: Some(0),
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        }),
        std::iter::once(&tlas),
    );
    queue.submit([enc.finish()]);
    Some(RayScene { tlas, _blas: blas, triangles: (idx.len() / 3) as u32, millis: t0.elapsed().as_secs_f64() * 1000.0 })
}
