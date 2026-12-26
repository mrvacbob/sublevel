//! Adapter/device setup shared by the window and screenshot paths (async so a web build can await
//! it; native callers block on it once at startup), and the offscreen rendering and readback
//! shared by screenshots and capture sets.

use sl_render::{DrawCell, Renderer};

use crate::Pose;

pub struct Gpu {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

pub async fn init(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Gpu, String> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: surface,
            ..Default::default()
        })
        .await
        .map_err(|e| format!("no suitable GPU adapter: {e}"))?;
    let info = adapter.get_info();
    // Ray queries (shadows for inferred lights) unless SL_NO_RAY_QUERY is set.
    let rq = adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) && std::env::var_os("SL_NO_RAY_QUERY").is_none();
    eprintln!("adapter: {} ({:?}), ray query: {}", info.name, info.backend, if rq { "yes" } else { "no" });
    let al = adapter.limits();
    let mut limits = wgpu::Limits {
        // One texture array holds every material texture.
        max_texture_array_layers: al.max_texture_array_layers,
        // Inferred lights read up to seven storage buffers in the fragment shader.
        max_storage_buffers_per_shader_stage: al.max_storage_buffers_per_shader_stage.min(8),
        max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
        // Ray-traced lighting updates its lightmap in a compute pass.
        max_compute_workgroup_size_x: al.max_compute_workgroup_size_x,
        max_compute_workgroup_size_y: al.max_compute_workgroup_size_y,
        max_compute_workgroup_size_z: al.max_compute_workgroup_size_z,
        max_compute_invocations_per_workgroup: al.max_compute_invocations_per_workgroup,
        max_compute_workgroups_per_dimension: al.max_compute_workgroups_per_dimension,
        max_compute_workgroup_storage_size: al.max_compute_workgroup_storage_size,
        ..wgpu::Limits::downlevel_webgl2_defaults().using_resolution(al.clone())
    };
    if rq {
        // Path-traced lighting: a four-target G-buffer and compute passes writing textures.
        limits.max_storage_textures_per_shader_stage = al.max_storage_textures_per_shader_stage.min(4);
        limits.max_color_attachment_bytes_per_sample = al.max_color_attachment_bytes_per_sample.min(64);
        limits.max_color_attachments = al.max_color_attachments.min(8);
        limits.max_blas_primitive_count = al.max_blas_primitive_count;
        limits.max_blas_geometry_count = al.max_blas_geometry_count;
        limits.max_tlas_instance_count = al.max_tlas_instance_count;
        limits.max_acceleration_structures_per_shader_stage = al.max_acceleration_structures_per_shader_stage;
        limits.max_buffers_and_acceleration_structures_per_shader_stage = al.max_buffers_and_acceleration_structures_per_shader_stage;
    }
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("sublevel"),
            required_features: if rq { wgpu::Features::EXPERIMENTAL_RAY_QUERY } else { wgpu::Features::empty() },
            required_limits: limits,
            // SAFETY: only ray queries are used from the experimental set, for shadow rays.
            experimental_features: if rq { unsafe { wgpu::ExperimentalFeatures::enabled() } } else { wgpu::ExperimentalFeatures::disabled() },
            ..Default::default()
        })
        .await
        .map_err(|e| format!("request_device failed: {e}"))?;
    Ok(Gpu { adapter, device, queue })
}

/// A device without a window.
pub fn headless() -> Result<Gpu, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    pollster::block_on(init(instance, None))
}

/// A `w`x`h` 2D render target.
pub fn target(device: &wgpu::Device, label: &str, (w, h): (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// Render `cells` as seen from `pose` into `view` and submit, without waiting.
pub fn draw_frame(g: &Gpu, renderer: &mut Renderer, view: &wgpu::TextureView, size: (u32, u32), pose: &Pose, cells: &[DrawCell]) {
    let mut enc = g.device.create_command_encoder(&Default::default());
    renderer.render(&g.device, &g.queue, &mut enc, view, size, &pose.camera(), cells);
    g.queue.submit([enc.finish()]);
}

/// Wait for the GPU to finish what has been submitted.
pub fn wait(device: &wgpu::Device) -> Result<(), String> {
    device.poll(wgpu::PollType::wait_indefinitely()).map(drop).map_err(|e| format!("poll: {e}"))
}

/// Copy `tex` (one mip, `bpp` bytes per texel) to the CPU without row padding, waiting for the GPU.
pub fn read_texture(g: &Gpu, tex: &wgpu::Texture, (w, h): (u32, u32), bpp: u32) -> Result<Vec<u8>, String> {
    let row = (w * bpp).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    g.queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buf.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = tx.send(r);
    });
    wait(&g.device)?;
    rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map: {e}"))?;
    let mut out = Vec::with_capacity((w * h * bpp) as usize);
    {
        let data = buf.get_mapped_range(..).map_err(|e| format!("mapped range: {e}"))?;
        for y in 0..h {
            let s = (y * row) as usize;
            out.extend_from_slice(&data[s..s + (w * bpp) as usize]);
        }
    }
    buf.unmap();
    Ok(out)
}
