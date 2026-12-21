//! Adapter/device setup shared by the window and screenshot paths. Async so a web build can await
//! it; native callers block on it once at startup.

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
        // Inferred lights read four storage buffers in the fragment shader.
        max_storage_buffers_per_shader_stage: al.max_storage_buffers_per_shader_stage.min(8),
        max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
        ..wgpu::Limits::downlevel_webgl2_defaults().using_resolution(al.clone())
    };
    if rq {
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
