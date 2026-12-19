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
    let rq = adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
    eprintln!("adapter: {} ({:?}), ray query: {}", info.name, info.backend, if rq { "yes" } else { "no" });
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("sublevel"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits {
                // One texture array holds every material texture.
                max_texture_array_layers: adapter.limits().max_texture_array_layers,
                ..wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits())
            },
            ..Default::default()
        })
        .await
        .map_err(|e| format!("request_device failed: {e}"))?;
    Ok(Gpu { adapter, device, queue })
}
