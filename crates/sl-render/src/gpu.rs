//! Shorthands for wgpu descriptors, shared by the passes.

use wgpu::BufferBindingType::{Storage, Uniform};
use wgpu::util::DeviceExt;

use crate::DEPTH_FORMAT;

pub(crate) const FRAGMENT: wgpu::ShaderStages = wgpu::ShaderStages::FRAGMENT;
pub(crate) const COMPUTE: wgpu::ShaderStages = wgpu::ShaderStages::COMPUTE;

pub(crate) const D2: wgpu::TextureViewDimension = wgpu::TextureViewDimension::D2;
pub(crate) const D2_ARRAY: wgpu::TextureViewDimension = wgpu::TextureViewDimension::D2Array;
/// Sample types: float with and without filtering, integers.
pub(crate) const FILTERED: wgpu::TextureSampleType = wgpu::TextureSampleType::Float { filterable: true };
pub(crate) const UNFILTERED: wgpu::TextureSampleType = wgpu::TextureSampleType::Float { filterable: false };
pub(crate) const UINT: wgpu::TextureSampleType = wgpu::TextureSampleType::Uint;

/// Usage of a uniform buffer rewritten with `Queue::write_buffer`.
pub(crate) const UNIFORM_DST: wgpu::BufferUsages = wgpu::BufferUsages::UNIFORM.union(wgpu::BufferUsages::COPY_DST);
pub(crate) const STORAGE_DST: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST);

/// Colour over what is there, by alpha; the target's alpha stays.
pub(crate) const ALPHA_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
    alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
};

pub(crate) fn layout_entry(binding: u32, visibility: wgpu::ShaderStages, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None }
}

pub(crate) fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    layout_entry(binding, visibility, wgpu::BindingType::Buffer { ty: Uniform, has_dynamic_offset: false, min_binding_size: None })
}

/// Records of `size` bytes in one uniform buffer, picked by dynamic offset (see [`bind_record`]).
pub(crate) fn record_entry(binding: u32, visibility: wgpu::ShaderStages, size: u64) -> wgpu::BindGroupLayoutEntry {
    layout_entry(binding, visibility, wgpu::BindingType::Buffer { ty: Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(size) })
}

pub(crate) fn storage_entry(binding: u32, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    layout_entry(binding, visibility, wgpu::BindingType::Buffer { ty: Storage { read_only }, has_dynamic_offset: false, min_binding_size: None })
}

pub(crate) fn texture_entry(binding: u32, visibility: wgpu::ShaderStages, sample_type: wgpu::TextureSampleType, view_dimension: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    layout_entry(binding, visibility, wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false })
}

pub(crate) fn sampler_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    layout_entry(binding, visibility, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering))
}

pub(crate) fn rays_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    layout_entry(binding, visibility, wgpu::BindingType::AccelerationStructure { vertex_return: false })
}

pub(crate) fn bind_group_layout(device: &wgpu::Device, label: &str, entries: &[wgpu::BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
}

pub(crate) fn bind_group(device: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries })
}

pub(crate) fn color_target(format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>) -> Option<wgpu::ColorTargetState> {
    Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })
}

/// What differs between render pipelines.
pub(crate) struct PipelineDesc<'a> {
    pub(crate) label: &'a str,
    pub(crate) layout: &'a wgpu::PipelineLayout,
    pub(crate) shader: &'a wgpu::ShaderModule,
    pub(crate) vs: &'a str,
    pub(crate) fs: &'a str,
    pub(crate) buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    pub(crate) cull_mode: Option<wgpu::Face>,
    /// With a depth buffer: whether to write it, and the test.
    pub(crate) depth: Option<(bool, wgpu::CompareFunction)>,
    pub(crate) targets: &'a [Option<wgpu::ColorTargetState>],
}

impl PipelineDesc<'_> {
    pub(crate) fn create(&self, device: &wgpu::Device) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(self.label),
            layout: Some(self.layout),
            vertex: wgpu::VertexState { module: self.shader, entry_point: Some(self.vs), compilation_options: Default::default(), buffers: self.buffers },
            primitive: wgpu::PrimitiveState { cull_mode: self.cull_mode, ..Default::default() },
            depth_stencil: self.depth.map(|(write, compare)| wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(write),
                depth_compare: Some(compare),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: self.shader, entry_point: Some(self.fs), compilation_options: Default::default(), targets: self.targets }),
            multiview_mask: None,
            cache: None,
        })
    }
}

pub(crate) fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    PipelineDesc { label, layout, shader, vs: "vs_main", fs, buffers: &[], cull_mode: None, depth: None, targets: &[color_target(format, blend)] }.create(device)
}

pub(crate) fn compute_pipeline(device: &wgpu::Device, label: &str, groups: &[Option<&wgpu::BindGroupLayout>], module: &wgpu::ShaderModule, entry: &str) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout(device, label, groups)),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub(crate) fn pipeline_layout(device: &wgpu::Device, label: &str, groups: &[Option<&wgpu::BindGroupLayout>]) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: groups, immediate_size: 0 })
}

pub(crate) fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

/// A buffer holding `contents`; never empty, which wgpu rejects.
pub(crate) fn buffer_with(device: &wgpu::Device, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    let contents = if contents.is_empty() { &[0; 128] } else { contents };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
}

pub(crate) fn texture_2d(device: &wgpu::Device, label: &str, (width, height): (u32, u32), mips: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

pub(crate) fn bind_texture(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) }
}

pub(crate) fn bind_buffer(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
}

pub(crate) fn bind_sampler(binding: u32, sampler: &wgpu::Sampler) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::Sampler(sampler) }
}

/// One record of `size` bytes, at the dynamic offset.
pub(crate) fn bind_record(binding: u32, buffer: &wgpu::Buffer, size: u64) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: wgpu::BufferSize::new(size) }) }
}

pub(crate) fn bind_rays(binding: u32, tlas: &wgpu::Tlas) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: tlas.as_binding() }
}

/// Colour attachment of `view`, stored.
pub(crate) fn color_attachment(view: &wgpu::TextureView, load: wgpu::LoadOp<wgpu::Color>) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })
}

/// `depth_ops`: `None` for a read-only depth buffer.
pub(crate) fn depth_attachment(view: &wgpu::TextureView, depth_ops: Option<wgpu::Operations<f32>>) -> Option<wgpu::RenderPassDepthStencilAttachment<'_>> {
    Some(wgpu::RenderPassDepthStencilAttachment { view, depth_ops, stencil_ops: None })
}

pub(crate) fn begin_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    colors: &[Option<wgpu::RenderPassColorAttachment>],
    depth: Option<wgpu::RenderPassDepthStencilAttachment>,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: colors,
        depth_stencil_attachment: depth,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// A pass drawing onto `view` alone, without depth.
pub(crate) fn color_pass<'e>(encoder: &'e mut wgpu::CommandEncoder, label: &str, view: &wgpu::TextureView, load: wgpu::LoadOp<wgpu::Color>) -> wgpu::RenderPass<'e> {
    begin_pass(encoder, label, &[color_attachment(view, load)], None)
}

/// One fullscreen triangle of `pipeline`, reading `src`, onto `dst`.
pub(crate) fn fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::RenderPipeline,
    src: &wgpu::BindGroup,
    dst: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) {
    let mut pass = color_pass(encoder, label, dst, load);
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, src, &[]);
    pass.draw(0..3, 0..1);
}
