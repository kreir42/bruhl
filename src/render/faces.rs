use crate::{
    render::{flat::View, globe::LIMB_VERTEX_COUNT},
    topo::graph::{FaceId, Graph},
};
use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackTrait, ScreenDescriptor};
use glam::{Mat4, Vec3};
use std::sync::Arc;

//must match the array bounds in faces.wgsl
const MAX_POINTS: usize = 1024;
const MAX_CYCLES: usize = 64;

pub(crate) const SHADER_SOURCE: &str = concat!(include_str!("projection.wgsl"), "\n", include_str!("faces.wgsl")); //shared projection math prepended to this pass's own source

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 3],         //camera world position
    reference_offset: f32, //angular offset of the exterior reference point off a boundary edge; equals graph.probe_offset() (epsilon/4)
    highlight: [f32; 4],
    counts: [u32; 4], //.0 = number of cycles; .1 = 1 if a face is selected (else 0); .2 = view mode (0 = globe, 1 = equirectangular, 2 = Mercator); .3 = bitcast f32 center longitude (flat mode)
    params: [f32; 4], //.0 = flat-mode projection tunable (see projection.wgsl flat_half_height); .1-.3 padding
    cycles: [[u32; 4]; MAX_CYCLES], //.0 = start index into points, .1 = vertex count
    points: [[f32; 4]; MAX_POINTS], //.012 = unit boundary vertex
}

pub struct FacesRenderResources {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl FacesRenderResources {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        //the proxy disk is generated in the vertex shader; fs_main ray-casts the true sphere per fragment
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("faces.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("faces.bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("faces.bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("faces.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("faces.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("faces.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[], //positions are generated from the vertex index, no vertex buffer
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, //the proxy is a single flat disk; nothing to cull
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            uniform_buffer,
            bind_group,
        }
    }
}

//per-frame, created in App::ui
pub struct FacesRendererCallback {
    pub view_proj: Mat4,
    pub eye: Vec3,             //camera world position
    pub reference_offset: f32, //exterior-reference offset off a boundary edge; graph.probe_offset() (epsilon/4), matching CPU picking
    pub highlight: [f32; 4],
    pub selected: bool,        //whether a face is selected; a whole-sphere selection has no cycles but must still highlight
    pub points: Vec<[f32; 4]>, //flattened boundary vertices of the selected face's cycles
    pub cycles: Vec<[u32; 2]>, //(start, count) per cycle
    pub view: View,
    pub center_lon: f32, //flat mode only; rides in counts.3 as bits
    pub proj_param: f32, //flat mode only (see projection.wgsl flat_half_height)
}

impl CallbackTrait for FacesRendererCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get::<Arc<FacesRenderResources>>() else {
            return Vec::new();
        };
        let mut uniforms = Uniforms {
            view_proj: self.view_proj.to_cols_array_2d(),
            eye: self.eye.into(),
            reference_offset: self.reference_offset,
            highlight: self.highlight,
            counts: [0; 4],
            params: [self.proj_param, 0.0, 0.0, 0.0],
            cycles: [[0; 4]; MAX_CYCLES],
            points: [[0.0; 4]; MAX_POINTS],
        };
        let num_cycles = self.cycles.len().min(MAX_CYCLES);
        uniforms.counts[0] = num_cycles as u32;
        uniforms.counts[1] = self.selected as u32;
        uniforms.counts[2] = self.view.shader_mode();
        uniforms.counts[3] = self.center_lon.to_bits();
        for (dst, src) in uniforms.cycles.iter_mut().zip(&self.cycles[..num_cycles]) {
            *dst = [src[0], src[1], 0, 0];
        }
        let num_points = self.points.len().min(MAX_POINTS);
        uniforms.points[..num_points].copy_from_slice(&self.points[..num_points]);
        queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, render_pass: &mut wgpu::RenderPass<'static>, callback_resources: &egui_wgpu::CallbackResources) {
        let Some(res) = callback_resources.get::<Arc<FacesRenderResources>>() else {
            return;
        };
        render_pass.set_pipeline(&res.pipeline);
        render_pass.set_bind_group(0, &res.bind_group, &[]);
        render_pass.draw(0..LIMB_VERTEX_COUNT, 0..1);
    }
}

//flatten the selected face's boundary cycles into the (points, cycles) the shader consumes, plus whether a face is actually selected
pub fn build_highlight(graph: &Graph, selected: Option<FaceId>) -> (Vec<[f32; 4]>, Vec<[u32; 2]>, bool) {
    let mut points: Vec<[f32; 4]> = Vec::new();
    let mut cycles: Vec<[u32; 2]> = Vec::new();
    let Some(f) = selected else {
        return (points, cycles, false);
    };
    if !graph.faces.contains_key(f) {
        return (points, cycles, false); //stale id after an edit (faces are regenerated by detect_faces); TODO? debug_assert?
    }
    for ring in graph.face_rings(f) {
        if cycles.len() >= MAX_CYCLES || points.len() + ring.len() > MAX_POINTS {
            tracing::warn!("face highlight exceeds buffer capacity ({MAX_CYCLES} cycles / {MAX_POINTS} points); truncating");
            break;
        }
        let start = points.len() as u32;
        for p in &ring {
            points.push([p.x as f32, p.y as f32, p.z as f32, 0.0]);
        }
        cycles.push([start, ring.len() as u32]);
    }
    (points, cycles, true)
}
