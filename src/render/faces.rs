use crate::{
    render::globe::{SUBDIVISIONS, build_icosphere_proxy},
    topo::graph::{FaceId, Graph},
};
use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackTrait, ScreenDescriptor};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt as _;

//must match the array bounds in faces.wgsl
const MAX_POINTS: usize = 1024;
const MAX_CYCLES: usize = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 3], //camera world position
    _pad0: f32,
    highlight: [f32; 4],
    counts: [u32; 4],               //.0 = number of cycles; .1 = 1 if a face is selected (else 0); rest is padding to 16 bytes
    cycles: [[u32; 4]; MAX_CYCLES], //.0 = start index into points, .1 = vertex count
    points: [[f32; 4]; MAX_POINTS], //.012 = unit boundary vertex
}

pub struct FacesRenderResources {
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl FacesRenderResources {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        //rasterize the icosphere only as a fragment generator; fs_main ray-casts the true sphere per fragment
        //the proxy is inflated to cover the true limb
        let (verts, indices) = build_icosphere_proxy(SUBDIVISIONS);

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("faces.vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("faces.indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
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
            source: wgpu::ShaderSource::Wgsl(include_str!("faces.wgsl").into()),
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
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<[f32; 3]>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                }],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back), //only the near hemisphere shell; the horizon test trims the rest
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
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            uniform_buffer,
            bind_group,
        }
    }
}

//per-frame, created in App::ui
pub struct FacesRendererCallback {
    pub view_proj: Mat4,
    pub eye: Vec3, //camera world position
    pub highlight: [f32; 4],
    pub selected: bool,        //whether a face is selected; a whole-sphere selection has no cycles but must still highlight
    pub points: Vec<[f32; 4]>, //flattened boundary vertices of the selected face's cycles
    pub cycles: Vec<[u32; 2]>, //(start, count) per cycle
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
            _pad0: 0.0,
            highlight: self.highlight,
            counts: [0; 4],
            cycles: [[0; 4]; MAX_CYCLES],
            points: [[0.0; 4]; MAX_POINTS],
        };
        let num_cycles = self.cycles.len().min(MAX_CYCLES);
        uniforms.counts[0] = num_cycles as u32;
        uniforms.counts[1] = self.selected as u32;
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
        render_pass.set_vertex_buffer(0, res.vertex_buffer.slice(..));
        render_pass.set_index_buffer(res.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        render_pass.draw_indexed(0..res.index_count, 0, 0..1);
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
