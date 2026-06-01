use super::Camera;
use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackTrait, ScreenDescriptor};
use glam::{DVec3, Mat4, Vec3};
use std::{collections::HashMap, sync::Arc};
use wgpu::util::DeviceExt as _;

pub const SUBDIVISIONS: u32 = 3;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    light_dir: [f32; 3],
    _pad0: f32,    //wgsl uniform buffers must align to 16 bytes
    eye: [f32; 3], //camera world position
    _pad1: f32,
}

pub struct GlobeRenderResources {
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl GlobeRenderResources {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let (verts, indices) = build_icosphere_proxy(SUBDIVISIONS);

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("globe.vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("globe.indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globe.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        //make uniform buffer visible to both vertex and fragment stages
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globe.bgl"),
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
            label: Some("globe.bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("globe.shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("globe.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("globe.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("globe.pipeline"),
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
                cull_mode: Some(wgpu::Face::Back), //discards triangles facing away
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None, //TODO? maybe needed later
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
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
pub struct GlobeRendererCallback {
    pub view_proj: Mat4,
    pub light_dir: Vec3,
    pub eye: Vec3, //camera world position
}

impl CallbackTrait for GlobeRendererCallback {
    //write view_proj and light_dir into the uniform buffer
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get::<Arc<GlobeRenderResources>>() else {
            return Vec::new();
        };
        let uniforms = Uniforms {
            view_proj: self.view_proj.to_cols_array_2d(),
            light_dir: self.light_dir.normalize().into(),
            _pad0: 0.0,
            eye: self.eye.into(),
            _pad1: 0.0,
        };
        queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        Vec::new()
    }

    //actual drawing
    fn paint(&self, _info: egui::PaintCallbackInfo, render_pass: &mut wgpu::RenderPass<'static>, callback_resources: &egui_wgpu::CallbackResources) {
        let Some(res) = callback_resources.get::<Arc<GlobeRenderResources>>() else {
            return;
        };
        render_pass.set_pipeline(&res.pipeline);
        render_pass.set_bind_group(0, &res.bind_group, &[]);
        render_pass.set_vertex_buffer(0, res.vertex_buffer.slice(..));
        render_pass.set_index_buffer(res.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        render_pass.draw_indexed(0..res.index_count, 0, 0..1);
    }
}

pub fn default_light_dir(camera: &Camera) -> Vec3 {
    camera.eye_f32().normalize() //light comes from the direction of the camera
}

//build the icosphere as a fragment-generating proxy hull: positions inflated so the faceted silhouette covers the true unit-sphere. the globe and faces fragment shaders ray-cast the analytic sphere, so only the proxy's screen coverage matters, not its exact surface; inflating until the deepest-dipping facet reaches radius 1 keeps the silhouette a tight circumscription of the true circle (minimal wasted fragments)
//scale = 1 / (smallest facet-plane distance to the origin)
//returns f32 positions + triangle indices
pub(crate) fn build_icosphere_proxy(subdivisions: u32) -> (Vec<[f32; 3]>, Vec<u32>) {
    let (positions, indices) = build_icosphere_positions(subdivisions);
    let mut min_plane = f64::INFINITY;
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (positions[tri[0] as usize], positions[tri[1] as usize], positions[tri[2] as usize]);
        let normal = (b - a).cross(c - a).normalize();
        min_plane = min_plane.min(a.dot(normal).abs());
    }
    let inflate = 1.0 / min_plane;
    let verts = positions
        .iter()
        .map(|p| {
            let q = *p * inflate;
            [q.x as f32, q.y as f32, q.z as f32]
        })
        .collect();
    (verts, indices)
}

//return unit-sphere positions and triangle indices of an icosphere
pub(crate) fn build_icosphere_positions(subdivisions: u32) -> (Vec<DVec3>, Vec<u32>) {
    //define an icosahedron
    let phi = (1.0 + 5.0_f64.sqrt()) * 0.5; //golden ratio
    let base_verts = [
        //12 vertices
        DVec3::new(-1.0, phi, 0.0),
        DVec3::new(1.0, phi, 0.0),
        DVec3::new(-1.0, -phi, 0.0),
        DVec3::new(1.0, -phi, 0.0),
        DVec3::new(0.0, -1.0, phi),
        DVec3::new(0.0, 1.0, phi),
        DVec3::new(0.0, -1.0, -phi),
        DVec3::new(0.0, 1.0, -phi),
        DVec3::new(phi, 0.0, -1.0),
        DVec3::new(phi, 0.0, 1.0),
        DVec3::new(-phi, 0.0, -1.0),
        DVec3::new(-phi, 0.0, 1.0),
    ];
    let base_faces: [[u32; 3]; 20] = [
        //20 triangles
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let mut positions: Vec<DVec3> = base_verts.iter().map(|v| v.normalize()).collect(); //normalize so vertices sit on the unit sphere
    let mut faces: Vec<[u32; 3]> = base_faces.to_vec();
    //divide each triangle into 4 on a loop by adding midpoints to its sides, then renormalizing
    for _ in 0..subdivisions {
        let mut midpoints: HashMap<(u32, u32), u32> = HashMap::new(); //cache so we don't get repeated vertices
        let mut new_faces: Vec<[u32; 3]> = Vec::with_capacity(faces.len() * 4);
        for &[a, b, c] in &faces {
            let ab = midpoint(a, b, &mut positions, &mut midpoints);
            let bc = midpoint(b, c, &mut positions, &mut midpoints);
            let ca = midpoint(c, a, &mut positions, &mut midpoints);
            new_faces.push([a, ab, ca]);
            new_faces.push([b, bc, ab]);
            new_faces.push([c, ca, bc]);
            new_faces.push([ab, bc, ca]);
        }
        faces = new_faces;
    }
    let indices: Vec<u32> = faces.into_iter().flat_map(|f| f.into_iter()).collect(); //flatten for wgpu
    (positions, indices)
}

fn midpoint(a: u32, b: u32, positions: &mut Vec<DVec3>, cache: &mut HashMap<(u32, u32), u32>) -> u32 {
    let key = if a < b { (a, b) } else { (b, a) };
    if let Some(&id) = cache.get(&key) {
        return id;
    }
    let m = (positions[a as usize] + positions[b as usize]).normalize();
    let id = positions.len() as u32;
    positions.push(m);
    cache.insert(key, id);
    id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icosphere_vertices_are_unit_length() {
        let (positions, _) = build_icosphere_positions(2);
        for p in &positions {
            assert!((p.length() - 1.0).abs() < 1e-12, "vertex not unit length: {}", p.length());
        }
    }

    #[test]
    fn icosphere_index_count_matches_subdivisions() {
        let (_, indices) = build_icosphere_positions(0);
        assert_eq!(indices.len(), 20 * 3);
        let (_, indices) = build_icosphere_positions(1);
        assert_eq!(indices.len(), 20 * 4 * 3);
        let (_, indices) = build_icosphere_positions(2);
        assert_eq!(indices.len(), 20 * 16 * 3);
    }

    #[test]
    fn proxy_silhouette_covers_the_true_limb() {
        //every face of the inflated proxy must sit on or outside the unit sphere, so its silhouette covers the true circle
        let (verts, indices) = build_icosphere_proxy(SUBDIVISIONS);
        for tri in indices.chunks_exact(3) {
            let p: Vec<DVec3> = tri
                .iter()
                .map(|&i| DVec3::new(verts[i as usize][0] as f64, verts[i as usize][1] as f64, verts[i as usize][2] as f64))
                .collect();
            let normal = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
            assert!(p[0].dot(normal).abs() >= 1.0 - 1e-6, "facet plane dips inside the unit sphere");
        }
    }
}
