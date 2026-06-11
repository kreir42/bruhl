use crate::{render::flat::ViewProjection, sphere::primitives::lat_lon_to_unit};
use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackTrait, ScreenDescriptor};
use glam::{Mat4, Vec3};
use std::{
    f64::consts::{PI, TAU},
    sync::Arc,
};
use wgpu::util::DeviceExt as _;

const LAT_STEP_DEG: i32 = 15;
const LON_STEP_DEG: i32 = 15;
const PARALLEL_SEGMENTS: u32 = 180;
const MERIDIAN_SEGMENTS: u32 = 90;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye_dir: [f32; 3],
    horizon: f32,
    color: [f32; 4],
}

pub struct GraticuleRenderResources {
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer, //3D globe lines
    vertex_count: u32,
    vertex_buffer_flat: wgpu::Buffer, //2D equirectangular map lines
    vertex_count_flat: u32,
    vertex_buffer_flat_mercator: wgpu::Buffer, //2D Mercator map lines
    vertex_count_flat_mercator: u32,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl GraticuleRenderResources {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let verts = build_graticule_vertices();
        let verts_flat = build_graticule_vertices_flat(ViewProjection::Equirectangular);
        let verts_flat_mercator = build_graticule_vertices_flat(ViewProjection::Mercator);

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("graticule.vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let vertex_buffer_flat = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("graticule.vertices_flat"),
            contents: bytemuck::cast_slice(&verts_flat),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let vertex_buffer_flat_mercator = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("graticule.vertices_flat_mercator"),
            contents: bytemuck::cast_slice(&verts_flat_mercator),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graticule.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        //make uniform buffer visible to both vertex and fragment stages
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graticule.bgl"),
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
            label: Some("graticule.bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("graticule.shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("graticule.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("graticule.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("graticule.pipeline"),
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
                topology: wgpu::PrimitiveTopology::LineList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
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
            vertex_count: verts.len() as u32,
            vertex_buffer_flat,
            vertex_count_flat: verts_flat.len() as u32,
            vertex_buffer_flat_mercator,
            vertex_count_flat_mercator: verts_flat_mercator.len() as u32,
            uniform_buffer,
            bind_group,
        }
    }
}

pub struct GraticuleRendererCallback {
    pub view_proj: Mat4,
    pub eye_dir: Vec3,
    pub eye_distance: f32,
    pub color: [f32; 4],
    pub view: ViewProjection,
}

impl CallbackTrait for GraticuleRendererCallback {
    //write view_proj, light_dir, horizon, and color into the uniform buffer
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get::<Arc<GraticuleRenderResources>>() else {
            return Vec::new();
        };
        let horizon = match self.view {
            ViewProjection::Globe => 1.0 / self.eye_distance.max(1.001), //geometric horizon constant; 1.001 to avoid division by 0
            //flat maps have z = 0, so against eye_dir = +Z this keeps every line visible
            ViewProjection::Equirectangular | ViewProjection::Mercator => -1.0,
        };
        let uniforms = Uniforms {
            view_proj: self.view_proj.to_cols_array_2d(),
            eye_dir: self.eye_dir.normalize().into(),
            horizon,
            color: self.color,
        };
        queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        Vec::new()
    }

    //actual drawing
    fn paint(&self, _info: egui::PaintCallbackInfo, render_pass: &mut wgpu::RenderPass<'static>, callback_resources: &egui_wgpu::CallbackResources) {
        let Some(res) = callback_resources.get::<Arc<GraticuleRenderResources>>() else {
            return;
        };
        render_pass.set_pipeline(&res.pipeline);
        render_pass.set_bind_group(0, &res.bind_group, &[]);
        let (buffer, count) = match self.view {
            ViewProjection::Globe => (&res.vertex_buffer, res.vertex_count),
            ViewProjection::Equirectangular => (&res.vertex_buffer_flat, res.vertex_count_flat),
            ViewProjection::Mercator => (&res.vertex_buffer_flat_mercator, res.vertex_count_flat_mercator),
        };
        render_pass.set_vertex_buffer(0, buffer.slice(..));
        render_pass.draw(0..count, 0..1);
    }
}

fn build_graticule_vertices() -> Vec<[f32; 3]> {
    let mut verts: Vec<[f32; 3]> = Vec::new();
    //parallels (constant latitude), skipping the poles
    let mut lat_deg = -90 + LAT_STEP_DEG;
    while lat_deg < 90 {
        let lat = (lat_deg as f64).to_radians();
        push_curve(&mut verts, PARALLEL_SEGMENTS, |t| lat_lon_to_unit(lat, -PI + 2.0 * PI * t));
        lat_deg += LAT_STEP_DEG;
    }
    //meridians (constant longitude). ranges [-180, 180) so no duplicate at +180
    let mut lon_deg = -180;
    while lon_deg < 180 {
        let lon = (lon_deg as f64).to_radians();
        push_curve(&mut verts, MERIDIAN_SEGMENTS, |t| lat_lon_to_unit(-PI * 0.5 + PI * t, lon));
        lon_deg += LON_STEP_DEG;
    }
    verts
}

//2D map graticule for the given flat projection: parallels and meridians are exact straight lines (both equirectangular and Mercator keep meridians vertical and parallels horizontal). includes the x = +-PI edge meridians and the y = +-y_limit top/bottom borders
//parallels sit at y = lat_to_y(lat); the y_limit border replaces the poles, which Mercator pushes to infinity
fn build_graticule_vertices_flat(proj: ViewProjection) -> Vec<[f32; 3]> {
    use crate::render::flat::{lat_to_y, map_y_limit, y_to_lat};
    let y_limit = map_y_limit(proj) as f32;
    //latitude of the map's top edge: 90 deg for equirectangular, ~85 deg for Mercator (drawn as the y_limit border below)
    let edge_lat_deg = y_to_lat(map_y_limit(proj), proj).to_degrees().floor() as i32;
    let mut verts: Vec<[f32; 3]> = Vec::new();
    //one copy per wrap offset, so the grid is continuous however the window is centered (panning wraps in longitude)
    for dx in crate::render::flat::WRAP_OFFSETS {
        let dx = dx as f32;
        //interior parallels (constant latitude), strictly inside the map; the edge becomes the y_limit border
        let mut lat_deg = -90 + LAT_STEP_DEG;
        while lat_deg < 90 {
            if lat_deg.abs() < edge_lat_deg {
                let y = lat_to_y((lat_deg as f64).to_radians(), proj) as f32;
                verts.push([-PI as f32 + dx, y, 0.0]);
                verts.push([PI as f32 + dx, y, 0.0]);
            }
            lat_deg += LAT_STEP_DEG;
        }
        //the map's top/bottom border parallels at y = +-y_limit
        verts.push([-PI as f32 + dx, -y_limit, 0.0]);
        verts.push([PI as f32 + dx, -y_limit, 0.0]);
        verts.push([-PI as f32 + dx, y_limit, 0.0]);
        verts.push([PI as f32 + dx, y_limit, 0.0]);
        //meridians (constant longitude); the +-180 seam meridian comes from the neighboring copy's -180, so stop short of it
        let mut lon_deg = -180;
        while lon_deg < 180 {
            let lon = (lon_deg as f64).to_radians() as f32;
            verts.push([lon + dx, -y_limit, 0.0]);
            verts.push([lon + dx, y_limit, 0.0]);
            lon_deg += LON_STEP_DEG;
        }
    }
    //the +PI edge of the rightmost copy has no neighbor to supply it
    verts.push([(PI + TAU) as f32, -y_limit, 0.0]);
    verts.push([(PI + TAU) as f32, y_limit, 0.0]);
    verts
}

fn push_curve(out: &mut Vec<[f32; 3]>, segments: u32, point: impl Fn(f64) -> glam::DVec3) {
    for i in 0..segments {
        let t0 = i as f64 / segments as f64;
        let t1 = (i + 1) as f64 / segments as f64;
        let p0 = point(t0);
        let p1 = point(t1);
        out.push([p0.x as f32, p0.y as f32, p0.z as f32]);
        out.push([p1.x as f32, p1.y as f32, p1.z as f32]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::flat::{MERCATOR_Y_MAX, lat_to_y};
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn graticule_vertices_are_on_unit_sphere() {
        for v in build_graticule_vertices() {
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-5, "non-unit vertex: {len}");
        }
    }

    #[test]
    fn flat_graticule_covers_all_wrap_copies() {
        let verts = build_graticule_vertices_flat(ViewProjection::Equirectangular);
        assert!(verts.len().is_multiple_of(2), "line list comes in segment pairs");
        for v in &verts {
            assert!(v[0].abs() <= (PI + TAU) as f32 + 1e-6, "longitude within the wrapped copies: {}", v[0]);
            assert!(v[1].abs() <= FRAC_PI_2 as f32 + 1e-6, "latitude within the map: {}", v[1]);
            assert_eq!(v[2], 0.0, "flat lines live in the z = 0 map plane");
        }
        //the seam meridians and both polar borders are present
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        assert!(verts.iter().any(|v| near(v[0], PI as f32)) && verts.iter().any(|v| near(v[0], -PI as f32)));
        assert!(verts.iter().any(|v| near(v[1], FRAC_PI_2 as f32)) && verts.iter().any(|v| near(v[1], -FRAC_PI_2 as f32)));
        //the parallels are continuous across the whole wrapped range
        assert!(verts.iter().any(|v| near(v[0], (PI + TAU) as f32)) && verts.iter().any(|v| near(v[0], (-PI - TAU) as f32)));
    }

    #[test]
    fn mercator_flat_graticule_stretches_parallels() {
        let verts = build_graticule_vertices_flat(ViewProjection::Mercator);
        assert!(verts.len().is_multiple_of(2), "line list comes in segment pairs");
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        for v in &verts {
            assert!(v[1].abs() <= MERCATOR_Y_MAX as f32 + 1e-5, "y within the Mercator map: {}", v[1]);
            assert_eq!(v[2], 0.0, "flat lines live in the z = 0 map plane");
        }
        //the +-y_max borders are present; the poles themselves (lat +-90) are not, since Mercator sends them to infinity
        assert!(verts.iter().any(|v| near(v[1], MERCATOR_Y_MAX as f32)) && verts.iter().any(|v| near(v[1], -(MERCATOR_Y_MAX as f32))));
        //a parallel sits at its projected y, above the raw latitude (e.g. 75 deg -> lat_to_y(75 deg) > 75 deg in radians)
        let y75 = lat_to_y(75.0_f64.to_radians(), ViewProjection::Mercator) as f32;
        assert!(y75 > 75.0_f32.to_radians(), "Mercator stretches the 75 deg parallel");
        assert!(verts.iter().any(|v| near(v[1], y75)), "the 75 deg parallel sits at its projected y");
    }
}
