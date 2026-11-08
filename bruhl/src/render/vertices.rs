use crate::render::{
    ColorSpan, PLACEHOLDER_COLOR,
    buffer::{DYNAMIC_BUFFER_GROWTH_FACTOR, GrowableBuffer},
    flat::{ProjectionParams, View},
    renderer::CameraFrame,
};
use bytemuck::{Pod, Zeroable};
use glam::DVec3;

pub(crate) const VERTEX_COLOR: [f32; 4] = [0.92, 0.93, 0.97, 1.0]; //MapMode's default point colour

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct VertexInstance {
    pub center: [f32; 3],
    pub color: [f32; 4],
    pub radius: f32,
}

//one retained sprite: a unit-sphere position, a radius in logical pixels, and the embedder's tag its colour resolves by
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub pos: DVec3,
    pub radius: f32,
    pub tag: u64,
}

//one vertex-sprite overlay in world space; bruhl projects it for the active view each frame
pub struct OverlayPoint {
    pub pos: DVec3,
    pub color: [f32; 4],
    pub radius: f32,
}

//append the sprite for one vertex: a unit vector in the globe view, a single map-plane position in the flat view
pub(crate) fn push_instances(out: &mut Vec<VertexInstance>, center: DVec3, color: [f32; 4], radius: f32, view: View, params: ProjectionParams) {
    match view {
        View::Globe => out.push(VertexInstance {
            center: [center.x as f32, center.y as f32, center.z as f32],
            color,
            radius,
        }),
        View::Flat(proj) => {
            let m = proj.unit_to_map(center, params);
            out.push(VertexInstance {
                center: [m.x as f32, m.y as f32, 0.0],
                color,
                radius,
            });
        }
    }
}

//one sprite instance per point, with a placeholder colour bruhl fills per-tag. the returned spans map each point tag to its (start, len) range into the instance list
pub(crate) fn tessellate_points(points: &[Point], view: View, params: ProjectionParams) -> (Vec<VertexInstance>, Vec<ColorSpan>) {
    let mut out = Vec::with_capacity(points.len());
    let mut spans = Vec::with_capacity(points.len());
    for p in points {
        let start = out.len();
        push_instances(&mut out, p.pos, PLACEHOLDER_COLOR, p.radius, view, params);
        spans.push((p.tag, start, out.len() - start));
    }
    (out, spans)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye_dir: [f32; 3],
    horizon: f32,
    viewport: [f32; 2],
    center_lon: f32, //flat mode: the camera's center longitude; the shader wraps each sprite to the period nearest it
    mode: u32,       //View::shader_mode(): 0 = globe, 1 = equirectangular, 2 = Mercator
    px_scale: f32,   //physical pixels per logical pixel; radii arrive in logical pixels
    _pad: [f32; 3],
}

//shared GPU program for the vertex-sprite pass: the pipeline + its bind-group layout, reused by every view's VertexLayer
pub(crate) struct VertexProgram {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl VertexProgram {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vertices.bgl"),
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
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vertices.shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("vertices.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vertices.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vertices.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<VertexInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4, 2 => Float32],
                }],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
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
        Self { pipeline, bind_group_layout }
    }
}

//one view's vertex-sprite pass state: its camera uniform + bind group plus the view-dependent retained (static) and per-frame (dynamic) sprite buffers. sprites project per view, so each view holds its own tessellation
pub(crate) struct VertexLayer {
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    static_buffer: GrowableBuffer,  //all vertex sprites; edits-only, sized to an exact fit
    dynamic_buffer: GrowableBuffer, //per-frame hover/ghost overlay; grows with DYNAMIC_BUFFER_GROWTH_FACTOR headroom
}

impl VertexLayer {
    pub(crate) fn new(device: &wgpu::Device, program: &VertexProgram) -> Self {
        let static_buffer = GrowableBuffer::new(device, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, 1.0, "vertices.static");
        let dynamic_buffer = GrowableBuffer::new(
            device,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            DYNAMIC_BUFFER_GROWTH_FACTOR,
            "vertices.dynamic",
        );
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vertices.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vertices.bind_group"),
            layout: &program.bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            uniform_buffer,
            bind_group,
            static_buffer,
            dynamic_buffer,
        }
    }

    //replace the retained vertex sprites. the owning MapView calls this only when the points/view/params changed
    pub(crate) fn upload_static(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, instances: &[VertexInstance]) {
        self.static_buffer.upload(device, queue, instances);
    }

    //write the camera uniforms and upload the ephemeral overlay. returns the ephemeral sprite count to draw. the retained sprites live in the MapView
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cam: &CameraFrame, ephemeral: &[VertexInstance]) -> u32 {
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            eye_dir: cam.eye_dir.normalize().into(),
            horizon: cam.horizon,
            viewport: [cam.viewport.x.max(1.0), cam.viewport.y.max(1.0)],
            center_lon: cam.center_lon,
            mode: cam.view.shader_mode(),
            px_scale: cam.px_scale,
            _pad: [0.0; 3],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        self.dynamic_buffer.upload(device, queue, ephemeral)
    }

    //static_count is the retained sprite count last uploaded; dynamic_count is this frame's ephemeral count from prepare
    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &VertexProgram, static_count: u32, dynamic_count: u32) {
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        if static_count > 0 {
            render_pass.set_vertex_buffer(0, self.static_buffer.buffer().slice(..));
            render_pass.draw(0..6, 0..static_count);
        }
        if dynamic_count > 0 {
            render_pass.set_vertex_buffer(0, self.dynamic_buffer.buffer().slice(..));
            render_pass.draw(0..6, 0..dynamic_count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Projection, sphere::primitives::lat_lon_to_unit};

    const RADIUS: f32 = 5.0;

    #[test]
    fn points_tessellate_to_one_instance_each_on_the_globe() {
        let a = lat_lon_to_unit(0.0, 0.0);
        let points = [
            Point {
                pos: a,
                radius: RADIUS,
                tag: 0,
            },
            Point {
                pos: lat_lon_to_unit(0.1, 0.1),
                radius: RADIUS,
                tag: 1,
            },
        ];
        //the spans map each point tag to its single instance
        let (instances, spans) = tessellate_points(&points, View::Globe, ProjectionParams::default());
        assert_eq!(instances.len(), 2);
        assert!(instances.iter().all(|i| i.radius == RADIUS));
        assert_eq!(spans, vec![(0, 0, 1), (1, 1, 1)]);
        assert!(
            instances
                .iter()
                .any(|i| (DVec3::new(i.center[0] as f64, i.center[1] as f64, i.center[2] as f64) - a).length() < 1e-4)
        );
    }

    #[test]
    fn flat_points_sit_in_the_map_plane() {
        let points = [Point {
            pos: lat_lon_to_unit(0.3, -1.2),
            radius: RADIUS,
            tag: 0,
        }];
        let (instances, _spans) = tessellate_points(&points, View::Flat(Projection::Equirectangular), ProjectionParams::default());
        assert_eq!(instances.len(), 1, "a single copy; the shader wraps it to the camera");
        let c = instances[0].center;
        assert!((c[0] - -1.2).abs() < 1e-5 && (c[1] - 0.3).abs() < 1e-6 && c[2] == 0.0);
    }
}
