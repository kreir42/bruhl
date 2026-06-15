use crate::{map::CameraFrame, render::globe::LIMB_VERTEX_COUNT};
use bytemuck::{Pod, Zeroable};

pub(crate) const SHADER_SOURCE: &str = concat!(include_str!("projection.wgsl"), "\n", include_str!("faces.wgsl")); //shared projection math prepended to this pass's own source

//generous fixed capacities, mirroring arcs/vertices; truncate-with-warn rather than reallocate
const POINTS_CAPACITY: u64 = 400_000; //all boundary vertices of all baked faces
const CYCLES_CAPACITY: u64 = 64_000; //all boundary cycles of all baked faces
const INSTANCE_CAPACITY: u64 = 8_000; //one per non-transparent face drawn this frame

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 3],         //camera world position
    reference_offset: f32, //exterior-reference nudge off a boundary edge; equals graph.probe_offset() (epsilon/4)
    counts: [u32; 4],      //.0 = view mode (0 = globe, 1 = equirectangular, 2 = Mercator); .1 = bitcast f32 center longitude (flat mode)
    params: [f32; 4],      //.0 = flat-mode projection tunable (see projection.wgsl flat_half_height); .1-.3 padding
}

//one drawn face: its proxy bounds + colour + range into the shared cycles buffer. matches the instance attributes in faces.wgsl
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct FaceInstance {
    pub cap: [f32; 4],   //.012 = cap centre (unit vector), .3 = cap angular radius (globe proxy)
    pub bbox: [f32; 4],  //lon_min, lon_max, lat_min, lat_max (flat proxy)
    pub color: [f32; 4], //resolved RGBA
    pub meta: [u32; 4],  //.0 = first cycle index, .1 = cycle count, .2 = flags, .3 = padding
}

pub(crate) struct FacesRenderResources {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    points_buffer: wgpu::Buffer,
    cycles_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl FacesRenderResources {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        //the proxy geometry is generated in the vertex shader; fs_main ray-casts the true sphere per fragment
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("faces.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let points_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("faces.points"),
            size: POINTS_CAPACITY * std::mem::size_of::<[f32; 4]>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cycles_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("faces.cycles"),
            size: CYCLES_CAPACITY * std::mem::size_of::<[u32; 2]>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("faces.instances"),
            size: INSTANCE_CAPACITY * std::mem::size_of::<FaceInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("faces.bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("faces.bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: points_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cycles_buffer.as_entire_binding(),
                },
            ],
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
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<FaceInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Uint32x4],
                }],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, //the proxy is a flat/chordal fan; nothing to cull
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
            points_buffer,
            cycles_buffer,
            instance_buffer,
            bind_group,
        }
    }

    //replace the baked face geometry (all faces, view-independent). Bruhl calls this only when the scene changed
    pub(crate) fn upload_geometry(&self, queue: &wgpu::Queue, points: &[[f32; 4]], cycles: &[[u32; 2]]) {
        if points.len() as u64 > POINTS_CAPACITY {
            tracing::warn!("faces.points: {} exceeds capacity {POINTS_CAPACITY}, truncating", points.len()); //TODO remove limits
        }
        if cycles.len() as u64 > CYCLES_CAPACITY {
            tracing::warn!("faces.cycles: {} exceeds capacity {CYCLES_CAPACITY}, truncating", cycles.len()); //TODO remove limits
        }
        let np = (points.len() as u64).min(POINTS_CAPACITY) as usize;
        let nc = (cycles.len() as u64).min(CYCLES_CAPACITY) as usize;
        if np > 0 {
            queue.write_buffer(&self.points_buffer, 0, bytemuck::cast_slice(&points[..np]));
        }
        if nc > 0 {
            queue.write_buffer(&self.cycles_buffer, 0, bytemuck::cast_slice(&cycles[..nc]));
        }
    }

    //replace the per-frame instance list (one per non-transparent face). returns the count to draw
    pub(crate) fn upload_instances(&self, queue: &wgpu::Queue, instances: &[FaceInstance]) -> u32 {
        if instances.len() as u64 > INSTANCE_CAPACITY {
            tracing::warn!("faces.instances: {} exceeds capacity {INSTANCE_CAPACITY}, truncating", instances.len()); //TODO remove limits
        }
        let n = (instances.len() as u64).min(INSTANCE_CAPACITY) as usize;
        if n > 0 {
            queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&instances[..n]));
        }
        n as u32
    }

    //write the per-frame camera uniform. reference_offset is the exterior-reference nudge off a boundary edge (graph.probe_offset(), epsilon/4), matching CPU picking
    pub(crate) fn prepare(&self, queue: &wgpu::Queue, cam: &CameraFrame, reference_offset: f32) {
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            eye: cam.eye.into(),
            reference_offset,
            counts: [cam.view.shader_mode(), cam.center_lon.to_bits(), 0, 0],
            params: [cam.proj_param, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, instance_count: u32) {
        let instance_count = instance_count.min(INSTANCE_CAPACITY as u32);
        if instance_count == 0 {
            return;
        }
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_vertex_buffer(0, self.instance_buffer.slice(..));
        render_pass.draw(0..LIMB_VERTEX_COUNT, 0..instance_count);
    }
}
