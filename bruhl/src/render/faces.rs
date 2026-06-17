use crate::{
    map::CameraFrame,
    render::{buffer::GrowableBuffer, globe::LIMB_VERTEX_COUNT},
};
use bytemuck::{Pod, Zeroable};

pub(crate) const SHADER_SOURCE: &str = concat!(include_str!("projection.wgsl"), "\n", include_str!("faces.wgsl")); //shared projection math prepended to this pass's own source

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

//shared GPU program for the faces pass: the pipeline, the baked boundary geometry (points/cycles, view-independent), and the per-face instance list (one per coloured face, view-independent, only the colour and proxy bounds, no camera). every view's FacesLayer draws these with its own camera uniform
pub(crate) struct FacesProgram {
    pipeline: wgpu::RenderPipeline,
    uniform_bgl: wgpu::BindGroupLayout,  //group 0: per-view camera uniform
    storage_bgl: wgpu::BindGroupLayout,  //group 1: shared boundary storage
    points_buffer: GrowableBuffer,       //all baked boundary vertices; edits-only, sized to an exact fit
    cycles_buffer: GrowableBuffer,       //all baked boundary cycles; edits-only, sized to an exact fit
    instance_buffer: GrowableBuffer,     //one per drawn face; rebuilt on a scene/colour change, sized to an exact fit
    storage_bind_group: wgpu::BindGroup, //group 1, rebuilt when upload_geometry reallocates a storage buffer
}

//rebuild the shared group-1 bind group from the current storage buffers. called at construction and whenever upload_geometry may have reallocated a storage buffer (an overflow swaps the wgpu::Buffer, invalidating the old bind group)
fn make_storage_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    points: &GrowableBuffer,
    cycles: &GrowableBuffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("faces.storage_bind_group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: points.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: cycles.buffer().as_entire_binding(),
            },
        ],
    })
}

impl FacesProgram {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        //the proxy geometry is generated in the vertex shader; fs_main ray-casts the true sphere per fragment
        let points_buffer = GrowableBuffer::new(device, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, 1.0, "faces.points");
        let cycles_buffer = GrowableBuffer::new(device, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, 1.0, "faces.cycles");
        let instance_buffer = GrowableBuffer::new(device, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, 1.0, "faces.instances");
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("faces.uniform_bgl"),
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
        let storage_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("faces.storage_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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
            ],
        });
        let storage_bind_group = make_storage_bind_group(device, &storage_bgl, &points_buffer, &cycles_buffer);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("faces.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("faces.pl"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&storage_bgl)],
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
            uniform_bgl,
            storage_bgl,
            points_buffer,
            cycles_buffer,
            instance_buffer,
            storage_bind_group,
        }
    }

    //replace the baked face geometry
    pub(crate) fn upload_geometry(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, points: &[[f32; 4]], cycles: &[[u32; 2]]) {
        self.points_buffer.upload(device, queue, points);
        self.cycles_buffer.upload(device, queue, cycles);
        self.storage_bind_group = make_storage_bind_group(device, &self.storage_bgl, &self.points_buffer, &self.cycles_buffer);
    }

    //replace the per-frame instance list (one per non-transparent face). returns the count to draw
    pub(crate) fn upload_instances(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, instances: &[FaceInstance]) -> u32 {
        self.instance_buffer.upload(device, queue, instances)
    }
}

//one view's faces-pass state: its camera uniform + the group-0 bind group. the shared boundary storage and instances live in the FacesProgram
pub(crate) struct FacesLayer {
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
}

impl FacesLayer {
    pub(crate) fn new(device: &wgpu::Device, program: &FacesProgram) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("faces.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("faces.uniform_bind_group"),
            layout: &program.uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            uniform_buffer,
            uniform_bind_group,
        }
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

    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &FacesProgram, instance_count: u32) {
        if instance_count == 0 {
            return;
        }
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
        render_pass.set_bind_group(1, &program.storage_bind_group, &[]);
        render_pass.set_vertex_buffer(0, program.instance_buffer.buffer().slice(..));
        render_pass.draw(0..LIMB_VERTEX_COUNT, 0..instance_count);
    }
}
