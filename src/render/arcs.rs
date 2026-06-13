use crate::{
    render::flat::{FLAT_RENDER_MAX_DEV, FlatChord, ProjectionParams, View},
    sphere::primitives::arc_densify,
    topo::graph::{EdgeId, Graph},
};
use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};
use egui_wgpu::{CallbackTrait, ScreenDescriptor};
use glam::{DVec3, Mat4, Vec3};
use std::sync::Arc;

const RENDER_MAX_DEV: f64 = 5e-4; //max sagitta deviation when tessellating an arc for display

//edge styles (rgba). hover/ghost are drawn in the dynamic overlay on top of the static edges
pub const EDGE_COLOR: [f32; 4] = [0.78, 0.84, 0.92, 1.0];
pub const EDGE_HOVER_COLOR: [f32; 4] = [1.0, 0.86, 0.30, 1.0];
pub const GHOST_ARC_COLOR: [f32; 4] = [0.80, 0.90, 1.0, 0.55];
pub const GHOST_ARC_INVALID_COLOR: [f32; 4] = [1.0, 0.35, 0.35, 0.65]; //a click/release that the committer would refuse

//fixed capacities so buffers never reallocate
const STATIC_CAPACITY: u64 = 400_000; //all edges, updated on topology change
const DYNAMIC_CAPACITY: u64 = 50_000; //hover/ghosted edges, updated every frame

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ArcVertex {
    pos: [f32; 3],
    color: [f32; 4],
    anchor_x: f32, //the longitude all vertices of one emitted segment share, so the shader wraps the segment rigidly to the camera (unused in globe view)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye_dir: [f32; 3],
    horizon: f32,
    center_lon: f32, //flat mode: camera center longitude; segments wrap to the period nearest it
    mode: u32,       //0 = globe, 1/2 = flat
    _pad: [f32; 2],
}

pub struct ArcRenderResources {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    static_buffer: wgpu::Buffer,
    dynamic_buffer: wgpu::Buffer,
}

impl ArcRenderResources {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let static_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arcs.static"),
            size: STATIC_CAPACITY * std::mem::size_of::<ArcVertex>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dynamic_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arcs.dynamic"),
            size: DYNAMIC_CAPACITY * std::mem::size_of::<ArcVertex>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("arcs.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("arcs.bgl"),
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
            label: Some("arcs.bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("arcs.shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("arcs.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("arcs.pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("arcs.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<ArcVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4, 2 => Float32],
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
            static_buffer,
            dynamic_buffer,
        }
    }
}

//per-frame draw of the edge geometry
pub struct ArcRendererCallback {
    pub view_proj: Mat4,
    pub eye_dir: Vec3,
    pub horizon: f32,
    pub center_lon: f32,                       //flat mode only
    pub mode: u32,                             //View::shader_mode()
    pub static_upload: Option<Vec<ArcVertex>>, //Some only when the graph geometry changed
    pub static_count: u32,                     //number of valid vertices currently in the static buffer
    pub dynamic: Vec<ArcVertex>,
}

fn upload(queue: &wgpu::Queue, buffer: &wgpu::Buffer, data: &[ArcVertex], capacity: u64, what: &str) {
    let n = (data.len() as u64).min(capacity) as usize;
    if data.len() as u64 > capacity {
        tracing::warn!("{what}: {} arc vertices exceeds capacity {capacity}, truncating", data.len()); //TODO remove limits
    }
    if n > 0 {
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(&data[..n]));
    }
}

impl CallbackTrait for ArcRendererCallback {
    //one time setup
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get::<Arc<ArcRenderResources>>() else {
            return Vec::new();
        };
        let uniforms = Uniforms {
            view_proj: self.view_proj.to_cols_array_2d(),
            eye_dir: self.eye_dir.normalize().into(),
            horizon: self.horizon,
            center_lon: self.center_lon,
            mode: self.mode,
            _pad: [0.0, 0.0],
        };
        queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        if let Some(verts) = &self.static_upload {
            upload(queue, &res.static_buffer, verts, STATIC_CAPACITY, "arcs.static");
        }
        upload(queue, &res.dynamic_buffer, &self.dynamic, DYNAMIC_CAPACITY, "arcs.dynamic");
        Vec::new()
    }

    //actual drawing
    fn paint(&self, _info: egui::PaintCallbackInfo, render_pass: &mut wgpu::RenderPass<'static>, callback_resources: &egui_wgpu::CallbackResources) {
        let Some(res) = callback_resources.get::<Arc<ArcRenderResources>>() else {
            return;
        };
        render_pass.set_pipeline(&res.pipeline);
        render_pass.set_bind_group(0, &res.bind_group, &[]);
        let static_count = self.static_count.min(STATIC_CAPACITY as u32);
        if static_count > 0 {
            render_pass.set_vertex_buffer(0, res.static_buffer.slice(..));
            render_pass.draw(0..static_count, 0..1);
        }
        let dynamic_count = (self.dynamic.len() as u64).min(DYNAMIC_CAPACITY) as u32;
        if dynamic_count > 0 {
            render_pass.set_vertex_buffer(0, res.dynamic_buffer.slice(..));
            render_pass.draw(0..dynamic_count, 0..1);
        }
    }
}

//append one map-plane line segment once; both endpoints share anchor_x so the shader wraps the segment rigidly to the period nearest the camera
fn push_flat_segment(out: &mut Vec<ArcVertex>, seg: [glam::DVec2; 2], color: [f32; 4]) {
    let anchor_x = seg[0].x as f32;
    out.push(ArcVertex {
        pos: [seg[0].x as f32, seg[0].y as f32, 0.0],
        color,
        anchor_x,
    });
    out.push(ArcVertex {
        pos: [seg[1].x as f32, seg[1].y as f32, 0.0],
        color,
        anchor_x,
    });
}

//densify a great-circle arc and append it to out: unit vectors for the globe view, map-plane positions (split at the antimeridian) for the flat view
fn push_arc(out: &mut Vec<ArcVertex>, a: DVec3, b: DVec3, color: [f32; 4], view: View, params: ProjectionParams) {
    match view {
        View::Globe => {
            //bound the 3D sagitta: well-behaved under perspective
            let poly = arc_densify(a, b, RENDER_MAX_DEV);
            for seg in poly.windows(2) {
                //anchor_x is unused in the globe view (mode == 0)
                out.push(ArcVertex {
                    pos: [seg[0].x as f32, seg[0].y as f32, seg[0].z as f32],
                    color,
                    anchor_x: 0.0,
                });
                out.push(ArcVertex {
                    pos: [seg[1].x as f32, seg[1].y as f32, seg[1].z as f32],
                    color,
                    anchor_x: 0.0,
                });
            }
        }
        View::Flat(proj) => {
            //bound the deviation after projection so the polyline follows the curved projected arc near the poles
            let poly = proj.densify_for_map(a, b, FLAT_RENDER_MAX_DEV, RENDER_MAX_DEV, params);
            for seg in poly.windows(2) {
                match proj.split_chord(seg[0], seg[1], params) {
                    FlatChord::One(s) => push_flat_segment(out, s, color),
                    FlatChord::Two(s0, s1) => {
                        push_flat_segment(out, s0, color);
                        push_flat_segment(out, s1, color);
                    }
                }
            }
        }
    }
}

//return all edges of the graph, densified, in the default edge color
pub fn build_static(graph: &Graph, view: View, params: ProjectionParams) -> Vec<ArcVertex> {
    let mut out = Vec::new();
    for e in graph.edges.keys() {
        let (v0, v1) = graph.edge_vertices(e);
        push_arc(&mut out, graph.vertex_position(v0), graph.vertex_position(v1), EDGE_COLOR, view, params);
    }
    out
}

//return the transient overlay: the hovered edge highlighted plus the ghost arcs a click/release would create (one for the Add tool, one per former neighbor for the Move tool)
pub fn build_overlay(
    graph: &Graph,
    hovered_edge: Option<EdgeId>,
    ghost_arcs: &[(DVec3, DVec3, bool)],
    view: View,
    params: ProjectionParams,
) -> Vec<ArcVertex> {
    let mut out = Vec::new();
    if let Some(e) = hovered_edge
        && graph.edges.contains_key(e)
    {
        let (v0, v1) = graph.edge_vertices(e);
        push_arc(
            &mut out,
            graph.vertex_position(v0),
            graph.vertex_position(v1),
            EDGE_HOVER_COLOR,
            view,
            params,
        );
    }
    for &(a, b, valid) in ghost_arcs {
        let color = if valid { GHOST_ARC_COLOR } else { GHOST_ARC_INVALID_COLOR };
        push_arc(&mut out, a, b, color, view, params);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{render::flat::Projection, sphere::primitives::lat_lon_to_unit};
    use std::f32::consts::PI;

    #[test]
    fn static_geometry_is_a_paired_line_list_in_edge_colour() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 1.0)); //a long arc, so it densifies past two points
        g.add_edge(a, b).unwrap();
        let verts = build_static(&g, View::Globe, ProjectionParams::default());
        assert!(verts.len() >= 2 && verts.len().is_multiple_of(2), "line list comes in segment pairs");
        assert!(verts.iter().all(|v| v.color == EDGE_COLOR));
        assert!(
            verts
                .iter()
                .all(|v| (v.pos[0].powi(2) + v.pos[1].powi(2) + v.pos[2].powi(2) - 1.0).abs() < 1e-4)
        );
    }

    #[test]
    fn overlay_carries_hover_and_ghost_colours() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.0, -0.1));
        let b = g.add_vertex(lat_lon_to_unit(0.0, 0.1));
        let e = g.add_edge(a, b).unwrap();
        let ghost = (lat_lon_to_unit(0.1, 0.0), lat_lon_to_unit(0.2, 0.0), true);
        let invalid = (lat_lon_to_unit(0.3, 0.0), lat_lon_to_unit(0.4, 0.0), false);
        let verts = build_overlay(&g, Some(e), &[ghost, invalid], View::Globe, ProjectionParams::default());
        assert!(verts.iter().any(|v| v.color == EDGE_HOVER_COLOR), "hovered edge present");
        assert!(verts.iter().any(|v| v.color == GHOST_ARC_COLOR), "valid ghost arc present");
        assert!(verts.iter().any(|v| v.color == GHOST_ARC_INVALID_COLOR), "refused ghost arc drawn red");
        //empty overlay when nothing is hovered and no preview
        assert!(build_overlay(&g, None, &[], View::Globe, ProjectionParams::default()).is_empty());
    }

    #[test]
    fn flat_geometry_is_planar_and_split_at_the_seam() {
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.1, (PI - 0.2) as f64));
        let b = g.add_vertex(lat_lon_to_unit(0.1, -((PI - 0.2) as f64))); //short arc across the antimeridian
        g.add_edge(a, b).unwrap();
        let verts = build_static(&g, View::Flat(Projection::Equirectangular), ProjectionParams::default());
        assert!(verts.len().is_multiple_of(2), "line list comes in segment pairs, a single copy");
        assert!(verts.iter().all(|v| v.pos[2] == 0.0), "flat positions live in the z = 0 map plane");
        //a single stored copy lives in the primary [-PI, PI] longitude domain
        assert!(verts.iter().all(|v| v.pos[0].abs() <= PI + 1e-6));
        for seg in verts.chunks(2) {
            assert!(
                (seg[0].pos[0] - seg[1].pos[0]).abs() < PI,
                "no segment streaks across the map: {} -> {}",
                seg[0].pos[0],
                seg[1].pos[0]
            );
            assert_eq!(
                seg[0].anchor_x, seg[1].anchor_x,
                "both endpoints share an anchor so the shader wraps the segment rigidly"
            );
        }
    }
}
