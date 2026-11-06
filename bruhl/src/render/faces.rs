use crate::{
    map::Map,
    render::{buffer::GrowableBuffer, globe::LIMB_VERTEX_COUNT, renderer::CameraFrame},
};
use bytemuck::{Pod, Zeroable};
use std::f64::consts::PI;

pub(crate) const SHADER_SOURCE: &str = concat!(include_str!("projection.wgsl"), "\n", include_str!("faces.wgsl")); //shared projection math prepended to this pass's own source

//instance flags consumed by faces.wgsl; must match the GLOBE_FULL/FLAT_FULL constants there
const GLOBE_FULL: u32 = 1; //cap too large (or whole-sphere face): use the full silhouette disk on the globe
const FLAT_FULL: u32 = 2; //face wraps the antimeridian / a pole (or is whole-sphere): use the full map quad on the flat view
const CAP_FULL_RADIUS: f64 = 1.4; //cap angular radius beyond which the globe proxy falls back to the full silhouette disk

//per-face render metadata narrowed from the map, view-independent. the faces pass turns the non-transparent ones into instances. cycle_start/count index bake_faces's flat cycles list
#[derive(Clone, Copy, Debug)]
pub(crate) struct FaceMeta {
    pub tag: u64,
    pub cap_center: [f32; 3], //unit cap centre (globe proxy)
    pub cap_radius: f32,      //cap angular radius, radians
    pub bbox: [f32; 4],       //lon_min, lon_max, lat_min, lat_max (flat proxy)
    pub cycle_start: u32,
    pub cycle_count: u32,
    pub flags: u32,
}

//narrow every area's fill geometry for the faces pass: the concatenated boundary ring vertices (xyz + filament flag), the (start, count) per cycle into them, and one FaceMeta per area (proxy bounds + cycle range). view-independent: membership runs on unit-sphere points in both views, so this is keyed only on the map. each MapView resolves each face's colour and skips the transparent ones before drawing
//each vertex's .w marks whether the directed edge leaving it is a filament edge (its reverse is also in the cycle: a spur woven into a real ring, or the bridge joining a hole to its outer ring). pip excludes those from its exterior-reference search, and the flag spares the shader an O(count) reverse-scan per edge per fragment, every frame
pub(crate) fn bake_faces(map: &Map) -> (Vec<[f32; 4]>, Vec<[u32; 2]>, Vec<FaceMeta>) {
    let (ring_points, ring_filament, ring_spans) = map.ring_buffers();
    let points = ring_points
        .iter()
        .zip(ring_filament)
        .map(|(p, &filament)| [p.x as f32, p.y as f32, p.z as f32, if filament { 1.0 } else { 0.0 }])
        .collect();
    let cycles = ring_spans.iter().map(|span| [span.start, span.end - span.start]).collect();
    let meta = map
        .areas()
        .iter()
        .enumerate()
        .map(|(a, area)| {
            let b = map.area_bounds(crate::map::AreaId(a as u32));
            let mut flags = 0;
            if b.outer {
                flags |= GLOBE_FULL | FLAT_FULL; //its interior is not bounded by the proxies of its boundary
            }
            if b.cap_radius > CAP_FULL_RADIUS {
                flags |= GLOBE_FULL;
            }
            if b.lon_max - b.lon_min > PI {
                flags |= FLAT_FULL; //spans over half the globe in longitude (antimeridian/pole face): fill the whole map width/height
            }
            let span = map.area_ring_span(a);
            FaceMeta {
                tag: area.tag,
                cap_center: b.cap_center.as_vec3().to_array(),
                cap_radius: b.cap_radius as f32,
                bbox: [b.lon_min, b.lon_max, b.lat_min, b.lat_max].map(|v| v as f32),
                cycle_start: span.start,
                cycle_count: span.end - span.start,
                flags,
            }
        })
        .collect();
    (points, cycles, meta)
}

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

//shared GPU program for the faces pass: the pipeline and the baked boundary geometry
pub(crate) struct FacesProgram {
    pipeline: wgpu::RenderPipeline,
    uniform_bgl: wgpu::BindGroupLayout,  //group 0: per-view camera uniform
    storage_bgl: wgpu::BindGroupLayout,  //group 1: shared boundary storage
    points_buffer: GrowableBuffer,       //all baked boundary vertices; edits-only, sized to an exact fit
    cycles_buffer: GrowableBuffer,       //all baked boundary cycles; edits-only, sized to an exact fit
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
            storage_bind_group,
        }
    }

    //replace the baked face geometry
    pub(crate) fn upload_geometry(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, points: &[[f32; 4]], cycles: &[[u32; 2]]) {
        self.points_buffer.upload(device, queue, points);
        self.cycles_buffer.upload(device, queue, cycles);
        self.storage_bind_group = make_storage_bind_group(device, &self.storage_bgl, &self.points_buffer, &self.cycles_buffer);
    }
}

//one view's faces-pass state: its camera uniform + group-0 bind group, plus its own per-face instance list. the instances are colour-dependent (so they vary by MapMode), but the boundary storage they index lives shared in the FacesProgram
pub(crate) struct FacesLayer {
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    instance_buffer: GrowableBuffer, //one per drawn face; rebuilt on a map/colour change, sized to an exact fit
    instance_count: u32,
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
        let instance_buffer = GrowableBuffer::new(device, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, 1.0, "faces.instances");
        Self {
            uniform_buffer,
            uniform_bind_group,
            instance_buffer,
            instance_count: 0,
        }
    }

    //replace this view's instance list (one per non-transparent face under the active MapMode). rebuilt only on a map/colour change
    pub(crate) fn upload_instances(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, instances: &[FaceInstance]) {
        self.instance_count = self.instance_buffer.upload(device, queue, instances);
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

    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &FacesProgram) {
        if self.instance_count == 0 {
            return;
        }
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
        render_pass.set_bind_group(1, &program.storage_bind_group, &[]);
        render_pass.set_vertex_buffer(0, self.instance_buffer.buffer().slice(..));
        render_pass.draw(0..LIMB_VERTEX_COUNT, 0..self.instance_count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        map::{Area, Edge, EdgeId, MapBuilder, Vertex, VertexId},
        sphere::primitives::{lat_lon_to_unit, point_in_spherical_polygon_eps},
    };
    use glam::DVec3;

    fn verts(positions: &[DVec3]) -> Vec<Vertex> {
        positions.iter().enumerate().map(|(i, &pos)| Vertex { pos, tag: i as u64 }).collect()
    }

    fn edge(v0: u32, v1: u32, tag: u64) -> Edge {
        Edge {
            v0: VertexId(v0),
            v1: VertexId(v1),
            tag,
        }
    }

    fn area(oriented: &[(u32, bool)], tag: u64) -> Area {
        Area {
            cycles: vec![oriented.iter().map(|&(e, r)| (EdgeId(e), r)).collect()],
            tag,
        }
    }

    fn build(positions: &[DVec3], edges: Vec<Edge>, areas: Vec<Area>) -> Map {
        MapBuilder {
            vertices: verts(positions),
            edges,
            areas,
        }
        .build()
    }

    #[test]
    fn expands_each_area_into_one_ring() {
        let a = lat_lon_to_unit(0.1, -0.1); //NW
        let b = lat_lon_to_unit(0.1, 0.1); //NE
        let c = lat_lon_to_unit(-0.1, 0.1); //SE
        let d = lat_lon_to_unit(-0.1, -0.1); //SW
        let edges = vec![edge(0, 2, 100), edge(0, 1, 101), edge(1, 2, 102), edge(0, 3, 103), edge(3, 2, 104)];
        let m = build(
            &[a, b, c, d],
            edges,
            vec![
                area(&[(0, false), (2, true), (1, true)], 1),
                area(&[(3, false), (4, false), (0, true)], 2),
            ],
        );
        let (points, cycles, meta) = bake_faces(&m);
        assert_eq!(meta.len(), 2, "two areas, two instances");
        let m1 = meta.iter().find(|m| m.tag == 1).expect("area 1 baked");
        assert_eq!(m1.cycle_count, 1, "triangle abc has one boundary cycle");
        let rng = cycles[m1.cycle_start as usize];
        assert_eq!(rng, [0, 3], "one cycle of three vertices starting at index 0");
        //the ring walks a->c->b (start vertex of each oriented edge a-c, c-b, b-a)
        let got: Vec<DVec3> = points[rng[0] as usize..(rng[0] + rng[1]) as usize]
            .iter()
            .map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64))
            .collect();
        for (g, want) in got.iter().zip([a, c, b]) {
            assert!((*g - want).length() < 1e-6, "ring vertex {g:?} != {want:?}");
        }
        //the two triangles bake into disjoint cycle ranges
        let m2 = meta.iter().find(|m| m.tag == 2).expect("area 2 baked");
        assert_ne!(m1.cycle_start, m2.cycle_start, "the two faces own distinct cycle ranges");
        //the cap centre points outward toward the faces' shared region near (lat 0, lon 0) ~ +X
        assert!(DVec3::new(m1.cap_center[0] as f64, m1.cap_center[1] as f64, m1.cap_center[2] as f64).dot(DVec3::X) > 0.9);
        assert_eq!(m1.flags, 0, "a small face needs neither full-disk nor full-map fallback");
    }

    //the flat proxy bbox must enclose the curved boundary, not just the corner vertices: a northern lat/lon quad's top edge bows poleward, so the baked lat_max must exceed the corner latitude or the flat fill stops at the chord
    #[test]
    fn bbox_latitude_covers_the_arc_bulge() {
        let (lat0, lat1) = (25.0_f64.to_radians(), 55.0_f64.to_radians());
        let (lon0, lon1) = ((-25.0_f64).to_radians(), 25.0_f64.to_radians());
        //corners SW, SE, NE, NW wound interior-on-the-left, one cycle SW->SE->NE->NW
        let ring = [
            lat_lon_to_unit(lat0, lon0),
            lat_lon_to_unit(lat0, lon1),
            lat_lon_to_unit(lat1, lon1),
            lat_lon_to_unit(lat1, lon0),
        ];
        let edges = vec![edge(0, 1, 500), edge(1, 2, 501), edge(2, 3, 502), edge(3, 0, 503)];
        let m = build(&ring, edges, vec![area(&[(0, false), (1, false), (2, false), (3, false)], 1)]);
        let (_pts, _cyc, meta) = bake_faces(&m);
        let bbox_lat_max = meta[0].bbox[3] as f64;
        assert!(
            bbox_lat_max > lat1 + 1e-3,
            "lat_max {bbox_lat_max} must clear the corner latitude {lat1} to cover the north-bowing top edge"
        );
        //bottom edge bows north too, so its endpoints remain the southern extreme
        assert!((meta[0].bbox[2] as f64 - lat0).abs() < 1e-4, "lat_min stays at the southern corners");
        let crescent_lat = 0.5 * (lat1 + bbox_lat_max); //strictly between the corner and the arc peak
        let crescent = lat_lon_to_unit(crescent_lat, 0.5 * (lon0 + lon1));
        assert!(
            point_in_spherical_polygon_eps(crescent, &ring, 1e-4),
            "the crescent point is inside the face, so it must be filled"
        );
        assert!(
            crescent_lat > lat1,
            "the crescent sits above the corner latitude (outside a vertex-only bbox)"
        );
        assert!(
            crescent_lat <= bbox_lat_max,
            "the baked bbox now covers the crescent, so the proxy quad rasterizes it"
        );
    }

    #[test]
    fn flags_the_outer_face_for_a_full_screen_proxy() {
        //a single small triangle near +X splits the sphere into a small inside face and the large outside face
        let positions = [lat_lon_to_unit(0.1, -0.1), lat_lon_to_unit(0.1, 0.1), lat_lon_to_unit(-0.1, 0.0)];
        let edges = vec![edge(0, 1, 200), edge(1, 2, 201), edge(2, 0, 202)];
        let m = build(
            &positions,
            edges,
            vec![
                area(&[(0, false), (1, false), (2, false)], 1),
                area(&[(2, true), (1, true), (0, true)], 2),
            ],
        );
        let (_pts, _cyc, meta) = bake_faces(&m);
        //exactly the outer face (whichever orientation it is) reaches its own antipode, so only it falls back to the full-screen proxies
        let full: Vec<u64> = meta.iter().filter(|m| m.flags & (GLOBE_FULL | FLAT_FULL) != 0).map(|m| m.tag).collect();
        assert_eq!(full.len(), 1, "exactly one face is the outer one");
    }

    //an area with no boundary is inside everywhere, so it fills both views
    #[test]
    fn flags_a_whole_sphere_area_for_both_full_screen_proxies() {
        let m = build(&[], vec![], vec![Area { cycles: vec![], tag: 7 }]);
        let (points, cycles, meta) = bake_faces(&m);
        assert!(points.is_empty() && cycles.is_empty());
        assert_eq!(meta[0].flags, GLOBE_FULL | FLAT_FULL);
        assert_eq!(meta[0].cycle_count, 0);
    }

    //each filament edge (a spur woven into a real ring) has .w = 1.0, so faces.wgsl can skip it as an exterior-reference candidate without rescanning the ring per fragment. the real ring edges stay 0.0
    #[test]
    fn flags_filament_edges_in_the_w_lane() {
        let positions = [
            lat_lon_to_unit(0.1, -0.1),
            lat_lon_to_unit(0.1, 0.1),
            lat_lon_to_unit(-0.1, 0.0),
            lat_lon_to_unit(0.0, 0.5), //spur tip
        ];
        let edges = vec![edge(0, 1, 400), edge(1, 2, 401), edge(2, 0, 402), edge(0, 3, 403)];
        //the ring with the spur woven in at a: a->tip->a->b->c->a. the two spur edges (3,false)/(3,true) are filament edges
        let m = build(
            &positions,
            edges,
            vec![area(&[(3, false), (3, true), (0, false), (1, false), (2, false)], 1)],
        );
        let (points, cycles, _meta) = bake_faces(&m);
        let [start, count] = cycles[0];
        let flags: Vec<f32> = (0..count).map(|i| points[(start + i) as usize][3]).collect();
        //ring is a->tip->a->b->c (start vertex of each oriented edge); edges 0 (a->tip) and 1 (tip->a) are the spur, rest are real
        assert_eq!(flags, vec![1.0, 1.0, 0.0, 0.0, 0.0], "only the two spur edges are flagged");
    }
}
