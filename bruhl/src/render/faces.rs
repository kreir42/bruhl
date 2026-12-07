use crate::Color;
use crate::render::{View, buffer::GrowableBuffer, fill_grid::FillGrid, globe::LIMB_VERTEX_COUNT, renderer::CameraFrame};
use bytemuck::{Pod, Zeroable};

pub(crate) const SHADER_SOURCE: &str = concat!(
    include_str!("projection.wgsl"),
    "\n",
    include_str!("color.wgsl"),
    "\n",
    include_str!("faces.wgsl")
); //shared projection math and color decoding prepended to this pass's own source

pub(crate) const DEFAULT_PATTERN_PERIOD_PX: f32 = 10.0;

//a pattern drawn over an area's fill in a second color, to mark territory that is occupied, contested or claimed while keeping its own color. every pattern lies in one coordinate system on the surface shared by every area, so the marks of neighboring areas run on across their borders: the stripes follow rhumb lines on a bearing of 45° (straight diagonals on the Mercator map; they spiral into the poles, where they fade to their mean color), spaced about MapMode::set_pattern_period apart on screen at any zoom
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pattern {
    Stripes,     //"/": north-east to south-west, half the period wide
    BackStripes, //"\": north-west to south-east, half the period wide
    Crosshatch,  //both diagonals, a quarter of the period wide each
    Dots,        //dots half the period across, the period apart along both diagonals
}

impl Pattern {
    //the id faces.wgsl tells the patterns apart by; 0 is a plain fill
    fn shader_id(self) -> u32 {
        match self {
            Pattern::Stripes => 1,
            Pattern::BackStripes => 2,
            Pattern::Crosshatch => 3,
            Pattern::Dots => 4,
        }
    }
}

//an area's pattern and the color its marks draw in (rgba, over the area's own color, which may be transparent)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaPattern {
    pub pattern: Pattern,
    pub color: Color,
}

impl AreaPattern {
    pub const fn new(pattern: Pattern, color: Color) -> Self {
        Self { pattern, color }
    }
}

//one area's pattern, read beside its color at the area's index; matches AreaPattern in faces.wgsl, whose storage array strides it to 32 bytes
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct PatternInstance {
    color: [f32; 4],
    id: u32, //Pattern::shader_id, or 0 for none
    _pad: [u32; 3],
}

impl From<Option<AreaPattern>> for PatternInstance {
    fn from(pattern: Option<AreaPattern>) -> Self {
        match pattern {
            Some(p) => Self {
                color: p.color.to_array(),
                id: p.pattern.shader_id(),
                _pad: [0; 3],
            },
            None => Self::zeroed(),
        }
    }
}

impl PatternInstance {
    fn visible(&self) -> bool {
        self.id != 0 && self.color[3] > 0.0
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 3],      //camera world position
    area_count: u32,    //areas in the map; a pixel resolving to none of them draws nothing
    counts: [u32; 4],   //.0 = view mode (View::shader_mode); .1 = bitcast f32 center longitude (flat mode); .2 = the fill grid's side
    params: [f32; 4], //.0 = flat-mode projection tunable (see projection.wgsl flat_half_height); .1 = pattern period in physical pixels; .2-.3 = viewport size in physical pixels
    proj_rot: [f32; 4], //the azimuthal map's rotation (see projection.wgsl)
}

//shared GPU program for the faces pass: the pipeline and the baked fill grid
pub(crate) struct FacesProgram {
    pipeline: wgpu::RenderPipeline,
    view_bgl: wgpu::BindGroupLayout,     //group 0: per-view camera uniform, colors and patterns
    storage_bgl: wgpu::BindGroupLayout,  //group 1: the shared fill grid
    grid_buffers: [GrowableBuffer; 3],   //the fill grid's edges, cells and cell_edges; edits-only, sized to an exact fit
    storage_bind_group: wgpu::BindGroup, //group 1, rebuilt when upload_grid may have reallocated a storage buffer
    grid_side: u32,                      //the fill grid's cells along a cube face's side
}

//a bind group over these buffers, bound in order from binding 0
fn bind_buffers(device: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

//a fragment-visible buffer binding: the uniform, or a read-only storage array
fn buffer_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl FacesProgram {
    pub(crate) fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        //the proxy geometry is generated in the vertex shader; fs_main ray-casts the true sphere per fragment
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let grid_buffers = ["faces.grid_edges", "faces.grid_cells", "faces.cell_edges"].map(|label| GrowableBuffer::new(device, storage, 1.0, label));
        let read_only = wgpu::BufferBindingType::Storage { read_only: true };
        let view_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("faces.view_bgl"),
            entries: &[
                buffer_entry(0, wgpu::BufferBindingType::Uniform),
                buffer_entry(1, read_only),
                buffer_entry(2, read_only),
            ],
        });
        let storage_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("faces.storage_bgl"),
            entries: &(0..3).map(|binding| buffer_entry(binding, read_only)).collect::<Vec<_>>(),
        });
        let storage_bind_group = bind_buffers(
            device,
            "faces.storage_bind_group",
            &storage_bgl,
            &grid_buffers.each_ref().map(|b| b.buffer()),
        );

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("faces.shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("faces.pl"),
            bind_group_layouts: &[Some(&view_bgl), Some(&storage_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("faces.pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: super::target_options(target_format),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, //the proxy is a flat fan or quad; nothing to cull
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: super::target_options(target_format),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), //so a pattern's antialiased edge over a transparent fill fades in its own color
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            view_bgl,
            storage_bgl,
            grid_buffers,
            storage_bind_group,
            grid_side: 1,
        }
    }

    //replace the baked fill grid
    pub(crate) fn upload_grid(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &FillGrid) {
        let [edges, cells, cell_edges] = &mut self.grid_buffers;
        edges.upload(device, queue, &grid.edges);
        cells.upload(device, queue, &grid.cells);
        cell_edges.upload(device, queue, &grid.cell_edges);
        self.storage_bind_group = bind_buffers(
            device,
            "faces.storage_bind_group",
            &self.storage_bgl,
            &self.grid_buffers.each_ref().map(|b| b.buffer()),
        );
        self.grid_side = grid.side;
    }
}

//one view's faces-pass state: its camera uniform, one color and one pattern per area under the view's MapMode, and the group-0 bind group over the three. the fill grid lives shared in the FacesProgram
pub(crate) struct FacesLayer {
    uniform_buffer: wgpu::Buffer,
    color_buffer: GrowableBuffer, //one RGBA per area, in AreaId order; replaced on a map or mode change, patched per changed range otherwise
    pattern_buffer: GrowableBuffer, //one PatternInstance per area, kept like the colors
    bind_group: wgpu::BindGroup,  //group 0, rebuilt on each upload, which may reallocate a buffer
    layout: wgpu::BindGroupLayout,
    filled: Vec<bool>,    //per AreaId, whether its color has any alpha
    patterned: Vec<bool>, //per AreaId, whether it has a pattern whose color has any alpha
    shown: usize,         //areas filled or patterned; with none the pass draws nothing
    vertex_count: u32,    //the proxy's vertices in the last prepare's view: the globe's silhouette fan, or the flat map's quad
}

impl FacesLayer {
    pub(crate) fn new(device: &wgpu::Device, program: &FacesProgram) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("faces.uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let color_buffer = GrowableBuffer::new(device, usage, 1.0, "faces.colors");
        let pattern_buffer = GrowableBuffer::new(device, usage, 1.0, "faces.patterns");
        let layout = program.view_bgl.clone();
        let bind_group = bind_buffers(
            device,
            "faces.view_bind_group",
            &layout,
            &[&uniform_buffer, color_buffer.buffer(), pattern_buffer.buffer()],
        );
        Self {
            uniform_buffer,
            color_buffer,
            pattern_buffer,
            bind_group,
            layout,
            filled: Vec::new(),
            patterned: Vec::new(),
            shown: 0,
            vertex_count: LIMB_VERTEX_COUNT,
        }
    }

    fn rebind(&mut self, device: &wgpu::Device) {
        self.bind_group = bind_buffers(
            device,
            "faces.view_bind_group",
            &self.layout,
            &[&self.uniform_buffer, self.color_buffer.buffer(), self.pattern_buffer.buffer()],
        );
    }

    //replace every area's color, sized to the map
    pub(crate) fn upload_colors(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, colors: &[[f32; 4]]) {
        self.color_buffer.upload(device, queue, colors);
        self.rebind(device);
        self.filled = colors.iter().map(|c| c[3] > 0.0).collect();
        self.recount();
    }

    //overwrite the colors of the areas from start on
    pub(crate) fn write_colors(&mut self, queue: &wgpu::Queue, start: usize, colors: &[[f32; 4]]) {
        self.color_buffer.write(queue, start, colors);
        self.update(start, colors.iter().map(|c| c[3] > 0.0), true);
    }

    //replace every area's pattern, sized to the map
    pub(crate) fn upload_patterns(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, patterns: &[PatternInstance]) {
        self.pattern_buffer.upload(device, queue, patterns);
        self.rebind(device);
        self.patterned = patterns.iter().map(PatternInstance::visible).collect();
        self.recount();
    }

    //overwrite the patterns of the areas from start on
    pub(crate) fn write_patterns(&mut self, queue: &wgpu::Queue, start: usize, patterns: &[PatternInstance]) {
        self.pattern_buffer.write(queue, start, patterns);
        self.update(start, patterns.iter().map(PatternInstance::visible), false);
    }

    fn is_shown(&self, a: usize) -> bool {
        self.filled.get(a).copied().unwrap_or(false) || self.patterned.get(a).copied().unwrap_or(false)
    }

    //an area shows when its fill or its pattern does. a full sync uploads the colors before the patterns, so the two can differ in length in between
    fn recount(&mut self) {
        self.shown = (0..self.filled.len().max(self.patterned.len())).filter(|&a| self.is_shown(a)).count();
    }

    //set the fill (or pattern) flags of the areas from start on, keeping the count of those shown
    fn update(&mut self, start: usize, flags: impl Iterator<Item = bool>, fill: bool) {
        for (a, now) in (start..).zip(flags) {
            let before = self.is_shown(a);
            if let Some(flag) = if fill { self.filled.get_mut(a) } else { self.patterned.get_mut(a) } {
                *flag = now;
            }
            self.shown = self.shown + usize::from(self.is_shown(a)) - usize::from(before);
        }
    }

    //write the per-frame camera uniform. pattern_period_px is the mode's, in logical pixels
    pub(crate) fn prepare(&mut self, queue: &wgpu::Queue, cam: &CameraFrame, program: &FacesProgram, area_count: usize, pattern_period_px: f32) {
        self.vertex_count = match cam.view {
            View::Globe => LIMB_VERTEX_COUNT,
            View::Flat(_) => 6,
        };
        let uniforms = Uniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            inv_view_proj: cam.inv_view_proj.to_cols_array_2d(),
            eye: cam.eye.into(),
            area_count: area_count.min(self.filled.len()).min(self.patterned.len()) as u32,
            counts: [cam.view.shader_mode(), cam.center_lon.to_bits(), program.grid_side, 0],
            params: [cam.proj_param, pattern_period_px * cam.px_scale, cam.viewport.x, cam.viewport.y],
            proj_rot: cam.proj_rot,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    //one draw over the view's whole footprint. the MapView draws only when its colors were sized for the map the program baked
    pub(crate) fn paint(&self, render_pass: &mut wgpu::RenderPass<'static>, program: &FacesProgram) {
        if self.shown == 0 {
            return;
        }
        render_pass.set_pipeline(&program.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_bind_group(1, &program.storage_bind_group, &[]);
        render_pass.draw(0..self.vertex_count, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sphere::primitives::to_point;
    use crate::{
        map::{Area, Edge, EdgeId, Map, MapBuilder, Vertex, VertexId},
        sphere::primitives::lat_lon_to_unit,
    };
    use glam::DVec3;

    fn verts(positions: &[DVec3]) -> Vec<Vertex> {
        positions
            .iter()
            .enumerate()
            .map(|(i, &pos)| Vertex {
                pos: to_point(pos),
                tag: i as u64,
            })
            .collect()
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
            id: None,
        }
    }

    fn build(positions: &[DVec3], edges: Vec<Edge>, areas: Vec<Area>) -> Map {
        MapBuilder {
            vertices: verts(positions),
            edges,
            areas,
            ..MapBuilder::default()
        }
        .build()
    }

    #[test]
    fn pattern_ids_match_the_shader() {
        let names = [
            (Pattern::Stripes, "STRIPES"),
            (Pattern::BackStripes, "BACK_STRIPES"),
            (Pattern::Crosshatch, "CROSSHATCH"),
            (Pattern::Dots, "DOTS"),
        ];
        for (pattern, name) in names {
            let line = format!("const {name}: u32 = {}u;", pattern.shader_id());
            assert!(SHADER_SOURCE.contains(&line), "faces.wgsl lacks `{line}`");
        }
    }

    //an area is drawn for its pattern only when the pattern shows, so a transparent one leaves a transparent area undrawn
    #[test]
    fn a_pattern_shows_only_with_some_alpha() {
        assert!(!PatternInstance::from(None).visible());
        assert!(!PatternInstance::from(Some(AreaPattern::new(Pattern::Dots, Color::rgba(1.0, 1.0, 1.0, 0.0)))).visible());
        let shown = PatternInstance::from(Some(AreaPattern::new(Pattern::Crosshatch, Color::rgba(1.0, 0.0, 0.0, 0.5))));
        assert!(shown.visible());
        assert_eq!((shown.id, shown.color), (Pattern::Crosshatch.shader_id(), [1.0, 0.0, 0.0, 0.5]));
    }

    #[test]
    fn bakes_each_area_into_the_grid() {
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
        let grid = FillGrid::build(&m, 1e-7);
        //edge a-c has the first triangle on its left looking along a->c, the second on its right
        assert_eq!((grid.edges[0][3], grid.edges[1][3]), (0, 1));
        let centroid = |p: [DVec3; 3]| (p[0] + p[1] + p[2]).normalize();
        assert_eq!(grid.area_at(centroid([a, b, c])), Some(0));
        assert_eq!(grid.area_at(centroid([a, c, d])), Some(1));
        assert_eq!(grid.area_at(-a), None, "no area covers the far side");
    }

    //an area with no boundary is inside everywhere
    #[test]
    fn a_whole_sphere_area_fills_every_cell() {
        let m = build(
            &[],
            vec![],
            vec![Area {
                cycles: vec![],
                tag: 7,
                id: None,
            }],
        );
        let grid = FillGrid::build(&m, 1e-7);
        assert!(grid.edges.is_empty() && grid.cell_edges.is_empty());
        assert!(grid.cells.chunks(2).all(|c| c[0][2] == 0), "every anchor is in the one area");
        assert_eq!(grid.area_at(DVec3::Y), Some(0));
    }

    //a spur woven into a ring has its area on both sides, so crossing it changes nothing. the ring runs clockwise round the triangle, so its area is everything outside it, the spur's sides included
    #[test]
    fn a_spur_leaves_membership_alone() {
        let positions = [
            lat_lon_to_unit(0.1, -0.1),
            lat_lon_to_unit(0.1, 0.1),
            lat_lon_to_unit(-0.1, 0.0),
            lat_lon_to_unit(0.0, 0.5), //spur tip
        ];
        let edges = vec![edge(0, 1, 400), edge(1, 2, 401), edge(2, 0, 402), edge(0, 3, 403)];
        //the ring with the spur woven in at a: a->tip->a->b->c->a
        let m = build(
            &positions,
            edges,
            vec![area(&[(3, false), (3, true), (0, false), (1, false), (2, false)], 1)],
        );
        let grid = FillGrid::build(&m, 1e-7);
        assert_eq!((grid.edges[6][3], grid.edges[7][3]), (0, 0), "the spur has its area on both sides");
        assert_eq!(m.area_at(to_point(lat_lon_to_unit(0.0, 0.0)), 1e-7), None);
        assert_eq!(grid.area_at(lat_lon_to_unit(0.0, 0.0)), None, "in the triangle");
        for lat in [0.01, -0.01] {
            assert_eq!(grid.area_at(lat_lon_to_unit(lat, 0.3)), Some(0), "lat {lat}, beside the spur");
        }
    }
}
