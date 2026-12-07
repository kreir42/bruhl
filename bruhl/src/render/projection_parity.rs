//CPU/GPU parity for the shared flat-projection math (render/flat.rs vs projection.wgsl) and the sprite pass's screen math (pick.rs vs sprite_screen.wgsl)
//two layers: f32 mirror functions of the projection WGSL checked against the f64 methods (runs everywhere), and compute dispatches through the real shaders (run only where a GPU adapter is available; skip with a notice otherwise)

use super::flat::{Projection, ProjectionParams, View, azimuthal_rotation, mercator_max_lat};
use crate::sphere::primitives::{lat_lon_to_unit, spherical_distance};
use glam::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

//f32 mirrors of projection.wgsl: must keep in sync line-for-line with the WGSL!!

const WGSL_PI: f32 = std::f32::consts::PI; //mirrors "const PI" in projection.wgsl

const WGSL_AZIMUTHAL: u32 = 3; //mirrors "const AZIMUTHAL"

//mirrors fn flat_half_height
fn gpu_flat_half_height(mode: u32, p: f32) -> f32 {
    if mode == 2 || mode == WGSL_AZIMUTHAL {
        return p;
    }
    (WGSL_PI / 2.0) * p
}

//mirrors fn flat_y_to_lat
fn gpu_flat_y_to_lat(mode: u32, y: f32, p: f32) -> f32 {
    if mode == 2 {
        return y.sinh().atan();
    }
    y / p
}

//mirrors fn flat_lat_to_y
fn gpu_flat_lat_to_y(mode: u32, lat: f32, p: f32) -> f32 {
    if mode == 2 {
        return lat.tan().asinh();
    }
    lat * p
}

//non-default params so the equirectangular y-scale (p != 1) and an azimuthal map off the default center, turned and cut short of the antipode are actually exercised against the f64 methods and the real shader
fn test_params() -> ProjectionParams {
    ProjectionParams {
        equirect_std_parallel: 0.5,
        azimuthal_rotation: azimuthal_rotation(0.5, -1.0, 0.7),
        azimuthal_max_dist: 2.5,
        ..ProjectionParams::default()
    }
}

//mirrors fn quat_rotate
fn gpu_quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let qv = [q[0], q[1], q[2]];
    let t = cross(qv, v).map(|c| 2.0 * c);
    let tt = cross(qv, t);
    [0, 1, 2].map(|k| v[k] + q[3] * t[k] + tt[k])
}

//mirrors fn azimuthal_forward
fn gpu_azimuthal_forward(l: [f32; 3]) -> [f32; 2] {
    let s = (l[0] * l[0] + l[1] * l[1]).sqrt();
    let rho = s.atan2(l[2]);
    if s > 0.0 {
        return [l[0] * (rho / s), l[1] * (rho / s)];
    }
    [rho, 0.0]
}

const WGSL_MERCATOR_LAT_CAP: f32 = 1.5706963; //mirrors "const MERCATOR_LAT_CAP"

//mirrors fn unit_to_flat
fn gpu_unit_to_flat(mode: u32, pos: [f32; 3], p: f32, rot: [f32; 4]) -> [f32; 2] {
    if mode == WGSL_AZIMUTHAL {
        return gpu_azimuthal_forward(gpu_quat_rotate(rot, pos));
    }
    let r = (pos[0] * pos[0] + pos[2] * pos[2]).sqrt();
    let mut lat = pos[1].atan2(r);
    if mode == 2 {
        lat = lat.clamp(-WGSL_MERCATOR_LAT_CAP, WGSL_MERCATOR_LAT_CAP);
    }
    let mut lon = 0.0;
    if r > 0.0 {
        lon = (-pos[2]).atan2(pos[0]);
    }
    [lon, gpu_flat_lat_to_y(mode, lat, p)]
}

//mirrors fn lat_lon_to_unit
fn gpu_lat_lon_to_unit(lat: f32, lon: f32) -> [f32; 3] {
    [lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin()]
}

//latitudes spanning the cylindrical projection's mapped range, edges included
fn sample_lats(proj: Projection) -> Vec<f64> {
    let max = match proj {
        Projection::Equirectangular => FRAC_PI_2,
        Projection::Mercator => mercator_max_lat(),
        Projection::AzimuthalEquidistant => unreachable!("the azimuthal map has no latitude axis"),
    };
    (-4..=4).map(|i| i as f64 / 4.0 * max).collect()
}

#[test]
fn wgsl_mirror_y_to_lat_matches_f64() {
    let params = test_params();
    for proj in [Projection::Equirectangular, Projection::Mercator] {
        let mode = View::Flat(proj).shader_mode();
        let p = params.shader_param(proj);
        for lat in sample_lats(proj) {
            let y = proj.lat_to_y(lat, params);
            let gpu = gpu_flat_y_to_lat(mode, y as f32, p);
            assert!(
                (gpu as f64 - lat).abs() < 1e-5,
                "{proj:?} lat {lat}: f32 inverse {gpu} drifted from the f64 forward map"
            );
        }
    }
}

#[test]
fn wgsl_mirror_lat_to_y_matches_f64() {
    let params = test_params();
    for proj in [Projection::Equirectangular, Projection::Mercator] {
        let mode = View::Flat(proj).shader_mode();
        let p = params.shader_param(proj);
        for lat in sample_lats(proj) {
            let gpu = gpu_flat_lat_to_y(mode, lat as f32, p);
            assert!(
                (gpu as f64 - proj.lat_to_y(lat, params)).abs() < 1e-5,
                "{proj:?} lat {lat}: f32 forward {gpu} drifted from the f64 forward map"
            );
        }
    }
}

#[test]
fn wgsl_mirror_half_height_matches_y_limit() {
    let params = test_params();
    for proj in [Projection::Equirectangular, Projection::Mercator, Projection::AzimuthalEquidistant] {
        let mode = View::Flat(proj).shader_mode();
        //GPU computes (PI/2)*scale in f32, the CPU y_limit in f64 then casts: allow a ulp of f32 rounding
        let gpu = gpu_flat_half_height(mode, params.shader_param(proj));
        let cpu = proj.y_limit(params) as f32;
        assert!((gpu - cpu).abs() < 1e-5, "{proj:?} half-height: GPU {gpu} vs CPU {cpu}");
    }
}

#[test]
fn wgsl_mirror_unit_vector_matches_primitives() {
    for i in -4..=4 {
        let lat = i as f64 / 4.0 * FRAC_PI_2; //poles included
        for lon in [-PI, -2.0, -1.0, 0.0, 1.0, 2.0, PI] {
            let exp = lat_lon_to_unit(lat, lon);
            let got = gpu_lat_lon_to_unit(lat as f32, lon as f32);
            for (k, e) in [exp.x, exp.y, exp.z].into_iter().enumerate() {
                assert!((got[k] as f64 - e).abs() < 1e-6, "lat {lat} lon {lon}: component {k} {} vs {e}", got[k]);
            }
        }
    }
}

//unit points over the projection's mapped range, with longitudes on both sides of the seam; the poles are left out, where every longitude is the same point. on the azimuthal map, points all over the sphere but near the antipode of the test center, which the map spreads round its rim
fn forward_samples(proj: Projection) -> Vec<DVec3> {
    if proj == Projection::AzimuthalEquidistant {
        let antipode = -test_params().azimuthal_center();
        return (-4..=4)
            .flat_map(|i| [-PI + 1e-3, -2.0, -0.5, 0.0, 1.0, PI - 1e-3].map(|lon| lat_lon_to_unit(i as f64 / 4.0 * (FRAC_PI_2 - 1e-3), lon)))
            .filter(|&p| spherical_distance(p, antipode) > 0.05)
            .collect();
    }
    let lats = sample_lats(proj);
    let mut out = Vec::new();
    for &lat in &lats[1..lats.len() - 1] {
        for lon in [-PI + 1e-3, -2.0, -0.5, 0.0, 1.0, PI - 1e-3] {
            out.push(lat_lon_to_unit(lat, lon));
        }
    }
    out
}

//two longitudes as the same angle, so -PI and PI agree
fn lon_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(std::f64::consts::TAU);
    d.min(std::f64::consts::TAU - d)
}

#[test]
fn wgsl_mirror_unit_to_flat_matches_f64() {
    let params = test_params();
    for proj in [Projection::Equirectangular, Projection::Mercator, Projection::AzimuthalEquidistant] {
        let mode = View::Flat(proj).shader_mode();
        let p = params.shader_param(proj);
        for pos in forward_samples(proj) {
            let gpu = gpu_unit_to_flat(mode, pos.as_vec3().into(), p, params.shader_rotation());
            let cpu = proj.unit_to_map(pos, params);
            assert!(
                lon_gap(gpu[0] as f64, cpu.x) < 1e-5 && (gpu[1] as f64 - cpu.y).abs() < 1e-5,
                "{proj:?} {pos:?}: f32 forward {gpu:?} vs f64 {cpu:?}"
            );
        }
    }
    //the poles: Mercator sends them far past the map edge, never to a NaN or the wrong side
    let merc = View::Flat(Projection::Mercator).shader_mode();
    let edge = params.shader_param(Projection::Mercator);
    let north = gpu_unit_to_flat(merc, [0.0, 1.0, 0.0], edge, params.shader_rotation());
    let south = gpu_unit_to_flat(merc, [0.0, -1.0, 0.0], edge, params.shader_rotation());
    assert!(north[1] > 2.0 * edge && south[1] < -2.0 * edge, "{north:?} {south:?}");
    assert_eq!((north[0], south[0]), (0.0, 0.0), "a pole takes lon 0, like the CPU");
}

//compute dispatch through the real projection.wgsl

//appended after projection.wgsl: pumps the sample inputs through the GPU implementation itself
const TEST_HARNESS: &str = r#"
@group(0) @binding(0) var<storage, read> inputs: array<vec4<f32>>;        //x = mode (exact small integer), y = map-y, z = lon, w = proj_param
@group(0) @binding(1) var<storage, read_write> outputs: array<vec4<f32>>; //xyz = unit point, w = recovered latitude

@compute @workgroup_size(64)
fn test_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= arrayLength(&inputs) {
        return;
    }
    let mode = u32(inputs[i].x);
    let lat = flat_y_to_lat(mode, inputs[i].y, inputs[i].w);
    outputs[i] = vec4<f32>(lat_lon_to_unit(lat, inputs[i].z), lat);
}

//inputs: xyz = unit point, w = mode; outputs: xy = the flat map point. the inputs' second third holds proj_param in x, one per point, and the last third proj_rot
@compute @workgroup_size(64)
fn forward_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = arrayLength(&inputs) / 3u;
    let i = gid.x;
    if i >= n {
        return;
    }
    outputs[i] = vec4<f32>(unit_to_flat(u32(inputs[i].w), inputs[i].xyz, inputs[n + i].x, inputs[2u * n + i]), 0.0, 0.0);
}

//inputs: row 0 proj_rot, then one row per point: xy = the flat map point, z = mode, w = proj_param. outputs: xyz = the unit point drawn there
@compute @workgroup_size(64)
fn inverse_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i + 1u >= arrayLength(&inputs) {
        return;
    }
    let m = inputs[i + 1u];
    outputs[i] = vec4<f32>(flat_to_unit(u32(m.z), m.xy, m.w, inputs[0]), 0.0);
}

//the ScreenFrame the screen-math entry points read from their inputs' first rows: rows 0-3 the view_proj columns, row 4 (viewport.x, viewport.y, mode, proj_param), row 5 proj_rot
fn input_frame() -> ScreenFrame {
    return ScreenFrame(mat4x4<f32>(inputs[0], inputs[1], inputs[2], inputs[3]), inputs[4].xy, u32(inputs[4].z), inputs[4].w, inputs[5]);
}

//inputs: rows 0-5 the frame (input_frame), then one row per point: xyz = unit point, w = bearing. outputs: x = local_px_per_rad, yz = bearing_dir, w = the smaller local scale
@compute @workgroup_size(64)
fn screen_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i + 6u >= arrayLength(&inputs) {
        return;
    }
    let f = input_frame();
    let p = inputs[i + 6u];
    let s = local_scales(f, p.xyz);
    outputs[i] = vec4<f32>(local_px_per_rad(f, p.xyz), bearing_dir(f, p.xyz, p.w), min(s.x, s.y));
}

//inputs: rows 0-5 as screen_main, then two rows per glyph: its anchor, and the tangent it faces along. outputs: one row per glyph, the screen direction it is turned to
@compute @workgroup_size(64)
fn turn_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if 2u * i + 7u >= arrayLength(&inputs) {
        return;
    }
    let f = input_frame();
    outputs[i] = vec4<f32>(step_dir(f, inputs[2u * i + 6u].xyz, inputs[2u * i + 7u].xyz), 0.0, 0.0);
}

//inputs: rows 0-5 as screen_main, row 6 (center_lon, horizon), row 7 the eye direction, then three rows per sample: its anchor, its plane's x axis, and xy the plane point (radians). outputs: one row per sample, xy where warp puts the point in NDC (warped_clip, the first copy), z 1 where on_map keeps it, else 0
@compute @workgroup_size(64)
fn warp_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if 3u * i + 10u >= arrayLength(&inputs) {
        return;
    }
    let f = input_frame();
    let anchor = inputs[3u * i + 8u].xyz;
    let p = warp(anchor, inputs[3u * i + 9u].xyz, inputs[3u * i + 10u].xy);
    let clip = warped_clip(f, inputs[6].x, anchor, p, false);
    let kept = on_map(f.mode, p, inputs[7].xyz, inputs[6].y, f.proj_param);
    outputs[i] = vec4<f32>(clip.xy / clip.w, select(0.0, 1.0, kept), 0.0);
}
"#;

fn harness_source() -> String {
    format!(
        "{}\n{}\n{}",
        include_str!("projection.wgsl"),
        include_str!("sprite_screen.wgsl"),
        TEST_HARNESS
    )
}

//naga-validate the harness, so adapterless runs (where the dispatch test skips) still catch a broken test shader
#[test]
fn gpu_harness_parses_and_validates() {
    super::shader_tests::validate("projection.wgsl + test harness", &harness_source());
}

//(mode, y, lon) input rows with their f64-computed expected (unit point, latitude)
fn parity_samples() -> (Vec<[f32; 4]>, Vec<[f64; 4]>) {
    let params = test_params();
    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for proj in [Projection::Equirectangular, Projection::Mercator] {
        let mode = View::Flat(proj).shader_mode();
        let proj_param = params.shader_param(proj);
        for i in -4..=4 {
            let y = (i as f64 / 4.0 * proj.y_limit(params)) as f32; //map edges included
            for lon in [-PI as f32, -2.0, 0.0, 1.0, PI as f32] {
                inputs.push([mode as f32, y, lon, proj_param]);
                let lat = proj.y_to_lat(y as f64, params); //from the f32 input value, so the GPU and CPU start from the same point
                let p = lat_lon_to_unit(lat, lon as f64);
                expected.push([p.x, p.y, p.z, lat]);
            }
        }
    }
    (inputs, expected)
}

//run one harness entry point over inputs and read back one vec4 per output row, or None (with a notice) where no GPU adapter is available
fn dispatch(test: &str, entry: &str, inputs: &[[f32; 4]], outputs: usize) -> Option<Vec<[f32; 4]>> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env()); //headless: compute only, no surface
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        eprintln!("skipping {test}: no GPU adapter available (sandboxed run or headless CI)");
        return None;
    };
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())) else {
        eprintln!("skipping {test}: GPU device creation failed");
        return None;
    };

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("projection_parity.shader"),
        source: wgpu::ShaderSource::Wgsl(harness_source().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("projection_parity.pipeline"),
        layout: None, //auto layout from the shader
        module: &shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });

    use wgpu::util::DeviceExt as _;
    let input_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("projection_parity.inputs"),
        contents: bytemuck::cast_slice(inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = (outputs * size_of::<[f32; 4]>()) as u64;
    let output_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("projection_parity.outputs"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("projection_parity.readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("projection_parity.bind_group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buf.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((outputs as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output_buf, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll");
    rx.recv().expect("map_async callback ran").expect("readback buffer mapped");
    let data = slice.get_mapped_range();
    Some(bytemuck::cast_slice(&data).to_vec())
}

//WGSL/Vulkan only guarantee ~2^-11 absolute precision for sin/cos, so this tolerance is loose compared to the f32-mirror tests above
const GPU_TOL: f64 = 2e-3;

#[test]
fn gpu_projection_matches_cpu() {
    let _gpu_lock = super::shader_tests::lock_gpu();
    let (inputs, expected) = parity_samples();
    let Some(results) = dispatch("gpu_projection_matches_cpu", "test_main", &inputs, inputs.len()) else {
        return;
    };
    for ((inp, exp), got) in inputs.iter().zip(&expected).zip(&results) {
        for k in 0..4 {
            assert!(
                (got[k] as f64 - exp[k]).abs() < GPU_TOL,
                "mode {} y {} lon {}: component {k} GPU {} vs CPU {}",
                inp[0],
                inp[1],
                inp[2],
                got[k],
                exp[k]
            );
        }
    }
}

//the sprite pass's forward projection, unit point -> flat map, through the real shader
#[test]
fn gpu_forward_projection_matches_cpu() {
    let _gpu_lock = super::shader_tests::lock_gpu();
    let params = test_params();
    let mut points = Vec::new();
    let mut extra = Vec::new();
    let mut expected = Vec::new();
    for proj in [Projection::Equirectangular, Projection::Mercator, Projection::AzimuthalEquidistant] {
        let mode = View::Flat(proj).shader_mode();
        for pos in forward_samples(proj) {
            let p = pos.as_vec3();
            points.push([p.x, p.y, p.z, mode as f32]);
            extra.push([params.shader_param(proj), 0.0, 0.0, 0.0]);
            expected.push(proj.unit_to_map(pos, params));
        }
    }
    let n = points.len();
    points.extend(extra);
    points.extend(std::iter::repeat_n(params.shader_rotation(), n));
    let Some(results) = dispatch("gpu_forward_projection_matches_cpu", "forward_main", &points, n) else {
        return;
    };
    for ((inp, exp), got) in points.iter().zip(&expected).zip(&results) {
        assert!(
            lon_gap(got[0] as f64, exp.x) < GPU_TOL && (got[1] as f64 - exp.y).abs() < GPU_TOL,
            "mode {} point {:?}: GPU {:?} vs CPU {exp:?}",
            inp[3],
            &inp[..3],
            &got[..2]
        );
    }
}

//the faces and background passes' inverse projection, flat map point -> unit point, through the real shader: across each cylindrical map's band and the azimuthal disk out to near its rim
#[test]
fn gpu_inverse_projection_matches_cpu() {
    let _gpu_lock = super::shader_tests::lock_gpu();
    let params = test_params();
    let mut inputs = vec![params.shader_rotation()];
    let mut expected = Vec::new();
    for proj in [Projection::Equirectangular, Projection::Mercator, Projection::AzimuthalEquidistant] {
        let (mode, p) = (View::Flat(proj).shader_mode() as f32, params.shader_param(proj));
        let (half_w, half_h) = match proj {
            Projection::AzimuthalEquidistant => (params.azimuthal_max_dist, params.azimuthal_max_dist),
            _ => (PI, proj.y_limit(params)),
        };
        for i in -4..=4 {
            for j in -4..=4 {
                let m = DVec2::new(i as f64 / 4.0 * half_w, j as f64 / 4.0 * half_h).as_vec2();
                let Some(unit) = proj.map_to_unit(m.as_dvec2(), params) else { continue };
                inputs.push([m.x, m.y, mode, p]);
                expected.push(unit);
            }
        }
    }
    let Some(results) = dispatch("gpu_inverse_projection_matches_cpu", "inverse_main", &inputs, expected.len()) else {
        return;
    };
    for ((inp, exp), got) in inputs[1..].iter().zip(&expected).zip(&results) {
        let got = DVec3::new(got[0] as f64, got[1] as f64, got[2] as f64);
        assert!(
            (got - *exp).length() < GPU_TOL,
            "mode {} point {:?}: GPU {got:?} vs CPU {exp:?}",
            inp[2],
            &inp[..2]
        );
    }
}

//the sprite pass sizes a surface-sized marker by sprite_screen.wgsl's local scale, the text pass a fitted label by the smaller one, and picking and label placement by pick.rs's f64 mirror: they agree through the real shader, in every view. bearing_dir turns north up and east right at the middle of a view facing north
#[test]
fn gpu_sprite_screen_math_matches_pick() {
    use crate::{
        Camera, Camera2D, Viewport,
        map::{Rect, ScreenPos},
        pick::{Screen, rect_size},
        render::renderer::CameraFrame,
    };
    use glam::Vec2;
    let _gpu_lock = super::shader_tests::lock_gpu();
    let rect = Rect::new(ScreenPos::new(0.0, 0.0), 400.0, 300.0);
    let flat = |proj| {
        let mut viewport = Viewport::flat(Camera2D::default(), proj);
        viewport.set_anchor(0.4, 0.3, 0.8);
        viewport
    };
    let globe = Viewport::globe(Camera {
        yaw: -0.3,
        pitch: 0.4,
        ..Camera::default()
    });
    for viewport in [
        globe,
        flat(Projection::Equirectangular),
        flat(Projection::Mercator),
        flat(Projection::AzimuthalEquidistant),
    ] {
        let frame = CameraFrame::build(&viewport, 400.0 / 300.0, rect_size(rect), 1.0);
        let screen = Screen::new(Vec2::ZERO, rect, &viewport).unwrap();
        let mut inputs: Vec<[f32; 4]> = frame.view_proj.to_cols_array_2d().to_vec();
        inputs.push([rect.width, rect.height, frame.view.shader_mode() as f32, frame.proj_param]);
        inputs.push(frame.proj_rot);
        let (lat, lon) = viewport.center_lat_lon();
        let mut points = vec![(lat_lon_to_unit(lat, lon), 0.0), (lat_lon_to_unit(lat, lon), FRAC_PI_2 as f32)];
        for (dlat, dlon) in [(0.2, 0.3), (-0.25, -0.2), (0.3, -0.35)] {
            points.push((lat_lon_to_unit(lat + dlat, lon + dlon), 0.7));
        }
        inputs.extend(points.iter().map(|&(p, bearing)| {
            let p = p.as_vec3();
            [p.x, p.y, p.z, bearing]
        }));
        let Some(results) = dispatch("gpu_sprite_screen_math_matches_pick", "screen_main", &inputs, points.len()) else {
            return;
        };
        for (&(p, _), got) in points.iter().zip(&results) {
            let cpu = screen.local_px_per_rad(p);
            assert!(
                (got[0] as f64 - cpu).abs() < 2e-3 * cpu,
                "{:?} at {p:?}: GPU {} px/rad vs pick {cpu}",
                viewport.view,
                got[0]
            );
            let (north, east) = screen.local_scales(p);
            let smaller = north.min(east);
            assert!(
                (got[3] as f64 - smaller).abs() < 2e-3 * smaller,
                "{:?} at {p:?}: GPU smaller scale {} vs pick {smaller}",
                viewport.view,
                got[3]
            );
            assert!(((got[1] * got[1] + got[2] * got[2]).sqrt() - 1.0).abs() < 1e-4, "a unit direction");
        }
        let (north, east) = (&results[0], &results[1]);
        assert!(north[2] > 0.95, "{:?}: north points up: {north:?}", viewport.view);
        assert!(east[1] > 0.95, "{:?}: east points right: {east:?}", viewport.view);
    }
}

//a turned glyph faces the way label placement's mirror (pick.rs's step_dir) lays it, through the real shader in every view, along tangents every way round
#[test]
fn gpu_turned_glyphs_match_placement() {
    use crate::{
        Camera, Camera2D, Viewport,
        map::{Rect, ScreenPos},
        pick::{Screen, rect_size},
        render::renderer::CameraFrame,
    };
    use glam::{DVec3, Vec2};
    let _gpu_lock = super::shader_tests::lock_gpu();
    let rect = Rect::new(ScreenPos::new(0.0, 0.0), 400.0, 300.0);
    let flat = |proj| {
        let mut viewport = Viewport::flat(Camera2D::default(), proj);
        viewport.set_anchor(0.4, 0.3, 0.8);
        viewport
    };
    let globe = Viewport::globe(Camera {
        yaw: -0.3,
        pitch: 0.4,
        ..Camera::default()
    });
    for viewport in [
        globe,
        flat(Projection::Equirectangular),
        flat(Projection::Mercator),
        flat(Projection::AzimuthalEquidistant),
    ] {
        let frame = CameraFrame::build(&viewport, 400.0 / 300.0, rect_size(rect), 1.0);
        let screen = Screen::new(Vec2::ZERO, rect, &viewport).unwrap();
        let mut inputs: Vec<[f32; 4]> = frame.view_proj.to_cols_array_2d().to_vec();
        inputs.push([rect.width, rect.height, frame.view.shader_mode() as f32, frame.proj_param]);
        inputs.push(frame.proj_rot);
        let (lat, lon) = viewport.center_lat_lon();
        let mut glyphs = Vec::new();
        for (dlat, dlon) in [(0.0, 0.0), (0.15, -0.2), (-0.1, 0.25)] {
            let p = lat_lon_to_unit(lat + dlat, lon + dlon);
            let east = DVec3::Y.cross(p).normalize();
            let north = p.cross(east);
            for a in (0..8).map(|k| k as f64 * std::f64::consts::FRAC_PI_4) {
                glyphs.push((p, east * a.cos() + north * a.sin()));
            }
        }
        for &(p, t) in &glyphs {
            let (p32, t32) = (p.as_vec3(), t.as_vec3());
            inputs.push([p32.x, p32.y, p32.z, 0.0]);
            inputs.push([t32.x, t32.y, t32.z, 0.0]);
        }
        let Some(results) = dispatch("gpu_turned_glyphs_match_placement", "turn_main", &inputs, glyphs.len()) else {
            return;
        };
        for (g, &(p, t)) in glyphs.iter().enumerate() {
            let dir = screen.step_dir(p, t).unwrap();
            let got = &results[g];
            assert!(
                (got[0] as f64 - dir.x).abs() < 1e-2 && (got[1] as f64 - dir.y).abs() < 1e-2,
                "{:?} glyph {g}: GPU dir {:?} vs CPU {dir:?}",
                viewport.view,
                &got[..2]
            );
        }
    }
}

//a warped glyph's or decal's vertex lands where label placement's and picking's f64 mirror (exp_map, then Screen::project) puts it, through the real shader in every view: around a point near the view's middle, across the globe's limb (where on_map cuts what lies behind) and across the flat maps' seam (where warped_clip keeps the shape whole, on the anchor's side)
#[test]
fn gpu_warp_matches_placement() {
    use crate::{
        Camera, Camera2D, Viewport,
        map::{Rect, ScreenPos},
        pick::{Screen, rect_size},
        render::renderer::CameraFrame,
        sphere::primitives::{exp_map, local_east},
    };

    const AZIMUTHAL_RIM: f64 = 0.6; //the azimuthal view's radius, cutting the samples round an anchor near its rim
    let _gpu_lock = super::shader_tests::lock_gpu();
    let rect = Rect::new(ScreenPos::new(0.0, 0.0), 400.0, 300.0);
    let flat = |proj, lon| {
        let mut viewport = Viewport::flat(Camera2D::default(), proj);
        viewport.set_anchor(0.3, lon, 0.8);
        viewport
    };
    let globe = Viewport::globe(Camera {
        yaw: -0.3,
        pitch: 0.4,
        ..Camera::default()
    });
    let mut azimuthal = flat(Projection::AzimuthalEquidistant, 0.4);
    azimuthal.flat.params.azimuthal_max_dist = AZIMUTHAL_RIM;
    let viewports = [
        globe,
        flat(Projection::Equirectangular, 0.4),
        flat(Projection::Mercator, 0.4),
        flat(Projection::Equirectangular, PI - 0.05),
        flat(Projection::Mercator, -PI + 0.05),
        azimuthal,
    ];
    for viewport in viewports {
        let frame = CameraFrame::build(&viewport, 400.0 / 300.0, rect_size(rect), 1.0);
        let screen = Screen::new(rect_size(rect) * 0.5, rect, &viewport).unwrap();
        let mut inputs: Vec<[f32; 4]> = frame.view_proj.to_cols_array_2d().to_vec();
        inputs.push([rect.width, rect.height, frame.view.shader_mode() as f32, frame.proj_param]);
        inputs.push(frame.proj_rot);
        inputs.push([frame.center_lon, frame.horizon, 0.0, 0.0]);
        let eye = frame.eye_dir.normalize();
        inputs.push([eye.x, eye.y, eye.z, 0.0]);
        let (lat, lon) = viewport.center_lat_lon();
        let mut samples = Vec::new();
        let mut anchors = vec![lat_lon_to_unit(lat + 0.05, lon - 0.1), lat_lon_to_unit(lat - 0.1, lon + 0.15)];
        if viewport.view == View::Globe {
            let limb = (-frame.eye_dir.as_dvec3().normalize()).cross(DVec3::Y).normalize(); //a point on the globe's rim, seen edge-on
            anchors.push((limb + frame.eye_dir.as_dvec3().normalize() * 0.02).normalize());
        } else if viewport.view == View::Flat(Projection::AzimuthalEquidistant) {
            let center = viewport.flat.params.azimuthal_center();
            anchors.push(exp_map(center, local_east(center), DVec2::new(AZIMUTHAL_RIM - 0.02, 0.0))); //just inside the disk's rim
        } else {
            anchors.push(lat_lon_to_unit(lat, PI - 0.02)); //on the seam's east side, its glyph reaching across it
        }
        for anchor in anchors {
            let east = local_east(anchor);
            for (turn, plane) in [
                (0.0, DVec2::new(0.06, 0.02)),
                (0.8, DVec2::new(-0.05, 0.04)),
                (2.0, DVec2::new(0.03, -0.07)),
            ] {
                let x_axis = east * f64::cos(turn) + anchor.cross(east) * f64::sin(turn);
                samples.push((anchor, x_axis, plane));
            }
        }
        for &(a, x, plane) in &samples {
            let (a, x) = (a.as_vec3(), x.as_vec3());
            inputs.push([a.x, a.y, a.z, 0.0]);
            inputs.push([x.x, x.y, x.z, 0.0]);
            inputs.push([plane.x as f32, plane.y as f32, 0.0, 0.0]);
        }
        let Some(results) = dispatch("gpu_warp_matches_placement", "warp_main", &inputs, samples.len()) else {
            return;
        };
        let mut cut = 0;
        for (&(anchor, x_axis, plane), got) in samples.iter().zip(&results) {
            let p = exp_map(anchor, x_axis, plane);
            let kept = screen.project_on_map(p).is_some();
            assert_eq!(
                got[2] == 1.0,
                kept,
                "{:?} {p:?}: the shader and placement agree on what is on the map",
                viewport.view
            );
            cut += usize::from(!kept);
            //the same unwrapped point as placement walks to from the anchor, in pixels from the rect's corner
            let q = screen.surface_to_screen(screen.surface_near(p, Some(screen.surface_near(anchor, None))));
            let gpu = DVec2::new((got[0] as f64 + 1.0) * 200.0, (1.0 - got[1] as f64) * 150.0);
            assert!(
                (gpu - q).length() < 0.5,
                "{:?} anchor {anchor:?} plane {plane:?}: GPU {gpu:?} vs placement {q:?}",
                viewport.view
            );
        }
        if matches!(viewport.view, View::Globe | View::Flat(Projection::AzimuthalEquidistant)) {
            assert!(cut > 0 && cut < samples.len(), "{:?}: the rim's samples straddle it", viewport.view);
        }
    }
}
