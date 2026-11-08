//CPU/GPU parity for the shared flat-projection math: render/flat.rs vs projection.wgsl
//two layers: f32 mirror functions of the WGSL checked against the f64 methods (runs everywhere), and a compute dispatch through the real shader (runs only where a GPU adapter is available; skips with a notice otherwise)

use super::flat::{Projection, ProjectionParams, View, mercator_max_lat};
use crate::sphere::primitives::lat_lon_to_unit;
use glam::DVec3;
use std::f64::consts::{FRAC_PI_2, PI};

//f32 mirrors of projection.wgsl: must keep in sync line-for-line with the WGSL!!

const WGSL_PI: f32 = std::f32::consts::PI; //mirrors "const PI" in projection.wgsl

//mirrors fn flat_half_height
fn gpu_flat_half_height(mode: u32, p: f32) -> f32 {
    if mode == 2 {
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

//non-default params so the equirectangular y-scale (p != 1) is actually exercised against the f64 methods and the real shader
fn test_params() -> ProjectionParams {
    ProjectionParams {
        equirect_std_parallel: 0.5,
        ..ProjectionParams::default()
    }
}

const WGSL_MERCATOR_LAT_CAP: f32 = 1.5706963; //mirrors "const MERCATOR_LAT_CAP"

//mirrors fn unit_to_flat
fn gpu_unit_to_flat(mode: u32, pos: [f32; 3], p: f32) -> [f32; 2] {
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

//latitudes spanning the projection's mapped range, edges included
fn sample_lats(proj: Projection) -> Vec<f64> {
    let max = match proj {
        Projection::Equirectangular => FRAC_PI_2,
        Projection::Mercator => mercator_max_lat(),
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
    for proj in [Projection::Equirectangular, Projection::Mercator] {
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

//unit points over the projection's mapped range, with longitudes on both sides of the seam; the poles are left out, where every longitude is the same point
fn forward_samples(proj: Projection) -> Vec<DVec3> {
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
    for proj in [Projection::Equirectangular, Projection::Mercator] {
        let mode = View::Flat(proj).shader_mode();
        let p = params.shader_param(proj);
        for pos in forward_samples(proj) {
            let gpu = gpu_unit_to_flat(mode, pos.as_vec3().into(), p);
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
    let north = gpu_unit_to_flat(merc, [0.0, 1.0, 0.0], edge);
    let south = gpu_unit_to_flat(merc, [0.0, -1.0, 0.0], edge);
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

//inputs: xyz = unit point, w = mode; outputs: xy = the flat map point. proj_param rides in the second half of the inputs, one per point
@compute @workgroup_size(64)
fn forward_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = arrayLength(&inputs) / 2u;
    let i = gid.x;
    if i >= n {
        return;
    }
    outputs[i] = vec4<f32>(unit_to_flat(u32(inputs[i].w), inputs[i].xyz, inputs[n + i].x), 0.0, 0.0);
}
"#;

fn harness_source() -> String {
    format!("{}\n{}", include_str!("projection.wgsl"), TEST_HARNESS)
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
    for proj in [Projection::Equirectangular, Projection::Mercator] {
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
