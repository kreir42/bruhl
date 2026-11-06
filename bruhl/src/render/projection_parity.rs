//CPU/GPU parity for the shared flat-projection math: render/flat.rs vs projection.wgsl
//two layers: f32 mirror functions of the WGSL checked against the f64 methods (runs everywhere), and a compute dispatch through the real shader (runs only where a GPU adapter is available; skips with a notice otherwise)

use super::flat::{Projection, ProjectionParams, View, mercator_max_lat};
use crate::sphere::primitives::lat_lon_to_unit;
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

#[test]
fn gpu_projection_matches_cpu() {
    let _gpu_lock = super::shader_tests::lock_gpu();
    let (inputs, expected) = parity_samples();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env()); //headless: compute only, no surface
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        eprintln!("skipping gpu_projection_matches_cpu: no GPU adapter available (sandboxed run or headless CI)");
        return;
    };
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())) else {
        eprintln!("skipping gpu_projection_matches_cpu: GPU device creation failed");
        return;
    };

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("projection_parity.shader"),
        source: wgpu::ShaderSource::Wgsl(harness_source().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("projection_parity.pipeline"),
        layout: None, //auto layout from the shader
        module: &shader,
        entry_point: Some("test_main"),
        compilation_options: Default::default(),
        cache: None,
    });

    use wgpu::util::DeviceExt as _;
    let input_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("projection_parity.inputs"),
        contents: bytemuck::cast_slice(&inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = (inputs.len() * size_of::<[f32; 4]>()) as u64;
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
        pass.dispatch_workgroups((inputs.len() as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output_buf, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll");
    rx.recv().expect("map_async callback ran").expect("readback buffer mapped");
    let data = slice.get_mapped_range();
    let results: &[[f32; 4]] = bytemuck::cast_slice(&data);

    //WGSL/Vulkan only guarantee ~2^-11 absolute precision for sin/cos, so this tolerance is loose compared to the f32-mirror tests above
    const TOL: f64 = 2e-3;
    for ((inp, exp), got) in inputs.iter().zip(&expected).zip(results) {
        for k in 0..4 {
            assert!(
                (got[k] as f64 - exp[k]).abs() < TOL,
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
