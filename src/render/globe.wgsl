struct Uniforms {
    view_proj: mat4x4<f32>,
    light_dir: vec3<f32>,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(in.pos, 1.0); //transform position to clip space
    out.normal = in.normal;
    return out;
}

//Lambertian shading, see https://en.wikipedia.org/wiki/Lambertian_reflectance
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal); //normal to surface
    let l = normalize(u.light_dir); //direction of light
    let diff = dot(n, l); //backlit surfaces culled with cull_mode, so no need to ensure >0
    let ambient = 0.18;
    let base = vec3<f32>(0.22, 0.38, 0.62); //blue
    let shaded = base * (ambient + diff * 0.85);
    return vec4<f32>(shaded, 1.0);
}
