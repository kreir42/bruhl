struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_dir: vec3<f32>,
    horizon: f32,
    center_lon: f32, //flat mode: camera center longitude; segments wrap to the period nearest it
    mode: u32,       //0 = globe, 1/2 = flat
};

@group(0) @binding(0) var<uniform> u: Uniforms;

const TAU: f32 = 6.2831853;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) visibility: f32,
};

@vertex
fn vs_main(@location(0) pos: vec3<f32>, @location(1) color: vec4<f32>, @location(2) anchor_x: f32) -> VsOut {
    var out: VsOut;
    //flat mode: shift the whole segment (anchored by a shared longitude) into the period nearest the camera, so a single stored copy serves any pan position
    var p = pos;
    if (u.mode != 0u) {
        p.x = p.x - round((anchor_x - u.center_lon) / TAU) * TAU;
    }
    out.clip_pos = u.view_proj * vec4<f32>(p, 1.0);
    out.color = color;
    out.visibility = dot(pos, u.eye_dir) - u.horizon; //a point on a unit sphere is visible iff dot(p, eye_dir) > 1 / |eye|
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.visibility < 0.0) {
        discard; //occluded by the globe
    }
    return in.color;
}
