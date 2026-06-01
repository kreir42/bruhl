struct Uniforms {
    view_proj: mat4x4<f32>,
    light_dir: vec3<f32>,
    _pad0: f32,
    eye: vec3<f32>, //camera world position
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> VsOut {
    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(pos, 1.0); //transform position to clip space
    out.world_pos = pos; //position on the (inflated) proxy hull, used to recover this pixel's view ray
    return out;
}

//Lambertian shading, see https://en.wikipedia.org/wiki/Lambertian_reflectance
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    //the proxy mesh is faceted, so its rasterized position isn't on the true sphere. ray-cast the analytic unit sphere along this pixel's view ray instead, so the globe's silhouette is a true circle
    //the proxy only exists to generate fragments over the sphere's footprint
    let rd = normalize(in.world_pos - u.eye);
    let b = dot(u.eye, rd);
    let c = dot(u.eye, u.eye) - 1.0;
    let disc = b * b - c;
    if disc < 0.0 {
        discard; //ray misses the sphere
    }
    let p = u.eye - rd * (b + sqrt(disc)); //nearest intersection: visible front-facing surface point, unit length
    let n = p; //analytic surface normal (p is unit length)
    let l = normalize(u.light_dir); //direction of light
    let diff = dot(n, l); //near hemisphere only, light from the camera side, so this stays >0
    let ambient = 0.18;
    let base = vec3<f32>(0.22, 0.38, 0.62); //blue
    let shaded = base * (ambient + diff * 0.85);
    return vec4<f32>(shaded, 1.0);
}
