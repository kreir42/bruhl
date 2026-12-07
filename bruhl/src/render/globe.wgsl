struct Uniforms {
    view_proj: mat4x4<f32>,
    light_dir: vec3<f32>,
    mode: u32,       //0 = 3D globe, 1 = equirectangular, 2 = Mercator, 3 = azimuthal equidistant
    eye: vec3<f32>,  //camera world position
    center_lon: f32, //flat mode: the 2D camera's center longitude, so the map quad follows the wrapped pan
    proj_param: f32, //flat mode: projection tunable (see projection.wgsl flat_half_height)
    base_color: vec4<f32>, //the unlit globe/map surface color (rgb; a unused), set via MapMode::set_background_color
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

//the camera-facing silhouette fan disk on the globe (see projection.wgsl silhouette_vertex), the map quad on the flat map. no vertex buffer: positions come from the vertex index
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var pos: vec3<f32>;
    if u.mode != 0u {
        pos = flat_map_vertex(vi, u.center_lon, flat_half_width(u.mode, u.proj_param), flat_half_height(u.mode, u.proj_param));
    } else {
        pos = silhouette_vertex(vi, u.eye);
    }

    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos; //point on the proxy, used to recover this pixel's view ray
    return out;
}

//Lambertian shading, see https://en.wikipedia.org/wiki/Lambertian_reflectance
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let ambient = 0.18;
    let base = u.base_color.rgb;
    if u.mode != 0u {
        if !on_flat_map(u.mode, in.world_pos.xy, u.proj_param) {
            discard; //past the azimuthal disk's rim
        }
        //flat map: an even, fully lit tone
        return vec4<f32>(target_rgb(base * (ambient + 0.85)), 1.0);
    }
    //the proxy disk is flat, so its rasterized position isn't on the true sphere. ray-cast the analytic unit sphere along this pixel's view ray instead, so the globe's silhouette is a true circle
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
    let l = u.light_dir; //unit direction toward the light
    let diff = dot(n, l); //near hemisphere only, light from the camera side, so this stays >0
    let shaded = base * (ambient + diff * 0.85);
    return vec4<f32>(target_rgb(shaded), 1.0); //shaded as given, then decoded, so the shading looks alike on every target
}
