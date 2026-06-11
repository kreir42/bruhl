struct Uniforms {
    view_proj: mat4x4<f32>,
    eye: vec3<f32>, //camera world position
    mode: u32,       //0 = 3D globe, 1 = 2D equirectangular map, 2 = 2D Mercator map
    top_lat: f32,    //latitude of the image's top row in radians
    bottom_lat: f32, //latitude of the image's bottom row in radians
    lon_offset: f32, //central-meridian shift in radians
    center_lon: f32, //flat mode: the 2D camera's center longitude, so the map quad follows the wrapped pan
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var bg_tex: texture_2d<f32>;
@group(0) @binding(2) var bg_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

const SEGMENTS: u32 = 64u; //fan resolution; must match LIMB_SEGMENTS in globe.rs
const SAFETY: f32 = 1.01;  //enlarge the disk so its straight edges still cover the limb circle; must match LIMB_SAFETY in globe.rs
const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;
const MERCATOR_Y_MAX: f32 = PI; //the Mercator map's top/bottom edge in map-y; see flat.rs

//flat map y half-extent for the projection: PI/2 for equirectangular, MERCATOR_Y_MAX for Mercator
fn flat_half_height(mode: u32) -> f32 {
    if mode == 2u {
        return MERCATOR_Y_MAX;
    }
    return PI / 2.0;
}

//in flat mode the first 6 vertices form a quad covering one full map period centered on the camera; the rest of the fan degenerates to a point (see globe.wgsl)
fn flat_map_vertex(vi: u32, center_lon: f32, half_h: f32) -> vec3<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    if vi >= 6u {
        return vec3<f32>(center_lon, 0.0, 0.0);
    }
    let c = corners[vi];
    return vec3<f32>(center_lon + c.x * PI, c.y * half_h, 0.0);
}

//emit the same camera-facing fan disk as the globe pass, so the rasterizer generates fragments exactly over the sphere's screen footprint (see globe.wgsl)
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    if u.mode != 0u {
        var out: VsOut;
        let pos = flat_map_vertex(vi, u.center_lon, flat_half_height(u.mode));
        out.clip_pos = u.view_proj * vec4<f32>(pos, 1.0);
        out.world_pos = pos;
        return out;
    }
    let d = length(u.eye);
    let dir = u.eye / d; //unit, center -> eye; the disk's normal
    let center = dir * (1.0 / d);
    let radius = sqrt(max(0.0, 1.0 - 1.0 / (d * d))) * SAFETY;
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.y) > 0.9);
    let su = normalize(cross(up, dir));
    let sv = cross(dir, su);

    let tri = vi / 3u;
    let corner = vi % 3u;
    var pos = center; //corner 0 is the fan hub
    if corner != 0u {
        let k = tri + corner - 1u;
        let ang = f32(k) / f32(SEGMENTS) * TAU;
        pos = center + (su * cos(ang) + sv * sin(ang)) * radius;
    }

    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos;
    return out;
}

//ray-cast the analytic unit sphere, then map the surface point through the equirectangular wrap and sample the reference image
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var lat: f32;
    var lon: f32;
    if u.mode != 0u {
        //flat map: the fragment's map-plane position is (lon, y); recover latitude (Mercator stores y = asinh(tan(lat)), inverted by the Gudermannian, see https://en.wikipedia.org/wiki/Gudermannian_function)
        lon = in.world_pos.x;
        if u.mode == 2u {
            lat = atan(sinh(in.world_pos.y));
        } else {
            lat = in.world_pos.y;
        }
    } else {
        let rd = normalize(in.world_pos - u.eye);
        let b = dot(u.eye, rd);
        let c = dot(u.eye, u.eye) - 1.0;
        let disc = b * b - c;
        if disc < 0.0 {
            discard; //ray misses the sphere
        }
        let p = u.eye - rd * (b + sqrt(disc)); //nearest intersection: visible front-facing surface point, unit length

        //coordinate convention: +Y north, (lat=0,lon=0) at +X, east is -Z
        lat = asin(clamp(p.y, -1.0, 1.0));
        lon = atan2(-p.z, p.x);
    }
    if lat > u.top_lat || lat < u.bottom_lat {
        discard; //outside the image's latitude band: show the globe drawn underneath instead
    }
    let uu = fract((lon - u.lon_offset) / TAU + 0.5); //longitude wraps fully; sampler repeats in U
    let vv = (u.top_lat - lat) / (u.top_lat - u.bottom_lat); //within the band by the test above, so vv is in [0,1]
    let color = textureSample(bg_tex, bg_samp, vec2<f32>(uu, vv));
    return vec4<f32>(color.rgb, 1.0); //unlit: show the reference image in true colors
}
