struct Uniforms {
    view_proj: mat4x4<f32>,
    light_dir: vec3<f32>,
    mode: u32,       //0 = 3D globe, 1 = 2D equirectangular map
    eye: vec3<f32>,  //camera world position
    center_lon: f32, //flat mode: the 2D camera's center longitude, so the map quad follows the wrapped pan
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

const SEGMENTS: u32 = 64u; //fan resolution; must match LIMB_SEGMENTS in globe.rs
const SAFETY: f32 = 1.01;  //enlarge the disk so its straight edges still cover the limb circle; must match LIMB_SAFETY in globe.rs
const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;

//in flat mode the first 6 vertices form a quad covering one full map period centered on the camera; the visible width is capped at one period, so this always fills the window horizontally. the rest of the fan degenerates to a point
fn flat_map_vertex(vi: u32, center_lon: f32) -> vec3<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    if vi >= 6u {
        return vec3<f32>(center_lon, 0.0, 0.0);
    }
    let c = corners[vi];
    return vec3<f32>(center_lon + c.x * PI, c.y * PI / 2.0, 0.0);
}

//recover the surface point of a flat-map fragment: the map plane position is (lon, lat) directly
fn flat_surface_point(world_pos: vec3<f32>) -> vec3<f32> {
    let lon = world_pos.x;
    let lat = world_pos.y;
    //coordinate convention: +Y north, (lat=0,lon=0) at +X, east is -Z
    return vec3<f32>(cos(lat) * cos(lon), sin(lat), -cos(lat) * sin(lon));
}

//emit a camera-facing fan disk sized to the unit sphere's silhouette, so the rasterizer generates fragments exactly over the sphere's screen footprint. no vertex buffer: positions come from the vertex index. the limb of a unit sphere seen from distance d lies in the plane at distance 1/d from the center with radius sqrt(1 - 1/d^2); fs_main ray-casts the analytic sphere, so only this disk's screen coverage matters
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    if u.mode == 1u {
        var out: VsOut;
        let pos = flat_map_vertex(vi, u.center_lon);
        out.clip_pos = u.view_proj * vec4<f32>(pos, 1.0);
        out.world_pos = pos;
        return out;
    }
    let d = length(u.eye);
    let dir = u.eye / d; //unit, center -> eye; the disk's normal
    let center = dir * (1.0 / d);
    let radius = sqrt(max(0.0, 1.0 - 1.0 / (d * d))) * SAFETY;
    //orthonormal basis in the limb plane (swap the seed axis when dir is near +Y to avoid a degenerate cross product)
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.y) > 0.9);
    let su = normalize(cross(up, dir));
    let sv = cross(dir, su);

    let tri = vi / 3u;
    let corner = vi % 3u;
    var pos = center; //corner 0 is the fan hub
    if corner != 0u {
        let k = tri + corner - 1u; //corner 1 -> rim[tri], corner 2 -> rim[tri + 1]
        let ang = f32(k) / f32(SEGMENTS) * TAU;
        pos = center + (su * cos(ang) + sv * sin(ang)) * radius;
    }

    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos; //point on the proxy disk, used to recover this pixel's view ray
    return out;
}

//Lambertian shading, see https://en.wikipedia.org/wiki/Lambertian_reflectance
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let ambient = 0.18;
    let base = vec3<f32>(0.22, 0.38, 0.62); //blue
    if u.mode == 1u {
        //flat map: an even, fully lit tone
        return vec4<f32>(base * (ambient + 0.85), 1.0);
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
    let l = normalize(u.light_dir); //direction of light
    let diff = dot(n, l); //near hemisphere only, light from the camera side, so this stays >0
    let shaded = base * (ambient + diff * 0.85);
    return vec4<f32>(shaded, 1.0);
}
