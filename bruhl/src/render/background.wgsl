struct Uniforms {
    view_proj: mat4x4<f32>,
    eye: vec3<f32>, //camera world position
    mode: u32,       //0 = 3D globe, 1 = equirectangular, 2 = Mercator
    top_lat: f32,    //latitude of the image's top row in radians
    bottom_lat: f32, //latitude of the image's bottom row in radians
    lon_offset: f32, //central-meridian shift in radians
    center_lon: f32, //flat mode: the 2D camera's center longitude, so the map quad follows the wrapped pan
    image_mode: u32, //the source image's projection (1 = equirectangular, 2 = Mercator)
    proj_param: f32, //flat mode: view projection tunable (see projection.wgsl flat_half_height)
};

//the per-view camera uniform (owned by each view's BackgroundLayer)
@group(0) @binding(0) var<uniform> u: Uniforms;
//the reference image texture + sampler, shared across views by the BackgroundProgram
@group(1) @binding(0) var bg_tex: texture_2d<f32>;
@group(1) @binding(1) var bg_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

const SEGMENTS: u32 = 64u; //fan resolution; must match LIMB_SEGMENTS in globe.rs
const SAFETY: f32 = 1.01;  //enlarge the disk so its straight edges still cover the limb circle; must match LIMB_SAFETY in globe.rs

//emit the same camera-facing fan disk as the globe pass, so the rasterizer generates fragments exactly over the sphere's screen footprint (see globe.wgsl)
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    if u.mode != 0u {
        var out: VsOut;
        let pos = flat_map_vertex(vi, u.center_lon, flat_half_height(u.mode, u.proj_param));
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

//latitude -> the source image's map-y. a Mercator image's y is infinite at the poles, so a band reaching one (top_lat or bottom_lat of ±PI/2) is clamped just short of it, its edge row standing in for the pole cap
fn image_y(lat: f32) -> f32 {
    var l = lat;
    if u.image_mode == 2u {
        l = clamp(lat, -MERCATOR_LAT_CAP, MERCATOR_LAT_CAP);
    }
    return flat_lat_to_y(u.image_mode, l, 1.0);
}

//ray-cast the analytic unit sphere, then map the surface point through the image's projection wrap and sample the reference image
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var lat: f32;
    var lon: f32;
    if u.mode != 0u {
        //flat map: the fragment's map-plane position is (lon, y); recover latitude through the projection's inverse
        lon = in.world_pos.x;
        lat = flat_y_to_lat(u.mode, in.world_pos.y, u.proj_param);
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
    //the image's rows are linear in its projection's map-y; for equirectangular this reduces to the plain latitude lerp. the source image is plain (no standard parallel), so scale = 1; any uniform scale cancels in the ratio below anyway
    let v_top = image_y(u.top_lat);
    let v_bot = image_y(u.bottom_lat);
    let vv = (v_top - image_y(lat)) / (v_top - v_bot); //within the band by the test above, so vv is in [0,1]
    let color = textureSample(bg_tex, bg_samp, vec2<f32>(uu, vv));
    return color; //unlit: show the reference image in true colors, honoring its alpha (blended over the globe)
}
