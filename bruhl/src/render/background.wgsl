struct Uniforms {
    view_proj: mat4x4<f32>,
    eye: vec3<f32>, //camera world position
    mode: u32,       //0 = 3D globe, 1 = equirectangular, 2 = Mercator, 3 = azimuthal equidistant
    top_lat: f32,    //latitude of the image's top row in radians
    bottom_lat: f32, //latitude of the image's bottom row in radians
    lon_offset: f32, //central-meridian shift in radians
    center_lon: f32, //flat mode: the 2D camera's center longitude, so the map quad follows the wrapped pan
    image_mode: u32, //the source image's projection (1 = equirectangular, 2 = Mercator)
    proj_param: f32, //flat mode: view projection tunable (see projection.wgsl flat_half_height)
    proj_rot: vec4<f32>, //the azimuthal map's rotation (see projection.wgsl)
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

//the same proxy as the globe pass, so the rasterizer generates fragments exactly over the sphere's or map's screen footprint (see globe.wgsl)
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

//whichever of a and b has the smaller magnitude
fn smaller(a: f32, b: f32) -> f32 {
    return select(b, a, abs(a) <= abs(b));
}

//ray-cast the analytic unit sphere, then map the surface point through the image's projection wrap and sample the reference image
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var lat: f32;
    var lon: f32;
    if u.mode == AZIMUTHAL {
        if !on_flat_map(u.mode, in.world_pos.xy, u.proj_param) {
            discard; //past the disk's rim
        }
        let p = flat_to_unit(u.mode, in.world_pos.xy, u.proj_param, u.proj_rot);
        lat = asin(clamp(p.y, -1.0, 1.0));
        lon = atan2(-p.z, p.x);
    } else if u.mode != 0u {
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
    let turns = (lon - u.lon_offset) / TAU + 0.5;
    let uu = fract(turns); //longitude wraps fully; sampler repeats in U
    //the image's rows are linear in its projection's map-y; for equirectangular this reduces to the plain latitude lerp. the source image is plain (no standard parallel), so scale = 1; any uniform scale cancels in the ratio below anyway
    let v_top = image_y(u.top_lat);
    let v_bot = image_y(u.bottom_lat);
    let vv = (v_top - image_y(lat)) / (v_top - v_bot); //within the band by the test above, so vv is in [0,1]
    //uu jumps by 1 where it wraps, which would pick the coarsest mip along that seam. uu_alt wraps half a turn away, so per axis the smaller of the two derivatives is the true one
    let uu_alt = fract(turns + 0.5);
    let dx = vec2<f32>(smaller(dpdx(uu), dpdx(uu_alt)), dpdx(vv));
    let dy = vec2<f32>(smaller(dpdy(uu), dpdy(uu_alt)), dpdy(vv));
    let color = textureSampleGrad(bg_tex, bg_samp, vec2<f32>(uu, vv), dx, dy);
    return color; //unlit: show the reference image in true colors, honoring its alpha (blended over the globe)
}
