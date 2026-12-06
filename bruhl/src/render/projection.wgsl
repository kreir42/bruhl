//shared flat-projection math and the globe's silhouette fan proxy, prepended to the three analytic-sphere shaders. "mode" is View::shader_mode(): 0 = 3D globe, 1 = equirectangular, 2 = Mercator, 3 = azimuthal equidistant. "rot" is proj_rot (ProjectionParams::shader_rotation), the azimuthal map's rotation as a quaternion

const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;
const AZIMUTHAL: u32 = 3u;

//flat map y half-extent for the projection. p is proj_param (ProjectionParams::shader_param): for Mercator it's the configurable map edge in map-y; for equirectangular it's a y-scale; for the azimuthal map the disk's radius
fn flat_half_height(mode: u32, p: f32) -> f32 {
    if mode == 2u || mode == AZIMUTHAL {
        return p;
    }
    return (PI / 2.0) * p;
}

//flat map x half-extent: half a period of longitude, or the azimuthal disk's radius
fn flat_half_width(mode: u32, p: f32) -> f32 {
    if mode == AZIMUTHAL {
        return p;
    }
    return PI;
}

//whether the flat map repeats every turn of longitude along x: the cylindrical maps do, the azimuthal map is one disk
fn flat_repeats(mode: u32) -> bool {
    return mode != AZIMUTHAL;
}

//the multiple of a period taking map x to its copy nearest near, which subtracted moves it there; none on a map that doesn't repeat
fn period_shift(mode: u32, x: f32, near: f32) -> f32 {
    if !flat_repeats(mode) {
        return 0.0;
    }
    return round((x - near) / TAU) * TAU;
}

//v turned by the unit quaternion q (x, y, z, w)
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

//the azimuthal equidistant map in its frame: the point l at great-circle distance rho from the center (+Z) lands rho from the origin, along l's own direction in the plane; the antipode takes +x. mirrors azimuthal_forward in flat.rs
fn azimuthal_forward(l: vec3<f32>) -> vec2<f32> {
    let s = length(l.xy);
    let rho = atan2(s, l.z);
    if s > 0.0 {
        return l.xy * (rho / s);
    }
    return vec2<f32>(rho, 0.0);
}

//azimuthal_forward's inverse: the frame's unit point drawn at the map point m. mirrors azimuthal_inverse in flat.rs
fn azimuthal_inverse(m: vec2<f32>) -> vec3<f32> {
    let rho = length(m);
    if rho > 0.0 {
        return vec3<f32>(m * (sin(rho) / rho), cos(rho));
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

//flat map y -> latitude: equirectangular divides out the standard-parallel scale p, Mercator uses the Gudermannian atan(sinh(y)) (Mercator stores y = asinh(tan(lat)), see https://en.wikipedia.org/wiki/Gudermannian_function). p is proj_param (the equirectangular y-scale)
fn flat_y_to_lat(mode: u32, y: f32, p: f32) -> f32 {
    if mode == 2u {
        return atan(sinh(y));
    }
    return y / p;
}

//latitude -> flat map y: equirectangular scales by the standard parallel p, Mercator is asinh(tan(lat)). inverse of flat_y_to_lat. mirrors Projection::lat_to_y in flat.rs
fn flat_lat_to_y(mode: u32, lat: f32, p: f32) -> f32 {
    if mode == 2u {
        return asinh(tan(lat));
    }
    return lat * p;
}

//(lat, lon) -> unit sphere point; coordinate convention: +Y north, (lat=0,lon=0) at +X, east is -Z
//mirrors sphere::primitives::lat_lon_to_unit; cos/sin are periodic, so out-of-domain longitudes wrap for free
fn lat_lon_to_unit(lat: f32, lon: f32) -> vec3<f32> {
    return vec3<f32>(cos(lat) * cos(lon), sin(lat), -cos(lat) * sin(lon));
}

const MERCATOR_LAT_CAP: f32 = 1.5706963; //pi/2 - 1e-4: Mercator's y runs to infinity at the poles, so a pole maps far off the map edge instead

//unit sphere point -> flat map (x = lon in [-PI, PI], y = map-y, or the azimuthal disk's plane); the forward map, mirroring Projection::unit_to_map in flat.rs. p is proj_param, as in flat_lat_to_y. a pole gets lon = 0, the CPU's convention, since atan2(0, 0) is undefined in WGSL
fn unit_to_flat(mode: u32, pos: vec3<f32>, p: f32, rot: vec4<f32>) -> vec2<f32> {
    if mode == AZIMUTHAL {
        return azimuthal_forward(quat_rotate(rot, pos));
    }
    let r = length(pos.xz);
    var lat = atan2(pos.y, r);
    if mode == 2u {
        lat = clamp(lat, -MERCATOR_LAT_CAP, MERCATOR_LAT_CAP);
    }
    var lon = 0.0;
    if r > 0.0 {
        lon = atan2(-pos.z, pos.x);
    }
    return vec2<f32>(lon, flat_lat_to_y(mode, lat, p));
}

//flat map point -> the unit sphere point drawn there, on or off the map: flat_y_to_lat's latitude at longitude x, or the azimuthal disk's point turned back onto the sphere. mirrors Projection::map_to_unit in flat.rs
fn flat_to_unit(mode: u32, m: vec2<f32>, p: f32, rot: vec4<f32>) -> vec3<f32> {
    if mode == AZIMUTHAL {
        return quat_rotate(vec4<f32>(-rot.xyz, rot.w), azimuthal_inverse(m));
    }
    return lat_lon_to_unit(flat_y_to_lat(mode, m.y, p), m.x);
}

//whether the flat map point m lies on the azimuthal disk of radius p; the cylindrical maps' proxies end at their edges, so every point of theirs is. a fragment off it shows what lies beneath the map
fn on_flat_map(mode: u32, m: vec2<f32>, p: f32) -> bool {
    return mode != AZIMUTHAL || length(m) <= p;
}

//in flat mode the first 6 vertices form a quad covering the map: one full period centered on the camera (the visible width is capped at one period, so this always fills the window horizontally), or the azimuthal disk's square. the rest of the fan degenerates to a point
fn flat_map_vertex(vi: u32, center_lon: f32, half_w: f32, half_h: f32) -> vec3<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    if vi >= 6u {
        return vec3<f32>(center_lon, 0.0, 0.0);
    }
    let c = corners[vi];
    return vec3<f32>(center_lon + c.x * half_w, c.y * half_h, 0.0);
}

const LIMB_SEGMENTS: u32 = 64u; //fan resolution; mirrors LIMB_SEGMENTS in globe.rs
const LIMB_SAFETY: f32 = 1.01;  //enlarge the disk so its straight edges still cover the limb circle; mirrors LIMB_SAFETY in globe.rs

//a fan-disk vertex (triangle-list, LIMB_SEGMENTS triangles) in the plane spanned by su,sv around hub, of the given in-plane radius. corner 0 is the hub
fn fan_vertex(vi: u32, hub: vec3<f32>, su: vec3<f32>, sv: vec3<f32>, radius: f32) -> vec3<f32> {
    let corner = vi % 3u;
    if corner == 0u {
        return hub;
    }
    let k = vi / 3u + corner - 1u; //corner 1 -> rim[tri], corner 2 -> rim[tri + 1]
    let ang = f32(k) / f32(LIMB_SEGMENTS) * TAU;
    return hub + (su * cos(ang) + sv * sin(ang)) * radius;
}

//the plane of the unit sphere's limb seen from eye: the limb of a unit sphere seen from distance d lies in the plane at distance 1/d from the center, facing the eye, with radius sqrt(1 - 1/d^2). seen from the eye, a point in it lands on screen where the sphere point it was projected from does, and it lies in front of the near plane at any camera distance
struct LimbPlane {
    center: vec3<f32>,
    su: vec3<f32>, //orthonormal basis in the plane
    sv: vec3<f32>,
    radius: f32,
};

fn limb_plane(eye: vec3<f32>) -> LimbPlane {
    let d = length(eye);
    let dir = eye / d; //unit, center -> eye; the plane's normal
    //swap the seed axis when dir is near +Y to avoid a degenerate cross product
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.y) > 0.9);
    let su = normalize(cross(up, dir));
    return LimbPlane(dir * (1.0 / d), su, cross(dir, su), sqrt(max(0.0, 1.0 - 1.0 / (d * d))));
}

//a vertex of the camera-facing fan disk sized to the unit sphere's silhouette seen from eye, so the rasterizer generates fragments exactly over the sphere's screen footprint; the analytic-sphere passes ray-cast the sphere per fragment, so only the disk's screen coverage matters
fn silhouette_vertex(vi: u32, eye: vec3<f32>) -> vec3<f32> {
    let limb = limb_plane(eye);
    return fan_vertex(vi, limb.center, limb.su, limb.sv, limb.radius * LIMB_SAFETY);
}
