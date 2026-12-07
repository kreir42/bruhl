use crate::{
    render::{
        LineStyle,
        flat::{Projection, ProjectionParams, View},
        lines::{LineInstance, push_arc, push_polyline},
    },
    sphere::primitives::lat_lon_to_unit,
};
use glam::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const LAT_STEP_DEG: i32 = 15;
const LON_STEP_DEG: i32 = 15;
const PARALLEL_SEGMENTS: u32 = 180;
const MERIDIAN_SEGMENTS: u32 = 90;

//the graticule as line instances for the view: unit-sphere parallels and meridians on the globe, or their map-plane images on a flat view (where a cylindrical map's top/bottom edge replaces the poles, and the azimuthal map's rim is drawn round it)
pub(crate) fn graticule_lines(view: View, params: ProjectionParams, style: &LineStyle) -> Vec<LineInstance> {
    let mut out = Vec::new();
    match view {
        View::Globe => {
            for lat in parallel_lats(FRAC_PI_2) {
                push_curve(&mut out, view, style, PARALLEL_SEGMENTS, |t| {
                    (lat_lon_to_unit(lat, -PI + TAU * t), TAU * t * lat.cos())
                });
            }
            for lon in meridian_lons() {
                push_curve(&mut out, view, style, MERIDIAN_SEGMENTS, |t| {
                    (lat_lon_to_unit(-FRAC_PI_2 + PI * t, lon), PI * t)
                });
            }
        }
        View::Flat(Projection::AzimuthalEquidistant) => {
            for lat in parallel_lats(FRAC_PI_2) {
                push_sphere_curve(&mut out, view, params, style, PARALLEL_SEGMENTS, |t| lat_lon_to_unit(lat, -PI + TAU * t));
            }
            for lon in meridian_lons() {
                push_sphere_curve(&mut out, view, params, style, MERIDIAN_SEGMENTS, |t| {
                    lat_lon_to_unit(-FRAC_PI_2 + PI * t, lon)
                });
            }
            let r = params.azimuthal_max_dist;
            push_curve(&mut out, view, style, PARALLEL_SEGMENTS, |t| {
                ((DVec2::from_angle(TAU * t) * r).extend(0.0), TAU * t * r.sin())
            });
        }
        View::Flat(proj) => {
            let y_limit = proj.y_limit(params);
            let edge_lat = proj.y_to_lat(y_limit, params); //90 deg for equirectangular, ~85 deg for Mercator
            //interior parallels, then the map's top/bottom border. each runs the full period from the seam, so it wraps as one line
            let parallels = parallel_lats(edge_lat).chain([-edge_lat, edge_lat]);
            for lat in parallels {
                let y = proj.lat_to_y(lat, params);
                push_curve(&mut out, view, style, PARALLEL_SEGMENTS, |t| {
                    (DVec3::new(-PI + TAU * t, y, 0.0), TAU * t * lat.cos())
                });
            }
            //meridians: the -180 one also stands for +180, since the shader draws it on both edges of a full-width window
            for lon in meridian_lons() {
                push_curve(&mut out, view, style, MERIDIAN_SEGMENTS, |t| {
                    let lat = -edge_lat + 2.0 * edge_lat * t;
                    (DVec3::new(lon, proj.lat_to_y(lat, params), 0.0), lat + edge_lat)
                });
            }
        }
    }
    out
}

//parallels every LAT_STEP_DEG strictly inside +-edge_lat, so the poles (or the map edge, drawn as its own border) are skipped
fn parallel_lats(edge_lat: f64) -> impl Iterator<Item = f64> {
    let steps = 90 / LAT_STEP_DEG;
    (-steps + 1..steps)
        .map(|k| ((k * LAT_STEP_DEG) as f64).to_radians())
        .filter(move |lat| lat.abs() < edge_lat - 1e-9)
}

//meridians every LON_STEP_DEG over [-180, 180), so the seam is listed once
fn meridian_lons() -> impl Iterator<Item = f64> {
    (0..360 / LON_STEP_DEG).map(|k| ((-180 + k * LON_STEP_DEG) as f64).to_radians())
}

//sample a curve at segments + 1 evenly spaced t in [0, 1]; point returns the position in the view's space and the arc length at t
fn push_curve(out: &mut Vec<LineInstance>, view: View, style: &LineStyle, segments: u32, point: impl Fn(f64) -> (DVec3, f64)) {
    let (points, s): (Vec<DVec3>, Vec<f64>) = (0..=segments).map(|i| point(i as f64 / segments as f64)).unzip();
    push_polyline(out, &points, &s, view, style);
}

//sample a curve on the sphere at segments + 1 evenly spaced t in [0, 1], joining each sample to the next by its great-circle arc, projected as an edge's is
fn push_sphere_curve(
    out: &mut Vec<LineInstance>,
    view: View,
    params: ProjectionParams,
    style: &LineStyle,
    segments: u32,
    point: impl Fn(f64) -> DVec3,
) {
    let mut prev = point(0.0);
    let mut s = 0.0;
    for i in 1..=segments {
        let p = point(i as f64 / segments as f64);
        s = push_arc(out, prev, p, s, style, view, params);
        prev = p;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Color;
    use crate::render::flat::{MERCATOR_Y_MAX, Projection};

    const STYLE: LineStyle = LineStyle::solid(Color::WHITE, 1.0);

    fn ends(lines: &[LineInstance]) -> impl Iterator<Item = [f32; 3]> + '_ {
        lines.iter().flat_map(|l| [l.a, l.b])
    }

    #[test]
    fn globe_graticule_lies_on_the_unit_sphere() {
        let lines = graticule_lines(View::Globe, ProjectionParams::default(), &STYLE);
        assert!(!lines.is_empty());
        for v in ends(&lines) {
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-5, "non-unit vertex: {len}");
        }
    }

    #[test]
    fn flat_graticule_spans_one_period_with_borders() {
        let lines = graticule_lines(View::Flat(Projection::Equirectangular), ProjectionParams::default(), &STYLE);
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        for v in ends(&lines) {
            assert!(
                v[0].abs() <= PI as f32 + 1e-6,
                "one period; the shader supplies the wrapped copies: {}",
                v[0]
            );
            assert!(v[1].abs() <= FRAC_PI_2 as f32 + 1e-6, "latitude within the map: {}", v[1]);
            assert_eq!(v[2], 0.0, "flat lines live in the z = 0 map plane");
        }
        assert!(ends(&lines).any(|v| near(v[0], -PI as f32)), "the seam meridian");
        assert!(ends(&lines).any(|v| near(v[1], FRAC_PI_2 as f32)) && ends(&lines).any(|v| near(v[1], -FRAC_PI_2 as f32)));
        for l in &lines {
            assert!((l.a[0] - l.b[0]).abs() < 0.1, "every segment is short, so it wraps cleanly");
        }
    }

    #[test]
    fn mercator_flat_graticule_stretches_parallels() {
        let lines = graticule_lines(View::Flat(Projection::Mercator), ProjectionParams::default(), &STYLE);
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        for v in ends(&lines) {
            assert!(v[1].abs() <= MERCATOR_Y_MAX as f32 + 1e-5, "y within the Mercator map: {}", v[1]);
        }
        //the +-y_max borders are present; the poles themselves (lat +-90) are not, since Mercator sends them to infinity
        assert!(ends(&lines).any(|v| near(v[1], MERCATOR_Y_MAX as f32)) && ends(&lines).any(|v| near(v[1], -(MERCATOR_Y_MAX as f32))));
        let y75 = Projection::Mercator.lat_to_y(75.0_f64.to_radians(), ProjectionParams::default()) as f32;
        assert!(y75 > 75.0_f32.to_radians(), "Mercator stretches the 75 deg parallel");
        assert!(ends(&lines).any(|v| near(v[1], y75)), "the 75 deg parallel sits at its projected y");
    }

    //a parallel's arc length is its small-circle length, so a dashed graticule keeps an even pattern
    #[test]
    fn parallels_carry_their_small_circle_length() {
        let lines = graticule_lines(View::Globe, ProjectionParams::default(), &STYLE);
        let lat = 60.0_f64.to_radians();
        let first = lines
            .iter()
            .position(|l| (l.a[1] as f64 - lat.sin()).abs() < 1e-6 && l.s0 == 0.0)
            .expect("the 60 deg parallel");
        let last = &lines[first + PARALLEL_SEGMENTS as usize - 1];
        assert!((last.s1 as f64 - TAU * lat.cos()).abs() < 1e-5, "{}", last.s1);
    }
}
