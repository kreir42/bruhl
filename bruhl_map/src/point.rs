//a point on the unit sphere, in f64: every position in the API and the file. +Y is the north pole, (lat 0, lon 0) is +X and 90° W is +Z; angles are radians. a unit vector, so it is the same everywhere on the sphere (no seam at the antimeridian, no singular pole) and a .bruhl stores it as its three coordinates
use crate::sphere::primitives::{is_unit, lat_lon_to_unit, local_east, slerp, spherical_distance, unit_to_lat_lon};
use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use serde::{Deserialize, Serialize};

#[repr(transparent)] //a Vertex's position in a baked map's bytes, laid out as the [f64; 3] it was before Point
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
#[serde(transparent)]
pub struct Point(pub(crate) DVec3);

impl Point {
    pub const NORTH: Self = Self(DVec3::Y);
    pub const SOUTH: Self = Self(DVec3::NEG_Y);

    //latitude and longitude in radians, north and east positive
    pub fn from_lat_lon(lat: f64, lon: f64) -> Self {
        Self(lat_lon_to_unit(lat, lon))
    }

    //(latitude, longitude) in radians, longitude in -π..=π and 0 at the poles
    pub fn lat_lon(self) -> (f64, f64) {
        unit_to_lat_lon(self.0)
    }

    //the point in the direction of (x, y, z), which is normalized unless it already has unit length (so a point's own coordinates give it back exactly). the zero vector names no point
    pub fn from_xyz(x: f64, y: f64, z: f64) -> Self {
        Self::from_vector(DVec3::new(x, y, z))
    }

    //[x, y, z], unit length
    pub fn to_xyz(self) -> [f64; 3] {
        self.0.to_array()
    }

    //great-circle distance in radians, in 0..=π
    pub fn distance(self, to: Self) -> f64 {
        spherical_distance(self.0, to.0)
    }

    //the point a fraction t of the way along the shorter great circle to `to` (t = 0 is self, 1 is `to`). the two must not be antipodal, where no great circle is the shorter
    pub fn slerp(self, to: Self, t: f64) -> Self {
        Self(slerp(self.0, to.0, t))
    }

    //the compass bearing in radians (0 north, clockwise, π/2 east) at self of the great circle toward `to`, in -π..=π. at a pole, where north names no direction, it is measured from the 180° meridian (at the south pole, the 0° one)
    pub fn bearing_to(self, to: Self) -> f64 {
        let (p, q) = (self.0, to.0);
        let east = local_east(p);
        let t = q - p * p.dot(q);
        t.dot(east).atan2(t.dot(p.cross(east)))
    }

    fn from_vector(v: DVec3) -> Self {
        debug_assert!(v.is_finite() && v != DVec3::ZERO, "Point::from_xyz: {v:?} names no point");
        Self(if is_unit(v) { v } else { v.normalize() })
    }
}

#[cfg(feature = "glam")]
mod glam_conversions {
    use super::Point;
    use crate::ScreenPos;
    use glam::{DVec3, Vec2};

    //normalized as Point::from_xyz is, so any nonzero vector gives the point in its direction
    impl From<DVec3> for Point {
        fn from(v: DVec3) -> Self {
            Self::from_vector(v)
        }
    }

    impl From<Point> for DVec3 {
        fn from(p: Point) -> Self {
            p.0
        }
    }

    impl From<Vec2> for ScreenPos {
        fn from(v: Vec2) -> Self {
            Self::new(v.x, v.y)
        }
    }

    impl From<ScreenPos> for Vec2 {
        fn from(p: ScreenPos) -> Self {
            Vec2::new(p.x, p.y)
        }
    }

    #[cfg(test)]
    #[test]
    fn round_trips() {
        let p = Point::from_lat_lon(0.3, -2.0);
        assert_eq!(Point::from(DVec3::from(p)), p);
        assert_eq!(Point::from(DVec3::new(0.0, 3.0, 0.0)), Point::NORTH);
        assert_eq!(Vec2::from(ScreenPos::new(1.5, -2.0)), Vec2::new(1.5, -2.0));
    }
}

#[cfg(test)]
mod tests {
    use super::Point;
    use std::f64::consts::{FRAC_PI_2, PI};

    #[test]
    fn lat_lon_round_trips() {
        let p = Point::from_lat_lon(0.6, -1.0);
        let (lat, lon) = p.lat_lon();
        assert!((lat - 0.6).abs() < 1e-12 && (lon + 1.0).abs() < 1e-12);
        assert_eq!(Point::from_lat_lon(FRAC_PI_2, 0.0).to_xyz().map(|c| c.round()), [0.0, 1.0, 0.0]);
        assert_eq!(
            Point::from_lat_lon(0.0, -FRAC_PI_2).to_xyz().map(|c| c.round()),
            [0.0, 0.0, 1.0],
            "90° W is +Z"
        );
    }

    #[test]
    fn from_xyz_normalizes_only_off_unit() {
        let p = Point::from_lat_lon(0.3, 2.0);
        let [x, y, z] = p.to_xyz();
        assert_eq!(Point::from_xyz(x, y, z), p, "a point's own coordinates give it back exactly");
        assert_eq!(Point::from_xyz(0.0, -5.0, 0.0), Point::SOUTH);
    }

    #[test]
    fn distance_and_slerp() {
        let (a, b) = (Point::from_lat_lon(0.0, 0.0), Point::from_lat_lon(0.0, 1.0));
        assert!((a.distance(b) - 1.0).abs() < 1e-12);
        assert!((a.slerp(b, 0.25).distance(Point::from_lat_lon(0.0, 0.25))).abs() < 1e-12);
        assert!((Point::NORTH.distance(Point::SOUTH) - PI).abs() < 1e-12);
    }

    //north reads 0 and east a quarter turn clockwise from it
    #[test]
    fn bearing_to() {
        let p = Point::from_lat_lon(0.6, -1.0);
        assert!(p.bearing_to(Point::from_lat_lon(0.7, -1.0)).abs() < 1e-9);
        assert!((p.bearing_to(Point::from_lat_lon(0.6, -1.0 + 1e-6)) - FRAC_PI_2).abs() < 1e-5);
        assert!((p.bearing_to(Point::from_lat_lon(0.5, -1.0)).abs() - PI).abs() < 1e-9);
    }
}
