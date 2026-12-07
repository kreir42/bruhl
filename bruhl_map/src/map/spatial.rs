use super::{Edge, EdgeId, Vertex, VertexId};
use crate::sphere::primitives::{nearest_point_on_arc, slerp, spherical_distance};
use glam::DVec3;
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use std::{collections::HashSet, f64::consts::PI};

//euclidean chord length squared between two unit vectors separated by angle radians; monotonic with angular distance, so kiddo's squared-euclidean queries correspond to spherical ones. by the half-angle sine, which keeps its precision at the tiny angles a dense map's sample margin reaches, where 2 - 2 cos(angle) cancels to nothing
fn chord_sq_for_angle(angle: f64) -> f64 {
    (2.0 * (angle / 2.0).sin()).powi(2)
}

//k-d trees over a Map's vertices and edges; a query result is an index into the slice the tree was built from. euclidean distance on unit vectors is monotonic with angular distance, so nearest-neighbor and radius queries correspond to the spherical ones
//immutable trees, since a Map never changes and its points commonly share a coordinate exactly (a lat/lon grid's rows all have one y), which the mutable tree's fixed-size buckets reject with a panic
#[derive(Debug)]
pub(super) struct SpatialIndex {
    vertices: ImmutableKdTree<f64, 3>,
    edges: ArcIndex, //arc i is edge i
}

impl SpatialIndex {
    pub(super) fn build(vertices: &[Vertex], edges: &[Edge]) -> Self {
        let vertex_points: Vec<[f64; 3]> = vertices.iter().map(|v| v.pos.0.to_array()).collect();
        let arcs = edges
            .iter()
            .map(|e| (vertices[e.v0.index()].pos.0, vertices[e.v1.index()].pos.0))
            .collect();
        Self {
            vertices: ImmutableKdTree::new_from_slice(&vertex_points),
            edges: ArcIndex::build(arcs),
        }
    }

    pub(super) fn nearest_vertex(&self, vertices: &[Vertex], p: DVec3, radius: f64) -> Option<(VertexId, f64)> {
        if vertices.is_empty() {
            return None;
        }
        let nearest = self.vertices.nearest_one::<SquaredEuclidean>(&p.to_array()).item as u32;
        let dist = spherical_distance(p, vertices[nearest as usize].pos.0);
        (dist <= radius).then_some((VertexId(nearest), dist))
    }

    pub(super) fn nearest_edge(&self, p: DVec3, radius: f64) -> Option<(EdgeId, DVec3)> {
        self.edges.nearest(p, radius).map(|(i, on_arc, _)| (EdgeId(i), on_arc))
    }

    //every edge within radius of p, once each, as (id, nearest point on its arc, angular distance), in no order
    pub(super) fn edges_within(&self, p: DVec3, radius: f64) -> Vec<(EdgeId, DVec3, f64)> {
        self.edges
            .within(p, radius)
            .into_iter()
            .map(|(i, on_arc, d)| (EdgeId(i), on_arc, d))
            .collect()
    }
}

//a k-d tree over samples along a set of arcs, for the arcs near a point: a radius query over the samples, padded by the margin, narrows to candidates, and each is then measured against its true arc. the sample spacing is the arcs' mean length, so there are at most twice as many samples as arcs however their lengths vary
#[derive(Debug)]
pub(super) struct ArcIndex {
    arcs: Vec<(DVec3, DVec3)>,
    samples: ImmutableKdTree<f64, 3>,
    sample_arcs: Vec<u32>, //per sample, the arc it lies on
    margin: f64,           //every point of an arc lies within this of one of its samples
}

impl ArcIndex {
    pub(super) fn build(arcs: Vec<(DVec3, DVec3)>) -> Self {
        let lengths: Vec<f64> = arcs.iter().map(|&(a, b)| spherical_distance(a, b)).collect();
        let spacing = (lengths.iter().sum::<f64>() / arcs.len().max(1) as f64).max(1e-9);
        let (mut samples, mut sample_arcs) = (Vec::new(), Vec::new());
        for (i, (&(a, b), &length)) in arcs.iter().zip(&lengths).enumerate() {
            //one sample at the center of each of n equal sub-arcs, none longer than spacing
            let n = (length / spacing).ceil().max(1.0) as usize;
            for k in 0..n {
                samples.push(slerp(a, b, (k as f64 + 0.5) / n as f64).to_array());
                sample_arcs.push(i as u32);
            }
        }
        Self {
            arcs,
            samples: ImmutableKdTree::new_from_slice(&samples),
            sample_arcs,
            margin: spacing / 1.5, //over half a sub-arc, with slack for rounding
        }
    }

    //the nearest point of arc i to p, and its distance
    fn measure(&self, i: u32, p: DVec3) -> (u32, DVec3, f64) {
        let (u, v) = self.arcs[i as usize];
        let on_arc = nearest_point_on_arc(p, u, v);
        (i, on_arc, spherical_distance(p, on_arc))
    }

    //the arc of the sample nearest p, measured: its distance bounds the nearest arc's from above. None without arcs
    fn first_guess(&self, p: DVec3) -> Option<(u32, DVec3, f64)> {
        (!self.arcs.is_empty()).then(|| {
            self.measure(
                self.sample_arcs[self.samples.nearest_one::<SquaredEuclidean>(&p.to_array()).item as usize],
                p,
            )
        })
    }

    //every arc with a sample within radius + margin of p, a superset of the arcs within radius; an arc once per such sample
    fn candidates(&self, p: DVec3, radius: f64) -> impl Iterator<Item = u32> {
        let chord_sq = chord_sq_for_angle((radius + self.margin).min(PI));
        let samples = self.samples.within_unsorted::<SquaredEuclidean>(&p.to_array(), chord_sq);
        samples.into_iter().map(|sample| self.sample_arcs[sample.item as usize])
    }

    //the arc nearest p within radius, as (index, nearest point on it, distance)
    pub(super) fn nearest(&self, p: DVec3, radius: f64) -> Option<(u32, DVec3, f64)> {
        let first = self.first_guess(p)?;
        let nearest = self
            .candidates(p, first.2.min(radius))
            .map(|i| self.measure(i, p))
            .fold(first, |a, b| if b.2 < a.2 { b } else { a });
        (nearest.2 <= radius).then_some(nearest)
    }

    //the distance from p to the nearest arc; once that is known to be at most floor, any distance at most floor that some arc reaches. infinite without arcs
    pub(super) fn nearest_distance(&self, p: DVec3, floor: f64) -> f64 {
        match self.first_guess(p) {
            None => f64::INFINITY,
            Some((_, _, d)) if d <= floor => d,
            Some((_, _, d)) => self.candidates(p, d).map(|i| self.measure(i, p).2).fold(d, f64::min),
        }
    }

    //every arc within radius of p, once each, as (index, nearest point on it, distance), in no order
    pub(super) fn within(&self, p: DVec3, radius: f64) -> Vec<(u32, DVec3, f64)> {
        if self.arcs.is_empty() {
            return Vec::new();
        }
        let mut seen = HashSet::new();
        self.candidates(p, radius)
            .filter(|&i| seen.insert(i))
            .map(|i| self.measure(i, p))
            .filter(|&(_, _, d)| d <= radius)
            .collect()
    }
}
