use super::{Edge, EdgeId, Vertex, VertexId};
use crate::sphere::primitives::{nearest_point_on_arc, slerp, spherical_distance};
use glam::DVec3;
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use std::collections::HashSet;

const EDGE_QUERY_MARGIN_RAD: f64 = 0.2; //edge candidate search radius beyond the query radius
const EDGE_SAMPLE_SPACING_RAD: f64 = 1.5 * EDGE_QUERY_MARGIN_RAD; //max arc length between an edge's index samples; under twice the margin, so every point on the arc is within the margin of a sample, with slack for rounding

//euclidean chord length squared between two unit vectors separated by angle radians; monotonic with angular distance, so kiddo's squared-euclidean queries correspond to spherical ones
fn chord_sq_for_angle(angle: f64) -> f64 {
    2.0 - 2.0 * angle.cos()
}

//k-d trees over a Map's vertices and edge samples; a query result is an index into the slice the tree was built from. euclidean distance on unit vectors is monotonic with angular distance, so nearest-neighbour and radius queries correspond to the spherical ones
//immutable trees, since a Map never changes and its points commonly share a coordinate exactly (a lat/lon grid's rows all have one y), which the mutable tree's fixed-size buckets reject with a panic
#[derive(Debug)]
pub(super) struct SpatialIndex {
    vertices: ImmutableKdTree<f64, 3>,
    edge_samples: ImmutableKdTree<f64, 3>,
    sample_edges: Vec<u32>, //per edge sample, the edge it lies on
}

impl SpatialIndex {
    pub(super) fn build(vertices: &[Vertex], edges: &[Edge]) -> Self {
        let vertex_points: Vec<[f64; 3]> = vertices.iter().map(|v| v.pos.to_array()).collect();
        let (mut samples, mut sample_edges) = (Vec::new(), Vec::new());
        for (i, e) in edges.iter().enumerate() {
            let (a, b) = (vertices[e.v0.index()].pos, vertices[e.v1.index()].pos);
            //one sample at the centre of each of n equal sub-arcs, so a query within radius of any point on the arc is within radius + EDGE_QUERY_MARGIN_RAD of a sample
            let n = (spherical_distance(a, b) / EDGE_SAMPLE_SPACING_RAD).ceil().max(1.0) as usize;
            for k in 0..n {
                samples.push(slerp(a, b, (k as f64 + 0.5) / n as f64).to_array());
                sample_edges.push(i as u32);
            }
        }
        Self {
            vertices: ImmutableKdTree::new_from_slice(&vertex_points),
            edge_samples: ImmutableKdTree::new_from_slice(&samples),
            sample_edges,
        }
    }

    pub(super) fn nearest_vertex(&self, vertices: &[Vertex], p: DVec3, radius: f64) -> Option<(VertexId, f64)> {
        if vertices.is_empty() {
            return None;
        }
        let nearest = self.vertices.nearest_one::<SquaredEuclidean>(&p.to_array()).item as u32;
        let dist = spherical_distance(p, vertices[nearest as usize].pos);
        (dist <= radius).then_some((VertexId(nearest), dist))
    }

    pub(super) fn nearest_edge(&self, vertices: &[Vertex], edges: &[Edge], p: DVec3, radius: f64) -> Option<(EdgeId, DVec3)> {
        self.edges_within(vertices, edges, p, radius)
            .into_iter()
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(id, on_arc, _)| (id, on_arc))
    }

    //every edge within radius of p, once each, as (id, nearest point on its arc, angular distance), in no order. narrows to candidates by a radius query, then refines each against the true arc
    pub(super) fn edges_within(&self, vertices: &[Vertex], edges: &[Edge], p: DVec3, radius: f64) -> Vec<(EdgeId, DVec3, f64)> {
        if edges.is_empty() {
            return Vec::new();
        }
        let chord_sq = chord_sq_for_angle((radius + EDGE_QUERY_MARGIN_RAD).min(std::f64::consts::PI));
        let mut seen: HashSet<u32> = HashSet::new();
        let mut out = Vec::new();
        for sample in self.edge_samples.within_unsorted::<SquaredEuclidean>(&p.to_array(), chord_sq) {
            let edge = self.sample_edges[sample.item as usize];
            if !seen.insert(edge) {
                continue; //several samples may point at the same edge
            }
            let e = &edges[edge as usize];
            let on_arc = nearest_point_on_arc(p, vertices[e.v0.index()].pos, vertices[e.v1.index()].pos);
            let d = spherical_distance(p, on_arc);
            if d <= radius {
                out.push((EdgeId(edge), on_arc, d));
            }
        }
        out
    }
}
