use bytemuck::Pod;
use std::ops::{Range, Sub};

const MIN_BYTES: u64 = 256; //a floor so a buffer is never zero-sized and tiny maps don't churn the allocator
pub(crate) const DYNAMIC_BUFFER_GROWTH_FACTOR: f64 = 1.5; //headroom for per-frame data whose size jitters

//a wgpu buffer that resizes to fit its uploads, like a GPU-side Vec. it never shrinks; on overflow it reallocates to needed*growth bytes. growth 1.0 grows to an exact fit (edits-only static geometry), DYNAMIC_BUFFER_GROWTH_FACTOR leaves headroom for per-frame data whose size jitters (the hover/ghost overlays). the buffer is bound by .buffer(), re-fetched after each upload. write patches a range of what an upload put there, so a restyle uploads only what changed
pub(crate) struct GrowableBuffer {
    buffer: wgpu::Buffer,
    capacity: u64, //bytes
    usage: wgpu::BufferUsages,
    growth: f64, //1.0 for exact fit
    label: &'static str,
}

impl GrowableBuffer {
    pub(crate) fn new(device: &wgpu::Device, usage: wgpu::BufferUsages, growth: f64, label: &'static str) -> Self {
        Self {
            buffer: create(device, usage, label, MIN_BYTES),
            capacity: MIN_BYTES,
            usage,
            growth,
            label,
        }
    }

    //replace the buffer contents with "data", reallocating first if it no longer fits. returns the element count for the draw call
    //a caller that binds the buffer in a bind group must rebuild that bind group afterwards, since an overflow swaps the wgpu::Buffer
    pub(crate) fn upload<T: Pod>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[T]) -> u32 {
        let bytes = std::mem::size_of_val(data) as u64;
        if let Some(capacity) = grown_capacity(self.capacity, bytes, self.growth) {
            self.capacity = capacity;
            self.buffer = create(device, self.usage, self.label, capacity);
        }
        if !data.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(data));
        }
        data.len() as u32
    }

    //overwrite the elements from index start on, in place; they must lie within what the last upload held
    pub(crate) fn write<T: Pod>(&self, queue: &wgpu::Queue, start: usize, data: &[T]) {
        let offset = (start * std::mem::size_of::<T>()) as u64;
        debug_assert!(
            offset + std::mem::size_of_val(data) as u64 <= self.capacity,
            "GrowableBuffer::write past the end"
        );
        if !data.is_empty() {
            queue.write_buffer(&self.buffer, offset, bytemuck::cast_slice(data));
        }
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

//ascending, disjoint ranges joined across gaps of at most gap: each instance spanned costs a vertex shader run (to draw) or a re-sent instance (to write), each separate range a draw call or a write
pub(crate) fn join_runs<T: Copy + Ord + Sub<Output = T>>(ranges: impl IntoIterator<Item = Range<T>>, gap: T) -> Vec<Range<T>> {
    let mut runs: Vec<Range<T>> = Vec::new();
    for next in ranges.into_iter().filter(|r| !r.is_empty()) {
        match runs.last_mut() {
            Some(run) if next.start - run.end <= gap => run.end = next.end,
            _ => runs.push(next),
        }
    }
    runs
}

fn create(device: &wgpu::Device, usage: wgpu::BufferUsages, label: &'static str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

//the new capacity (bytes) needed to hold "needed" bytes given "current", or None if it already fits. never shrinks
fn grown_capacity(current: u64, needed: u64, growth: f64) -> Option<u64> {
    (needed > current).then(|| aligned(((needed as f64) * growth).ceil() as u64))
}

fn aligned(bytes: u64) -> u64 {
    bytes.div_ceil(wgpu::COPY_BUFFER_ALIGNMENT) * wgpu::COPY_BUFFER_ALIGNMENT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_runs_bridges_gaps_up_to_the_limit() {
        assert!(join_runs([], 4).is_empty());
        assert_eq!(join_runs([0..2, 2..5], 0), vec![0..5], "adjacent ranges merge at any gap");
        assert_eq!(
            join_runs([0..2, 6..7, 12..13], 4),
            vec![0..7, 12..13],
            "a gap of exactly 4 is bridged, one of 5 is not"
        );
        assert_eq!(
            join_runs([0..2, 3..3, 9..10], 4),
            vec![0..2, 9..10],
            "an empty range draws nothing and bridges nothing"
        );
    }

    #[test]
    fn grows_only_when_needed_and_never_shrinks() {
        assert_eq!(grown_capacity(256, 100, 1.0), None); //fits
        assert_eq!(grown_capacity(256, 256, 1.0), None); //exact fit, no realloc
        assert_eq!(grown_capacity(1000, 16, DYNAMIC_BUFFER_GROWTH_FACTOR), None); //never shrinks below the high-water mark
        assert_eq!(grown_capacity(256, 300, 1.0), Some(300)); //static: exact growth
        assert_eq!(grown_capacity(256, 300, DYNAMIC_BUFFER_GROWTH_FACTOR), Some(aligned(450))); //dynamic headroom
    }

    #[test]
    fn capacity_is_copy_aligned() {
        let cap = grown_capacity(0, 6, 1.0).unwrap();
        assert_eq!(cap % wgpu::COPY_BUFFER_ALIGNMENT, 0);
        assert!(cap >= 6);
    }
}
