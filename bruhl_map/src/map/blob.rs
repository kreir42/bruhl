//a baked map: a built Map's tables as the bytes they are in memory, so a map embedded in the binary is borrowed in place with nothing parsed or built. include_map! bakes one at compile time. the layout follows the types a Map stores (repr(C), little-endian), so unlike a .bruhl file it is only read by the bruhl that wrote it: BLOB_VERSION changes with any of them
use super::{AreaBounds, DirectedEdge, Edge, MapError, Vertex};
use bytemuck::{AnyBitPattern, CheckedBitPattern, NoUninit};
use glam::DVec3;
use std::mem::size_of;

const MAGIC: &[u8; 8] = b"BRUHLBAK";
const BLOB_VERSION: u32 = 1;
const HEADER: usize = 16; //magic, version, section count
const ENTRY: usize = 12; //per section: its offset and length in bytes, and its element size
const ALIGN: usize = 8; //every section starts on it, so f64 tables cast in place; the whole blob must too

//the element sizes this layout assumes, checked when a blob is read, so a host and target that disagree fail loudly rather than misread
const _: () = assert!(size_of::<Vertex>() == 32 && size_of::<Edge>() == 16 && size_of::<DirectedEdge>() == 4);
const _: () = assert!(size_of::<AreaBounds>() == 72 && size_of::<DVec3>() == 24);

//sections in the order they are put; the reader takes them in the same order
#[derive(Default)]
pub(super) struct BlobWriter<'a> {
    sections: Vec<(&'a [u8], usize)>, //bytes, element size
}

impl<'a> BlobWriter<'a> {
    pub(super) fn put<T: NoUninit>(&mut self, items: &'a [T]) {
        self.sections.push((bytemuck::cast_slice(items), size_of::<T>()));
    }

    pub(super) fn put_bytes(&mut self, bytes: &'a [u8]) {
        self.sections.push((bytes, 1));
    }

    pub(super) fn finish(self) -> Vec<u8> {
        let aligned = |n: usize| n.next_multiple_of(ALIGN);
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&BLOB_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.sections.len() as u32).to_le_bytes());
        let mut offset = aligned(HEADER + ENTRY * self.sections.len());
        for (bytes, size) in &self.sections {
            for v in [offset, bytes.len(), *size] {
                out.extend_from_slice(&u32::try_from(v).expect("a baked map stays under 4 GiB").to_le_bytes());
            }
            offset = aligned(offset + bytes.len());
        }
        for (bytes, _) in &self.sections {
            out.resize(aligned(out.len()), 0);
            out.extend_from_slice(bytes);
        }
        out
    }
}

pub(super) struct BlobReader {
    data: &'static [u8],
    count: usize,
    next: usize,
}

fn damaged(msg: impl Into<String>) -> MapError {
    MapError::Parse(format!("baked map: {}", msg.into()))
}

impl BlobReader {
    pub(super) fn new(data: &'static [u8]) -> Result<Self, MapError> {
        if cfg!(target_endian = "big") {
            return Err(damaged("baked maps are little-endian, and this target isn't"));
        }
        if data.len() < HEADER || &data[..8] != MAGIC {
            return Err(damaged("no baked map header"));
        }
        let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        if word(8) != BLOB_VERSION {
            return Err(damaged(format!("format version {}, this build reads {BLOB_VERSION}", word(8))));
        }
        if !(data.as_ptr() as usize).is_multiple_of(ALIGN) {
            return Err(damaged(format!("not aligned to {ALIGN} bytes")));
        }
        let count = word(12) as usize;
        if data.len() < HEADER + ENTRY * count {
            return Err(damaged("truncated section table"));
        }
        Ok(Self { data, count, next: 0 })
    }

    //the next section's bytes, if it holds elements of this size
    fn take_bytes(&mut self, size: usize) -> Result<&'static [u8], MapError> {
        if self.next == self.count {
            return Err(damaged("fewer sections than a map has"));
        }
        let at = HEADER + ENTRY * self.next;
        let word = |i: usize| u32::from_le_bytes(self.data[at + 4 * i..at + 4 * i + 4].try_into().unwrap()) as usize;
        let (offset, len, stored) = (word(0), word(1), word(2));
        if stored != size {
            return Err(damaged(format!(
                "section {} holds {stored}-byte elements, this build's are {size}",
                self.next
            )));
        }
        self.next += 1;
        self.data.get(offset..offset + len).ok_or_else(|| damaged("truncated section"))
    }

    pub(super) fn take<T: AnyBitPattern>(&mut self) -> Result<&'static [T], MapError> {
        let bytes = self.take_bytes(size_of::<T>())?;
        bytemuck::try_cast_slice(bytes).map_err(|e| damaged(format!("section {}: {e}", self.next - 1)))
    }

    //a section of a type with invalid bit patterns (bools): checked element by element, a pass over memory
    pub(super) fn take_checked<T: CheckedBitPattern>(&mut self) -> Result<&'static [T], MapError> {
        let bytes = self.take_bytes(size_of::<T>())?;
        bytemuck::checked::try_cast_slice(bytes).map_err(|e| damaged(format!("section {}: {e}", self.next - 1)))
    }

    pub(super) fn take_str(&mut self) -> Result<&'static str, MapError> {
        std::str::from_utf8(self.take_bytes(1)?).map_err(|e| damaged(e.to_string()))
    }

    pub(super) fn take_raw(&mut self) -> Result<&'static [u8], MapError> {
        self.take_bytes(1)
    }

    pub(super) fn finish(self) -> Result<(), MapError> {
        if self.next != self.count {
            return Err(damaged("more sections than a map has"));
        }
        Ok(())
    }
}

//bytes aligned for a baked map: include_map! embeds its blob as Aligned(*include_bytes!(...)), so the blob's tables cast in place
#[repr(C, align(8))]
pub struct Aligned<T: ?Sized>(pub T);
