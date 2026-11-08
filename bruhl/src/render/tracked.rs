use std::ops::Range;

const CHUNK: usize = 64; //elements per change stamp: a view re-uploads whole chunks, so this trades the length of the per-frame scan against how much an isolated write re-uploads

//a per-element array on a MapMode, indexed by a dense id. elements past the end read as the default, so a mode needs no map to be written to. every write that changes a value stamps its chunk with a fresh, increasing number, so any number of readers (one MapView each) can catch up on what changed since the stamp they last saw, without the mode knowing who reads it
#[derive(Debug)]
pub(crate) struct Tracked<T> {
    values: Vec<T>,
    default: T,
    stamp: u64,       //the latest stamp handed out
    chunks: Vec<u64>, //per CHUNK elements, the stamp of its latest write
}

impl<T: Copy + PartialEq> Tracked<T> {
    pub(crate) fn get(&self, i: usize) -> T {
        *self.get_ref(i)
    }
}

impl<T: Clone + PartialEq> Tracked<T> {
    pub(crate) fn new(default: T) -> Self {
        Self {
            values: Vec::new(),
            default,
            stamp: 0,
            chunks: Vec::new(),
        }
    }

    pub(crate) fn get_ref(&self, i: usize) -> &T {
        self.values.get(i).unwrap_or(&self.default)
    }

    //a write of the value already held changes nothing, so an embedder can re-push unchanged state every tick
    pub(crate) fn set(&mut self, i: usize, value: T) {
        if *self.get_ref(i) == value {
            return;
        }
        if i >= self.values.len() {
            self.values.resize(i + 1, self.default.clone());
        }
        self.values[i] = value;
        self.stamp += 1;
        let chunk = i / CHUNK;
        if chunk >= self.chunks.len() {
            self.chunks.resize(chunk + 1, 0);
        }
        self.chunks[chunk] = self.stamp;
    }

    //replace every element: those past the end of values return to the default
    pub(crate) fn set_all(&mut self, values: &[T]) {
        for i in 0..values.len().max(self.values.len()) {
            self.set(i, values.get(i).unwrap_or(&self.default).clone());
        }
        self.values.truncate(values.len());
    }

    pub(crate) fn stamp(&self) -> u64 {
        self.stamp
    }

    //the elements below len written after the stamp seen, as runs of whole chunks
    pub(crate) fn changed_since(&self, seen: u64, len: usize) -> Vec<Range<usize>> {
        let mut runs: Vec<Range<usize>> = Vec::new();
        if self.stamp <= seen {
            return runs;
        }
        for (chunk, &stamp) in self.chunks.iter().enumerate() {
            let start = chunk * CHUNK;
            if start >= len {
                break;
            }
            if stamp <= seen {
                continue;
            }
            let end = (start + CHUNK).min(len);
            match runs.last_mut() {
                Some(last) if last.end == start => last.end = end,
                _ => runs.push(start..end),
            }
        }
        runs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwritten_elements_read_as_the_default() {
        let mut t = Tracked::new(5);
        assert_eq!(t.get(1000), 5);
        t.set(3, 9);
        assert_eq!((t.get(2), t.get(3), t.get(4)), (5, 9, 5));
    }

    #[test]
    fn rewriting_the_same_value_stamps_nothing() {
        let mut t = Tracked::new(0);
        t.set(3, 9);
        let stamp = t.stamp();
        t.set(3, 9);
        t.set(70, 0);
        assert_eq!(t.stamp(), stamp);
        assert!(t.changed_since(stamp, 1000).is_empty());
    }

    //each reader catches up from its own stamp, so two views sharing a mode both see a write
    #[test]
    fn changes_are_reported_per_reader_in_merged_chunk_runs() {
        let mut t = Tracked::new(0);
        let early = t.stamp();
        t.set(1, 1);
        t.set(CHUNK + 2, 1);
        let middle = t.stamp();
        t.set(5 * CHUNK, 1);
        assert_eq!(t.changed_since(early, 10 * CHUNK), vec![0..2 * CHUNK, 5 * CHUNK..6 * CHUNK]);
        assert_eq!(t.changed_since(middle, 10 * CHUNK), vec![5 * CHUNK..6 * CHUNK]);
        assert_eq!(t.changed_since(t.stamp(), 10 * CHUNK), vec![]);
        assert_eq!(t.changed_since(early, CHUNK + 10), vec![0..CHUNK + 10], "clipped to the reader's length");
    }

    #[test]
    fn set_all_resets_the_tail_to_the_default() {
        let mut t = Tracked::new(0);
        t.set_all(&[1, 2, 3]);
        let stamp = t.stamp();
        t.set_all(&[1]);
        assert_eq!((t.get(0), t.get(1), t.get(2)), (1, 0, 0));
        assert_eq!(t.changed_since(stamp, 100), vec![0..CHUNK]);
    }
}
