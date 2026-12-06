//undo and redo by whole snapshots: simple, and right whatever an edit did. each snapshot carries the id of the state it is and its estimated size; the oldest are dropped past a byte budget, keeping at least one undo step
use std::collections::VecDeque;

pub const DEFAULT_BUDGET: usize = 256 << 20; //bytes of snapshots kept for undo
const MAX_STEPS: usize = 500;

struct Entry<T> {
    state: T,
    id: u64,
    bytes: usize,
}

pub struct History<T> {
    undo: VecDeque<Entry<T>>,
    redo: Vec<Entry<T>>,
    budget: usize,
    used: usize, //bytes of the undo entries
}

impl<T> History<T> {
    pub fn new(budget: usize) -> Self {
        Self {
            undo: VecDeque::new(),
            redo: Vec::new(),
            budget,
            used: 0,
        }
    }

    //record the state an edit left, before it, so undo can go back to it. a new edit ends the redo branch
    pub fn push(&mut self, state: T, id: u64, bytes: usize) {
        self.redo.clear();
        self.undo.push_back(Entry { state, id, bytes });
        self.used += bytes;
        while self.undo.len() > 1 && (self.used > self.budget || self.undo.len() > MAX_STEPS) {
            let dropped = self.undo.pop_front().expect("more than one entry");
            self.used -= dropped.bytes;
        }
    }

    //trade the current state for the one before it: Some((state, id)), or None with nothing to undo
    pub fn undo(&mut self, current: T, id: u64, bytes: usize) -> Option<(T, u64)> {
        let entry = self.undo.pop_back()?;
        self.used -= entry.bytes;
        self.redo.push(Entry { state: current, id, bytes });
        Some((entry.state, entry.id))
    }

    //trade the current state for the one undo left
    pub fn redo(&mut self, current: T, id: u64, bytes: usize) -> Option<(T, u64)> {
        let entry = self.redo.pop()?;
        self.used += bytes;
        self.undo.push_back(Entry { state: current, id, bytes });
        Some((entry.state, entry.id))
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.used = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_and_redo_walk_the_states_and_a_new_edit_ends_the_redo_branch() {
        let mut h = History::new(usize::MAX);
        h.push("a", 0, 1); //the edit from a (id 0) to b (id 1)
        h.push("b", 1, 1);
        assert_eq!(h.undo("c", 2, 1), Some(("b", 1)));
        assert_eq!(h.undo("b", 1, 1), Some(("a", 0)));
        assert_eq!(h.undo("a", 0, 1), None);
        assert_eq!(h.redo("a", 0, 1), Some(("b", 1)));
        h.push("b", 1, 1); //an edit from b to d
        assert!(!h.can_redo(), "the edit ended the branch that led to c");
        assert_eq!(h.undo("d", 3, 1), Some(("b", 1)));
    }

    #[test]
    fn the_oldest_steps_go_past_the_budget_but_one_stays() {
        let mut h = History::new(10);
        for i in 0..5 {
            h.push(i, i as u64, 4);
        }
        assert_eq!(h.undo(5, 5, 4), Some((4, 4)));
        assert_eq!(h.undo(4, 4, 4), Some((3, 3)));
        assert_eq!(h.undo(3, 3, 4), None, "two 4-byte steps fit in 10 bytes");
        let mut h = History::new(1);
        h.push(0, 0, 100);
        assert!(h.can_undo(), "one step stays whatever its size");
    }
}
