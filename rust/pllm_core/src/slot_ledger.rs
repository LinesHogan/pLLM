//! Numeric page holds, allocation generations and event fences for PTTS and hidden rows.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::packed_rows::column;

pyo3::create_exception!(_core, PageCapacity, pyo3::exceptions::PyRuntimeError);

pub(crate) type Array<'py> = Bound<'py, PyArray1<i64>>;

/// Each field has its own page count: older versions keep only the fields their readers pin.
#[derive(Default)]
pub(crate) struct Pool {
    pub width: usize,
    pub capacities: Vec<usize>,
    offsets: Vec<usize>,
    ready: Vec<BTreeSet<usize>>,
    fenced: Vec<BTreeSet<usize>>,
    hands: Vec<usize>,
    returned: Vec<Vec<usize>>,
    slot_fences: HashMap<usize, HashSet<i64>>,
    holders: Vec<i64>,
    generations: Vec<i64>,
    fences: BTreeMap<i64, HashSet<usize>>,
    released: BTreeMap<usize, Vec<i64>>,
}

impl Pool {
    pub(crate) fn new(capacities: Vec<usize>) -> Self {
        let offsets: Vec<usize> = capacities
            .iter()
            .scan(0, |start, &capacity| {
                let offset = *start;
                *start += capacity;
                Some(offset)
            })
            .collect();
        let pages = capacities.iter().sum();
        Self {
            released: BTreeMap::new(),
            width: capacities.len(),
            ready: capacities.iter().map(|&n| (0..n).collect()).collect(),
            hands: vec![0; capacities.len()],
            returned: vec![Vec::new(); capacities.len()],
            slot_fences: HashMap::new(),
            fenced: vec![BTreeSet::new(); capacities.len()],
            capacities,
            offsets,
            holders: vec![0; pages],
            generations: vec![0; pages],
            fences: BTreeMap::new(),
        }
    }

    fn index(&self, field: usize, slot: usize) -> usize {
        assert!(slot < self.capacities[field]);
        self.offsets[field] + slot
    }

    pub fn free_count(&self, field: usize) -> usize {
        self.ready[field].len() + self.fenced[field].len() + self.returned[field].len()
    }

    fn make_free(&mut self, field: usize, slot: usize) {
        let index = self.index(field, slot);
        if self.slot_fences.contains_key(&index) {
            self.fenced[field].insert(slot);
        } else {
            self.ready[field].insert(slot);
        }
    }

    pub fn collect(&mut self, completed: &[i64]) {
        for event in completed {
            if let Some(slots) = self.fences.remove(event) {
                for index in slots {
                    let remaining = self.slot_fences.get_mut(&index).unwrap();
                    remaining.remove(event);
                    if remaining.is_empty() {
                        self.slot_fences.remove(&index);
                        let field = self.offsets.partition_point(|&start| start <= index) - 1;
                        let slot = index - self.offsets[field];
                        if self.fenced[field].remove(&slot) {
                            self.ready[field].insert(slot);
                        }
                    }
                }
            }
        }
    }

    pub fn events(&self) -> Vec<i64> {
        self.fences.keys().copied().collect()
    }

    pub fn allocate(
        &mut self,
        field: usize,
        count: usize,
    ) -> PyResult<(Vec<i64>, Vec<i64>, Vec<i64>)> {
        if self.free_count(field) < count {
            return Err(PageCapacity::new_err(
                "Slot capacity is exhausted; release current holders before retrying",
            ));
        }
        let offset = self.offsets[field];
        if count == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        // Index only slots returned since the last allocation. A release just appends.
        while let Some(slot) = self.returned[field].pop() {
            self.make_free(field, slot);
        }
        let mut slots = Vec::with_capacity(count);
        let mut waits = BTreeSet::new();
        let hand = self.hands[field];
        for free in [&self.ready[field], &self.fenced[field]] {
            slots.extend(
                free.range(hand..)
                    .chain(free.range(..hand))
                    .take(count - slots.len())
                    .copied(),
            );
        }
        for &slot in &slots {
            if !self.ready[field].remove(&slot) {
                self.fenced[field].remove(&slot);
                let index = offset + slot;
                for event in self.slot_fences.remove(&index).unwrap() {
                    waits.insert(event);
                    let pending = self.fences.get_mut(&event).unwrap();
                    pending.remove(&index);
                    if pending.is_empty() {
                        self.fences.remove(&event);
                    }
                }
            }
        }
        self.hands[field] = slots[count - 1] + 1;
        let generations = slots
            .iter()
            .map(|&slot| self.generations[offset + slot])
            .collect();
        for &slot in &slots {
            self.holders[offset + slot] = 1;
        }
        Ok((
            slots.into_iter().map(|v| v as i64).collect(),
            generations,
            waits.into_iter().collect(),
        ))
    }

    pub(crate) fn slot_events(&self, field: usize, slots: &[i64]) -> Vec<i64> {
        slots
            .iter()
            .filter_map(|&slot| self.slot_fences.get(&self.index(field, slot as usize)))
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    pub(crate) fn holder_count(&self, field: usize, slot: usize) -> i64 {
        self.holders[self.offsets[field] + slot]
    }

    #[cfg(test)]
    pub(crate) fn is_sole_owner(&self, field: usize, slot: usize) -> bool {
        self.holder_count(field, slot) == 1
    }

    pub fn share(&mut self, field: usize, slots: &[i64]) {
        for &slot in slots {
            let index = self.index(field, slot as usize);
            self.holders[index] += 1;
        }
    }

    /// Hold the `held` fields of a [rows, fields] slot matrix.
    pub fn hold(&mut self, slots: &[i64], held: &[bool]) {
        for (position, &slot) in slots.iter().enumerate() {
            if held[position % self.width] {
                let index = self.index(position % self.width, slot as usize);
                self.holders[index] += 1;
            }
        }
    }

    pub fn release(&mut self, slots: &[i64], held: &[bool], completion: i64) {
        self.release_holds(slots, held, completion, 1);
    }

    pub fn release_holds(&mut self, slots: &[i64], held: &[bool], completion: i64, holds: i64) {
        for (position, &slot) in slots.iter().enumerate() {
            let field = position % self.width;
            if !held[field] {
                continue;
            }
            let slot = slot as usize;
            let index = self.index(field, slot);
            if completion != 0 {
                if self.fences.entry(completion).or_default().insert(index) {
                    self.slot_fences
                        .entry(index)
                        .or_default()
                        .insert(completion);
                }
            }
            self.holders[index] -= holds;
            assert!(self.holders[index] >= 0);
            if self.holders[index] == 0 {
                self.generations[index] += 1;
                if let Some(released) = self.released.get_mut(&field) {
                    released.push(slot as i64);
                } else {
                    self.returned[field].push(slot);
                }
            }
        }
    }

    fn validate_holds(&self, slots: &[i64], releasing: bool) -> PyResult<()> {
        let mut decrements = HashMap::new();
        for (i, &slot) in slots.iter().enumerate() {
            let field = i % self.width;
            if slot < 0 || slot as usize >= self.capacities[field] {
                return Err(PyValueError::new_err("slot outside field capacity"));
            }
            let index = self.index(field, slot as usize);
            let needed = if releasing {
                let n = decrements.entry(index).or_insert(0);
                *n += 1;
                *n
            } else {
                1
            };
            if self.holders[index] < needed {
                return Err(PyValueError::new_err("slot has insufficient live holds"));
            }
        }
        Ok(())
    }

    fn check_page(&self, field: usize, slot: usize, generation: i64) {
        assert!(self.live_page(field, slot, generation));
    }

    /// Whether a page still holds the allocation `generation` names: held, and not reclaimed since.
    fn live_page(&self, field: usize, slot: usize, generation: i64) -> bool {
        let index = self.index(field, slot);
        self.holders[index] >= 1 && self.generations[index] == generation
    }
}

/// Single-owner numeric storage shared with an arena or used alone by hidden-row capture.
#[pyclass(unsendable)]
pub struct SlotLedger {
    pub(crate) pool: Pool,
}

type Allocation<'py> = (Array<'py>, Array<'py>, Array<'py>, Array<'py>);

#[pymethods]
impl SlotLedger {
    #[new]
    fn new(capacities: Vec<usize>) -> Self {
        Self {
            pool: Pool::new(capacities),
        }
    }

    /// Indirect fields retire their entry holds when the last physical slot hold ends.
    fn track_releases(&mut self, field: usize) {
        self.pool.released.entry(field).or_default();
    }

    /// Peek without freeing slots so a failed sparse retirement can retry without losing them.
    /// Only `acknowledge_releases` makes successfully retired slots reusable.
    fn released_slots(&self) -> Vec<(usize, Vec<i64>, Vec<i64>)> {
        self.pool
            .released
            .iter()
            .filter(|(_, slots)| !slots.is_empty())
            .map(|(&field, slots)| (field, slots.clone(), self.pool.slot_events(field, slots)))
            .collect()
    }

    fn acknowledge_releases(&mut self, field: usize, slots: Vec<i64>) -> PyResult<()> {
        let pending = self
            .pool
            .released
            .get_mut(&field)
            .filter(|p| p.starts_with(&slots))
            .ok_or_else(|| PyValueError::new_err("slots do not match pending releases"))?;
        self.pool.returned[field].extend(pending.drain(..slots.len()).map(|s| s as usize));
        Ok(())
    }

    fn free_count(&self, field: usize) -> usize {
        self.pool.free_count(field)
    }

    fn allocate<'py>(
        &mut self,
        py: Python<'py>,
        field: usize,
        count: usize,
        completed: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Allocation<'py>> {
        let completed = column(&completed)?;
        let pool = &mut self.pool;
        let (slots, generations, waits) = py.allow_threads(|| {
            pool.collect(completed);
            pool.allocate(field, count)
        })?;
        Ok((
            slots.into_pyarray(py),
            generations.into_pyarray(py),
            waits.into_pyarray(py),
            pool.events().into_pyarray(py),
        ))
    }

    fn hold(&mut self, slots: PyReadonlyArray2<'_, i64>) -> PyResult<()> {
        if slots.shape()[1] != self.pool.width {
            return Err(PyValueError::new_err("expected one slot column per field"));
        }
        let slots = column(&slots)?;
        let pool = &mut self.pool;
        pool.validate_holds(slots, false)?;
        let held = vec![true; pool.width];
        pool.hold(slots, &held);
        Ok(())
    }

    fn release<'py>(
        &mut self,
        py: Python<'py>,
        slots: PyReadonlyArray2<'py, i64>,
        completion: i64,
        completed: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Array<'py>> {
        if slots.shape()[1] != self.pool.width {
            return Err(PyValueError::new_err("expected one slot column per field"));
        }
        let (slots, completed) = (column(&slots)?, column(&completed)?);
        let pool = &mut self.pool;
        pool.validate_holds(slots, true)?;
        pool.collect(completed);
        let held = vec![true; pool.width];
        pool.release(slots, &held, completion);
        Ok(pool.events().into_pyarray(py))
    }

    fn check_page(&self, field: usize, slot: usize, generation: i64) {
        self.pool.check_page(field, slot, generation);
    }

    /// Per field of one version, whether its page is still live.
    fn live(
        &self,
        slots: PyReadonlyArray1<'_, i64>,
        generations: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Vec<bool>> {
        let (slots, generations) = (column(&slots)?, column(&generations)?);
        assert_eq!(slots.len(), self.pool.width);
        Ok((0..self.pool.width)
            .map(|field| {
                self.pool
                    .live_page(field, slots[field] as usize, generations[field])
            })
            .collect())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SlotLedger>()?;
    m.add("PageCapacity", m.py().get_type::<PageCapacity>())?;
    Ok(())
}
