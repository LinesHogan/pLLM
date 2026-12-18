//! Single-owner PTTS admission, transition, exact-pin and publication bookkeeping.
//!
//! Python retains tensors and completion events. This ledger owns every numeric fact and
//! returns only array snapshots, copy descriptors and event IDs for the owner to enqueue.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::packed_rows::column;
use crate::slot_ledger::{Array, PageCapacity, Pool, SlotLedger};

type Matrix<'py> = Bound<'py, PyArray2<i64>>;
type Mask<'py> = Bound<'py, PyArray2<bool>>;
type RefColumns<'py> = (
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    Option<PyReadonlyArray1<'py, i64>>,
);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct StateRef {
    layout: i64,
    lineage: i64,
    version: i64,
}

struct Refs<'a> {
    layouts: &'a [i64],
    lineages: &'a [i64],
    versions: &'a [i64],
    rows: Option<&'a [i64]>,
}

impl<'a> Refs<'a> {
    fn read(columns: &'a RefColumns<'_>) -> PyResult<Self> {
        let result = Self {
            layouts: column(&columns.0)?,
            lineages: column(&columns.1)?,
            versions: column(&columns.2)?,
            rows: columns.3.as_ref().map(column).transpose()?,
        };
        let n = result.layouts.len();
        if result.lineages.len() != n
            || result.versions.len() != n
            || result.rows.is_some_and(|rows| rows.len() != n)
        {
            return Err(PyValueError::new_err(
                "state reference columns must have equal lengths",
            ));
        }
        Ok(result)
    }

    fn get(&self, index: usize) -> StateRef {
        StateRef {
            layout: self.layouts[index],
            lineage: self.lineages[index],
            version: self.versions[index],
        }
    }
}

#[derive(Default)]
struct Row {
    lineage: i64,
    version: i64,
    slots: Vec<i64>,
    generations: Vec<i64>,
    readiness: i64,
    status: u8,
    owners: usize,
    writing: bool,
    poisoned: bool,
}

struct Table {
    layout: i64,
    max_lineages: usize,
    mutable: bool,
    // The fields a pin holds: older versions keep only what their readers read.
    pinned: Vec<bool>,
    // Fields planned for single-page destructive in-place overwrite (no CoW headroom).
    destructive: Vec<bool>,
    rows: Vec<Row>,
    row_of: HashMap<i64, usize>,
}

impl Table {
    fn ref_at(&self, row: usize) -> StateRef {
        StateRef {
            layout: self.layout,
            lineage: self.rows[row].lineage,
            version: self.rows[row].version,
        }
    }

    fn check_capacity(&self, pool: &Pool, count: usize, fork: bool) -> PyResult<()> {
        let admitted = self
            .rows
            .iter()
            .filter(|r| matches!(r.status, 1 | 2))
            .count();
        if admitted + count > self.max_lineages {
            return Err(PyRuntimeError::new_err(
                "PageBundle admission capacity is exhausted",
            ));
        }
        // A retired pin may still occupy a row even when several lineages share its slots.
        if self.rows.len() - self.row_of.len() < count {
            return Err(PageCapacity::new_err(
                "page table capacity is held by live owners",
            ));
        }
        if fork && self.destructive.contains(&true) {
            return Err(PyValueError::new_err(
                "cannot fork destructive in-place fields",
            ));
        }
        // A fork shares its initial pages but still needs a private destination per idle writer.
        let initial = if fork { 0 } else { count };
        let headroom = if self.mutable {
            count
                + self
                    .rows
                    .iter()
                    .filter(|r| r.status == 1 || (r.status == 2 && !r.writing))
                    .count()
        } else {
            0
        };
        for field in 0..pool.width {
            let need = initial + if self.destructive[field] { 0 } else { headroom };
            if pool.free_count(field) < need {
                return Err(PageCapacity::new_err(
                    "page capacity is held by live owners; retry admission asynchronously",
                ));
            }
        }
        Ok(())
    }

    fn free_rows(&self, count: usize) -> Vec<usize> {
        self.rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.status == 0)
            .map(|(i, _)| i)
            .take(count)
            .collect()
    }

    fn reclaim(&mut self, rows: &[usize]) {
        for &index in rows {
            let row = &mut self.rows[index];
            if row.owners == 0 && row.status != 0 {
                self.row_of.remove(&row.lineage);
                row.status = 0;
                row.readiness = 0;
                row.poisoned = false;
            }
        }
    }
}

#[derive(Clone, Default)]
struct Pages {
    resource: usize,
    refs: Vec<StateRef>,
    rows: Vec<usize>,
    slots: Vec<i64>,
    generations: Vec<i64>,
    readiness: Vec<i64>,
    mutated: Vec<bool>,
    written: Option<Vec<bool>>,
    // The fields these pages hold; a pin holds only its table's pinned fields.
    held: Vec<bool>,
}

impl Pages {
    fn hold(&self, table: &mut Table, pool: &mut Pool) {
        pool.hold(&self.slots, &self.held);
        for &row in &self.rows {
            table.rows[row].owners += 1;
        }
    }

    fn release(&self, table: &mut Table, pool: &mut Pool, completion: i64, holds: usize) {
        pool.release_holds(&self.slots, &self.held, completion, holds as i64);
        for &row in &self.rows {
            table.rows[row].owners -= holds;
        }
        table.reclaim(&self.rows);
    }

    fn columns(&self, range: Range<usize>) -> Vec<i64> {
        let refs = &self.refs[range.clone()];
        refs.iter()
            .map(|r| r.layout)
            .chain(refs.iter().map(|r| r.lineage))
            .chain(refs.iter().map(|r| r.version))
            .chain(self.rows[range].iter().map(|&r| r as i64))
            .collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReuseKind {
    None,
    Restorable,
    Destructive,
}

#[derive(Clone, Copy)]
struct ReusedSlot {
    resource: usize,
    row: usize,
    field: usize,
    slot: i64,
    destructive: bool,
}

struct Write {
    stream: i64,
    targets: Vec<Pages>,
    sources: Vec<Pages>,
    reused: Vec<ReusedSlot>,
}

struct Pin {
    pages: Vec<Pages>,
    stream: i64,
}

struct Release {
    pages: Vec<Pages>,
    completion: i64,
}

struct Copy {
    resource: usize,
    field: usize,
    source: Vec<i64>,
    target: Vec<i64>,
}

struct Prepared {
    id: i64,
    refs: Vec<i64>,
    copies: Vec<Copy>,
    waits: Vec<i64>,
}

#[derive(Default)]
struct Arena {
    tables: Vec<Table>,
    writes: BTreeMap<i64, Write>,
    pins: BTreeMap<i64, Pin>,
    releases: BTreeMap<i64, Release>,
    next_lineage: i64,
    next_operation: i64,
    next_pin: i64,
    next_release: i64,
    admission_failures: usize,
    reused_slot_count: usize,
}

impl Arena {
    fn new(tables: Vec<Table>) -> Self {
        Self {
            tables,
            next_lineage: 1,
            next_operation: 1,
            next_pin: 1,
            next_release: 1,
            ..Self::default()
        }
    }

    fn held_pages(&self) -> impl Iterator<Item = &Pages> {
        self.pins
            .values()
            .flat_map(|p| &p.pages)
            .chain(self.releases.values().flat_map(|r| &r.pages))
            .chain(self.writes.values().flat_map(|w| &w.sources))
    }

    fn select(&self, refs: &Refs<'_>, latest: bool, allow_poisoned: bool) -> PyResult<Vec<Pages>> {
        let mut rows = vec![Vec::new(); self.tables.len()];
        let mut seen = HashSet::new();
        for i in 0..refs.layouts.len() {
            let state = refs.get(i);
            let (resource, row) = self
                .tables
                .iter()
                .enumerate()
                .find_map(|(r, table)| table.row_of.get(&state.lineage).map(|&row| (r, row)))
                .ok_or_else(|| PyKeyError::new_err(state.lineage))?;
            let table = &self.tables[resource];
            let entry = &table.rows[row];
            if state.layout != table.layout
                || entry.status != 2
                || refs.rows.is_some_and(|h| h[i] != row as i64)
            {
                return Err(PyValueError::new_err(
                    "invalid state reference or arena row",
                ));
            }
            if !allow_poisoned && entry.poisoned {
                return Err(PyRuntimeError::new_err(
                    "state lineage was poisoned by an aborted in-place overwrite; retire or reset it before reading",
                ));
            }
            if latest
                && (entry.version != state.version || entry.writing || !seen.insert(state.lineage))
            {
                return Err(PyValueError::new_err(
                    "expected distinct latest, idle transition sources",
                ));
            }
            rows[resource].push((state, row));
        }
        rows.into_iter()
            .enumerate()
            .filter(|(_, rows)| !rows.is_empty())
            .map(|(resource, rows)| self.select_rows(resource, rows.into_iter()))
            .collect()
    }

    fn select_rows(
        &self,
        resource: usize,
        rows: impl Iterator<Item = (StateRef, usize)>,
    ) -> PyResult<Pages> {
        let table = &self.tables[resource];
        let mut group = Pages {
            resource,
            ..Pages::default()
        };
        for (state, row) in rows {
            let entry = &table.rows[row];
            assert!(entry.status == 2 && entry.lineage == state.lineage);
            group.refs.push(state);
            group.rows.push(row);
            if entry.version == state.version {
                group.slots.extend_from_slice(&entry.slots);
                group.generations.extend_from_slice(&entry.generations);
                group.readiness.push(entry.readiness);
                group.mutated.push(false);
            } else {
                let (held, position) = self
                    .held_pages()
                    .filter(|p| p.resource == group.resource)
                    .find_map(|p| p.refs.iter().position(|r| *r == state).map(|i| (p, i)))
                    .ok_or_else(|| PyKeyError::new_err((state.lineage, state.version)))?;
                let width = entry.slots.len();
                group
                    .slots
                    .extend_from_slice(&held.slots[position * width..(position + 1) * width]);
                group
                    .generations
                    .extend_from_slice(&held.generations[position * width..(position + 1) * width]);
                group
                    .readiness
                    .push(held.readiness.get(position).copied().unwrap_or(0));
                group
                    .mutated
                    .push(held.mutated.get(position).copied().unwrap_or(false));
            }
        }
        group.held = vec![true; table.pinned.len()];
        Ok(group)
    }

    fn events(&self, pools: &[&mut Pool]) -> Vec<i64> {
        let events = self
            .tables
            .iter()
            .flat_map(|t| t.row_of.values().map(|&i| t.rows[i].readiness))
            .chain(self.held_pages().flat_map(|p| p.readiness.iter().copied()))
            .chain(
                self.writes
                    .values()
                    .flat_map(|w| w.targets.iter().flat_map(|p| p.readiness.iter().copied())),
            )
            .chain(self.releases.values().map(|r| r.completion))
            .chain(pools.iter().flat_map(|p| p.events()));
        unique_events(events)
    }

    fn prepare_admission(
        &mut self,
        pools: &mut [&mut Pool],
        resources: &[i64],
    ) -> PyResult<Prepared> {
        if resources
            .iter()
            .any(|&r| r < 0 || r as usize >= self.tables.len())
        {
            return Err(PyValueError::new_err("unknown admission resource"));
        }
        self.check_admission(pools, resources)?;
        let refs: Vec<_> = resources
            .iter()
            .enumerate()
            .map(|(i, &resource)| StateRef {
                layout: self.tables[resource as usize].layout,
                lineage: self.next_lineage + i as i64,
                version: 0,
            })
            .collect();
        self.next_lineage += refs.len() as i64;
        let mut groups = Vec::new();
        let mut waits = Vec::new();
        for resource in resources.iter().copied().fold(Vec::new(), |mut v, r| {
            if !v.contains(&r) {
                v.push(r);
            }
            v
        }) {
            let r = resource as usize;
            let selected: Vec<_> = refs
                .iter()
                .zip(resources)
                .filter(|(_, &v)| v == resource)
                .map(|(&s, _)| s)
                .collect();
            groups.push(admit_pages(
                r,
                &mut self.tables[r],
                pools[r],
                selected,
                &mut waits,
            )?);
        }
        let columns = ref_columns(&refs, &groups);
        Ok(self.prepare(
            Write {
                stream: 0,
                targets: groups,
                sources: Vec::new(),
                reused: Vec::new(),
            },
            columns,
            None,
            waits,
        ))
    }

    fn check_admission(&mut self, pools: &[&mut Pool], resources: &[i64]) -> PyResult<()> {
        for (resource, table) in self.tables.iter().enumerate() {
            let count = resources
                .iter()
                .filter(|&&r| r as usize == resource)
                .count();
            if count > 0 {
                if let Err(error) = table.check_capacity(pools[resource], count, false) {
                    self.admission_failures += 1;
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    fn fork(&mut self, pools: &mut [&mut Pool], refs: &Refs<'_>) -> PyResult<Vec<i64>> {
        let mut groups = self.select(refs, true, false)?;
        for group in &groups {
            self.tables[group.resource].check_capacity(
                pools[group.resource],
                group.rows.len(),
                true,
            )?;
        }

        // Lineage changes without an update, so pllm.version() must start at the source version.
        let children: Vec<_> = (0..refs.lineages.len())
            .map(|i| StateRef {
                lineage: self.next_lineage + i as i64,
                ..refs.get(i)
            })
            .collect();
        let by_source: HashMap<_, _> = refs.lineages.iter().copied().zip(&children).collect();
        self.next_lineage += children.len() as i64;
        for group in &mut groups {
            let table = &mut self.tables[group.resource];
            let rows = table.free_rows(group.rows.len());
            for ((state, &source), &row) in group.refs.iter_mut().zip(&group.rows).zip(&rows) {
                *state = *by_source[&state.lineage];
                let base = &table.rows[source];
                table.rows[row] = Row {
                    lineage: state.lineage,
                    version: state.version,
                    slots: base.slots.clone(),
                    generations: base.generations.clone(),
                    readiness: base.readiness,
                    status: 2,
                    ..Row::default()
                };
                table.row_of.insert(state.lineage, row);
            }
            group.rows = rows;
            // A published child owns every field. Reader pins omit writer_fields and would allow
            // the parent's next in-place update to overwrite the child's optimizer state.
            group.hold(table, pools[group.resource]);
        }
        Ok(ref_columns(&children, &groups))
    }

    fn prepare_transition(
        &mut self,
        pools: &mut [&mut Pool],
        refs: &Refs<'_>,
        fields: Option<(&[i64], &[i64])>,
        copy_fields: Option<&[i64]>,
        in_place_fields: &[i64],
        destructive_in_place_fields: &[i64],
        owner_pin: Option<i64>,
    ) -> PyResult<Prepared> {
        let sources = self.select(refs, true, false)?;
        let mut owner_counts = HashMap::new();
        if let Some(id) = owner_pin {
            let pin = self
                .pins
                .get(&id)
                .ok_or_else(|| PyValueError::new_err("unknown owner pin"))?;
            for group in &pin.pages {
                for (i, &slot) in group.slots.iter().enumerate() {
                    let field = i % group.held.len();
                    if group.held[field] {
                        *owner_counts
                            .entry((group.resource, field, slot))
                            .or_insert(0i64) += 1;
                    }
                }
            }
        }
        // Check write masks, exclusivity and free slots across all resources before changing any
        // table or pool, so an error leaves the whole transition untouched.
        let masks = self.write_masks(&sources, refs, fields)?;
        let mut reusables = Vec::with_capacity(sources.len());
        for (group, mask) in sources.iter().zip(&masks) {
            let pool = &pools[group.resource];
            let table = &self.tables[group.resource];
            let mut reusable = vec![ReuseKind::None; mask.len()];
            for field in 0..pool.width {
                let allow_restorable = in_place_fields.contains(&(field as i64));
                let allow_destructive = destructive_in_place_fields.contains(&(field as i64));
                if allow_restorable && allow_destructive {
                    return Err(PyValueError::new_err(
                        "a field cannot be both restorable and destructive in-place",
                    ));
                }
                let required_destructive = table.destructive[field];
                let mut count = 0usize;
                for i in (field..mask.len()).step_by(pool.width) {
                    if !mask[i] {
                        continue;
                    }
                    let slot = group.slots[i];
                    let own = owner_counts
                        .get(&(group.resource, field, slot))
                        .copied()
                        .unwrap_or(0);
                    // The extra hold belongs to the published table. Duplicate holds in owner_pin or
                    // an additional hold from an exported pin defeat sole ownership.
                    let exclusive = own <= 1 && pool.holder_count(field, slot as usize) == own + 1;
                    if allow_destructive {
                        if exclusive {
                            reusable[i] = ReuseKind::Destructive;
                        } else if required_destructive {
                            return Err(PyRuntimeError::new_err(
                                "cannot overwrite an in-place field while another reader holds its page",
                            ));
                        } else {
                            count += 1;
                        }
                    } else if required_destructive {
                        return Err(PyRuntimeError::new_err(
                            "writing a single-page destructive field requires destructive_in_place_fields opt-in",
                        ));
                    } else if allow_restorable && exclusive {
                        reusable[i] = ReuseKind::Restorable;
                    } else {
                        count += 1;
                    }
                }
                if pool.free_count(field) < count {
                    return Err(PageCapacity::new_err(
                        "page capacity is unavailable without waiting",
                    ));
                }
            }
            reusables.push(reusable);
        }
        let mut targets = Vec::new();
        let mut waits = Vec::new();
        let mut reused = Vec::new();
        for ((group, mask), reusable) in sources.iter().zip(masks).zip(reusables) {
            let resource = group.resource;
            targets.push(transition_pages(
                group,
                mask,
                &reusable,
                &mut reused,
                &mut self.tables[resource],
                pools[resource],
                &mut waits,
            )?);
        }
        let after: Vec<_> = (0..refs.layouts.len())
            .map(|i| StateRef {
                version: refs.versions[i] + 1,
                ..refs.get(i)
            })
            .collect();
        let columns = ref_columns(&after, &targets);
        Ok(self.prepare(
            Write {
                stream: 0,
                targets,
                sources,
                reused,
            },
            columns,
            copy_fields,
            waits,
        ))
    }

    fn write_masks(
        &self,
        groups: &[Pages],
        refs: &Refs<'_>,
        fields: Option<(&[i64], &[i64])>,
    ) -> PyResult<Vec<Vec<bool>>> {
        if let Some((offsets, ids)) = fields {
            if offsets.len() != refs.layouts.len() + 1
                || offsets.first() != Some(&0)
                || offsets.last() != Some(&(ids.len() as i64))
                || offsets.windows(2).any(|w| w[0] > w[1])
            {
                return Err(PyValueError::new_err("invalid write field offsets"));
            }
        }
        let positions: HashMap<_, _> = refs
            .lineages
            .iter()
            .enumerate()
            .map(|(i, &l)| (l, i))
            .collect();
        groups
            .iter()
            .map(|group| {
                let width = group.slots.len() / group.refs.len();
                let mut mask = vec![fields.is_none(); group.slots.len()];
                if let Some((offsets, fields)) = fields {
                    for (row, state) in group.refs.iter().enumerate() {
                        let position = positions[&state.lineage];
                        for &field in
                            &fields[offsets[position] as usize..offsets[position + 1] as usize]
                        {
                            if field < 0 || field as usize >= width {
                                return Err(PyValueError::new_err("invalid write field"));
                            }
                            mask[row * width + field as usize] = true;
                        }
                    }
                }
                Ok(mask)
            })
            .collect()
    }

    fn prepare(
        &mut self,
        write: Write,
        refs: Vec<i64>,
        copy_fields: Option<&[i64]>,
        mut waits: Vec<i64>,
    ) -> Prepared {
        waits.extend(write.sources.iter().flat_map(|p| &p.readiness));
        let copies = copy_descriptors(&write, copy_fields);
        let id = self.next_operation;
        self.next_operation += 1;
        self.reused_slot_count += write.reused.len();
        self.writes.insert(id, write);
        Prepared {
            id,
            refs,
            copies,
            waits: unique_events(waits),
        }
    }

    fn update_reused_slots(&mut self, entries: &[ReusedSlot], mut apply: impl FnMut(&mut Pages, usize)) {
        if entries.is_empty() {
            return;
        }
        let reused: HashSet<_> = entries.iter().map(|r| (r.resource, r.field, r.slot)).collect();
        for group in self
            .pins
            .values_mut()
            .flat_map(|pin| &mut pin.pages)
            .chain(self.releases.values_mut().flat_map(|rel| &mut rel.pages))
        {
            for pos in 0..group.refs.len() {
                let start = pos * group.held.len();
                if group.held.iter().enumerate().any(|(field, &held)| {
                    held && reused.contains(&(group.resource, field, group.slots[start + field]))
                }) {
                    apply(group, pos);
                }
            }
        }
    }

    fn take_write(&mut self, id: i64) -> Write {
        let write = self
            .writes
            .remove(&id)
            .expect("finish each issued write once");
        self.reused_slot_count -= write.reused.len();
        write
    }

    fn publish(&mut self, pools: &mut [&mut Pool], id: i64, completion: i64) {
        let write = self.take_write(id);
        self.update_reused_slots(&write.reused, |group, pos| group.mutated[pos] = true);
        for target in &write.targets {
            let table = &mut self.tables[target.resource];
            target.hold(table, pools[target.resource]);
            let width = pools[target.resource].width;
            for (i, &row) in target.rows.iter().enumerate() {
                let entry = &mut table.rows[row];
                entry.slots = target.slots[i * width..(i + 1) * width].to_vec();
                entry.generations = target.generations[i * width..(i + 1) * width].to_vec();
                entry.version = target.refs[i].version;
                entry.readiness = completion;
                entry.status = 2;
                entry.writing = false;
            }
        }
        self.release_pages(pools, &write.targets, completion);
        // Drop both the transition's source hold and the previous published version.
        for group in &write.sources {
            group.release(
                &mut self.tables[group.resource],
                pools[group.resource],
                completion,
                2,
            );
        }
    }

    fn abort(&mut self, pools: &mut [&mut Pool], id: i64, completion: i64) {
        let write = self.take_write(id);
        // Conservatively poison every row with an issued destructive alias, even on CPU
        // (completion == 0), because kernels may have already overwritten the incoming slot.
        let destructive: Vec<_> = write
            .reused
            .iter()
            .copied()
            .filter(|entry| entry.destructive)
            .collect();
        if !destructive.is_empty() {
            for entry in &destructive {
                self.tables[entry.resource].rows[entry.row].poisoned = true;
            }
            self.update_reused_slots(&destructive, |group, pos| group.mutated[pos] = true);
        }
        if completion != 0 {
            self.update_reused_slots(&write.reused, |group, pos| group.readiness[pos] = completion);
            for entry in &write.reused {
                self.tables[entry.resource].rows[entry.row].readiness = completion;
            }
        }
        for group in write.targets.iter().chain(&write.sources) {
            for &row in &group.rows {
                self.tables[group.resource].rows[row].writing = false;
            }
            group.release(
                &mut self.tables[group.resource],
                pools[group.resource],
                completion,
                1,
            );
        }
    }

    fn check_exact_row(&self, group: &Pages, pos: usize) -> PyResult<()> {
        let table = &self.tables[group.resource];
        let row = &table.rows[group.rows[pos]];
        // Check poisoning before the reused_slot_count == 0 fast path so existing pins cannot
        // read a lineage whose slot was corrupted by an aborted destructive overwrite.
        if row.lineage == group.refs[pos].lineage && row.poisoned {
            return Err(PyRuntimeError::new_err(
                "state lineage was poisoned by an aborted in-place overwrite; retire or reset it before reading",
            ));
        }
        if group.mutated[pos] {
            return Err(PyRuntimeError::new_err(
                "cannot read an earlier version whose slot was reused in place",
            ));
        }
        if self.reused_slot_count == 0 {
            return Ok(());
        }
        // A historical pin can still hold a slot now owned by a different lineage.
        if (row.writing || row.status != 2 || row.version != group.refs[pos].version)
            && self.writes.values().flat_map(|write| &write.reused).any(
                |entry| {
                    entry.resource == group.resource
                        && table.pinned[entry.field]
                        && group.slots[pos * table.pinned.len() + entry.field] == entry.slot
                },
            )
        {
            return Err(PyRuntimeError::new_err(
                "cannot read a version while an in-place write is modifying its slot",
            ));
        }
        Ok(())
    }

    fn pin(
        &mut self,
        pools: &mut [&mut Pool],
        refs: &Refs<'_>,
        stream: i64,
    ) -> PyResult<(i64, Vec<i64>)> {
        let mut groups = self.select(refs, false, false)?;
        for group in &mut groups {
            for pos in 0..group.rows.len() {
                self.check_exact_row(group, pos)?;
            }
            group.held.clone_from(&self.tables[group.resource].pinned);
        }
        let events = unique_events(groups.iter().flat_map(|p| p.readiness.iter().copied()));
        for group in &groups {
            group.hold(&mut self.tables[group.resource], pools[group.resource]);
        }
        let id = self.next_pin;
        self.next_pin += 1;
        self.pins.insert(
            id,
            Pin {
                pages: groups,
                stream,
            },
        );
        Ok((id, events))
    }

    fn release_pin(
        &mut self,
        pools: &mut [&mut Pool],
        pin: i64,
        completion: i64,
        defer: bool,
        stream: i64,
    ) -> i64 {
        assert!(self.valid_access(pin, stream));
        let pages = self
            .pins
            .remove(&pin)
            .expect("release each issued pin once")
            .pages;
        let id = self.next_release;
        self.next_release += 1;
        if defer {
            self.releases.insert(id, Release { pages, completion });
        } else {
            self.release_pages(pools, &pages, completion);
        }
        id
    }

    fn release_pages(&mut self, pools: &mut [&mut Pool], pages: &[Pages], completion: i64) {
        for group in pages {
            group.release(
                &mut self.tables[group.resource],
                pools[group.resource],
                completion,
                1,
            );
        }
    }

    fn valid_access(&self, id: i64, stream: i64) -> bool {
        self.issued_pages(id, stream).is_some()
    }

    fn issued_pages(&self, id: i64, stream: i64) -> Option<&[Pages]> {
        if id < 0 {
            self.writes
                .get(&-id)
                .filter(|w| w.stream == stream)
                .map(|w| w.targets.as_slice())
        } else {
            self.pins
                .get(&id)
                .filter(|p| p.stream == stream)
                .map(|p| p.pages.as_slice())
        }
    }

    fn access(&self, id: i64, stream: i64) -> PyResult<&[Pages]> {
        self.issued_pages(id, stream)
            .ok_or_else(|| PyRuntimeError::new_err("page access is no longer valid"))
    }

    fn slots(
        &self,
        access: &[i64],
        streams: &[i64],
        owners: &[i64],
        refs: &Refs<'_>,
    ) -> PyResult<(usize, Vec<i64>)> {
        if access.len() != 1 {
            if owners.len() != refs.layouts.len()
                || owners.iter().any(|&i| i < 0 || i as usize >= access.len())
            {
                return Err(PyValueError::new_err("invalid slot owner selection"));
            }
            for (&id, &stream) in access.iter().zip(streams) {
                self.access(id, stream)?;
            }
        }
        if access.len() == 1 {
            for group in self.access(access[0], streams[0])? {
                if group.refs.len() == refs.layouts.len()
                    && group
                        .refs
                        .iter()
                        .enumerate()
                        .all(|(i, r)| *r == refs.get(i))
                {
                    if access[0] > 0 {
                        for pos in 0..group.rows.len() {
                            self.check_exact_row(group, pos)?;
                        }
                    }
                    return Ok((group.resource, group.slots.clone()));
                }
            }
        }
        let mut resource = None;
        let mut slots = Vec::new();
        for i in 0..refs.layouts.len() {
            let owner = if access.len() == 1 {
                0
            } else {
                owners[i] as usize
            };
            let state = refs.get(i);
            let (group, row) = self
                .access(access[owner], streams[owner])?
                .iter()
                .find_map(|p| p.refs.iter().position(|r| *r == state).map(|i| (p, i)))
                .ok_or_else(|| PyKeyError::new_err((state.layout, state.lineage, state.version)))?;
            if resource.is_some_and(|r| r != group.resource) {
                return Err(PyValueError::new_err(
                    "slot selection spans multiple resources",
                ));
            }
            if access[owner] > 0 {
                self.check_exact_row(group, row)?;
            }
            resource = Some(group.resource);
            let width = group.slots.len() / group.refs.len();
            slots.extend_from_slice(&group.slots[row * width..(row + 1) * width]);
        }
        Ok((resource.unwrap_or(0), slots))
    }
}

fn collect_pools(pools: &mut [&mut Pool], completed: &[i64]) {
    for pool in pools {
        pool.collect(completed);
    }
}

fn unique_events(events: impl IntoIterator<Item = i64>) -> Vec<i64> {
    let mut seen = HashSet::new();
    events
        .into_iter()
        .filter(|&e| e != 0 && seen.insert(e))
        .collect()
}

fn admit_pages(
    resource: usize,
    table: &mut Table,
    pool: &mut Pool,
    refs: Vec<StateRef>,
    waits: &mut Vec<i64>,
) -> PyResult<Pages> {
    let rows = table.free_rows(refs.len());
    assert_eq!(rows.len(), refs.len());
    for (&row, state) in rows.iter().zip(&refs) {
        table.rows[row].lineage = state.lineage;
        table.rows[row].status = 1;
        table.rows[row].owners = 1;
        table.row_of.insert(state.lineage, row);
    }
    let mut group = Pages {
        resource,
        slots: vec![0; refs.len() * pool.width],
        generations: vec![0; refs.len() * pool.width],
        mutated: vec![false; refs.len()],
        written: Some(vec![true; refs.len() * pool.width]),
        held: vec![true; pool.width],
        refs,
        rows,
        readiness: Vec::new(),
    };
    for field in 0..pool.width {
        let (slots, generations, events) = pool.allocate(field, group.rows.len())?;
        waits.extend(events);
        for i in 0..group.rows.len() {
            group.slots[i * pool.width + field] = slots[i];
            group.generations[i * pool.width + field] = generations[i];
        }
    }
    Ok(group)
}

fn transition_pages(
    source: &Pages,
    mask: Vec<bool>,
    reusable: &[ReuseKind],
    reuse_entries: &mut Vec<ReusedSlot>,
    table: &mut Table,
    pool: &mut Pool,
    waits: &mut Vec<i64>,
) -> PyResult<Pages> {
    let mut target = source.clone();
    target.readiness.clear();
    for state in &mut target.refs {
        state.version += 1;
    }
    for field in 0..pool.width {
        let mut indices = Vec::new();
        let mut shared = Vec::new();
        let mut reused_slots = Vec::new();
        for (row, &arena_row) in source.rows.iter().enumerate() {
            let i = row * pool.width + field;
            let slot = source.slots[i];
            if mask[i] && reusable[i] == ReuseKind::None {
                indices.push(i);
            } else {
                shared.push(slot);
                if reusable[i] != ReuseKind::None {
                    reuse_entries.push(ReusedSlot {
                        resource: source.resource,
                        row: arena_row,
                        field,
                        slot,
                        destructive: reusable[i] == ReuseKind::Destructive,
                    });
                    reused_slots.push(slot);
                }
            }
        }
        waits.extend(pool.slot_events(field, &reused_slots));
        pool.share(field, &shared);
        let (slots, generations, events) = pool.allocate(field, indices.len())?;
        waits.extend(events);
        for ((&index, &slot), &generation) in indices.iter().zip(&slots).zip(&generations) {
            target.slots[index] = slot;
            target.generations[index] = generation;
        }
    }
    target.written = Some(mask);
    source.hold(table, pool);
    for &row in &source.rows {
        table.rows[row].owners += 1;
        table.rows[row].writing = true;
    }
    Ok(target)
}

fn ref_columns(refs: &[StateRef], groups: &[Pages]) -> Vec<i64> {
    let rows: HashMap<_, _> = groups
        .iter()
        .flat_map(|p| p.refs.iter().zip(&p.rows).map(|(r, &row)| (r.lineage, row)))
        .collect();
    refs.iter()
        .map(|r| r.layout)
        .chain(refs.iter().map(|r| r.lineage))
        .chain(refs.iter().map(|r| r.version))
        .chain(refs.iter().map(|r| rows[&r.lineage] as i64))
        .collect()
}

fn copy_descriptors(write: &Write, copy_fields: Option<&[i64]>) -> Vec<Copy> {
    let mut copies = Vec::new();
    for (index, target) in write.targets.iter().enumerate() {
        let width = target.slots.len() / target.rows.len();
        let written = target.written.as_ref().unwrap();
        for field in 0..width {
            if !write.sources.is_empty()
                && copy_fields.is_some_and(|v| !v.contains(&(field as i64)))
            {
                continue;
            }
            let selected: Vec<_> = (0..target.rows.len())
                .map(|r| r * width + field)
                .filter(|&i| written[i])
                .collect();
            if selected.is_empty() {
                continue;
            }
            copies.push(Copy {
                resource: target.resource,
                field,
                source: write.sources.get(index).map_or_else(Vec::new, |source| {
                    selected.iter().map(|&i| source.slots[i]).collect()
                }),
                target: selected.iter().map(|&i| target.slots[i]).collect(),
            });
        }
    }
    copies
}

/// Thread-confined numeric arena; pool objects share ownership, never a second ledger.
#[pyclass(unsendable)]
pub struct PageLedger {
    arena: Arena,
    pools: Vec<Py<SlotLedger>>,
}

type CopyOutput<'py> = (usize, usize, Array<'py>, Array<'py>);
type PreparedOutput<'py> = (
    i64,
    Matrix<'py>,
    Vec<CopyOutput<'py>>,
    Array<'py>,
    Array<'py>,
);
type Snapshot<'py> = (
    usize,
    Matrix<'py>,
    Matrix<'py>,
    Matrix<'py>,
    Array<'py>,
    Option<Mask<'py>>,
);

fn matrix<'py>(py: Python<'py>, values: Vec<i64>, rows: usize, columns: usize) -> Matrix<'py> {
    numpy::ndarray::Array2::from_shape_vec((rows, columns), values)
        .unwrap()
        .into_pyarray(py)
}

fn snapshot<'py>(py: Python<'py>, pages: &Pages, rows: Range<usize>) -> Snapshot<'py> {
    let width = pages.held.len();
    let count = rows.len();
    let fields = rows.start * width..rows.end * width;
    (
        pages.resource,
        matrix(py, pages.columns(rows.clone()), 4, count),
        matrix(py, pages.slots[fields.clone()].to_vec(), count, width),
        matrix(py, pages.generations[fields.clone()].to_vec(), count, width),
        pages
            .readiness
            .get(rows)
            .unwrap_or_default()
            .to_vec()
            .into_pyarray(py),
        pages.written.as_ref().map(|mask| {
            numpy::ndarray::Array2::from_shape_vec((count, width), mask[fields].to_vec())
                .unwrap()
                .into_pyarray(py)
        }),
    )
}

impl PageLedger {
    fn with_pools<T>(
        &mut self,
        py: Python<'_>,
        action: impl FnOnce(&mut Arena, &mut [&mut Pool]) -> T,
    ) -> T {
        let mut guards: Vec<_> = self.pools.iter().map(|p| p.borrow_mut(py)).collect();
        let mut pools: Vec<_> = guards.iter_mut().map(|p| &mut p.pool).collect();
        let arena = &mut self.arena;
        // Short commits retain the GIL to avoid Python-thread scheduling between submissions.
        action(arena, &mut pools)
    }

    fn prepared<'py>(
        &mut self,
        py: Python<'py>,
        prepared: Prepared,
        stream: i64,
    ) -> PreparedOutput<'py> {
        self.arena.writes.get_mut(&prepared.id).unwrap().stream = stream;
        let count = prepared.refs.len() / 4;
        let events = self.with_pools(py, |arena, pools| arena.events(pools));
        (
            prepared.id,
            matrix(py, prepared.refs, 4, count),
            prepared
                .copies
                .into_iter()
                .map(|c| {
                    (
                        c.resource,
                        c.field,
                        c.source.into_pyarray(py),
                        c.target.into_pyarray(py),
                    )
                })
                .collect(),
            prepared.waits.into_pyarray(py),
            events.into_pyarray(py),
        )
    }
}

#[pymethods]
impl PageLedger {
    fn reuse_sources(&self, operation: i64) -> Vec<(usize, usize, i64, i64)> {
        let write = &self.arena.writes[&operation];
        // ReuseGuard tracks restorable prefix-append slots only; destructive overwrites poison on abort.
        if !write.reused.iter().any(|entry| !entry.destructive) {
            return Vec::new();
        }
        let destructive: HashSet<_> = write
            .reused
            .iter()
            .filter(|entry| entry.destructive)
            .map(|entry| (entry.resource, entry.field, entry.slot))
            .collect();
        let mut sources = Vec::new();
        for (src, dst) in write.sources.iter().zip(&write.targets) {
            for (i, &written) in dst.written.as_ref().unwrap().iter().enumerate() {
                let field = i % src.held.len();
                if written && !destructive.contains(&(src.resource, field, dst.slots[i])) {
                    sources.push((src.resource, field, dst.slots[i], src.slots[i]));
                }
            }
        }
        sources
    }

    #[new]
    #[pyo3(signature = (pools, specs, pinned, destructive=None))]
    fn new(
        py: Python<'_>,
        pools: Vec<Py<SlotLedger>>,
        specs: PyReadonlyArray2<'_, i64>,
        pinned: Vec<Vec<bool>>,
        destructive: Option<Vec<Vec<bool>>>,
    ) -> PyResult<Self> {
        let specs = column(&specs)?;
        assert_eq!(specs.len(), pools.len() * 3);
        assert_eq!(pinned.len(), pools.len());
        let destructive = destructive.unwrap_or_else(|| {
            pinned.iter().map(|fields| vec![false; fields.len()]).collect()
        });
        assert_eq!(destructive.len(), pools.len());
        let tables = pools
            .iter()
            .zip(pinned.into_iter().zip(destructive))
            .enumerate()
            .map(|(i, (p, (pinned, destructive)))| {
                let pool = &p.borrow(py).pool;
                assert_eq!(pinned.len(), pool.width);
                assert_eq!(destructive.len(), pool.width);
                Table {
                    layout: specs[i * 3],
                    max_lineages: specs[i * 3 + 1] as usize,
                    mutable: specs[i * 3 + 2] != 0,
                    pinned,
                    destructive,
                    // Retired lineages keep their row while a pin holds them; the largest field bounds both.
                    rows: (0..pool.capacities.iter().copied().max().unwrap_or(0))
                        .map(|_| Row::default())
                        .collect(),
                    row_of: HashMap::new(),
                }
            })
            .collect();
        Ok(Self {
            pools,
            arena: Arena::new(tables),
        })
    }

    fn fork<'py>(&mut self, py: Python<'py>, refs: RefColumns<'py>) -> PyResult<Matrix<'py>> {
        let refs = Refs::read(&refs)?;
        let columns = self.with_pools(py, |arena, pools| arena.fork(pools, &refs))?;
        Ok(matrix(py, columns, 4, refs.lineages.len()))
    }

    #[pyo3(signature = (resources, completed, stream=0))]
    fn prepare_admission<'py>(
        &mut self,
        py: Python<'py>,
        resources: PyReadonlyArray1<'py, i64>,
        completed: PyReadonlyArray1<'py, i64>,
        stream: i64,
    ) -> PyResult<PreparedOutput<'py>> {
        let (resources, completed) = (column(&resources)?, column(&completed)?);
        let prepared = self.with_pools(py, |arena, pools| {
            py.allow_threads(|| {
                collect_pools(pools, completed);
                arena.prepare_admission(pools, resources)
            })
        })?;
        Ok(self.prepared(py, prepared, stream))
    }

    #[pyo3(signature = (refs, fields, copy_fields, completed, in_place_fields=None, owner_pin=None, stream=0, destructive_in_place_fields=None))]
    fn prepare_transition<'py>(
        &mut self,
        py: Python<'py>,
        refs: RefColumns<'py>,
        fields: Option<(PyReadonlyArray1<'py, i64>, PyReadonlyArray1<'py, i64>)>,
        copy_fields: Option<PyReadonlyArray1<'py, i64>>,
        completed: PyReadonlyArray1<'py, i64>,
        in_place_fields: Option<PyReadonlyArray1<'py, i64>>,
        owner_pin: Option<i64>,
        stream: i64,
        destructive_in_place_fields: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<PreparedOutput<'py>> {
        let in_place_fields = in_place_fields
            .as_ref()
            .map(column)
            .transpose()?
            .unwrap_or(&[]);
        let destructive_in_place_fields = destructive_in_place_fields
            .as_ref()
            .map(column)
            .transpose()?
            .unwrap_or(&[]);
        let refs = Refs::read(&refs)?;
        let fields = fields
            .as_ref()
            .map(|(o, f)| Ok::<_, PyErr>((column(o)?, column(f)?)))
            .transpose()?;
        let copy_fields = copy_fields.as_ref().map(column).transpose()?;
        let completed = column(&completed)?;
        let prepared = self.with_pools(py, |arena, pools| {
            py.allow_threads(|| {
                collect_pools(pools, completed);
                arena.prepare_transition(
                    pools,
                    &refs,
                    fields,
                    copy_fields,
                    in_place_fields,
                    destructive_in_place_fields,
                    owner_pin,
                )
            })
        })?;
        Ok(self.prepared(py, prepared, stream))
    }

    fn publish<'py>(
        &mut self,
        py: Python<'py>,
        id: i64,
        completion: i64,
        completed: PyReadonlyArray1<'py, i64>,
        abort: bool,
    ) -> PyResult<Array<'py>> {
        let completed = column(&completed)?;
        let events = self.with_pools(py, |arena, pools| {
            collect_pools(pools, completed);
            if abort {
                arena.abort(pools, id, completion);
            } else {
                arena.publish(pools, id, completion);
            }
            arena.events(pools)
        });
        Ok(events.into_pyarray(py))
    }

    fn pin_exact<'py>(
        &mut self,
        py: Python<'py>,
        refs: RefColumns<'py>,
        stream: i64,
    ) -> PyResult<(i64, Array<'py>)> {
        let refs = Refs::read(&refs)?;
        let (id, waits) = self.with_pools(py, |arena, pools| {
            py.allow_threads(|| arena.pin(pools, &refs, stream))
        })?;
        Ok((id, waits.into_pyarray(py)))
    }

    fn release_pin<'py>(
        &mut self,
        py: Python<'py>,
        id: i64,
        completion: i64,
        defer: bool,
        stream: i64,
        completed: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(i64, Array<'py>)> {
        let completed = column(&completed)?;
        let (id, events) = self.with_pools(py, |arena, pools| {
            collect_pools(pools, completed);
            let id = arena.release_pin(pools, id, completion, defer, stream);
            (id, arena.events(pools))
        });
        Ok((id, events.into_pyarray(py)))
    }

    fn complete_release<'py>(
        &mut self,
        py: Python<'py>,
        id: i64,
        completed: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Array<'py>> {
        let completed = column(&completed)?;
        let events = self.with_pools(py, |arena, pools| {
            collect_pools(pools, completed);
            let release = arena
                .releases
                .remove(&id)
                .expect("complete each remote release once");
            arena.release_pages(pools, &release.pages, release.completion);
            arena.events(pools)
        });
        Ok(events.into_pyarray(py))
    }

    #[pyo3(signature = (refs, successors=None))]
    fn retire<'py>(
        &mut self,
        py: Python<'py>,
        refs: RefColumns<'py>,
        successors: Option<RefColumns<'py>>,
    ) -> PyResult<Array<'py>> {
        let refs = Refs::read(&refs)?;
        let events = self.with_pools(py, |arena, pools| {
            // Promotion may only drop the base when every replacement is committed and idle.
            if let Some(columns) = &successors {
                arena.select(&Refs::read(columns)?, true, false)?;
            }
            let pages = arena.select(&refs, true, successors.is_none())?;
            for group in &pages {
                let table = &mut arena.tables[group.resource];
                assert!(group.rows.iter().all(|&r| !table.rows[r].writing));
                for &row in &group.rows {
                    table.rows[row].status = 3;
                }
                group.release(table, pools[group.resource], 0, 1);
            }
            Ok::<_, PyErr>(arena.events(pools))
        })?;
        Ok(events.into_pyarray(py))
    }

    fn is_poisoned(&self, lineage: i64) -> bool {
        self.arena
            .tables
            .iter()
            .find_map(|table| table.row_of.get(&lineage).map(|&row| table.rows[row].poisoned))
            .unwrap_or(false)
    }

    fn poisoned_lineages(&self) -> Vec<i64> {
        self.arena
            .tables
            .iter()
            .flat_map(|table| {
                table
                    .rows
                    .iter()
                    .filter(|row| row.status == 2 && row.poisoned)
                    .map(|row| row.lineage)
            })
            .collect()
    }

    fn latest_batch<'py>(
        &self,
        py: Python<'py>,
        resource: usize,
        columns: PyReadonlyArray2<'py, i64>,
    ) -> PyResult<Array<'py>> {
        let columns = column(&columns)?;
        let count = columns.len() / 3;
        let table = &self.arena.tables[resource];
        Ok(py
            .allow_threads(|| {
                (0..count)
                    .map(|i| {
                        let row = &table.rows[columns[2 * count + i] as usize];
                        assert!(row.status == 2 && row.lineage == columns[count + i]);
                        row.version
                    })
                    .collect::<Vec<_>>()
            })
            .into_pyarray(py))
    }

    fn resolve_lineages<'py>(
        &self,
        py: Python<'py>,
        resource: usize,
        lineages: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Matrix<'py>> {
        let lineages = column(&lineages)?;
        let table = &self.arena.tables[resource];
        let rows: Vec<_> = lineages.iter().map(|l| table.row_of[l]).collect();
        assert!(rows.iter().all(|&r| table.rows[r].status == 2));
        let values = std::iter::repeat_n(table.layout, rows.len())
            .chain(lineages.iter().copied())
            .chain(rows.iter().map(|&r| table.rows[r].version))
            .chain(rows.iter().map(|&r| r as i64))
            .collect();
        Ok(matrix(py, values, 4, rows.len()))
    }

    fn latest(&self, lineage: i64) -> PyResult<(i64, i64, i64)> {
        for table in &self.arena.tables {
            if let Some(&row) = table.row_of.get(&lineage) {
                if table.rows[row].status == 2 {
                    let state = table.ref_at(row);
                    return Ok((state.layout, state.lineage, state.version));
                }
            }
        }
        Err(PyKeyError::new_err(lineage))
    }

    fn resource(&self, lineage: i64) -> PyResult<usize> {
        self.arena
            .tables
            .iter()
            .position(|t| t.row_of.contains_key(&lineage))
            .ok_or_else(|| PyKeyError::new_err(lineage))
    }

    fn valid_access(&self, access: i64, stream: i64) -> bool {
        self.arena.valid_access(access, stream)
    }

    fn move_pin(&mut self, id: i64, before_stream: i64, after_stream: i64) {
        assert!(self.arena.valid_access(id, before_stream));
        self.arena.pins.get_mut(&id).unwrap().stream = after_stream;
    }

    fn access_resource(&self, access: i64, stream: i64) -> PyResult<usize> {
        let pages = self.arena.access(access, stream)?;
        assert_eq!(pages.len(), 1);
        Ok(pages[0].resource)
    }

    fn slots<'py>(
        &self,
        py: Python<'py>,
        access: PyReadonlyArray2<'py, i64>,
        owners: PyReadonlyArray1<'py, i64>,
        refs: RefColumns<'py>,
    ) -> PyResult<(usize, Matrix<'py>)> {
        if access.shape()[0] != 2 {
            return Err(PyValueError::new_err("expected access IDs and streams"));
        }
        let (access, owners, refs) = (column(&access)?, column(&owners)?, Refs::read(&refs)?);
        let (access, streams) = access.split_at(access.len() / 2);
        let count = refs.layouts.len();
        let arena = &self.arena;
        let (resource, slots) = py.allow_threads(|| arena.slots(access, streams, owners, &refs))?;
        let width = self
            .pools
            .get(resource)
            .map_or(0, |p| p.borrow(py).pool.width);
        Ok((resource, matrix(py, slots, count, width)))
    }

    #[pyo3(signature = (access, stream, refs=None))]
    fn access_pages<'py>(
        &self,
        py: Python<'py>,
        access: i64,
        stream: i64,
        refs: Option<RefColumns<'py>>,
    ) -> PyResult<Vec<Snapshot<'py>>> {
        let pages = self.arena.access(access, stream)?;
        let selected = refs.as_ref().map(Refs::read).transpose()?;
        let mut result = Vec::new();
        for group in pages {
            if access > 0 {
                if let Some(refs) = &selected {
                    let positions = (0..refs.layouts.len())
                        .filter_map(|i| group.refs.iter().position(|r| *r == refs.get(i)));
                    for pos in positions {
                        self.arena.check_exact_row(group, pos)?;
                        result.push(snapshot(py, group, pos..pos + 1));
                    }
                    continue;
                }
                for pos in 0..group.rows.len() {
                    self.arena.check_exact_row(group, pos)?;
                }
            }
            result.push(snapshot(py, group, 0..group.rows.len()));
        }
        Ok(result)
    }

    fn inspect<'py>(&self, py: Python<'py>, category: &str) -> Vec<Snapshot<'py>> {
        let pages: Vec<_> = match category {
            "held" => self.arena.held_pages().cloned().collect(),
            "private" => self
                .arena
                .writes
                .values()
                .flat_map(|w| &w.targets)
                .cloned()
                .collect(),
            "live" => self
                .arena
                .tables
                .iter()
                .enumerate()
                .filter_map(|(resource, t)| {
                    let rows = t
                        .rows
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| r.status == 2)
                        .map(|(row, _)| (t.ref_at(row), row));
                    let pages = self.arena.select_rows(resource, rows).expect("live rows");
                    (!pages.rows.is_empty()).then_some(pages)
                })
                .collect(),
            _ => unreachable!(),
        };
        pages
            .iter()
            .map(|p| snapshot(py, p, 0..p.rows.len()))
            .collect()
    }

    #[getter]
    fn active_states(&self) -> usize {
        self.arena
            .tables
            .iter()
            .flat_map(|t| &t.rows)
            .filter(|r| r.status >= 2)
            .count()
    }

    #[getter]
    fn admission_failures(&self) -> usize {
        self.arena.admission_failures
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PageLedger>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(pinned: bool, capacity: usize) -> (Arena, Pool) {
        let mut arena = Arena::new(vec![Table {
            layout: 0,
            max_lineages: 2,
            mutable: false,
            pinned: vec![pinned],
            destructive: vec![false],
            rows: (0..capacity).map(|_| Row::default()).collect(),
            row_of: HashMap::new(),
        }]);
        let mut pool = Pool::new(vec![capacity]);
        let admission = arena.prepare_admission(&mut [&mut pool], &[0]).unwrap();
        arena.publish(&mut [&mut pool], admission.id, 0);
        (arena, pool)
    }

    fn refs(version: &[i64]) -> Refs<'_> {
        Refs {
            layouts: &[0],
            lineages: &[1],
            versions: version,
            rows: None,
        }
    }

    #[test]
    fn fork_keeps_writer_slots_versions_and_waits_until_child_cow() {
        let (mut arena, mut pool) = fixture(false, 4);
        arena.tables[0].mutable = true;
        let update = arena
            .prepare_transition(&mut [&mut pool], &refs(&[0]), None, None, &[], &[], None)
            .unwrap();
        arena.publish(&mut [&mut pool], update.id, 71);
        let free = pool.free_count(0);
        let child = arena.fork(&mut [&mut pool], &refs(&[1])).unwrap();
        assert_eq!(child, [0, 2, 1, 1]);
        let rows = &arena.tables[0].rows;
        let slot = rows[0].slots[0] as usize;
        assert_eq!(rows[1].slots, rows[0].slots);
        assert_eq!(rows[1].generations, rows[0].generations);
        assert_eq!(rows[1].readiness, 71);
        assert_eq!(pool.holder_count(0, slot), 2);
        assert_eq!(pool.free_count(0), free);

        let child = Refs {
            lineages: &[2],
            ..refs(&[1])
        };
        let write = arena
            .prepare_transition(&mut [&mut pool], &child, None, None, &[0], &[], None)
            .unwrap();
        assert!(arena.writes[&write.id].reused.is_empty());
        arena.publish(&mut [&mut pool], write.id, 72);
        let rows = &arena.tables[0].rows;
        assert_eq!(rows[0].slots[0] as usize, slot);
        assert_ne!(rows[1].slots, rows[0].slots);
        assert_eq!((rows[0].version, rows[1].version), (1, 2));
        assert!(pool.is_sole_owner(0, slot));
    }

    #[test]
    fn fork_checks_all_resources_before_installing_any_holds() {
        let table = |capacity| Table {
            layout: 0,
            max_lineages: 2,
            mutable: true,
            pinned: vec![true],
            destructive: vec![false],
            rows: (0..capacity).map(|_| Row::default()).collect(),
            row_of: HashMap::new(),
        };
        let mut arena = Arena::new(vec![table(4), table(3)]);
        let mut pools = [&mut Pool::new(vec![4]), &mut Pool::new(vec![3])];
        let admission = arena.prepare_admission(&mut pools, &[0, 1]).unwrap();
        arena.publish(&mut pools, admission.id, 0);
        let sources = Refs {
            layouts: &[0, 0],
            lineages: &[2, 1],
            versions: &[0, 0],
            rows: None,
        };
        let (held, _, _) = pools[1].allocate(0, 1).unwrap();
        assert!(arena.fork(&mut pools, &sources).is_err());
        pools[1].release_holds(&held, &[true], 0, 1);
        arena.tables[1].max_lineages = 1;
        assert!(arena.fork(&mut pools, &sources).is_err());
        arena.tables[1].max_lineages = 2;
        for (table, pool) in arena.tables.iter().zip(&pools) {
            assert_eq!(table.row_of.len(), 1);
            assert!(pool.is_sole_owner(0, 0));
        }
        assert_eq!(
            arena.fork(&mut pools, &sources).unwrap(),
            [0, 0, 3, 4, 0, 0, 1, 1]
        );
        assert_eq!(arena.tables[1].row_of[&3], 1);
        assert_eq!(arena.tables[0].row_of[&4], 1);
    }

    #[test]
    fn fork_rejects_invalid_sources_without_consuming_ids() {
        let (mut arena, mut pool) = fixture(true, 4);
        let mut pools = [&mut pool];
        let duplicate = Refs {
            layouts: &[0, 0],
            lineages: &[1, 1],
            versions: &[0, 0],
            rows: None,
        };
        assert!(arena.fork(&mut pools, &duplicate).is_err());
        let write = arena
            .prepare_transition(&mut pools, &refs(&[0]), None, None, &[], &[], None)
            .unwrap();
        assert!(arena.fork(&mut pools, &refs(&[0])).is_err());
        arena.publish(&mut pools, write.id, 0);
        assert!(arena.fork(&mut pools, &refs(&[0])).is_err());
        arena.tables[0].rows[0].poisoned = true;
        assert!(arena.fork(&mut pools, &refs(&[1])).is_err());
        assert_eq!(arena.next_lineage, 2);
        assert_eq!(arena.tables[0].row_of.len(), 1);
    }

    #[test]
    fn sole_owner_reuse_balances_publish_abort_and_waits_without_free_capacity() {
        let (mut arena, mut pool) = fixture(true, 1);
        let slot = arena.tables[0].rows[0].slots[0];
        let generation = arena.tables[0].rows[0].generations[0];
        for (version, abort, completion) in [(0, false, 11), (1, true, 12), (1, false, 13)] {
            let prepared = arena
                .prepare_transition(
                    &mut [&mut pool],
                    &refs(&[version]),
                    None,
                    None,
                    &[0],
                    &[],
                    None,
                )
                .unwrap();
            assert_eq!(prepared.copies.len(), 1);
            assert_eq!(prepared.copies[0].source, vec![slot]);
            assert_eq!(prepared.copies[0].target, vec![slot]);
            assert_eq!(
                arena.writes[&prepared.id].targets[0].generations,
                vec![generation]
            );
            if completion > 11 {
                assert!(prepared.waits.contains(&(completion - 1)));
            }
            assert!(!pool.is_sole_owner(0, slot as usize));
            if abort {
                arena.abort(&mut [&mut pool], prepared.id, completion);
                let (reader, waits) = arena.pin(&mut [&mut pool], &refs(&[version]), 99).unwrap();
                assert!(waits.contains(&completion));
                arena.release_pin(&mut [&mut pool], reader, 0, false, 99);
            } else {
                arena.publish(&mut [&mut pool], prepared.id, completion);
            }
            assert!(pool.is_sole_owner(0, slot as usize));
            assert_eq!(pool.free_count(0), 0);
            assert_eq!(arena.tables[0].rows[0].owners, 1);
            assert_eq!(arena.tables[0].rows[0].generations, vec![generation]);
        }
    }

    #[test]
    fn exact_reader_pin_forks_but_writer_only_pin_allows_reuse() {
        for pinned in [true, false] {
            let (mut arena, mut pool) = fixture(pinned, 3);
            let slot = arena.tables[0].rows[0].slots[0];
            let (pin, _) = arena.pin(&mut [&mut pool], &refs(&[0]), 0).unwrap();
            let prepared = arena
                .prepare_transition(&mut [&mut pool], &refs(&[0]), None, None, &[0], &[], None)
                .unwrap();
            assert_eq!(
                prepared.copies[0].source == prepared.copies[0].target,
                !pinned
            );
            arena.publish(&mut [&mut pool], prepared.id, 0);
            arena.release_pin(&mut [&mut pool], pin, 0, false, 0);
            let current = arena.tables[0].rows[0].slots[0];
            assert_eq!(current == slot, !pinned);
            assert!(pool.is_sole_owner(0, current as usize));
            assert_eq!(pool.free_count(0), 2);
        }
    }

    #[test]
    fn owner_pin_allows_reuse_unless_external_pin_also_holds() {
        let (mut arena, mut pool) = fixture(true, 3);
        let slot = arena.tables[0].rows[0].slots[0];
        let generation = arena.tables[0].rows[0].generations[0];
        let (owner_pin, _) = arena.pin(&mut [&mut pool], &refs(&[0]), 0).unwrap();
        let prepared = arena
            .prepare_transition(
                &mut [&mut pool],
                &refs(&[0]),
                None,
                None,
                &[0],
                &[],
                Some(owner_pin),
            )
            .unwrap();
        assert_eq!(prepared.copies[0].source, vec![slot]);
        assert_eq!(prepared.copies[0].target, vec![slot]);
        assert!(arena.pin(&mut [&mut pool], &refs(&[0]), 0).is_err());
        arena.publish(&mut [&mut pool], prepared.id, 0);
        // Even after publication, the overwritten v0 held by owner_pin cannot be re-pinned.
        assert!(arena.pin(&mut [&mut pool], &refs(&[0]), 0).is_err());
        arena.release_pin(&mut [&mut pool], owner_pin, 0, false, 0);
        assert!(pool.is_sole_owner(0, slot as usize));
        assert_eq!(arena.tables[0].rows[0].generations, vec![generation]);

        let (owner_pin_2, _) = arena.pin(&mut [&mut pool], &refs(&[1]), 0).unwrap();
        let (external_pin, _) = arena.pin(&mut [&mut pool], &refs(&[1]), 0).unwrap();
        let forked = arena
            .prepare_transition(
                &mut [&mut pool],
                &refs(&[1]),
                None,
                None,
                &[0],
                &[],
                Some(owner_pin_2),
            )
            .unwrap();
        assert_ne!(forked.copies[0].source, forked.copies[0].target);
        arena.publish(&mut [&mut pool], forked.id, 0);
        arena.release_pin(&mut [&mut pool], owner_pin_2, 0, false, 0);
        arena.release_pin(&mut [&mut pool], external_pin, 0, false, 0);
        assert_eq!(pool.free_count(0), 2);
    }

    #[test]
    fn owner_pin_exact_slots_revoked_during_reuse_and_after_publication() {
        let (mut arena, mut pool) = fixture(true, 2);
        let (pin, _) = arena.pin(&mut [&mut pool], &refs(&[0]), 0).unwrap();
        let write = arena
            .prepare_transition(
                &mut [&mut pool],
                &refs(&[0]),
                None,
                None,
                &[0],
                &[],
                Some(pin),
            )
            .unwrap();
        assert!(arena.slots(&[pin], &[0], &[], &refs(&[0])).is_err());
        arena.publish(&mut [&mut pool], write.id, 0);
        assert!(arena.slots(&[pin], &[0], &[], &refs(&[0])).is_err());
        arena.release_pin(&mut [&mut pool], pin, 0, false, 0);
        assert!(pool.is_sole_owner(0, arena.tables[0].rows[0].slots[0] as usize));
    }

    #[test]
    fn historical_pin_tracks_slot_mutation_across_unchanged_version_and_abort_fences() {
        // Case 1: v0 pinned -> v1 leaves field unchanged -> v2 reuses physical slot in place -> v0 cannot be re-pinned.
        let (mut arena, mut pool) = fixture(true, 3);
        let (pin_v0, _) = arena.pin(&mut [&mut pool], &refs(&[0]), 1).unwrap();
        let noop_v1 = arena
            .prepare_transition(
                &mut [&mut pool],
                &refs(&[0]),
                Some((&[0, 0], &[])),
                None,
                &[],
                &[],
                None,
            )
            .unwrap();
        arena.publish(&mut [&mut pool], noop_v1.id, 11);
        let reuse_v2 = arena
            .prepare_transition(
                &mut [&mut pool],
                &refs(&[1]),
                None,
                None,
                &[0],
                &[],
                Some(pin_v0),
            )
            .unwrap();
        assert_eq!(reuse_v2.copies[0].source, reuse_v2.copies[0].target);
        arena.publish(&mut [&mut pool], reuse_v2.id, 12);
        assert!(arena.pin(&mut [&mut pool], &refs(&[0]), 2).is_err());
        arena.release_pin(&mut [&mut pool], pin_v0, 0, false, 1);

        // Case 2: v0 pinned -> in-place write aborted with event 22 -> COW publishes v1 -> pin(v0) still waits on 22.
        let (mut arena2, mut pool2) = fixture(true, 3);
        let (hold_v0, _) = arena2.pin(&mut [&mut pool2], &refs(&[0]), 1).unwrap();
        let aborted = arena2
            .prepare_transition(
                &mut [&mut pool2],
                &refs(&[0]),
                None,
                None,
                &[0],
                &[],
                Some(hold_v0),
            )
            .unwrap();
        arena2.abort(&mut [&mut pool2], aborted.id, 22);
        let cow = arena2
            .prepare_transition(&mut [&mut pool2], &refs(&[0]), None, None, &[], &[], None)
            .unwrap();
        arena2.publish(&mut [&mut pool2], cow.id, 33);
        let (late_v0, waits) = arena2.pin(&mut [&mut pool2], &refs(&[0]), 4).unwrap();
        assert!(waits.contains(&22));
        arena2.release_pin(&mut [&mut pool2], late_v0, 0, false, 4);
        arena2.release_pin(&mut [&mut pool2], hold_v0, 0, false, 1);
    }

    #[test]
    fn shared_lineage_forks_while_an_unshared_row_reuses() {
        let (mut arena, mut pool) = fixture(true, 4);
        let admission = arena.prepare_admission(&mut [&mut pool], &[0]).unwrap();
        arena.publish(&mut [&mut pool], admission.id, 0);
        let old = arena.tables[0].rows[1].slots[0];
        let shared = arena.tables[0].rows[0].slots[0];
        pool.release(&[old], &[true], 0);
        pool.share(0, &[shared]);
        arena.tables[0].rows[1].slots[0] = shared;
        arena.tables[0].rows[1].generations[0] = arena.tables[0].rows[0].generations[0];
        let prepared = arena
            .prepare_transition(&mut [&mut pool], &refs(&[0]), None, None, &[0], &[], None)
            .unwrap();
        assert_ne!(prepared.copies[0].source, prepared.copies[0].target);
        arena.publish(&mut [&mut pool], prepared.id, 0);
        assert!(pool.is_sole_owner(0, shared as usize));
        let next = arena
            .prepare_transition(&mut [&mut pool], &refs(&[1]), None, None, &[0], &[], None)
            .unwrap();
        assert_eq!(next.copies[0].source, next.copies[0].target);
        arena.abort(&mut [&mut pool], next.id, 0);
        assert_eq!(pool.free_count(0), 2);
    }

    #[test]
    fn destructive_field_admits_at_1x_capacity_poisons_only_written_row_on_abort_and_reclaims() {
        // Field 0 is destructive (capacity N=2); field 1 is CoW (capacity 2N=4).
        let mut arena = Arena::new(vec![Table {
            layout: 0,
            max_lineages: 2,
            mutable: true,
            pinned: vec![true, true],
            destructive: vec![true, false],
            rows: (0..4).map(|_| Row::default()).collect(),
            row_of: HashMap::new(),
        }]);
        let mut pool = Pool::new(vec![2, 4]);
        let admit = arena.prepare_admission(&mut [&mut pool], &[0, 0]).unwrap();
        arena.publish(&mut [&mut pool], admit.id, 0);
        assert_eq!(pool.free_count(0), 0);
        assert_eq!(pool.free_count(1), 2);

        let both = Refs {
            layouts: &[0, 0],
            lineages: &[1, 2],
            versions: &[0, 0],
            rows: None,
        };
        let (owner_pin, _) = arena.pin(&mut [&mut pool], &both, 0).unwrap();

        // Missing destructive opt-in fails closed when writing field 0.
        assert!(arena
            .prepare_transition(&mut [&mut pool], &both, None, None, &[], &[], Some(owner_pin))
            .is_err());

        // External pin defeats sole ownership on field 0 and fails closed rather than allocating.
        let one = Refs {
            layouts: &[0],
            lineages: &[1],
            versions: &[0],
            rows: None,
        };
        let (external_pin, _) = arena.pin(&mut [&mut pool], &one, 0).unwrap();
        assert!(arena
            .prepare_transition(&mut [&mut pool], &both, None, None, &[], &[0], Some(owner_pin))
            .is_err());
        arena.release_pin(&mut [&mut pool], external_pin, 0, false, 0);

        // Mixed batch: lineage 1 writes field 0+1 (destructive), lineage 2 writes field 1 only.
        let write = arena
            .prepare_transition(
                &mut [&mut pool],
                &both,
                Some((&[0, 2, 3], &[0, 1, 1])),
                None,
                &[],
                &[0],
                Some(owner_pin),
            )
            .unwrap();
        assert_eq!(pool.free_count(0), 0);
        arena.abort(&mut [&mut pool], write.id, 0);

        // Lineage 1 is poisoned (existing pin and new pins/transitions fail); lineage 2 stays live.
        assert!(arena.tables[0].rows[0].poisoned);
        assert!(!arena.tables[0].rows[1].poisoned);
        assert!(arena.slots(&[owner_pin], &[0], &[], &one).is_err());
        assert!(arena.pin(&mut [&mut pool], &one, 0).is_err());
        assert!(arena
            .prepare_transition(&mut [&mut pool], &one, None, None, &[], &[0], None)
            .is_err());
        let two = Refs {
            layouts: &[0],
            lineages: &[2],
            versions: &[0],
            rows: None,
        };
        let (pin_two, _) = arena.pin(&mut [&mut pool], &two, 0).unwrap();
        arena.release_pin(&mut [&mut pool], pin_two, 0, false, 0);
        arena.release_pin(&mut [&mut pool], owner_pin, 0, false, 0);

        // Retiring the poisoned lineage succeeds cleanly, reclaims its slots, and resets poison.
        let retire_pages = arena.select(&both, true, true).unwrap();
        for group in &retire_pages {
            let table = &mut arena.tables[group.resource];
            for &row in &group.rows {
                table.rows[row].status = 3;
            }
            group.release(table, &mut pool, 0, 1);
        }
        assert_eq!(pool.free_count(0), 2);
        assert_eq!(pool.free_count(1), 4);
        assert!(!arena.tables[0].rows[0].poisoned);
        let readmit = arena.prepare_admission(&mut [&mut pool], &[0, 0]).unwrap();
        arena.publish(&mut [&mut pool], readmit.id, 0);
        assert_eq!(pool.free_count(0), 0);
    }
}
