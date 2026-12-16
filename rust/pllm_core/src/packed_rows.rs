//! Bulk packed-token labels and hidden-tap rank maps for the Python runners.
//!
//! Tap selections are latest decode rows, completed prompt endings, both, and every fresh token.

use numpy::{
    ndarray::Dimension, Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray,
    PyReadonlyArray1, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

// Rows of the label matrix; PackedPhaseRowBatch names them in Python.
pub(crate) const PACKED: usize = 0;
const ORDINAL: usize = 1;
const OFFSET: usize = 2;
const PHASE: usize = 3;
pub(crate) const IDENTITY: usize = 4;
const PROMPT_LENGTH: usize = 5;
const RECOMPUTED: usize = 6;
const COLUMNS: usize = 7;

// Identity words (packed_rows.py identity_words): prompt index, sample index, request-ID length,
// then the request-ID bytes and the route bytes.
pub(crate) const PROMPT_INDEX_WORD: usize = 0;
pub(crate) const SAMPLE_INDEX_WORD: usize = 1;
pub(crate) const REQUEST_LENGTH_WORD: usize = 2;
pub(crate) const REQUEST_WORDS: usize = 3;

/// Request generations and retained-state frontiers, owned by one runner session.
#[pyclass]
#[derive(Default)]
pub struct RowLabeler {
    frontiers: Vec<Option<i64>>,
    free: Vec<usize>,
    identities: Vec<Vec<i64>>,
}

struct Labels {
    rows: Vec<i64>,
    links: Vec<i64>,
    selected: Vec<Vec<i64>>,
    ranks: Vec<Vec<i64>>,
}

type Array<'py> = Bound<'py, PyArray1<i64>>;
type Output<'py> = (
    Bound<'py, PyArray2<i64>>,
    Array<'py>,
    Vec<Array<'py>>,
    Vec<Array<'py>>,
    Array<'py>,
    Array<'py>,
);

#[pymethods]
impl RowLabeler {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[pyo3(signature = (words, frontier=0))]
    fn admit(&mut self, words: PyReadonlyArray1<'_, i64>, frontier: i64) -> PyResult<usize> {
        self.intern(column(&words)?.to_vec(), frontier)
    }

    fn retire(&mut self, id: usize) {
        self.frontiers[id] = None;
        self.free.push(id);
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare<'py>(
        &mut self,
        py: Python<'py>,
        scheduled: PyReadonlyArray1<'py, i32>,
        prompt: PyReadonlyArray1<'py, i32>,
        computed: PyReadonlyArray1<'py, i32>,
        ids: PyReadonlyArray1<'py, i64>,
        keep: bool,
    ) -> PyResult<Output<'py>> {
        let (scheduled, prompt, computed, ids) = (
            column(&scheduled)?,
            column(&prompt)?,
            column(&computed)?,
            column(&ids)?,
        );
        // numpy's readonly borrows stay alive until preparation finishes; no tensor or CUDA access.
        let labels = py.allow_threads(|| self.label(scheduled, prompt, computed, ids, keep));
        let rows = numpy::ndarray::Array2::from_shape_vec(
            (COLUMNS, labels.rows.len() / COLUMNS),
            labels.rows,
        )
        .expect("label columns have equal lengths")
        .into_pyarray(py);
        let mut words = Vec::new();
        let mut offsets = vec![0];
        for &id in ids {
            words.extend_from_slice(&self.identities[id as usize]);
            offsets.push(words.len() as i64);
        }
        Ok((
            rows,
            labels.links.into_pyarray(py),
            labels
                .selected
                .into_iter()
                .map(|v| v.into_pyarray(py))
                .collect(),
            labels
                .ranks
                .into_iter()
                .map(|v| v.into_pyarray(py))
                .collect(),
            words.into_pyarray(py),
            offsets.into_pyarray(py),
        ))
    }
}

impl RowLabeler {
    fn intern(&mut self, words: Vec<i64>, frontier: i64) -> PyResult<usize> {
        if frontier < 0 {
            return Err(PyValueError::new_err("frontier must be non-negative"));
        }
        if let Some(id) = self.free.pop() {
            self.frontiers[id] = Some(frontier);
            self.identities[id] = words;
            return Ok(id);
        }
        let id = self.frontiers.len();
        self.frontiers.push(Some(frontier));
        self.identities.push(words);
        Ok(id)
    }

    fn label(
        &mut self,
        scheduled: &[i32],
        prompt: &[i32],
        computed: &[i32],
        ids: &[i64],
        keep: bool,
    ) -> Labels {
        let total: usize = scheduled.iter().map(|&n| n as usize).sum();
        let mut rows = vec![0; COLUMNS * total];
        let mut links = Vec::with_capacity(ids.len());
        let (mut prefill, mut decode, mut fresh) = (Vec::new(), Vec::new(), Vec::new());
        let mut start = 0;
        for (request, (((&count, &length), &done), &id)) in scheduled
            .iter()
            .zip(prompt)
            .zip(computed)
            .zip(ids)
            .enumerate()
        {
            let frontier = self.frontiers[id as usize].unwrap();
            for token in 0..count {
                let packed = start + token as usize;
                let offset = i64::from(done) + i64::from(token);
                let replay = keep && offset < frontier;
                for (column, value) in [
                    (PACKED, packed as i64),
                    (ORDINAL, request as i64),
                    (OFFSET, offset),
                    (PHASE, i64::from(offset < i64::from(length))),
                    (IDENTITY, request as i64),
                    (PROMPT_LENGTH, i64::from(length)),
                    (RECOMPUTED, i64::from(replay)),
                ] {
                    rows[column * total + packed] = value;
                }
                if !replay {
                    fresh.push(packed as i64);
                }
                if !replay && offset == i64::from(length) - 1 {
                    prefill.push(packed as i64);
                }
                if !replay && offset >= i64::from(length) && token == count - 1 {
                    decode.push(packed as i64);
                }
            }
            start += count as usize;
            // A zero-token request adds no packed rows, so start - 1 would be -1 or the previous request's row.
            if count > 0 {
                links.push(start as i64 - 1);
            }
            if keep && count > 0 {
                self.frontiers[id as usize] =
                    Some(frontier.max(i64::from(done) + i64::from(count)));
            }
        }
        // HiddenPhase sorts decode before prefill; preserve that order for taps reading both.
        let both: Vec<i64> = decode.iter().chain(&prefill).copied().collect();
        let selected = vec![decode, prefill, both, fresh];
        let ranks = selected
            .iter()
            .map(|selection| {
                let mut mapping = vec![0; total];
                for (rank, &packed) in selection.iter().enumerate() {
                    mapping[packed as usize] = rank as i64;
                }
                mapping
            })
            .collect();
        Labels {
            rows,
            links,
            selected,
            ranks,
        }
    }
}

pub(crate) fn column<'a, T: Element, D: Dimension>(
    array: &'a PyReadonlyArray<'_, T, D>,
) -> PyResult<&'a [T]> {
    // rust-numpy 0.23 checks contiguity but does not check pointer alignment before making a slice.
    if !array.is_c_contiguous() || array.data().is_null() || !array.data().is_aligned() {
        return Err(PyValueError::new_err(
            "use aligned NumPy columns; numpy.require(values, requirements=['C', 'A']) makes an aligned copy",
        ));
    }
    Ok(array.as_slice()?)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RowLabeler>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_replay_never_lowers_the_seeded_frontier() {
        let mut labeler = RowLabeler::new();
        let id = labeler.intern(vec![1], 5).unwrap() as i64;
        let prefix = labeler.label(&[3], &[3], &[0], &[id], true);
        assert!(prefix.selected.iter().all(Vec::is_empty));
        let crossing = labeler.label(&[4], &[3], &[3], &[id], true);
        assert_eq!(&crossing.rows[RECOMPUTED * 4..], &[1, 1, 0, 0]);
        assert_eq!(crossing.selected[3], [2, 3]);
        assert_eq!(crossing.selected[0], [3]);
    }

    #[test]
    fn recycled_identity_replaces_frontier_after_failed_admission() {
        let mut labeler = RowLabeler::new();
        let id = labeler.intern(vec![1], 9).unwrap();
        labeler.retire(id);
        assert!(labeler.intern(vec![2], -1).is_err());
        assert_eq!(labeler.intern(vec![3], 1).unwrap(), id);
        let labels = labeler.label(&[2], &[2], &[0], &[id as i64], true);
        assert_eq!(labels.selected[1], [1]);
        assert_eq!(labels.selected[3], [1]);
    }
}
