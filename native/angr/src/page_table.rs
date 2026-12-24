use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyType};
use pyo3::{PyTraverseError, PyVisit, intern};

// Reconsider which pages can be shared only after several insertions.
// Otherwise a chain of forks loading one page each would repeatedly scan
// and rebuild the whole table.
const REBUILD_AFTER: usize = 16;

/// A snapshot of the permanently shared UltraPages in a paged memory.
/// Each fork owns only its changes, including explicit unmaps (None).
/// Both maps stay visible to Python's cycle collector. Keeping the backing
/// map in insertion order also preserves the positions of private keys
/// when a caller asks for the full mutable dict.
#[pyclass(module = "angr.rustylib", name = "_SharedPageTable", mapping)]
pub struct SharedPageTable {
    backing: Py<PyDict>,
    changes: Py<PyDict>,
    consolidate_at: usize,
}

#[pymethods]
impl SharedPageTable {
    #[staticmethod]
    fn from_pages<'py>(
        pages: &Bound<'py, PyDict>,
        page_type: &Bound<'py, PyType>,
    ) -> PyResult<Option<Self>> {
        let py = pages.py();
        let backing = pages.copy()?;
        let changes = PyDict::new(py);
        for (i, (key, value)) in pages.iter().enumerate() {
            if !value.is_none() {
                // Subclasses can override acquire_shared and release_shared.
                if !value.get_type().is(page_type) {
                    return Ok(None);
                }
                if value.getattr(intern!(py, "refcount"))?.is_none() {
                    continue;
                }
            }
            // Avoid splitting mostly private tables. In particular, stop
            // early when the first batch has no shareable pages at all.
            if (i + 1 == REBUILD_AFTER && changes.len() == i) || changes.len() >= pages.len() / 2 {
                return Ok(None);
            }
            // Do not keep a private page alive in other forks' backing maps.
            changes.set_item(&key, value)?;
            backing.set_item(key, py.None())?;
        }
        Ok(Some(Self {
            consolidate_at: changes.len() + REBUILD_AFTER,
            backing: backing.unbind(),
            changes: changes.unbind(),
        }))
    }

    fn fork<'py>(&self, page_type: &Bound<'py, PyType>) -> PyResult<Self> {
        let py = page_type.py();
        let changes = self.changes.bind(py);
        let mut limit = self.consolidate_at;
        if changes.len() >= limit {
            if let Some(table) = Self::from_pages(&self.materialize(py)?, page_type)? {
                return Ok(table);
            }
            limit = changes.len() + REBUILD_AFTER;
        }
        Ok(Self {
            consolidate_at: limit,
            backing: self.backing.clone_ref(py),
            changes: changes.copy()?.unbind(),
        })
    }

    fn private_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        self.changes.bind(py).values()
    }

    fn materialize<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = self.backing.bind(py).copy()?;
        result.update(self.changes.bind(py).as_mapping())?;
        Ok(result)
    }

    fn get<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = key.py();
        if let Some(value) = self.changes.bind(py).get_item(key)? {
            return Ok(Some(value));
        }
        self.backing.bind(py).get_item(key)
    }

    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        if let Some(value) = self.changes.bind(py).get_item(key)? {
            return Ok(value);
        }
        self.backing.bind(py).as_any().get_item(key)
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.changes.bind(key.py()).set_item(key, value)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.backing)?;
        visit.call(&self.changes)
    }

    fn __clear__(&mut self, py: Python<'_>) {
        // The backing may still be in use by a live sibling.
        self.changes.bind(py).clear();
        self.backing = PyDict::new(py).unbind();
    }
}
