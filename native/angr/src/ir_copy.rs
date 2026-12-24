//! Copy ordinary slotted IR nodes without a Python dictionary of boxed object IDs.
//! Unrecognized objects go back to the Python copier with a fresh memo.

use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyList, PyString, PyTuple, PyType};
use pyo3::{PyTraverseError, PyVisit};
use rustc_hash::FxHashMap;
use std::collections::hash_map::Entry;

type SlotNames = Vec<Py<PyString>>;

struct Layout {
    // Hold a strong reference for as long as the type address is a key.
    class: Py<PyType>,
    names: SlotNames,
}

#[pyclass(module = "angr.rustylib", name = "_IRCloner")]
pub struct IrCloner {
    layouts: FxHashMap<usize, Layout>,
}

#[pymethods]
impl IrCloner {
    #[new]
    fn new(classes: Vec<(Py<PyType>, SlotNames)>) -> Self {
        let layouts = classes
            .into_iter()
            .map(|(class, names)| (class.as_ptr() as usize, Layout { class, names }))
            .collect();
        Self { layouts }
    }

    fn try_clone<'py>(
        &self,
        obj: &Bound<'py, PyAny>,
        allocator: &Bound<'py, PyAny>,
        arch_type: &Bound<'py, PyType>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        // Most blocks have several dozen nodes. Avoid resizing for every
        // few insertions without retaining any objects between calls.
        let mut seen = FxHashMap::default();
        seen.reserve(64);
        GraphCopy {
            layouts: &self.layouts,
            allocator,
            arch_type,
            seen,
        }
        .duplicate(obj, 0)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for layout in self.layouts.values() {
            visit.call(&layout.class)?;
            for name in &layout.names {
                visit.call(name)?;
            }
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.layouts.clear();
    }
}

struct GraphCopy<'a, 'py> {
    layouts: &'a FxHashMap<usize, Layout>,
    allocator: &'a Bound<'py, PyAny>,
    arch_type: &'a Bound<'py, PyType>,
    seen: FxHashMap<usize, Bound<'py, PyAny>>,
}

#[inline]
fn scalar(value: &Bound<'_, PyAny>) -> bool {
    value.is_none()
        || value.is_exact_instance_of::<PyInt>()
        || value.is_exact_instance_of::<PyString>()
}

impl<'py> GraphCopy<'_, 'py> {
    fn duplicate(
        &mut self,
        value: &Bound<'py, PyAny>,
        depth: usize,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        // Rust recursion does not consume Python's recursion budget. Stop
        // before a very deep expression or a cyclic list can exhaust the stack.
        if depth > 64 {
            return Ok(None);
        }
        let py = value.py();
        if scalar(value) {
            return Ok(Some(value.clone()));
        }
        if let Some(layout) = self.layouts.get(&(value.get_type_ptr() as usize)) {
            // Register the blank node before traversing any fields. Repeated
            // expressions and references from the exit cache must alias it.
            let out = match self.seen.entry(value.as_ptr() as usize) {
                Entry::Occupied(hit) => return Ok(Some(hit.get().clone())),
                Entry::Vacant(row) => {
                    let new = self.allocator.call1((layout.class.bind(py),))?;
                    row.insert(new.clone());
                    new
                }
            };
            for name in &layout.names {
                let name = name.bind(py);
                let child = match value.getattr(name) {
                    Ok(v) => v,
                    Err(e) if e.is_instance_of::<PyAttributeError>(py) => continue,
                    Err(e) => return Err(e),
                };
                if scalar(&child) {
                    out.setattr(name, child)?;
                } else {
                    let Some(clone) = self.duplicate(&child, depth + 1)? else {
                        return Ok(None);
                    };
                    out.setattr(name, clone)?;
                }
            }
            return Ok(Some(out));
        }
        // As in Python, copy the containers separately and memoize the IR
        // nodes inside them. An argument list is often a pair.
        if let Ok(data) = value.cast_exact::<PyList>() {
            if data.len() == 2 {
                let Some(a) = self.duplicate(&data.get_item(0)?, depth + 1)? else {
                    return Ok(None);
                };
                let Some(b) = self.duplicate(&data.get_item(1)?, depth + 1)? else {
                    return Ok(None);
                };
                return Ok(Some(PyList::new(py, [a, b])?.into_any()));
            }
            let out = PyList::empty(py);
            for item in data {
                let Some(result) = self.duplicate(&item, depth + 1)? else {
                    return Ok(None);
                };
                out.append(result)?;
            }
            return Ok(Some(out.into_any()));
        }
        if let Ok(data) = value.cast_exact::<PyTuple>() {
            let mut out = Vec::with_capacity(data.len());
            for item in data {
                let Some(result) = self.duplicate(&item, depth + 1)? else {
                    return Ok(None);
                };
                out.push(result);
            }
            return Ok(Some(PyTuple::new(py, out)?.into_any()));
        }
        if value.is_exact_instance_of::<PyBool>()
            || value.is_exact_instance_of::<PyBytes>()
            || value.is_exact_instance_of::<PyFloat>()
            || value.get_type().is_subclass(self.arch_type)?
        {
            return Ok(Some(value.clone()));
        }
        Ok(None)
    }
}
