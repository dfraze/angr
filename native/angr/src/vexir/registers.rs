//! The common page-zero, sparse ListPage case of a private VM register file.
//! Keep the Python memory model as the source of truth. In particular, don't
//! retain a writable page across an exit, a callback or even a second Put.

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PySet};

use crate::claripy::prelude::BV;
use crate::page_owners::PageOwners;
use crate::segmentlist::SegmentList;

pub(super) struct Types {
    memory: Py<PyAny>,
    page: Py<PyAny>,
    object: Py<PyAny>,
    content: Py<PyAny>,
    threshold: usize,
}

pub(super) struct Registers<'a, 'py> {
    types: &'a Types,
    memory: Bound<'py, PyAny>,
    endness: Bound<'py, PyAny>,
    page_size: usize,
}

impl Types {
    pub(super) fn new(py: Python<'_>) -> PyResult<Self> {
        let pages = py.import("angr.storage.memory_mixins.paged_memory.paged_memory_mixin")?;
        let dynamic = py.import("angr.utils.dynamic_dictlist")?;
        Ok(Self {
            memory: py
                .import("angr.storage.memory_mixins")?
                .getattr("TopListPagesMemory")?
                .unbind(),
            page: pages.getattr("ListPage")?.unbind(),
            object: pages.getattr("SimMemoryObject")?.unbind(),
            content: dynamic.getattr("DynamicDictList")?.unbind(),
            threshold: dynamic.getattr("LIST2DICT_THRESHOLD")?.extract()?,
        })
    }

    pub(super) fn open<'py>(
        &self,
        memory: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Registers<'_, 'py>>> {
        let py = memory.py();
        // Use the normal register-file check, including instance overrides.
        if !memory.is_exact_instance(self.memory.bind(py))
            || !memory
                .getattr(intern!(py, "PAGE_TYPE"))?
                .is(self.page.bind(py))
            || !memory.getattr(intern!(py, "_page_owner"))?.is_none()
            || !memory
                .call_method1(intern!(py, "_resident_register_page"), (0, 1))?
                .is_exact_instance(self.page.bind(py))
        {
            return Ok(None);
        }
        Ok(Some(Registers {
            types: self,
            memory: memory.clone(),
            endness: memory.getattr(intern!(py, "endness"))?,
            page_size: memory.getattr(intern!(py, "page_size"))?.extract()?,
        }))
    }
}

impl<'py> Registers<'_, 'py> {
    fn page(&self, offset: usize, size: usize) -> PyResult<Option<Bound<'py, PyAny>>> {
        if !(1..=16).contains(&size) || offset >= self.page_size || size > self.page_size - offset {
            return Ok(None);
        }
        let py = self.memory.py();
        let table = self.memory.getattr(intern!(py, "_page_table"))?;
        let Ok(table) = table.cast_exact::<PyDict>() else {
            return Ok(None);
        };
        Ok(table
            .get_item(0)?
            .filter(|p| p.is_exact_instance(self.types.page.bind(py))))
    }

    pub(super) fn read(
        &self,
        offset: &Bound<'py, PyAny>,
        size: usize,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = self.memory.py();
        let Some(addr) = word_offset(offset) else {
            return Ok(None);
        };
        let Some(page) = self.page(addr, size)? else {
            return Ok(None);
        };
        // Reuse ListPage's partial-register extraction and uniformity checks.
        // A hole or split value needs the full memory stack.
        let value =
            page.call_method1(intern!(py, "load_single"), (offset, size, 0, &self.endness))?;
        Ok((!value.is_none()).then_some(value))
    }

    pub(super) fn write(
        &self,
        offset: &Bound<'py, PyAny>,
        data: &Bound<'py, BV>,
        size: usize,
    ) -> PyResult<bool> {
        let py = self.memory.py();
        let Some(addr) = word_offset(offset) else {
            return Ok(false);
        };
        let Some(page) = self.page(addr, size)? else {
            return Ok(false);
        };
        let owners = page.getattr(intern!(py, "_owners"))?;
        let Ok(owners) = owners.cast_exact::<PageOwners>() else {
            return Ok(false);
        };
        if !owners.get().is_private() || size * 8 > self.page_size {
            return Ok(false);
        }
        let content = page.getattr(intern!(py, "content"))?;
        if !content.is_exact_instance(self.types.content.bind(py))
            || content
                .getattr(intern!(py, "max_size"))?
                .extract::<usize>()?
                != self.page_size
        {
            return Ok(false);
        }
        let sparse = content.getattr(intern!(py, "dict_content"))?;
        let stored = page.getattr(intern!(py, "stored_offset"))?;
        let history = page.getattr(intern!(py, "_changed_offsets"))?;
        let (Ok(bytes), Ok(stored), Ok(history)) = (
            sparse.cast_exact::<PyDict>(),
            stored.cast_exact::<PySet>(),
            history.cast_exact::<SegmentList>(),
        ) else {
            return Ok(false);
        };
        if bytes.len() + size >= self.types.threshold {
            return Ok(false);
        }
        let object = self
            .types
            .object
            .bind(py)
            .call1((data, offset, &self.endness, size))?;
        // As in ListPage.store, write history and all occupied bytes, including
        // overlaps. Keep the same object at every byte for load_single.
        history
            .try_borrow_mut()?
            .occupy_borrowed(addr as u64, size as u64, Some(""));
        for i in addr..addr + size {
            bytes.set_item(i, &object)?;
            stored.add(i)?;
        }
        Ok(true)
    }
}

fn word_offset(offset: &Bound<'_, PyAny>) -> Option<usize> {
    offset.cast_exact::<PyInt>().ok()?.extract().ok()
}
