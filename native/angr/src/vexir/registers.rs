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
        {
            return Ok(None);
        }
        let attrs = memory.getattr(intern!(py, "__dict__"))?;
        if attrs.contains(intern!(py, "_acquire_page"))?
            || attrs.contains(intern!(py, "_resident_register_page"))?
            || attrs.contains(intern!(py, "_store_register_page"))?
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

    fn sparse(&self, page: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let py = page.py();
        let content = page.getattr(intern!(py, "content"))?;
        if !content.is_exact_instance(self.types.content.bind(py))
            || content
                .getattr(intern!(py, "max_size"))?
                .extract::<usize>()?
                != self.page_size
        {
            return Ok(None);
        }
        Ok(content
            .getattr(intern!(py, "dict_content"))?
            .cast_into_exact::<PyDict>()
            .ok())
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
        if page
            .getattr(intern!(py, "__dict__"))?
            .contains(intern!(py, "load_single"))?
        {
            return Ok(None);
        }
        let Some(bytes) = self.sparse(&page)? else {
            return Ok(None);
        };
        let Some(obj) = bytes.get_item(offset)? else {
            return Ok(None);
        };
        // Check every byte. A later narrow write can split the middle of a
        // word even when both ends are backed by the same object.
        if !obj.is_exact_instance(self.types.object.bind(py)) {
            return Ok(None);
        }
        for i in addr + 1..addr + size {
            if !bytes.get_item(i)?.is_some_and(|other| other.is(&obj)) {
                return Ok(None);
            }
        }
        let data = obj.getattr(intern!(py, "object"))?;
        let Ok(value) = data.cast_exact::<BV>() else {
            return Ok(None);
        };
        if !obj.getattr(intern!(py, "endness"))?.eq(&self.endness)?
            || !obj.getattr(intern!(py, "_byte_width"))?.eq(8)?
        {
            return Ok(None);
        }
        let Some(base) = word_offset(&obj.getattr(intern!(py, "base"))?) else {
            return Ok(None);
        };
        let width = value.get().size();
        if base == addr && width == size * 8 {
            return Ok(Some(data));
        }
        // Restrict slicing to a normal, wholly contained byte range.
        // Wrapped addresses and non-byte values use SimMemoryObject.bytes_at.
        if width % 8 != 0 || addr < base || addr + size - base > width / 8 {
            return Ok(None);
        }
        let low = if self.endness.eq(intern!(py, "Iend_LE"))? {
            (addr - base) * 8
        } else {
            width - (addr + size - base) * 8
        };
        let high = low + size * 8 - 1;
        Ok(Some(
            value
                .get()
                .slice_bits(py, high as u32, low as u32)?
                .into_any(),
        ))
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
        if size * 8 > self.page_size {
            return Ok(false);
        }
        let object = self
            .types
            .object
            .bind(py)
            .call1((data, offset, &self.endness, size))?;
        // Allocating the object can run Python, including a state copy.
        // Resolve ownership and the current history only after that call.
        if !self.store_private(&page, addr, size, &object)? {
            self.memory.call_method1(
                intern!(py, "_store_register_page"),
                (&page, offset, object, size, &self.endness),
            )?;
        }
        Ok(true)
    }

    fn store_private(
        &self,
        page: &Bound<'py, PyAny>,
        addr: usize,
        size: usize,
        object: &Bound<'py, PyAny>,
    ) -> PyResult<bool> {
        let py = self.memory.py();
        let owners = page.getattr(intern!(py, "_owners"))?;
        let Ok(owners) = owners.cast_exact::<PageOwners>() else {
            return Ok(false);
        };
        if !owners.get().is_private() {
            return Ok(false);
        }
        let attrs = page.getattr(intern!(py, "__dict__"))?;
        if attrs.contains(intern!(py, "acquire_unique"))?
            || attrs.contains(intern!(py, "store"))?
            || attrs.contains(intern!(py, "_record_store"))?
        {
            return Ok(false);
        }
        let Some(bytes) = self.sparse(page)? else {
            return Ok(false);
        };
        let stored = page.getattr(intern!(py, "stored_offset"))?;
        let history = page.getattr(intern!(py, "_changed_offsets"))?;
        let (Ok(stored), Ok(history)) = (
            stored.cast_exact::<PySet>(),
            history.cast_exact::<SegmentList>(),
        ) else {
            return Ok(false);
        };
        if bytes.len() + size >= self.types.threshold {
            return Ok(false);
        }
        // As in ListPage.store, write history and all occupied bytes, including
        // overlaps. Keep the same object at every byte for load_single.
        history
            .try_borrow_mut()?
            .occupy_borrowed(addr as u64, size as u64, Some(""));
        for i in addr..addr + size {
            bytes.set_item(i, object)?;
            stored.add(i)?;
        }
        Ok(true)
    }
}

fn word_offset(offset: &Bound<'_, PyAny>) -> Option<usize> {
    offset.cast_exact::<PyInt>().ok()?.extract().ok()
}
