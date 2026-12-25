//! Per-engine cache of pure x86 flag expressions. The selector(s) must
//! be literal: symbolic selectors can request a fresh state-specific flag.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyList;
use smallvec::SmallVec;

use crate::claripy::prelude::{AstOp, AstRef, BV};

const SLOTS: usize = 1024;

struct Key {
    helper: u8,
    args: SmallVec<[AstRef<'static>; 5]>,
}

impl Key {
    fn read(helper: u8, args: &Bound<'_, PyList>) -> Option<(usize, Self)> {
        // Either (operation, a, b, previous) or (condition, operation, a, b, previous).
        let len = args.len();
        if !matches!(len, 4 | 5) {
            return None;
        }
        let mut inputs = SmallVec::new();
        let mut hash = 0_u64;
        for (i, value) in args.iter().enumerate() {
            let ast = &value.cast_exact::<BV>().ok()?.get().inner;
            if !ast.annotations().is_empty() || (i < len - 3 && !matches!(ast.op(), AstOp::BVV(_)))
            {
                return None;
            }
            hash = hash.rotate_left(13) ^ ast.hash();
            inputs.push(ast.clone());
        }
        Some((
            (hash as usize ^ usize::from(helper)) % SLOTS,
            Self {
                helper,
                args: inputs,
            },
        ))
    }

    fn matches(&self, other: &Self) -> bool {
        // Hashes only select a slot. A hit requires the very same interned
        // operands in the same order, including the selector and old flags.
        self.helper == other.helper
            && self.args.len() == other.args.len()
            && self
                .args
                .iter()
                .zip(&other.args)
                .all(|(a, b)| Arc::ptr_eq(a, b))
    }
}

/// Never store a Python state, engine, function or wrapper. A collision or
/// a new engine merely forces another evaluation by the original helper.
#[pyclass(module = "angr.rustylib.vexir", name = "_VMFlagCache")]
pub(super) struct FlagCache {
    entries: Vec<Option<(Key, AstRef<'static>)>>,
}

#[pymethods]
impl FlagCache {
    #[new]
    fn new() -> Self {
        Self {
            entries: (0..SLOTS).map(|_| None).collect(),
        }
    }

    fn get<'py>(&self, helper: u8, args: &Bound<'py, PyList>) -> PyResult<Option<Bound<'py, BV>>> {
        if let Some((slot, key)) = Key::read(helper, args)
            && let Some((old, result)) = &self.entries[slot]
            && old.matches(&key)
        {
            return Ok(Some(BV::new(args.py(), result)?));
        }
        Ok(None)
    }

    fn insert(&mut self, helper: u8, args: &Bound<'_, PyList>, result: &Bound<'_, PyAny>) {
        if let Ok(value) = result.cast_exact::<BV>()
            && value.get().inner.annotations().is_empty()
            && let Some((slot, key)) = Key::read(helper, args)
        {
            self.entries[slot] = Some((key, value.get().inner.clone()));
        }
    }
}
