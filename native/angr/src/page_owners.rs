use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use std::sync::Mutex;

struct Count {
    value: isize,
    external: bool,
}

/// A page starts with a native count and no Python lock. Once its lock is
/// observed or replaced, every subsequent update must take that lock. Make
/// checking the mode and updating the count one operation, even on a
/// free-threaded interpreter. Never call Python while holding this mutex.
#[pyclass(frozen, module = "angr.rustylib", name = "_PageOwners")]
pub struct PageOwners {
    state: Mutex<Count>,
}

impl PageOwners {
    /// Peek without releasing a reference. The normal acquire path handles
    /// a shared page or a custom lock, including its copy and history hooks.
    pub(crate) fn is_private(&self) -> bool {
        let state = self.state.lock().unwrap();
        !state.external && state.value == 1
    }

    fn adjust(&self, delta: isize) -> PyResult<bool> {
        let mut state = self.state.lock().unwrap();
        if state.external {
            return Ok(false);
        }
        let Some(value) = state.value.checked_add(delta) else {
            drop(state);
            return Err(PyOverflowError::new_err("Page reference count overflow"));
        };
        state.value = value;
        Ok(true)
    }
}

#[pymethods]
impl PageOwners {
    #[new]
    #[pyo3(signature = (value = 1))]
    fn new(value: isize) -> Self {
        Self {
            state: Mutex::new(Count {
                value,
                external: false,
            }),
        }
    }

    #[getter]
    fn value(&self) -> isize {
        self.state.lock().unwrap().value
    }

    #[setter]
    fn set_value(&self, value: isize) {
        self.state.lock().unwrap().value = value;
    }

    fn use_external_lock(&self) {
        self.state.lock().unwrap().external = true;
    }

    fn try_share(&self) -> PyResult<bool> {
        self.adjust(1)
    }

    fn try_release(&self) -> PyResult<bool> {
        self.adjust(-1)
    }

    /// True keeps the only reference, false releases one before copying,
    /// and None asks the caller to repeat the operation under the public lock.
    fn try_unique(&self) -> PyResult<Option<bool>> {
        let mut state = self.state.lock().unwrap();
        if state.external {
            return Ok(None);
        }
        if state.value == 1 {
            return Ok(Some(true));
        }
        let Some(value) = state.value.checked_sub(1) else {
            drop(state);
            return Err(PyOverflowError::new_err("Page reference count overflow"));
        };
        state.value = value;
        Ok(Some(false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_last_writer_keeps_the_page() {
        let owners = PageOwners::new(8);
        std::thread::scope(|scope| {
            let writers: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| owners.try_unique().unwrap().unwrap()))
                .collect();
            let kept = writers
                .into_iter()
                .map(|writer| writer.join().unwrap())
                .filter(|&unique| unique)
                .count();
            assert_eq!(kept, 1);
        });
        assert_eq!(owners.value(), 1);
    }

    #[test]
    fn switching_to_an_external_lock_stops_native_updates() {
        let owners = PageOwners::new(1);
        assert!(owners.is_private());
        assert!(owners.try_share().unwrap());
        assert!(!owners.is_private());
        owners.use_external_lock();
        assert!(!owners.try_share().unwrap());
        assert!(!owners.try_release().unwrap());
        assert_eq!(owners.try_unique().unwrap(), None);
        assert_eq!(owners.value(), 2);
        owners.set_value(1);
        assert_eq!(owners.value(), 1);
        assert!(!owners.is_private());
        assert_eq!(owners.try_unique().unwrap(), None);
    }
}
