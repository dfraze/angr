//! Execute straight-line VEX statements on a private VM engine. Read the
//! current pyvex objects on every visit: Pushan rewrites blocks in place.
//! All live temps stay visible to the existing memory, exit and CCall handlers.

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyString};

use crate::claripy::prelude::{BV, CoerceBV};

/// The same scalar BV methods as SimIROp, including folding, annotations and
/// hash consing. If an operation needs coercion or resilience handling, give
/// the *values* to SimIROp instead of evaluating the operands a second time.
fn binary<'py>(
    name: &str,
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
) -> Option<Bound<'py, BV>> {
    let py = left.py();
    let x = left.cast_exact::<BV>().ok()?.get();
    let y = right.cast_exact::<BV>().ok()?.get();
    let op = name.strip_prefix("Iop_")?;
    let width = x.size();
    let kind = op.strip_suffix(match width {
        8 => "8",
        16 => "16",
        32 => "32",
        64 => "64",
        _ => return None,
    })?;
    let rhs = if matches!(kind, "Shl" | "Shr" | "Sar") {
        if y.size() != 8 {
            return None;
        }
        if width == 8 {
            CoerceBV::BV(y.inner.clone())
        } else {
            CoerceBV::BV(
                y.zero_extend(py, width as u32 - 8)
                    .ok()?
                    .get()
                    .inner
                    .clone(),
            )
        }
    } else if y.size() == width {
        CoerceBV::BV(y.inner.clone())
    } else {
        return None;
    };
    match kind {
        "Add" => x.__add__(py, rhs),
        "Sub" => x.__sub__(py, rhs),
        "Mul" => x.__mul__(py, rhs),
        "Xor" => x.__xor__(py, rhs),
        "Or" => x.__or__(py, rhs),
        "And" => x.__and__(py, rhs),
        "Shl" => x.__lshift__(py, rhs),
        "Shr" => x.LShR(py, rhs),
        "Sar" => x.__rshift__(py, rhs),
        _ => return None,
    }
    .ok()
}

fn unary<'py>(name: &str, arg: &Bound<'py, PyAny>) -> Option<Bound<'py, BV>> {
    let py = arg.py();
    let x = arg.cast_exact::<BV>().ok()?.get();
    let width = x.size();
    let op = name.strip_prefix("Iop_")?;
    let bits = match width {
        1 => "1",
        8 => "8",
        16 => "16",
        32 => "32",
        64 => "64",
        _ => return None,
    };
    if op.strip_prefix("Not") == Some(bits) {
        return x.__invert__(py).ok();
    }
    let (kind, size) = op.strip_prefix(bits)?.split_once("to")?;
    let out = match size {
        "1" => 1,
        "8" => 8,
        "16" => 16,
        "32" => 32,
        "64" => 64,
        _ => return None,
    };
    let width = width as u32;
    match kind {
        "" if out < width => x.Extract(py, out - 1, 0),
        "U" if out > width => x.zero_extend(py, out - width),
        "S" if out > width => x.sign_extend(py, out - width),
        _ => return None,
    }
    .ok()
}

/// One immutable dispatch table. In particular, it never retains a project,
/// a block, an engine or its state between calls.
#[pyclass(frozen, module = "angr.rustylib.vexir", name = "_VMExecutor")]
pub(super) struct Executor {
    wr_tmp: Py<PyAny>,
    put: Py<PyAny>,
    rd_tmp: Py<PyAny>,
    data_tmp: Py<PyAny>,
    literal: Py<PyAny>,
    get: Py<PyAny>,
    binop: Py<PyAny>,
    unop: Py<PyAny>,
    constant: Py<PyAny>,
    reg_size: Py<PyAny>,
    read: Py<PyAny>,
    write: Py<PyAny>,
    sim_error: Py<PyAny>,
    raiseme: Py<PyAny>,
}

#[pymethods]
impl Executor {
    #[new]
    fn new(py: Python<'_>) -> PyResult<Self> {
        let m = py.import("angr.analyses.vm_fastpath")?;
        let pages = m.getattr("PagedMemoryMixin")?;
        Ok(Self {
            wr_tmp: m.getattr("WrTmp")?.unbind(),
            put: m.getattr("Put")?.unbind(),
            rd_tmp: m.getattr("RdTmp")?.unbind(),
            data_tmp: m.getattr("DataSensitiveRdTmp")?.unbind(),
            literal: m.getattr("Const")?.unbind(),
            get: m.getattr("Get")?.unbind(),
            binop: m.getattr("Binop")?.unbind(),
            unop: py.import("pyvex.expr")?.getattr("Unop")?.unbind(),
            constant: m.getattr("_constant")?.unbind(),
            reg_size: m.getattr("_register_bytes")?.unbind(),
            read: pages.getattr("_read_register")?.unbind(),
            write: pages.getattr("_write_register")?.unbind(),
            sim_error: m.getattr("SimError")?.unbind(),
            raiseme: m.getattr("raiseme")?.unbind(),
        })
    }

    fn run<'py>(
        &self,
        engine: &Bound<'py, PyAny>,
        statements: &Bound<'py, PyList>,
        after_expr: Option<&Bound<'py, PyAny>>,
        midpoint: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<()> {
        let py = engine.py();
        let state = engine.getattr(intern!(py, "state"))?;
        let scratch = state.getattr(intern!(py, "scratch"))?;
        let frame = Frame {
            table: self,
            engine,
            after_expr,
            temps: scratch
                .getattr(intern!(py, "temps"))?
                .cast_into::<PyList>()?,
            registers: state.getattr(intern!(py, "registers"))?,
            scratch,
        };
        let mid = statements.len() / 2;
        for (idx, stmt) in statements.iter().enumerate() {
            if idx == mid
                && let Some(probe) = midpoint
            {
                probe.call1((idx,))?;
            }
            engine.setattr(intern!(py, "stmt_idx"), idx)?;
            let write_tmp = stmt.is_exact_instance(self.wr_tmp.bind(py));
            if !write_tmp && !stmt.is_exact_instance(self.put.bind(py)) {
                engine.call_method1(intern!(py, "_handle_vex_stmt"), (&stmt,))?;
                continue;
            }
            frame.scratch.setattr(intern!(py, "stmt_idx"), idx)?;
            if let Err(err) = frame.assign(&stmt, write_tmp)
                && (!err.is_instance(py, self.sim_error.bind(py))
                    || engine
                        .call_method1(intern!(py, "_check_errored_stmt"), (&stmt,))?
                        .is(self.raiseme.bind(py)))
            {
                return Err(err);
            }
        }
        Ok(())
    }
}

struct Frame<'a, 'py> {
    table: &'a Executor,
    engine: &'a Bound<'py, PyAny>,
    after_expr: Option<&'a Bound<'py, PyAny>>,
    scratch: Bound<'py, PyAny>,
    temps: Bound<'py, PyList>,
    registers: Bound<'py, PyAny>,
}

impl<'py> Frame<'_, 'py> {
    fn assign(&self, stmt: &Bound<'py, PyAny>, temp: bool) -> PyResult<()> {
        let py = stmt.py();
        let data = self.eval(&stmt.getattr(intern!(py, "data"))?, 0)?;
        if temp {
            let tmp = stmt.getattr(intern!(py, "tmp"))?;
            return self.temps.as_any().set_item(tmp, data);
        }
        let offset = stmt.getattr(intern!(py, "offset"))?;
        if let Ok(value) = data.cast_exact::<BV>()
            && offset.ge(0)?
        {
            let bits = value.get().size();
            if bits != 0 && bits % 8 == 0 {
                self.table
                    .write
                    .bind(py)
                    .call1((&self.registers, offset, data, bits / 8))?;
                return Ok(());
            }
        }
        self.engine
            .call_method1(intern!(py, "_put_slow"), (offset, data))?;
        Ok(())
    }

    fn eval(&self, expr: &Bound<'py, PyAny>, depth: u8) -> PyResult<Bound<'py, PyAny>> {
        let py = expr.py();
        let t = self.table;
        let fallback = || {
            self.engine
                .call_method1(intern!(py, "_handle_vex_expr"), (expr,))
        };
        let result = if expr.is_exact_instance(t.rd_tmp.bind(py))
            || expr.is_exact_instance(t.data_tmp.bind(py))
        {
            let tmp = expr.getattr(intern!(py, "tmp"))?;
            let Ok(idx) = tmp.extract::<usize>() else {
                return fallback();
            };
            if idx >= self.temps.len() {
                return fallback();
            }
            let value = self.temps.get_item(idx)?;
            if value.is_none() {
                return fallback();
            }
            value
        } else if expr.is_exact_instance(t.literal.bind(py)) {
            let con = expr.getattr(intern!(py, "con"))?;
            let value = con.getattr(intern!(py, "value"))?;
            if !value.is_exact_instance_of::<PyInt>() {
                return fallback();
            }
            let literal = t
                .constant
                .bind(py)
                .call1((con.getattr(intern!(py, "type"))?, value))?;
            if literal.is_none() {
                return fallback();
            }
            literal
        } else if expr.is_exact_instance(t.get.bind(py)) {
            let offset = expr.getattr(intern!(py, "offset"))?;
            if !offset.ge(0)? {
                return fallback();
            }
            let size = t
                .reg_size
                .bind(py)
                .call1((expr.getattr(intern!(py, "ty"))?,))?;
            if size.is_none() {
                return fallback();
            }
            t.read.bind(py).call1((&self.registers, offset, size))?
        } else if depth < 32
            && (expr.is_exact_instance(t.binop.bind(py)) || expr.is_exact_instance(t.unop.bind(py)))
        {
            let bin = expr.is_exact_instance(t.binop.bind(py));
            let args = expr.getattr(intern!(py, "args"))?;
            let Ok(args) = args.cast_exact::<PyList>() else {
                return fallback();
            };
            if args.len() != if bin { 2 } else { 1 } {
                return fallback();
            }
            let op = expr.getattr(intern!(py, "op"))?;
            let Ok(name) = op.cast_exact::<PyString>() else {
                return fallback();
            };
            let name = name.to_str()?;
            let a = self.eval(&args.get_item(0)?, depth + 1)?;
            if bin {
                let b = self.eval(&args.get_item(1)?, depth + 1)?;
                if let Some(value) = binary(name, &a, &b) {
                    value.into_any()
                } else {
                    self.engine.call_method1(
                        intern!(py, "_perform_vex_expr_Op"),
                        (op, PyList::new(py, [a, b])?),
                    )?
                }
            } else if let Some(value) = unary(name, &a) {
                value.into_any()
            } else {
                self.engine.call_method1(
                    intern!(py, "_perform_vex_expr_Op"),
                    (op, PyList::new(py, [a])?),
                )?
            }
        } else {
            return fallback();
        };
        match self.after_expr {
            Some(after) => after.call1((expr, result)),
            None => Ok(result),
        }
    }
}
