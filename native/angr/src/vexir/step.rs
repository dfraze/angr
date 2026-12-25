//! Execute straight-line VEX statements on a private VM engine. Read the
//! current pyvex objects on every visit: Pushan rewrites blocks in place.
//! All live temps stay visible to the existing memory, exit and CCall handlers.

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PyString, PyTuple};

use super::registers;
use crate::claripy::prelude::{BV, Bool, ClaripyError, CoerceBV};

fn unconditional(guard: &Bound<'_, PyAny>) -> bool {
    guard.cast_exact::<Bool>().is_ok_and(|b| {
        let ast = &b.get().inner;
        ast.is_true() && ast.annotations().is_empty()
    })
}

type Scalar<'py> = Option<Result<Bound<'py, BV>, ClaripyError>>;

/// A rejected fast path and an ordinary Claripy failure both need the
/// operation-specific coercion and error policy of SimIROp. Don't suppress
/// Python exceptions raised by an allocation or a callback.
fn checked(value: Scalar<'_>) -> PyResult<Option<Bound<'_, BV>>> {
    match value {
        Some(Ok(bv)) => Ok(Some(bv)),
        Some(Err(err @ ClaripyError::PythonError(_))) => Err(err.into()),
        _ => Ok(None),
    }
}

/// The same scalar BV methods as SimIROp, including folding, annotations and
/// hash consing. If an operation needs coercion or resilience handling, give
/// the *values* to SimIROp instead of evaluating the operands a second time.
fn binary<'py>(name: &str, left: &Bound<'py, PyAny>, right: &Bound<'py, PyAny>) -> Scalar<'py> {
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
            // The widened shift count never leaves this operation.
            match y.extend_bits(width as u32 - 8, false) {
                Ok(wide) => CoerceBV::BV(wide),
                Err(err) => return Some(Err(err)),
            }
        }
    } else if y.size() == width {
        CoerceBV::BV(y.inner.clone())
    } else {
        return None;
    };
    Some(match kind {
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
    })
}

fn unary<'py>(name: &str, arg: &Bound<'py, PyAny>) -> Scalar<'py> {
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
        return Some(x.__invert__(py));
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
    Some(match kind {
        "" if out < width => x.Extract(py, out - 1, 0),
        "U" if out > width => x.zero_extend(py, out - width),
        "S" if out > width => x.sign_extend(py, out - width),
        _ => return None,
    })
}

/// One immutable dispatch table. In particular, it never retains a project,
/// a block, an engine or its state between calls.
#[pyclass(frozen, module = "angr.rustylib.vexir", name = "_VMExecutor")]
pub(super) struct Executor {
    register_types: registers::Types,
    wr_tmp: Py<PyAny>,
    put: Py<PyAny>,
    store: Py<PyAny>,
    bp_after: Py<PyAny>,
    imark: Py<PyAny>,
    rd_tmp: Py<PyAny>,
    data_tmp: Py<PyAny>,
    literal: Py<PyAny>,
    get: Py<PyAny>,
    binop: Py<PyAny>,
    unop: Py<PyAny>,
    load: Py<PyAny>,
    ccall: Py<PyAny>,
    ite: Py<PyAny>,
    irop: Py<PyAny>,
    builtin_operations: Py<PyDict>,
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
        let exprs = py.import("pyvex.expr")?;
        Ok(Self {
            register_types: registers::Types::new(py)?,
            wr_tmp: m.getattr("WrTmp")?.unbind(),
            put: m.getattr("Put")?.unbind(),
            store: py.import("pyvex.stmt")?.getattr("Store")?.unbind(),
            bp_after: m.getattr("SimInspector")?.getattr("BP_AFTER")?.unbind(),
            imark: m.getattr("IMark")?.unbind(),
            rd_tmp: m.getattr("RdTmp")?.unbind(),
            data_tmp: m.getattr("DataSensitiveRdTmp")?.unbind(),
            literal: m.getattr("Const")?.unbind(),
            get: m.getattr("Get")?.unbind(),
            binop: m.getattr("Binop")?.unbind(),
            unop: exprs.getattr("Unop")?.unbind(),
            load: exprs.getattr("Load")?.unbind(),
            ccall: exprs.getattr("CCall")?.unbind(),
            ite: exprs.getattr("ITE")?.unbind(),
            irop: m.getattr("irop")?.unbind(),
            builtin_operations: m
                .getattr("irop")?
                .getattr("_builtin_operations")?
                .cast_into::<PyDict>()?
                .unbind(),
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
        let registers = state.getattr(intern!(py, "registers"))?;
        let frame = Frame {
            table: self,
            engine,
            after_expr,
            temps: scratch
                .getattr(intern!(py, "temps"))?
                .cast_into::<PyList>()?,
            file: self.register_types.open(&registers)?,
            registers,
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
            let store = stmt.is_exact_instance(self.store.bind(py))
                && engine
                    .call_method1(intern!(py, "_prepare_native_store"), (&stmt,))?
                    .is_truthy()?;
            if !write_tmp && !store && !stmt.is_exact_instance(self.put.bind(py)) {
                if stmt.is_exact_instance(self.imark.bind(py))
                    && unconditional(&frame.scratch.getattr(intern!(py, "guard"))?)
                {
                    frame.mark(&stmt, idx, &state)?;
                    continue;
                }
                engine.call_method1(intern!(py, "_handle_vex_stmt"), (&stmt,))?;
                continue;
            }
            frame.scratch.setattr(intern!(py, "stmt_idx"), idx)?;
            let result = if store {
                frame.store(&stmt)
            } else {
                frame.assign(&stmt, write_tmp)
            };
            if let Err(err) = result
                && (!err.is_instance(py, self.sim_error.bind(py))
                    || engine
                        .call_method1(intern!(py, "_check_errored_stmt"), (&stmt,))?
                        .is(self.raiseme.bind(py)))
            {
                return Err(err);
            }
            if store
                && state
                    .getattr(intern!(py, "supports_inspect"))?
                    .is_truthy()?
            {
                state.call_method1(
                    intern!(py, "_inspect"),
                    (intern!(py, "statement"), self.bp_after.bind(py)),
                )?;
            }
        }
        Ok(())
    }

    /// Commit the one concrete, unguarded default exit. The caller rules out
    /// actions, breakpoints, simplification, callstack and fork processing.
    /// All rejection checks precede the first change to the state.
    fn finish<'py>(
        &self,
        engine: &Bound<'py, PyAny>,
        target: &Bound<'py, PyAny>,
        jumpkind: &Bound<'py, PyAny>,
        ip: (usize, usize),
    ) -> PyResult<bool> {
        let py = engine.py();
        let (offset, size) = ip;
        let Ok(value) = target.cast_exact::<BV>() else {
            return Ok(false);
        };
        if value.get().inner.symbolic()
            || size == 0
            || size.checked_mul(8) != Some(value.get().size())
        {
            return Ok(false);
        }
        let state = engine.getattr(intern!(py, "state"))?;
        let scratch = state.getattr(intern!(py, "scratch"))?;
        let guard = scratch.getattr(intern!(py, "guard"))?;
        if !unconditional(&guard) {
            return Ok(false);
        }
        let out = engine.getattr(intern!(py, "successors"))?;
        let history = state.getattr(intern!(py, "history"))?;
        let addr = scratch.getattr(intern!(py, "ins_addr"))?;
        let inspect = state
            .getattr(intern!(py, "supports_inspect"))?
            .is_truthy()?;
        let inspector = if inspect {
            let inspector = state.getattr(intern!(py, "inspect"))?;
            if inspector
                .getattr(intern!(py, "action_attrs_set"))?
                .is_truthy()?
            {
                return Ok(false);
            }
            let attrs = inspector.getattr(intern!(py, "attrs"))?;
            // No callback can override these events. Publish the same fields
            // for anyone retaining the old InspectAttrs across downsize().
            attrs.setattr(intern!(py, "exit_target"), target)?;
            attrs.setattr(intern!(py, "exit_guard"), &guard)?;
            attrs.setattr(intern!(py, "exit_jumpkind"), jumpkind)?;
            Some((inspector, attrs))
        } else {
            None
        };
        scratch.setattr(intern!(py, "target"), target)?;
        history.setattr(intern!(py, "jumpkind"), jumpkind)?;
        history.setattr(intern!(py, "jump_target"), target)?;
        history.setattr(intern!(py, "jump_guard"), guard)?;
        scratch.setattr(intern!(py, "source"), out.getattr(intern!(py, "addr"))?)?;
        scratch.setattr(
            intern!(py, "exit_stmt_idx"),
            engine.getattr(intern!(py, "stmt_idx"))?,
        )?;
        scratch.setattr(intern!(py, "exit_ins_addr"), &addr)?;
        history.setattr(intern!(py, "jump_source"), addr)?;
        if let Some((_, attrs)) = &inspector {
            attrs.setattr(intern!(py, "reg_write_offset"), offset)?;
            attrs.setattr(intern!(py, "reg_write_length"), size)?;
            attrs.setattr(intern!(py, "reg_write_expr"), target)?;
            attrs.setattr(intern!(py, "reg_write_condition"), py.None())?;
            attrs.setattr(intern!(py, "reg_write_endness"), py.None())?;
        }
        let registers = state.getattr(intern!(py, "registers"))?;
        let file = self.register_types.open(&registers)?;
        self.write_register(
            &registers,
            file.as_ref(),
            offset.into_pyobject(py)?.as_any(),
            value,
            size,
        )?;
        out.getattr(intern!(py, "all_successors"))?
            .cast::<PyList>()?
            .append(&state)?;
        // A concrete, true guard can still have an unsatisfiable input state.
        if state
            .call_method0(intern!(py, "satisfiable"))?
            .is_truthy()?
        {
            out.getattr(intern!(py, "successors"))?
                .cast::<PyList>()?
                .append(&state)?;
            out.getattr(intern!(py, "flat_successors"))?
                .cast::<PyList>()?
                .append(&state)?;
        } else {
            out.getattr(intern!(py, "unsat_successors"))?
                .cast::<PyList>()?
                .append(&state)?;
        }
        if let Some((inspector, _)) = inspector {
            inspector.call_method0(intern!(py, "downsize"))?;
        }
        Ok(true)
    }
}

impl Executor {
    /// A Put and a concrete IP update commit exactly the same memory object.
    fn write_register<'py>(
        &self,
        registers: &Bound<'py, PyAny>,
        file: Option<&registers::Registers<'_, 'py>>,
        offset: &Bound<'py, PyAny>,
        data: &Bound<'py, BV>,
        size: usize,
    ) -> PyResult<()> {
        if let Some(file) = file
            && file.write(offset, data, size)?
        {
            return Ok(());
        }
        self.write
            .bind(registers.py())
            .call1((registers, offset, data, size))?;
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
    file: Option<registers::Registers<'a, 'py>>,
}

impl<'py> Frame<'_, 'py> {
    /// The guard is known true. Delay-slot early exits still use HeavyVEXMixin.
    fn mark(
        &self,
        stmt: &Bound<'py, PyAny>,
        idx: usize,
        state: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        let py = stmt.py();
        self.scratch.setattr(intern!(py, "stmt_idx"), idx)?;
        let addr = stmt
            .getattr(intern!(py, "addr"))?
            .add(stmt.getattr(intern!(py, "delta"))?)?;
        self.scratch.setattr(intern!(py, "ins_addr"), &addr)?;
        let count = intern!(py, "num_insns");
        self.scratch
            .setattr(count, self.scratch.getattr(count)?.add(1)?)?;
        self.engine
            .getattr(intern!(py, "successors"))?
            .getattr(intern!(py, "artifacts"))?
            .get_item(intern!(py, "insn_addrs"))?
            .cast::<PyList>()?
            .append(addr)?;
        let history = state.getattr(intern!(py, "history"))?;
        let recent = intern!(py, "recent_instruction_count");
        history.setattr(recent, history.getattr(recent)?.add(1)?)
    }

    fn store(&self, stmt: &Bound<'py, PyAny>) -> PyResult<()> {
        let py = stmt.py();
        // A load in the address can affect evaluation of the stored value.
        let addr = self.eval(&stmt.getattr(intern!(py, "addr"))?, 0)?;
        let data = self.eval(&stmt.getattr(intern!(py, "data"))?, 0)?;
        self.engine
            .call_method1(intern!(py, "_native_store"), (stmt, addr, data))?;
        Ok(())
    }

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
                return self.table.write_register(
                    &self.registers,
                    self.file.as_ref(),
                    &offset,
                    value,
                    bits / 8,
                );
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
            if let Some(file) = &self.file
                && let Some(value) = file.read(&offset, size.extract()?)?
            {
                value
            } else {
                t.read.bind(py).call1((&self.registers, offset, size))?
            }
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
            // Registration alone is insufficient. An application can replace
            // an operator or the entire mapping, even between block visits.
            // Defer before any reads so the handler sees the original operands.
            let Some(builtin) = t.builtin_operations.bind(py).get_item(name)? else {
                return fallback();
            };
            let operations = t.irop.bind(py).getattr(intern!(py, "operations"))?;
            let Ok(operations) = operations.cast_exact::<PyDict>() else {
                return fallback();
            };
            if !operations.get_item(name)?.is_some_and(|op| op.is(&builtin)) {
                return fallback();
            }
            let name = name.to_str()?;
            let a = self.eval(&args.get_item(0)?, depth + 1)?;
            if bin {
                let b = self.eval(&args.get_item(1)?, depth + 1)?;
                if let Some(value) = checked(binary(name, &a, &b))? {
                    value.into_any()
                } else {
                    self.engine.call_method1(
                        intern!(py, "_perform_vex_expr_Op"),
                        (op, PyList::new(py, [a, b])?),
                    )?
                }
            } else if let Some(value) = checked(unary(name, &a))? {
                value.into_any()
            } else {
                self.engine.call_method1(
                    intern!(py, "_perform_vex_expr_Op"),
                    (op, PyList::new(py, [a])?),
                )?
            }
        } else if depth < 32 && expr.is_exact_instance(t.load.bind(py)) {
            // Evaluate the address here. The engine still owns address
            // resolution, inspection, memory and per-load postprocessing.
            let addr = self.eval(&expr.getattr(intern!(py, "addr"))?, depth + 1)?;
            self.engine
                .call_method1(intern!(py, "_native_load"), (expr, addr))?
        } else if depth < 32 && expr.is_exact_instance(t.ccall.bind(py)) {
            // Preserve Python's evaluation order. The architecture helper,
            // option checks and error policy stay in the engine.
            let name = expr
                .getattr(intern!(py, "cee"))?
                .getattr(intern!(py, "name"))?;
            let ty = expr.getattr(intern!(py, "retty"))?;
            let args = expr.getattr(intern!(py, "args"))?;
            let Ok(args) = args.cast_exact::<PyTuple>() else {
                return fallback();
            };
            let values = PyList::empty(py);
            for arg in args {
                values.append(self.eval(&arg, depth + 1)?)?;
            }
            self.engine
                .call_method1(intern!(py, "_perform_vex_expr_CCall"), (name, ty, values))?
        } else if depth < 32 && expr.is_exact_instance(t.ite.bind(py)) {
            // VEX evaluates both arms, even for a concrete predicate.
            let cond = self.eval(&expr.getattr(intern!(py, "cond"))?, depth + 1)?;
            let yes = self.eval(&expr.getattr(intern!(py, "iftrue"))?, depth + 1)?;
            let no = self.eval(&expr.getattr(intern!(py, "iffalse"))?, depth + 1)?;
            self.engine
                .call_method1(intern!(py, "_perform_vex_expr_ITE"), (cond, yes, no))?
        } else {
            return fallback();
        };
        match self.after_expr {
            Some(after) => after.call1((expr, result)),
            None => Ok(result),
        }
    }
}
