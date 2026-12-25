//! Block-local syntactic liveness for Pushan. Only numeric read/write
//! effects leave the Python thread. Unknown IR falls back one block at a time.

use pyo3::exceptions::{
    PyAttributeError, PyIndexError, PyOverflowError, PyTypeError, PyValueError,
};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

#[derive(Clone, Copy)]
enum Access {
    Tmp(u32),
    Register(u32, u32), // half-open byte range
}

#[derive(Default)]
struct Effects {
    write: Option<Access>,
    reads: SmallVec<[Access; 2]>,
    store: bool,
    non_flat: bool,
}

// Indices to remove, and whether the surviving body satisfies the
// all_assignments_live rules. Python still checks the exit and project hooks.
type Plan = (Vec<usize>, bool);

// The last row represents the default exit. In SSA order, a single
// backwards sweep sees all uses still live before deciding whether to
// remove their definition. Discarding a row also discards its reads.
fn eliminate(rows: &[Effects], sp: (u32, u32)) -> Option<Plan> {
    let mut seen = FxHashSet::default();
    let mut needed = FxHashSet::default();
    let mut covered = FxHashSet::default();
    let mut dead = Vec::new();
    let mut flat = true;
    let mut stored = false;
    // Distinguish bytes covered for elimination from bytes that must be
    // live at the exit. A stack-pointer write is always kept, but it can
    // still prevent us from proving an earlier write live.
    let mut live_regs = FxHashSet::default();
    for (i, row) in rows.iter().enumerate().rev() {
        let discard = match row.write {
            Some(Access::Tmp(t)) => {
                if !seen.insert(t) {
                    return None;
                }
                !needed.remove(&t)
            }
            Some(Access::Register(lo, hi)) if lo < sp.1 && sp.0 < hi => {
                for byte in lo..hi {
                    covered.remove(&byte);
                }
                false
            }
            Some(Access::Register(lo, hi)) => {
                let redundant = (lo..hi).all(|byte| covered.contains(&byte));
                if !redundant {
                    covered.extend(lo..hi);
                }
                redundant
            }
            None => false,
        };
        if discard {
            dead.push(i);
        } else if flat {
            flat = !(row.non_flat || row.store && stored);
            stored |= row.store;
            if let Some(Access::Register(lo, hi)) = row.write {
                flat &= (lo..hi).all(|byte| live_regs.insert(byte));
            }
        }
        for &read in &row.reads {
            match read {
                // Check even discarded reads. A forward reference (including
                // a self-reference) invalidates the SSA sweep for this block.
                Access::Tmp(t) if seen.contains(&t) => return None,
                Access::Tmp(t) if !discard => {
                    needed.insert(t);
                }
                Access::Register(lo, hi) if !discard => {
                    for byte in lo..hi {
                        covered.remove(&byte);
                        if flat {
                            live_regs.remove(&byte);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    Some((dead, flat && needed.is_empty()))
}

#[derive(Clone, Copy)]
enum Kind {
    Empty,
    WrTmp,
    Put,
    Store,
    Exit,
    AbiHint,
    Const,
    RdTmp,
    TargetTmp,
    WideArgs,
    Get,
    Load,
    Args,
    Ite,
}

/// Accept only known concrete classes. In particular, Dirty, PutI and GetI
/// require the full guest-state barrier handling of the Python scanner.
struct Reader<'py> {
    types: FxHashMap<usize, (Bound<'py, PyAny>, Kind)>,
}

fn unsupported() -> PyErr {
    PyTypeError::new_err("unsupported block for native liveness")
}

impl<'py> Reader<'py> {
    fn new(py: Python<'py>) -> PyResult<Self> {
        let mut types = FxHashMap::default();
        let mut register = |module: &str, entries: &[(&str, Kind)]| -> PyResult<()> {
            let module = py.import(module)?;
            for &(name, kind) in entries {
                let class = module.getattr(name)?;
                types.insert(class.as_ptr() as usize, (class, kind));
            }
            Ok(())
        };
        register(
            "pyvex.stmt",
            &[
                ("IMark", Kind::Empty),
                ("NoOp", Kind::Empty),
                ("WrTmp", Kind::WrTmp),
                ("Put", Kind::Put),
                ("Store", Kind::Store),
                ("Exit", Kind::Exit),
                ("AbiHint", Kind::AbiHint),
            ],
        )?;
        register(
            "pyvex.expr",
            &[
                ("Const", Kind::Const),
                ("RdTmp", Kind::RdTmp),
                ("Get", Kind::Get),
                ("Load", Kind::Load),
                ("Unop", Kind::Args),
                ("Binop", Kind::Args),
                ("Triop", Kind::WideArgs),
                ("Qop", Kind::WideArgs),
                ("CCall", Kind::Args),
                ("ITE", Kind::Ite),
            ],
        )?;
        register(
            "angr.engines.vex.data_sensitive",
            &[("DataSensitiveRdTmp", Kind::TargetTmp)],
        )?;
        Ok(Self { types })
    }

    fn kind(&self, obj: &Bound<'py, PyAny>) -> PyResult<Kind> {
        Ok(self
            .types
            .get(&(obj.get_type_ptr() as usize))
            .ok_or_else(unsupported)?
            .1)
    }

    fn register(
        offset: &Bound<'py, PyAny>,
        data: &Bound<'py, PyAny>,
        tyenv: &Bound<'py, PyAny>,
    ) -> PyResult<Access> {
        let lo = offset
            .getattr(intern!(data.py(), "offset"))?
            .extract::<u32>()?;
        let bits = data
            .call_method1(intern!(data.py(), "result_size"), (tyenv,))?
            .extract::<u32>()?;
        // Bound the amount of per-byte work even on malformed inputs.
        if bits > 4096 || !bits.is_multiple_of(8) || bits == 0 {
            return Err(unsupported());
        }
        Ok(Access::Register(
            lo,
            lo.checked_add(bits / 8).ok_or_else(unsupported)?,
        ))
    }

    fn read(
        &self,
        expr: &Bound<'py, PyAny>,
        tyenv: &Bound<'py, PyAny>,
        row: &mut Effects,
        depth: usize,
    ) -> PyResult<()> {
        if depth > 64 {
            return Err(unsupported());
        }
        let py = expr.py();
        let kind = self.kind(expr)?;
        // Nested operands must be ordinary RdTmp or Const. The original
        // live-out proof handles unary, binary and CCall arguments only.
        row.non_flat |= (depth != 0 && !matches!(kind, Kind::RdTmp | Kind::Const))
            || matches!(kind, Kind::TargetTmp | Kind::WideArgs);
        match kind {
            Kind::Const => {}
            Kind::RdTmp | Kind::TargetTmp => row
                .reads
                .push(Access::Tmp(expr.getattr(intern!(py, "tmp"))?.extract()?)),
            Kind::Get => row.reads.push(Self::register(expr, expr, tyenv)?),
            Kind::Load => self.read(&expr.getattr(intern!(py, "addr"))?, tyenv, row, depth + 1)?,
            Kind::Ite => {
                for field in ["cond", "iftrue", "iffalse"] {
                    self.read(&expr.getattr(field)?, tyenv, row, depth + 1)?;
                }
            }
            Kind::Args | Kind::WideArgs => {
                let args = expr.getattr(intern!(py, "args"))?;
                if let Ok(args) = args.cast_exact::<PyList>() {
                    for arg in args.iter() {
                        self.read(&arg, tyenv, row, depth + 1)?;
                    }
                } else {
                    for arg in args
                        .cast_exact::<PyTuple>()
                        .map_err(|_| unsupported())?
                        .iter()
                    {
                        self.read(&arg, tyenv, row, depth + 1)?;
                    }
                }
            }
            _ => return Err(unsupported()),
        }
        Ok(())
    }

    fn project(&self, block: &Bound<'py, PyAny>) -> PyResult<Vec<Effects>> {
        let py = block.py();
        let tyenv = block.getattr(intern!(py, "tyenv"))?;
        let statements = block.getattr(intern!(py, "statements"))?;
        let statements = statements
            .cast_exact::<PyList>()
            .map_err(|_| unsupported())?;
        let mut rows = Vec::with_capacity(statements.len() + 1);
        for stmt in statements.iter() {
            let mut row = Effects::default();
            match self.kind(&stmt)? {
                Kind::Empty => {}
                Kind::WrTmp => {
                    row.write = Some(Access::Tmp(stmt.getattr(intern!(py, "tmp"))?.extract()?));
                    self.read(&stmt.getattr(intern!(py, "data"))?, &tyenv, &mut row, 0)?;
                }
                Kind::Put => {
                    let data = stmt.getattr(intern!(py, "data"))?;
                    self.read(&data, &tyenv, &mut row, 0)?;
                    row.write = Some(Self::register(&stmt, &data, &tyenv)?);
                }
                Kind::Store => {
                    row.store = true;
                    self.read(&stmt.getattr(intern!(py, "addr"))?, &tyenv, &mut row, 1)?;
                    self.read(&stmt.getattr(intern!(py, "data"))?, &tyenv, &mut row, 0)?;
                }
                Kind::Exit => {
                    self.read(&stmt.getattr(intern!(py, "guard"))?, &tyenv, &mut row, 1)?
                }
                Kind::AbiHint => {
                    row.non_flat = true;
                    self.read(&stmt.getattr(intern!(py, "base"))?, &tyenv, &mut row, 0)?;
                    self.read(&stmt.getattr(intern!(py, "nia"))?, &tyenv, &mut row, 0)?;
                }
                _ => return Err(unsupported()),
            }
            rows.push(row);
        }
        let mut exit = Effects::default();
        let next = block.getattr(intern!(py, "next"))?;
        if !next.is_none() {
            self.read(&next, &tyenv, &mut exit, 0)?;
            // The default exit is the one site at which a data-sensitive
            // temporary is a supported live-out read.
            exit.non_flat = !matches!(self.kind(&next)?, Kind::TargetTmp | Kind::Const);
        }
        rows.push(exit);
        Ok(rows)
    }
}

#[pyfunction]
pub(super) fn syntactically_dead_batch(
    py: Python<'_>,
    blocks: Vec<Bound<'_, PyAny>>,
    sp_offset: u32,
    sp_size: u32,
) -> PyResult<Vec<Option<Plan>>> {
    let Some(hi) = sp_offset.checked_add(sp_size) else {
        return Ok(vec![None; blocks.len()]);
    };
    let reader = Reader::new(py)?;
    let mut rows = Vec::with_capacity(blocks.len());
    for block in &blocks {
        rows.push(match reader.project(block) {
            Ok(r) => Some(r),
            Err(e)
                if e.is_instance_of::<PyTypeError>(py)
                    || e.is_instance_of::<PyValueError>(py)
                    || e.is_instance_of::<PyOverflowError>(py)
                    || e.is_instance_of::<PyAttributeError>(py)
                    || e.is_instance_of::<PyIndexError>(py) =>
            {
                None
            }
            Err(e) => return Err(e),
        });
    }
    let n = rows.iter().flatten().map(Vec::len).sum::<usize>();
    Ok(py.detach(move || {
        let solve = |row: Option<Vec<Effects>>| eliminate(&row?, (sp_offset, hi));
        if rows.len() >= 2
            && n >= 2048
            && let Some(pool) = crate::cfg::parallel::pool()
        {
            pool.install(|| rows.into_par_iter().map(solve).collect())
        } else {
            rows.into_iter().map(solve).collect()
        }
    }))
}
