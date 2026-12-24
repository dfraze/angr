//! Batch encoding of newly recovered Functions for SpillingFunctionDict.
//! The wire format is the same angr.protos.Function that FunctionParser
//! produces. Records with any other populated fields go through the parser.

use std::fmt::Write;

use prost::Message;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use rayon::prelude::*;

use super::{CoreRef, FuncName, FunctionCore, FunctionRows};
use crate::function_graph::{FunctionGraph, GraphEncoder};

/// The subset of angr/protos/function.proto populated by a fresh Function.
/// Keep optional presence, especially for a known non-returning function.
#[derive(Message)]
struct Recovered {
    #[prost(uint64, tag = "1")]
    ea: u64,
    #[prost(string, tag = "4")]
    name: String,
    #[prost(bool, tag = "7")]
    is_plt: bool,
    #[prost(bool, tag = "8")]
    is_syscall: bool,
    #[prost(bool, tag = "9")]
    is_simprocedure: bool,
    #[prost(bool, optional, tag = "10")]
    returning: Option<bool>,
    #[prost(string, tag = "11")]
    binary_name: String,
    #[prost(bool, tag = "14")]
    alignment: bool,
    #[prost(bool, tag = "15")]
    normalized: bool,
    #[prost(bytes = "vec", tag = "21")]
    info: Vec<u8>,
    #[prost(bool, tag = "25")]
    is_default_name: bool,
    #[prost(bool, tag = "26")]
    ran_cca: bool,
    #[prost(bytes = "vec", tag = "30")]
    graph_blob: Vec<u8>,
}

// Field zero is invalid in protobuf. This prefix is specific to
// temporary records. Imported or exported messages are always complete.
const MAGIC: &[u8; 4] = b"\0SP3";
const INLINE: u8 = u8::MAX;

/// A fresh build has few distinct pairs of binary name and serialized
/// metadata. Limit interning to a small sample, then freeze the table
/// for the lifetime of the store and any raw copies of it. Never hold
/// a reference to a Function, KB, loader, or Python metadata object.
#[pyclass(frozen, module = "angr.rustylib.function_core")]
#[derive(Default)]
pub(super) struct SpillTable {
    entries: std::sync::OnceLock<Vec<(String, Vec<u8>)>>,
}

#[pymethods]
impl SpillTable {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Most fresh records have the same immutable metadata. Resolve
    /// exceptions before borrowing graphs, since their serializer can
    /// publish a Python function or run arbitrary conversion code.
    #[pyo3(signature=(functions, default, overrides, metadata, rows=None))]
    fn _encode_initial<'py>(
        &self,
        functions: &Bound<'py, PyList>,
        default: &Bound<'py, PyBytes>,
        overrides: &Bound<'py, PyDict>,
        metadata: &Bound<'py, PyAny>,
        rows: Option<&Bound<'py, FunctionRows>>,
    ) -> PyResult<Vec<Option<Bound<'py, PyBytes>>>> {
        let mut infos = Vec::with_capacity(functions.len());
        for obj in functions.iter() {
            let private = if let Ok(core) = obj.cast_exact::<FunctionCore>() {
                Some(core.try_borrow()?.addr)
            } else if let Some(store) = rows
                && obj.is_exact_instance_of::<pyo3::types::PyInt>()
            {
                Some(store.try_borrow()?.address(obj.extract()?)?)
            } else {
                None
            };
            if let Some(addr) = private
                && (overrides.is_empty() || !overrides.contains(addr)?)
            {
                infos.push(Some(default.clone()));
            } else {
                infos.push(metadata.call1((obj,))?.extract()?);
            }
        }
        let store = rows.map(|s| s.try_borrow()).transpose()?;
        encode_functions(
            functions.py(),
            functions,
            infos,
            Some(self),
            store.as_deref(),
        )
    }

    fn read<'py>(&self, value: Bound<'py, PyBytes>) -> PyResult<Bound<'py, PyBytes>> {
        let Some(body) = value.as_bytes().strip_prefix(MAGIC) else {
            return Ok(value);
        };
        let invalid = || PyValueError::new_err("invalid function spill record");
        let (&key, body) = body.split_first().ok_or_else(invalid)?;
        let mut msg = Recovered::decode(body).map_err(|_| invalid())?;
        if key != INLINE {
            let (binary, info) = self
                .entries
                .get()
                .and_then(|t| t.get(key as usize))
                .ok_or_else(invalid)?;
            msg.name = format!("sub_{:x}", msg.ea);
            msg.binary_name.clone_from(binary);
            msg.info.clone_from(info);
        }
        GraphEncoder::expand_spill(&mut msg.graph_blob).map_err(|_| invalid())?;
        Ok(PyBytes::new(value.py(), &msg.encode_to_vec()))
    }
}

#[pyfunction(signature=(functions, infos, *, spill=None, rows=None))]
pub(super) fn encode_functions<'py>(
    py: Python<'py>,
    functions: &Bound<'py, PyList>,
    infos: Vec<Option<Bound<'py, PyBytes>>>,
    spill: Option<&SpillTable>,
    rows: Option<&FunctionRows>,
) -> PyResult<Vec<Option<Bound<'py, PyBytes>>>> {
    let count = functions.len();
    if count != infos.len() {
        return Err(PyValueError::new_err(
            "one info record required per function",
        ));
    }
    let mut records = Vec::with_capacity(count);
    let mut owners = Vec::with_capacity(count);
    for (i, (obj, info)) in functions.iter().zip(&infos).enumerate() {
        let Some(info) = info else { continue };
        let f = CoreRef::read(&obj, rows)?;
        if f.prototype_libname().is_some()
            || f.get_from_signature().is_some()
            || f.previous_names
                .as_ref()
                .is_some_and(|v| !v.bind(py).is_empty())
        {
            continue;
        }
        if f.graph.is_none() {
            continue;
        }
        // Borrow immutable bytes for the duration of encoding. The
        // owning Python handles stay here with the graph guards.
        records.push((i, info.as_bytes()));
        owners.push(f);
    }
    let graphs: Vec<_> = owners
        .iter()
        .map(|f| f.graph.as_ref().unwrap().read(py))
        .collect::<PyResult<_>>()?;
    // The borrow guards stay on this thread. Workers only see Rust data.
    let inputs: Vec<_> = records
        .into_iter()
        .zip(&owners)
        .zip(&graphs)
        .map(|(((i, info), f), graph)| (i, info, &**f, &**graph))
        .collect();
    let table = spill.map(|shared| {
        shared.entries.get_or_init(|| {
            let mut rows: Vec<(String, Vec<u8>)> = Vec::new();
            for &(_, info, f, _) in inputs.iter().take(1024) {
                let binary = f.binary_name().unwrap_or_default();
                if binary.len() + info.len() <= 2048
                    && !rows.iter().any(|(b, i)| i == info && b == binary)
                {
                    rows.push((binary.to_owned(), info.to_vec()));
                    if rows.len() == 16 {
                        break;
                    }
                }
            }
            rows
        })
    });
    // Keep the serialized messages of a chunk in one allocation. Only
    // create the individual Python bytes objects back on this thread.
    const CHUNK: usize = 128;
    type Input<'a> = (usize, &'a [u8], &'a FunctionCore, &'a FunctionGraph);
    let encode = |chunk: &[Input<'_>]| {
        let mut encoder = GraphEncoder::default();
        let mut msg = Recovered::default();
        let mut bytes = Vec::new();
        let mut ends = Vec::with_capacity(chunk.len());
        for (i, info, f, graph) in chunk {
            let key = if let Some(headers) = table
                && encoder.spill(graph, &mut msg.graph_blob)?
            {
                let key = if matches!(f.name, FuncName::Generated(addr) if addr == f.addr) {
                    let binary = f.binary_name().unwrap_or_default();
                    headers
                        .iter()
                        .position(|(b, i)| i.as_slice() == *info && b == binary)
                        .map_or(INLINE, |n| n as u8)
                } else {
                    INLINE
                };
                bytes.extend_from_slice(MAGIC);
                bytes.push(key);
                key
            } else {
                if table.is_none() {
                    encoder.encode(graph, &mut msg.graph_blob)?;
                }
                INLINE
            };
            msg.ea = f.addr;
            msg.name.clear();
            msg.binary_name.clear();
            msg.info.clear();
            if key == INLINE {
                match &f.name {
                    FuncName::Generated(addr) => write!(msg.name, "sub_{addr:x}").unwrap(),
                    FuncName::Text(name) => msg.name.push_str(name),
                }
                if let Some(name) = &f.binary_name {
                    msg.binary_name.push_str(name);
                }
                msg.info.extend_from_slice(info);
            }
            msg.is_plt = f.is_plt;
            msg.is_syscall = f.is_syscall;
            msg.is_simprocedure = f.is_simprocedure;
            msg.returning = f.returning;
            msg.alignment = f.is_alignment;
            msg.normalized = f.normalized;
            msg.is_default_name = f.is_default_name;
            msg.ran_cca = f.ran_cca;
            msg.encode(&mut bytes).expect("growable message buffer");
            ends.push((*i, bytes.len()));
        }
        Ok::<_, postcard::Error>((bytes, ends))
    };
    let chunks: Vec<_> = if inputs.len() >= 2 * CHUNK
        && let Some(pool) = crate::cfg::parallel::pool()
    {
        pool.install(|| inputs.par_chunks(CHUNK).map(encode).collect())
    } else {
        inputs.chunks(CHUNK).map(encode).collect()
    };
    let mut out = vec![None; count];
    for chunk in chunks {
        let (bytes, ends) =
            chunk.map_err(|e| PyValueError::new_err(format!("FunctionGraph.to_bytes: {e}")))?;
        let mut start = 0;
        for (i, end) in ends {
            out[i] = Some(PyBytes::new(py, &bytes[start..end]));
            start = end;
        }
    }
    Ok(out)
}
