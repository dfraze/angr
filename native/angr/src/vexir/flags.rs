//! Concrete x86 status words and a per-engine cache of pure flag expressions.
//! Selectors must be literal: symbolic selectors can request a fresh state-specific flag.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyTuple};
use smallvec::SmallVec;

use crate::claripy::prelude::{
    AstFactory, AstOp, AstRef, BV, BitVec, ClaripyError, GLOBAL_CONTEXT,
};

const SLOTS: usize = 1024;

/// Match the low-to-high sequence of Extract and XOR operations in
/// calc_paritybit, keeping each intermediate in the native AST arena.
#[pyfunction]
pub(super) fn _flag_parity<'py>(
    value: &Bound<'py, PyAny>,
) -> Result<Option<Bound<'py, BV>>, ClaripyError> {
    let Ok(bits) = value.cast_exact::<BV>() else {
        return Ok(None);
    };
    let arg = bits.get();
    if !(1..=64).contains(&arg.size()) || !arg.inner.annotations().is_empty() {
        return Ok(None);
    }
    let ctx = &GLOBAL_CONTEXT;
    let result = if let AstOp::BVV(n) = arg.inner.op() {
        let Some(n) = n.to_u64() else {
            return Ok(None);
        };
        let even = n.count_ones().is_multiple_of(2);
        ctx.bvv(BitVec::from((u64::from(even), 1)))?
    } else {
        let mut parity = ctx.bvv(BitVec::from((1, 1)))?;
        for i in 0..arg.size() as u32 {
            let bit = ctx.extract(&arg.inner, i, i)?.simplify_ext(true, true)?;
            parity = ctx.xor2(&parity, &bit)?.simplify_ext(true, true)?;
        }
        parity
    };
    Ok(Some(BV::new(value.py(), &result)?))
}

/// Keep the exact grouping of symbolic Concat operations. Combining the
/// operands into a single Concat can change the shape of the simplified AST.
#[pyfunction]
pub(super) fn _pack_flags<'py>(
    width: u32,
    flags: &Bound<'py, PyList>,
) -> Result<Option<Bound<'py, BV>>, ClaripyError> {
    if !(1..=64).contains(&width) || flags.len() > width as usize {
        return Ok(None);
    }
    let mut fields = SmallVec::<[(u32, AstRef<'static>); 6]>::new();
    let mut word = Some(0_u64);
    let mut cursor = width;
    for pair in flags {
        let Ok(pair) = pair.cast_exact::<PyTuple>() else {
            return Ok(None);
        };
        if pair.len() != 2 {
            return Ok(None);
        }
        let index = pair.get_item(0)?;
        let bit = pair.get_item(1)?;
        let (Ok(index), Ok(bit)) = (index.cast_exact::<PyInt>(), bit.cast_exact::<BV>()) else {
            return Ok(None);
        };
        let Ok(offset) = index.extract::<u32>() else {
            return Ok(None);
        };
        let bit = bit.get();
        if offset >= cursor || bit.size() != 1 || !bit.inner.annotations().is_empty() {
            return Ok(None);
        }
        if let AstOp::BVV(n) = bit.inner.op() {
            word = word.zip(n.to_u64()).map(|(v, x)| v | (x << offset));
        } else {
            word = None;
        }
        fields.push((cursor - 1 - offset, bit.inner.clone()));
        cursor = offset;
    }
    let ctx = &GLOBAL_CONTEXT;
    let result = if let Some(n) = word {
        ctx.bvv(BitVec::from((n, width)))?
    } else {
        let zero = |bits| ctx.bvv(BitVec::from((0, bits)));
        let mut result = zero(0)?;
        for (gap, bit) in fields {
            result = ctx
                .concat([result, zero(gap)?, bit])?
                .simplify_ext(true, true)?;
        }
        ctx.concat([result, zero(cursor)?])?
            .simplify_ext(true, true)?
    };
    Ok(Some(BV::new(flags.py(), &result)?))
}

fn literal(value: &Bound<'_, PyAny>) -> Option<(u64, u32)> {
    let ast = &value.cast_exact::<BV>().ok()?.get().inner;
    if let AstOp::BVV(n) = ast.op()
        && ast.annotations().is_empty()
    {
        return Some((n.to_u64()?, n.len()));
    }
    None
}

/// VEX supplies the original inputs for addition and subtraction. For the
/// other operations the first argument already contains the result.
fn status(op: &str, width: u32, left: u64, right: u64) -> Option<u16> {
    if !matches!(width, 8 | 16 | 32 | 64) {
        return None;
    }
    let sign = 1_u64 << (width - 1);
    let mask = sign | (sign - 1);
    let a = left & mask;
    let b = right & mask;
    let (result, carry, aux, overflow) = match op {
        "LOGIC" => (a, false, false, false),
        "ADD" | "SUB" => {
            let (result, carry, signs) = if op == "ADD" {
                let result = a.wrapping_add(b) & mask;
                (result, result < a, !(a ^ b))
            } else {
                (a.wrapping_sub(b) & mask, a < b, a ^ b)
            };
            let aux = (result ^ a ^ b) & 0x10 != 0;
            let overflow = signs & (a ^ result) & sign != 0;
            (result, carry, aux, overflow)
        }
        "INC" | "DEC" => {
            // Carry is preserved. Auxiliary carry records a low-nibble wrap.
            let (aux, overflow) = if op == "INC" {
                (a & 15 == 0, a == sign)
            } else {
                (a & 15 == 15, a == sign - 1)
            };
            (a, b & 1 != 0, aux, overflow)
        }
        "SHL" | "SHR" => {
            // b is the value immediately before the last shift.
            let carry = if op == "SHL" {
                b & sign != 0
            } else {
                b & 1 != 0
            };
            (a, carry, false, (a ^ b) & sign != 0)
        }
        _ => return None,
    };
    let parity = (result as u8).count_ones() & 1 == 0;
    Some(
        u16::from(carry)
            | u16::from(parity) << 2
            | u16::from(aux) << 4
            | u16::from(result == 0) << 6
            | u16::from(result & sign != 0) << 7
            | u16::from(overflow) << 11,
    )
}

/// The individual flag actions receive already sliced operands.
#[pyfunction]
pub(super) fn _literal_flag_word(
    op: &str,
    width: u32,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
) -> Option<u16> {
    let (a, bits) = literal(left)?;
    if width != bits {
        return None;
    }
    let b = if op == "LOGIC" {
        0
    } else {
        let (value, bits) = literal(right)?;
        if bits == 0 || (bits != width && !matches!(op, "INC" | "DEC")) {
            return None;
        }
        value
    };
    status(op, width, a, b)
}

/// For a full VEX helper call we can also fold the low-bit extracts.
/// Defer to the original operation for unusual widths and annotations.
#[pyfunction]
pub(super) fn _vex_flag_word(
    name: &str,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    previous: &Bound<'_, PyAny>,
) -> Option<u16> {
    let (a, bits) = literal(left)?;
    let (b, rb) = literal(right)?;
    let (prior, pb) = literal(previous)?;
    if !matches!(bits, 32 | 64) || rb != bits || pb != bits {
        return None;
    }
    let code = name.strip_prefix("G_CC_OP_")?;
    let width = match code.as_bytes().last()? {
        b'B' => 8,
        b'W' => 16,
        b'L' => 32,
        b'Q' if bits == 64 => 64,
        _ => return None,
    };
    let op = &code[..code.len() - 1];
    let rhs = if matches!(op, "INC" | "DEC") {
        prior
    } else {
        b
    };
    status(op, width, a, rhs)
}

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

#[cfg(test)]
mod tests {
    use super::status;

    #[test]
    fn byte_arithmetic_matches_signed_and_unsigned_overflow() {
        for a in 0..=u8::MAX {
            for b in 0..=u8::MAX {
                for (op, (value, carry), (_, overflow), auxiliary) in [
                    (
                        "ADD",
                        a.overflowing_add(b),
                        (a as i8).overflowing_add(b as i8),
                        (a & 15) + (b & 15) > 15,
                    ),
                    (
                        "SUB",
                        a.overflowing_sub(b),
                        (a as i8).overflowing_sub(b as i8),
                        (a & 15) < (b & 15),
                    ),
                ] {
                    let flags = status(op, 8, u64::from(a), u64::from(b)).unwrap();
                    assert_eq!(flags & 1 != 0, carry);
                    assert_eq!(flags & 4 != 0, value.count_ones().is_multiple_of(2));
                    assert_eq!(flags & 16 != 0, auxiliary);
                    assert_eq!(flags & 64 != 0, value == 0);
                    assert_eq!(flags & 128 != 0, (value as i8) < 0);
                    assert_eq!(flags & 2048 != 0, overflow);
                }
            }
        }
    }
}
