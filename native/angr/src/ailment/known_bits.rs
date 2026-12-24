//! Compute masks of known zero and one bits on native AIL binary trees.
//! Other expression kinds are evaluated by the caller, at their original
//! depth and in the original order. In particular, resolving a variable
//! still uses the graph and statement at which it is read.

use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::ail_expr::{AilExpression, ExprInner};
use super::const_value::ConstValue;
use super::ops::AilBinaryOp as Op;

pub(super) type Masks = (BigInt, BigInt);

fn mask(bits: u32) -> BigInt {
    (BigInt::one() << bits) - 1
}

fn literal(value: &ConstValue) -> Option<BigInt> {
    match value {
        ConstValue::Int(v) => Some(BigInt::from(*v)),
        ConstValue::BigInt(v) => Some(v.clone()),
        ConstValue::Float(_) => None,
    }
}

pub(super) fn evaluate(
    expr: &AilExpression,
    depth: u32,
    max_depth: u32,
    visit: &impl Fn(&AilExpression, u32) -> PyResult<Masks>,
) -> PyResult<Masks> {
    if depth > max_depth {
        return Ok(Masks::default());
    }
    let bits = expr.header.bits;
    let (op, left, right) = match &expr.inner {
        ExprInner::Const { value } => {
            let Some(value) = literal(value) else {
                return Ok(Masks::default());
            };
            let full = mask(bits);
            let ones = value & &full;
            return Ok((full ^ &ones, ones));
        }
        ExprInner::Register { .. } => return Ok(Masks::default()),
        ExprInner::BinaryOp {
            op,
            operands,
            vector_count,
            ..
        } => {
            if vector_count.unwrap_or_default() != 0 {
                return Ok(Masks::default());
            }
            (*op, &*operands[0], &*operands[1])
        }
        _ => return visit(expr, depth),
    };
    let child = |e| evaluate(e, depth + 1, max_depth, visit);
    let lb = left.header.bits;
    let rb = right.header.bits;
    match op {
        Op::Concat => {
            let (az, ao) = child(left)?;
            let (bz, bo) = child(right)?;
            Ok(((az << rb) | bz, (ao << rb) | bo))
        }
        Op::CmpEQ | Op::CmpNE if bits == 1 && lb == rb => {
            let (az, ao) = child(left)?;
            let (bz, bo) = child(right)?;
            let different = !(&az & &bo).is_zero() || !(&ao & &bz).is_zero();
            if !different {
                let full = mask(lb);
                if (az | ao) != full || (bz | bo) != full {
                    return Ok(Masks::default());
                }
            }
            let result = different == (op == Op::CmpNE);
            Ok((BigInt::from(!result), BigInt::from(result)))
        }
        Op::And | Op::Or | Op::Xor | Op::Add if lb == bits && rb == bits => {
            let (az, ao) = child(left)?;
            let (bz, bo) = child(right)?;
            match op {
                Op::And => Ok((az | bz, ao & bo)),
                Op::Xor => {
                    let known = (az | &ao) & (bz | &bo);
                    let diff = ao ^ bo;
                    Ok((&known & !&diff, known & diff))
                }
                _ => {
                    // Addition is equivalent to OR only if there can be no carry.
                    if op == Op::Add {
                        let full = mask(bits);
                        if ((&az | &bz) & &full) != full {
                            return Ok(Masks::default());
                        }
                    }
                    Ok((az & bz, ao | bo))
                }
            }
        }
        Op::Shl | Op::Shr | Op::Mul if lb == bits => {
            let ExprInner::Const { value } = &right.inner else {
                return Ok(Masks::default());
            };
            let Some(n) = literal(value) else {
                return Ok(Masks::default());
            };
            let amount = if op == Op::Mul {
                // Multiplication by a positive power of two is a left shift.
                if !n.is_positive() || n.trailing_zeros() != Some(n.bits() - 1) {
                    return Ok(Masks::default());
                }
                n.bits() - 1
            } else if n.is_negative() {
                child(left)?;
                return Err(PyValueError::new_err("negative shift count"));
            } else {
                n.to_u64().unwrap_or(u64::MAX)
            };
            if amount >= u64::from(bits) {
                return Ok(Masks::default());
            }
            let (zeros, ones) = child(left)?;
            let full = mask(bits);
            if op == Op::Shr {
                let high = &full ^ (&full >> amount);
                return Ok(((zeros >> amount) | high, ones >> amount));
            }
            let low = mask(amount as u32);
            Ok((((zeros << amount) | low) & &full, (ones << amount) & full))
        }
        _ => Ok(Masks::default()),
    }
}
