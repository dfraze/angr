//! Look for distinct witnesses in a single bottom-up walk. Each lane assigns
//! every free variable a fixed value. The caller has already established
//! that those variables are unconstrained. Only a proved bound or an
//! exclusion check can make a partial set of samples conclusive.

use crate::{algorithms::walk, cache::GenericCache, prelude::*};

const LANES: usize = super::COMPLETION_PATTERNS as usize;
type Samples = [u64; LANES];

pub(super) fn word(pattern: u64, index: u64, k: u64) -> u64 {
    match pattern {
        0 => 0,
        1 => u64::MAX,
        2 => 0x5555_5555_5555_5555,
        3 => 0xaaaa_aaaa_aaaa_aaaa,
        _ => {
            // splitmix64
            let mut z = (pattern << 32 ^ index << 8 ^ k).wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }
}

fn width(node: &AstRef<'_>) -> Option<u32> {
    match node.ast_type() {
        AstType::Bool => Some(1),
        AstType::BitVec(w @ 1..=64) => Some(w),
        _ => None,
    }
}

fn evaluate(node: &AstRef<'_>, children: &[Option<Samples>]) -> Option<Samples> {
    let bits = width(node)?;
    if children.iter().any(Option::is_none) {
        return None;
    }
    let mask = u64::MAX >> (64 - bits);
    let arg = |k: usize| children[k].as_ref().unwrap();
    let values = match node.op() {
        // An annotated occurrence and a bare occurrence of the same variable
        // must receive the same value in each lane.
        AstOp::BVS(..) | AstOp::BoolS(_) => {
            let key = node.hash_without_annotations();
            std::array::from_fn(|i| word(i as u64, key, 0))
        }
        AstOp::BVV(v) => [v.to_u64()?; LANES],
        AstOp::BoolV(v) => [u64::from(*v); LANES],
        AstOp::Not(_) => arg(0).map(|x| !x),
        AstOp::Neg(_) => arg(0).map(u64::wrapping_neg),
        AstOp::Sub(..) => std::array::from_fn(|i| arg(0)[i].wrapping_sub(arg(1)[i])),
        AstOp::And(_) | AstOp::Or(_) | AstOp::Xor(_) | AstOp::Add(_) | AstOp::Mul(_) => {
            if children.is_empty() {
                return None;
            }
            let mut out = *arg(0);
            for j in 1..children.len() {
                let rhs = arg(j);
                out = match node.op() {
                    AstOp::And(_) => std::array::from_fn(|i| out[i] & rhs[i]),
                    AstOp::Or(_) => std::array::from_fn(|i| out[i] | rhs[i]),
                    AstOp::Xor(_) => std::array::from_fn(|i| out[i] ^ rhs[i]),
                    AstOp::Add(_) => std::array::from_fn(|i| out[i].wrapping_add(rhs[i])),
                    AstOp::Mul(_) => std::array::from_fn(|i| out[i].wrapping_mul(rhs[i])),
                    _ => unreachable!(),
                };
            }
            out
        }
        AstOp::Eq(..) => std::array::from_fn(|i| u64::from(arg(0)[i] == arg(1)[i])),
        AstOp::Neq(..) => std::array::from_fn(|i| u64::from(arg(0)[i] != arg(1)[i])),
        AstOp::ULT(..) => std::array::from_fn(|i| u64::from(arg(0)[i] < arg(1)[i])),
        AstOp::ULE(..) => std::array::from_fn(|i| u64::from(arg(0)[i] <= arg(1)[i])),
        AstOp::UGT(..) => std::array::from_fn(|i| u64::from(arg(0)[i] > arg(1)[i])),
        AstOp::UGE(..) => std::array::from_fn(|i| u64::from(arg(0)[i] >= arg(1)[i])),
        AstOp::URem(..) => std::array::from_fn(|i| {
            let x = arg(0)[i];
            // bvurem by zero is the dividend.
            x.checked_rem(arg(1)[i]).unwrap_or(x)
        }),
        AstOp::ITE(..) => {
            std::array::from_fn(|i| if arg(0)[i] == 1 { arg(1)[i] } else { arg(2)[i] })
        }
        AstOp::ZeroExt(..) => *arg(0),
        AstOp::SignExt(x, _) => {
            let shift = 64 - width(x)?;
            arg(0).map(|v| (((v << shift) as i64) >> shift) as u64)
        }
        AstOp::Extract(_, _, lo) if *lo < 64 => arg(0).map(|v| v >> lo),
        AstOp::Concat(parts) => {
            let mut out = [0u64; LANES];
            for (j, part) in parts.iter().enumerate() {
                let w = width(part)?;
                out = std::array::from_fn(|i| out[i].checked_shl(w).unwrap_or(0) | arg(j)[i]);
            }
            out
        }
        AstOp::LShR(..) => {
            std::array::from_fn(|i| arg(0)[i].checked_shr(arg(1)[i].min(64) as u32).unwrap_or(0))
        }
        AstOp::ShL(..) => {
            std::array::from_fn(|i| arg(0)[i].checked_shl(arg(1)[i].min(64) as u32).unwrap_or(0))
        }
        AstOp::AShR(..) => {
            let shift = 64 - bits;
            std::array::from_fn(|i| {
                ((((arg(0)[i] << shift) as i64) >> shift) >> arg(1)[i].min(63)) as u64
            })
        }
        AstOp::RotateLeft(..) | AstOp::RotateRight(..) => {
            let left = matches!(node.op(), AstOp::RotateLeft(..));
            std::array::from_fn(|i| {
                let x = arg(0)[i];
                let n = (arg(1)[i] % u64::from(bits)) as u32;
                let (l, r) = if left { (n, bits - n) } else { (bits - n, n) };
                x.checked_shl(l).unwrap_or(0) | x.checked_shr(r).unwrap_or(0)
            })
        }
        AstOp::ByteReverse(_) if bits % 8 == 0 => arg(0).map(|x| x.swap_bytes() >> (64 - bits)),
        _ => return None,
    };
    Some(values.map(|v| v & mask))
}

fn samples(expr: &AstRef<'_>) -> Result<Option<Samples>, ClarirsError> {
    walk(
        expr.clone(),
        // No result above an unsupported width can use the subtree.
        |node| Ok(width(node).is_none().then_some(None)),
        |node, args| Ok(evaluate(&node, args)),
        &GenericCache::default(),
    )
}

pub(super) fn sample_values<'c>(
    expr: &AstRef<'c>,
    limit: u32,
    minimum: u32,
) -> Result<Option<Vec<AstRef<'c>>>, ClarirsError> {
    debug_assert!(minimum <= limit);
    let limit = limit as usize;
    if !(2..=LANES).contains(&limit) {
        return Ok(None);
    }
    let Some(values) = samples(expr)? else {
        return Ok(None);
    };
    // Deduplicate the small fixed array before interning any result nodes.
    let mut distinct = [0; LANES];
    let mut count = 0;
    for value in values {
        if !distinct[..count].contains(&value) {
            distinct[count] = value;
            count += 1;
            if count == limit {
                break;
            }
        }
    }
    if count < minimum as usize {
        return Ok(None);
    }
    distinct[..count]
        .iter()
        .map(|&v| match expr.ast_type() {
            AstType::Bool => expr.context().boolv(v == 1),
            _ => expr.context().bvv(BitVec::from((v, expr.size()))),
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn samples_match_concrete_evaluation() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        for width in [1, 7, 8, 16, 31, 32, 63, 64] {
            let x = ctx.bvs("x", width)?;
            let y = ctx.bvs("y", width)?;
            let b = ctx.bools("b")?;
            let one = ctx.bvv(BitVec::from((1, width)))?;
            let high = ctx.extract(&x, width - 1, width / 2)?;
            let mut cases = vec![
                x.clone(),
                y.clone(),
                b.clone(),
                one.clone(),
                high,
                ctx.and2(&b, ctx.true_()?)?,
                ctx.or2(&b, ctx.false_()?)?,
                ctx.eq_(&x, &y)?,
                ctx.neq(&x, &y)?,
                ctx.ult(&x, &y)?,
                ctx.ule(&x, &y)?,
                ctx.ugt(&x, &y)?,
                ctx.uge(&x, &y)?,
                ctx.urem(&x, &y)?,
                ctx.urem(&one, &x)?,
                ctx.rotate_left(&x, &y)?,
                ctx.rotate_right(&x, &y)?,
                ctx.not(&b)?,
                ctx.ite(&b, &x, &y)?,
                ctx.not(&x)?,
                ctx.neg(&y)?,
                ctx.and2(&x, &y)?,
                ctx.or2(&x, &y)?,
                ctx.xor2(&x, &y)?,
                ctx.add_many([x.clone(), y.clone(), one.clone()])?,
                ctx.sub(&x, &y)?,
                ctx.mul_many([x.clone(), y.clone(), y.clone()])?,
                ctx.shl(&x, &y)?,
                ctx.lshr(&x, &y)?,
                ctx.ashr(&x, &y)?,
                ctx.shl(&x, &one)?,
                ctx.lshr(&x, &one)?,
                ctx.ashr(&x, &one)?,
            ];
            if width % 8 == 0 {
                cases.push(ctx.byte_reverse(&x)?);
            }
            if width < 64 {
                cases.push(ctx.zero_ext(&x, 64 - width)?);
                cases.push(ctx.sign_ext(&x, 64 - width)?);
                cases.push(ctx.concat2(&x, ctx.bvv(BitVec::from((1, 64 - width)))?)?);
            }
            for expr in cases {
                let lanes = samples(&expr)?.expect("supported operation");
                for (i, lane) in lanes.into_iter().enumerate() {
                    let assignments = [&x, &y, &b]
                        .into_iter()
                        .map(|var| {
                            let value = super::super::completion_value(
                                &ctx,
                                var,
                                i as u64,
                                var.hash_without_annotations(),
                            )?;
                            Ok((var.hash(), value))
                        })
                        .collect::<Result<HashMap<_, _>, ClarirsError>>()?;
                    let reference = expr
                        .replace_by_hash(&assignments)?
                        .simplify_ext(false, true)?;
                    let expected = match reference.op() {
                        AstOp::BVV(v) => v.to_u64().unwrap(),
                        AstOp::BoolV(value) => u64::from(*value),
                        _ => panic!("not a constant: {reference:?}"),
                    };
                    assert_eq!(lane, expected, "width {width}, lane {i}, {expr:?}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn annotations_are_not_new_variables_and_unsupported_inputs_defer() -> Result<(), ClarirsError>
    {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let tagged =
            x.clone()
                .annotate([Annotation::new(AnnotationType::Uninitialized, false, false)])?;
        let distinct_values = |expr: &AstRef<'_>, n| {
            sample_values(expr, n, n).map(|values| values.map(|items| items.len()))
        };
        assert!(distinct_values(&ctx.sub(&tagged, &x)?, 2)?.is_none());
        let sum = ctx.add(&tagged, &x)?;
        assert_eq!(distinct_values(&sum, 2)?, Some(2));
        assert_eq!(distinct_values(&sum, 3)?, Some(3));
        let wide = ctx.bvs("wide", 128)?;
        assert!(distinct_values(&wide, 2)?.is_none());
        assert!(distinct_values(&ctx.extract(&wide, 7, 0)?, 2)?.is_none());
        assert!(distinct_values(&ctx.udiv(&x, &x)?, 2)?.is_none());
        assert!(distinct_values(&ctx.extract(&x, 0, 0)?, 3)?.is_none());
        assert!(distinct_values(&x, 0)?.is_none());
        assert!(distinct_values(&x, LANES as u32 + 1)?.is_none());
        Ok(())
    }
}
