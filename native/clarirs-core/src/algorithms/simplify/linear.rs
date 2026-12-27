//! Linear term cancellation over bitvector Add, Sub, Neg, and Mul by a constant.
//!
//! We flatten a chain into `sum(coeff_i * term_i) + c` with coefficients mod 2^n, and merge equal terms.
//! We only rebuild the chain when the merge removes an occurrence of a symbolic term.
//!
//! Terms are identified by their hash-consed nodes, which include annotations.

use std::borrow::Cow;

use ahash::AHashMap;

use crate::prelude::*;

/// The maximum number of nodes that we visit for each flattened chain.
const MAX_VISITS: usize = 256;

struct Term<'a, 'c> {
    rep: &'a AstRef<'c>,
    coeff: Cow<'a, BitVec>,
}

/// Check whether we must never merge or eliminate `node`. A pinned node carries an annotation that is
/// neither eliminatable nor relocatable, or is a VSA set, where `x - x` is not 0.
fn pinned(node: &AstRef<'_>) -> bool {
    node.op().is_inherently_symbolic()
        || node
            .annotations()
            .iter()
            .any(|a| !a.eliminatable() && !a.relocatable())
}

fn sum<'c>(ctx: &'c Context<'c>, mut args: Vec<AstRef<'c>>) -> Result<AstRef<'c>, ClarirsError> {
    if args.len() == 1 {
        Ok(args.pop().unwrap())
    } else {
        ctx.add_many(args)
    }
}

/// Cancel terms in a sum with an optional subtrahend, all of width `size`.
/// A negation is the case with no positive terms.
pub(super) fn cancel_terms<'c>(
    ctx: &'c Context<'c>,
    size: u32,
    positive: &[AstRef<'c>],
    negative: Option<&AstRef<'c>>,
) -> Result<Option<AstRef<'c>>, ClarirsError> {
    // Most sums have no nested arithmetic or repeated symbolic terms. Inspect
    // borrowed nodes before allocating coefficients and cloning their Arcs.
    let count = positive.len() + usize::from(negative.is_some());
    let roots = positive.iter().chain(negative);
    let nested = roots.clone().any(|r| {
        matches!(
            r.op(),
            AstOp::Add(_) | AstOp::Sub(..) | AstOp::Neg(_) | AstOp::Mul(_)
        )
    });
    if !nested {
        let mut symbolic = roots.filter(|r| !matches!(r.op(), AstOp::BVV(_)));
        let repeated = match count {
            0..=2 => match (symbolic.next(), symbolic.next()) {
                (Some(a), Some(b)) => a.hash() == b.hash(),
                _ => false,
            },
            _ => {
                let mut seen = ahash::AHashSet::with_capacity(count);
                !symbolic.all(|r| seen.insert(r.hash()))
            }
        };
        if !repeated {
            return Ok(None);
        }
    }

    // Pop the operands in source order, ending with the negative term.
    // The roots keep all descendants alive. Borrow each occurrence and
    // share the positive unit coefficient until an operation changes it.
    let one;
    let mut stack = Vec::with_capacity(count);
    if let Some(r) = negative {
        stack.push((r, Cow::Owned(BitVec::ones(size))));
    }
    if !positive.is_empty() {
        one = BitVec::from((1, size));
        stack.extend(positive.iter().rev().map(|r| (r, Cow::Borrowed(&one))));
    }
    let capacity = count.min(MAX_VISITS);
    let mut terms: Vec<Term<'_, '_>> = Vec::with_capacity(capacity);
    let mut index: AHashMap<u64, usize> = AHashMap::with_capacity(capacity);
    let mut constant = BitVec::zeros(size);
    let mut occurrences = 0usize;
    let mut visits = 0usize;

    while let Some((node, coeff)) = stack.pop() {
        visits += 1;
        if visits > MAX_VISITS {
            return Ok(None);
        }
        // Flattening drops the node, so we only flatten a node whose annotations are all relocatable.
        if node.annotations().iter().all(|a| a.relocatable()) {
            match node.op() {
                AstOp::Add(args) => {
                    stack.extend(args.iter().rev().map(|a| (a, coeff.clone())));
                    continue;
                }
                AstOp::Sub(a, b) => {
                    stack.push((b, Cow::Owned((-coeff.as_ref().clone())?)));
                    stack.push((a, coeff));
                    continue;
                }
                AstOp::Neg(a) => {
                    stack.push((a, Cow::Owned((-coeff.into_owned())?)));
                    continue;
                }
                AstOp::Mul(args) if args.len() == 2 => match (args[0].op(), args[1].op()) {
                    (_, AstOp::BVV(k)) if args[1].annotations().is_empty() => {
                        stack.push((&args[0], Cow::Owned((coeff.into_owned() * k.clone())?)));
                        continue;
                    }
                    (AstOp::BVV(k), _) if args[0].annotations().is_empty() => {
                        stack.push((&args[1], Cow::Owned((coeff.into_owned() * k.clone())?)));
                        continue;
                    }
                    _ => {}
                },
                AstOp::BVV(v) => {
                    constant = (constant + (coeff.into_owned() * v.clone())?)?;
                    continue;
                }
                _ => {}
            }
        }

        occurrences += 1;
        if pinned(node) {
            terms.push(Term { rep: node, coeff });
            continue;
        }
        match index.entry(node.hash()) {
            std::collections::hash_map::Entry::Occupied(e) => {
                let term = &mut terms[*e.get()];
                term.coeff = Cow::Owned((term.coeff.as_ref().clone() + coeff.into_owned())?);
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(terms.len());
                terms.push(Term { rep: node, coeff });
            }
        }
    }

    terms.retain(|t| !t.coeff.is_zero());
    if terms.len() >= occurrences {
        return Ok(None);
    }

    // We rebuild the sum as `(P + c) - N` in the order of first occurrence.
    // A coefficient with the sign bit set goes to N.
    let mut pos: Vec<AstRef<'c>> = Vec::new();
    let mut neg: Vec<AstRef<'c>> = Vec::new();
    for Term { rep, coeff } in terms {
        if coeff.is_one() {
            pos.push(rep.clone());
            continue;
        }
        let negated = (-coeff.as_ref().clone())?;
        if negated.is_one() {
            neg.push(rep.clone());
        } else if coeff.sign() {
            neg.push(ctx.mul(rep, ctx.bvv(negated)?)?);
        } else {
            pos.push(ctx.mul(rep, ctx.bvv(coeff.into_owned())?)?);
        }
    }
    // A cancellation result goes directly into the simplification cache.
    // Give its final sum the same form as the ordinary addition rule.
    // Otherwise cancelling y in (x - c + y) - y can cache x + (-c) as
    // already simplified and change the result of a later addition.
    if neg.is_empty()
        && !pos.is_empty()
        && let Some(magnitude) = super::bv::subtrahend(&constant)?
    {
        return Ok(Some(ctx.sub(sum(ctx, pos)?, ctx.bvv(magnitude)?)?));
    }
    if !constant.is_zero() {
        pos.push(ctx.bvv(constant)?);
    }

    let result = match (pos.is_empty(), neg.is_empty()) {
        (true, true) => ctx.bvv(BitVec::zeros(size))?,
        (false, true) => sum(ctx, pos)?,
        (true, false) => ctx.neg(sum(ctx, neg)?)?,
        (false, false) => ctx.sub(sum(ctx, pos)?, sum(ctx, neg)?)?,
    };
    Ok(Some(result))
}
