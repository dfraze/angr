use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use super::scalar_bounds::{self, Extremum};
use super::{linear, product};
use crate::algorithms::collect_vars::collect_vars;
use crate::algorithms::replace::{ReplaceMemo, Replacements};
use crate::prelude::*;

mod completions;

/// Prove that a word depends on at most one bit of information. Follow a
/// single varying operand through deterministic operations, stopping at a
/// mask, a shift or a choice between two constants. No sampling is involved.
fn at_most_two_values(mut expr: &AstRef<'_>) -> bool {
    // Bits outside this mask cannot affect the original result. For
    // example, several high bits that survive a mask and a shift may
    // all be copies of the very same sign bit.
    let mut demand = u64::MAX;
    loop {
        let bits = match expr.ast_type() {
            AstType::Bool | AstType::BitVec(1) => return true,
            AstType::BitVec(bits @ 2..=64) => bits,
            _ => return false,
        };
        let mask = u64::MAX >> (64 - bits);
        demand &= mask & !expr.known.known_mask(bits);
        if demand.count_ones() <= 1 {
            return true;
        }
        match expr.op() {
            AstOp::ITE(_, a, b) => {
                return matches!(a.op(), AstOp::BVV(_)) && matches!(b.op(), AstOp::BVV(_));
            }
            AstOp::ShL(x, n) | AstOp::LShR(x, n) | AstOp::AShR(x, n) => {
                if let AstOp::BVV(amount) = n.op()
                    && let Some(k) = amount.to_u64()
                {
                    if k >= u64::from(bits - 1) {
                        return true;
                    }
                    demand = match expr.op() {
                        AstOp::ShL(..) => demand >> k,
                        AstOp::AShR(..) if demand & !(mask >> k) != 0 => {
                            (demand << k) | (1 << (bits - 1))
                        }
                        _ => demand << k,
                    };
                    expr = x;
                    continue;
                }
                // The count itself varies. Any bit of it may matter.
                demand = u64::MAX;
            }
            AstOp::And(terms) | AstOp::Or(terms) => {
                for term in terms {
                    if let AstOp::BVV(v) = term.op()
                        && let Some(k) = v.to_u64()
                    {
                        demand &= if matches!(expr.op(), AstOp::Or(_)) {
                            !k
                        } else {
                            k
                        };
                    }
                }
                if demand.count_ones() <= 1 {
                    return true;
                }
            }
            AstOp::Extract(x, _, low) if x.size() <= 64 && *low < 64 => demand <<= low,
            AstOp::SignExt(x, _) if (1..=bits).contains(&x.size()) => {
                let original = u64::MAX >> (64 - x.size());
                if demand & !original != 0 {
                    demand |= 1 << (x.size() - 1);
                }
            }
            AstOp::Xor(_) | AstOp::Not(_) | AstOp::ZeroExt(..) => {}
            // Carries can depend on every lower bit.
            AstOp::Add(_) | AstOp::Sub(..) | AstOp::Mul(_) | AstOp::Neg(_) => {
                demand = u64::MAX >> demand.leading_zeros();
            }
            AstOp::Concat(_) | AstOp::ByteReverse(_) => demand = u64::MAX,
            _ => return false,
        }

        // No recursion or DAG expansion. Two distinct varying operands can
        // combine into more than two values even if each has only two.
        let mut input = None;
        let mut multiple = false;
        expr.op().for_each_child(|child| {
            if !matches!(child.op(), AstOp::BVV(_))
                && input
                    .replace(child)
                    .is_some_and(|old| !Arc::ptr_eq(old, child))
            {
                multiple = true;
            }
        });
        let Some(next) = input else { return false };
        if multiple {
            return false;
        }
        expr = next;
    }
}

/// Upper bound on the number of distinct models retained. Bounds the work each
/// query may do scanning the cache; once reached, no new models are stored
/// (existing ones are still used).
const MAX_CACHED_MODELS: usize = 64;

/// The maximum number of folded expressions that `implied_form` keeps as derived facts.
/// We rebuild the implied map from the constraints when the number exceeds this bound.
const MAX_DERIVED_FACTS: usize = 2048;

/// The number of recent implied forms that we keep alive with their substituted inputs.
const KEPT_FORMS: usize = 4096;

/// The number of entries after which we clear the memo of the implied substitution.
const IMPLIED_MEMO_MAX: usize = 1 << 20;

/// A cached satisfying assignment: a map from each variable's hash to a
/// concrete value, plus bookkeeping to keep reuse cheap. This mirrors
/// claripy's `ModelCache`.
#[derive(Clone, Debug)]
struct Model<'c> {
    /// A map from the hash of a variable to the concrete value of the variable.
    // An assignment stays immutable. If a branch extends it, the new
    // assignment gets its own signature and verification set.
    assignments: Arc<HashMap<u64, AstRef<'c>>>,
    /// Order-independent signature of `assignments`, used to deduplicate
    /// models without comparing the whole map.
    signature: u64,
    /// Hashes of persistent constraints this model is already known to
    /// satisfy. Because constraints are only ever appended, re-checking a
    /// model against the growing set only evaluates the constraints it has not
    /// seen yet, keeping verification amortized-cheap.
    verified: Arc<HashSet<u64>>,
}

impl<'c> Model<'c> {
    fn new(assignments: HashMap<u64, AstRef<'c>>) -> Self {
        let signature = assignments
            .iter()
            .map(|(k, v)| k.wrapping_mul(31).wrapping_add(v.hash()))
            .fold(0u64, u64::wrapping_add);
        Self {
            assignments: Arc::new(assignments),
            signature,
            verified: Arc::default(),
        }
    }

    /// Guess one input satisfying byte equalities and disequalities. This
    /// covers both extracted bytes of a packet and separate byte symbols.
    /// Later guesses can overwrite earlier ones, so verify the entire model
    /// and leave any conflicts to the solver.
    #[expect(clippy::mutable_key_type)]
    fn from_bytes(
        ctx: &'c Context<'c>,
        constraints: &[AstRef<'c>],
        exprs: &[AstRef<'c>],
    ) -> Option<Self> {
        use AstOp::*;
        use smallvec::SmallVec;
        use std::collections::HashMap;

        if constraints.len() < 2 {
            return None;
        }
        // Bound the allocation even for sparse slices of a huge variable.
        let mut remaining_words = constraints.len();
        let mut inputs: HashMap<_, SmallVec<[u64; 1]>> = HashMap::new();
        for c in constraints {
            let (var, low, byte) = Self::byte_candidate(c)?;
            let words = inputs.entry(var).or_default();
            if words.is_empty() {
                let n = var.size().div_ceil(64) as usize;
                remaining_words = remaining_words.checked_sub(n)?;
                words.resize(n, 0);
            }
            // A byte-aligned slice fits in a single little-endian word.
            let word = &mut words[low as usize / 64];
            let shift = low % 64;
            *word = (*word & !(0xff << shift)) | (u64::from(byte) << shift);
        }

        let mut assignments = Replacements::new();
        for (input, words) in inputs {
            let value = ctx.bvv(BitVec::new(words, input.size()).ok()?).ok()?;
            assignments.insert(input.clone(), value);
        }
        // The requested packet can include unconstrained bytes, such as
        // the last byte of a full read. Complete those with zero.
        for expr in exprs {
            let bytes = match expr.op() {
                Concat(args) => args.as_slice(),
                _ => std::slice::from_ref(expr),
            };
            for byte in bytes {
                if matches!(byte.op(), BVS(_, 8))
                    && byte.annotations().is_empty()
                    && assignments.get(byte).is_none()
                {
                    assignments.insert(byte.clone(), ctx.bvv(BitVec::zeros(8)).ok()?);
                }
            }
        }
        let mut model = Self::new(
            assignments
                .iter()
                .map(|(k, v)| (k.hash(), v.clone()))
                .collect(),
        );
        model.satisfies(constraints).ok()?.then_some(model)
    }

    /// Return the variable, bit offset and a byte satisfying this comparison.
    fn byte_candidate<'a>(c: &'a AstRef<'c>) -> Option<(&'a AstRef<'c>, u32, u8)> {
        use AstOp::*;
        let (a, b, equal) = match c.op() {
            Eq(a, b) => (a, b, true),
            Neq(a, b) => (a, b, false),
            _ => return None,
        };
        let (byte, value) = match (a.op(), b.op()) {
            (_, BVV(value)) => (a, value),
            (BVV(value), _) => (b, value),
            _ => return None,
        };
        let (var, low) = match byte.op() {
            BVS(_, 8) => (byte, 0),
            Extract(var, high, low)
                if matches!(var.op(), BVS(..))
                    && high.checked_sub(*low) == Some(7)
                    && *high < var.size()
                    && low.is_multiple_of(8) =>
            {
                (var, *low)
            }
            _ => return None,
        };
        if value.len() != 8 || [c, a, b, var].iter().any(|v| !v.annotations().is_empty()) {
            return None;
        }
        let value = value.to_u64()? as u8;
        Some((var, low, if equal { value } else { !value }))
    }

    /// A ground term can still need the backend to produce a value, for
    /// example a division whose denominator was assigned zero.
    fn eval_value(&self, expr: &AstRef<'c>) -> Option<AstRef<'c>> {
        let value = self.eval(expr).ok()?;
        match value.op() {
            AstOp::BVV(_) | AstOp::BoolV(_) | AstOp::FPV(_) | AstOp::StringV(_) => Some(value),
            _ => None,
        }
    }

    /// A batch is only a hit if this one model can supply the entire row.
    fn eval_row(&self, exprs: &[AstRef<'c>]) -> Option<Vec<AstRef<'c>>> {
        exprs.iter().map(|expr| self.eval_value(expr)).collect()
    }

    fn from_arithmetic(ctx: &'c Context<'c>, constraints: &[AstRef<'c>]) -> Option<Self> {
        if let Some(assignments) = linear::candidate(ctx, constraints) {
            let mut model = Self::new(
                assignments
                    .iter()
                    .map(|(k, v)| (k.hash(), v.clone()))
                    .collect(),
            );
            return model.satisfies(constraints).ok()?.then_some(model);
        }
        let candidates = product::candidates(constraints)?;
        let input = candidates.input;
        // An unselective set of filters should not cause thousands of
        // evaluations of the entire path. Limit both kinds of work.
        let mut filter_checks = 8192usize;
        let mut full_checks = 32usize;
        'search: for word in candidates.values {
            let k = ctx.bvv(BitVec::from((word, input.size()))).ok()?;
            let mut model = Self::new([(input.hash(), k)].into_iter().collect());
            for c in &candidates.filters {
                filter_checks = filter_checks.checked_sub(1)?;
                if !model.eval(c).ok()?.is_true() {
                    continue 'search;
                }
            }
            full_checks = full_checks.checked_sub(1)?;
            if model.satisfies(constraints).ok()? {
                return Some(model);
            }
        }
        None
    }

    /// Evaluate `expr` under this assignment. The result is concrete when the
    /// assignment covers every variable in `expr`; otherwise it stays
    /// (partially) symbolic and callers must treat it as a cache miss.
    ///
    /// The replacement rebuilds every node without the annotations of the node, so an annotation that
    /// prevents rewriting, like `SimplificationAvoidanceAnnotation`, does not prevent the evaluation.
    fn eval(&self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        expr.replace_by_hash(&self.assignments)?
            .simplify_ext(false, false)
    }

    /// Whether this model satisfies every persistent constraint. Constraints
    /// already verified are skipped. Returns `false` on the first constraint
    /// the model fails (or cannot decide); the caller then discards the model
    /// as stale.
    fn satisfies(&mut self, constraints: &[AstRef<'c>]) -> Result<bool, ClarirsError> {
        for c in constraints {
            if self.verified.contains(&c.hash()) {
                continue;
            }
            if self.eval(c)?.is_true() {
                Arc::make_mut(&mut self.verified).insert(c.hash());
            } else {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// A branch may have added a direct equality for a fresh variable.
    /// Try extending the cached assignment, then verify the *entire* new
    /// model before replacing the old one. A miss says nothing about SAT.
    fn satisfies_or_extend(&mut self, constraints: &[AstRef<'c>]) -> Result<bool, ClarirsError> {
        if self.satisfies(constraints)? {
            return Ok(true);
        }
        let Some((last, prefix)) = constraints.split_last() else {
            return Ok(false);
        };
        let AstOp::Eq(a, b) = last.op() else {
            return Ok(false);
        };
        let (var, literal) = match (a.op(), b.op()) {
            (AstOp::BVS(..), AstOp::BVV(..)) => (a, b),
            (AstOp::BVV(..), AstOp::BVS(..)) => (b, a),
            _ => return Ok(false),
        };
        // Check names as well as hashes. A differently annotated occurrence
        // of the same variable can have a different hash.
        if prefix.is_empty()
            || self.assignments.contains_key(&var.hash())
            || !last.annotations().is_empty()
            || !var.annotations().is_empty()
            || !literal.annotations().is_empty()
            || prefix.iter().any(|c| {
                !self.verified.contains(&c.hash()) || !c.variables().is_disjoint(var.variables())
            })
        {
            return Ok(false);
        }
        let mut assignments = self.assignments.as_ref().clone();
        assignments.insert(var.hash(), literal.clone());
        let mut extended = Self::new(assignments);
        if !extended.satisfies(constraints)? {
            return Ok(false);
        }
        *self = extended;
        Ok(true)
    }

    /// Whether this model satisfies all of `extra`. These transient
    /// constraints are never memoized, since they are not part of the solver's
    /// persistent set.
    fn satisfies_extra(&self, extra: &[AstRef<'c>]) -> Result<bool, ClarirsError> {
        for c in extra {
            if !self.eval(c)?.is_true() {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// One bit range pinned by a constraint, with inclusive high and low indices.
type PinnedRange<'c> = (u32, u32, AstRef<'c>);

/// A mixin that caches satisfiability results and satisfying models, reusing
/// them to answer queries without re-invoking the underlying solver.
///
/// This is what distinguishes claripy's `Solver` from `SolverCacheless`: the
/// former layers `SatCacheMixin` + `ModelCacheMixin` over the backend, the
/// latter does not. The two caches mirror those mixins:
/// - `sat`: the satisfiability of the current constraint set (claripy's
///   `SatCacheMixin`).
/// - `models`: known satisfying assignments, populated by evaluation and
///   reused to answer `eval`/`satisfiable` without the backend (claripy's
///   `ModelCacheMixin`).
///
/// The cache only ever *avoids* work — it can never change an answer:
/// - A model is only trusted after it has been verified to satisfy the current
///   constraints, so a backend returning an inconsistent assignment simply
///   yields a cache miss.
/// - When the cache cannot fully answer a query, the underlying solver is
///   consulted and remains authoritative.
#[derive(Clone, Debug)]
pub struct ModelCacheMixin<'c, S: Solver<'c>> {
    inner: S,
    /// Cached satisfiability of the current constraints, when known. `None`
    /// means "unknown, ask the solver". Adding a constraint can only turn a
    /// satisfiable set unsatisfiable, never the reverse, so an unsatisfiable
    /// result survives `add` while a satisfiable one is invalidated.
    sat: Option<bool>,
    /// Known satisfying assignments for the current constraints.
    models: Vec<Model<'c>>,
    /// Additions since the last validation of the cached witnesses.
    pending: Vec<AstRef<'c>>,
    /// Expressions, by hash, for which `eval_n` returned fewer values than requested. The values are all
    /// solutions. This map mirrors claripy's `_eval_exhausted`, and is valid until the constraints change.
    /// Share entries on branches. A new fact separates the index without
    /// allocating a fresh vector for every existing solution set.
    eval_exhausted: Arc<HashMap<u64, Arc<[AstRef<'c>]>>>,
    /// Values that every model must give. The map has `t -> c` for each constraint `t == c` with a concrete
    /// `c`, and `b -> true` or `b -> false` for each Boolean constraint `b` or `!b`, also inside `And`.
    implied: Arc<HashMap<u64, AstRef<'c>>>,
    /// Variables of the terms in `implied`.
    implied_vars: Arc<BTreeSet<InternedString>>,
    /// For each variable hash, the bit ranges `(hi, lo, value)` that constraints `x[hi:lo] == value` pin.
    /// Narrower extracts of `x` inside a pinned range resolve too.
    implied_bits: Arc<HashMap<u64, Vec<PinnedRange<'c>>>>,
    /// The number of constraints that are already folded into `implied`. Constraints are only appended
    /// between calls of `clear` or `simplify`.
    implied_len: usize,
    /// Expressions that `implied_form` folded to a constant. We also keep these expressions in `implied` as
    /// derived facts, so the substitution of a larger expression stops at a derived fact.
    derived: Arc<Vec<AstRef<'c>>>,
    /// The latest substituted expressions and their simplified forms. Clones share this list.
    kept: Arc<Mutex<VecDeque<(AstRef<'c>, AstRef<'c>)>>>,
    /// The results of the substitution walk under `implied`, which we keep across queries. Clones share the
    /// memo until one of the clones changes its map.
    implied_memo: Arc<Mutex<ReplaceMemo<'c>>>,
}

impl<'c, S: Solver<'c>> ModelCacheMixin<'c, S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            sat: None,
            models: Vec::new(),
            pending: Vec::new(),
            eval_exhausted: Arc::default(),
            implied: Arc::default(),
            implied_vars: Arc::default(),
            implied_bits: Arc::default(),
            implied_len: 0,
            derived: Arc::default(),
            kept: Arc::default(),
            implied_memo: Arc::default(),
        }
    }

    /// Update the memo before `key` enters `implied`. We clear the memo when the memo has an entry for `key`.
    /// `own` means that the walk of the caller just made the entry of `key`, so we only remove this entry.
    fn implied_key_added(&mut self, key: u64, own: bool) {
        match Arc::get_mut(&mut self.implied_memo) {
            Some(memo) => {
                let memo = memo.get_mut().unwrap();
                if own {
                    memo.remove(&key);
                } else if memo.contains_key(&key) {
                    memo.clear();
                }
            }
            // a clone still holds the old memo, so we start a new memo
            None => self.implied_memo = Arc::default(),
        }
    }

    fn clear_exhausted(&mut self) {
        // Clearing a branch never requires a copy of the old answers.
        if !self.eval_exhausted.is_empty() {
            if let Some(entries) = Arc::get_mut(&mut self.eval_exhausted) {
                entries.clear();
            } else {
                self.eval_exhausted = Arc::default();
            }
        }
    }

    fn reset_implied(&mut self) {
        self.implied_memo = Arc::default();
        self.implied = Arc::default();
        self.implied_vars = Arc::default();
        self.implied_bits = Arc::default();
        self.implied_len = 0;
        self.derived = Arc::default();
    }

    fn imply(&mut self, term: &AstRef<'c>, value: AstRef<'c>) {
        if term.concrete() {
            return;
        }
        if !term.variables().is_subset(&self.implied_vars) {
            Arc::make_mut(&mut self.implied_vars).extend(term.variables().iter().cloned());
        }
        if !self.implied.contains_key(&term.hash()) {
            self.implied_key_added(term.hash(), false);
            Arc::make_mut(&mut self.implied).insert(term.hash(), value);
        }
    }

    fn harvest(&mut self, c: &AstRef<'c>) -> Result<(), ClarirsError> {
        match c.op() {
            AstOp::And(args) if c.ast_type().is_bool() => {
                for a in args {
                    self.harvest(a)?;
                }
                return Ok(());
            }
            AstOp::Eq(a, b) => {
                let (term, value) = if b.concrete() { (a, b) } else { (b, a) };
                if value.concrete() {
                    self.imply(term, value.clone());
                    if let AstOp::Extract(v, hi, lo) = term.op()
                        && matches!(v.op(), AstOp::BVS(..))
                    {
                        Arc::make_mut(&mut self.implied_bits)
                            .entry(v.hash())
                            .or_default()
                            .push((*hi, *lo, value.clone()));
                    }
                }
            }
            AstOp::Not(a) if a.ast_type().is_bool() => {
                let f = self.context().false_()?;
                self.imply(a, f);
            }
            AstOp::Or(_) if c.ast_type().is_bool() => {
                // we take the facts that are common to every disjunct
                let mut memo = HashMap::new();
                let facts = self.facts(c, &mut memo)?;
                for (term, value) in facts.iter() {
                    self.imply_fact(term, value.clone());
                }
            }
            _ => {}
        }
        let t = self.context().true_()?;
        self.imply(c, t);
        Ok(())
    }

    fn imply_fact(&mut self, term: &AstRef<'c>, value: AstRef<'c>) {
        if let AstOp::Extract(v, hi, lo) = term.op()
            && matches!(v.op(), AstOp::BVS(..))
            && !self.implied.contains_key(&term.hash())
        {
            Arc::make_mut(&mut self.implied_bits)
                .entry(v.hash())
                .or_default()
                .push((*hi, *lo, value.clone()));
        }
        self.imply(term, value);
    }

    /// The `term -> value` pairs that every model of `c` satisfies. `And` takes the union of the facts of its
    /// operands, and `Or` keeps the facts that are common to all disjuncts. The result is memoized per node.
    fn facts(
        &self,
        c: &AstRef<'c>,
        memo: &mut HashMap<u64, Rc<Vec<(AstRef<'c>, AstRef<'c>)>>>,
    ) -> Result<Rc<Vec<(AstRef<'c>, AstRef<'c>)>>, ClarirsError> {
        if let Some(f) = memo.get(&c.hash()) {
            return Ok(f.clone());
        }
        let ctx = self.context();
        let mut out: Vec<(AstRef<'c>, AstRef<'c>)> = Vec::new();
        match c.op() {
            AstOp::And(args) if c.ast_type().is_bool() => {
                let mut seen: HashSet<(u64, u64)> = HashSet::new();
                for a in args {
                    for (t, v) in self.facts(a, memo)?.iter() {
                        if seen.insert((t.hash(), v.hash())) {
                            out.push((t.clone(), v.clone()));
                        }
                    }
                }
            }
            AstOp::Or(args) if c.ast_type().is_bool() => {
                let mut common: Option<Vec<(AstRef<'c>, AstRef<'c>)>> = None;
                for a in args {
                    let f = self.facts(a, memo)?;
                    common = Some(match common {
                        None => f.as_ref().clone(),
                        Some(prev) => {
                            let keys: HashSet<(u64, u64)> =
                                f.iter().map(|(t, v)| (t.hash(), v.hash())).collect();
                            prev.into_iter()
                                .filter(|(t, v)| keys.contains(&(t.hash(), v.hash())))
                                .collect()
                        }
                    });
                    if common.as_ref().is_some_and(|v| v.is_empty()) {
                        break;
                    }
                }
                out = common.unwrap_or_default();
            }
            _ => {
                if let AstOp::Eq(a, b) = c.op() {
                    let (term, value) = if b.concrete() { (a, b) } else { (b, a) };
                    if value.concrete() && !term.concrete() {
                        out.push((term.clone(), value.clone()));
                    }
                }
                if let AstOp::Not(a) = c.op()
                    && a.ast_type().is_bool()
                    && !a.concrete()
                {
                    out.push((a.clone(), ctx.false_()?));
                }
                if !c.concrete() {
                    out.push((c.clone(), ctx.true_()?));
                }
            }
        }
        let out = Rc::new(out);
        memo.insert(c.hash(), out.clone());
        Ok(out)
    }

    fn fold_constraints(&mut self, constraints: &[AstRef<'c>]) -> Result<(), ClarirsError> {
        if constraints.len() < self.implied_len {
            self.reset_implied();
        }
        while self.implied_len < constraints.len() {
            let c = constraints[self.implied_len].clone();
            self.harvest(&c)?;
            self.implied_len += 1;
        }
        Ok(())
    }

    /// `expr` with the implied values of the constraints substituted and simplified. This function returns
    /// `None` when nothing is substituted. The result equals `expr` in every model of the constraints.
    fn implied_form(
        &mut self,
        expr: &AstRef<'c>,
        constraints: &[AstRef<'c>],
    ) -> Result<Option<AstRef<'c>>, ClarirsError> {
        self.fold_constraints(constraints)?;
        if expr.concrete()
            || self.implied.is_empty()
            || expr.variables().is_disjoint(&self.implied_vars)
        {
            return Ok(None);
        }
        // we collect narrower extracts of a variable inside a pinned bit range
        let mut extra: Vec<(u64, AstRef<'c>)> = Vec::new();
        if !self.implied_bits.is_empty() {
            let mut stack = vec![expr.clone()];
            let mut seen: HashSet<u64> = HashSet::new();
            while let Some(node) = stack.pop() {
                if node.concrete()
                    || !seen.insert(node.hash())
                    || self.implied.contains_key(&node.hash())
                {
                    continue;
                }
                if let AstOp::Extract(v, h2, l2) = node.op()
                    && let Some(ranges) = self.implied_bits.get(&v.hash())
                    && !self.implied.contains_key(&node.hash())
                    && let Some((_, lo, value)) =
                        ranges.iter().find(|(hi, lo, _)| lo <= l2 && h2 <= hi)
                {
                    let slice = self
                        .context()
                        .extract(value, h2 - lo, l2 - lo)?
                        .simplify()?;
                    extra.push((node.hash(), slice));
                    continue;
                }
                stack.extend(node.child_iter());
            }
        }
        // the slices hold in every model too, so we keep the slices in `implied`
        for (key, _) in &extra {
            self.implied_key_added(*key, false);
        }
        if !extra.is_empty() {
            Arc::make_mut(&mut self.implied).extend(extra);
        }
        let (replaced, had_entry) = {
            let mut memo = self.implied_memo.lock().unwrap();
            if memo.len() > IMPLIED_MEMO_MAX {
                memo.clear();
            }
            let had_entry = memo.contains_key(&expr.hash());
            (
                expr.replace_many_memo(&self.implied, &mut memo, false)?,
                had_entry,
            )
        };
        if replaced.hash() == expr.hash() {
            return Ok(None);
        }
        let form = replaced.simplify()?;
        {
            let mut kept = self.kept.lock().unwrap();
            if kept.len() >= KEPT_FORMS {
                kept.pop_front();
            }
            kept.push_back((replaced, form.clone()));
        }
        if matches!(form.op(), AstOp::BoolV(..) | AstOp::BVV(..)) {
            // a folded expression equals its constant in every model, so we keep the expression as a derived fact
            if self.derived.len() >= MAX_DERIVED_FACTS {
                self.reset_implied();
            } else if !self.implied.contains_key(&expr.hash()) {
                self.implied_key_added(expr.hash(), !had_entry);
                Arc::make_mut(&mut self.implied).insert(expr.hash(), form.clone());
                Arc::make_mut(&mut self.derived).push(expr.clone());
            }
        }
        Ok(Some(form))
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut S {
        // The caller can replace the assertion set without passing through add.
        self.sat = None;
        self.clear_models();
        self.clear_exhausted();
        self.reset_implied();
        &mut self.inner
    }

    fn clear_models(&mut self) {
        self.models.clear();
        self.pending.clear();
    }

    fn valid_models(&mut self) -> &[Model<'c>] {
        if !self.pending.is_empty() {
            // Recheck only the pending suffix. A new binding may extend a
            // witness, but that proof also needs the complete prefix.
            let mut snapshot = None;
            self.models.retain_mut(|model| {
                if matches!(model.satisfies(&self.pending), Ok(true)) {
                    return true;
                }
                snapshot
                    .get_or_insert_with(|| self.inner.constraint_snapshot().ok())
                    .as_ref()
                    .is_some_and(|all| matches!(model.satisfies_or_extend(all), Ok(true)))
            });
            self.pending.clear();
        }
        &self.models
    }

    fn try_direct_model(&mut self, exprs: &[AstRef<'c>]) {
        if self.sat.is_none()
            && self.valid_models().is_empty()
            && let Some(constraints) = self.inner.plain_constraints()
            && let Some(model) = Model::from_bytes(self.context(), constraints, exprs)
                .or_else(|| Model::from_arithmetic(self.context(), constraints))
        {
            self.sat = Some(true);
            self.models.push(model);
        }
    }

    /// Extract a model from the inner solver for the current constraints and
    /// cache it for future reuse. Best-effort: any failure (including an
    /// unverifiable assignment) is silently ignored, since the cache is only
    /// an optimization.
    fn cache_model(&mut self, constraints: &[AstRef<'c>]) {
        if self.models.len() >= MAX_CACHED_MODELS {
            return;
        }
        let _ = self.try_cache_model(constraints);
    }

    fn try_cache_model(&mut self, constraints: &[AstRef<'c>]) -> Result<(), ClarirsError> {
        // Collect every distinct variable leaf across all constraints.
        let mut leaves: Vec<AstRef<'c>> = Vec::new();
        let mut seen: HashSet<u64> = HashSet::new();
        for c in constraints.iter() {
            for v in collect_vars(c)? {
                if seen.insert(v.hash()) {
                    leaves.push(v);
                }
            }
        }

        // A single batch_eval yields a consistent assignment for all leaves.
        let values = match self.inner.batch_eval(&leaves) {
            Ok(values) => values,
            Err(ClarirsError::Unsat) => {
                self.sat = Some(false);
                return Ok(());
            }
            // Don't let caching surface backend errors; treat as a miss.
            Err(_) => return Ok(()),
        };

        let assignments: HashMap<u64, AstRef<'c>> =
            leaves.iter().map(|l| l.hash()).zip(values).collect();
        let mut model = Model::new(assignments);

        // Only trust the model if it actually satisfies the constraints. This
        // guards against backends that don't return a consistent model.
        if !model.satisfies(constraints).unwrap_or(false) {
            return Ok(());
        }
        if self.models.iter().any(|m| m.signature == model.signature) {
            return Ok(());
        }
        self.models.push(model);
        Ok(())
    }

    /// The caller has proved the path satisfiable and the target free of
    /// its constraints. Any assignment of the target's variables extends
    /// a model of that path, including when the target is an implied form.
    fn free_witnesses(
        &self,
        target: &AstRef<'c>,
        n: u32,
    ) -> Result<Option<Vec<AstRef<'c>>>, ClarirsError> {
        // Lane zero and the backend's first model must agree if a caller
        // will consume the values below the limit. With two possible
        // answers the first also determines the order of the second.
        let ordered = self.inner.zero_completion();
        let limit = if n > 2 && ordered && at_most_two_values(target) {
            2
        } else {
            n
        };
        if !ordered || !(2..=3).contains(&limit) {
            return completions::sample_values(target, limit, limit);
        }
        let Some(mut values) = completions::sample_values(target, limit, limit - 1)? else {
            return Ok(None);
        };
        if values.len() < limit as usize {
            // Exactly one more result would reach the limit. Check the
            // complement of the witnesses once, on an isolated solver.
            // Only UNSAT establishes that the existing set is exhaustive.
            let Some(mut remaining) = self.inner.independent_solver() else {
                return Ok(None);
            };
            for v in &values {
                remaining.add(&target.context().neq(target, v)?)?;
            }
            match remaining.eval(target) {
                Err(ClarirsError::Unsat) => {}
                Ok(v) if !values.contains(&v) => values.push(v),
                Err(e @ ClarirsError::SolverUnknown(_)) => return Err(e),
                _ => return Ok(None),
            }
        }
        Ok(Some(values))
    }

    fn eval_n_impl(
        &mut self,
        expr: &AstRef<'c>,
        n: u32,
        cardinality_only: bool,
    ) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        if self.sat == Some(false) {
            return Ok(Vec::new());
        }

        if let Some(all) = self.eval_exhausted.get(&expr.hash()) {
            return Ok(all.iter().take(n as usize).cloned().collect());
        }

        // Try to answer entirely from cached models. Each value comes from a
        // model verified to satisfy the constraints, so it is a genuine,
        // distinct solution.
        if n == 1 {
            self.try_direct_model(std::slice::from_ref(expr));
            if let Some(value) = self
                .valid_models()
                .iter()
                .find_map(|model| model.eval_value(expr))
            {
                return Ok(vec![value]);
            }
        }

        let constraints = self.inner.constraint_snapshot()?;
        // With `n >= 2`, all models give the same value for a pinned expression, so we look up the pinned
        // value first and only prune the models.
        let pinned = if n >= 2 {
            Some(self.implied_form(expr, &constraints)?)
        } else {
            None
        };
        // A satisfying assignment to the constraints can be extended with
        // *any* assignment to variables absent from those constraints. Test
        // common machine-word expressions without rebuilding a DAG per sample.
        let unique = cardinality_only && n == 2;
        if cardinality_only && (self.sat == Some(true) || constraints.is_empty()) {
            let target = pinned.as_ref().and_then(Option::as_ref).unwrap_or(expr);
            if target.symbolic()
                && constraints
                    .iter()
                    .all(|c| c.variables().is_disjoint(target.variables()))
            {
                match self.free_witnesses(target, n) {
                    Ok(Some(values)) => {
                        self.sat = Some(true);
                        return Ok(values);
                    }
                    // Never turn a timeout into an exhaustion proof or
                    // retry the query with another full timeout budget.
                    Err(e @ ClarirsError::SolverUnknown(_)) => return Err(e),
                    _ => {}
                }
            }
        }
        let skip_evals = matches!(&pinned, Some(Some(form)) if matches!(form.op(), AstOp::BoolV(..) | AstOp::BVV(..)));
        let models = self.valid_models();
        if n > 1 && !skip_evals {
            let mut solutions = Vec::new();
            let mut seen = HashSet::new();
            for model in models {
                if let Some(value) = model.eval_value(expr)
                    && seen.insert(value.hash())
                {
                    solutions.push(value);
                    if solutions.len() == n as usize {
                        return Ok(solutions);
                    }
                }
            }
        }

        // The constraints may pin the value. The pinned value is then the only solution if the constraints are
        // satisfiable.
        let implied = match pinned {
            Some(form) => form,
            None => self.implied_form(expr, &constraints)?,
        };
        let results = if let Some(value) = implied
            .as_ref()
            .filter(|v| matches!(v.op(), AstOp::BoolV(..) | AstOp::BVV(..)))
        {
            if self.satisfiable()? {
                vec![value.clone()]
            } else {
                Vec::new()
            }
        } else {
            // The cache could not fully answer the query; the inner solver is
            // authoritative. Warm the cache with a fresh model for next time.
            let completed = if unique {
                self.two_completions(expr, &constraints).unwrap_or(None)
            } else {
                None
            };
            match completed {
                Some(two) => {
                    // The only assignments used here come from an already
                    // verified model or the empty path. There is no new
                    // assertion model for cache_model to extract.
                    self.sat = Some(true);
                    return Ok(two);
                }
                None if unique => {
                    // we give the implied form to the backend when the implied form shares no variable with
                    // the constraints
                    let target = match &implied {
                        Some(form)
                            if constraints
                                .iter()
                                .all(|c| c.variables().is_disjoint(form.variables())) =>
                        {
                            form
                        }
                        _ => expr,
                    };
                    self.inner.eval_unique(target)?
                }
                None => {
                    // Keep the backend's first two models in their usual order. Only skip
                    // the final exclusion check when a third value is impossible, even
                    // before considering the remaining constraints.
                    let limit = if n > 2 && at_most_two_values(implied.as_ref().unwrap_or(expr)) {
                        2
                    } else {
                        n
                    };
                    self.inner.eval_n(expr, limit)?
                }
            }
        };
        if results.len() < n as usize {
            Arc::make_mut(&mut self.eval_exhausted)
                .insert(expr.hash(), Arc::from(results.as_slice()));
        }
        if !results.is_empty() {
            // A solution exists, so the constraints are satisfiable.
            self.sat = Some(true);
            // A pinned value tells us nothing new about a model. The loop
            // above already verified each surviving model against the current
            // constraints. Asking for another one can initialize a fresh
            // backend on a branch just to rediscover the same assignment.
            if !skip_evals || self.models.is_empty() {
                self.cache_model(&constraints);
            }
        }
        Ok(results)
    }

    /// Find two different values of `expr` under assignments that satisfy the constraints. We take a cached
    /// model, which is already verified against `constraints`, and set every variable that no constraint
    /// mentions to all zeros, then to all ones, and then to a few fixed bit patterns until the value differs
    /// from the first value. This function returns `None` when we do not get two distinct constants.
    fn two_completions(
        &self,
        expr: &AstRef<'c>,
        constraints: &[AstRef<'c>],
    ) -> Result<Option<Vec<AstRef<'c>>>, ClarirsError> {
        let empty = HashMap::new();
        let assignments = match self.models.first() {
            Some(model) => model.assignments.as_ref(),
            None if constraints.is_empty() => &empty,
            None => return Ok(None),
        };
        let mut free: Vec<AstRef<'c>> = Vec::new();
        for var in collect_vars(expr)? {
            if assignments.contains_key(&var.hash()) {
                continue;
            }
            let name = match var.op() {
                AstOp::BVS(name, _) | AstOp::BoolS(name) => name,
                _ => return Ok(None),
            };
            // a constrained variable that the model misses is not free
            if constraints.iter().any(|c| c.variables().contains(name)) {
                return Ok(None);
            }
            free.push(var);
        }
        if free.is_empty() {
            return Ok(None);
        }
        let mut first: Option<AstRef<'c>> = None;
        for pattern in 0..COMPLETION_PATTERNS {
            let mut completed = assignments.clone();
            for (i, var) in free.iter().enumerate() {
                completed.insert(
                    var.hash(),
                    completion_value(expr.context(), var, pattern, i as u64)?,
                );
            }
            let value = expr.replace_by_hash(&completed)?.simplify()?;
            if !matches!(value.op(), AstOp::BVV(..) | AstOp::BoolV(..)) {
                return Ok(None);
            }
            match &first {
                None => first = Some(value),
                Some(a) if *a != value => return Ok(Some(vec![a.clone(), value])),
                Some(_) => {}
            }
        }
        Ok(None)
    }
}

/// The number of completions that `two_completions` tries.
const COMPLETION_PATTERNS: u64 = 8;

/// The value of the `index`-th free variable in completion `pattern`. The patterns are all zeros, all ones,
/// 0x55.., 0xaa.., and then fixed pseudo-random words for each variable.
fn completion_value<'c>(
    ctx: &'c Context<'c>,
    var: &AstRef<'c>,
    pattern: u64,
    index: u64,
) -> Result<AstRef<'c>, ClarirsError> {
    let word = |k: u64| completions::word(pattern, index, k);
    match var.op() {
        AstOp::BVS(_, size) => {
            let words = (0..size.div_ceil(64) as u64).map(word).collect();
            ctx.bvv(BitVec::new(words, *size)?)
        }
        AstOp::BoolS(_) => ctx.boolv(word(0) & 1 == 1),
        _ => Err(ClarirsError::UnsupportedOperation(
            "completion of a non-variable".to_string(),
        )),
    }
}

impl<'c, S: Solver<'c>> HasContext<'c> for ModelCacheMixin<'c, S> {
    fn context(&self) -> &'c Context<'c> {
        self.inner.context()
    }
}

impl<'c, S: Solver<'c>> Solver<'c> for ModelCacheMixin<'c, S> {
    fn add(&mut self, constraint: &AstRef<'c>) -> Result<(), ClarirsError> {
        // Adding a constraint only tightens the set. A satisfiable result may
        // no longer hold, so drop it; an unsatisfiable result stays
        // unsatisfiable, so keep it. Cached models that the new constraint
        // invalidates are pruned lazily on next use (see `valid_models`).
        if self.sat == Some(true) {
            self.sat = None;
        }
        self.clear_exhausted();
        if let Err(err) = self.inner.add(constraint) {
            self.clear_models();
            self.reset_implied();
            return Err(err);
        }
        if !self.models.is_empty() {
            self.pending.push(constraint.clone());
        }
        Ok(())
    }

    fn clear(&mut self) -> Result<(), ClarirsError> {
        self.sat = None;
        self.clear_models();
        self.clear_exhausted();
        self.reset_implied();
        self.inner.clear()
    }

    fn constraints(&self) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        self.inner.constraints()
    }

    fn plain_constraints(&self) -> Option<&[AstRef<'c>]> {
        self.inner.plain_constraints()
    }

    fn simplify(&mut self) -> Result<(), ClarirsError> {
        // Simplification rewrites the constraints; drop cached models rather
        // than reason about whether each still applies. Equivalence-preserving
        // simplification cannot change satisfiability, so keep `sat`.
        self.clear_models();
        self.clear_exhausted();
        self.reset_implied();
        self.inner.simplify()
    }

    fn satisfiable(&mut self) -> Result<bool, ClarirsError> {
        if let Some(sat) = self.sat {
            return Ok(sat);
        }
        self.try_direct_model(&[]);
        let sat = if !self.models.is_empty() {
            true
        } else if let Some(result) = scalar_bounds::feasible(&self.inner, &[]) {
            result
        } else {
            self.inner.satisfiable()?
        };
        self.sat = Some(sat);
        Ok(sat)
    }

    fn satisfiable_with_extra(&mut self, extra: &[AstRef<'c>]) -> Result<bool, ClarirsError> {
        if extra.is_empty() {
            return self.satisfiable();
        }
        // If the persistent set alone is unsatisfiable, so is any extension.
        if self.sat == Some(false) {
            return Ok(false);
        }
        // Temporary constraints must never discard a persistent witness.
        if self
            .valid_models()
            .iter()
            .any(|model| matches!(model.satisfies_extra(extra), Ok(true)))
        {
            return Ok(true);
        }
        if let Some(result) = scalar_bounds::feasible(&self.inner, extra) {
            return Ok(result);
        }
        // Cache miss: defer to the inner solver, which can check the extra
        // constraints incrementally (e.g. via Z3 assumptions).
        self.inner.satisfiable_with_extra(extra)
    }

    fn batch_eval_n(
        &mut self,
        exprs: &[AstRef<'c>],
        n: u32,
    ) -> Result<Vec<Vec<AstRef<'c>>>, ClarirsError> {
        if n == 0 || self.sat == Some(false) {
            return Ok(Vec::new());
        }

        if n == 1 {
            self.try_direct_model(exprs);
        }
        // Try to answer entirely from cached models. Each row comes from a
        // model verified to satisfy the constraints, so it is a genuine,
        // mutually consistent assignment; rows are deduplicated as tuples.
        let mut rows: Vec<Vec<AstRef<'c>>> = Vec::new();
        let mut seen: HashSet<Vec<u64>> = HashSet::new();
        for model in self.valid_models() {
            if let Some(row) = model.eval_row(exprs)
                && seen.insert(row.iter().map(|v| v.hash()).collect())
            {
                rows.push(row);
                if rows.len() == n as usize {
                    return Ok(rows);
                }
            }
        }

        // The cache could not fully answer the query; the inner solver is
        // authoritative. Warm the cache with a fresh model for next time.
        let results = self.inner.batch_eval_n(exprs, n)?;
        if !results.is_empty() {
            // A solution exists, so the constraints are satisfiable.
            self.sat = Some(true);
            if let Ok(constraints) = self.inner.constraint_snapshot() {
                self.cache_model(&constraints);
            }
        }
        Ok(results)
    }

    fn eval_n(&mut self, expr: &AstRef<'c>, n: u32) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        self.eval_n_impl(expr, n, false)
    }

    fn eval_unique(&mut self, expr: &AstRef<'c>) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        self.eval_n_impl(expr, 2, true)
    }

    fn eval_for_cardinality(
        &mut self,
        expr: &AstRef<'c>,
        limit: u32,
    ) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        self.eval_n_impl(expr, limit, true)
    }

    fn batch_eval(&mut self, exprs: &[AstRef<'c>]) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        if self.sat == Some(false) {
            return Err(ClarirsError::Unsat);
        }
        self.try_direct_model(exprs);
        if let Some(row) = self
            .valid_models()
            .iter()
            .find_map(|model| model.eval_row(exprs))
        {
            self.sat = Some(true);
            return Ok(row);
        }
        // On a partial hit forward the entire batch, including any cached columns.
        // The backend must draw all values from the same assignment.
        match self.inner.batch_eval(exprs) {
            Ok(results) => {
                self.sat = Some(true);
                Ok(results)
            }
            Err(ClarirsError::Unsat) => {
                self.sat = Some(false);
                Err(ClarirsError::Unsat)
            }
            Err(e) => Err(e),
        }
    }

    fn is_true(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        self.inner.is_true(expr)
    }

    fn is_false(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        self.inner.is_false(expr)
    }

    fn has_true(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        if let Some(result) = scalar_bounds::feasible(&self.inner, std::slice::from_ref(expr)) {
            return Ok(result);
        }
        self.inner.has_true(expr)
    }

    fn has_false(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        self.inner.has_false(expr)
    }

    fn min_unsigned(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        scalar_bounds::extreme(&self.inner, expr, Extremum::MinUnsigned)
            .unwrap_or_else(|| self.inner.min_unsigned(expr))
    }

    fn max_unsigned(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        scalar_bounds::extreme(&self.inner, expr, Extremum::MaxUnsigned)
            .unwrap_or_else(|| self.inner.max_unsigned(expr))
    }

    fn min_signed(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        scalar_bounds::extreme(&self.inner, expr, Extremum::MinSigned)
            .unwrap_or_else(|| self.inner.min_signed(expr))
    }

    fn max_signed(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        scalar_bounds::extreme(&self.inner, expr, Extremum::MaxSigned)
            .unwrap_or_else(|| self.inner.max_signed(expr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    /// Wraps a solver and counts how many times each cacheable query reaches
    /// it, so tests can assert that the cache short-circuits calls.
    #[derive(Clone, Debug)]
    struct CountingSolver<'c, S: Solver<'c>> {
        inner: S,
        satisfiable_calls: Rc<Cell<usize>>,
        eval_calls: Rc<Cell<usize>>,
        constraint_reads: Rc<Cell<usize>>,
        _marker: std::marker::PhantomData<&'c ()>,
    }

    impl<'c, S: Solver<'c>> CountingSolver<'c, S> {
        fn new(inner: S) -> Self {
            Self {
                inner,
                satisfiable_calls: Rc::new(Cell::new(0)),
                eval_calls: Rc::new(Cell::new(0)),
                constraint_reads: Rc::new(Cell::new(0)),
                _marker: std::marker::PhantomData,
            }
        }
    }

    impl<'c, S: Solver<'c>> HasContext<'c> for CountingSolver<'c, S> {
        fn context(&self) -> &'c Context<'c> {
            self.inner.context()
        }
    }

    impl<'c, S: Solver<'c>> Solver<'c> for CountingSolver<'c, S> {
        fn add(&mut self, constraint: &AstRef<'c>) -> Result<(), ClarirsError> {
            self.inner.add(constraint)
        }
        fn clear(&mut self) -> Result<(), ClarirsError> {
            self.inner.clear()
        }
        fn constraints(&self) -> Result<Vec<AstRef<'c>>, ClarirsError> {
            self.constraint_reads.set(self.constraint_reads.get() + 1);
            self.inner.constraints()
        }
        fn simplify(&mut self) -> Result<(), ClarirsError> {
            self.inner.simplify()
        }
        fn satisfiable(&mut self) -> Result<bool, ClarirsError> {
            self.satisfiable_calls.set(self.satisfiable_calls.get() + 1);
            self.inner.satisfiable()
        }
        fn is_true(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
            self.inner.is_true(expr)
        }
        fn is_false(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
            self.inner.is_false(expr)
        }
        fn has_true(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
            self.inner.has_true(expr)
        }
        fn has_false(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
            self.inner.has_false(expr)
        }
        fn min_unsigned(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            self.inner.min_unsigned(expr)
        }
        fn max_unsigned(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            self.inner.max_unsigned(expr)
        }
        fn min_signed(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            self.inner.min_signed(expr)
        }
        fn max_signed(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            self.inner.max_signed(expr)
        }
        fn eval_n(&mut self, expr: &AstRef<'c>, n: u32) -> Result<Vec<AstRef<'c>>, ClarirsError> {
            self.eval_calls.set(self.eval_calls.get() + 1);
            self.inner.eval_n(expr, n)
        }
    }

    #[test]
    fn verification_after_a_fork_is_private() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;
        let mut model = Model::new(HashMap::from([(x.hash(), five.clone())]));
        let pinned = ctx.eq_(&x, &five)?;
        assert!(model.satisfies(std::slice::from_ref(&pinned))?);
        let mut branch = model.clone();
        assert!(Arc::ptr_eq(&model.assignments, &branch.assignments));
        assert!(Arc::ptr_eq(&model.verified, &branch.verified));
        let positive = ctx.ugt(&x, &ctx.bvv(BitVec::from((0, 8)))?)?;
        assert!(branch.satisfies(&[pinned, positive.clone()])?);
        assert!(!model.verified.contains(&positive.hash()));
        assert!(branch.verified.contains(&positive.hash()));
        assert!(!model.satisfies(&[ctx.neq(&x, &five)?])?);
        assert_eq!(branch.eval(&x)?, five);
        Ok(())
    }

    #[test]
    fn test_model_eval_and_satisfies() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;

        let mut assignments = HashMap::new();
        assignments.insert(x.hash(), five.clone());
        let mut model = Model::new(assignments);

        // x + 1 under {x: 5} evaluates to 6.
        let expr = ctx.add(&x, &ctx.bvv(BitVec::from((1, 8)))?)?;
        assert_eq!(model.eval(&expr)?, ctx.bvv(BitVec::from((6, 8)))?);
        // An annotation that blocks simplification does not block evaluation.
        let blocked = expr.annotate([Annotation::new(
            AnnotationType::SimplificationAvoidance,
            false,
            false,
        )])?;
        assert_eq!(model.eval(&blocked)?, ctx.bvv(BitVec::from((6, 8)))?);

        // The model satisfies x == 5 but not x == 6.
        assert!(model.satisfies(&[ctx.eq_(&x, &five)?])?);
        assert!(!model.satisfies(&[ctx.eq_(&x, &ctx.bvv(BitVec::from((6, 8)))?)?])?);

        Ok(())
    }

    /// A model that does not cover a variable cannot decide a constraint on it,
    /// so `satisfies` conservatively returns false.
    #[test]
    fn test_model_partial_assignment_is_conservative() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;

        let mut assignments = HashMap::new();
        assignments.insert(x.hash(), ctx.bvv(BitVec::from((5, 8)))?);
        let mut model = Model::new(assignments);

        // Constraint references y, which the model doesn't assign.
        assert!(!model.satisfies(&[ctx.eq_(&y, &ctx.bvv(BitVec::from((1, 8)))?)?])?);
        Ok(())
    }

    #[test]
    fn test_satisfiable_is_cached() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = CountingSolver::new(ConcreteSolver::new(&ctx));
        let calls = inner.satisfiable_calls.clone();
        let mut solver = ModelCacheMixin::new(inner);

        assert!(solver.satisfiable()?);
        assert!(solver.satisfiable()?);
        // The second call is answered from the cache (a known model), so the
        // inner solver is only consulted once.
        assert_eq!(calls.get(), 1);
        Ok(())
    }

    #[test]
    fn test_exhausted_eval_n_is_not_resolved() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = CountingSolver::new(ConcreteSolver::new(&ctx));
        let eval_calls = inner.eval_calls.clone();
        let mut solver = ModelCacheMixin::new(inner);
        let expr = ctx.add(
            &ctx.bvv(BitVec::from((1, 8)))?,
            &ctx.bvv(BitVec::from((2, 8)))?,
        )?;

        // The solver returns fewer values than requested, so every solution is known.
        // The repeated query does not reach the backend.
        assert_eq!(solver.eval_n(&expr, 3)?.len(), 1);
        let calls = eval_calls.get();
        assert_eq!(solver.eval_n(&expr, 3)?.len(), 1);
        assert_eq!(eval_calls.get(), calls);

        // New constraints invalidate the record.
        solver.add(&ctx.true_()?)?;
        solver.eval_n(&expr, 3)?;
        assert!(eval_calls.get() > calls);
        Ok(())
    }

    #[test]
    fn test_eval_reuses_cached_model() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = CountingSolver::new(ConcreteSolver::new(&ctx));
        let eval_calls = inner.eval_calls.clone();
        let constraint_reads = inner.constraint_reads.clone();
        let mut solver = ModelCacheMixin::new(inner);

        let expr = ctx.add(
            &ctx.bvv(BitVec::from((1, 8)))?,
            &ctx.bvv(BitVec::from((2, 8)))?,
        )?;

        let first = solver.eval(&expr)?;
        // The first eval reaches the inner solver (once for the query itself,
        // once more to extract a model for the cache).
        let calls_after_first = eval_calls.get();
        assert!(calls_after_first >= 1);
        let second = solver.eval(&expr)?;
        assert_eq!(first, second);
        assert_eq!(first, ctx.bvv(BitVec::from((3, 8)))?);
        // ConcreteSolver has no variables, so the cached (empty) model can
        // evaluate the concrete expression and the second eval avoids the
        // inner solver entirely.
        assert_eq!(eval_calls.get(), calls_after_first);
        solver.add(&ctx.true_()?)?;
        assert!(solver.satisfiable_with_extra(&[ctx.true_()?])?);
        assert!(solver.satisfiable()?);
        assert_eq!(solver.eval(&expr)?, first);
        // Only the initial model extraction requires a constraint snapshot.
        assert_eq!(constraint_reads.get(), 1);
        Ok(())
    }

    #[test]
    fn test_clear_resets_cache() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = CountingSolver::new(ConcreteSolver::new(&ctx));
        let calls = inner.satisfiable_calls.clone();
        let mut solver = ModelCacheMixin::new(inner);

        assert!(solver.satisfiable()?);
        solver.clear()?;
        assert!(solver.satisfiable()?);
        // The cache was reset by clear(), so the inner solver is consulted
        // again.
        assert_eq!(calls.get(), 2);
        // Mutable access can replace the entire constraint set behind the cache.
        solver.inner_mut().clear()?;
        assert!(solver.satisfiable()?);
        assert_eq!(calls.get(), 3);
        Ok(())
    }

    /// A solver that keeps the constraints that it is given and counts `eval_n` calls.
    #[derive(Clone, Debug)]
    struct StoringSolver<'c> {
        inner: CountingSolver<'c, ConcreteSolver<'c>>,
        constraints: Vec<AstRef<'c>>,
    }

    impl<'c> HasContext<'c> for StoringSolver<'c> {
        fn context(&self) -> &'c Context<'c> {
            self.inner.context()
        }
    }

    impl<'c> Solver<'c> for StoringSolver<'c> {
        fn add(&mut self, constraint: &AstRef<'c>) -> Result<(), ClarirsError> {
            self.constraints.push(constraint.clone());
            Ok(())
        }
        fn clear(&mut self) -> Result<(), ClarirsError> {
            self.constraints.clear();
            Ok(())
        }
        fn constraints(&self) -> Result<Vec<AstRef<'c>>, ClarirsError> {
            Ok(self.constraints.clone())
        }
        fn simplify(&mut self) -> Result<(), ClarirsError> {
            Ok(())
        }
        fn satisfiable(&mut self) -> Result<bool, ClarirsError> {
            Ok(true)
        }
        fn is_true(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
            self.inner.is_true(expr)
        }
        fn is_false(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
            self.inner.is_false(expr)
        }
        fn has_true(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
            self.inner.has_true(expr)
        }
        fn has_false(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
            self.inner.has_false(expr)
        }
        fn min_unsigned(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            self.inner.min_unsigned(expr)
        }
        fn max_unsigned(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            self.inner.max_unsigned(expr)
        }
        fn min_signed(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            self.inner.min_signed(expr)
        }
        fn max_signed(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            self.inner.max_signed(expr)
        }
        fn eval_n(&mut self, expr: &AstRef<'c>, n: u32) -> Result<Vec<AstRef<'c>>, ClarirsError> {
            // we only count the queries for two solutions, and not the single evaluations of `cache_model`
            if n == 2 {
                self.inner.eval_n(expr, n)
            } else {
                self.inner.inner.eval_n(expr, n)
            }
        }
    }

    fn storing_cache<'c>(
        ctx: &'c Context<'c>,
    ) -> (ModelCacheMixin<'c, StoringSolver<'c>>, Rc<Cell<usize>>) {
        let inner = CountingSolver::new(ConcreteSolver::new(ctx));
        let calls = inner.eval_calls.clone();
        let solver = ModelCacheMixin::new(StoringSolver {
            inner,
            constraints: Vec::new(),
        });
        (solver, calls)
    }

    #[test]
    fn test_eval_unique_free_variable_without_backend() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = storing_cache(&ctx);
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;

        // without constraints, any assignment is a model
        let r = solver.eval_unique(&ctx.add(&x, &ctx.bvv(BitVec::from((1, 8)))?)?)?;
        assert_eq!(r.len(), 2);
        assert_ne!(r[0], r[1]);
        assert_eq!(calls.get(), 0);
        assert_eq!(solver.sat, Some(true));

        // a verified model for the constrained `y`, while `x` is still free
        solver.add(&ctx.eq_(&y, &five)?)?;
        let mut assignments = HashMap::new();
        assignments.insert(y.hash(), five.clone());
        solver.models.push(Model::new(assignments));
        assert_eq!(solver.eval_unique(&ctx.add(&x, &y)?)?.len(), 2);
        assert_eq!(calls.get(), 0);
        assert!(solver.eval_exhausted.is_empty());
        Ok(())
    }

    #[test]
    fn test_eval_unique_tries_more_completions() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = storing_cache(&ctx);
        let x = ctx.bvs("x", 8)?;
        // all zeros and all ones both give 0, and 0x55.. gives a different value
        let e = ctx.xor2(
            &ctx.and2(&x, &ctx.bvv(BitVec::from((1, 8)))?)?,
            &ctx.lshr(&x, &ctx.bvv(BitVec::from((7, 8)))?)?,
        )?;
        let r = solver.eval_unique(&e)?;
        assert_eq!(r.len(), 2);
        assert_ne!(r[0], r[1]);
        assert_eq!(calls.get(), 0);
        Ok(())
    }

    #[test]
    fn test_eval_unique_falls_back_to_backend() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = storing_cache(&ctx);
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;
        // we use `y < 6` instead of `y == 5`, because an equality would pin `y + 1` without the backend
        solver.add(&ctx.ult(&y, &ctx.bvv(BitVec::from((6, 8)))?)?)?;
        let mut assignments = HashMap::new();
        assignments.insert(y.hash(), five.clone());
        solver.models.push(Model::new(assignments));

        // without a free variable, the model only gives one value and the backend decides
        let _ = solver.eval_unique(&ctx.add(&y, &ctx.bvv(BitVec::from((1, 8)))?)?);
        assert_eq!(calls.get(), 1);
        // both completions agree, because `x <= 0xff` always holds
        let _ = solver.eval_unique(&ctx.ule(&x, &ctx.bvv(BitVec::from((0xff, 8)))?)?);
        assert_eq!(calls.get(), 2);
        // `y` under an annotation is the constrained `y`, and is not a free variable
        let y_anno = y.clone().annotate(std::iter::once(Annotation::new(
            AnnotationType::Uninitialized,
            true,
            true,
        )))?;
        let _ = solver.eval_unique(&ctx.add(&x, &y_anno)?);
        assert_eq!(calls.get(), 3);
        // without a model there is nothing to complete
        solver.models.clear();
        let _ = solver.eval_unique(&ctx.add(&x, &y)?);
        assert_eq!(calls.get(), 4);
        Ok(())
    }

    /// A solver that keeps constraints, answers `satisfiable` with a fixed verdict, and counts `eval_n`
    /// calls, which the solver cannot answer.
    #[derive(Clone, Debug)]
    struct StubSolver<'c> {
        ctx: &'c Context<'c>,
        zero_completion: bool,
        unknown_on_missing: bool,
        constraints: Vec<AstRef<'c>>,
        sat: bool,
        eval_calls: Rc<Cell<usize>>,
        last_limit: u32,
        batch_calls: usize,
        model: HashMap<u64, AstRef<'c>>,
        unique_targets: Rc<std::cell::RefCell<Vec<AstRef<'c>>>>,
    }

    impl<'c> HasContext<'c> for StubSolver<'c> {
        fn context(&self) -> &'c Context<'c> {
            self.ctx
        }
    }

    impl<'c> Solver<'c> for StubSolver<'c> {
        fn zero_completion(&self) -> bool {
            self.zero_completion
        }

        fn independent_solver(&self) -> Option<Self> {
            self.unknown_on_missing.then(|| {
                let mut probe = self.clone();
                probe.constraints.clear();
                probe
            })
        }

        fn add(&mut self, c: &AstRef<'c>) -> Result<(), ClarirsError> {
            self.constraints.push(c.clone());
            Ok(())
        }
        fn clear(&mut self) -> Result<(), ClarirsError> {
            self.constraints.clear();
            Ok(())
        }
        fn constraints(&self) -> Result<Vec<AstRef<'c>>, ClarirsError> {
            Ok(self.constraints.clone())
        }
        fn simplify(&mut self) -> Result<(), ClarirsError> {
            Ok(())
        }
        fn satisfiable(&mut self) -> Result<bool, ClarirsError> {
            Ok(self.sat)
        }
        fn is_true(&mut self, _: &AstRef<'c>) -> Result<bool, ClarirsError> {
            Ok(false)
        }
        fn is_false(&mut self, _: &AstRef<'c>) -> Result<bool, ClarirsError> {
            Ok(false)
        }
        fn has_true(&mut self, _: &AstRef<'c>) -> Result<bool, ClarirsError> {
            Ok(true)
        }
        fn has_false(&mut self, _: &AstRef<'c>) -> Result<bool, ClarirsError> {
            Ok(true)
        }
        fn min_unsigned(&mut self, e: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            Ok(e.clone())
        }
        fn max_unsigned(&mut self, e: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            Ok(e.clone())
        }
        fn min_signed(&mut self, e: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            Ok(e.clone())
        }
        fn max_signed(&mut self, e: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
            Ok(e.clone())
        }
        fn eval_n(&mut self, _: &AstRef<'c>, n: u32) -> Result<Vec<AstRef<'c>>, ClarirsError> {
            self.last_limit = n;
            self.eval_calls.set(self.eval_calls.get() + 1);
            if self.unknown_on_missing && n == 1 {
                return Err(ClarirsError::SolverUnknown("timeout".to_string()));
            }
            Err(ClarirsError::UnsupportedOperation("stub".to_string()))
        }
        fn eval_unique(&mut self, e: &AstRef<'c>) -> Result<Vec<AstRef<'c>>, ClarirsError> {
            self.unique_targets.borrow_mut().push(e.clone());
            self.eval_n(e, 2)
        }
        fn batch_eval(&mut self, exprs: &[AstRef<'c>]) -> Result<Vec<AstRef<'c>>, ClarirsError> {
            self.batch_calls += 1;
            exprs
                .iter()
                .map(|e| {
                    self.model
                        .get(&e.hash())
                        .cloned()
                        .ok_or(ClarirsError::UnsupportedOperation("stub".to_string()))
                })
                .collect()
        }
    }

    fn stub<'c>(
        ctx: &'c Context<'c>,
        sat: bool,
    ) -> (ModelCacheMixin<'c, StubSolver<'c>>, Rc<Cell<usize>>) {
        let calls = Rc::new(Cell::new(0));
        let inner = StubSolver {
            ctx,
            zero_completion: false,
            unknown_on_missing: false,
            constraints: Vec::new(),
            sat,
            eval_calls: calls.clone(),
            last_limit: 0,
            batch_calls: 0,
            model: HashMap::new(),
            unique_targets: Default::default(),
        };
        (ModelCacheMixin::new(inner), calls)
    }

    fn bv<'c>(ctx: &'c Context<'c>, v: u64, w: u32) -> Result<AstRef<'c>, ClarirsError> {
        ctx.bvv(BitVec::from((v, w)))
    }

    #[test]
    fn batch_eval_requires_one_complete_current_model() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, _) = stub(&ctx, true);
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let (one, two, three) = (bv(&ctx, 1, 8)?, bv(&ctx, 2, 8)?, bv(&ctx, 3, 8)?);
        let batch = [y.clone(), x.clone(), y.clone()];
        solver
            .models
            .push(Model::new(HashMap::from([(x.hash(), one.clone())])));
        solver
            .models
            .push(Model::new(HashMap::from([(y.hash(), two.clone())])));
        solver.inner.model = HashMap::from([(x.hash(), three.clone()), (y.hash(), one.clone())]);

        // Two incomplete models must never produce a mixed row.
        let backend = [one.clone(), three.clone(), one.clone()];
        assert_eq!(solver.batch_eval(&batch)?, backend);
        assert_eq!(solver.inner.batch_calls, 1);

        solver.models.push(Model::new(HashMap::from([
            (x.hash(), one.clone()),
            (y.hash(), two.clone()),
        ])));
        assert_eq!(solver.batch_eval(&batch)?, [two.clone(), one.clone(), two]);
        assert_eq!(solver.inner.batch_calls, 1);

        // Tightening the constraints invalidates the complete model.
        solver.add(&ctx.ugt(&x, &one)?)?;
        assert_eq!(solver.batch_eval(&batch)?, backend);
        assert_eq!(solver.inner.batch_calls, 2);
        Ok(())
    }

    #[test]
    fn two_completions_do_not_rebuild_a_verified_model() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = stub(&ctx, true);
        let x = ctx.bvs("wide", 128)?;
        let y = ctx.bvs("y", 8)?;
        let five = bv(&ctx, 5, 8)?;
        solver.add(&ctx.eq_(&y, &five)?)?;
        solver.inner.model.insert(y.hash(), five.clone());
        assert_eq!(solver.eval_unique(&y)?, vec![five.clone()]);
        assert_eq!(solver.inner.batch_calls, 1);
        let values = solver.eval_unique(&x)?;
        assert_eq!(values.len(), 2);
        assert_ne!(values[0], values[1]);
        assert_eq!(calls.get(), 0);
        assert_eq!(solver.inner.batch_calls, 1);
        assert!(!solver.eval_exhausted.contains_key(&x.hash()));
        assert_eq!(solver.eval_unique(&y)?, vec![five]);
        assert_eq!(solver.inner.batch_calls, 1);
        let mut branch = solver.clone();
        branch.add(&ctx.ult(&y, bv(&ctx, 5, 8)?)?)?;
        branch.inner.sat = false;
        assert!(!branch.satisfiable()?);
        assert!(branch.eval_unique(&x)?.is_empty());
        assert_eq!(solver.eval_unique(&x)?.len(), 2);
        Ok(())
    }

    #[test]
    fn pinned_values_reuse_only_verified_models() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = stub(&ctx, true);
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let five = bv(&ctx, 5, 8)?;
        let six = bv(&ctx, 6, 8)?;
        solver.inner.model.insert(x.hash(), five.clone());
        solver.add(&ctx.eq_(&x, &five)?)?;
        assert_eq!(solver.eval_unique(&x)?, vec![five.clone()]);
        assert_eq!(solver.inner.batch_calls, 1);

        let mut branch = solver.clone();
        let sum = ctx.add(&x, &six)?;
        assert_eq!(branch.eval_unique(&sum)?, vec![bv(&ctx, 11, 8)?]);
        assert_eq!(branch.inner.batch_calls, 1);

        // The old model lacks y, and y occurs in another new constraint.
        // Ask the backend for a new assignment, then check and cache it.
        branch.add(&ctx.ugt(&y, &five)?)?;
        branch.add(&ctx.eq_(&y, &six)?)?;
        branch.inner.model.insert(y.hash(), six.clone());
        assert_eq!(branch.eval_unique(&y)?, vec![six.clone()]);
        assert_eq!(branch.inner.batch_calls, 2);
        branch.add(&ctx.eq_(&x, &six)?)?;
        branch.inner.sat = false;
        assert!(branch.eval_unique(&y)?.is_empty());
        assert_eq!(branch.inner.batch_calls, 2);
        assert_eq!(solver.eval_unique(&sum)?, vec![bv(&ctx, 11, 8)?]);
        assert_eq!(solver.inner.batch_calls, 1);
        assert_eq!(calls.get(), 0);
        Ok(())
    }

    #[test]
    fn fresh_equality_extends_only_the_branch_model() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut parent, calls) = stub(&ctx, true);
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let five = bv(&ctx, 5, 8)?;
        let six = bv(&ctx, 6, 8)?;
        parent.inner.model.insert(x.hash(), five.clone());
        parent.add(&ctx.eq_(&x, &five)?)?;
        assert_eq!(parent.eval_unique(&x)?, vec![five.clone()]);
        let before = parent.models[0].signature;
        for equality in [ctx.eq_(&y, &six)?, ctx.eq_(&six, &y)?] {
            let mut branch = parent.clone();
            branch.add(&equality)?;
            assert_eq!(branch.eval_unique(&y)?, vec![six.clone()]);
            assert_eq!(branch.inner.batch_calls, 1);
            assert_eq!(branch.models[0].verified.len(), 2);
            assert_eq!(branch.models[0].assignments.get(&y.hash()), Some(&six));
            let expected = Model::new(HashMap::from([
                (x.hash(), five.clone()),
                (y.hash(), six.clone()),
            ]));
            assert_eq!(branch.models[0].signature, expected.signature);
            assert_eq!(parent.models[0].signature, before);
            assert!(!parent.models[0].assignments.contains_key(&y.hash()));
            assert_eq!(parent.models[0].verified.len(), 1);
            assert!(!branch.models[0].satisfies_extra(&[ctx.neq(&y, &six)?])?);
            branch.add(&ctx.eq_(&y, &five)?)?;
            branch.inner.sat = false;
            assert!(branch.eval_unique(&y)?.is_empty());
        }
        assert_eq!(calls.get(), 0);
        Ok(())
    }

    #[test]
    fn stale_or_incomplete_prefix_cannot_authorize_an_extension() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let three = bv(&ctx, 3, 8)?;
        let four = bv(&ctx, 4, 8)?;
        let mut model = Model::new(HashMap::from([(x.hash(), three.clone())]));
        let pin = ctx.eq_(&y, &four)?;
        assert!(!model.satisfies_or_extend(&[ctx.eq_(&x, &four)?, pin.clone()])?);
        assert!(!model.satisfies_or_extend(&[ctx.ugt(&y, &four)?, pin])?);
        assert!(!model.assignments.contains_key(&y.hash()));
        assert!(model.satisfies(&[ctx.eq_(&x, &three)?])?);
        Ok(())
    }

    #[test]
    fn implied_bit_ranges_are_private_after_a_fork() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut parent, _) = stub(&ctx, true);
        let x = ctx.bvs("x", 16)?;
        let y = ctx.bvs("y", 16)?;
        let low_x = ctx.eq_(&ctx.extract(&x, 7, 0)?, &bv(&ctx, 23, 8)?)?;
        let low_y = ctx.eq_(&ctx.extract(&y, 7, 0)?, &bv(&ctx, 17, 8)?)?;
        let nibble = ctx.extract(&y, 3, 0)?;
        parent.fold_constraints(std::slice::from_ref(&low_x))?;
        let mut child = parent.clone();
        assert!(Arc::ptr_eq(&parent.implied_bits, &child.implied_bits));
        assert!(Arc::ptr_eq(&parent.implied_vars, &child.implied_vars));
        let both = [low_x, low_y];
        assert_eq!(child.implied_form(&nibble, &both)?, Some(bv(&ctx, 1, 4)?));
        assert_eq!(parent.implied_form(&nibble, &both[..1])?, None);
        assert!(!Arc::ptr_eq(&parent.implied_bits, &child.implied_bits));
        assert!(!Arc::ptr_eq(&parent.implied_vars, &child.implied_vars));
        child.clear()?;
        assert_eq!(parent.implied_bits.len(), 1);
        assert!(child.implied_bits.is_empty());
        Ok(())
    }

    #[test]
    fn model_cache_forks_detach_on_new_answers() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut parent, calls) = stub(&ctx, true);
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let one = bv(&ctx, 1, 8)?;
        let two = bv(&ctx, 2, 8)?;
        parent.add(&ctx.eq_(&x, &one)?)?;
        let sum = ctx.add(&x, &one)?;
        assert_eq!(parent.eval_unique(&sum)?, vec![two.clone()]);
        let mut child = parent.clone();
        let mut sibling = parent.clone();
        assert_eq!(child.eval_unique(&sum)?, vec![two.clone()]);
        assert!(Arc::ptr_eq(&parent.eval_exhausted, &child.eval_exhausted));
        assert!(Arc::ptr_eq(&parent.implied, &child.implied));
        assert!(Arc::ptr_eq(&parent.derived, &child.derived));

        let diff = ctx.sub(&x, &one)?;
        assert_eq!(child.eval_unique(&diff)?, vec![bv(&ctx, 0, 8)?]);
        assert!(!Arc::ptr_eq(&parent.eval_exhausted, &child.eval_exhausted));
        assert!(!Arc::ptr_eq(&parent.implied, &child.implied));
        assert!(!Arc::ptr_eq(&parent.derived, &child.derived));
        assert!(Arc::ptr_eq(
            &parent.eval_exhausted[&sum.hash()],
            &child.eval_exhausted[&sum.hash()]
        ));
        assert!(!parent.eval_exhausted.contains_key(&diff.hash()));
        sibling.add(&ctx.eq_(&y, &two)?)?;
        assert!(sibling.eval_exhausted.is_empty());
        assert_eq!(sibling.eval_unique(&y)?, vec![two.clone()]);
        assert!(!parent.implied.contains_key(&y.hash()));
        sibling.clear()?;
        child.simplify()?;
        assert!(sibling.implied.is_empty() && child.implied.is_empty());
        assert_eq!(parent.eval_unique(&sum)?, vec![two]);
        assert_eq!(calls.get(), 0);
        Ok(())
    }

    #[test]
    fn cardinality_bound_needs_a_single_varying_input() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let k = |v| bv(&ctx, v, 8);
        let masked = ctx.and2(&x, &k(0x20)?)?;
        let high = ctx.lshr(&x, &k(7)?)?;
        let select = ctx.ite(&ctx.bools("choose")?, &k(10)?, &k(30)?)?;
        for term in [
            masked.clone(),
            high,
            ctx.shl(&x, &k(7)?)?,
            ctx.ashr(&x, &k(7)?)?,
            ctx.or2(&x, &k(0xfe)?)?,
            ctx.sub(&k(6)?, &select)?,
            ctx.concat([k(8)?, masked.clone()])?,
            ctx.extract(&x, 3, 3)?,
        ] {
            assert!(at_most_two_values(&term));
        }
        for term in [
            x.clone(),
            ctx.and2(&x, &k(3)?)?,
            ctx.or2(&x, &k(0xfc)?)?,
            ctx.shl(&x, &k(6)?)?,
            ctx.lshr(&x, &y)?,
            ctx.add(&masked, &select)?,
            ctx.ite(&ctx.bools("b")?, &k(3)?, &x)?,
            ctx.concat([select, masked.clone()])?,
        ] {
            assert!(!at_most_two_values(&term));
        }

        let (mut solver, _) = stub(&ctx, true);
        let both = ctx.add(&y, &masked)?;
        assert!(solver.eval_n(&both, 4).is_err());
        assert_eq!(solver.inner().last_limit, 4);
        solver.add(&ctx.eq_(&y, &k(3)?)?)?;
        assert!(solver.eval_for_cardinality(&both, 3).is_err());
        assert_eq!(solver.inner().last_limit, 2);
        assert!(solver.eval_exhausted.is_empty());
        Ok(())
    }

    #[test]
    fn test_cardinality_requires_enough_witnesses() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let (mut solver, calls) = stub(&ctx, true);
        let masked = ctx.and2(&x, &bv(&ctx, 3, 8)?)?;
        let witnesses = solver.eval_for_cardinality(&masked, 3)?;
        assert_eq!(witnesses.len(), 3);
        let mut distinct = std::collections::HashSet::new();
        for value in witnesses {
            let AstOp::BVV(v) = value.op() else {
                panic!("expected a constant")
            };
            let n = v.to_u64().unwrap();
            assert!(n < 4 && distinct.insert(n));
        }
        assert_eq!(calls.get(), 0);
        assert!(solver.eval_exhausted.is_empty());
        // The ordinary API continues to request backend values.
        assert!(solver.eval_n(&masked, 3).is_err());
        assert_eq!(calls.get(), 1);
        // A partial sample cannot prove the value set complete.
        let one_bit = ctx.and2(&x, &bv(&ctx, 1, 8)?)?;
        assert!(solver.eval_for_cardinality(&one_bit, 3).is_err());
        assert_eq!(calls.get(), 2);
        solver.add(&ctx.ult(&x, &bv(&ctx, 2, 8)?)?)?;
        assert!(solver.satisfiable()?);
        assert_eq!(solver.eval_for_cardinality(&y, 3)?.len(), 3);
        assert!(solver.eval_for_cardinality(&x, 3).is_err());
        assert_eq!(calls.get(), 3);
        Ok(())
    }

    #[test]
    fn cardinality_bound_follows_only_bits_surviving_shifts() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 16)?;
        let k = |v| bv(&ctx, v, 16);
        let word = ctx.sign_ext(&x, 8)?;
        let masked = ctx.and2(&word, k(0xff18)?)?;
        let signed = ctx.ashr(&masked, k(5)?)?;
        let unsigned = ctx.lshr(&masked, k(5)?)?;
        let (mut solver, calls) = stub(&ctx, true);
        solver.inner.zero_completion = true;
        for e in [
            signed,
            ctx.add(&unsigned, k(17)?)?,
            ctx.extract(&masked, 13, 5)?,
            ctx.or2(&masked, k(0x18)?)?,
            ctx.shl(ctx.extract(&word, 14, 7)?, bv(&ctx, 1, 8)?)?,
        ] {
            assert!(at_most_two_values(&e));
            assert_eq!(solver.eval_for_cardinality(&e, 3)?.len(), 2);
        }
        assert_eq!(calls.get(), 0);
        // A low bit, a carry into the selected bits, or a variable shift
        // still permits an additional outcome.
        for e in [
            ctx.ashr(&masked, k(4)?)?,
            ctx.lshr(&masked, k(4)?)?,
            ctx.extract(&masked, 13, 4)?,
            ctx.extract(ctx.add(&word, k(8)?)?, 11, 7)?,
            ctx.lshr(&masked, &y)?,
            ctx.and2(ctx.lshr(k(0x8000)?, &y)?, k(0x8080)?)?,
        ] {
            assert!(!at_most_two_values(&e));
        }
        Ok(())
    }

    #[test]
    fn bit_demand_proofs_cover_only_one_or_two_results() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("var", 4)?;
        let wide = ctx.sign_ext(&x, 4)?;
        let k = |n| bv(&ctx, n, 8);
        let mut proofs = 0;
        for mask in 0..=255u8 {
            let selected = ctx.and2(&wide, k(mask as u64)?)?;
            for count in 0..=8u32 {
                let n = k(count as u64)?;
                let values = (0..16)
                    .map(|x: u8| {
                        let extended = (((x << 4) as i8) >> 4) as u8;
                        let v = extended & mask;
                        [
                            v.checked_shl(count).unwrap_or(0),
                            v.checked_shr(count).unwrap_or(0),
                            ((v as i8) >> count.min(7)) as u8,
                            v.wrapping_add(9).checked_shr(count).unwrap_or(0),
                        ]
                    })
                    .collect::<Vec<_>>();
                for (pos, term) in [
                    ctx.shl(&selected, &n)?,
                    ctx.lshr(&selected, &n)?,
                    ctx.ashr(&selected, &n)?,
                    ctx.lshr(ctx.add(&selected, k(9)?)?, &n)?,
                ]
                .into_iter()
                .enumerate()
                {
                    let expected: HashSet<_> = values.iter().map(|row| row[pos]).collect();
                    if at_most_two_values(&term) {
                        assert!(expected.len() <= 2, "mask {mask}, shift {count}, op {pos}");
                        proofs += 1;
                    }
                }
            }
        }
        assert!(proofs > 4000);
        Ok(())
    }

    #[test]
    fn a_timed_out_missing_value_is_neither_retried_nor_cached() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = stub(&ctx, true);
        solver.inner_mut().zero_completion = true;
        solver.inner_mut().unknown_on_missing = true;
        let x = ctx.bvs("free", 8)?;
        let missing = (0..=255)
            .find(|v| {
                (0..COMPLETION_PATTERNS)
                    .all(|i| completions::word(i, x.hash_without_annotations(), 0) & 255 != *v)
            })
            .unwrap();
        let term = ctx.ite(
            ctx.eq_(&x, bv(&ctx, missing, 8)?)?,
            bv(&ctx, 4, 8)?,
            bv(&ctx, 6, 8)?,
        )?;
        for _ in 0..2 {
            assert!(matches!(
                solver.eval_for_cardinality(&term, 3),
                Err(ClarirsError::SolverUnknown(reason)) if reason == "timeout"
            ));
            assert!(solver.eval_exhausted.is_empty());
        }
        assert_eq!(calls.get(), 2);
        Ok(())
    }

    #[test]
    fn exact_pair_needs_a_bound_and_two_free_witnesses() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let k = |v| bv(&ctx, v, 8);
        let bit = ctx.and2(&x, k(4)?)?;
        let (mut solver, calls) = stub(&ctx, true);
        solver.inner_mut().zero_completion = true;
        // The zero assignment comes first, even if its value is larger.
        let reversed = ctx.sub(k(10)?, &bit)?;
        assert_eq!(
            solver.eval_for_cardinality(&reversed, 3)?,
            vec![k(10)?, k(6)?]
        );
        let twice = ctx.concat([bit.clone(), bit.clone()])?;
        assert!(at_most_two_values(&twice));
        assert_eq!(solver.eval_for_cardinality(&twice, 5)?.len(), 2);
        assert_eq!(calls.get(), 0);
        assert!(solver.eval_exhausted.is_empty());
        assert!(solver.eval_n(&reversed, 3).is_err());
        assert_eq!(calls.get(), 1);
        // The sign bit and all low bits are fixed after this shift.
        let shifted = ctx.lshr(ctx.and2(&x, k(0x7f)?)?, k(6)?)?.simplify()?;
        assert!(at_most_two_values(&shifted));
        assert_eq!(
            solver.eval_for_cardinality(&shifted, 3)?,
            vec![k(0)?, k(1)?]
        );
        // Independent bits and an outcome missed by every sample need the backend.
        let four = ctx.concat([bit.clone(), ctx.and2(&y, k(4)?)?])?;
        assert!(!at_most_two_values(&four));
        assert!(solver.eval_for_cardinality(&four, 5).is_err());
        let missing = (0..=255)
            .find(|v| {
                (0..COMPLETION_PATTERNS)
                    .all(|i| completions::word(i, x.hash_without_annotations(), 0) & 255 != *v)
            })
            .unwrap();
        let rare = ctx.ite(ctx.eq_(&x, k(missing)?)?, k(1)?, k(0)?)?;
        assert!(solver.eval_for_cardinality(&rare, 3).is_err());
        assert_eq!(calls.get(), 3);
        // A valid model is required, and the free variable must be disjoint.
        solver.add(&ctx.ult(&x, k(7)?)?)?;
        assert!(solver.satisfiable()?);
        assert!(solver.eval_for_cardinality(&bit, 3).is_err());
        assert_eq!(calls.get(), 4);
        let (mut unsat, _) = stub(&ctx, false);
        unsat.inner_mut().zero_completion = true;
        unsat.add(&ctx.eq_(&y, k(9)?)?)?;
        assert!(!unsat.satisfiable()?);
        assert!(unsat.eval_for_cardinality(&bit, 3)?.is_empty());
        Ok(())
    }

    #[test]
    fn test_disjoint_samples_need_a_satisfiable_persistent_set() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let four = bv(&ctx, 4, 8)?;
        let (mut solver, calls) = stub(&ctx, true);
        solver.add(&ctx.ult(&x, &four)?)?;
        assert!(solver.satisfiable()?);
        assert_eq!(solver.eval_unique(&ctx.add(&y, &four)?)?.len(), 2);
        assert_eq!(calls.get(), 0);
        // An assignment to a constrained variable cannot be chosen freely.
        assert!(solver.eval_unique(&x).is_err());
        assert_eq!(calls.get(), 1);
        solver.add(&ctx.neq(&y, &four)?)?;
        assert!(solver.eval_unique(&y).is_err());
        assert_eq!(calls.get(), 2);

        let (mut unsat, calls) = stub(&ctx, false);
        unsat.add(&ctx.false_()?)?;
        assert!(!unsat.satisfiable()?);
        assert!(unsat.eval_unique(&y)?.is_empty());
        assert_eq!(calls.get(), 0);
        Ok(())
    }

    #[test]
    fn test_eval_unique_passes_disjoint_implied_form() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, _) = stub(&ctx, true);
        let p = ctx.bvs("p", 8)?;
        let x = ctx.bvs("x", 8)?;
        solver.add(&ctx.eq_(&p, &bv(&ctx, 0x10, 8)?)?)?;
        // `p + x` with a pinned `p` shares no variable with the constraints, so the backend gets `0x10 + x`
        let _ = solver.eval_unique(&ctx.add(&p, &x)?);
        let form = ctx.add(&bv(&ctx, 0x10, 8)?, &x)?.simplify()?;
        assert_eq!(solver.inner.unique_targets.borrow().last(), Some(&form));
        // once `x` is constrained too, the backend gets the expression itself
        solver.add(&ctx.ult(&x, &bv(&ctx, 3, 8)?)?)?;
        let e = ctx.add(&p, &ctx.mul(&x, &bv(&ctx, 3, 8)?)?)?;
        let _ = solver.eval_unique(&e);
        assert_eq!(solver.inner.unique_targets.borrow().last(), Some(&e));
        Ok(())
    }

    #[test]
    fn test_implied_value_from_extract_equality() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = stub(&ctx, true);
        let x = ctx.bvs("x", 64)?;
        let lo = ctx.extract(&x, 31, 0)?;
        solver.add(&ctx.eq_(&lo, &bv(&ctx, 0x7fff0000, 32)?)?)?;
        // the high half of `x` never matters in `((x[31:0] ^ 0x1234) + 7)[15:0]`
        let expr = ctx.extract(
            &ctx.add(&ctx.xor2(&lo, &bv(&ctx, 0x1234, 32)?)?, &bv(&ctx, 7, 32)?)?,
            15,
            0,
        )?;
        assert_eq!(solver.eval_n(&expr, 3)?, vec![bv(&ctx, 0x123b, 16)?]);
        assert_eq!(calls.get(), 0);
        // the high half is free, so the backend decides
        let hi = ctx.extract(&x, 63, 32)?;
        assert!(solver.eval_n(&hi, 3).is_err());
        assert_eq!(calls.get(), 1);
        Ok(())
    }

    #[test]
    fn test_implied_value_reuses_folded_subexpressions() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = stub(&ctx, true);
        let x = ctx.bvs("x", 64)?;
        let r = ctx.bvs("r", 32)?;
        let lo = ctx.extract(&x, 31, 0)?;
        solver.add(&ctx.eq_(&lo, &bv(&ctx, 0x7fff0000, 32)?)?)?;
        // a growing chain over the pinned half, where a free `r` cancels at every step
        let mut e = ctx.xor2(&lo, &bv(&ctx, 0x55, 32)?)?;
        let mut expected = 0x7fff0000u64 ^ 0x55;
        for k in 0..40u64 {
            e = ctx.sub(&ctx.add(&ctx.xor2(&e, &bv(&ctx, k, 32)?)?, &r)?, &r)?;
            expected ^= k;
            let want = vec![bv(&ctx, expected, 32)?];
            assert_eq!(solver.eval_unique(&e)?, want);
            assert_eq!(solver.eval_n(&e, 3)?, want);
        }
        assert_eq!(calls.get(), 0);
        assert!(!solver.derived.is_empty());
        // a derived fact never answers a free value
        assert!(solver.eval_n(&ctx.add(&e, &r)?, 3).is_err());
        assert_eq!(calls.get(), 1);
        Ok(())
    }

    /// The memo of the implied substitution gives the same result as a fresh walk under the current map.
    fn check_implied_memo<'c, S: Solver<'c>>(
        solver: &ModelCacheMixin<'c, S>,
        queried: &[AstRef<'c>],
    ) -> Result<(), ClarirsError> {
        let mut memo = solver.implied_memo.lock().unwrap().clone();
        for q in queried {
            let fresh = q.replace_by_hash(&solver.implied)?;
            assert_eq!(
                q.replace_many_memo(&solver.implied, &mut memo, false)?
                    .hash(),
                fresh.hash()
            );
        }
        Ok(())
    }

    #[test]
    fn test_implied_memo_follows_map_changes() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, _) = stub(&ctx, true);
        let x = ctx.bvs("x", 64)?;
        let r = ctx.bvs("r", 32)?;
        let lo = ctx.extract(&x, 31, 0)?;
        solver.add(&ctx.eq_(&lo, &bv(&ctx, 0x7fff0000, 32)?)?)?;
        let mut queried = Vec::new();
        let mut folded = ctx.xor2(&lo, &bv(&ctx, 0x55, 32)?)?;
        let mut free = ctx.add(&lo, &r)?;
        let mut child = None;
        for k in 0..30u64 {
            // the expressions fold to a constant, keep `r`, and read a narrower slice of `x`
            folded = ctx.sub(&ctx.add(&ctx.xor2(&folded, &bv(&ctx, k, 32)?)?, &r)?, &r)?;
            free = ctx.xor2(&ctx.add(&free, &folded)?, &bv(&ctx, k, 32)?)?;
            let slice = ctx.add(&ctx.zero_ext(&ctx.extract(&x, 15, 8)?, 24)?, &free)?;
            for e in [&folded, &free, &slice] {
                solver.eval_n(e, 3).ok();
                queried.push(e.clone());
            }
            if k == 10 {
                child = Some(solver.clone());
            }
            if k == 20 {
                // a new pinned term that earlier walks passed through
                solver.add(&ctx.eq_(&r, &bv(&ctx, 9, 32)?)?)?;
            }
            check_implied_memo(&solver, &queried)?;
        }
        let mut child = child.unwrap();
        for e in &queried {
            child.eval_n(e, 3).ok();
        }
        check_implied_memo(&child, &queried)?;
        check_implied_memo(&solver, &queried)?;
        Ok(())
    }

    #[test]
    fn test_derived_facts_are_bounded() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, _) = stub(&ctx, true);
        let x = ctx.bvs("x", 8)?;
        solver.add(&ctx.eq_(&x, &bv(&ctx, 1, 8)?)?)?;
        for k in 0..(MAX_DERIVED_FACTS as u64 + 10) {
            let e = ctx.xor2(
                &ctx.add(&x, &bv(&ctx, k & 0xff, 8)?)?,
                &bv(&ctx, k >> 8, 8)?,
            )?;
            assert_eq!(
                solver.eval_unique(&e)?,
                vec![bv(&ctx, ((1 + k) & 0xff) ^ (k >> 8), 8)?]
            );
        }
        assert!(solver.derived.len() <= MAX_DERIVED_FACTS);
        Ok(())
    }

    #[test]
    fn test_implied_value_from_boolean_constraints() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = stub(&ctx, true);
        let a = ctx.bools("a")?;
        let b = ctx.bools("b")?;
        let y = ctx.bvs("y", 8)?;
        solver.add(&ctx.and2(&a, &ctx.eq_(&y, &bv(&ctx, 3, 8)?)?)?)?;
        solver.add(&ctx.not(&b)?)?;
        let expr = ctx.ite(&a, &ctx.ite(&b, &bv(&ctx, 1, 8)?, &y)?, &bv(&ctx, 2, 8)?)?;
        assert_eq!(solver.eval_n(&expr, 2)?, vec![bv(&ctx, 3, 8)?]);
        assert_eq!(calls.get(), 0);
        Ok(())
    }

    #[test]
    fn test_implied_value_needs_satisfiable_constraints() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = stub(&ctx, false);
        let x = ctx.bvs("x", 8)?;
        solver.add(&ctx.eq_(&x, &bv(&ctx, 1, 8)?)?)?;
        let expr = ctx.add(&x, &bv(&ctx, 1, 8)?)?;
        assert!(solver.eval_n(&expr, 2)?.is_empty());
        assert_eq!(calls.get(), 0);
        Ok(())
    }

    /// Every `x` with `x[11:0] == c` gives the value of the shortcut. The test covers all free bits.
    #[test]
    fn test_implied_value_brute_force() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 16)?;
        let pinned = ctx.extract(&x, 11, 0)?;
        let parts = [
            ctx.extract(&x, 7, 0)?,
            ctx.extract(&x, 11, 4)?,
            ctx.extract(&x, 15, 8)?,
        ];
        let mut seed: u64 = 0x9e3779b97f4a7c15;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut fired, mut declined) = (0, 0);
        for _ in 0..400 {
            let c = next() & 0xfff;
            let mut e = parts[(next() % 2) as usize].clone();
            for _ in 0..(next() % 6 + 1) {
                let k = bv(&ctx, next() & 0xff, 8)?;
                let other = parts[(next() % 3) as usize].clone();
                e = match next() % 6 {
                    0 => ctx.add(&e, &k)?,
                    1 => ctx.xor2(&e, &other)?,
                    2 => ctx.and2(&e, &k)?,
                    3 => ctx.mul(&e, &other)?,
                    4 => ctx.or2(&e, &k)?,
                    _ => ctx.ite(&ctx.ult(&other, &k)?, &e, &k)?,
                };
            }
            let (mut solver, _) = stub(&ctx, true);
            solver.add(&ctx.eq_(&pinned, &bv(&ctx, c, 12)?)?)?;
            let Ok(vals) = solver.eval_n(&e, 2) else {
                declined += 1;
                continue;
            };
            fired += 1;
            assert_eq!(vals.len(), 1);
            for h in 0..16u64 {
                let mut m = HashMap::new();
                m.insert(x.hash(), bv(&ctx, (h << 12) | c, 16)?);
                assert_eq!(e.replace_by_hash(&m)?.simplify()?, vals[0]);
            }
        }
        assert!(fired > 100 && declined > 20);
        Ok(())
    }

    #[test]
    fn test_implied_value_common_to_all_disjuncts() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let (mut solver, calls) = stub(&ctx, true);
        let x = ctx.bvs("x", 64)?;
        let s = ctx.bvs("s", 8)?;
        let b = ctx.bools("b")?;
        let lo = ctx.extract(&x, 31, 0)?;
        let pin = ctx.eq_(&lo, &bv(&ctx, 0x7fff0000, 32)?)?;
        let arm = |k: u64| -> Result<AstRef<'_>, ClarirsError> {
            ctx.and(vec![
                ctx.eq_(&s, &bv(&ctx, k, 8)?)?,
                pin.clone(),
                ctx.not(&b)?,
            ])
        };
        solver.add(&ctx.or(vec![arm(0)?, arm(1)?])?)?;
        let expr = ctx.ite(
            &b,
            &bv(&ctx, 1, 16)?,
            &ctx.extract(&ctx.add(&lo, &bv(&ctx, 7, 32)?)?, 15, 0)?,
        )?;
        assert_eq!(solver.eval_n(&expr, 2)?, vec![bv(&ctx, 7, 16)?]);
        assert_eq!(calls.get(), 0);
        // `s` differs between the disjuncts, so `s` is not pinned
        assert!(solver.eval_n(&s, 2).is_err());
        assert_eq!(calls.get(), 1);
        Ok(())
    }

    /// Every fact of a random And/Or constraint holds in every assignment satisfying it.
    #[test]
    fn test_facts_hold_in_every_model() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 4)?;
        let y = ctx.bvs("y", 4)?;
        let b = ctx.bools("b")?;
        let (solver, _) = stub(&ctx, true);
        let mut seed: u64 = 0x2545f4914f6cdd1d;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut nonempty = 0;
        for _ in 0..300 {
            let lit = |r: u64, k: u64| -> Result<AstRef<'_>, ClarirsError> {
                match r % 5 {
                    0 => ctx.eq_(&x, &bv(&ctx, k & 0xf, 4)?),
                    1 => ctx.eq_(&y, &bv(&ctx, k & 0xf, 4)?),
                    2 => ctx.eq_(&ctx.extract(&x, 1, 0)?, &bv(&ctx, k & 3, 2)?),
                    3 => Ok(b.clone()),
                    _ => ctx.not(&b),
                }
            };
            let mut disjuncts = Vec::new();
            for _ in 0..(next() % 3 + 2) {
                let mut conj = Vec::new();
                for _ in 0..(next() % 3 + 1) {
                    let (r, k) = (next(), next() % 3);
                    conj.push(lit(r, k)?);
                }
                disjuncts.push(ctx.and(conj)?);
            }
            let c = ctx.or(disjuncts)?;
            let facts = solver.facts(&c, &mut HashMap::new())?;
            if !facts.is_empty() {
                nonempty += 1;
            }
            for xv in 0..16u64 {
                for yv in 0..16u64 {
                    for bvl in [false, true] {
                        let mut m = HashMap::new();
                        m.insert(x.hash(), bv(&ctx, xv, 4)?);
                        m.insert(y.hash(), bv(&ctx, yv, 4)?);
                        m.insert(b.hash(), ctx.boolv(bvl)?);
                        if !c.replace_by_hash(&m)?.simplify()?.is_true() {
                            continue;
                        }
                        for (t, v) in facts.iter() {
                            assert_eq!(&t.replace_by_hash(&m)?.simplify()?, v);
                        }
                    }
                }
            }
        }
        assert!(nonempty > 50);
        Ok(())
    }
}
