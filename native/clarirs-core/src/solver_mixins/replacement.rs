use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::algorithms::replace::{ReplaceMemo, Replacements};
use crate::prelude::*;
use crate::solver::push_constraint;

/// The number of entries after which we clear the replacement memo.
const REPLACE_MEMO_MAX: usize = 1 << 20;

/// A solver mixin that applies expression replacements before delegating to
/// the inner solver. This mirrors claripy's `ReplacementFrontend`.
///
/// When constraints of the form `x == <concrete>` are added, the replacement
/// solver automatically extracts the mapping and uses it to simplify future
/// queries. Explicit replacements can also be added via
/// [`add_replacement`](Self::add_replacement).
///
/// The replacement dictionary maps AST hashes to their replacement `AstRef`
/// values. When a query is made, all known replacements are applied to the
/// expression in a single pass before forwarding to the inner solver.
#[derive(Clone, Debug)]
pub struct ReplacementSolver<'c, S: Solver<'c>> {
    inner: S,
    /// The constraints as added, before replacement. claripy's
    /// ReplacementFrontend reports the original constraints; only the inner
    /// solver sees the replaced forms. Callers rely on this: e.g. rebuilding a
    /// solver from `constraints()` must not pick up values substituted by the
    /// replacements.
    original_constraints: Arc<Vec<AstRef<'c>>>,
    /// Solver branches share the indexes until a mapping changes.
    table: Arc<ReplacementTable<'c>>,
    /// Whether a replacement also applies to the expressions that only differ from its key in annotations.
    /// In this mode the solver matches whole nodes by hash, and a rebuilt node loses its annotations.
    ignore_annotations: bool,
    /// Whether to automatically extract replacements from `x == <concrete>` constraints.
    auto_replace: bool,
    /// The running hash of the original constraints in insertion order.
    constraints_hash: u64,
    /// The results of the replacement walk under `table`, which we keep across queries.
    /// Clones share the memo until one of the clones changes its map and starts a new memo.
    memo: Arc<Mutex<ReplaceMemo<'c>>>,
    _marker: std::marker::PhantomData<&'c ()>,
}

/// Keep all the indexes for a replacement together so a branch detaches
/// them in one operation. Derived results live in the separate walk memo.
#[derive(Clone, Debug, Default)]
struct ReplacementTable<'c> {
    /// Populated only when annotations participate in matching.
    exact: Replacements<'c>,
    /// Includes the annotation-free alias of each annotated key.
    by_hash: HashMap<u64, AstRef<'c>>,
    /// Full hash -> annotation-free hash, for removal.
    bare_aliases: HashMap<u64, u64>,
    /// Order-independent part of the solver signature.
    hash: u64,
}

impl<'c> ReplacementTable<'c> {
    fn insert(&mut self, key: u64, new: AstRef<'c>) {
        self.hash = self.hash.wrapping_add(entry_hash(key, &new));
        if let Some(old) = self.by_hash.insert(key, new) {
            self.hash = self.hash.wrapping_sub(entry_hash(key, &old));
        }
    }

    fn remove(&mut self, key: u64) {
        if let Some(old) = self.by_hash.remove(&key) {
            self.hash = self.hash.wrapping_sub(entry_hash(key, &old));
        }
    }
}

/// The splitmix64 finalizer.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn entry_hash(key: u64, value: &AstRef<'_>) -> u64 {
    mix(key ^ mix(value.hash()))
}

impl<'c, S: Solver<'c>> ReplacementSolver<'c, S> {
    pub fn new(inner: S) -> Self {
        Self::new_with_options(inner, true)
    }

    pub fn new_with_options(inner: S, auto_replace: bool) -> Self {
        Self {
            inner,
            original_constraints: Arc::default(),
            table: Arc::default(),
            ignore_annotations: false,
            auto_replace,
            constraints_hash: 0,
            memo: Arc::default(),
            _marker: std::marker::PhantomData,
        }
    }

    /// The hash of the constraint sequence and the hash of the replacement map.
    /// Equal signatures mean equal solver content.
    pub fn signature(&self) -> (u64, u64) {
        (self.constraints_hash, self.table.hash)
    }

    /// Invalidate the walk memo once per update, including a bulk import.
    fn table_mut(&mut self) -> &mut ReplacementTable<'c> {
        self.memo = Arc::default();
        Arc::make_mut(&mut self.table)
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Whether replacements are automatically extracted from `x == <concrete>`
    /// style constraints as they are added.
    pub fn auto_replace(&self) -> bool {
        self.auto_replace
    }

    pub fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }

    pub fn ignore_annotations(&self) -> bool {
        self.ignore_annotations
    }

    /// Switch between exact matching and annotation-insensitive matching. We cannot switch back to
    /// exact matching once replacements are registered.
    pub fn set_ignore_annotations(&mut self, ignore_annotations: bool) -> Result<(), ClarirsError> {
        if ignore_annotations == self.ignore_annotations {
            return Ok(());
        }
        if !ignore_annotations && !self.table.by_hash.is_empty() {
            return Err(ClarirsError::UnsupportedOperation(
                "ignore_annotations cannot be turned off on a solver with replacements".to_string(),
            ));
        }
        self.table_mut().exact.clear();
        self.ignore_annotations = ignore_annotations;
        Ok(())
    }

    /// Add an explicit replacement mapping: occurrences of `old` will be
    /// replaced with `new` in all future queries.
    pub fn add_replacement(&mut self, old: AstRef<'c>, new: AstRef<'c>) {
        let exact = !self.ignore_annotations;
        let table = self.table_mut();
        if exact {
            table.exact.insert(old.clone(), new.clone());
        }
        let hash = old.hash();
        let bare = old.hash_without_annotations();
        if bare != hash {
            table.insert(bare, new.clone());
            table.bare_aliases.insert(hash, bare);
        }
        table.insert(hash, new);
    }

    /// Remove specific replacements by their hashes.
    pub fn remove_replacements(&mut self, hashes: &[u64]) {
        if hashes.is_empty() {
            return;
        }
        let table = self.table_mut();
        table.exact.retain(|old, _| !hashes.contains(&old.hash()));
        for hash in hashes {
            table.remove(*hash);
            if let Some(bare) = table.bare_aliases.remove(hash) {
                table.remove(bare);
            }
        }
    }

    /// Clear all replacements.
    pub fn clear_replacements(&mut self) {
        self.table = Arc::default();
        self.memo = Arc::default();
    }

    /// Copy every replacement of `other` into this solver. A solver that matches exactly cannot import
    /// from a solver that ignores annotations.
    pub fn import_replacements(&mut self, other: &Self) -> Result<(), ClarirsError> {
        if Arc::ptr_eq(&self.table, &other.table)
            || (other.table.by_hash.is_empty() && other.table.exact.is_empty())
        {
            return Ok(());
        }
        let exact = !self.ignore_annotations;
        if exact && other.ignore_annotations {
            return Err(ClarirsError::UnsupportedOperation(
                "cannot import replacements from a solver that ignores annotations".to_string(),
            ));
        }
        // Merges usually start by importing one parent into an empty solver.
        // Reuse its indexes when import is identical to a branch. An ordinary
        // import does not transfer the source's annotation-removal aliases.
        if self.ignore_annotations == other.ignore_annotations
            && self.table.by_hash.is_empty()
            && self.table.exact.is_empty()
            && self.table.bare_aliases.is_empty()
            && other.table.bare_aliases.is_empty()
        {
            self.table = Arc::clone(&other.table);
            self.memo = Arc::clone(&other.memo);
            return Ok(());
        }
        let table = self.table_mut();
        if exact {
            for (old, new) in other.table.exact.iter() {
                table.exact.insert(old.clone(), new.clone());
            }
        }
        for (hash, new) in &other.table.by_hash {
            table.insert(*hash, new.clone());
        }
        Ok(())
    }

    /// The replacement registered for `ast`, if any.
    pub fn get_replacement(&self, ast: &AstRef<'c>) -> Option<AstRef<'c>> {
        if !self.ignore_annotations {
            return self.table.exact.get(ast).cloned();
        }
        self.table
            .by_hash
            .get(&ast.hash())
            .or_else(|| self.table.by_hash.get(&ast.hash_without_annotations()))
            .cloned()
    }

    /// Get the current replacement map (hash → AstRef).
    pub fn replacements(&self) -> &HashMap<u64, AstRef<'c>> {
        &self.table.by_hash
    }

    /// Apply known replacements to an AstRef.
    pub fn apply_replacements(&self, ast: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        if self.ignore_annotations {
            self.apply_replacements_loose(ast)
        } else {
            ast.replace_many(&self.table.exact)
        }
    }

    /// Apply known replacements to an AstRef, ignoring annotations.
    ///
    /// `Add` is n-ary and flattened, so a caller that registered `a + b` finds no such
    /// node inside `Add[a, b, c]`. Mirror what they meant: when the first two operands
    /// of the top-level sum have a replacement, apply it and keep the rest.
    fn apply_replacements_loose(&self, ast: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        if self.table.by_hash.is_empty() {
            return Ok(ast.clone());
        }
        let ast = if let AstOp::Add(args) = ast.op()
            && args.len() > 2
        {
            let prefix = ast.context().add(&args[0], &args[1])?;
            match self.get_replacement(&prefix) {
                Some(replaced) => {
                    let mut rest = Vec::with_capacity(args.len() - 1);
                    rest.push(replaced);
                    rest.extend(args[2..].iter().cloned());
                    ast.context().add_many(rest)?
                }
                None => ast.clone(),
            }
        } else {
            ast.clone()
        };
        let mut memo = self.memo.lock().unwrap();
        if memo.len() > REPLACE_MEMO_MAX {
            memo.clear();
        }
        ast.replace_many_memo(&self.table.by_hash, &mut memo, true)
    }

    /// Try to extract a replacement from an equality constraint like `sym == concrete`.
    fn try_extract_replacement(&mut self, constraint: &AstRef<'c>) {
        match constraint.op() {
            AstOp::Eq(lhs, rhs) => {
                if lhs.symbolic() && !rhs.symbolic() {
                    self.add_replacement(lhs.clone(), rhs.clone());
                } else if !lhs.symbolic() && rhs.symbolic() {
                    self.add_replacement(rhs.clone(), lhs.clone());
                }
            }
            AstOp::Not(inner) => {
                // Not(x) means x is false
                if inner.symbolic()
                    && let Ok(false_val) = constraint.context().false_()
                {
                    self.add_replacement(inner.clone(), false_val);
                }
            }
            _ => {}
        }
    }
}

impl<'c, S: Solver<'c>> HasContext<'c> for ReplacementSolver<'c, S> {
    fn context(&self) -> &'c Context<'c> {
        self.inner.context()
    }
}

impl<'c, S: Solver<'c>> Solver<'c> for ReplacementSolver<'c, S> {
    fn add(&mut self, constraint: &AstRef<'c>) -> Result<(), ClarirsError> {
        if self.auto_replace {
            self.try_extract_replacement(constraint);
        }

        push_constraint(&mut self.original_constraints, constraint);
        self.constraints_hash = mix(self.constraints_hash.rotate_left(5) ^ constraint.hash());
        let replaced = self.apply_replacements(constraint)?;
        self.inner.add(&replaced)
    }

    fn clear(&mut self) -> Result<(), ClarirsError> {
        self.original_constraints = Arc::default();
        self.constraints_hash = 0;
        self.inner.clear()
    }

    fn constraints(&self) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        Ok(self.original_constraints.as_ref().clone())
    }

    fn constraint_snapshot(&self) -> Result<Arc<Vec<AstRef<'c>>>, ClarirsError> {
        Ok(self.original_constraints.clone())
    }

    fn simplify(&mut self) -> Result<(), ClarirsError> {
        self.inner.simplify()
    }

    fn satisfiable(&mut self) -> Result<bool, ClarirsError> {
        self.inner.satisfiable()
    }

    fn satisfiable_with_extra(&mut self, extra: &[AstRef<'c>]) -> Result<bool, ClarirsError> {
        let replaced = extra
            .iter()
            .map(|c| self.apply_replacements(c))
            .collect::<Result<Vec<_>, _>>()?;
        self.inner.satisfiable_with_extra(&replaced)
    }

    fn eval_n(&mut self, expr: &AstRef<'c>, n: u32) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.eval_n(&replaced, n)
    }

    fn eval_unique(&mut self, expr: &AstRef<'c>) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.eval_unique(&replaced)
    }

    fn eval_for_cardinality(
        &mut self,
        expr: &AstRef<'c>,
        limit: u32,
    ) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.eval_for_cardinality(&replaced, limit)
    }

    fn batch_eval(&mut self, exprs: &[AstRef<'c>]) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        let replaced = exprs
            .iter()
            .map(|e| self.apply_replacements(e))
            .collect::<Result<Vec<_>, _>>()?;
        self.inner.batch_eval(&replaced)
    }

    fn is_true(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.is_true(&replaced)
    }

    fn is_false(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.is_false(&replaced)
    }

    fn has_true(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.has_true(&replaced)
    }

    fn has_false(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.has_false(&replaced)
    }

    fn min_unsigned(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.min_unsigned(&replaced)
    }

    fn max_unsigned(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.max_unsigned(&replaced)
    }

    fn min_signed(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.min_signed(&replaced)
    }

    fn max_signed(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        let replaced = self.apply_replacements(expr)?;
        self.inner.max_signed(&replaced)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::AstFactory;

    fn anno() -> std::sync::Arc<Annotation> {
        Annotation::new(AnnotationType::Uninitialized, true, true)
    }

    #[test]
    fn test_replacement_ignores_annotations_on_lookup() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = ReplacementSolver::new(ConcreteSolver::new(&ctx));
        solver.set_ignore_annotations(true)?;
        let x = ctx.bvs("x", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;
        solver.add_replacement(x.clone(), five.clone());

        let annotated = x.clone().annotate(std::iter::once(anno()))?;
        assert_ne!(annotated.hash(), x.hash());
        assert_eq!(solver.eval(&annotated)?, five);
        assert_eq!(solver.get_replacement(&annotated), Some(five));
        Ok(())
    }

    #[test]
    fn test_replacement_registered_on_annotated_fires_on_bare() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = ReplacementSolver::new(ConcreteSolver::new(&ctx));
        solver.set_ignore_annotations(true)?;
        let x = ctx.bvs("x", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;
        let annotated = x.clone().annotate(std::iter::once(anno()))?;
        solver.add_replacement(annotated.clone(), five.clone());

        assert_eq!(solver.eval(&x)?, five);
        solver.remove_replacements(&[annotated.hash()]);
        assert!(solver.replacements().is_empty());
        Ok(())
    }

    #[test]
    fn test_replacement_keeps_annotations_by_default() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = ReplacementSolver::new(ConcreteSolver::new(&ctx));
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;
        solver.add_replacement(x.clone(), five.clone());

        let annotated = x.clone().annotate(std::iter::once(anno()))?;
        assert_eq!(solver.get_replacement(&annotated), None);
        assert_eq!(solver.apply_replacements(&annotated)?.hash(), annotated.hash());
        let sum = ctx.add(&x, &y)?.annotate(std::iter::once(anno()))?;
        let replaced = solver.apply_replacements(&sum)?;
        assert_eq!(replaced.annotations().len(), 1);
        assert!(replaced.variables().is_disjoint(x.variables()));

        solver.set_ignore_annotations(true)?;
        assert_eq!(solver.get_replacement(&annotated), Some(five));
        assert!(solver.set_ignore_annotations(false).is_err());
        Ok(())
    }

    #[test]
    fn test_replacement_of_flattened_add_prefix() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = ReplacementSolver::new(ConcreteSolver::new(&ctx));
        solver.set_ignore_annotations(true)?;
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let z = ctx.bvs("z", 8)?;
        let seven = ctx.bvv(BitVec::from((7, 8)))?;
        solver.add_replacement(ctx.add(&x, &y)?, seven.clone());

        let sum = ctx.add_many([x.clone(), y.clone(), z.clone()])?;
        assert!(matches!(sum.op(), AstOp::Add(a) if a.len() == 3));
        let replaced = solver.apply_replacements(&sum)?;
        assert!(replaced.variables().is_disjoint(x.variables()));
        assert!(replaced.variables().is_superset(z.variables()));
        Ok(())
    }

    #[test]
    fn first_import_shares_the_map_but_not_constraints() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let one = ctx.bvv(BitVec::from((1, 8)))?;
        let two = ctx.bvv(BitVec::from((2, 8)))?;
        for loose in [false, true] {
            let mut src = ReplacementSolver::new(ConcreteSolver::new(&ctx));
            let mut dst = ReplacementSolver::new(ConcreteSolver::new(&ctx));
            src.set_ignore_annotations(loose)?;
            dst.set_ignore_annotations(loose)?;
            src.add(&ctx.true_()?)?;
            src.add_replacement(x.clone(), one.clone());
            assert_eq!(src.apply_replacements(&x)?, one);
            dst.import_replacements(&src)?;
            dst.remove_replacements(&[]);
            assert!(Arc::ptr_eq(&src.table, &dst.table));
            assert_eq!(src.constraints()?.len(), 1);
            assert!(dst.constraints()?.is_empty());
            assert_eq!(dst.apply_replacements(&x)?, one);
            src.add_replacement(x.clone(), two.clone());
            assert!(!Arc::ptr_eq(&src.table, &dst.table));
            assert_eq!(dst.apply_replacements(&x)?, one);
            assert_eq!(src.apply_replacements(&x)?, two);
            dst.remove_replacements(&[x.hash()]);
            assert_eq!(dst.apply_replacements(&x)?, x);
            assert_eq!(src.apply_replacements(&x)?, two);
        }
        Ok(())
    }

    #[test]
    fn first_import_preserves_the_receivers_annotation_mode() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut src = ReplacementSolver::new(ConcreteSolver::new(&ctx));
        let mut dst = ReplacementSolver::new(ConcreteSolver::new(&ctx));
        let x = ctx.bvs("x", 8)?;
        let tagged = x.clone().annotate([anno()])?;
        let one = ctx.bvv(BitVec::from((1, 8)))?;
        src.add_replacement(tagged.clone(), one.clone());
        dst.set_ignore_annotations(true)?;
        dst.import_replacements(&src)?;
        assert!(!Arc::ptr_eq(&src.table, &dst.table));
        assert_eq!(dst.apply_replacements(&x)?, one);
        assert_eq!(src.apply_replacements(&x)?, x);
        assert_eq!(src.apply_replacements(&tagged)?, one);
        Ok(())
    }

    #[test]
    fn test_import_replacements() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut a = ReplacementSolver::new(ConcreteSolver::new(&ctx));
        let mut b = ReplacementSolver::new(ConcreteSolver::new(&ctx));
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let one = ctx.bvv(BitVec::from((1, 8)))?;
        let two = ctx.bvv(BitVec::from((2, 8)))?;
        a.add_replacement(x.clone(), one.clone());
        b.add_replacement(y.clone(), two.clone());
        a.import_replacements(&b)?;
        assert_eq!(a.eval(&ctx.add(&x, &y)?)?, ctx.bvv(BitVec::from((3, 8)))?);
        Ok(())
    }

    #[test]
    fn test_replacement_solver_basic() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = ConcreteSolver::new(&ctx);
        let mut solver = ReplacementSolver::new(inner);

        let x = ctx.bvs("x", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;

        // Add explicit replacement: x -> 5
        solver.add_replacement(x.clone(), five.clone());

        // Evaluating x should now return 5
        let result = solver.eval(&x)?;
        assert_eq!(result, five);

        Ok(())
    }

    #[test]
    fn test_replacement_solver_auto_extract() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = ConcreteSolver::new(&ctx);
        let mut solver = ReplacementSolver::new(inner);

        let x = ctx.bvs("x", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;

        // Add constraint: x == 5 (should auto-extract replacement)
        let eq_constraint = ctx.eq_(&x, &five)?;
        solver.add(&eq_constraint)?;

        // Evaluating x should now return 5
        let result = solver.eval(&x)?;
        assert_eq!(result, five);

        Ok(())
    }

    #[test]
    fn test_replacement_solver_expression() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = ConcreteSolver::new(&ctx);
        let mut solver = ReplacementSolver::new(inner);

        let x = ctx.bvs("x", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;
        let three = ctx.bvv(BitVec::from((3, 8)))?;

        // Replace x with 5
        solver.add_replacement(x.clone(), five.clone());

        // Evaluating x + 3 should return 8
        let expr = ctx.add(&x, &three)?;
        let result = solver.eval(&expr)?;
        let expected = ctx.bvv(BitVec::from((8, 8)))?;
        assert_eq!(result, expected);

        Ok(())
    }

    #[test]
    fn test_replacement_solver_clear() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = ConcreteSolver::new(&ctx);
        let mut solver = ReplacementSolver::new(inner);

        let x = ctx.bvs("x", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;

        solver.add_replacement(x.clone(), five.clone());
        assert!(!solver.replacements().is_empty());

        solver.clear_replacements();
        assert!(solver.replacements().is_empty());

        Ok(())
    }

    #[test]
    fn test_replacement_solver_bool() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = ConcreteSolver::new(&ctx);
        let mut solver = ReplacementSolver::new(inner);

        let x = ctx.bools("x")?;

        // Replace x with true
        solver.add_replacement(x.clone(), ctx.true_()?);

        assert!(solver.is_true(&x)?);
        assert!(!solver.is_false(&x)?);

        Ok(())
    }

    #[test]
    fn test_replacement_solver_auto_replace_disabled() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = ConcreteSolver::new(&ctx);
        // auto_replace = false: `x == 5` should NOT register a replacement.
        let mut solver = ReplacementSolver::new_with_options(inner, false);
        assert!(!solver.auto_replace());

        let x = ctx.bvs("x", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;

        let eq_constraint = ctx.eq_(&x, &five)?;
        solver.add(&eq_constraint)?;

        // No replacement was extracted, so the map stays empty.
        assert!(solver.replacements().is_empty());

        // Explicit replacements still work regardless of auto_replace.
        solver.add_replacement(x.clone(), five.clone());
        assert_eq!(solver.eval(&x)?, five);

        Ok(())
    }

    #[test]
    fn replacement_branch_preserves_original_constraint_snapshot() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut source = ReplacementSolver::new(ConcreteSolver::new(&ctx));
        let x = ctx.bvs("x", 8)?;
        let one = ctx.bvv(BitVec::from((1, 8)))?;
        let assignment = ctx.eq_(&x, &one)?;
        source.add(&assignment)?;
        let saved = source.constraint_snapshot()?;
        let mut branch = source.clone();
        assert!(Arc::ptr_eq(&saved, &branch.constraint_snapshot()?));
        branch.add(&ctx.true_()?)?;
        assert_eq!(branch.constraints()?.len(), 2);
        assert_eq!(source.constraints()?, vec![assignment.clone()]);
        source.clear()?;
        assert!(source.constraints()?.is_empty());
        assert_eq!(saved.as_slice(), &[assignment]);
        assert_eq!(branch.constraints()?.len(), 2);
        Ok(())
    }

    #[test]
    fn test_replacement_solver_reports_original_constraints() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let inner = ConcreteSolver::new(&ctx);
        let mut solver = ReplacementSolver::new(inner);

        let x = ctx.bvs("x", 8)?;
        let one = ctx.bvv(BitVec::from((1, 8)))?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;
        let six = ctx.bvv(BitVec::from((6, 8)))?;

        // x == 5 auto-extracts the replacement x -> 5.
        let eq = ctx.eq_(&x, &five)?;
        solver.add(&eq)?;
        // x + 1 == 6 folds to `true` once x is replaced by 5, but constraints()
        // must report the original form, not the replaced one.
        let derived = ctx.eq_(&ctx.add(&x, &one)?, &six)?;
        solver.add(&derived)?;

        let constraints = solver.constraints()?;
        assert!(constraints.contains(&eq));
        assert!(constraints.contains(&derived));

        solver.clear()?;
        assert!(solver.constraints()?.is_empty());

        Ok(())
    }

    #[test]
    fn test_signature_tracks_content() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = ReplacementSolver::new_with_options(ConcreteSolver::new(&ctx), false);
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;
        let six = ctx.bvv(BitVec::from((6, 8)))?;

        let empty = solver.signature();
        solver.add(&ctx.eq_(&x, &five)?)?;
        let one_constraint = solver.signature();
        assert_ne!(empty, one_constraint);

        solver.add_replacement(y.clone(), five.clone());
        let repl_five = solver.signature();
        assert_ne!(one_constraint, repl_five);
        // overwriting a key keeps the count and changes the content
        solver.add_replacement(y.clone(), six.clone());
        assert_eq!(solver.replacements().len(), 1);
        assert_ne!(repl_five, solver.signature());
        solver.add_replacement(y.clone(), five.clone());
        assert_eq!(repl_five, solver.signature());

        // the same map that is built in a different order has the same hash
        let mut other = ReplacementSolver::new_with_options(ConcreteSolver::new(&ctx), false);
        other.add(&ctx.eq_(&x, &five)?)?;
        other.add_replacement(x.clone(), six.clone());
        other.add_replacement(y.clone(), five.clone());
        solver.add_replacement(x.clone(), six.clone());
        assert_eq!(solver.signature(), other.signature());

        solver.remove_replacements(&[x.hash()]);
        assert_eq!(solver.signature(), repl_five);
        solver.clear_replacements();
        assert_eq!(solver.signature(), one_constraint);
        solver.clear()?;
        assert_eq!(solver.signature(), empty);

        Ok(())
    }

    /// Build `x*k + y_k` chains, which have the shape of a VM register that grows by a few nodes per block.
    fn chain<'c>(ctx: &'c Context<'c>, n: u64) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        let x = ctx.bvs("x", 32)?;
        let mut e = ctx.bvs("y", 32)?;
        let mut out = Vec::new();
        for k in 0..n {
            let k_ = ctx.bvv(BitVec::from((k + 3, 32)))?;
            e = ctx.xor2(&ctx.add(&e, &ctx.mul(&x, &k_)?)?, &ctx.bvs(format!("z{k}"), 32)?)?;
            if k % 3 == 0 {
                // the walk rebuilds an internal node without the non-relocatable annotation of the node
                e = e.annotate(std::iter::once(Annotation::new(AnnotationType::Uninitialized, true, false)))?;
            }
            out.push(e.clone());
        }
        Ok(out)
    }

    #[test]
    fn test_replacement_memo_matches_fresh_walk() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = ReplacementSolver::new_with_options(ConcreteSolver::new(&ctx), false);
        solver.set_ignore_annotations(true)?;
        solver.add_replacement(ctx.bvs("x", 32)?, ctx.bvv(BitVec::from((7, 32)))?);
        solver.add_replacement(ctx.bvs("z4", 32)?, ctx.bvs("w", 32)?);
        let exprs = chain(&ctx, 24)?;
        for e in exprs.iter().chain(exprs.iter().rev()) {
            let fresh = e.replace_many_loose(solver.replacements())?;
            assert_eq!(solver.apply_replacements(e)?.hash(), fresh.hash());
        }
        Ok(())
    }

    #[test]
    fn branches_share_tables_until_a_write() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 32)?;
        let y = ctx.bvs("y", 32)?;
        let three = ctx.bvv(BitVec::from((3, 32)))?;
        let five = ctx.bvv(BitVec::from((5, 32)))?;
        for loose in [false, true] {
            let mut parent = ReplacementSolver::new_with_options(ConcreteSolver::new(&ctx), false);
            parent.set_ignore_annotations(loose)?;
            parent.add_replacement(x.clone(), three.clone());
            let mut branch = parent.clone();
            let mut sibling = parent.clone();
            assert!(Arc::ptr_eq(&parent.table, &branch.table));
            assert_eq!(branch.apply_replacements(&x)?, three);
            assert!(Arc::ptr_eq(&parent.table, &branch.table));

            // Importing also invalidates results memoized before the fork.
            let mut other = ReplacementSolver::new_with_options(ConcreteSolver::new(&ctx), false);
            other.set_ignore_annotations(loose)?;
            other.add_replacement(x.clone(), five.clone());
            other.add_replacement(y.clone(), three.clone());
            branch.import_replacements(&other)?;
            assert!(!Arc::ptr_eq(&parent.table, &branch.table));
            assert_eq!(branch.signature(), other.signature());
            assert_eq!(branch.apply_replacements(&x)?, five);
            assert_eq!(parent.apply_replacements(&x)?, three);
            assert_eq!(parent.apply_replacements(&y)?, y);

            parent.remove_replacements(&[x.hash()]);
            assert!(parent.replacements().is_empty());
            assert_eq!(sibling.apply_replacements(&x)?, three);
            sibling.clear_replacements();
            assert_eq!(sibling.signature(), parent.signature());
            assert_eq!(branch.apply_replacements(&y)?, three);
        }
        Ok(())
    }

    #[test]
    fn changing_annotation_mode_is_local_to_one_branch() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let tagged = x.clone().annotate(std::iter::once(anno()))?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;
        let mut parent = ReplacementSolver::new_with_options(ConcreteSolver::new(&ctx), false);
        parent.add_replacement(tagged.clone(), five.clone());
        let mut branch = parent.clone();
        branch.set_ignore_annotations(true)?;
        assert_eq!(branch.get_replacement(&x), Some(five.clone()));
        assert_eq!(parent.get_replacement(&x), None);
        assert_eq!(parent.get_replacement(&tagged), Some(five.clone()));
        branch.remove_replacements(&[tagged.hash()]);
        assert!(branch.replacements().is_empty());
        assert_eq!(parent.get_replacement(&tagged), Some(five));
        Ok(())
    }

    #[test]
    fn test_replacement_memo_follows_map_changes() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 32)?;
        let y = ctx.bvs("y", 32)?;
        let five = ctx.bvv(BitVec::from((5, 32)))?;
        let seven = ctx.bvv(BitVec::from((7, 32)))?;
        let e = ctx.add(&ctx.mul(&x, &y)?, &y)?;
        let mut a = ReplacementSolver::new_with_options(ConcreteSolver::new(&ctx), false);
        a.set_ignore_annotations(true)?;
        a.add_replacement(x.clone(), five.clone());
        let before = a.apply_replacements(&e)?;
        let mut b = a.clone();
        b.add_replacement(y.clone(), seven.clone());
        assert_eq!(a.apply_replacements(&e)?.hash(), before.hash());
        assert_eq!(b.eval(&e)?, ctx.bvv(BitVec::from((42, 32)))?);
        assert_eq!(a.apply_replacements(&e)?.hash(), before.hash());
        a.remove_replacements(&[x.hash()]);
        assert_eq!(
            a.apply_replacements(&e)?.hash(),
            e.replace_many_loose(a.replacements())?.hash()
        );
        a.clear_replacements();
        assert_eq!(a.apply_replacements(&e)?.hash(), e.hash());
        Ok(())
    }
}
