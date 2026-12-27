use crate::astext::AstExtZ3;
use crate::rc::{RcAst, RcModel, RcOptimize, RcParamSet, RcSolver};
use clarirs_core::algorithms::finite_values::unconstrained_values;
use clarirs_core::prelude::*;
use clarirs_core::solver::push_constraint;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use z3_sys::{Z3_L_FALSE, Z3_L_TRUE, Z3_L_UNDEF, Z3_lbool};

/// These values already have the form returned by Z3. Keep conversions
/// for annotations, floats and unsupported widths on the ordinary path.
fn plain_literal(expr: &AstRef<'_>) -> bool {
    expr.annotations().is_empty()
        && match expr.op() {
            AstOp::BoolV(_) | AstOp::StringV(_) => true,
            AstOp::BVV(v) => v.len() > 0,
            _ => false,
        }
}

/// A persistent z3 solver, incrementally extended as constraints are added.
///
/// Kept in thread-local storage keyed by [`Z3Solver::cache_id`], since z3 objects
/// are bound to the thread-local `Z3_CONTEXT`. `Z3Solver` stores only the id, so
/// it stays `Send`; first use on a new thread rebuilds there.
struct CachedSolver {
    solver: RcSolver,
    /// Converted roots of the asserted constraints. The z3 solver holds these
    /// terms internally anyway; keeping the `RcAst` roots too pins their
    /// conversion-cache entries for the solver's lifetime, so shared subterms
    /// of later conversions hit the cache instead of being rebuilt.
    roots: Vec<RcAst>,
    /// Number of `Z3Solver::assertions` already pushed into `solver`.
    asserted: usize,
    timeout: Option<u32>,
    unsat_core: bool,
    /// Result of the last plain `check()` over the current assertions.
    last_check: Option<Z3_lbool>,
    isolated_model: Option<RcModel>,
}

impl CachedSolver {
    /// Only plain checks are reusable. An interrupted check must be retried.
    fn check(&mut self) -> Result<Z3_lbool, ClarirsError> {
        if let Some(result) = self.last_check {
            return Ok(result);
        }
        let result = self.solver.check()?;
        if result != Z3_L_UNDEF {
            self.last_check = Some(result);
        }
        Ok(result)
    }

    fn model(&mut self) -> Result<RcModel, ClarirsError> {
        if let Some(model) = &self.isolated_model {
            return Ok(model.clone());
        }
        // A newly combined solver may share terms with a branch checker.
        // Keep its first choice of model independent of sibling exploration.
        if self.timeout.is_none()
            && !self.unsat_core
            && self.last_check.is_none()
            && !self.roots.is_empty()
            && BRANCH_CHECKER.with_borrow(|slot| {
                slot.as_ref()
                    .and_then(|checker| checker.roots.first())
                    .is_some_and(|first| self.roots.iter().any(|root| **root == **first))
            })
            && let Some(model) = RcSolver::isolated_model(&self.roots)?
        {
            self.isolated_model = Some(model.clone());
            return Ok(model);
        }
        match self.check()? {
            Z3_L_TRUE => self.solver.model(),
            Z3_L_FALSE => Err(ClarirsError::Unsat),
            _ => Err(ClarirsError::SolverUnknown(self.solver.reason_unknown())),
        }
    }
}

/// A single incremental checker for related branches on this thread. Its
/// assertions are always checked against the requested path before use. It
/// never supplies models or unsat cores to an individual solver.
struct BranchChecker {
    family: u64,
    solver: RcSolver,
    roots: Vec<RcAst>,
    /// Number of assertions preceding each push.
    scopes: Vec<usize>,
}

impl BranchChecker {
    fn check(&mut self, assertions: &[AstRef<'_>]) -> Result<Z3_lbool, ClarirsError> {
        // Siblings differ most often in only the last condition. Make it
        // temporary, committing it on the next call only if a child needs it.
        let Some((branch, assertions)) = assertions.split_last() else {
            return Ok(Z3_L_TRUE);
        };
        let mut common = 0;
        for (old, new) in self.roots.iter().zip(assertions) {
            // Both Z3 nodes are live in the same context. Compare the actual
            // handles, not the length of the path or a digest of its terms.
            if **old != *new.to_z3()? {
                break;
            }
            common += 1;
        }
        let mut pops = 0;
        while self.roots.len() > common {
            self.roots.truncate(self.scopes.pop().unwrap());
            pops += 1;
        }
        if pops > 0 {
            self.solver.pop(pops)?;
        }

        let start = self.roots.len();
        if start < assertions.len() {
            self.solver.push()?;
            self.scopes.push(start);
            for assertion in &assertions[start..] {
                let root = assertion.to_z3()?;
                self.solver.assert(&root)?;
                self.roots.push(root);
            }
        }
        self.solver.check_assumptions(&[branch.to_z3()?])
    }
}

#[derive(Debug)]
struct BranchFamily(u64);

impl Drop for BranchFamily {
    fn drop(&mut self) {
        let _ = BRANCH_CHECKER.try_with(|slot| {
            if let Ok(mut checker) = slot.try_borrow_mut() {
                checker.take_if(|c| c.family == self.0);
            }
        });
    }
}

thread_local! {
    static SOLVER_CACHE: RefCell<HashMap<u64, CachedSolver>> = RefCell::new(HashMap::new());
    static BRANCH_CHECKER: RefCell<Option<BranchChecker>> = const { RefCell::new(None) };
    // Keep at most one backend per thread alive solely for candidate queries.
    // A dropped solver's id is harmless here since ids are never reused.
    static CANDIDATE_ID: Cell<Option<u64>> = const { Cell::new(None) };
}

enum CacheUse {
    Persistent,
    Candidate,
}

static NEXT_SOLVER_ID: AtomicU64 = AtomicU64::new(1);

fn next_solver_id() -> u64 {
    NEXT_SOLVER_ID.fetch_add(1, Ordering::Relaxed)
}

/// The work budget, in z3 resource units, of a check on a solver that is extended after the solver answered.
/// The budget is below one second. We use a resource limit because a time limit depends on the machine load.
const INCREMENTAL_RLIMIT: u32 = 5_000_000;

#[derive(Debug)]
pub struct Z3Solver<'c> {
    ctx: &'c Context<'c>,
    // Branches share the assertion list only. Each incremental backend has
    // its own cache id and assertion cursor.
    assertions: Arc<Vec<AstRef<'c>>>,
    timeout: Option<u32>,
    unsat_core: bool,
    // Maps constraint index to tracking variable
    tracking_vars: HashMap<usize, AstRef<'c>>,
    /// Identifies this solver's incremental z3 solver in [`SOLVER_CACHE`].
    cache_id: u64,
    /// Created only after a successful plain check. Descendants can then
    /// amortize the cost of solving their common constraints.
    family: Option<Arc<BranchFamily>>,
}

impl<'c> Clone for Z3Solver<'c> {
    fn clone(&self) -> Self {
        Z3Solver {
            ctx: self.ctx,
            assertions: self.assertions.clone(),
            timeout: self.timeout,
            unsat_core: self.unsat_core,
            tracking_vars: self.tracking_vars.clone(),
            cache_id: next_solver_id(),
            family: self.family.clone(),
        }
    }
}

impl Drop for Z3Solver<'_> {
    fn drop(&mut self) {
        let _ = SOLVER_CACHE.try_with(|cell| {
            if let Ok(mut map) = cell.try_borrow_mut() {
                map.remove(&self.cache_id);
            }
        });
    }
}

impl<'c> Z3Solver<'c> {
    pub fn new(ctx: &'c Context<'c>) -> Self {
        Self::new_with_options(ctx, None, false)
    }

    pub fn new_with_timeout(ctx: &'c Context<'c>, timeout: Option<u32>) -> Self {
        Self::new_with_options(ctx, timeout, false)
    }

    pub fn new_with_options(ctx: &'c Context<'c>, timeout: Option<u32>, unsat_core: bool) -> Self {
        Self {
            ctx,
            assertions: Arc::default(),
            timeout,
            unsat_core,
            tracking_vars: HashMap::new(),
            cache_id: next_solver_id(),
            family: None,
        }
    }

    /// Get the unsat core from the last unsatisfiable check.
    /// Returns a vector of constraint indices that form the unsat core.
    ///
    /// This method only works if the solver was created with unsat_core enabled
    /// and the last satisfiability check returned UNSAT.
    pub fn unsat_core(&mut self) -> Result<Vec<usize>, ClarirsError> {
        if !self.unsat_core {
            return Err(ClarirsError::UnsupportedOperation(
                "Unsat core tracking is not enabled. Use new_with_options with unsat_core=true"
                    .to_string(),
            ));
        }

        self.with_cached_entry(CacheUse::Persistent, |cached| {
            if cached.check()? != Z3_L_FALSE {
                return Err(ClarirsError::UnsupportedOperation(
                    "Can only get unsat core after an UNSAT result".to_string(),
                ));
            }

            let core_vector = cached.solver.get_unsat_core()?;
            let core_size = core_vector.size();

            let mut core_indices = Vec::new();

            // Build a reverse map from tracking variable to index
            let mut track_to_idx: HashMap<String, usize> = HashMap::new();
            for (idx, track_var) in &self.tracking_vars {
                // Extract the variable name
                if let Some(vars) = track_var.variables().iter().next() {
                    track_to_idx.insert(vars.to_string(), *idx);
                }
            }

            for i in 0..core_size {
                let core_ast = core_vector.get(i)?;
                // Convert the Z3 AST back to a AstRef to get its variable name
                let bool_ast = AstRef::from_z3(self.ctx, &core_ast)?;
                if let Some(vars) = bool_ast.variables().iter().next()
                    && let Some(idx) = track_to_idx.get(&vars.to_string())
                {
                    core_indices.push(*idx);
                }
            }

            Ok(core_indices)
        })
    }
}

impl<'c> HasContext<'c> for Z3Solver<'c> {
    fn context(&self) -> &'c Context<'c> {
        self.ctx
    }
}

impl<'c> Z3Solver<'c> {
    /// Build a fresh z3 solver configured with this solver's params (timeout,
    /// unsat_core) but with no assertions yet.
    fn new_z3_solver(&self) -> Result<RcSolver, ClarirsError> {
        let mut z3_solver = RcSolver::new()?;
        z3_solver.set_params(self.z3_params(None)?)?;
        Ok(z3_solver)
    }

    /// Check whether a check that began at `started` reached the timeout of this solver.
    fn timed_out(&self, started: std::time::Instant) -> bool {
        self.timeout
            .is_some_and(|t| started.elapsed() >= std::time::Duration::from_millis(t.into()))
    }

    /// The z3 params of this solver, plus a resource limit for each check if given.
    fn z3_params(&self, rlimit: Option<u32>) -> Result<RcParamSet, ClarirsError> {
        let mut params = RcParamSet::new()?;
        if let Some(timeout) = self.timeout {
            params.set_u32("timeout", timeout)?;
        }
        if self.unsat_core {
            params.set_bool("unsat_core", true)?;
        }
        // Z3 >= 4.14 regression: the propagate-values stage of the default
        // tactic loses DAG sharing on fpa2bv output, and the loss compounds
        // per round -- a chained-FP-add goal grows ~50x over the default 4
        // rounds and bit-blasts into an intractable SAT instance (claripy
        // sidesteps this by pinning z3-solver 4.13). One round keeps the
        // encoding compact; the same formula then solves faster than on 4.13.
        params.set_u32("max_rounds", RcSolver::MAX_ROUNDS)?;
        if let Some(rlimit) = rlimit {
            params.set_u32("rlimit", rlimit)?;
        }
        Ok(params)
    }

    /// Assert `self.assertions[idx]` into `z3_solver`, using assert-and-track
    /// when unsat-core extraction is enabled. The converted root is pushed into
    /// `roots` so its conversion-cache entries stay live while the z3 solver
    /// holds the term.
    fn assert_at(
        &self,
        z3_solver: &mut RcSolver,
        roots: &mut Vec<RcAst>,
        idx: usize,
    ) -> Result<(), ClarirsError> {
        let converted = self.assertions[idx].to_z3()?;
        if self.unsat_core
            && let Some(track_var) = self.tracking_vars.get(&idx)
        {
            let track_z3 = track_var.to_z3()?;
            z3_solver.assert_and_track(&converted, &track_z3)?;
        } else {
            z3_solver.assert(&converted)?;
        }
        roots.push(converted);
        Ok(())
    }

    /// Reuse the thread's backend and push only newly added assertions.
    fn with_cached_entry<T>(
        &self,
        usage: CacheUse,
        f: impl FnOnce(&mut CachedSolver) -> Result<T, ClarirsError>,
    ) -> Result<T, ClarirsError> {
        SOLVER_CACHE.with(|cell| {
            // Reusable only if built with the same params and its asserted
            // constraints are still a prefix of the current set.
            let reusable = match cell.borrow().get(&self.cache_id) {
                Some(c) => {
                    c.timeout == self.timeout
                        && c.unsat_core == self.unsat_core
                        && c.asserted <= self.assertions.len()
                }
                None => false,
            };

            // Repeated probes on one state should share a solver. Probing
            // many live branches once each must not pin a solver per branch.
            // A regular query promotes the provisional entry to persistent.
            match usage {
                CacheUse::Candidate if !reusable => {
                    if let Some(previous) = CANDIDATE_ID.replace(Some(self.cache_id)) {
                        cell.borrow_mut().remove(&previous);
                    }
                }
                CacheUse::Persistent if CANDIDATE_ID.get() == Some(self.cache_id) => {
                    CANDIDATE_ID.set(None);
                }
                _ => {}
            }

            if !reusable {
                // Build outside the cache borrow.
                let mut solver = self.new_z3_solver()?;
                let mut roots = Vec::new();
                for idx in 0..self.assertions.len() {
                    self.assert_at(&mut solver, &mut roots, idx)?;
                }
                cell.borrow_mut().insert(
                    self.cache_id,
                    CachedSolver {
                        solver,
                        roots,
                        asserted: self.assertions.len(),
                        timeout: self.timeout,
                        unsat_core: self.unsat_core,
                        last_check: None,
                        isolated_model: None,
                    },
                );
            }

            let mut map = cell.borrow_mut();
            let cached = map
                .get_mut(&self.cache_id)
                .expect("cache entry just ensured");
            // Push any assertions added since the last call.
            while cached.asserted < self.assertions.len() {
                let idx = cached.asserted;
                cached.last_check = None;
                cached.isolated_model = None;
                self.assert_at(&mut cached.solver, &mut cached.roots, idx)?;
                cached.asserted = idx + 1;
            }
            f(cached)
        })
    }

    /// Drop this solver's cached z3 solver, forcing a rebuild on next use.
    /// Required whenever the assertion set changes other than by appending.
    fn invalidate_cache(&self) {
        SOLVER_CACHE.with(|cell| {
            cell.borrow_mut().remove(&self.cache_id);
        });
    }

    fn check_branch(&self, family: u64) -> Result<Option<bool>, ClarirsError> {
        // Take ownership until the check succeeds. An error discards the
        // entire incremental state, including any partially filled scope.
        let mut checker = match BRANCH_CHECKER.take() {
            Some(checker) if checker.family == family => checker,
            _ => BranchChecker {
                family,
                solver: self.new_z3_solver()?,
                roots: Vec::new(),
                scopes: Vec::new(),
            },
        };
        let result = checker.check(&self.assertions)?;
        if result == Z3_L_UNDEF {
            // The regular solver may decide more theories in one-shot mode.
            return Ok(None);
        }
        BRANCH_CHECKER.set(Some(checker));
        Ok(Some(result == Z3_L_TRUE))
    }

    fn mk_filled_optimize(&self) -> Result<RcOptimize, ClarirsError> {
        let mut z3_optimize = RcOptimize::new()?;

        for assertion in self.assertions.iter() {
            let converted = assertion.to_z3()?;
            z3_optimize.assert(&converted)?;
        }

        Ok(z3_optimize)
    }

    fn check_assumptions(
        &self,
        assumptions: &[RcAst],
        usage: CacheUse,
    ) -> Result<bool, ClarirsError> {
        let result = self.with_cached_entry(usage, |cached| {
            // A temporary result cannot answer a subsequent plain check.
            cached.last_check = None;
            match cached.solver.check_assumptions(assumptions)? {
                Z3_L_TRUE => Ok(true),
                Z3_L_FALSE => Ok(false),
                _ => Err(ClarirsError::SolverUnknown(cached.solver.reason_unknown())),
            }
        });
        // Z3 can retain the encoding of an interrupted assumption. Even a
        // trivial next check may time out processing that temporary formula.
        // Return the original error and rebuild from our assertions on demand.
        if matches!(result, Err(ClarirsError::SolverUnknown(_))) {
            self.invalidate_cache();
        }
        result
    }

    fn make_model(&self) -> Result<RcModel, ClarirsError> {
        self.with_cached_entry(CacheUse::Persistent, CachedSolver::model)
    }
}

impl<'c> Solver<'c> for Z3Solver<'c> {
    fn add(&mut self, constraint: &AstRef<'c>) -> Result<(), ClarirsError> {
        let idx = self.assertions.len();
        push_constraint(&mut self.assertions, constraint);

        // Create a tracking variable if unsat_core is enabled
        if self.unsat_core {
            let track_name = format!("__track_{idx}");
            let track_var = self.ctx.bools(&track_name)?;
            self.tracking_vars.insert(idx, track_var);
        }

        Ok(())
    }

    fn clear(&mut self) -> Result<(), ClarirsError> {
        self.assertions = Arc::default();
        self.tracking_vars.clear();
        self.family = None;
        self.invalidate_cache();
        Ok(())
    }

    fn constraints(&self) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        Ok(self.assertions.as_ref().clone())
    }

    fn constraint_snapshot(&self) -> Result<Arc<Vec<AstRef<'c>>>, ClarirsError> {
        Ok(self.assertions.clone())
    }

    fn plain_constraints(&self) -> Option<&[AstRef<'c>]> {
        // A direct search cannot participate in Z3's timeout or produce
        // tracked assertions for an unsat core.
        (self.timeout.is_none() && !self.unsat_core).then_some(&self.assertions)
    }

    fn zero_completion(&self) -> bool {
        // eval_n_impl uses model completion on a fresh solver. No exclusions
        // have been asserted for the first model. A timeout does not change
        // how that model assigns variables absent from every assertion.
        !self.unsat_core
    }

    fn independent_solver(&self) -> Option<Self> {
        (!self.unsat_core).then(|| Self::new_with_timeout(self.ctx, self.timeout))
    }

    fn simplify(&mut self) -> Result<(), ClarirsError> {
        // Z3 otherwise sorts disjunctions by internal AST ids. Unrelated
        // solver calls can then change the hashes of stored constraints
        // and whether adding a constraint again is considered a duplicate.
        let mut params = RcParamSet::new()?;
        params.set_bool("sort_disjunctions", false)?;
        let mut assertions = Vec::with_capacity(self.assertions.len());
        for c in self.assertions.iter() {
            let simplified = c.simplify_z3_with(Some(&params))?;
            if !simplified.is_true() {
                assertions.push(simplified);
            }
        }
        self.assertions = assertions.into();
        // The assertion set changed in place; the cached solver is now stale.
        self.invalidate_cache();
        Ok(())
    }

    fn satisfiable(&mut self) -> Result<bool, ClarirsError> {
        if let Some(family) = self.family.as_deref()
            && family.0 != self.cache_id
            && !SOLVER_CACHE.with(|cache| cache.borrow().contains_key(&self.cache_id))
            && let Some(result) = self.check_branch(family.0)?
        {
            return Ok(result);
        }
        let result =
            self.with_cached_entry(CacheUse::Persistent, |cached| match cached.check()? {
                Z3_L_TRUE => Ok(true),
                Z3_L_FALSE => Ok(false),
                _ => Err(ClarirsError::SolverUnknown(cached.solver.reason_unknown())),
            })?;
        if result
            && !self.assertions.is_empty()
            && self.timeout.is_none()
            && !self.unsat_core
            && self.family.is_none()
        {
            self.family = Some(Arc::new(BranchFamily(self.cache_id)));
        }
        Ok(result)
    }

    fn satisfiable_with_extra(&mut self, extra: &[AstRef<'c>]) -> Result<bool, ClarirsError> {
        // Repeated wide multiplications can be expensive to bit-blast even
        // if the path constraints leave just a few possible input values.
        if let [query] = extra
            && self.timeout.is_none()
            && !self.unsat_core
            && let Some(answer) = crate::small_domain::check(&self.assertions, query)
        {
            return Ok(answer);
        }
        // Check with the extra constraints as assumptions on the persistent
        // incremental solver: no clone, no from-scratch re-assertion. This is
        // angr's hottest solver call (every branch feasibility check).
        let mut assumptions = Vec::with_capacity(extra.len());
        for c in extra {
            assumptions.push(c.simplify_z3()?.to_z3()?);
        }
        self.check_assumptions(&assumptions, CacheUse::Persistent)
    }

    fn eval(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        self.batch_eval(std::slice::from_ref(expr))?
            .pop()
            .ok_or(ClarirsError::Unsat)
    }

    fn batch_eval(&mut self, exprs: &[AstRef<'c>]) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        if exprs.is_empty() {
            return Ok(Vec::new());
        }
        if exprs.iter().all(plain_literal) {
            return if self.satisfiable()? {
                Ok(exprs.to_vec())
            } else {
                Err(ClarirsError::Unsat)
            };
        }
        // All symbolic entries must use one consistent model.
        let model = self.make_model()?;
        exprs
            .iter()
            .map(|expr| {
                if plain_literal(expr) {
                    return Ok(expr.clone());
                }
                let expr = expr.simplify()?.simplify_z3()?;
                if expr.concrete() {
                    return Ok(expr);
                }
                AstRef::from_z3(expr.context(), model.eval(&expr.to_z3()?)?)
            })
            .collect()
    }

    // this method is only reached when the caller uses a `Z3Solver` directly
    fn batch_eval_n(
        &mut self,
        exprs: &[AstRef<'c>],
        n: u32,
    ) -> Result<Vec<Vec<AstRef<'c>>>, ClarirsError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        if !exprs.is_empty() && exprs.iter().all(plain_literal) {
            return if self.satisfiable()? {
                Ok(vec![exprs.to_vec()])
            } else {
                Ok(Vec::new())
            };
        }
        let ctx = self.context();

        // The model cache asks for one row of all constrained variables.
        // With no assertions, the empty assignment needs no backend.
        if exprs.is_empty() && self.assertions.is_empty() {
            return Ok(vec![Vec::new()]);
        }

        // Only substitute a complete result set. Leave model selection for
        // partial queries and correlations between columns to Z3.
        if n > 1
            && self.assertions.is_empty()
            && let [expr] = exprs
            && let Some(values) = unconstrained_values(expr)
            && values.len() <= n as usize
        {
            return values.into_iter().map(|v| Ok(vec![ctx.bvv(v)?])).collect();
        }

        let exprs: Vec<AstRef<'c>> = exprs
            .iter()
            .map(|expr| {
                if plain_literal(expr) {
                    Ok(expr.clone())
                } else {
                    expr.simplify_z3()
                }
            })
            .collect::<Result<_, _>>()?;

        // Values are read straight out of the model. `Z3_model_eval` is called
        // with model completion, so bits left unconstrained by the assertions
        // default to zero. Floats evaluate to float constants, NaN included,
        // and so does any bit view of a NaN (rewriter.hi_fp_unspecified).
        //
        // Per expression: the term whose model value is read and excluded
        // between rows. Concrete expressions have no target.
        let targets: Vec<Option<AstRef<'c>>> = exprs
            .iter()
            .map(|expr| (!expr.concrete()).then(|| expr.clone()))
            .collect();

        // Read one row out of `model`: concrete expressions are their own
        // value; the rest come from their target. Alongside, build the
        // disequalities that exclude the row's values from later rows. Float
        // disequality is IEEE (NaN != NaN always holds, +0.0 != -0.0 never
        // does), so a float is excluded by its NaN-ness or its bit pattern.
        let read_row =
            |model: &RcModel| -> Result<(Vec<AstRef<'c>>, Vec<AstRef<'c>>), ClarirsError> {
                let mut row = Vec::with_capacity(exprs.len());
                let mut disequalities = Vec::new();
                for (expr, target) in exprs.iter().zip(&targets) {
                    let Some(target) = target else {
                        row.push(expr.clone());
                        continue;
                    };
                    let solution = AstRef::from_z3(ctx, model.eval(&target.to_z3()?)?)?;
                    disequalities.push(match solution.op() {
                        AstOp::FPV(f) if f.is_nan() => ctx.not(&ctx.fp_is_nan(target)?)?,
                        AstOp::FPV(f) => {
                            ctx.neq(&ctx.fp_to_ieeebv(target)?, &ctx.bvv(f.to_ieee_bits())?)?
                        }
                        _ => ctx.neq(target, &solution)?,
                    });
                    row.push(solution);
                }
                Ok((row, disequalities))
            };

        // A single row needs no exclusion constraints, so it can be read from
        // the persistent incremental solver's model instead of a solver built
        // from scratch.
        if n == 1 {
            return match self.make_model() {
                Ok(model) => Ok(vec![read_row(&model)?.0]),
                Err(ClarirsError::Unsat) => Ok(Vec::new()),
                Err(e) => Err(e),
            };
        }

        // Create and fill a Z3 solver once, applying this solver's params
        // (timeout in particular) so evaluation cannot run unbounded.
        let mut z3_solver = self.new_z3_solver()?;
        for assertion in self.assertions.iter() {
            z3_solver.assert(&assertion.to_z3()?)?;
        }

        let mut rows = Vec::new();
        for _ in 0..n {
            match z3_solver.check()? {
                Z3_L_TRUE => {}
                Z3_L_FALSE => break,
                _ => return Err(ClarirsError::SolverUnknown(z3_solver.reason_unknown())),
            }

            // `Z3_model_eval` is called with model completion, so bits left
            // unconstrained by the assertions default to zero.
            let model = z3_solver.model()?;
            let (row, disequalities) = read_row(&model)?;
            rows.push(row);

            // Exclude this whole assignment: the next row must differ on at
            // least one expression. With no symbolic column there is nothing
            // to differ on, so that one row is the only one.
            if disequalities.is_empty() {
                break;
            }
            z3_solver.assert(&ctx.or(disequalities)?.to_z3()?)?;
        }

        Ok(rows)
    }

    fn is_true(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        let expr = expr.simplify_z3()?;
        Ok(expr.concrete() && expr.is_true())
    }

    fn is_false(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        let expr = expr.simplify_z3()?;
        Ok(expr.concrete() && expr.is_false())
    }

    fn has_true(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        self.check_assumptions(&[expr.to_z3()?], CacheUse::Candidate)
    }

    fn has_false(&mut self, expr: &AstRef<'c>) -> Result<bool, ClarirsError> {
        self.check_assumptions(&[self.ctx.not(expr)?.to_z3()?], CacheUse::Candidate)
    }

    fn min_unsigned(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        if self.assertions.is_empty()
            && let Some(values) = unconstrained_values(expr)
            && let Some(v) = values.first()
        {
            return self.ctx.bvv(v.clone());
        }

        let mut optimize = self.mk_filled_optimize()?;
        optimize.minimize(&expr.to_z3()?)?;
        match optimize.check()? {
            Z3_L_TRUE => {}
            Z3_L_FALSE => return Err(ClarirsError::Unsat),
            _ => return Err(ClarirsError::SolverUnknown(optimize.reason_unknown())),
        }

        let model = optimize.get_model()?;
        AstRef::from_z3(expr.context(), model.eval(&expr.to_z3()?)?)?
            .into_bitvec()
            .ok_or(ClarirsError::TypeError("Expected AstRef".to_string()))
    }

    fn max_unsigned(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        if self.assertions.is_empty()
            && let Some(values) = unconstrained_values(expr)
            && let Some(v) = values.last()
        {
            return self.ctx.bvv(v.clone());
        }

        let mut optimize = self.mk_filled_optimize()?;
        optimize.maximize(&expr.to_z3()?)?;
        match optimize.check()? {
            Z3_L_TRUE => {}
            Z3_L_FALSE => return Err(ClarirsError::Unsat),
            _ => return Err(ClarirsError::SolverUnknown(optimize.reason_unknown())),
        }

        let model = optimize.get_model()?;
        AstRef::from_z3(expr.context(), model.eval(&expr.to_z3()?)?)?
            .into_bitvec()
            .ok_or(ClarirsError::TypeError("Expected AstRef".to_string()))
    }

    fn min_signed(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        let mut optimize = self.mk_filled_optimize()?;
        // Get the size of the bitvector
        let size = expr.size();

        // For signed minimization, the sign bit should be 1 (for negative numbers)
        // Extract the sign bit
        let sign_bit = self.ctx.extract(expr, size - 1, size - 1)?;
        let one_bit = self.ctx.bvv(BitVec::from((1, 1)))?;

        // Create a target variable equal to the expression
        let target_name = format!("min_signed_target_{size}");
        let target = self.ctx.bvs(&target_name, size)?;
        let equality = self.ctx.eq_(&target, expr)?;
        optimize.assert(&equality.to_z3()?)?;

        // First, maximize the sign bit with a high weight
        // This will prefer negative numbers (sign bit = 1) over positive ones
        let sign_equality = self.ctx.eq_(&sign_bit, &one_bit)?;
        optimize.assert_soft(&sign_equality.to_z3()?, 1000000)?;

        // Then minimize the target value (with lower weight)
        // This will find the smallest value among those with the preferred sign bit
        optimize.minimize(&target.to_z3()?)?;

        match optimize.check()? {
            Z3_L_TRUE => {}
            Z3_L_FALSE => return Err(ClarirsError::Unsat),
            _ => return Err(ClarirsError::SolverUnknown(optimize.reason_unknown())),
        }

        let model = optimize.get_model()?;
        AstRef::from_z3(expr.context(), model.eval(&expr.to_z3()?)?)?
            .into_bitvec()
            .ok_or(ClarirsError::TypeError("Expected AstRef".to_string()))
    }

    fn max_signed(&mut self, expr: &AstRef<'c>) -> Result<AstRef<'c>, ClarirsError> {
        let mut optimize = self.mk_filled_optimize()?;
        // Get the size of the bitvector
        let size = expr.size();

        // For signed maximization, the sign bit should be 0 (for positive numbers)
        // Extract the sign bit
        let sign_bit = self.ctx.extract(expr, size - 1, size - 1)?;
        let zero_bit = self.ctx.bvv(BitVec::from((0, 1)))?;

        // Create a target variable equal to the expression
        let target_name = format!("max_signed_target_{size}");
        let target = self.ctx.bvs(&target_name, size)?;
        let equality = self.ctx.eq_(&target, expr)?;
        optimize.assert(&equality.to_z3()?)?;

        // First, maximize making the sign bit 0 with a high weight
        // This will prefer positive numbers (sign bit = 0) over negative ones
        let sign_equality = self.ctx.eq_(&sign_bit, &zero_bit)?;
        optimize.assert_soft(&sign_equality.to_z3()?, 1000000)?;

        // Then maximize the target value (with lower weight)
        // This will find the largest value among those with the preferred sign bit
        optimize.maximize(&target.to_z3()?)?;

        match optimize.check()? {
            Z3_L_TRUE => {}
            Z3_L_FALSE => return Err(ClarirsError::Unsat),
            _ => return Err(ClarirsError::SolverUnknown(optimize.reason_unknown())),
        }

        let model = optimize.get_model()?;
        AstRef::from_z3(expr.context(), model.eval(&expr.to_z3()?)?)?
            .into_bitvec()
            .ok_or(ClarirsError::TypeError("Expected AstRef".to_string()))
    }

    fn eval_n(&mut self, expr: &AstRef<'c>, n: u32) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        self.eval_n_impl(expr, n, false)
    }

    fn eval_unique(&mut self, expr: &AstRef<'c>) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        self.eval_n_impl(expr, 2, true)
    }
}

impl<'c> Z3Solver<'c> {
    /// Implement `eval_n`. With `unique` and an expression that shares no variable with any assertion, the
    /// second check runs on a fresh solver that only holds the exclusion. See [`Solver::eval_unique`].
    fn eval_n_impl(
        &mut self,
        expr: &AstRef<'c>,
        n: u32,
        unique: bool,
    ) -> Result<Vec<AstRef<'c>>, ClarirsError> {
        let mut results = Vec::new();

        // The simplifier of z3 can only short-circuit a concrete result. We solve on the claripy form, as
        // claripy does.
        let z3_simplified = expr.simplify_z3()?;
        if z3_simplified.concrete() {
            return Ok(vec![z3_simplified]);
        }
        let expr = expr.simplify()?;

        let ctx = self.context();
        let z3_expr = expr.to_z3()?;

        // We exclude found values inside a scope, as claripy does.
        //
        // The later checks run on the incremental core of z3, which can take tens of minutes to prove that
        // a value is unique. So the later checks get a work budget, and we redo a check that exhausts the
        // budget on a fresh solver.
        let fresh_solver = |exclusions: &[RcAst]| -> Result<RcSolver, ClarirsError> {
            let mut z3_solver = self.new_z3_solver()?;
            for assertion in self.assertions.iter() {
                z3_solver.assert(&assertion.to_z3()?)?;
            }
            for exclusion in exclusions {
                z3_solver.assert(exclusion)?;
            }
            Ok(z3_solver)
        };
        let mut z3_solver = fresh_solver(&[])?;
        if n > 1 {
            z3_solver.push()?;
        }
        let mut exclusions: Vec<RcAst> = Vec::new();
        let mut budgeted = false;
        let standalone = unique
            && n == 2
            && self
                .assertions
                .iter()
                .all(|a| a.variables().is_disjoint(expr.variables()));

        for round in 0..n {
            if round > 0 && standalone {
                let mut solver = self.new_z3_solver()?;
                for exclusion in &exclusions {
                    solver.assert(exclusion)?;
                }
                z3_solver = solver;
            } else if round > 0 && !budgeted {
                z3_solver.set_params(self.z3_params(Some(INCREMENTAL_RLIMIT))?)?;
                budgeted = true;
            }
            let started = std::time::Instant::now();
            let mut verdict = z3_solver.check()?;
            let mut reopen_scope = false;
            if verdict == Z3_L_UNDEF && budgeted && !self.timed_out(started) {
                z3_solver = fresh_solver(&exclusions)?;
                budgeted = false;
                verdict = z3_solver.check()?;
                reopen_scope = round + 1 < n;
            }
            match verdict {
                Z3_L_TRUE => {}
                Z3_L_FALSE => break,
                _ => return Err(ClarirsError::SolverUnknown(z3_solver.reason_unknown())),
            }

            // `Z3_model_eval` is called with model completion, so bits left
            // unconstrained by the assertions default to zero.
            let model = z3_solver.model()?;
            let eval_result = model.eval(&z3_expr)?;
            drop(model);

            let solution = AstRef::from_z3(ctx, eval_result)?;

            // A push discards the model of the last check, so the fresh solver opens the exclusion scope
            // after we read the model.
            if reopen_scope {
                z3_solver.push()?;
            }

            if round + 1 < n {
                // Float disequality is IEEE (NaN != NaN always holds, +0.0 != -0.0 never
                // does), so a float is excluded by its NaN-ness or its bit pattern.
                let exclusion = match solution.op() {
                    AstOp::FPV(f) if f.is_nan() => ctx.not(&ctx.fp_is_nan(&expr)?)?,
                    AstOp::FPV(f) => {
                        ctx.neq(&ctx.fp_to_ieeebv(&expr)?, &ctx.bvv(f.to_ieee_bits())?)?
                    }
                    _ => ctx.neq(&expr, &solution)?,
                }
                .to_z3()?;
                z3_solver.assert(&exclusion)?;
                exclusions.push(exclusion);
            }
            results.push(solution);
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clarirs_core::solver_mixins::ModelCacheMixin;

    #[test]
    fn branch_checks_restore_the_exact_prefix() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let byte = |n: u64| ctx.bvv(BitVec::from((n, 8)));
        let mut parent = Z3Solver::new(&ctx);
        parent.add(&ctx.ult(&x, byte(10)?)?)?;
        assert!(parent.satisfiable()?);
        let family = parent.cache_id;
        let shared = || BRANCH_CHECKER.with_borrow(|slot| slot.as_ref().map(|c| c.family));

        let mut left = parent.clone();
        left.add(&ctx.ult(&x, byte(5)?)?)?;
        left.add(&ctx.eq_(&x, byte(3)?)?)?;
        assert!(left.satisfiable()?);
        assert_eq!(shared(), Some(family));
        let mut child = left.clone();
        child.add(&ctx.neq(&x, byte(3)?)?)?;
        assert!(!child.satisfiable()?);
        child.add(&ctx.ult(&x, byte(8)?)?)?;
        assert!(!child.satisfiable()?);

        // Diverge inside the first push, then revisit a shorter path.
        let mut right = parent.clone();
        right.add(&ctx.uge(&x, byte(5)?)?)?;
        right.add(&ctx.eq_(&x, byte(7)?)?)?;
        assert!(right.satisfiable()?);
        let mut outside = parent.clone();
        outside.add(&ctx.eq_(&x, byte(12)?)?)?;
        assert!(!outside.satisfiable()?);
        assert!(left.satisfiable()?);
        SOLVER_CACHE.with_borrow(|cache| {
            assert!(cache.contains_key(&parent.cache_id));
            for s in [&left, &right, &child, &outside] {
                assert!(!cache.contains_key(&s.cache_id));
            }
        });

        // Private model and assumption queries must use the requested path.
        assert_eq!(right.eval(&x)?, byte(7)?);
        assert!(!left.satisfiable_with_extra(&[ctx.eq_(&x, byte(7)?)?])?);
        assert_eq!(left.eval(&x)?, byte(3)?);
        child.simplify()?;
        assert!(!child.satisfiable()?);
        child.clear()?;
        child.add(&ctx.eq_(&x, byte(12)?)?)?;
        assert!(child.satisfiable()?);
        assert_eq!(child.eval(&x)?, byte(12)?);
        drop((left, right, parent));
        assert_eq!(shared(), Some(family));
        drop(outside);
        assert_eq!(shared(), None);
        Ok(())
    }

    #[test]
    fn branch_checks_respect_solver_options() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let flag = ctx.bools("flag")?;
        for (timeout, core) in [(Some(10_000), false), (None, true)] {
            let mut parent = Z3Solver::new_with_options(&ctx, timeout, core);
            parent.add(&flag)?;
            assert!(parent.satisfiable()?);
            assert!(parent.family.is_none());
            let mut branch = parent.clone();
            branch.add(&ctx.not(&flag)?)?;
            assert!(!branch.satisfiable()?);
            if core {
                let mut indices = branch.unsat_core()?;
                indices.sort_unstable();
                assert_eq!(indices, [0, 1]);
            }
        }
        Ok(())
    }

    #[test]
    fn branch_model_survives_assumptions_but_not_new_assertions() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let byte = |n: u64| ctx.bvv(BitVec::from((n, 8)));
        let mut parent = Z3Solver::new(&ctx);
        parent.add(&ctx.ult(&x, byte(4)?)?)?;
        assert!(parent.satisfiable()?);
        let mut branch = parent.clone();
        branch.add(&ctx.ugt(&x, byte(0)?)?)?;
        assert!(branch.satisfiable()?);
        let value = branch.eval(&x)?;
        assert!(matches!(value.op(), AstOp::BVV(n) if (1..4).contains(&n.to_u64().unwrap())));
        let id = branch.cache_id;
        let isolated = || SOLVER_CACHE.with_borrow(|map| map[&id].isolated_model.is_some());
        assert!(isolated());
        let different = ctx.neq(&x, &value)?;
        assert!(branch.satisfiable_with_extra(std::slice::from_ref(&different))?);
        assert_eq!(branch.eval(&x)?, value);
        branch.add(&different)?;
        assert!(branch.satisfiable()?);
        assert!(!isolated());
        assert_ne!(branch.eval(&x)?, value);
        assert!(parent.satisfiable_with_extra(&[ctx.eq_(&x, value)?])?);
        Ok(())
    }

    #[test]
    fn possibility_checks_reuse_the_solver_without_reusing_the_verdict() -> Result<(), ClarirsError>
    {
        let ctx = Context::new();
        let mut s = Z3Solver::new(&ctx);
        let id = s.cache_id;
        let cached = || {
            SOLVER_CACHE.with(|solvers| {
                solvers
                    .borrow()
                    .get(&id)
                    .map(|entry| (entry.asserted, entry.last_check.is_some()))
            })
        };
        let x = ctx.bvs("x", 32)?;
        let seven = ctx.bvv(BitVec::from((7, 32)))?;
        let fixed = ctx.eq_(&x, &seven)?;
        s.add(&fixed)?;
        assert!(s.satisfiable()?);
        assert_eq!(cached(), Some((1, true)));

        assert!(!s.has_false(&fixed)?);
        assert_eq!(cached(), Some((1, false)));
        assert_eq!(s.eval(&x)?, seven);
        assert!(!s.has_true(&ctx.not(&fixed)?)?);
        assert_eq!(cached(), Some((1, false)));
        assert!(s.has_true(&fixed)?);
        assert!(s.satisfiable()?);
        assert_eq!(s.constraints()?, vec![fixed]);
        assert_eq!(cached(), Some((1, true)));
        Ok(())
    }

    #[test]
    fn candidate_queries_retain_only_one_provisional_solver() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 32)?;
        let fixed = ctx.eq_(&x, &ctx.bvv(BitVec::from((7, 32)))?)?;
        let mut original = Z3Solver::new(&ctx);
        original.add(&fixed)?;
        let mut branches = vec![original.clone(); 8];
        let cached =
            |s: &Z3Solver<'_>| SOLVER_CACHE.with(|cache| cache.borrow().contains_key(&s.cache_id));

        assert!(original.has_true(&fixed)?);
        assert!(cached(&original));
        assert!(original.satisfiable()?);
        for branch in &mut branches {
            assert!(branch.has_true(&fixed)?);
            assert!(!branch.has_false(&fixed)?);
            assert!(cached(branch));
            assert!(cached(&original));
        }
        assert_eq!(branches.iter().filter(|s| cached(s)).count(), 1);
        assert!(branches[0].has_true(&fixed)?);
        assert!(cached(&branches[0]));
        assert!(!cached(branches.last().unwrap()));
        Ok(())
    }

    #[test]
    fn solver_pins_conversion_cache_for_its_lifetime() -> Result<(), ClarirsError> {
        use clarirs_core::cache::Cache;

        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx);
        let x = ctx.bvs("pin_x", 64)?;
        let constraint = ctx.eq_(&x, &ctx.bvv(BitVec::from((42, 64)))?)?;
        solver.add(&constraint)?;
        assert!(solver.satisfiable()?);

        crate::Z3_AST_CACHE.with(|cache| {
            assert!(cache.get(&x.hash()).is_some());
            assert!(cache.get(&constraint.hash()).is_some());
        });

        drop(solver);
        crate::Z3_AST_CACHE.with(|cache| {
            assert!(cache.get(&x.hash()).is_none());
            assert!(cache.get(&constraint.hash()).is_none());
        });
        Ok(())
    }

    #[test]
    fn direct_models_require_plain_constraints() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        for (timeout, core) in [(Some(10_000), false), (None, true)] {
            let mut solver = Z3Solver::new_with_options(&ctx, timeout, core);
            solver.add(&ctx.bools("flag")?)?;
            assert!(solver.plain_constraints().is_none());
        }
        Ok(())
    }

    #[test]
    fn byte_models_are_verified_before_reuse() -> Result<(), ClarirsError> {
        use clarirs_core::solver_mixins::ModelCacheMixin;

        let ctx = Context::new();
        let cache_size = || SOLVER_CACHE.with(|cache| cache.borrow().len());
        let before = cache_size();
        let mut s = ModelCacheMixin::new(Z3Solver::new(&ctx));
        let packet = ctx.bvs("packet", 72)?;
        let head = ctx.extract(&packet, 71, 64)?;
        let tail = ctx.extract(&packet, 7, 0)?;
        let value = ctx.bvv(BitVec::from((42, 8)))?;
        s.add(&ctx.eq_(&value, &head)?)?;
        s.add(&ctx.neq(&tail, &value)?)?;
        assert!(s.satisfiable()?);
        assert_eq!(s.eval(&head)?, value);
        assert_ne!(s.eval(&tail)?, value);
        assert_eq!(cache_size(), before);

        let mut branch = s.clone();
        branch.add(&ctx.eq_(&tail, &value)?)?;
        assert!(!branch.satisfiable()?);
        assert_eq!(cache_size(), before + 1);
        drop(branch);
        assert!(s.satisfiable()?);
        assert_eq!(cache_size(), before);

        // Neither complement works here, but the solver has other choices.
        s.clear()?;
        let x = ctx.bvs("x", 8)?;
        s.add(&ctx.neq(&x, ctx.bvv(BitVec::zeros(8))?)?)?;
        s.add(&ctx.neq(&x, ctx.bvv(BitVec::ones(8))?)?)?;
        // A second variable rules out the independent scalar bounds shortcut.
        s.add(&ctx.eq_(ctx.bvs("y", 8)?, &value)?)?;
        assert!(s.satisfiable()?);
        assert_eq!(cache_size(), before + 1);
        Ok(())
    }

    #[test]
    fn byte_model_answers_a_packet_query_without_a_prior_check() -> Result<(), ClarirsError> {
        use clarirs_core::solver_mixins::ModelCacheMixin;

        let ctx = Context::new();
        let mut s = ModelCacheMixin::new(Z3Solver::new(&ctx));
        let a = ctx.bvs("a", 8)?;
        let b = ctx.bvs("b", 8)?;
        s.add(&ctx.eq_(&a, ctx.bvv(BitVec::from((1, 8)))?)?)?;
        s.add(&ctx.eq_(&b, ctx.bvv(BitVec::from((2, 8)))?)?)?;
        let packet = ctx.concat([a, b, ctx.bvs("free", 8)?])?;
        let before = SOLVER_CACHE.with(|cache| cache.borrow().len());
        let model = s.eval(&packet)?;
        assert_eq!(SOLVER_CACHE.with(|cache| cache.borrow().len()), before);
        assert!(matches!(model.op(), AstOp::BVV(v) if v.to_u64().unwrap() >> 8 == 0x0102));
        Ok(())
    }

    #[test]
    fn test_solver_simple() -> Result<(), ClarirsError> {
        let ctx = Context::new();

        let mut solver = Z3Solver::new(&ctx);

        let x = ctx.bools("x")?;
        let y = ctx.bools("y")?;

        solver.add(&ctx.neq(&x, &y)?)?;

        let x_val = solver.eval(&x).unwrap();
        let y_val = solver.eval(&y).unwrap();

        assert_ne!(x_val, y_val);

        Ok(())
    }

    #[test]
    fn fresh_bindings_and_extra_constraints_remain_branch_local() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut cached = ModelCacheMixin::new(Z3Solver::new(&ctx));
        let mut plain = Z3Solver::new(&ctx);
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let three = ctx.bvv(BitVec::from((3, 8)))?;
        let four = ctx.bvv(BitVec::from((4, 8)))?;
        let pinned = ctx.eq_(&x, &three)?;
        cached.add(&pinned)?;
        plain.add(&pinned)?;
        assert_eq!(cached.eval_unique(&x)?, vec![three.clone()]);

        for value in [&three, &four] {
            let mut branch = cached.clone();
            let mut control = plain.clone();
            let bound = ctx.eq_(&y, value)?;
            let excluded = ctx.neq(&y, value)?;
            branch.add(&bound)?;
            control.add(&bound)?;
            assert!(branch.satisfiable_with_extra(std::slice::from_ref(&pinned))?);
            assert!(!branch.satisfiable_with_extra(std::slice::from_ref(&excluded))?);
            assert!(branch.satisfiable()?);
            let sum = ctx.add(&x, &y)?;
            assert_eq!(branch.eval_unique(&sum)?, control.eval_unique(&sum)?);
            branch.add(&excluded)?;
            control.add(&excluded)?;
            assert_eq!(branch.satisfiable()?, control.satisfiable()?);
            assert!(!branch.satisfiable()?);
            assert!(cached.satisfiable_with_extra(&[excluded])?);
        }
        assert_eq!(cached.eval_unique(&y)?.len(), 2);
        Ok(())
    }

    #[test]
    fn branch_snapshots_survive_append_simplify_and_clear() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut left = Z3Solver::new(&ctx);
        let x = ctx.bvs("x", 8)?;
        let five = ctx.bvv(BitVec::from((5, 8)))?;
        let assignment = ctx.eq_(&x, &five)?;
        left.add(&assignment)?;
        left.add(&ctx.true_()?)?;
        let original = left.constraint_snapshot()?;
        let mut right = left.clone();
        assert!(Arc::ptr_eq(&original, &right.constraint_snapshot()?));
        assert!(right.satisfiable()?);

        right.add(&ctx.neq(&x, &five)?)?;
        assert!(!Arc::ptr_eq(&original, &right.constraint_snapshot()?));
        assert!(!right.satisfiable()?);
        assert!(left.satisfiable()?);
        left.simplify()?;
        assert_eq!(left.constraints()?.len(), 1);
        assert_eq!(left.eval(&x)?, five);
        right.clear()?;
        assert!(right.constraints()?.is_empty());
        assert!(right.satisfiable()?);
        assert_eq!(original.as_slice(), &[assignment, ctx.true_()?]);
        assert_eq!(left.eval(&x)?, five);
        Ok(())
    }

    #[test]
    fn interrupted_assumption_discards_only_the_backend() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new_with_options(&ctx, None, true);
        let x = ctx.bvs("x", 32)?;
        let k = |v: u64| ctx.bvv(BitVec::from((v, 32)));
        let lower = ctx.ugt(&x, k(5)?)?;
        let below = ctx.ult(&x, k(3)?)?;
        let above = ctx.eq_(&x, k(6)?)?;
        solver.add(&lower)?;
        assert!(solver.satisfiable()?);

        // Use a deterministic resource limit on this one backend, avoiding
        // dependence on wall-clock time or machine speed.
        let id = solver.cache_id;
        let cached = || SOLVER_CACHE.with(|cache| cache.borrow().contains_key(&id));
        let mut params = RcParamSet::new()?;
        params.set_u32("rlimit", 1)?;
        SOLVER_CACHE.with(|cache| {
            cache
                .borrow_mut()
                .get_mut(&id)
                .unwrap()
                .solver
                .set_params(params)
        })?;
        assert!(matches!(
            solver.satisfiable_with_extra(std::slice::from_ref(&above)),
            Err(ClarirsError::SolverUnknown(_))
        ));
        assert!(!cached());
        assert_eq!(solver.constraints()?, vec![lower]);
        assert!(solver.satisfiable_with_extra(&[above])?);
        assert!(cached());
        assert!(!solver.satisfiable_with_extra(std::slice::from_ref(&below))?);
        assert!(cached());
        solver.add(&below)?;
        assert!(!solver.satisfiable()?);
        let mut core = solver.unsat_core()?;
        core.sort_unstable();
        assert_eq!(core, vec![0, 1]);
        Ok(())
    }

    #[test]
    fn test_last_check_cleared_by_new_assertions() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx);
        let x = ctx.bvs("x", 8)?;
        let k = |v: u64| ctx.bvv(BitVec::from((v, 8)));

        solver.add(&ctx.ugt(&x, &k(5)?)?)?;
        assert!(solver.satisfiable()?);
        solver.add(&ctx.ult(&x, &k(7)?)?)?;
        assert_eq!(solver.eval(&x)?, k(6)?);

        assert!(solver.satisfiable()?);
        solver.add(&ctx.eq_(&x, &k(1)?)?)?;
        assert!(!solver.satisfiable()?);
        assert!(matches!(solver.eval(&x), Err(ClarirsError::Unsat)));
        Ok(())
    }

    #[test]
    fn test_eval_unique_expression_disjoint_from_assertions() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx);
        let x = ctx.bvs("ux", 16)?;
        let y = ctx.bvs("uy", 8)?;
        let k = |v: u64, w: u32| ctx.bvv(BitVec::from((v, w)));
        solver.add(&ctx.eq_(&y, &k(5, 8)?)?)?;
        let below = |c: u64| {
            ctx.ite(
                &ctx.ult(&ctx.urem(&x, &k(10, 16)?)?, &k(c, 16)?)?,
                &k(1, 8)?,
                &k(0, 8)?,
            )
        };
        // x % 10 < 10 always holds
        let unique = below(10)?;
        assert!(!unique.simplify()?.concrete());
        assert_eq!(solver.eval_unique(&unique)?, vec![k(1, 8)?]);
        let two = solver.eval_unique(&below(5)?)?;
        assert_eq!(two.len(), 2);
        assert_ne!(two[0], two[1]);
        // the assertions still decide satisfiability
        solver.add(&ctx.eq_(&y, &k(6, 8)?)?)?;
        assert!(solver.eval_unique(&unique)?.is_empty());
        assert!(solver.eval_unique(&below(5)?)?.is_empty());
        Ok(())
    }

    #[test]
    fn test_last_check_cleared_by_assumption_check() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx);
        let x = ctx.bvs("x", 8)?;
        let k = |v: u64| ctx.bvv(BitVec::from((v, 8)));

        solver.add(&ctx.ult(&x, &k(10)?)?)?;
        assert!(solver.satisfiable()?);
        assert!(!solver.satisfiable_with_extra(&[ctx.eq_(&x, &k(200)?)?])?);
        let v = solver.eval(&x)?;
        assert!(solver.satisfiable_with_extra(&[ctx.eq_(&x, &v)?])?);
        Ok(())
    }

    #[test]
    fn literal_batches_still_require_a_model() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx);
        let row = vec![
            ctx.true_()?,
            ctx.stringv("text")?,
            ctx.bvv(BitVec::ones(129))?,
        ];
        assert_eq!(solver.batch_eval(&row)?, row);
        assert!(solver.batch_eval_n(&row, 0)?.is_empty());
        assert_eq!(solver.batch_eval_n(&row, 3)?, vec![row.clone()]);
        let x = ctx.bvs("x", 129)?;
        solver.add(&ctx.eq_(&x, &row[2])?)?;
        let mixed = [row[0].clone(), row[1].clone(), x];
        assert_eq!(solver.batch_eval(&mixed)?, row);
        assert_eq!(solver.batch_eval_n(&mixed, 2)?, vec![row.clone()]);
        solver.add(&ctx.false_()?)?;
        assert!(matches!(solver.batch_eval(&row), Err(ClarirsError::Unsat)));
        assert!(solver.batch_eval_n(&row, 2)?.is_empty());
        Ok(())
    }

    #[test]
    fn test_batch_eval_consistent_model() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx);

        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        // y == x + 1, so any model must keep that relationship.
        solver.add(&ctx.eq_(&y, &ctx.add(&x, &ctx.bvv(BitVec::from((1, 8)))?)?)?)?;

        let values = solver.batch_eval(&[x.clone(), y.clone()])?;
        assert_eq!(values.len(), 2);
        let (x_val, y_val) = (values[0].clone(), values[1].clone());

        // The two values come from one model, so y_val == x_val + 1.
        let expected_y = ctx
            .add(&x_val, &ctx.bvv(BitVec::from((1, 8)))?)?
            .simplify()?;
        assert_eq!(y_val, expected_y);
        Ok(())
    }

    #[test]
    fn test_eval_n_float_distinguishes_nan_and_signed_zeros() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx);
        let x = ctx.fps("x", FSort::f64())?;

        // x is NaN, 1.5, or IEEE-equal to zero. That is four distinct values:
        // +0.0 and -0.0 differ, and every NaN counts as the same value.
        solver.add(&ctx.or(vec![
            ctx.fp_is_nan(&x)?,
            ctx.fp_eq(&x, &ctx.fpv(Float::from(1.5f64))?)?,
            ctx.fp_eq(&x, &ctx.fpv(Float::from(0.0f64))?)?,
        ])?)?;

        let values = solver.eval_n(&x, 10)?;
        let floats: Vec<&Float> = values
            .iter()
            .map(|v| match v.op() {
                AstOp::FPV(f) => f,
                other => panic!("expected a float constant, got {other:?}"),
            })
            .collect();
        assert_eq!(floats.len(), 4);
        assert_eq!(floats.iter().filter(|f| f.is_nan()).count(), 1);
        let bits: std::collections::HashSet<u64> = floats
            .iter()
            .filter(|f| !f.is_nan())
            .map(|f| f.to_ieee_bits().to_u64().unwrap())
            .collect();
        assert_eq!(
            bits,
            [0.0f64.to_bits(), (-0.0f64).to_bits(), 1.5f64.to_bits()].into()
        );
        Ok(())
    }

    #[test]
    fn test_eval_ieee_bits_of_nan() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx);
        let x = ctx.fps("x", FSort::f64())?;
        solver.add(&ctx.fp_is_nan(&x)?)?;

        // fp.to_ieee_bv(NaN) evaluates to a NaN encoding (rewriter.hi_fp_unspecified).
        let bits = ctx.fp_to_ieeebv(&x)?;
        let as_u64 = |ast: &AstRef<'_>| match ast.op() {
            AstOp::BVV(bv) => bv.to_u64().unwrap(),
            other => panic!("expected a bitvector constant, got {other:?}"),
        };
        for value in [solver.eval(&bits)?, solver.eval_n(&bits, 1)?.remove(0)] {
            // The exponent field (bits 62..52) is all ones for every NaN.
            assert_eq!((as_u64(&value) >> 52) & 0x7ff, 0x7ff);
        }
        assert_eq!(as_u64(&solver.eval(&ctx.extract(&bits, 62, 52)?)?), 0x7ff);
        let roundtrip = ctx.bv_to_fp(&bits, FSort::f64())?;
        assert!(matches!(solver.eval(&roundtrip)?.op(), AstOp::FPV(f) if f.is_nan()));
        Ok(())
    }

    #[test]
    fn test_batch_eval_n_enumerates_distinct_consistent_rows() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx);
        let k = |v: u64| ctx.bvv(BitVec::from((v, 8)));

        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        // x < 3 and y == x + 1: exactly three (x, y) rows exist.
        solver.add(&ctx.ult(&x, &k(3)?)?)?;
        solver.add(&ctx.eq_(&y, &ctx.add(&x, &k(1)?)?)?)?;

        let rows = solver.batch_eval_n(&[x.clone(), y.clone()], 10)?;
        assert_eq!(rows.len(), 3);
        let mut seen = std::collections::HashSet::new();
        for row in &rows {
            assert_eq!(row.len(), 2);
            // Every row is one model, so y == x + 1 holds within it.
            let expected_y = ctx.add(&row[0], &k(1)?)?.simplify()?;
            assert_eq!(row[1], expected_y);
            // Rows are distinct as tuples.
            assert!(seen.insert((row[0].hash(), row[1].hash())));
        }

        // Asking for fewer rows truncates; the single-expression entry points
        // agree with the batch.
        assert_eq!(solver.batch_eval_n(&[x.clone(), y.clone()], 2)?.len(), 2);
        let xs = solver.eval_n(&x, 10)?;
        assert_eq!(xs.len(), 3);
        assert!(xs.iter().all(|v| v.concrete()));
        assert_eq!(solver.batch_eval(&[x.clone(), y.clone()])?.len(), 2);
        Ok(())
    }

    #[test]
    fn test_batch_eval_n_unsat() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx);
        let k = |v: u64| ctx.bvv(BitVec::from((v, 8)));
        let x = ctx.bvs("x", 8)?;
        solver.add(&ctx.eq_(&x, &k(5)?)?)?;
        solver.add(&ctx.eq_(&x, &k(6)?)?)?;

        // No rows, and the single-model entry points report Unsat.
        assert!(solver.batch_eval_n(&[x.clone(), k(9)?], 3)?.is_empty());
        assert!(solver.batch_eval_n(&[], 3)?.is_empty());
        assert!(solver.eval_n(&x, 3)?.is_empty());
        assert!(matches!(
            solver.batch_eval(std::slice::from_ref(&x)),
            Err(ClarirsError::Unsat)
        ));
        assert!(matches!(solver.eval(&x), Err(ClarirsError::Unsat)));
        Ok(())
    }

    /// The model cache must never change an answer: a cached and a cacheless
    /// Z3 solver agree on satisfiability and evaluation.
    #[test]
    fn product_model_is_verified_before_use() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 32)?;
        let k = |n: u64, width| ctx.bvv(BitVec::from((n, width)));
        let product = ctx.mul(&x, k(37, 32)?)?;
        let lo = ctx.byte_reverse(ctx.extract(&product, 23, 0)?)?;
        let hi = ctx.extract(ctx.byte_reverse(&product)?, 7, 0)?;
        let square = ctx.mul(&x, &x)?;
        let mut s = ModelCacheMixin::new(Z3Solver::new(&ctx));
        let id = s.inner().cache_id;
        let cached = || SOLVER_CACHE.with_borrow(|cache| cache.contains_key(&id));
        s.add(&ctx.eq_(k(0x563412, 24)?, &lo)?)?;
        s.add(&ctx.or2(
            ctx.and2(ctx.uge(&hi, k(16, 8)?)?, ctx.ule(&hi, k(18, 8)?)?)?,
            ctx.eq_(&hi, k(255, 8)?)?,
        )?)?;
        s.add(&ctx.ult(&square, k(1 << 31, 32)?)?)?;
        let value = s.eval(&x)?;
        assert!(!cached());
        assert!(s.satisfiable()?);
        assert!(!cached());
        let mut reference = s.inner().clone();
        reference.add(&ctx.eq_(&x, value)?)?;
        assert!(reference.satisfiable()?);
        // The same filter can still succeed after a conflicting addition.
        // The candidate cannot answer UNSAT, so the backend must run.
        s.add(&ctx.uge(&square, k(1 << 31, 32)?)?)?;
        assert!(!s.satisfiable()?);
        assert!(cached());
        Ok(())
    }

    #[test]
    fn linear_witness_checks_side_conditions_and_all_equations() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let byte = |n: u64| ctx.bvv(BitVec::from((n, 8)));
        let mut s = ModelCacheMixin::new(Z3Solver::new(&ctx));
        fn cached<'c>(s: &ModelCacheMixin<'c, Z3Solver<'c>>) -> bool {
            SOLVER_CACHE.with_borrow(|cache| cache.contains_key(&s.inner().cache_id))
        }
        // The first pivot needs a column swap. The second is even, so
        // there are two solutions modulo 256.
        s.add(&ctx.eq_(ctx.add(ctx.mul(byte(2)?, &x)?, &y)?, byte(11)?)?)?;
        s.add(&ctx.eq_(byte(17)?, ctx.add(ctx.mul(&x, byte(4)?)?, &y)?)?)?;
        assert!(s.satisfiable()?);
        assert_eq!(s.batch_eval(&[x.clone(), y.clone()])?, [byte(3)?, byte(5)?]);
        assert!(!cached(&s));
        let mut other = s.clone();
        other.add(&ctx.ugt(&x, byte(100)?)?)?;
        assert!(other.satisfiable()?);
        assert!(cached(&other));
        assert_eq!(other.eval(&x)?, byte(131)?);
        let mut conflict = s.clone();
        conflict.add(&ctx.eq_(ctx.add(&x, &y)?, byte(9)?)?)?;
        assert!(!conflict.satisfiable()?);
        assert!(cached(&conflict));
        assert_eq!(s.batch_eval_n(&[x, y], 3)?.len(), 2);
        Ok(())
    }

    #[test]
    fn free_queries_preserve_timeout_and_assertions() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut raw = Z3Solver::new_with_timeout(&ctx, Some(5000));
        let x = ctx.bvs("independent", 8)?;
        let y = ctx.bvs("subject", 8)?;
        let k = |v: u64| ctx.bvv(BitVec::from((v, 8)));
        raw.add(&ctx.eq_(&y, k(9)?)?)?;
        let empty = raw.independent_solver().unwrap();
        assert_eq!(empty.timeout, raw.timeout);
        assert!(empty.constraints()?.is_empty());
        assert!(raw.plain_constraints().is_none());
        let tracked = Z3Solver::new_with_options(&ctx, Some(5000), true);
        assert!(tracked.independent_solver().is_none());
        assert!(!tracked.zero_completion());
        let mut cache = ModelCacheMixin::new(raw.clone());
        assert!(cache.satisfiable()?);
        for term in [
            ctx.sub(k(17)?, ctx.and2(&x, k(64)?)?)?,
            ctx.ite(ctx.eq_(&x, k(173)?)?, k(4)?, k(15)?)?,
            ctx.ite(ctx.ult(&x, k(91)?)?, k(6)?, k(9)?)?,
        ] {
            let values = raw.eval_n(&term, 3)?;
            assert_eq!(values.len(), 2);
            assert_eq!(cache.eval_for_cardinality(&term, 3)?, values);
            assert_eq!(cache.constraints()?, raw.constraints()?);
        }
        let mut branch = cache.clone();
        branch.add(&ctx.eq_(&x, k(173)?)?)?;
        assert_eq!(branch.eval_unique(&x)?, vec![k(173)?]);
        assert_eq!(cache.eval_unique(&x)?.len(), 2);
        branch.add(&ctx.eq_(&y, k(8)?)?)?;
        assert!(!branch.satisfiable()?);
        assert!(cache.satisfiable()?);
        Ok(())
    }

    #[test]
    fn exact_witnesses_match_backend_order() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("free", 8)?;
        let y = ctx.bvs("pinned", 8)?;
        let select = ctx.bools("switch")?;
        let k = |v: u64| ctx.bvv(BitVec::from((v, 8)));
        let mut raw = Z3Solver::new(&ctx);
        assert!(raw.zero_completion());
        assert!(Z3Solver::new_with_timeout(&ctx, Some(1000)).zero_completion());
        assert!(!Z3Solver::new_with_options(&ctx, None, true).zero_completion());
        let bit = ctx.and2(&x, k(16)?)?;
        let terms = [
            ctx.sub(k(100)?, &bit)?,
            ctx.ite(&select, k(3)?, k(41)?)?,
            ctx.concat([bit.clone(), bit.clone()])?,
            ctx.ashr(&x, k(7)?)?,
            ctx.lshr(ctx.and2(&x, k(0x7f)?)?, k(6)?)?.simplify()?,
            ctx.ite(ctx.eq_(&x, k(0)?)?, k(23)?, k(5)?)?,
        ];
        for constrained in [false, true] {
            if constrained {
                raw.add(&ctx.eq_(&y, k(7)?)?)?;
            }
            let mut cached = ModelCacheMixin::new(raw.clone());
            assert!(cached.satisfiable()?);
            for expr in &terms {
                let pair = raw.eval_n(expr, 3)?;
                assert_eq!(pair.len(), 2);
                assert_eq!(cached.eval_for_cardinality(expr, 3)?, pair);
            }
            if constrained {
                let offset = ctx.sub(&y, &bit)?;
                assert_eq!(
                    cached.eval_for_cardinality(&offset, 3)?,
                    raw.eval_n(&offset, 3)?
                );
            }
        }
        let mut branch = ModelCacheMixin::new(raw);
        branch.add(&ctx.ult(&x, k(16)?)?)?;
        assert!(branch.satisfiable()?);
        assert_eq!(branch.eval_for_cardinality(&bit, 3)?, vec![k(0)?]);
        branch.add(&ctx.uge(&x, k(16)?)?)?;
        assert!(branch.eval_for_cardinality(&bit, 3)?.is_empty());
        Ok(())
    }

    #[test]
    fn exclusion_after_sampling_preserves_rare_outcomes() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.bvs("rare", 32)?;
        let y = ctx.bvs("unrelated", 32)?;
        let k = |v: u64| ctx.bvv(BitVec::from((v, 32)));
        let mut raw = Z3Solver::new(&ctx);
        raw.add(&ctx.eq_(&y, k(7)?)?)?;
        let mut cached = ModelCacheMixin::new(raw.clone());
        assert!(cached.satisfiable()?);
        let uncommon = ctx.eq_(&x, k(37)?)?;
        let bit = ctx.and2(&x, k(1)?)?;
        let rare = ctx.ite(&uncommon, k(99)?, k(3)?)?;
        let three = ctx.ite(&uncommon, k(99)?, &bit)?;
        let pair = ctx.ite(&uncommon, k(1)?, &bit)?;
        // One sample, with and without an alternative.
        assert_eq!(cached.eval_unique(&rare)?.len(), 2);
        let zero = ctx.sub(&x, &x)?;
        assert_eq!(cached.eval_unique(&zero)?, vec![k(0)?]);
        assert_eq!(
            cached.eval_for_cardinality(&rare, 3)?,
            raw.eval_n(&rare, 3)?
        );
        // Two samples, with and without a third value.
        let vals = cached.eval_for_cardinality(&three, 3)?;
        assert_eq!(vals.len(), 3);
        for v in [0, 1, 99] {
            assert!(vals.contains(&k(v)?));
        }
        assert_eq!(
            cached.eval_for_cardinality(&pair, 3)?,
            raw.eval_n(&pair, 3)?
        );
        // The isolated exclusion does not change the original solver.
        assert_eq!(cached.constraints()?, raw.constraints()?);
        assert_eq!(cached.eval_n(&y, 2)?, vec![k(7)?]);
        let mut constrained = cached.clone();
        constrained.add(&ctx.neq(&x, k(37)?)?)?;
        assert!(constrained.satisfiable()?);
        assert_eq!(constrained.eval_unique(&rare)?, vec![k(3)?]);
        assert_eq!(cached.eval_unique(&rare)?.len(), 2);
        Ok(())
    }

    #[test]
    fn test_model_cache_matches_cacheless() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut cached = ModelCacheMixin::new(Z3Solver::new(&ctx));
        let mut cacheless = Z3Solver::new(&ctx);

        let x = ctx.bvs("x", 32)?;
        // 10 <= x <= 20
        let c1 = ctx.uge(&x, &ctx.bvv(BitVec::from((10, 32)))?)?;
        let c2 = ctx.ule(&x, &ctx.bvv(BitVec::from((20, 32)))?)?;
        cached.add(&c1)?;
        cached.add(&c2)?;
        cacheless.add(&c1)?;
        cacheless.add(&c2)?;

        // Satisfiability agrees, and a second (cached) check still agrees.
        assert_eq!(cached.satisfiable()?, cacheless.satisfiable()?);
        assert!(cached.satisfiable()?);

        // Any value the cache yields for x must lie within the constraints.
        let v = cached.eval(&x)?;
        let in_range = cached.is_true(&ctx.and2(
            &ctx.uge(&v, &ctx.bvv(BitVec::from((10, 32)))?)?,
            &ctx.ule(&v, &ctx.bvv(BitVec::from((20, 32)))?)?,
        )?)?;
        assert!(
            in_range,
            "cached eval produced an out-of-range value: {v:?}"
        );

        // A satisfiable extra constraint reachable by a cached model.
        let extra_sat = ctx.eq_(&x, v.clone().into_bitvec().unwrap())?;
        assert!(cached.satisfiable_with_extra(&[extra_sat])?);

        // An unsatisfiable extra constraint must fall through and report unsat.
        let extra_unsat = ctx.eq_(&x, &ctx.bvv(BitVec::from((100, 32)))?)?;
        assert_eq!(
            cached.satisfiable_with_extra(std::slice::from_ref(&extra_unsat))?,
            cacheless.satisfiable_with_extra(&[extra_unsat])?,
        );
        assert!(
            !cached.satisfiable_with_extra(&[ctx.eq_(&x, &ctx.bvv(BitVec::from((100, 32)))?)?])?
        );

        Ok(())
    }

    #[test]
    fn mixed_integer_bounds_can_avoid_the_backend() -> Result<(), ClarirsError> {
        use clarirs_core::solver_mixins::ModelCacheMixin;

        let ctx = Context::new();
        let mut s = ModelCacheMixin::new(Z3Solver::new(&ctx));
        let id = s.inner().cache_id;
        let live = || SOLVER_CACHE.with(|solvers| solvers.borrow().contains_key(&id));
        let x = ctx.bvs("x", 32)?;
        let bv = |n: u64| ctx.bvv(BitVec::from((n, 32)));
        s.add(&ctx.uge(&x, bv(16)?)?)?;
        s.add(&ctx.slt(&x, bv(32)?)?)?;
        s.add(&ctx.neq(&x, bv(16)?)?)?;
        s.add(&ctx.neq(&x, bv(u32::MAX.into())?)?)?;
        assert!(s.satisfiable()?);
        assert_eq!(s.min_unsigned(&x)?, bv(17)?);
        assert_eq!(s.max_unsigned(&x)?, bv(0xffff_fffe)?);
        assert_eq!(s.min_signed(&x)?, bv(0x8000_0000)?);
        assert_eq!(s.max_signed(&x)?, bv(31)?);
        assert!(s.has_true(&ctx.eq_(&x, bv(31)?)?)?);
        assert!(!s.satisfiable_with_extra(&[ctx.eq_(&x, bv(32)?)?])?);
        assert!(!live());

        // A second variable invalidates the single-variable proof.
        let y = ctx.bvs("y", 32)?;
        s.add(&ctx.eq_(&x, &y)?)?;
        assert!(s.satisfiable()?);
        assert!(live());
        Ok(())
    }

    #[test]
    fn test_model_cache_unsat() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut cached = ModelCacheMixin::new(Z3Solver::new(&ctx));

        let x = ctx.bvs("x", 8)?;
        cached.add(&ctx.eq_(&x, &ctx.bvv(BitVec::from((1, 8)))?)?)?;
        cached.add(&ctx.eq_(&x, &ctx.bvv(BitVec::from((2, 8)))?)?)?;

        // Unsat, and the cached flag keeps it unsat on repeated checks.
        assert!(!cached.satisfiable()?);
        assert!(!cached.satisfiable()?);
        Ok(())
    }

    #[test]
    fn test_fp_neq_is_ieee() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.fps("x", FSort::f64())?;

        // not(fp.eq x x) is satisfiable for floats: NaN is IEEE-unequal to
        // itself...
        let mut solver = Z3Solver::new(&ctx);
        solver.add(&ctx.not(&ctx.fp_eq(&x, &x)?)?)?;
        assert!(solver.satisfiable()?);

        // ...and NaN is the only witness.
        solver.add(&ctx.not(&ctx.fp_is_nan(&x)?)?)?;
        assert!(!solver.satisfiable()?);

        // `distinct` is identity of the value, as in Z3: x != x has no
        // witness, NaN included.
        let mut solver = Z3Solver::new(&ctx);
        solver.add(&ctx.neq(&x, &x)?)?;
        assert!(!solver.satisfiable()?);

        Ok(())
    }

    #[test]
    fn test_fp_eq_and_eq_differ_on_signed_zero() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let x = ctx.fps("x", FSort::f64())?;
        let pos_zero = ctx.fpv(Float::from(0.0f64))?;
        let neg_zero = ctx.fpv(Float::from(-0.0f64))?;

        // fp.eq x +0.0 admits -0.0.
        let mut solver = Z3Solver::new(&ctx);
        solver.add(&ctx.fp_eq(&x, &pos_zero)?)?;
        assert!(solver.satisfiable_with_extra(&[ctx.eq_(&x, &neg_zero)?])?);

        // x = +0.0 does not.
        let mut solver = Z3Solver::new(&ctx);
        solver.add(&ctx.eq_(&x, &pos_zero)?)?;
        assert!(!solver.satisfiable_with_extra(&[ctx.eq_(&x, &neg_zero)?])?);

        Ok(())
    }

    #[test]
    fn composite_checks_one_representative_per_predicate() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut s = CompositeSolver::new(&ctx, Z3Solver::new(&ctx));
        let newline = ctx.bvv(BitVec::from((10, 8)))?;
        let cache_size = || SOLVER_CACHE.with(|cache| cache.borrow().len());
        let before = cache_size();
        for i in 0..32 {
            let byte = ctx.bvs(format!("byte_{i}"), 8)?;
            s.add(&ctx.neq(&byte, &newline)?)?;
            if i % 2 == 0 {
                s.add(&ctx.ugt(&byte, &newline)?)?;
            }
        }
        assert!(s.satisfiable()?);
        assert_eq!(cache_size(), before + 2);

        // A previously skipped child must open its own backend when needed.
        let mut branch = s.clone();
        let last = ctx.bvs("byte_31", 8)?;
        branch.add(&ctx.eq_(&last, &newline)?)?;
        assert!(!branch.satisfiable()?);
        assert_eq!(cache_size(), before + 3);
        drop(branch);
        assert!(s.satisfiable()?);
        assert_eq!(cache_size(), before + 2);
        drop(s);
        assert_eq!(cache_size(), before);
        Ok(())
    }

    #[test]
    fn composite_respects_name_specific_replacements() -> Result<(), ClarirsError> {
        use clarirs_core::solver_mixins::ReplacementSolver;

        let ctx = Context::new();
        let x = ctx.bvs("x", 8)?;
        let y = ctx.bvs("y", 8)?;
        let four = ctx.bvv(BitVec::from((4, 8)))?;
        let mut template = ReplacementSolver::new_with_options(Z3Solver::new(&ctx), false);
        template.add_replacement(x.clone(), four.clone());
        template.add_replacement(y.clone(), ctx.bvv(BitVec::from((5, 8)))?);
        let mut s = CompositeSolver::new(&ctx, template);
        s.add(&ctx.eq_(&x, &four)?)?;
        s.add(&ctx.eq_(&y, &four)?)?;
        assert!(!s.satisfiable()?);
        Ok(())
    }

    #[test]
    fn test_solver_unsat() -> Result<(), ClarirsError> {
        let ctx = Context::new();

        let mut solver = Z3Solver::new(&ctx);

        let x = ctx.bools("x")?;
        let y = ctx.bools("y")?;

        solver.add(&ctx.eq_(&x, &y)?)?;
        solver.add(&ctx.neq(&x, &y)?)?;

        assert!(!solver.satisfiable()?);

        Ok(())
    }

    #[test]
    fn test_solver_bool() -> Result<(), ClarirsError> {
        let ctx = Context::new();

        let mut solver = Z3Solver::new(&ctx);

        let x = ctx.bools("x")?;
        let y = ctx.bools("y")?;

        solver.add(&ctx.not(&ctx.eq_(&x, &y)?)?).unwrap();
        solver.add(&ctx.eq_(&x, &ctx.true_()?)?).unwrap();

        let x_val = solver.eval(&x).unwrap();
        let y_val = solver.eval(&y).unwrap();

        assert_ne!(x_val, y_val);
        assert!(x_val.is_true());
        assert!(y_val.is_false());

        Ok(())
    }

    mod test_eval_bool {
        use super::*;

        #[test]
        fn test_eval_bool_symbol() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            let x = ctx.bools("x")?;
            solver.add(&ctx.eq_(&x, &ctx.true_()?)?)?;

            let result = solver.eval(&x)?;
            assert!(result.is_true());

            Ok(())
        }

        #[test]
        fn test_eval_bool_value() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            let t = ctx.true_()?;
            let f = ctx.false_()?;

            assert!(solver.satisfiable()?);
            let t_result = solver.eval(&t)?;
            let f_result = solver.eval(&f)?;

            assert!(t_result.is_true());
            assert!(f_result.is_false());

            Ok(())
        }

        #[test]
        fn test_eval_bool_not() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Test with concrete value
            let t = ctx.true_()?;
            let not_t = ctx.not(&t)?;
            let result = solver.eval(&not_t)?;
            assert!(result.is_false());

            // Test with symbolic value
            let x = ctx.bools("x")?;
            solver.add(&ctx.eq_(&x, &ctx.true_()?)?)?;
            let not_x = ctx.not(&x)?;
            let result = solver.eval(&not_x)?;
            assert!(result.is_false());

            Ok(())
        }

        #[test]
        fn test_eval_bool_and() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Test with concrete values - truth table
            let t = ctx.true_()?;
            let f = ctx.false_()?;

            let tt = solver.eval(&ctx.and2(&t, &t)?)?;
            let tf = solver.eval(&ctx.and2(&t, &f)?)?;
            let ft = solver.eval(&ctx.and2(&f, &t)?)?;
            let ff = solver.eval(&ctx.and2(&f, &f)?)?;

            assert!(tt.is_true());
            assert!(tf.is_false());
            assert!(ft.is_false());
            assert!(ff.is_false());

            // Test with symbolic values
            let x = ctx.bools("x")?;
            let y = ctx.bools("y")?;
            solver.add(&ctx.eq_(&x, &ctx.true_()?)?)?;
            solver.add(&ctx.eq_(&y, &ctx.false_()?)?)?;

            let result = solver.eval(&ctx.and2(&x, &y)?)?;
            assert!(result.is_false());

            Ok(())
        }

        #[test]
        fn test_eval_bool_or() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Test with concrete values - truth table
            let t = ctx.true_()?;
            let f = ctx.false_()?;

            let tt = solver.eval(&ctx.or2(&t, &t)?)?;
            let tf = solver.eval(&ctx.or2(&t, &f)?)?;
            let ft = solver.eval(&ctx.or2(&f, &t)?)?;
            let ff = solver.eval(&ctx.or2(&f, &f)?)?;

            assert!(tt.is_true());
            assert!(tf.is_true());
            assert!(ft.is_true());
            assert!(ff.is_false());

            // Test with symbolic values
            let x = ctx.bools("x")?;
            let y = ctx.bools("y")?;
            solver.add(&ctx.eq_(&x, &ctx.false_()?)?)?;
            solver.add(&ctx.eq_(&y, &ctx.true_()?)?)?;

            let result = solver.eval(&ctx.or2(&x, &y)?)?;
            assert!(result.is_true());

            Ok(())
        }

        #[test]
        fn test_eval_bool_xor() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Test with concrete values - truth table
            let t = ctx.true_()?;
            let f = ctx.false_()?;

            let tt = solver.eval(&ctx.xor2(&t, &t)?)?;
            let tf = solver.eval(&ctx.xor2(&t, &f)?)?;
            let ft = solver.eval(&ctx.xor2(&f, &t)?)?;
            let ff = solver.eval(&ctx.xor2(&f, &f)?)?;

            assert!(tt.is_false());
            assert!(tf.is_true());
            assert!(ft.is_true());
            assert!(ff.is_false());

            // Test with symbolic values
            let x = ctx.bools("x")?;
            let y = ctx.bools("y")?;
            solver.add(&ctx.eq_(&x, &ctx.true_()?)?)?;
            solver.add(&ctx.eq_(&y, &ctx.true_()?)?)?;

            let result = solver.eval(&ctx.xor2(&x, &y)?)?;
            assert!(result.is_false());

            Ok(())
        }

        #[test]
        fn test_eval_bool_eq() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Test with concrete values
            let t = ctx.true_()?;
            let f = ctx.false_()?;

            let tt = solver.eval(&ctx.eq_(&t, &t)?)?;
            let tf = solver.eval(&ctx.eq_(&t, &f)?)?;

            assert!(tt.is_true());
            assert!(tf.is_false());

            // Test with symbolic values
            let x = ctx.bools("x")?;
            let y = ctx.bools("y")?;
            solver.add(&ctx.eq_(&x, &ctx.true_()?)?)?;
            solver.add(&ctx.eq_(&y, &ctx.true_()?)?)?;

            let result = solver.eval(&ctx.eq_(&x, &y)?)?;
            assert!(result.is_true());

            Ok(())
        }

        #[test]
        fn test_eval_bool_neq() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Test with concrete values
            let t = ctx.true_()?;
            let f = ctx.false_()?;

            let tt = solver.eval(&ctx.neq(&t, &t)?)?;
            let tf = solver.eval(&ctx.neq(&t, &f)?)?;

            assert!(tt.is_false());
            assert!(tf.is_true());

            // Test with symbolic values
            let x = ctx.bools("x")?;
            let y = ctx.bools("y")?;
            solver.add(&ctx.eq_(&x, &ctx.true_()?)?)?;
            solver.add(&ctx.eq_(&y, &ctx.false_()?)?)?;

            let result = solver.eval(&ctx.neq(&x, &y)?)?;
            assert!(result.is_true());

            Ok(())
        }

        #[test]
        fn test_eval_bool_if() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Test with concrete values
            let t = ctx.true_()?;
            let f = ctx.false_()?;

            let tt = solver.eval(&ctx.ite(&t, &t, &f)?)?;
            let tf = solver.eval(&ctx.ite(&f, &t, &f)?)?;

            assert!(tt.is_true());
            assert!(tf.is_false());

            // Test with symbolic values
            let c = ctx.bools("c")?;
            let x = ctx.bools("x")?;
            let y = ctx.bools("y")?;

            solver.add(&ctx.eq_(&c, &ctx.true_()?)?)?;
            solver.add(&ctx.eq_(&x, &ctx.true_()?)?)?;
            solver.add(&ctx.eq_(&y, &ctx.false_()?)?)?;

            let result = solver.eval(&ctx.ite(c, x, y)?)?;
            assert!(result.is_true());

            Ok(())
        }
    }

    mod test_bitvec_optimize {
        use super::*;

        #[test]
        fn test_min_unsigned_concrete() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Using a concrete value should return the same value
            let bv = ctx.bvv(BitVec::from((42, 64)))?;
            let result = solver.min_unsigned(&bv)?;

            assert_eq!(result, bv);

            Ok(())
        }

        #[test]
        fn test_max_unsigned_concrete() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Using a concrete value should return the same value
            let bv = ctx.bvv(BitVec::from((42, 64)))?;
            let result = solver.max_unsigned(&bv)?;

            assert_eq!(result, bv);

            Ok(())
        }

        #[test]
        fn test_min_unsigned_constrained() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Create a variable with constraints
            let x = ctx.bvs("x", 64)?;

            // Add constraints: 10 <= x <= 20
            let lower_bound = ctx.bvv(BitVec::from((10, 64)))?;
            let upper_bound = ctx.bvv(BitVec::from((20, 64)))?;

            solver.add(&ctx.uge(&x, &lower_bound)?)?;
            solver.add(&ctx.ule(&x, &upper_bound)?)?;

            // Min value should be 10
            let result = solver.min_unsigned(&x)?;
            assert_eq!(result, lower_bound);

            Ok(())
        }

        #[test]
        fn test_max_unsigned_constrained() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Create a variable with constraints
            let x = ctx.bvs("x", 64)?;

            // Add constraints: 10 <= x <= 20
            let lower_bound = ctx.bvv(BitVec::from((10, 64)))?;
            let upper_bound = ctx.bvv(BitVec::from((20, 64)))?;

            solver.add(&ctx.uge(&x, &lower_bound)?)?;
            solver.add(&ctx.ule(&x, &upper_bound)?)?;

            // Max value should be 20
            let result = solver.max_unsigned(&x)?;
            assert_eq!(result, upper_bound);

            Ok(())
        }

        #[test]
        fn test_min_unsigned_complex() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Create variables
            let x = ctx.bvs("x", 8)?;
            let y = ctx.bvs("y", 8)?;

            // Add constraints:
            // x must be greater than 5
            // y must be less than 10
            // x + y must be even (lowest bit is 0)
            let five = ctx.bvv(BitVec::from((5, 8)))?;
            let ten = ctx.bvv(BitVec::from((10, 8)))?;

            solver.add(&ctx.ugt(&x, &five)?)?;
            solver.add(&ctx.ult(&y, &ten)?)?;

            // x + y must be even
            let sum = ctx.add(&x, &y)?;
            let zero = ctx.bvv(BitVec::from((0, 1)))?;
            solver.add(&ctx.eq_(&ctx.extract(&sum, 0, 0)?, &zero)?)?;

            // Find min value of x
            let result = solver.min_unsigned(&x)?;

            // Min value should be 6
            // Because x > 5, and if x = 6 and y = 0, then 6+0=6 which is even
            let six = ctx.bvv(BitVec::from((6, 8)))?;
            assert_eq!(result, six);

            Ok(())
        }

        #[test]
        fn test_max_unsigned_complex() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Create variables
            let x = ctx.bvs("x", 8)?;
            let y = ctx.bvs("y", 8)?;

            // Add constraints:
            // x must be less than 100
            // y must be greater than 20
            // x must be greater than y
            let hundred = ctx.bvv(BitVec::from((100, 8)))?;
            let twenty = ctx.bvv(BitVec::from((20, 8)))?;

            solver.add(&ctx.ult(&x, &hundred)?)?;
            solver.add(&ctx.ugt(&y, &twenty)?)?;
            solver.add(&ctx.ugt(&x, &y)?)?;

            // Find max value of x
            let result = solver.max_unsigned(&x)?;

            // Max value should be 99 (since x < 100)
            let ninety_nine = ctx.bvv(BitVec::from((99, 8)))?;
            assert_eq!(result, ninety_nine);

            Ok(())
        }

        // Tests for signed bitvector operations

        #[test]
        fn test_min_signed_concrete() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Using a concrete value should return the same value
            let bv = ctx.bvv(BitVec::from((42, 64)))?;
            let result = solver.min_signed(&bv)?;

            assert_eq!(result, bv);

            Ok(())
        }

        #[test]
        fn test_max_signed_concrete() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Using a concrete value should return the same value
            let bv = ctx.bvv(BitVec::from((42, 64)))?;
            let result = solver.max_signed(&bv)?;

            assert_eq!(result, bv);

            Ok(())
        }

        #[test]
        fn test_min_signed_constrained() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Create a variable with constraints
            let x = ctx.bvs("x", 64)?;

            // Add constraints: -10 <= x <= 20 (in signed interpretation)
            // -10 in 64-bit two's complement is 0xfffffffffffffff6
            let lower_bound = ctx.bvv(BitVec::from((0xfffffffffffffff6, 64)))?;
            let upper_bound = ctx.bvv(BitVec::from((20, 64)))?;

            solver.add(&ctx.sge(&x, &lower_bound)?)?;
            solver.add(&ctx.sle(&x, &upper_bound)?)?;

            // Min value should be -10
            let result = solver.min_signed(&x)?;
            assert_eq!(result, lower_bound);

            Ok(())
        }

        #[test]
        fn test_max_signed_constrained() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Create a variable with constraints
            let x = ctx.bvs("x", 64)?;

            // Add constraints: -10 <= x <= 20 (in signed interpretation)
            // -10 in 64-bit two's complement is 0xfffffffffffffff6
            let lower_bound = ctx.bvv(BitVec::from((0xfffffffffffffff6, 64)))?;
            let upper_bound = ctx.bvv(BitVec::from((20, 64)))?;

            solver.add(&ctx.sge(&x, &lower_bound)?)?;
            solver.add(&ctx.sle(&x, &upper_bound)?)?;

            // Max value should be 20
            let result = solver.max_signed(&x)?;
            assert_eq!(result, upper_bound);

            Ok(())
        }

        #[test]
        fn test_min_signed_complex() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Create variables
            let x = ctx.bvs("x", 8)?;
            let y = ctx.bvs("y", 8)?;

            // Add constraints:
            // x must be greater than -5 (signed)
            // y must be less than 10 (signed)
            // x + y must be even (lowest bit is 0)

            // -5 in 8-bit two's complement is 0xfb (251 in unsigned)
            let neg_five = ctx.bvv(BitVec::from((0xfb, 8)))?;
            let ten = ctx.bvv(BitVec::from((10, 8)))?;

            solver.add(&ctx.sgt(&x, &neg_five)?)?;
            solver.add(&ctx.slt(&y, &ten)?)?;

            // x + y must be even
            let sum = ctx.add(&x, &y)?;
            let zero = ctx.bvv(BitVec::from((0, 1)))?;
            solver.add(&ctx.eq_(&ctx.extract(&sum, 0, 0)?, &zero)?)?;

            // Find min value of x
            let result = solver.min_signed(&x)?;

            // Min value should be -4 (0xfc in 8-bit two's complement)
            // Because x > -5, and if x = -4 and y = 0, then -4+0=-4 which is even
            let neg_four = ctx.bvv(BitVec::from((0xfc, 8)))?;
            assert_eq!(result, neg_four);

            Ok(())
        }

        #[test]
        fn test_max_signed_complex() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Create variables
            let x = ctx.bvs("x", 8)?;
            let y = ctx.bvs("y", 8)?;

            // Add constraints:
            // x must be less than 100 (signed)
            // y must be greater than -20 (signed)
            // x must be greater than y (signed)
            let hundred = ctx.bvv(BitVec::from((100, 8)))?;

            // -20 in 8-bit two's complement is 0xec (236 in unsigned)
            let neg_twenty = ctx.bvv(BitVec::from((0xec, 8)))?;

            solver.add(&ctx.slt(&x, &hundred)?)?;
            solver.add(&ctx.sgt(&y, &neg_twenty)?)?;
            solver.add(&ctx.sgt(&x, &y)?)?;

            // Find max value of x
            let result = solver.max_signed(&x)?;

            // Max value should be 99 (since x < 100)
            let ninety_nine = ctx.bvv(BitVec::from((99, 8)))?;
            assert_eq!(result, ninety_nine);

            Ok(())
        }

        #[test]
        fn test_min_signed_negative_range() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Create a variable with constraints
            let x = ctx.bvs("x", 8)?;

            // Add constraints: -100 <= x <= -10 (in signed interpretation)
            // -100 in 8-bit two's complement is 0x9c (156 in unsigned)
            // -10 in 8-bit two's complement is 0xf6 (246 in unsigned)
            let lower_bound = ctx.bvv(BitVec::from((0x9c, 8)))?;
            let upper_bound = ctx.bvv(BitVec::from((0xf6, 8)))?;

            solver.add(&ctx.sge(&x, &lower_bound)?)?;
            solver.add(&ctx.sle(&x, &upper_bound)?)?;

            // Min value should be -100
            let result = solver.min_signed(&x)?;
            assert_eq!(result, lower_bound);

            Ok(())
        }

        #[test]
        fn test_max_signed_negative_range() -> Result<(), ClarirsError> {
            let ctx = Context::new();
            let mut solver = Z3Solver::new(&ctx);

            // Create a variable with constraints
            let x = ctx.bvs("x", 8)?;

            // Add constraints: -100 <= x <= -10 (in signed interpretation)
            // -100 in 8-bit two's complement is 0x9c (156 in unsigned)
            // -10 in 8-bit two's complement is 0xf6 (246 in unsigned)
            let lower_bound = ctx.bvv(BitVec::from((0x9c, 8)))?;
            let upper_bound = ctx.bvv(BitVec::from((0xf6, 8)))?;

            solver.add(&ctx.sge(&x, &lower_bound)?)?;
            solver.add(&ctx.sle(&x, &upper_bound)?)?;

            // Max value should be -10
            let result = solver.max_signed(&x)?;
            assert_eq!(result, upper_bound);

            Ok(())
        }
    }

    #[test]
    fn test_unsat_core_simple() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new_with_options(&ctx, None, true);

        let x = ctx.bools("x")?;
        let y = ctx.bools("y")?;

        // Add contradictory constraints
        solver.add(&ctx.eq_(&x, &ctx.true_()?)?)?; // constraint 0
        solver.add(&ctx.eq_(&y, &ctx.true_()?)?)?; // constraint 1
        solver.add(&ctx.eq_(&x, &y)?)?; // constraint 2
        solver.add(&ctx.neq(&x, &y)?)?; // constraint 3 - contradicts with 0, 1, and 2

        // Should be unsat
        assert!(!solver.satisfiable()?);

        // Get unsat core
        let core = solver.unsat_core()?;

        // The core should contain the contradictory constraints
        // At minimum, it should contain constraint 2 and 3 (or 0, 1, and 3)
        assert!(!core.is_empty());
        assert!(core.len() <= 4); // Should be a subset of all constraints

        Ok(())
    }

    #[test]
    fn test_unsat_core_minimal() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new_with_options(&ctx, None, true);

        let x = ctx.bvs("x", 8)?;

        // Add constraints
        let c0 = ctx.ugt(&x, &ctx.bvv(BitVec::from((10, 8)))?)?; // x > 10
        let c1 = ctx.ult(&x, &ctx.bvv(BitVec::from((5, 8)))?)?; // x < 5 - contradicts c0
        let c2 = ctx.ugt(&x, &ctx.bvv(BitVec::from((0, 8)))?)?; // x > 0 - doesn't contribute to unsat

        solver.add(&c0)?; // constraint 0
        solver.add(&c1)?; // constraint 1
        solver.add(&c2)?; // constraint 2

        // Should be unsat
        assert!(!solver.satisfiable()?);

        // Get unsat core
        let core = solver.unsat_core()?;

        // The core should contain constraints 0 and 1, but not necessarily 2
        assert!(!core.is_empty());
        assert!(core.contains(&0));
        assert!(core.contains(&1));

        Ok(())
    }

    #[test]
    fn test_unsat_core_not_enabled() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new(&ctx); // unsat_core not enabled

        let x = ctx.bools("x")?;

        solver.add(&x)?;
        solver.add(&ctx.not(&x)?)?;

        // Should be unsat
        assert!(!solver.satisfiable()?);

        // Getting unsat core should fail because it's not enabled
        assert!(solver.unsat_core().is_err());

        Ok(())
    }

    #[test]
    fn test_unsat_core_on_sat() -> Result<(), ClarirsError> {
        let ctx = Context::new();
        let mut solver = Z3Solver::new_with_options(&ctx, None, true);

        let x = ctx.bools("x")?;
        solver.add(&x)?;

        // Should be sat
        assert!(solver.satisfiable()?);

        // Getting unsat core on a SAT result should fail
        assert!(solver.unsat_core().is_err());

        Ok(())
    }
}
