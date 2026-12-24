//! Drain ready scanner-created edges with a single borrow of each store.
//! The queue order, live function bounds, and all insertions remain serial.
//! Leave the front job in place if it needs a factory, a fresh lift or a
//! callback. Return a consumed prediction with the plan. After an
//! uncommon successor, restart at the normal abort and queue checks.

use std::ops::ControlFlow;

use super::*;
use crate::cfg::graph::{ScanEntry, Store};
use crate::cfg::jobs::ReadyDrain;
use crate::recovery_functions::Step;
use crate::vexlift::prefetch::Instructions;
use crate::vexlift::{IJK_CALL, IJK_RET};

impl BlockScanner {
    pub(super) fn ready_enabled(&self, ctx: &Ctx<'_>) -> bool {
        self.prefetch.is_some()
            && self.conf.arch == ArchKind::Amd64
            && self.conf.fold_ro_const_loads
            && self.eh_sorted.is_empty()
            && ctx.edge_refs.same_store(
                ctx.cfg.py(),
                self.graph.bind(ctx.cfg.py()),
                self.store.bind(ctx.cfg.py()),
                &ctx.sim_procedures,
            )
            && self.conf.call_pushes_ret
            && self.conf.exc_by_end.is_empty()
            && self.fn_ours
            && matches!(
                self.conf.syscall,
                SyscallCheck::Never | SyscallCheck::Dict(_)
            )
            && ctx.progress.is_none()
            && (ctx.func_addrs_from_symbols.cast_exact::<PySet>().is_ok()
                || ctx
                    .func_addrs_from_symbols
                    .cast_exact::<pyo3::types::PyFrozenSet>()
                    .is_ok())
            && ctx.used_prologue_addrs.cast_exact::<PySet>().is_ok()
            && ctx
                .eh_frame_boundary_addrs
                .cast_exact::<PySet>()
                .is_ok_and(|s| s.is_empty())
            && ctx.sim_procedures.cast_exact::<PyDict>().is_ok()
    }

    /// Only after excluding Python notifications for this entire group.
    fn finish_quiet(&self, py: Python<'_>, st: &mut ScanState, addrs: &[u64]) {
        for &addr in addrs {
            st.completed.insert(addr);
        }
        st.cleanup_finished();
        if !addrs.is_empty() {
            self.ijr
                .as_ref()
                .unwrap()
                .chain
                .borrow_mut(py)
                .discard_completed(addrs);
        }
    }

    /// An undecided pending job normally ends the drain, runs completion
    /// and return analysis, then starts a fresh drain. Stay here only if
    /// neither pass can notify anyone or change a status. Consult the
    /// plain CFGFast fields directly, without calling Python under lock.
    #[expect(clippy::too_many_arguments)]
    fn quiet_pending(
        &mut self,
        ctx: &Ctx<'_>,
        st: &mut ScanState,
        funcs: &RecoveryFunctions,
        seg: &SegmentList,
        manager_checked: bool,
        first_seed: &mut Option<u64>,
        hints: Option<&Bound<'_, PyList>>,
    ) -> PyResult<Option<JobRec>> {
        if st.pending.is_empty() && hints.is_none() {
            return Ok(None);
        }
        let (Some(fields), Some(seeds)) = (&ctx.queue_fields, &ctx.updated_nonreturning) else {
            return Ok(None);
        };
        let py = ctx.cfg.py();
        if (self.conf.resolve_indirect_jumps
            && !fields
                .get_item(intern!(py, "_indirect_jumps_to_resolve"))?
                .is_some_and(|v| v.cast_exact::<PyDict>().is_ok_and(|s| s.is_empty())))
            || !st.clean_pending(funcs)
        {
            return Ok(None);
        }
        let Some(completing) = st.silent_completions(
            py,
            funcs,
            &self.snapshot.bind(py).get().inner,
            if manager_checked { 8 } else { 0 },
        ) else {
            return Ok(None);
        };
        if !completing.is_empty()
            && (!ctx.propagations.as_ref().is_some_and(|c| c.is_empty())
                || !fields
                    .get_item(intern!(py, "_ijr_chain"))?
                    .is_some_and(|v| {
                        self.ijr
                            .as_ref()
                            .is_some_and(|ijr| v.is(ijr.chain.bind(py)))
                    }))
        {
            return Ok(None);
        }
        let Some(q) = self.queue_empty.as_ref() else {
            return Ok(None);
        };
        if !q.analyzer.borrow(py).quiet_seeds(
            seeds,
            *first_seed,
            st,
            &completing,
            funcs,
            |table, addr| {
                self.hooks.excludes(table, addr) || self.syscall_addrs.excludes(table, addr)
            },
        ) {
            return Ok(None);
        }
        self.finish_quiet(py, st, &completing);
        if first_seed.take().is_none() {
            seeds.clear();
        }
        self.forget_nonret_added();
        while let Some(job) = st.pending.pop(false) {
            if job.job_type != JobType::DatarefHints || !seg.is_occupied(job.addr) {
                return Ok(Some(job));
            }
        }
        if let Some(list) = hints
            && let Some(addr) = Self::pop_plain_hint(seg, list)?
        {
            let mut job = JobRec::new(addr, addr, JK_BORING);
            job.job_type = JobType::EhFrameHints;
            st.register_job(addr, &job);
            return Ok(Some(job));
        }
        Ok(None)
    }

    /// Prepare a run of sweep jobs while no graph or function store
    /// is borrowed. The first job went through force_scan_addr, including
    /// the memory reference pass and preparing the gap predictions.
    fn sweep_views<'py>(&self, ctx: &Ctx<'py>) -> Option<Bound<'py, PyDict>> {
        let py = ctx.cfg.py();
        let fields = ctx.queue_fields.as_ref()?;
        let seed = self.queue_empty.as_ref()?.seed?;
        if self.scan.borrow(py).queue.front()?.job_type != JobType::CompleteScanning
            || self.cfb_blocks.is_some()
            || !(seed.force_smart_scan || seed.force_complete_scan)
            || !ctx
                .model
                .getattr(intern!(py, "_node_addrs"))
                .ok()?
                .is_none()
            || !fields.get_item(intern!(py, "_base_state")).ok()??.is_none()
            || !fields
                .get_item(intern!(py, "_return_facts"))
                .ok()??
                .is_none()
            || !fields.get_item(intern!(py, "_ijr_chain")).ok()??.is(self
                .ijr
                .as_ref()?
                .chain
                .bind(py))
            || !ctx.propagations.as_ref()?.is_empty()
            || !ctx
                .updated_nonreturning
                .as_ref()?
                .is_exact_instance_of::<PySet>()
        {
            return None;
        }
        for (enabled, key) in [
            (seed.use_eh_frame, intern!(py, "_remaining_eh_frame_addrs")),
            (
                seed.use_function_prologues,
                intern!(py, "_remaining_function_prologue_addrs"),
            ),
        ] {
            if enabled {
                let value = fields.get_item(key).ok()??;
                if !value.is_none() && !value.cast_exact::<PyList>().ok()?.is_empty() {
                    return None;
                }
            }
        }
        let manager = fields.get_item(intern!(py, "_returning_manager")).ok()??;
        if !self.scan.borrow(py).sweep_manager(&manager) {
            return None;
        }
        manager
            .getattr(intern!(py, "_views"))
            .ok()?
            .cast_into_exact::<PyDict>()
            .ok()
    }

    /// Padding followed by a known function often runs as an isolated
    /// jump and completes immediately. Reuse this drain for the next
    /// gap only when there are no other pending jobs or Python effects.
    fn finish_gap(
        &mut self,
        ctx: &Ctx<'_>,
        views: &Bound<'_, PyDict>,
        first_seed: &mut Option<u64>,
        st: &mut ScanState,
        funcs: &mut RecoveryFunctions,
    ) -> PyResult<bool> {
        if !st.pending.is_empty()
            || !self.data_refs.is_empty()
            || !self.new_memory_data_addrs.bind(ctx.cfg.py()).is_empty()
            || !self.dirty_views.is_empty()
        {
            return Ok(false);
        }
        let py = ctx.cfg.py();
        let fields = ctx.queue_fields.as_ref().unwrap();
        let seeds = ctx.updated_nonreturning.as_ref().unwrap();
        let Some(fresh) = st.silent_completions(py, funcs, &self.snapshot.bind(py).get().inner, 1)
        else {
            return Ok(false);
        };
        let &[addr] = fresh.as_slice() else {
            return Ok(false);
        };
        let single = if let Some(seed) = *first_seed {
            seed == addr && seeds.is_empty()
        } else {
            seeds.len() == 1
                && seeds.iter().next().is_some_and(|s| {
                    s.cast_exact::<pyo3::types::PyInt>()
                        .is_ok_and(|n| n.extract::<u64>().ok() == Some(addr))
                })
        };
        if !single
            || views.contains(addr)?
            || (self.conf.resolve_indirect_jumps
                && !fields
                    .get_item(intern!(py, "_indirect_jumps_to_resolve"))?
                    .is_some_and(|v| v.cast_exact::<PyDict>().is_ok_and(|s| s.is_empty())))
            || !fields
                .get_item(intern!(py, "_new_memory_data_addrs"))?
                .is_some_and(|v| v.cast_exact::<PySet>().is_ok_and(|s| s.is_empty()))
        {
            return Ok(false);
        }
        let Some(value) = self
            .queue_empty
            .as_ref()
            .unwrap()
            .analyzer
            .borrow(py)
            .isolated_jump(py, addr, st, funcs, |d, a| {
                self.hooks.excludes(d, a) || self.syscall_addrs.excludes(d, a)
            })
        else {
            return Ok(false);
        };
        self.finish_quiet(py, st, &[addr]);
        self.new_node_addrs.clear();
        funcs.set_returning(addr, Some(value))?;
        if value {
            st.pending.add_returning_function(Some(addr));
        } else {
            st.pending.add_nonreturning_function(Some(addr));
        }
        if first_seed.take().is_none() {
            seeds.clear();
        }
        self.forget_nonret_added();
        Ok(true)
    }

    fn needs_policy(&self, ctx: &Ctx<'_>, addr: u64, owner: u64, unhooked: bool) -> PyResult<bool> {
        let windows = self.hooks.windows | self.symbols.windows | self.syscall_addrs.windows;
        if windows & crate::cfg::mirror::address_bit(addr) == 0 {
            return Ok(false);
        }
        let py = ctx.cfg.py();
        Ok((!unhooked && self.hooks.contains(py, addr)?)
            || (matches!(self.conf.syscall, SyscallCheck::Dict(_))
                && self.syscall_addrs.contains(py, addr)?)
            || (addr != owner && self.symbols.contains(py, addr)?))
    }

    pub(super) fn run_ready(
        &mut self,
        ctx: &Ctx<'_>,
        entries: &mut Vec<JobRec>,
        summary: &mut LiftSummary,
        queue_empty: bool,
    ) -> PyResult<ControlFlow<Option<Plan>, super::Step>> {
        let py = ctx.cfg.py();
        let scan = self.scan.clone_ref(py);
        let store = self.store.clone_ref(py);
        // Check the live manager outside the critical section. User code,
        // progress callbacks and resumable slices take the ordinary path.
        let inline = queue_empty
            && self.queue_empty.as_ref().is_some_and(|q| {
                q.completed_filter == 1
                    && q.analyzer
                        .borrow(py)
                        .same_scan(scan.bind(py), store.bind(py))
            });
        // A callback or lift can interrupt a hint's descendant, so the
        // front job need not itself be an exception-frame hint. At an
        // otherwise quiet handoff only the live list determines priority.
        let hints = if inline
            && self
                .queue_empty
                .as_ref()
                .and_then(|q| q.seed)
                .is_some_and(|s| s.use_eh_frame)
        {
            ctx.queue_fields
                .as_ref()
                .and_then(|fields| {
                    fields
                        .get_item(intern!(py, "_remaining_eh_frame_addrs"))
                        .ok()??
                        .cast_into_exact::<PyList>()
                        .ok()
                })
                .filter(|list| !list.is_empty())
        } else {
            None
        };
        let manager_checked = inline
            && (hints.is_some() || !scan.borrow(py).pending.is_empty())
            && ctx
                .queue_fields
                .as_ref()
                .and_then(|f| f.get_item(intern!(py, "_returning_manager")).ok()?)
                .is_some_and(|m| scan.borrow(py).sweep_manager(&m));
        let views = inline.then(|| self.sweep_views(ctx)).flatten();
        let mut deferred_sweep = None;
        let mut gaps = 0;
        let mut quiet = 0;
        let mut from_hint = 0;
        let mut st = scan.borrow_mut(py);
        let mut funcs = store.borrow_mut(py);
        let graph = self.graph.clone_ref(py);
        let snapshot = self.snapshot.clone_ref(py);
        let snap = &snapshot.bind(py).get().inner;
        let region_end = self.regions.covering_end(&snap.hot_code);
        let same_mapping = std::sync::Arc::ptr_eq(snap, &self.regions.snap);
        let maybe_padding = snap.padding_probe(self.conf.repeating_threshold);
        let begin = self.hot[Hot::Rust as usize];
        let mut created = 0u64;
        let mut revisits = 0u64;
        let mut cached_targets = 0u64;
        let mut resumed = 0;
        // Only a suffix with distinct source keys may fold insert/remove
        // pairs. Pending fake returns always register immediately.
        let mut drain = ReadyDrain::new(&st);
        let mut last_seed = None;
        // Inside a callback-free drain the common one-element update
        // can be consumed directly. Publish it before a second distinct
        // seed or any handoff, in the original insertion order.
        let mut first_seed = None;
        let stage_one = inline
            && ctx
                .updated_nonreturning
                .as_ref()
                .is_some_and(|s| s.is_exact_instance_of::<PySet>());
        let mut recent = None;
        let mut interrupted = None;
        let mut tail = None;
        let plan = graph.bind(py).get().with_scan_updates(py, |g| {
            g.start_edge_batches(ctx.index_pool);
            g.check_trace(&mut st.traced);
            let mut seg = ctx.seg_list.shared_mut()?;
            loop {
                if self.abort.get().0.load(Ordering::Relaxed) {
                    break;
                }
                if drain.front(&st).is_none() && drain.resume_confirmed(&mut st) {
                    self.count_hot(Hot::PendingReturning);
                    resumed += 1;
                } else if drain.front(&st).is_none() {
                    let next = loop {
                        let Some(job) = st.pending.pop(true) else {
                            break None;
                        };
                        if job.job_type != JobType::DatarefHints || !seg.is_occupied(job.addr) {
                            break Some(job);
                        }
                    };
                    if let Some(job) = next {
                        self.count_hot(Hot::PendingReturning);
                        drain.resume(job);
                    } else if inline
                        && let Some(job) = self.quiet_pending(
                            ctx,
                            &mut st,
                            &funcs,
                            &seg,
                            manager_checked,
                            &mut first_seed,
                            hints.as_ref(),
                        )?
                    {
                        // Cleaning can remove the most recently used bucket.
                        drain = ReadyDrain::new(&st);
                        if job.job_type == JobType::EhFrameHints {
                            from_hint += 1;
                        } else {
                            quiet += 1;
                        }
                        drain.resume(job);
                        recent = None;
                        last_seed = None;
                    } else if let Some(views) = &views
                        && self.finish_gap(ctx, views, &mut first_seed, &mut st, &mut funcs)?
                    {
                        let smart = self
                            .queue_empty
                            .as_ref()
                            .unwrap()
                            .seed
                            .unwrap()
                            .force_smart_scan;
                        let (next, requests) = self.advance_sweep(py, smart, &mut seg)?;
                        if let Some(addr) = next
                            && requests.is_empty()
                        {
                            let mut job = JobRec::new(addr, addr, JK_BORING);
                            job.job_type = JobType::CompleteScanning;
                            drain = ReadyDrain::new(&st);
                            drain.single(&mut st, job);
                            recent = None;
                            last_seed = None;
                            gaps += 1;
                        } else {
                            deferred_sweep = Some((next, requests));
                            break;
                        }
                    } else {
                        break;
                    }
                }
                let rec = drain.front(&st).unwrap();
                let addr = rec.addr;
                let owner = rec.func_addr;
                // No job here can remove a function or change its row.
                // A new entry is appended by add_unhooked_entry before
                // its first use. Never carry this slot across a handoff.
                let checked = drain.checked_owner();
                // Consecutive local transitions share the same function.
                // This hint only replaces the index lookup. Policy and
                // source checks still depend on the origin of the job.
                let row = if let Some(i) = checked {
                    i
                } else if let Some((key, i)) = recent
                    && key == owner
                {
                    i
                } else if let DeferredEdges::FakeRet { caller_row, .. } = rec.func_edges {
                    funcs
                        .caller_index(owner, caller_row)
                        .unwrap_or(funcs.funcs.len())
                } else {
                    funcs.head_index(owner).unwrap_or(funcs.funcs.len())
                };
                debug_assert_eq!(row, funcs.head_index(owner).unwrap_or(funcs.funcs.len()));
                let new_function = row == funcs.funcs.len();
                if !snap.hot_code.contains(&addr) {
                    // An ordinary external stub has already run its factory
                    // and has no exits to follow on a revisit. Keep the
                    // sequence of _scan_procedure: CFG edge, local, call.
                    if self.conf.extern_jobs
                        && !new_function
                        && owner == addr
                        && rec.jumpkind == JK_CALL
                        && !rec.syscall
                        && let DeferredEdges::Call {
                            owner: caller,
                            caller_row,
                            ..
                        } = rec.func_edges
                        && let Some(SrcNode {
                            node: NodeRef::Id(src, _),
                            ..
                        }) = rec.src()
                        && st.traced.contains(&addr)
                        && self.regions.region_end(addr).is_none()
                        && snap
                            .find_object_containing(addr, true)
                            .is_some_and(|i| snap.objects[i].kind == BackendKind::Pseudo)
                        && funcs.contains(caller)
                        && let Some(hook) = ctx.sim_procedures.get_item(addr)?
                        && ctx
                            .import_stub
                            .as_ref()
                            .is_some_and(|ty| hook.get_type().is(ty))
                        && hook
                            .getattr(intern!(py, "kwargs"))?
                            .cast_exact::<PyDict>()
                            .is_ok_and(|kw| kw.is_empty())
                        && let Some((node, _)) = g.scan_node_at(addr)?
                        && !node.ordinary
                        && let Some(edge) =
                            ctx.edge_refs
                                .deferred(py, graph.bind(py), rec, owner, |d, a| {
                                    if d.is(&ctx.sim_procedures) {
                                        self.hooks.contains(py, a)
                                    } else {
                                        d.contains(a)
                                    }
                                })?
                        && let Some(from) = edge.source(g)?
                    {
                        g.add_live_edge(
                            src,
                            node.id,
                            rec.jumpkind,
                            rec.src_ins_addr(),
                            rec.src_stmt_idx(),
                            false,
                        )?;
                        let f = &mut funcs.funcs[row];
                        f.step(py, Step::Local((NodeKind::Hook, addr, 0, false)))?;
                        if self.conf.tracks_x87 {
                            f.add_x87_node(node.x87);
                        }
                        funcs.link_direct_call(
                            py,
                            (caller, caller_row),
                            edge.source_spec(from),
                            (addr, row),
                            rec.src_stmt_idx(),
                            rec.src_ins_addr(),
                        )?;
                        if drain.finish(&mut st) {
                            self.count_hot(Hot::PendingReturning);
                        }
                        self.count_hot(Hot::Rust);
                        revisits += 1;
                        continue;
                    }
                    break;
                }
                if (new_function
                    && (addr != owner
                        || !matches!(
                            rec.func_edges,
                            DeferredEdges::Call { .. } | DeferredEdges::None
                        )))
                    || self.needs_policy(
                        ctx,
                        addr,
                        owner,
                        checked.is_some() && rec.jumpkind == JK_CALL,
                    )?
                {
                    break;
                }
                let Some(end) = region_end.or_else(|| self.regions.region_end(addr)) else {
                    break;
                };
                let incoming = if matches!(rec.func_edges, DeferredEdges::None)
                    && addr == owner
                    && rec.src().is_none()
                {
                    None
                } else if drain.registered == 0 || checked.is_some() {
                    let Some((edge, layout)) = ctx.edge_refs.fresh_edge(rec) else {
                        break;
                    };
                    edge.pin_source(g)?;
                    Some((edge, layout))
                } else {
                    let Some(edge) =
                        ctx.edge_refs
                            .deferred(py, graph.bind(py), rec, owner, |d, a| {
                                if d.is(&ctx.sim_procedures) {
                                    self.hooks.contains(py, a)
                                } else {
                                    d.contains(a)
                                }
                            })?
                    else {
                        break;
                    };
                    if let DeferredEdges::Transition { owner: from, .. }
                    | DeferredEdges::Call { owner: from, .. } = rec.func_edges
                        && from != owner
                        && !funcs.contains(from)
                    {
                        break;
                    }
                    let Some(from) = edge.source(g)? else { break };
                    Some((edge, from))
                };
                let mut bp = None;
                let mut predicted = false;
                let mut instructions = Instructions::Full;
                // Reading the target at emission already determined its
                // owner, ID and fields. Only trust it until a callback or
                // a queue handoff. We still touch its segment in LRU order.
                let node = if drain.registered == 0
                    && !new_function
                    && let Some(node) = rec.func_edges.traced_target()
                {
                    g.pin_scan_node(node.id)?;
                    cached_targets += 1;
                    node
                } else {
                    let entry = (addr == owner && !new_function)
                        .then(|| funcs.funcs[row].entry_local)
                        .filter(|&local| local != u32::MAX);
                    let (place, traced) = g.ready_entry(addr, entry, &st.traced)?;
                    match place {
                        ScanEntry::Occupied(node, func) => {
                            if new_function || !node.ordinary || func != Some(owner) || !traced {
                                break;
                            }
                            node
                        }
                        ScanEntry::Vacant(place) => {
                            // No frame callback, mode change, padding or prologue split.
                            if traced
                                || self.conf.repeating_threshold > 0
                                    && (!same_mapping || maybe_padding(addr))
                                    && self
                                        .regions
                                        .repeated_prefix(
                                            addr,
                                            end,
                                            self.conf.repeating_threshold,
                                            self.conf.nop_byte,
                                        )
                                        .is_some()
                            {
                                break;
                            }
                            let Some(candidate) = self.prefetch.as_ref().unwrap().candidate(addr)
                            else {
                                break;
                            };
                            // Only a boundary through the last decoded byte can
                            // shorten an indexed block. Keep the inclusive function
                            // end check for adjacent prologues.
                            let mut distance = candidate
                                .limit((snap.hot_code.end - addr).min(VEX_IRSB_MAX_SIZE as u64));
                            let next_func_addr = funcs.next_head(addr, distance);
                            if let Some(nfa) = next_func_addr {
                                if Self::py_set_contains(&ctx.used_prologue_addrs, nfa)? {
                                    break;
                                }
                                distance = nfa - addr;
                            }
                            let span = seg.code_span(addr, distance);
                            distance = span.limit;
                            let Some(layout) = candidate.take_into(
                                distance as i64,
                                summary,
                                Some(&mut self.scan_node.ins_sizes),
                                &mut self.consumed,
                            ) else {
                                break;
                            };
                            instructions = layout;
                            let frame = addr.wrapping_sub(owner) <= 0x20
                                && (new_function || !funcs.funcs[row].info_contains("bp_as_gpr"));
                            let (candidate, base) = if frame {
                                // The byte filter normally consumes no addresses.
                                // Stream only the prefix the decoder actually checks.
                                match instructions {
                                    Instructions::Full => self.frame_test(
                                        py,
                                        addr,
                                        summary.size,
                                        summary.instruction_addresses.iter().copied(),
                                    ),
                                    Instructions::Packed { .. } => self.frame_test(
                                        py,
                                        addr,
                                        summary.size,
                                        Instructions::addresses(addr, &self.scan_node.ins_sizes),
                                    ),
                                }
                            } else {
                                (false, None)
                            };
                            if (frame && base.is_none())
                                || summary.size == 0
                                || summary.jumpkind == IJK_NODECODE
                                || (instructions == Instructions::Full
                                    && summary.instruction_addresses.is_empty())
                                || new_function
                                    && !funcs.add_unhooked_entry(py, addr, &ctx.sim_procedures)?
                            {
                                instructions.materialize(summary, &self.scan_node.ins_sizes);
                                return Ok(Some(Plan::Lifted {
                                    cur: owner,
                                    summary: Box::new(std::mem::replace(
                                        summary,
                                        LiftSummary::scratch(),
                                    )),
                                    next_func_addr,
                                    next_func_adj: 0,
                                }));
                            }
                            created += u64::from(new_function);
                            if candidate {
                                self.count("bp_as_gpr:rust");
                            }
                            bp = base;
                            span.occupy(summary.size as u64);
                            let packed_base = match instructions {
                                Instructions::Packed { .. } => Some(addr),
                                Instructions::Full if !self.scan_node.ins_sizes.is_empty() => {
                                    summary.instruction_addresses.first().copied()
                                }
                                Instructions::Full => None,
                            };
                            self.scan_fields(summary, owner, false, packed_base)?;
                            let id = place.insert(summary.size as i64, &self.scan_node)?;
                            self.new_node_addrs.push(addr);
                            if let Some(blocks) = &mut self.cfb_blocks {
                                blocks.push((addr, summary.size));
                            }
                            let node = ScanNode {
                                id,
                                size: summary.size,
                                thumb: false,
                                ordinary: true,
                                x87: Some(summary.uses_x87_stack),
                            };
                            predicted = true;
                            node
                        }
                    }
                };
                // Source, owner, caller and target were checked under the
                // same borrow. No function needs to be created at commit.
                let returning = if let Some((edge, from)) = incoming {
                    edge.commit_into(
                        py,
                        g,
                        &mut funcs,
                        row,
                        node,
                        from,
                        self.conf.tracks_x87,
                        predicted,
                    )?
                } else {
                    debug_assert_eq!(funcs.head_index(owner), Some(row));
                    let rec = &mut funcs.funcs[row];
                    rec.step(
                        py,
                        Step::Local((NodeKind::Block, addr, node.size, node.thumb)),
                    )?;
                    if self.conf.tracks_x87 {
                        rec.add_x87_node(node.x87);
                    }
                    rec.returning
                };
                if addr == owner {
                    funcs.funcs[row].entry_local = crate::cfg::graph::split_id(node.id).1;
                }
                recent = Some((owner, row));
                if let Some(value) = bp {
                    funcs.funcs[row].set_bp_as_gpr(value);
                }
                if drain.finish(&mut st) {
                    self.count_hot(Hot::PendingReturning);
                }
                self.count_hot(Hot::Rust);
                if returning != Some(true)
                    && last_seed != Some(owner)
                    && let Some(set) = &ctx.updated_nonreturning
                {
                    if stage_one && first_seed.is_none() && set.is_empty() {
                        first_seed = Some(owner);
                    } else {
                        if let Some(first) = first_seed.take() {
                            set.add(first).inspect_err(|_| interrupted = Some(addr))?;
                        }
                        set.add(owner).inspect_err(|_| interrupted = Some(addr))?;
                    }
                    last_seed = Some(owner);
                }
                if predicted {
                    g.trace_insertion(&mut st.traced, node.id, addr);
                    self.count_hot(Hot::LiftRust);
                    if self.conf.collect_data_ref && !summary.data_refs.is_empty() {
                        seg = self.record_refs(ctx, summary, seg, None)?;
                    }
                    // Hook policy, uncommon exits and indirect resolvers
                    // need Python. Finish the block first, then release
                    // every store borrow before calling the usual handler.
                    let mut block = Block::new(addr, node.id, owner, summary);
                    if let Instructions::Packed { last } = instructions {
                        block.ins_count = self.scan_node.ins_sizes.len();
                        block.last_ins = Some(last);
                    }
                    if !self.try_emit_ready(ctx, &mut funcs, row, &mut st, g, &block, &mut drain)? {
                        instructions.materialize(summary, &self.scan_node.ins_sizes);
                        tail = Some((addr, node.id, owner));
                        break;
                    }
                    if !drain.defers_successors() {
                        drain.registered = st.queue.len();
                    }
                }
            }
            Ok(None)
        });
        // The pending set, completed order and the FIFO must be observable
        // on every exit, including a failed lift or a Python fallback.
        drain.restore(&mut st, interrupted);
        if let Some(addr) = first_seed {
            ctx.updated_nonreturning.as_ref().unwrap().add(addr)?;
        }
        let plan = plan?;
        self.count_batch("job:batch", self.hot[Hot::Rust as usize] - begin);
        self.count_batch("job:reused_target", cached_targets);
        self.count_batch("pending:deferred", resumed);
        self.count_batch("hook:revisit", revisits);
        self.count_batch("hook:batch", revisits);
        self.count_batch("job:entry", created);
        self.count_batch("pending:undecided", quiet);
        self.count_batch("pending:hints", from_hint);
        self.count_batch("pending:sweep", gaps);
        if let Some((next, requests)) = deferred_sweep {
            drop((st, funcs));
            self.apply_sweep_requests(ctx, requests)?;
            let step = if let Some(addr) = next {
                self.queue_seed_job(py, addr, JobType::CompleteScanning);
                super::Step::Queued
            } else {
                super::Step::Return(RUN_DEFERRED_IJR_STAGE)
            };
            return Ok(ControlFlow::Continue(step));
        }
        if let Some((addr, id, owner)) = tail {
            drop((st, funcs));
            self.create_successors(ctx, Block::new(addr, id, owner, summary), entries)?;
            scan.borrow_mut(py).push_successors(entries);
            self.count("job:dispatched");
            return Ok(ControlFlow::Continue(super::Step::Queued));
        }
        if self.abort.get().0.load(Ordering::Relaxed) && plan.is_none() {
            return Ok(ControlFlow::Continue(super::Step::Queued));
        }
        Ok(ControlFlow::Break(plan))
    }

    /// Check eligibility and emit from the same lookup. A false result
    /// leaves the job list and every successor side effect untouched.
    #[expect(clippy::too_many_arguments)]
    fn try_emit_ready(
        &self,
        ctx: &Ctx<'_>,
        store: &mut RecoveryFunctions,
        row: usize,
        st: &mut ScanState,
        g: &mut Store,
        b: &Block<'_>,
        drain: &mut ReadyDrain,
    ) -> PyResult<bool> {
        let transient = drain.defers_successors();
        let py = ctx.cfg.py();
        let cur = b.func;
        let s = b.summary;
        let snap = &self.snapshot.bind(py).get().inner;
        let code = &snap.hot_code;
        let target = match (s.jumpkind, s.next) {
            (IJK_BORING, NextExpr::Const(t)) => {
                // Check each target in the same order as the general path.
                // A block is scanned only once. Increasing, non-default
                // statement numbers keep transient job identities distinct.
                let thunks = !ctx.known_thunks.is_empty();
                if !code.contains(&t) || (thunks && ctx.known_thunks.contains(t)?) {
                    return Ok(false);
                }
                let mut last_stmt = None;
                for e in &s.exits {
                    if !code.contains(&e.dst)
                        || (thunks && ctx.known_thunks.contains(e.dst)?)
                        || e.jumpkind != IJK_BORING
                        || b.last_ins != Some(e.ins_addr)
                        || (transient
                            && (last_stmt >= Some(e.stmt_idx)
                                || i64::from(e.stmt_idx) == DEFAULT_STATEMENT))
                    {
                        return Ok(false);
                    }
                    last_stmt = Some(e.stmt_idx);
                }
                t
            }
            (IJK_CALL, next) if s.exits.is_empty() => {
                let target = match next {
                    NextExpr::Const(t) => t,
                    _ if self.conf.resolve_indirect_jumps => {
                        let Some(t) = Self::folded_target(s) else {
                            return Ok(false);
                        };
                        t
                    }
                    _ => return Ok(false),
                };
                let callee_row = store.head_index(target);
                let callee = callee_row.map(|i| &store.funcs[i]);
                let hook = if !self.hooks.contains(py, target)? {
                    None
                } else {
                    ctx.sim_procedures.get_item(target)?
                };
                let unhooked = hook.is_none();
                if let Some(hook) = hook {
                    // Direct and readonly-folded calls both accept hooked
                    // targets outside executable memory. Only an existing
                    // stock stub can bypass factory and dynamic-return policy.
                    if callee.is_none()
                        || !ctx
                            .import_stub
                            .as_ref()
                            .is_some_and(|ty| hook.get_type().is(ty))
                        || !hook
                            .getattr(intern!(py, "DYNAMIC_RET"))?
                            .is(pyo3::types::PyBool::new(py, false))
                    {
                        return Ok(false);
                    }
                } else if !code.contains(&target)
                    || (!matches!(next, NextExpr::Const(_))
                        && !addr_in_regions(&self.regions.exec_regions, target))
                {
                    return Ok(false);
                }
                if callee.is_some_and(|f| f.is_plt) || store.funcs[row].info_contains("gp") {
                    return Ok(false);
                }
                let returning = callee.and_then(|f| f.returning);
                let call = Succ {
                    stmt_idx: DEFAULT_STATEMENT,
                    ins_addr: b.last_ins,
                    target: Some(target),
                    jk: JK_CALL,
                };
                let job = Self::direct_job(b, &call, target, JK_CALL, None, row);
                if returning == Some(true) && ReadyDrain::can_pair(st, target, u64::MAX) {
                    drain.pair(st, job, callee_row.filter(|_| unhooked), row);
                    return Ok(true);
                }
                if returning != Some(false)
                    && !(returning == Some(true) && drain.defer_return(st, &job))
                {
                    drain.publish_returns(st);
                    Self::prepare_return(st, b, &job, returning);
                }
                drain.call(
                    st,
                    job,
                    unhooked.then_some(callee_row.unwrap_or(store.funcs.len())),
                    (returning != Some(false)).then_some(row),
                );
                return Ok(true);
            }
            // _create_jobs has no successors or other effects for a
            // direct trap. A conditional exit still needs normal handling.
            (jk, NextExpr::Const(_))
                if s.exits.is_empty() && jk_name(jk_from_vex(jk)) == "Ijk_SigTRAP" =>
            {
                return Ok(true);
            }
            (IJK_RET, NextExpr::Tmp(_)) if s.exits.is_empty() => {
                let spec = (NodeKind::Block, b.addr, b.size as u32, false);
                let f = &mut store.funcs[row];
                f.step(py, Step::Return(spec))?;
                if f.returning != Some(true) {
                    store.set_returning(cur, Some(true))?;
                }
                st.pending.add_returning_function(Some(cur));
                ctx.block_addrs_with_return.add(b.addr)?;
                return Ok(true);
            }
            _ => return Ok(false),
        };
        let start = st.queue.len();
        let exits = &b.summary.exits;
        let mut any_traced = false;
        for (t, stmt) in exits
            .iter()
            .map(|e| (e.dst, e.stmt_idx as i64))
            .chain(std::iter::once((target, DEFAULT_STATEMENT)))
        {
            let traced = st.traced.contains(&t);
            any_traced |= traced;
            let mut known = None;
            let owner = if traced {
                match g.scan_node_at(t) {
                    Ok(Some((node, Some(owner)))) if transient => {
                        known = Some(node);
                        Some(owner)
                    }
                    Ok(node) => node.and_then(|(_, f)| f),
                    Err(err) => {
                        st.queue.truncate(start);
                        return Err(err.into());
                    }
                }
            } else {
                None
            };
            let dst = owner.unwrap_or_else(|| {
                let entry = exits.is_empty()
                    && b.ins_count == 1
                    && b.addr == cur
                    && !Self::within_symbol(snap, cur, t);
                if entry
                    || (!traced
                        && exits.is_empty()
                        && t != b.addr + b.size
                        && self.conf.ibt_marker.as_ref().is_some_and(|m| {
                            snap.window(t, m.len()).as_deref() == Some(m.as_slice())
                        }))
                {
                    t
                } else {
                    cur
                }
            });
            let edge = DeferredEdges::transition(cur, dst != cur, false, known);
            let job = JobRec::from_block(t, dst, JK_BORING, b.src(), b.last_ins, stmt, edge);
            if exits.is_empty() && (st.queue.is_empty() || !transient || traced) {
                drain.single(st, job);
                return Ok(true);
            }
            st.queue.push_back(job);
        }
        if !transient {
            st.publish_suffix(start);
        } else if any_traced {
            // Unvisited destinations are indexed on handoff only if
            // they survive the drain. Revisits must keep exact FIFO
            // insert/remove ordering, including duplicate addresses.
            st.index_suffix(start);
        }
        Ok(true)
    }
}
