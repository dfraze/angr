//! The scan and the final function builder use distinct graphs. For a
//! private scan graph, retain its mutations until its first general read.
//! Small scalar queries are answered directly from the append-only edits.
//! A public graph, a logged graph, or an unusual mutation always goes
//! through the live FunctionGraph.
use super::*;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Step {
    Local(NodeSpec),
    Return(NodeSpec),
    Transition {
        from: NodeSpec,
        to: NodeSpec,
        ins: Option<u64>,
        stmt: Option<i64>,
        exception: bool,
    },
    Call {
        from: NodeSpec,
        target: u64,
        ins: Option<u64>,
        stmt: Option<i64>,
    },
    // The target of an outside transition is registered but isn't
    // claimed as a local. A late confirmation adds the return edge
    // without registering either endpoint as local.
    Outside {
        from: NodeSpec,
        to: NodeSpec,
        ins: Option<u64>,
        stmt: Option<i64>,
        exception: bool,
    },
    Confirm {
        callee: u64,
        to: NodeSpec,
        outside: bool,
    },
    Fake {
        from: NodeSpec,
        to: NodeSpec,
        confirmed_by: Option<u64>,
    },
}

/// An ordinary local conditional can record its two ordered transitions
/// together. The second has the default statement and one destination is
/// necessarily the byte following the source. Store the other offset in
/// `to`, the first size in `dst_size`, and the second size here.
#[derive(Clone, Copy)]
enum BranchTail {
    Single { exception: bool, outside: bool },
    Fallthrough(u8),
    Taken(u8),
}

// A recipe lives until the end of the scan. Avoid two complete NodeSpecs
// and two wide Options per edge. Restrict the compact form to the ordinary
// block shapes emitted by the scanner. Every other edit is stored verbatim.
// Use offsets relative to the function, modulo 64 bits. Signed offsets
// cover backward branches and other callees within 2 GiB. Preserve all
// other addresses, hooks and unusual sizes in an uncompressed record.
enum Saved {
    Local(i32, u8),
    Return(i32, u8),
    Branch {
        from: i32,
        to: i32,
        size: u8,
        dst_size: u8,
        ins: u8,
        stmt: i16,
        tail: BranchTail,
    },
    Call {
        from: i32,
        target: i32,
        size: u8,
        ins: u8,
        stmt: i16,
        // A matching next edit has the same source and an implied
        // fallthrough address. Only size and confirmation are new.
        fallthrough: Option<(u8, bool)>,
    },
    Fallthrough {
        from: i32,
        size: u8,
        dst_size: u8,
        callee: i32,
        confirmed: bool,
    },
    Confirm {
        callee: i32,
        to: i32,
        size: u8,
        outside: bool,
    },
    Other(Box<Step>),
}

impl Saved {
    #[inline(always)]
    fn compact(edit: Step, base: u64) -> Option<Self> {
        let offset = |a: u64| i32::try_from(a.wrapping_sub(base) as i64).ok();
        let block = |(kind, addr, size, thumb): NodeSpec| {
            (kind == NodeKind::Block && !thumb).then_some((addr, u8::try_from(size).ok()?))
        };
        Some(match edit {
            Step::Confirm {
                callee,
                to,
                outside,
            } => {
                let (a, size) = block(to)?;
                Self::Confirm {
                    callee: offset(callee)?,
                    to: offset(a)?,
                    size,
                    outside,
                }
            }
            Step::Local(n) => {
                let (a, size) = block(n)?;
                Self::Local(offset(a)?, size)
            }
            Step::Return(n) => {
                let (a, size) = block(n)?;
                Self::Return(offset(a)?, size)
            }
            Step::Transition {
                from,
                to,
                ins,
                stmt,
                exception,
            }
            | Step::Outside {
                from,
                to,
                ins,
                stmt,
                exception,
            } => {
                let (from, size) = block(from)?;
                let (to, dst_size) = block(to)?;
                Self::Branch {
                    from: offset(from)?,
                    to: offset(to)?,
                    size,
                    dst_size,
                    ins: u8::try_from(ins?.wrapping_sub(from)).ok()?,
                    stmt: i16::try_from(stmt?).ok()?,
                    tail: BranchTail::Single {
                        exception,
                        outside: matches!(edit, Step::Outside { .. }),
                    },
                }
            }
            Step::Call {
                from,
                target,
                ins,
                stmt,
            } => {
                let (from, size) = block(from)?;
                Self::Call {
                    from: offset(from)?,
                    target: offset(target)?,
                    fallthrough: None,
                    size,
                    ins: u8::try_from(ins?.wrapping_sub(from)).ok()?,
                    stmt: i16::try_from(stmt?).ok()?,
                }
            }
            Step::Fake {
                from,
                to,
                confirmed_by,
            } => {
                let (from, size) = block(from)?;
                let (to, dst_size) = block(to)?;
                if from.wrapping_add(size as u64) != to {
                    return None;
                }
                Self::Fallthrough {
                    from: offset(from)?,
                    size,
                    dst_size,
                    callee: match confirmed_by {
                        Some(addr) => offset(addr)?,
                        None => 0,
                    },
                    confirmed: confirmed_by.is_some(),
                }
            }
        })
    }

    fn restore(&self, base: u64) -> Step {
        let addr = |offset: i32| base.wrapping_add_signed(i64::from(offset));
        let block = |a, size: u8| (NodeKind::Block, a, u32::from(size), false);
        match *self {
            Self::Local(a, size) => Step::Local(block(addr(a), size)),
            Self::Return(a, size) => Step::Return(block(addr(a), size)),
            Self::Branch {
                from,
                to,
                size,
                dst_size,
                ins,
                stmt,
                tail,
            } => {
                let (exception, outside) = match tail {
                    BranchTail::Single { exception, outside } => (exception, outside),
                    _ => (false, false),
                };
                let dst = if matches!(tail, BranchTail::Taken(_)) {
                    addr(from).wrapping_add(u64::from(size))
                } else {
                    addr(to)
                };
                let ins = Some(addr(from).wrapping_add(u64::from(ins)));
                let stmt = Some(i64::from(stmt));
                let (from, to) = (block(addr(from), size), block(dst, dst_size));
                if outside {
                    Step::Outside {
                        from,
                        to,
                        ins,
                        stmt,
                        exception,
                    }
                } else {
                    Step::Transition {
                        from,
                        to,
                        ins,
                        stmt,
                        exception,
                    }
                }
            }
            Self::Call {
                from,
                target,
                size,
                ins,
                stmt,
                ..
            } => Step::Call {
                from: block(addr(from), size),
                target: addr(target),
                ins: Some(addr(from).wrapping_add(u64::from(ins))),
                stmt: Some(i64::from(stmt)),
            },
            Self::Fallthrough {
                from,
                size,
                dst_size,
                callee,
                confirmed,
            } => Step::Fake {
                from: block(addr(from), size),
                to: block(addr(from).wrapping_add(u64::from(size)), dst_size),
                confirmed_by: confirmed.then_some(addr(callee)),
            },
            Self::Confirm {
                callee,
                to,
                size,
                outside,
            } => Step::Confirm {
                callee: addr(callee),
                to: block(addr(to), size),
                outside,
            },
            Self::Other(ref op) => **op,
        }
    }
}

impl Saved {
    fn attach_default(&mut self, base: u64, src: NodeSpec, dst: NodeSpec, ip: u64) -> bool {
        let Self::Branch {
            from,
            to,
            size,
            ins,
            tail,
            ..
        } = self
        else {
            return false;
        };
        let addr = base.wrapping_add_signed(i64::from(*from));
        if !matches!(
            tail,
            BranchTail::Single {
                outside: false,
                exception: false
            }
        ) || src != (NodeKind::Block, addr, u32::from(*size), false)
            || ip != addr.wrapping_add(u64::from(*ins))
        {
            return false;
        }
        let (NodeKind::Block, target, len, false) = dst else {
            return false;
        };
        let Ok(len) = u8::try_from(len) else {
            return false;
        };
        let next = addr.wrapping_add(u64::from(*size));
        if target == next {
            *tail = BranchTail::Fallthrough(len);
        } else if base.wrapping_add_signed(i64::from(*to)) == next
            && let Ok(offset) = i32::try_from(target.wrapping_sub(base) as i64)
        {
            *to = offset;
            *tail = BranchTail::Taken(len);
        } else {
            return false;
        }
        true
    }

    fn attach_return(
        &mut self,
        base: u64,
        from: NodeSpec,
        to: NodeSpec,
        callee: Option<u64>,
    ) -> bool {
        let Self::Call {
            from: offset,
            target,
            size,
            fallthrough,
            ..
        } = self
        else {
            return false;
        };
        let (NodeKind::Block, dst, len, false) = to else {
            return false;
        };
        let Ok(len) = u8::try_from(len) else {
            return false;
        };
        let src = base.wrapping_add_signed(i64::from(*offset));
        if fallthrough.is_some()
            || from != (NodeKind::Block, src, u32::from(*size), false)
            || dst != src.wrapping_add(u64::from(*size))
            || callee.is_some_and(|a| a != base.wrapping_add_signed(i64::from(*target)))
        {
            return false;
        }
        *fallthrough = Some((len, callee.is_some()));
        true
    }

    // Replay both operations, preserving edge order and mutation counts.
    fn steps(&self, base: u64) -> impl DoubleEndedIterator<Item = Step> {
        let first = self.restore(base);
        let next = match (self, first) {
            (Self::Branch { to, tail, .. }, Step::Transition { from, ins, .. }) => {
                let target = match *tail {
                    BranchTail::Single { .. } => None,
                    BranchTail::Fallthrough(n) => Some((from.1.wrapping_add(u64::from(from.2)), n)),
                    BranchTail::Taken(n) => Some((base.wrapping_add_signed(i64::from(*to)), n)),
                };
                target.map(|(addr, size)| Step::Transition {
                    from,
                    to: (NodeKind::Block, addr, u32::from(size), false),
                    ins,
                    stmt: Some(-2),
                    exception: false,
                })
            }
            (
                Self::Call {
                    fallthrough: Some((len, confirmed)),
                    ..
                },
                Step::Call { from, target, .. },
            ) => Some(Step::Fake {
                from,
                to: (
                    NodeKind::Block,
                    from.1.wrapping_add(u64::from(from.2)),
                    u32::from(*len),
                    false,
                ),
                confirmed_by: confirmed.then_some(target),
            }),
            _ => None,
        };
        std::iter::once(first).chain(next)
    }

    #[inline(always)]
    fn pack(step: Step, base: u64) -> Self {
        Self::compact(step, base).unwrap_or_else(|| Self::Other(Box::new(step)))
    }
}

impl Step {
    fn apply<G: std::ops::DerefMut<Target = FunctionGraph>, R: MutationLog>(
        self,
        mut ops: FuncOps<G, R>,
    ) {
        match self {
            Self::Local(target) => {
                ops.register(true, target);
            }
            Self::Return(target) => ops.add_return_site(target),
            Self::Outside {
                from,
                to,
                ins,
                stmt,
                exception,
            } => {
                ops.transit_to(from, Some(to), true, ins, stmt, exception);
            }
            Self::Confirm {
                callee,
                to,
                outside,
            } => {
                ops.return_from_call((NodeKind::Func, callee, 0, false), to, outside);
            }
            Self::Transition {
                from,
                to,
                ins,
                stmt,
                exception,
            } => {
                ops.transit_to(from, Some(to), false, ins, stmt, exception);
                if ops.g.has_aliases() {
                    ops.register(true, to);
                }
            }
            Self::Call {
                from,
                target,
                stmt,
                ins,
            } => {
                ops.g.add_call_site(from.1, Some(target), None);
                ops.call_to(
                    from,
                    (NodeKind::Func, target, 0, false),
                    None,
                    stmt,
                    ins,
                    false,
                    false,
                );
            }
            Self::Fake {
                from,
                to,
                confirmed_by,
            } => {
                ops.fakeret_to(from, to, confirmed_by.map(|_| true), false);
                if let Some(callee) = confirmed_by {
                    ops.return_from_call((NodeKind::Func, callee, 0, false), to, false);
                }
                if confirmed_by.is_none() || ops.g.has_aliases() {
                    ops.register(true, to);
                }
            }
        }
    }
}
#[derive(Default)]
struct Counter(u64);
impl MutationLog for Counter {
    fn log(&mut self, _op: u8, _a: u32, _b: u32) {
        self.0 += 1
    }
}

// Only short-function queries need an ordered set of locals. Reconstruct
// it on the stack, stopping at the fifth distinct address. Most edits
// never participate in one of these queries.
#[derive(Default)]
pub(crate) struct LocalPrefix {
    addrs: [u64; 4],
    count: usize,
    head: Option<u32>,
}
impl LocalPrefix {
    fn register(&mut self, base: u64, node: NodeSpec) {
        if self.count > self.addrs.len() {
            return;
        }
        if node.1 == base && self.head.unwrap_or(0) == 0 {
            self.head = Some(node.2);
        }
        if self.count == 0 {
            // Fill unused lanes with a real address for a fixed-width search.
            self.addrs.fill(node.1);
            self.count = 1;
        } else if !self.addrs.contains(&node.1) {
            if let Some(slot) = self.addrs.get_mut(self.count) {
                *slot = node.1;
            }
            self.count += 1;
        }
    }
    pub(crate) fn complete(&self) -> Option<&[u64]> {
        self.addrs.get(..self.count)
    }
    pub(crate) fn count(&self) -> usize {
        self.count
    }
}

pub(crate) struct Recipe {
    addr: u64,
    // A scanner-created function normally starts with Local(entry).
    // That first local remains indexed even if later snippets alias it.
    // Re-registering the identical key has no effect on the generation.
    entry: Option<(NodeKind, u32, bool)>,
    entry_return: bool,
    // A thunk's one outside transfer also fits inline.
    history: smallvec::SmallVec<[Saved; 1]>,
    returns: bool,
    jumpouts: bool,
    has_calls: bool,
    // The replay generation only exists with its materialized graph.
    built: OnceLock<Box<(FunctionGraph, u64)>>,
}
impl Recipe {
    pub(super) fn new(addr: u64) -> Self {
        Self {
            addr,
            entry: None,
            entry_return: false,
            history: smallvec::SmallVec::new(),
            returns: false,
            jumpouts: false,
            has_calls: false,
            built: OnceLock::new(),
        }
    }
    fn locals(&self) -> LocalPrefix {
        let mut prefix = LocalPrefix::default();
        if let Some(entry) = self.entry_spec() {
            prefix.register(self.addr, entry);
        }
        for op in &self.history {
            for step in op.steps(self.addr) {
                match step {
                    Step::Confirm { .. } => (),
                    Step::Local(n)
                    | Step::Return(n)
                    | Step::Call { from: n, .. }
                    | Step::Outside { from: n, .. } => prefix.register(self.addr, n),
                    Step::Fake { from, to, .. } | Step::Transition { from, to, .. } => {
                        prefix.register(self.addr, from);
                        prefix.register(self.addr, to);
                    }
                }
                if prefix.count > 4 {
                    return prefix;
                }
            }
        }
        prefix
    }
    fn entry_spec(&self) -> Option<NodeSpec> {
        self.entry
            .map(|(kind, size, thumb)| (kind, self.addr, size, thumb))
    }
    #[inline(always)]
    fn push(&mut self, step: Step) {
        match step {
            Step::Local(n) if self.entry_spec() == Some(n) => return,
            Step::Local(n)
                if self.history.is_empty() && self.entry.is_none() && n.1 == self.addr =>
            {
                self.entry = Some((n.0, n.2, n.3));
                return;
            }
            // A return at the head introduces exactly the same local.
            // Keep both facts inline until any subsequent ordered edits.
            Step::Return(n) if self.history.is_empty() && self.entry_spec() == Some(n) => {
                self.returns = true;
                self.entry_return = true;
                return;
            }
            Step::Return(_) => self.returns = true,
            Step::Call { .. } => self.has_calls = true,
            Step::Outside { to, .. } => {
                debug_assert_ne!(to.1, self.addr);
                self.jumpouts = true;
            }
            _ => (),
        }
        let edits = &mut self.history;
        if let Step::Transition {
            from,
            to,
            ins: Some(ip),
            stmt: Some(-2),
            exception: false,
        } = step
            && let Some(last) = edits.last_mut()
            && last.attach_default(self.addr, from, to, ip)
        {
            return;
        }
        if let Step::Fake {
            from,
            to,
            confirmed_by,
        } = step
            && let Some(last) = edits.last_mut()
            && last.attach_return(self.addr, from, to, confirmed_by)
        {
            return;
        }
        edits.push(Saved::pack(step, self.addr));
    }
    pub(super) fn read(&self) -> &(FunctionGraph, u64) {
        self.built.get_or_init(|| {
            let mut replay = Box::new((FunctionGraph::new(self.addr), 0));
            let graph = &mut replay.0;
            let mut counter = Counter::default();
            if let Some(spec) = self.entry_spec() {
                let first = if self.entry_return {
                    Step::Return(spec)
                } else {
                    Step::Local(spec)
                };
                first.apply(FuncOps {
                    g: &mut *graph,
                    rec: &mut counter,
                });
            }
            if self.history.len() > 16 {
                graph.reserve_blocks(self.history.len() / 2);
            }
            for step in self.history.iter().flat_map(|op| op.steps(self.addr)) {
                step.apply(FuncOps {
                    g: &mut *graph,
                    rec: &mut counter,
                });
            }
            replay.1 = counter.0;
            replay
        })
    }
    pub(super) fn write(&mut self) -> &mut FunctionGraph {
        self.read();
        self.history = smallvec::SmallVec::new();
        &mut self.built.get_mut().unwrap().0
    }
}

impl ScanGraph {
    fn prefix(&self) -> Option<&Recipe> {
        match self {
            Self::Private(r) if r.built.get().is_none() => Some(r),
            _ => None,
        }
    }
    pub(crate) fn short_summary(&self) -> Option<(usize, Option<u32>)> {
        self.short_locals()
            .map(|prefix| (prefix.count, prefix.head))
    }
    /// The prefix is complete until we have seen a fifth local. Once
    /// the graph has been published, all queries use the live graph.
    pub(crate) fn short_locals(&self) -> Option<LocalPrefix> {
        self.prefix().map(Recipe::locals)
    }

    pub(crate) fn is_local(&self, py: Python<'_>, addr: u64) -> bool {
        self.short_locals()
            .as_ref()
            .and_then(|p| p.complete())
            .map_or_else(
                || self.borrow(py).is_local(addr),
                |locals| locals.contains(&addr),
            )
    }

    pub(crate) fn has_return(&self, py: Python<'_>) -> bool {
        self.prefix()
            .map_or_else(|| self.borrow(py).has_sites(SiteKind::Ret), |r| r.returns)
    }
    /// A confirmation alone doesn't register either endpoint as a local.
    pub(crate) fn empty_without_jumpouts(&self) -> Option<bool> {
        let r = self.prefix()?;
        // Calls without a fake return can still have an unresolved callee.
        if r.jumpouts || r.has_calls {
            return None;
        }
        Some(
            r.entry.is_none()
                && r.history.iter().all(|op| {
                    matches!(op, Saved::Confirm { .. })
                        || matches!(op, Saved::Other(step) if matches!(**step, Step::Confirm {..}))
                }),
        )
    }
    /// With exactly one recorded edge, a direct jump to a block
    /// has one known successor and no competing return-out sites.
    /// Hook targets still need the unresolved-target check.
    pub(crate) fn single_jump(&self) -> Option<u64> {
        let r = self.prefix()?;
        let [edge] = r.history.as_slice() else {
            return None;
        };
        match edge.restore(r.addr) {
            Step::Outside {
                from,
                to: (NodeKind::Block, addr, ..),
                ..
            } if r.entry_spec().is_none_or(|entry| entry == from) => Some(addr),
            _ => None,
        }
    }
    /// With a single outside transition from a plain entry we know
    /// both jumps_to_next_function and merge_jumpout without replay.
    /// Do not infer a size for an alias, exception or hook.
    pub(crate) fn simple_merge(&self, next: u64) -> Option<(u64, u32, bool)> {
        let r = self.prefix()?;
        let [edit] = r.history.as_slice() else {
            return None;
        };
        let Step::Outside {
            from: from @ (NodeKind::Block, addr, size, false),
            to: (NodeKind::Block, dst, _, false),
            stmt,
            exception: false,
            ..
        } = edit.restore(r.addr)
        else {
            return None;
        };
        (addr == r.addr
            && dst != addr
            && dst == next
            && size != 0
            && r.entry_spec().is_none_or(|entry| entry == from))
        .then_some((addr, size, stmt == Some(-2)))
    }

    /// Merging into a neighbor requires one jumpout site with an
    /// outside transition to that neighbor. Reject impossible pairs
    /// before constructing either graph.
    pub(crate) fn may_jump_to_next(&self, next: u64) -> bool {
        let Some(r) = self.prefix() else { return true };
        if !r.jumpouts {
            return false;
        }
        let mut site = None;
        let mut candidate = false;
        for edit in r.history.as_slice() {
            if !matches!(
                edit,
                Saved::Branch {
                    tail: BranchTail::Single { outside: true, .. },
                    ..
                } | Saved::Other(_)
            ) {
                continue;
            }
            if let Step::Outside { from, to, .. } = edit.restore(r.addr) {
                if site.replace(from).is_some_and(|previous| previous != from) {
                    return false;
                }
                candidate |= to.1 == next;
            }
        }
        candidate
    }
    pub(super) fn initial_generation(&self) -> u64 {
        match self {
            Self::Private(r) => r.read().1,
            _ => 0,
        }
    }
}
impl FuncRecord {
    #[inline(always)]
    pub(crate) fn step(&mut self, py: Python<'_>, step: Step) -> PyResult<()> {
        self.step_with(py, || step)
    }

    /// Choose the consumer before constructing the full edit. This lets
    /// the scanner pass the fields to the compact representation without
    /// copying two node specs and two optional values to the stack for
    /// the uncommon live-graph call.
    #[inline(always)]
    pub(crate) fn step_with(
        &mut self,
        py: Python<'_>,
        make: impl FnOnce() -> Step,
    ) -> PyResult<()> {
        if let ScanGraph::Private(r) = &mut self.graph
            && r.built.get().is_none()
        {
            r.push(make());
        } else {
            return self.apply_live(py, make());
        }
        Ok(())
    }

    // Keep graph materialization and Python logging out of the scan
    // loop, which almost always still owns a private graph.
    #[cold]
    fn apply_live(&mut self, py: Python<'_>, step: Step) -> PyResult<()> {
        step.apply(self.ops(py)?);
        Ok(())
    }
    pub(crate) fn publish(&mut self, py: Python<'_>, addr: u64) -> PyResult<Py<FunctionGraph>> {
        let generation = self.graph.initial_generation();
        let g = self.graph.publish(py, addr)?;
        if generation != 0 {
            self.view_mut().generation += generation;
        }
        Ok(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(addr: u64) -> NodeSpec {
        (NodeKind::Block, addr, 4, false)
    }

    #[test]
    fn short_local_prefix_pads_with_the_first_observed_address() {
        let mut r = Recipe::new(0);
        let mut expected = Vec::new();
        for addr in [u64::MAX, u64::MAX, 0, 1, u64::MAX, 2, 2, 0, 3, 0] {
            r.push(Step::Local(block(addr)));
            let locals = r.locals();
            if !expected.contains(&addr) {
                expected.push(addr);
            }
            assert_eq!(locals.count, expected.len().min(5));
            if expected.len() <= 4 {
                assert_eq!(locals.complete().unwrap(), expected);
                assert!(
                    locals.addrs[expected.len()..]
                        .iter()
                        .all(|&addr| addr == expected[0])
                );
            } else {
                assert!(locals.complete().is_none());
            }
            assert_eq!(locals.head, expected.contains(&0).then_some(4));
        }
    }

    #[test]
    fn saturation_discards_the_prefix_but_replays_every_edit() {
        let mut r = Recipe::new(11);
        let mut truth = FunctionGraph::new(11);
        let mut counter = Counter::default();
        for addr in [11, 12, 13, 14, 15, 16, 17, 11] {
            let op = Step::Local(block(addr));
            op.apply(FuncOps {
                g: &mut truth,
                rec: &mut counter,
            });
            r.push(op);
        }
        let graph = ScanGraph::Private(r);
        assert_eq!(graph.short_summary(), Some((5, Some(4))));
        assert!(graph.short_locals().unwrap().complete().is_none());
        let ScanGraph::Private(r) = graph else {
            unreachable!()
        };
        assert_eq!(r.read().1, counter.0);
        assert_eq!(r.read().0.encode().unwrap(), truth.encode().unwrap());
    }

    #[test]
    fn recorded_edges_preserve_full_addresses_and_statement_indices() {
        assert!(size_of::<Saved>() <= 16);
        let from = block(u64::MAX - 3);
        for stmt in [
            None,
            Some(i64::MIN),
            Some(-2),
            Some(i16::MAX.into()),
            Some(i64::MAX),
        ] {
            for ins in [None, Some(0), Some(u64::MAX), Some(0x4000)] {
                for edit in [
                    Step::Call {
                        from,
                        target: 2,
                        ins,
                        stmt,
                    },
                    Step::Outside {
                        from,
                        to: block(40),
                        ins,
                        stmt,
                        exception: false,
                    },
                    Step::Transition {
                        from,
                        to: block(40),
                        ins,
                        stmt,
                        exception: true,
                    },
                    Step::Fake {
                        from,
                        to: block(0),
                        confirmed_by: ins,
                    },
                    Step::Fake {
                        from,
                        to: block(42),
                        confirmed_by: ins,
                    },
                    Step::Transition {
                        from,
                        to: (NodeKind::Hook, 3, 256, false),
                        ins,
                        stmt,
                        exception: false,
                    },
                ] {
                    for base in [0, u64::MAX - 8, 0x140001000, 1 << 63] {
                        assert_eq!(Saved::pack(edit, base).restore(base), edit);
                    }
                }
            }
        }
    }

    #[test]
    fn repeated_entries_match_eager_registration_with_aliases() {
        let head = block(100);
        let alias = (NodeKind::Hook, 100, 8, false);
        let mut recipe = Recipe::new(100);
        let mut graph = FunctionGraph::new(100);
        let mut counter = Counter::default();
        for (i, step) in [
            Step::Local(head),
            Step::Local(head),
            Step::Return(head),
            Step::Local(alias),
            Step::Local(head),
            Step::Local(alias),
            Step::Transition {
                from: head,
                to: block(104),
                ins: None,
                stmt: None,
                exception: false,
            },
            Step::Local(head),
            Step::Local(head),
        ]
        .into_iter()
        .enumerate()
        {
            recipe.push(step);
            step.apply(FuncOps {
                g: &mut graph,
                rec: &mut counter,
            });
            if i == 2 {
                assert!(recipe.history.is_empty());
            }
        }
        assert_eq!(recipe.history.len(), 3);
        let (replayed, generation) = recipe.read();
        assert_eq!(*generation, counter.0);
        assert_eq!(replayed.encode().unwrap(), graph.encode().unwrap());
    }

    #[test]
    fn jump_history_expands_in_registration_order() {
        for first in [100, 104, u64::MAX] {
            let src = block(first);
            let mut r = Recipe::new(100);
            let mut truth = FunctionGraph::new(100);
            let mut counter = Counter::default();
            for (i, op) in [
                Step::Local(src),
                Step::Outside {
                    from: src,
                    to: block(300),
                    ins: Some(first.wrapping_add(3)),
                    stmt: Some(-2),
                    exception: false,
                },
                Step::Local(src),
                Step::Transition {
                    from: src,
                    to: block(109),
                    ins: Some(first.wrapping_add(3)),
                    stmt: Some(17),
                    exception: true,
                },
                Step::Return(block(109)),
            ]
            .into_iter()
            .enumerate()
            {
                r.push(op);
                op.apply(FuncOps {
                    g: &mut truth,
                    rec: &mut counter,
                });
                if i == 1 {
                    assert_eq!(!r.history.spilled(), first == 100);
                    assert_eq!(r.locals().complete().unwrap(), &[first]);
                }
            }
            assert_eq!(r.locals().complete().unwrap(), &[first, 109]);
            assert_eq!(r.read().1, counter.0);
            assert_eq!(r.read().0.encode().unwrap(), truth.encode().unwrap());
        }
    }

    #[test]
    fn only_a_single_plain_jump_has_a_direct_target() {
        let from = block(100);
        for to in [block(300), (NodeKind::Hook, 300, 0, false)] {
            let mut r = Recipe::new(100);
            r.push(Step::Local(from));
            r.push(Step::Outside {
                from,
                to,
                ins: Some(103),
                stmt: Some(0),
                exception: false,
            });
            let graph = ScanGraph::Private(r);
            assert_eq!(
                graph.single_jump(),
                (to.0 == NodeKind::Block).then_some(300)
            );
            let ScanGraph::Private(mut r) = graph else {
                unreachable!()
            };
            r.push(Step::Outside {
                from,
                to: block(400),
                ins: None,
                stmt: None,
                exception: false,
            });
            assert!(ScanGraph::Private(r).single_jump().is_none());
        }
    }

    #[test]
    fn simple_merge_matches_eager_and_defers_aliases_and_exceptions() {
        for stmt in [None, Some(-2), Some(0)] {
            for (src, exception, accepted) in [
                (block(100), false, true),
                (block(100), true, false),
                ((NodeKind::Block, 100, 2, false), false, false),
                ((NodeKind::Block, 100, 4, true), false, false),
                (block(104), false, false),
            ] {
                let mut recipe = Recipe::new(100);
                recipe.push(Step::Local(block(100)));
                recipe.push(Step::Outside {
                    from: src,
                    to: block(300),
                    ins: Some(103),
                    stmt,
                    exception,
                });
                let scan = ScanGraph::Private(recipe);
                assert!(scan.simple_merge(200).is_none());
                let result = scan.simple_merge(300);
                assert_eq!(result.is_some(), accepted);
                let ScanGraph::Private(r) = scan else {
                    unreachable!()
                };
                assert!(r.built.get().is_none());
                if accepted {
                    assert!(r.read().0.jumps_to_next_function(300));
                    assert_eq!(result, r.read().0.merge_jumpout(300));
                }
            }
        }
    }

    #[test]
    fn adjacent_candidates_require_a_single_jumpout_site() {
        let outside = |a, b| Step::Outside {
            from: block(a),
            to: block(b),
            ins: Some(a),
            stmt: Some(-2),
            exception: false,
        };
        for n in 1..=5 {
            let mut recipe = Recipe::new(100);
            recipe.push(Step::Transition {
                from: block(100),
                to: block(104),
                ins: Some(100),
                stmt: Some(3),
                exception: false,
            });
            for i in 0..n {
                recipe.push(outside(100 + 4 * i, 200 + i));
                recipe.push(outside(100 + 4 * i, 300 + i));
            }
            let scan = ScanGraph::Private(recipe);
            assert_eq!(scan.may_jump_to_next(200), n == 1);
            assert!(!scan.may_jump_to_next(104));
            // Repeated outside edges from the same site remain eligible,
            // even if a local transition was the original successor.
            assert_eq!(scan.may_jump_to_next(300), n == 1);
            assert!(!scan.may_jump_to_next(999));
        }
    }

    #[test]
    fn conditional_destinations_share_an_edit_in_either_order() {
        for base in [0x100u64, u64::MAX - 3] {
            let target = base.wrapping_sub(32);
            let next = base.wrapping_add(4);
            for (a, b) in [
                (target, next),
                (next, target),
                (next, next),
                (target, target),
            ] {
                for (stmt, exception) in [(Some(-2), false), (Some(-2), true), (None, false)] {
                    let mut r = Recipe::new(base);
                    let mut g = FunctionGraph::new(base);
                    let mut log = Counter::default();
                    let edit = |to, len, stmt, exception| Step::Transition {
                        from: block(base),
                        to: (NodeKind::Block, to, len, false),
                        ins: Some(base + 2),
                        stmt,
                        exception,
                    };
                    let pair = [edit(a, 3, Some(10), false), edit(b, 5, stmt, exception)];
                    for step in pair {
                        r.push(step);
                        step.apply(FuncOps {
                            g: &mut g,
                            rec: &mut log,
                        });
                    }
                    let joined = (a == next || b == next) && stmt == Some(-2) && !exception;
                    assert_eq!(r.history.len(), if joined { 1 } else { 2 });
                    assert!(r.history.iter().flat_map(|op| op.steps(base)).eq(pair));
                    let (replayed, generation) = r.read();
                    assert_eq!(*generation, log.0);
                    assert_eq!(replayed.encode().unwrap(), g.encode().unwrap());
                }
            }
        }
    }

    #[test]
    fn adjacent_call_and_return_share_storage_but_replay_separately() {
        assert!(std::mem::size_of::<Saved>() <= 16);
        for confirmed_by in [None, Some(700), Some(701)] {
            for to in [block(104), block(108), (NodeKind::Hook, 104, 4, false)] {
                let from = block(100);
                let mut r = Recipe::new(100);
                let mut g = FunctionGraph::new(100);
                let mut log = Counter::default();
                let pair = [
                    Step::Call {
                        from,
                        target: 700,
                        ins: Some(102),
                        stmt: Some(-2),
                    },
                    Step::Fake {
                        from,
                        to,
                        confirmed_by,
                    },
                ];
                for step in pair {
                    r.push(step);
                    step.apply(FuncOps {
                        g: &mut g,
                        rec: &mut log,
                    });
                }
                let joined = to == block(104) && confirmed_by != Some(701);
                assert_eq!(r.history.len(), if joined { 1 } else { 2 });
                assert!(
                    r.history
                        .as_slice()
                        .iter()
                        .flat_map(|op| op.steps(100))
                        .eq(pair)
                );
                let (replayed, generation) = r.read();
                assert_eq!(*generation, log.0);
                assert_eq!(replayed.encode().unwrap(), g.encode().unwrap());
            }
        }
    }

    #[test]
    fn late_confirmation_and_jumpouts_replay_in_order() {
        let from = block(100);
        let to = block(104);
        let mut r = Recipe::new(100);
        let mut g = FunctionGraph::new(100);
        let mut log = Counter::default();
        for s in [
            Step::Local(from),
            Step::Call {
                from,
                target: 700,
                ins: Some(102),
                stmt: None,
            },
            Step::Fake {
                from,
                to,
                confirmed_by: None,
            },
            Step::Confirm {
                callee: 700,
                to,
                outside: false,
            },
            Step::Outside {
                from: to,
                to: block(300),
                ins: Some(106),
                stmt: Some(-1),
                exception: false,
            },
            Step::Confirm {
                callee: u64::MAX,
                to: (NodeKind::Hook, 300, 0, false),
                outside: true,
            },
        ] {
            s.apply(FuncOps {
                g: &mut g,
                rec: &mut log,
            });
            r.push(s);
        }
        let graph = ScanGraph::Private(r);
        assert!(graph.empty_without_jumpouts().is_none());
        assert_eq!(
            graph.short_locals().unwrap().complete(),
            Some([100, 104].as_slice())
        );
        assert_eq!(graph.short_summary(), Some((2, Some(4))));
        let ScanGraph::Private(r) = graph else {
            unreachable!()
        };
        assert!(r.built.get().is_none());
        let (replayed, generation) = r.read();
        assert_eq!(*generation, log.0);
        assert_eq!(replayed.encode().unwrap(), g.encode().unwrap());
    }

    #[test]
    fn small_queries_match_the_materialized_graph() {
        for confirmed_by in [None, Some(0x9000)] {
            let mut recipe = Recipe::new(100);
            for step in [
                Step::Local(block(100)),
                Step::Transition {
                    from: block(100),
                    to: block(104),
                    ins: Some(102),
                    stmt: Some(3),
                    exception: false,
                },
                Step::Call {
                    from: block(104),
                    target: 0x9000,
                    ins: Some(106),
                    stmt: Some(5),
                },
                Step::Fake {
                    from: block(104),
                    to: block(108),
                    confirmed_by,
                },
                Step::Return(block(108)),
            ] {
                recipe.push(step);
            }
            assert!(recipe.built.get().is_none());
            let (graph, generation) = recipe.read();
            assert_eq!(graph.local_addrs(), [100, 104, 108]);
            assert_eq!(graph.local_count(), recipe.locals().count);
            assert_eq!(graph.block_size(100), recipe.locals().head);
            assert_eq!(graph.has_sites(SiteKind::Ret), recipe.returns);
            assert!(graph.call_site(104).is_some());
            let generation = *generation;
            assert!(generation > 0);
            recipe.write().add_call_site(104, Some(0x9000), Some(108));
            assert_eq!(
                recipe.read().0.call_site(104),
                Some((Some(0x9000), Some(108)))
            );
            assert_eq!(recipe.read().1, generation);
            assert!(recipe.history.is_empty());
        }
    }

    #[test]
    fn distinct_addresses_are_counted_up_to_the_thunk_limit() {
        let mut recipe = Recipe::new(100);
        recipe.push(Step::Local((NodeKind::Block, 100, 0, false)));
        for addr in 100..108 {
            recipe.push(Step::Local(block(addr)));
        }
        assert_eq!(recipe.locals().head, Some(4));
        assert_eq!(recipe.locals().count, 5);
        assert!(recipe.locals().complete().is_none());
        assert_eq!(recipe.read().0.local_count(), 8);
    }
}
