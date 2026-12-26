Control-flow Graph Recovery (CFG)
=================================

angr includes analyses to recover the control-flow graph of a binary program.
This also includes recovery of function boundaries, as well as reasoning about
indirect jumps and other useful metadata.

General ideas
-------------

A basic analysis that one might carry out on a binary is a Control Flow Graph. A
CFG is a graph with (conceptually) basic blocks as nodes and
jumps/calls/rets/etc as edges.

In angr, there are two types of CFG that can be generated: a static CFG
(CFGFast) and a dynamic CFG (CFGEmulated).

CFGFast uses static analysis to generate a CFG. It is significantly faster, but
is theoretically bounded by the fact that some control-flow transitions can only
be resolved at execution-time. This is the same sort of CFG analysis performed
by other popular reverse-engineering tools, and its results are comparable with
their output.

CFGEmulated uses symbolic execution to capture the CFG. While it is
theoretically more accurate, it is dramatically slower. It is also typically
less complete, due to issues with the accuracy of emulation (system calls,
missing hardware features, and so on)

*If you are unsure which CFG to use, or are having problems with CFGEmulated,
try CFGFast first.*

A CFG can be constructed by doing:

.. code-block:: python

   >>> import angr
   # load your project
   >>> p = angr.Project('/bin/true', load_options={'auto_load_libs': False})

   # Generate a static CFG
   >>> cfg = p.analyses.CFGFast()

   # generate a dynamic CFG
   >>> cfg = p.analyses.CFGEmulated(keep_state=True)

Using the CFG
-------------

The CFG, at its core, is a `NetworkX <https://networkx.github.io/>`_ di-graph.
This means that all of the normal NetworkX APIs are available:

.. code-block:: python

   >>> print("This is the graph:", cfg.model.graph)
   >>> print("It has %d nodes and %d edges" % (len(cfg.model.graph.nodes()), len(cfg.model.graph.edges())))

The nodes of the CFG graph are instances of class ``CFGNode``. Due to context
sensitivity, a given basic block can have multiple nodes in the graph (for
multiple contexts).

.. code-block:: python

   # this grabs *any* node at a given location:
   >>> entry_node = cfg.model.get_any_node(p.entry)

   # on the other hand, this grabs all of the nodes
   >>> print("There were %d contexts for the entry block" % len(cfg.model.get_all_nodes(p.entry)))

   # we can also look up predecessors and successors
   >>> print("Predecessors of the entry point:", entry_node.predecessors)
   >>> print("Successors of the entry point:", entry_node.successors)
   >>> print("Successors (and type of jump) of the entry point:", [ jumpkind + " to " + str(node.addr) for node,jumpkind in cfg.model.get_successors_and_jumpkind(entry_node) ])

Viewing the CFG
^^^^^^^^^^^^^^^

Control-flow graph rendering is a hard problem. angr does not provide any
built-in mechanism for rendering the output of a CFG analysis, and attempting to
use a traditional graph rendering library, like matplotlib, will result in an
unusable image.

One solution for viewing angr CFGs is found in `axt's angr-utils repository
<https://github.com/axt/angr-utils>`_.

Shared Libraries
----------------

The CFG analysis does not distinguish between code from different binary
objects. This means that by default, it will try to analyze control flow through
loaded shared libraries. This is almost never intended behavior, since this will
extend the analysis time to several days, probably. To load a binary without
shared libraries, add the following keyword argument to the ``Project``
constructor: ``load_options={'auto_load_libs': False}``

Function Manager
----------------

The CFG result produces an object called the *Function Manager*, accessible
through ``cfg.kb.functions``. The most common use case for this object is to
access it like a dictionary. It maps addresses to ``Function`` objects, which
can tell you properties about a function.

.. code-block:: python

   >>> entry_func = cfg.kb.functions[p.entry]

Functions have several important properties!


* ``entry_func.block_addrs`` is a set of addresses at which basic blocks
  belonging to the function begin.
* ``entry_func.blocks`` is the set of basic blocks belonging to the function,
  that you can explore and disassemble using capstone.
* ``entry_func.string_references()`` returns a list of all the constant strings
  that were referred to at any point in the function. They are formatted as
  ``(addr, string)`` tuples, where addr is the address in the binary's data
  section the string lives, and string is a Python string that contains the
  value of the string.
* ``entry_func.returning`` is a boolean value signifying whether or not the
  function can return. ``False`` indicates that all paths do not return.
* ``entry_func.callable`` is an angr Callable object referring to this function.
  You can call it like a Python function with Python arguments and get back an
  actual result (may be symbolic) as if you ran the function with those
  arguments!
* ``entry_func.transition_graph`` is a NetworkX DiGraph describing control flow
  within the function itself. It resembles the control-flow graphs IDA displays
  on a per-function level.
* ``entry_func.name`` is the name of the function.
* ``entry_func.has_unresolved_calls`` and ``entry.has_unresolved_jumps`` have to
  do with detecting imprecision within the CFG. Sometimes, the analysis cannot
  detect what the possible target of an indirect call or jump could be. If this
  occurs within a function, that function will have the appropriate
  ``has_unresolved_*`` value set to ``True``.
* ``entry_func.get_call_sites()`` returns a list of all the addresses of basic
  blocks which end in calls out to other functions.
* ``entry_func.get_call_target(callsite_addr)`` will, given ``callsite_addr``
  from the list of call site addresses, return where that callsite will call out
  to.
* ``entry_func.get_call_return(callsite_addr)`` will, given ``callsite_addr``
  from the list of call site addresses, return where that callsite should return
  to.

and many more !

CFGFast details
---------------

CFGFast performs a static control-flow and function recovery. Starting with the
entry point (or any user-defined points) roughly the following procedure is
performed:

1) The basic block is lifted to VEX IR, and all its exits (jumps, calls,
   returns, or continuation to the next block) are collected
2) For each exit, if this exit is a constant address, we add an edge to the CFG
   of the correct type, and add the destination block to the set of blocks to be
   analyzed.
3) In the event of a function call, the destination block is also considered the
   start of a new function. If the target function is known to return, the block
   after the call is also analyzed.
4) In the event of a return, the current function is marked as returning, and
   the appropriate edges in the callgraph and CFG are updated.
5) For all indirect jumps (block exits with a non-constant destination) Indirect
   Jump Resolution is performed.

Parallel execution
^^^^^^^^^^^^^^^^^^

The Rust backend uses Rayon for large prologue scans, data reference indexes,
overlap checks, function graph construction and database encoding. CFGFast
chooses block boundaries and function owners in scan order. Edits to different
function graphs can run concurrently. Edits within each function retain their
original order. Python callbacks run on the calling thread.

The scan records edits to private function graphs until a query needs the
graph. During function recovery, the traversal assigns each block to an
owner while workers apply earlier batches of edits. A query that depends on
those edits waits for them to finish. The final functions take ownership
of their completed graphs. Accessing a graph from Python creates its wrapper
once. During a large initial spill, CFGFast can write ordinary functions to
the database directly from their native records. Looking up one of these
functions from Python creates the usual ``Function`` object on demand.

The graph store packs address and instruction data into segments. It can
compact a segment's address index before evicting it. When all segments
fit in memory, workers can read the resident graph pages directly while
building functions. The main traversal updates page recency as it accepts
each group of blocks. Graph edits and evictions wait for any current group
of readers to finish and invalidate the shared view before changing a page.
The segment budget covers the resident graph. Worker predictions,
traversal data and Python objects also contribute to process memory.

With a pyvex build that exposes the thread-safe v1 API, a whole-image AMD64
scan with a large executable region can lift candidate blocks ahead of the
job queue. Workers share one libVEX library, each with its own translation
state and a snapshot of the loader bytes. With older pyvex builds, lifting
stays on the calling thread and other parallel passes remain available.

For Windows PE files, workers register the same regions as the main lifter to fold loads
from read-only memory and delay-load import slots. Workers clear these
registrations before accepting work from another project.

The prediction loop leaves room for the ordered scan. On pools of four or
more threads it also leaves room for index updates. Later work, including
lifting gaps in the scan, can use the full pool.

For eligible AMD64 PE blocks, workers can compute the scan metadata from
instruction layouts measured with libVEX. Requests for full
IR still use the lifter. The scanner checks the live bytes and block limit
before using a prediction. If a prediction is unavailable or unsuitable,
CFGFast lifts the block on the calling thread.

The Rust scanner checks 16 adjacent opcode and ModRM byte pairs at a time
when there are enough bytes. Current release builds vectorize this
check with SSE2 on x86-64 and NEON on AArch64. On x86-64 hosts, the
scanner also packs the flags that identify a VEX instruction layout
using SSE2. Each x86-64 lifting worker selects a version of
the layout loop when it starts. It uses AVX-512BW with AVX-512VL,
AVX2, or the baseline implementation according to CPU and operating
system support. The dense region scanner can use AVX-512BW alone to
check 64 bytes at a time. Other architectures have a portable fallback.
These paths work with the standard release build and the default
graph cache budget.

The graph store groups nearby block starts so one lookup can compare
four address tags together. A group with more starts uses a full
index. Small function graphs compare up to 16 one-byte tags and check
each candidate against the complete address. During overlap removal,
the scanner checks 16 neighboring pairs of sorted blocks together.
It stops at the first possible overlap, hook or syscall and handles
that case in the original order. The grouped checks preserve the
graph's public IDs and serialized format.

Set ``RAYON_NUM_THREADS`` before starting Python to limit the number of Rayon
workers per process. For example, ``RAYON_NUM_THREADS=1`` keeps these passes
serial when running many analyses in separate processes. Small batches run
serially. A forked child that inherits an initialized pool uses the serial
path for new work.

To measure a release build from the repository root, first run the image
with the default worker count. The optional one- and four-worker runs show
how the time changes. The benchmark loads a fresh project for each sample and
calls ``project.analyses.CFGFast()`` with its default settings. It reports load
and analysis times separately, then hashes the ordered nodes, ownership,
edges and function return statuses outside the timed interval.

.. code-block:: bash

   python -m tests.perf.perf_cfgfast /path/to/image
   RAYON_NUM_THREADS=1 python -m tests.perf.perf_cfgfast --repeat 3 /path/to/image
   RAYON_NUM_THREADS=4 python -m tests.perf.perf_cfgfast --repeat 3 /path/to/image

Some decompressed Linux kernel ELFs store a physical entry point. In that case,
use the executable ``PT_LOAD`` segment containing it to calculate
``p_vaddr + (e_entry - p_paddr)`` and pass that virtual address to both commands
with ``--entry-point``. This selects the mapped entry for the loader and leaves the
image and CFGFast scan regions unchanged.

CFGFast builds the callgraph during function recovery. With the Rust backend,
the first read of ``cfg.kb.functions.callgraph`` may also construct its NetworkX
``MultiDiGraph`` from the native graph. Later reads return the same object.
If your application uses that view immediately, include the first read in
your application timing. The benchmark stops when ``CFGFast()`` returns.

Graph paging
^^^^^^^^^^^^

On large images, CFGFast automatically pages graph segments to the runtime
database. Within each segment, node and edge storage grows in pages of
4,096 slots to limit unused capacity. Most nodes use the block address as
the start of their instruction list. Segments store a separate base and
length for unusual layouts and long lists. Remote endpoints need only a
node ID and two adjacency links. Edges in a segment can share a jump kind,
statement index and instruction address prefix. The store writes full
records to disk so that page contents remain independent.

When the graph exceeds its budget, the store first tries to compact
address indexes in the least recently used segments. It can then evict
whole segments if necessary.

Use ``cfg.graph.segment_stats()`` to inspect the budget, resident bytes,
loads, evictions and writebacks. A graph that fits entirely in its budget
can still have writebacks because CFGFast flushes dirty segments when the
analysis finishes. The budget covers graph segments only. Functions, lift
results and loader data also contribute to process memory use.

Finding function starts
^^^^^^^^^^^^^^^^^^^^^^^

CFGFast supports multiple ways of deciding where a function starts and ends.

First the binary's main entry point will be analyzed. For binaries with symbols
(e.g., non-stripped ELF and PE binaries) all function symbols will be used as
possible starting points. For binaries without symbols, such as stripped
binaries, or binaries loaded using the ``blob`` loader backend, CFG will scan
the binary for a set of function prologues defined for the binary's
architecture. Finally, by default, the binary's entire code section will be
scanned for executable contents, regardless of prologues or symbols.

In addition to these, as with CFGEmulated, function starts will also be
considered when they are the target of a "call" instruction on the given
architecture.

All of these options can be disabled

FakeRets and function returns
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When a function call is observed, we first assume that the callee function
eventually returns, and treat the block after it as part of the caller function.
This inferred control-flow edge is known as a "FakeRet". If, in analyzing the
callee, we find this not to be true, we update the CFG, removing this "FakeRet",
and updating the callgraph and function blocks accordingly. As such, the CFG is
recovered *twice*.  In doing this, the set of blocks in each function, and
whether the function returns, can be recovered and propagated directly.

Indirect Jump Resolution
^^^^^^^^^^^^^^^^^^^^^^^^

.. todo:: Document this.

CFGFast Options
^^^^^^^^^^^^^^^

These are the most useful options when working with CFGFast:

.. list-table::
   :header-rows: 1

   * - Option
     - Description
   * - force_complete_scan
     - (Default: True) Treat the entire binary as code for the purposes of
       function detection.  If you have a blob (e.g., mixed code and data) *you
       want to turn this off*.
   * - function_starts
     - A list of addresses, to use as entry points into the analysis.
   * - normalize
     - (Default: False) Normalize the resulting functions (e.g., each basic
       block belongs to at most one function, back-edges point to the start of
       basic blocks)
   * - resolve_indirect_jumps
     - (Default: True) Perform additional analysis to attempt to find targets
       for every indirect jump found during CFG creation.
   * - more!
     - Examine the docstring on p.analyses.CFGFast for more up-to-date options


CFGEmulated details
-------------------

CFGEmulated Options
^^^^^^^^^^^^^^^^^^^

The most common options for CFGEmulated include:

.. list-table::
   :header-rows: 1

   * - Option
     - Description
   * - context_sensitivity_level
     - This sets the context sensitivity level of the analysis. See the context
       sensitivity level section below for more information. This is 1 by
       default.
   * - starts
     - A list of addresses, to use as entry points into the analysis.
   * - avoid_runs
     - A list of addresses to ignore in the analysis.
   * - call_depth
     - Limit the depth of the analysis to some number calls. This is useful for
       checking which functions a specific function can directly jump to (by
       setting ``call_depth`` to 1).
   * - initial_state
     - An initial state can be provided to the CFG, which it will use throughout
       its analysis.
   * - keep_state
     - To save memory, the state at each basic block is discarded by default. If
       ``keep_state`` is True, the state is saved in the CFGNode.
   * - enable_symbolic_back_traversal
     - Whether to enable an intensive technique for resolving indirect jumps
   * - enable_advanced_backward_slicing
     - Whether to enable another intensive technique for resolving direct jumps
   * - more!
     - Examine the docstring on p.analyses.CFGEmulated for more up-to-date
       options


Context Sensitivity Level
^^^^^^^^^^^^^^^^^^^^^^^^^

angr constructs a CFG by executing every basic block and seeing where it goes.
This introduces some challenges: a basic block can act differently in different
*contexts*. For example, if a block ends in a function return, the target of
that return will be different, depending on different callers of the function
containing that basic block.

The context sensitivity level is, conceptually, the number of such callers to
keep on the callstack. To explain this concept, let's look at the following
code:

.. code-block:: c

   void error(char *error)
   {
       puts(error);
   }

   void alpha()
   {
       puts("alpha");
       error("alpha!");
   }

   void beta()
   {
       puts("beta");
       error("beta!");
   }

   void main()
   {
       alpha();
       beta();
   }

The above sample has four call chains: ``main>alpha>puts``,
``main>alpha>error>puts`` and ``main>beta>puts``, and ``main>beta>error>puts``.
While, in this case, angr can probably execute both call chains, this becomes
unfeasible for larger binaries. Thus, angr executes the blocks with states
limited by the context sensitivity level. That is, each function is re-analyzed
for each unique context that it is called in.

For example, the ``puts()`` function above will be analyzed with the following
contexts, given different context sensitivity levels:

.. list-table::
   :header-rows: 1

   * - Level
     - Meaning
     - Contexts
   * - 0
     - Callee-only
     - ``puts``
   * - 1
     - One caller, plus callee
     - ``alpha>puts`` ``beta>puts`` ``error>puts``
   * - 2
     - Two callers, plus callee
     - ``alpha>error>puts`` ``main>alpha>puts`` ``beta>error>puts`` ``main>beta>puts``
   * - 3
     - Three callers, plus callee
     - ``main>alpha>error>puts`` ``main>alpha>puts`` ``main>beta>error>puts`` ``main>beta>puts``


The upside of increasing the context sensitivity level is that more information
can be gleaned from the CFG. For example, with context sensitivity of 1, the CFG
will show that, when called from ``alpha``, ``puts`` returns to ``alpha``, when
called from ``error``, ``puts`` returns to ``error``, and so forth. With context
sensitivity of 0, the CFG simply shows that ``puts`` returns to ``alpha``,
``beta``, and ``error``. This, specifically, is the context sensitivity level
used in IDA. The downside of increasing the context sensitivity level is that it
exponentially increases the analysis time.


Pushan and the shared worker pool
---------------------------------

Pushan uses the same per-process Rayon pool for two parts of a single
``VMDeobfuscation`` analysis. The symbolizer snapshots the graph once.
Workers find back edges in successor order and determine which nodes a
cycle can reach while the calling thread orders the nodes for traversal.
During dead-assignment elimination, workers compute temporary and register
liveness independently for each supported block in a batch. Only numeric
graph and block data reach the workers. The caller applies the results in
order and rechecks blocks affected by an earlier edit.

Both passes are enabled by default. Graphs with fewer than 2,048 nodes
stay on the calling thread. The block pass batches up to 512 nodes and
keeps batches with fewer than 2,048 rows (including default exits) on
the caller. The pool is created on demand.

Set ``RAYON_NUM_THREADS=4`` before starting Python to allow four workers,
or ``RAYON_NUM_THREADS=1`` for the serial Rust path. These passes do not
require a threaded VEX lifter. The worker count caps the pool, and the
calling thread can also do work. The symbolizer's state changes, path
exploration and graph rewrites stay ordered. Workloads dominated by those
steps can see little change in elapsed time.

For comparison with the original Python implementations, set
``project.vm_deob_symbolizer_native_graph = False`` or
``project.vm_deob_dae_native_prepass = False`` before starting the analysis.
Custom graphs, unsupported IR and invalidated block snapshots retain
their existing fallback paths.

Native stepping of private VM states
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The explorer and symbolizer can also run a VEX block's statement loop in
Rust. The executor reads the current statements on each visit, so edits to
a block take effect the next time it runs. It evaluates common integer
expressions with Claripy's bitvector operations, updates temporaries and
registers, records instruction progress and commits simple concrete default
exits. A write to a shared register page still makes a private copy.

Rust evaluates load and store operands in order. The engine handles
memory accesses, architecture helpers, branches and unsupported operations.
Expression callbacks still run during constant propagation. Custom engines,
action tracking and user breakpoints can require the ordinary Python loop.

Each engine can reuse up to 1,024 results of pure x86 flag helpers. A hit
requires identical unannotated inputs and concrete selectors. A collision
causes the engine to recompute the result.

Live state updates run on the calling thread with the Python interpreter
lock held. The worker pool still handles graph and liveness work. Set
``project.vm_deob_native_step = False`` before starting the analysis to
use the Python statement loop and disable the per-engine cache. This keeps
the same worker count and the shared Claripy and flag operations.

Single-threaded exploration
~~~~~~~~~~~~~~~~~~~~~~~~~~~

While stepping a private state, Pushan can read fixed register slots and
access ordinary list-backed memory at literal addresses directly. The
memory mixins still handle page allocation, access checks, dirty ranges
and copy-on-write. Inspection callbacks, custom memory plugins and
symbolic addresses can require the general path.

Some solver queries only need to distinguish a unique result, two
possibilities or at least three. For these queries, a concrete assignment
establishes that a value is possible. It cannot establish that a list is
complete. Pushan can stop early when the requested number of values has
been found, when a bit-level bound proves that no other value is possible,
or when the solver rules out a further value.

On CPython, scanning a large graph for cyclic garbage at every round
boundary can be expensive. With one Python thread, the default collector
settings and room in the exploration memo, Pushan collects younger objects
between full scans. It runs a full collection at least every third round
and again after releasing the memo. Memory pressure, a saturated memo or
custom collector settings keep the full scans. To turn off Pushan's
collector scheduling, set ``project.vm_deob_gc_freeze_passes = False``
before starting the analysis. This leaves the explicit full collections
at round boundaries in place.
