# Design reference: structural pattern guidance

Use these structural alternatives after semantic/capability analysis and before synthesis, as
directed by [SKILL.md](../SKILL.md) and [routing.md](routing.md). Installed API and applied-compile
facts stay in [feasibility.md](feasibility.md); the nine brief headings stay in routing.md.

## How to use this guide

Considering applicable families is required; reusing one is conditional on semantics, installed
capabilities, and boundaries. This is guidance, not a registry or allowlist: a family is neither an
operator identity nor a permission gate. When none fits, synthesize freely under family 7 and the
feasibility proof standard. Record the compared alternatives and rationale in the existing
**Route and phase graph** and **Tile constraints and assumptions** sections. Design chooses symbolic
structure only, never final tile/unroll/grid values, and never reads Implement's Python assets.
- **Ragged extents.** In this project, *ragged* means logical extents not aligned to
  local tiles — partial first/last tiles and trailing tails — not necessarily a
  variable-length row representation. Every family handles ragged extents with
  true-extent clamps/guards and the semantic padding identity of the operation; never
  by assuming a different logical shape.
- **Boundaries compose.** Zero-extent/zero-launch branches, mutation/restore rules,
  special-value policy, and determinism come from the semantic contract and apply to
  every structure below; a pattern never overrides them.

## 1. Elementwise

**Applicability:** per-element math — arithmetic, casts, comparisons, boolean/bitwise
operations — where each output element depends only on the aligned input elements and
no cross-element state exists. Output extents follow the semantic broadcast shape.

**Structural alternatives:** a flat one-dimensional working extent over the logical
element range; a structured multi-dimensional tile family when layout, transpose, or
broadcast semantics require axis identity; a fused chain of elementwise operations
within one UB residency versus separate phases when precision, cast, or mechanism
contracts require separation; new-output versus in-place/accumulate forms.

**Ownership and residency:** blocks own disjoint output ranges; the phase shape is
extent-clamped GM→UB load, UB compute, extent-clamped UB→GM store. The live-buffer set
is the input tiles plus the output tile; the nonempty grid is launch-derived from the
logical extent and the Implement-selected tile. In-place forms read before write and
keep the supplied storage.

**Boundary implications:** ragged tails clamp to the true logical extent; padding
never contributes to an output. A zero extent selects the host zero-launch no-op
branch before any positive launch bound. Exact integer/bool semantics keep width,
signedness, and bit patterns per the brief, never floating tolerances.

**Selection rationale:** prefer the flat family for contiguous, layout-agnostic math;
prefer structured tiles when axis meaning must survive. Fuse operations only while
every per-operation precision/cast contract and the live-buffer capacity constraint
remain satisfiable. Symbolic parameters: `tile` working extent and the live-buffer set,
with `sum(sizeof_live_UB_tiles(tile)) <= queried_active_profile_UB_capacity`.

## 2. Reduction and partial combine

**Applicability:** axis or whole-tensor reductions whose reduced extent may exceed one
legal UB tile, including reductions that feed a later broadcast or elementwise phase.

**Structural alternatives:** a single resident tile reduction when the whole reduced
extent fits; partial tiles plus an explicit combine phase when it does not;
block-local partials with a cross-block combine (ordered second phase, or an installed
atomic/deterministic mechanism when the determinism contract allows); axis-0
single-owner structures versus distributed ownership along the reduced axis.

**Ownership and residency:** partial results are UB-resident; the combine owner is
explicit — one block per output element, or a named combine phase. Accumulators start
from the operation's identity, and the combine order satisfies the brief's
determinism contract. Every intermediate partial has a producer and a consumer.

**Boundary implications:** padding uses the identity appropriate to the operation and
the brief's special-value policy; a ragged reduced extent contributes only true
elements. An empty reduction domain keeps its mathematical identity result (or the
asked empty-domain rule) and is distinct from a zero-launch no-op. `keep_dims`, output
rank, and per-variant accumulation precision come from the semantic contract.

**Selection rationale:** resident when the symbolic capacity constraint holds for the
actual extent; partial-plus-combine when it does not. The combine phase must use the
operation's **real combinator** — max partials combine with max, sum partials with
addition, product partials with multiplication — never addition by default. Choose
accumulation dtype from the task precision contract, querying the installed reduction
rules in feasibility.md. Symbolic parameters: reduced-extent tile, partials per
output, and the combine ordering constraint.

## 3. Broadcast and reuse

**Applicability:** a smaller operand is reused across a larger logical extent —
vector/scalar broadcast into elementwise math, a row reused across columns, a batch
operand reused across tiles, or a reduction result broadcast back over its input.

**Structural alternatives:** load-once reuse of the broadcast source within UB
residency versus re-loading per use; implicit broadcast inside an installed operation
versus an explicit expand phase (query which the installed variant supports); broadcast
before versus after the consuming compute; legal on-chip staging for reuse across
tiles when the structure needs controlled buffering.

**Ownership and residency:** the consuming block owns the broadcast source copy; no
duplicate writes to shared storage. The reuse buffer's lifetime is part of the named
live-buffer set, and its capacity cost is counted in every tile-family constraint.

**Boundary implications:** broadcast extents must match the logical output extents;
ragged output tails still clamp to true extents. Padding identities of any reduced or
broadcast dimension follow the producing operation, and an expanded intermediate is
never materialized in GM unless the brief's structure requires it.

**Selection rationale:** load-once when the reuse buffer fits symbolically alongside
the live tiles; re-load when capacity forces it. Prefer the structure that preserves
true extents and avoids GM materialization of expanded tensors. Symbolic parameters:
reuse-buffer extent, derived reuse count, and the joint live-buffer capacity
constraint against `queried_active_profile_UB_capacity`.

## 4. Rowwise: row-resident versus streaming

**Applicability:** per-row independent operations on a 2-D logical shape `[R, C]` —
softmax, row normalization, row reductions — where rows are independent and the row
length `C` may or may not fit one legal UB tile family.

**Structural alternatives:**
- **Row-resident:** a whole row (or a fixed row block) lives in UB; one load, in-UB
  passes, one store. An installed fused row operation is an option only when its
  installed tile contract fits the actual row — query it, never assume it.
- **Streaming rowwise:** the row is processed in segments across multiple passes with
  running partials, or a single online pass with rescaling when the math and precision
  contract permit. Row-serial streaming keeps the whole row owned by one block;
  row-split streaming shards a row across blocks and adds an explicit combine phase.

**Ownership and residency:** resident — blocks own disjoint rows and all row data is
UB-resident. Streaming row-serial — one block owns the whole row, segment tiles and
running partials are UB-resident, and passes re-read GM unless a legal on-chip cache
path is selected. Streaming row-split — shard ownership plus a named combine owner and
order. A full row is never silently materialized in GM as an intermediate.

**Boundary implications:** segment tails clamp to the true row extent `C`; ragged here
means `C` is not aligned to the segment tile, not a variable-length row representation.
Each pass pads with its own semantic identity (the max pass uses the semantic minimum
allowed by the special-value policy; the sum pass uses the additive identity). Empty
rows follow the brief's identity/empty-domain rules, and NaN/Inf policy comes from the
semantic contract, not from the pattern.

**Selection rationale:** compare the symbolic resident capacity against the actual row
extent. Resident gives one GM read and one write per row and simpler boundaries, but is
legal only while the whole-row live set fits. When the row extent exceeds the resident
capacity, a streaming structure is required — shrinking the resident tile below the row
extent is not a legal resident structure. Online versus multi-pass streaming follows
the precision/determinism contract and qualitative re-read cost, never a measured
verdict. Symbolic parameters: `rows_per_block`, and either `row_tile` (resident) or
`seg_extent` (streaming), each with its own live-buffer capacity constraint.

### Wide-row softmax comparison (symbolic)

For `out[r,:] = softmax(x[r,:])`, rows are independent and `C` is the semantic row extent, not a
tuning choice. For resident and streaming structures alike, the general inequality is **sum of
simultaneously live physical bytes at each phase <= queried_active_profile_UB_capacity**; the peak
over phases must fit. Count each distinct live buffer once at its actual local shape and dtype,
including copies, workspaces, and persistent partials. Promotion preserves local extent: do not
independently realign logical `C` for each dtype.

A short structural comparison:

- **Resident:** the whole-row live set must fit, including input, working/promoted data,
  normalization workspace, statistics, and output as actually simultaneous. It permits one GM read
  and one write per row. A row too wide for this exact peak requires streaming, not a smaller
  resident tile that omits part of the row.
- **Streaming:** only a feasible segment and persistent partials must fit at the peak pass. One
  online **statistics** sweep can maintain `(m,s)` with the max combinator, sum rescaling by
  `exp(m_old-m_new)`, and addition of each segment contribution; a separate **output sweep**
  re-reads segments and writes `exp(x-m)/s`. A multi-pass max/sum structure is the alternative when
  the precision contract does not permit online rescaling. Every segment tail clamps to `C` and
  uses the consuming operation's identity.

Choose resident only when its whole-row constraint holds; otherwise choose streaming with a
feasible segment constraint. `rows_per_block` and `row_tile`/`seg_extent` remain symbolic for
Implement to bind, and empty rows retain the brief's empty-domain semantics.

## 5. Cube contraction

**Applicability:** dense contraction/matmul whose operand dtypes and accumulator
contract are installed-legal (query feasibility.md; mandatory illegal dtypes are an
installed contradiction, not a pattern gap). Operands are 2-D local tensors.

**Structural alternatives:** a single-tile contraction when M/N/K fit the queried
banks; tiled M/N output loops with K accumulation; nested base/sub-tile M/N loops;
explicit L1 staging for operand transpose/reuse/buffering versus direct legal L0
operand paths; Cube-side bias through the BT path versus a Vector epilogue (the latter
changes the route to `cube_vector`).

**Ownership and residency:** the fp32 accumulator lives in L0C for the whole K loop,
initialized once before accumulation; operands reach L0A/L0B only through
installed-legal paths; output leaves through an installed-legal L0C path. Each block
owns its output tile. Nested M/N loops exclude empty origins through actual logical
limits or a guard around the entire sub-tile body before any load/accumulator work,
with the directed constraints named in routing.md §4.

**Boundary implications:** loads into locations whose verifier rejects masking use
true GM descriptors and the installed-legal static tile/padding path; partial
first/last sub-tiles and empty trailing sub-tiles are guarded, and output stores clamp
to true extents. K-loop structure distinguishes outer/inner K and keeps the
accumulator lifetime outside the K loop.

**Selection rationale:** Cube is the direct capability for a legal contraction; derive
the tile family from independent symbolic L0A/L0B/L0C/L1 budgets against the queried
active profile. When Cube is forbidden, enumerate the Vector multiply/reduce
alternative (families 1–2) instead of refusing. Symbolic parameters: `base_m`,
`base_n`, `m_L1`, `n_L1`, outer/inner K extents, and sub-tile extents, with the
directed constraints `m_L1>base_m`, `n_L1>base_n`, and positive launch-derived grid.

## 6. Cube+Vector composition

**Applicability:** a contraction composed with Vector work — epilogues (bias, ReLU,
casts, normalization), prologues (Vector-prepared operands), or multi-kernel
pipelines. Any structure using both pipes selects the `cube_vector` route regardless
of phase labels.

**Structural alternatives:** L0C→UB delivery by manual split (SplitByM/SplitByN) versus
unsplit whole-tensor delivery to one Vector sub-block; fused FixPipe epilogue versus
plain split plus separate UB phases under the existing
[applied FixPipe restriction](feasibility.md#applied-fixpipe-restriction); Vector→Cube
re-entry with Join reconstruction; bias on the Cube side (BT) versus the Vector side (UB).

**Ownership and residency:** with manual splits, sub-blocks own disjoint shards of the
same task's output; traversal uses the installed same-task block/sub-block indexing,
and each sub-block applies its own offsets and guards. Re-entry into Cube uses the
matching Join path. On-chip-only intermediates never silently materialize in GM, and
every residency transition uses an installed-supported path.

**Boundary implications:** split divisibility constraints come from the installed
distribution contract (feasibility.md), and shard tails clamp to true extents. Guard
a whole empty M/N sub-tile before any work. Within a valid tile, suppress invalid
shard accesses and empty stores: SplitByM may load shared valid bias before its row
guard, while SplitByN must guard its own bias load as well as its store. The Vector
epilogue operates on fp32 accumulator values with the brief's cast/precision policy,
and every mutable output keeps its guard and restore rules.

**Selection rationale:** split when shard ownership, UB budget, and divisibility work;
unsplit when the simpler whole-tensor delivery is legal and sufficient. Choose fused
versus separate epilogue from the applied FixPipe evidence, not habit. Keep the simpler
legal alternative under **Alternatives considered**. Symbolic parameters: split axis,
shard extents, sub-block mapping, and epilogue tile extent with symbolic divisibility
and capacity constraints.

## 7. Uncovered and composite patterns

**Applicability:** operators outside the families above — novel math, gather/scatter or
mutation-heavy structures, fused multi-output operations — and composite operators
that combine several families, such as reduction → broadcast → elementwise epilogue or
Cube contraction → rowwise normalization.

**Structural alternatives:** decompose the semantics into per-operation fragments,
assign each fragment an applicable family where one fits, and compose the phase graph;
synthesize freely from installed mechanisms where no fragment fits. Composite
structures may combine patterns across kernels and phases; every seam names its
transfer mechanism, producer, and consumer.

**Ownership and residency:** every intermediate has a producer, a consumer, and a
legal residency path; composition seams (for example a reduction result broadcast into
an elementwise phase) name the owner and the transfer explicitly. Complete multi-output
tuples are mapped to semantic outputs; no output is dropped at a seam.

**Boundary implications:** each fragment's boundary rules compose: guards at every
seam, true-extent clamps on every access, per-output zero-extent branches, and the
brief's mutation/restore and special-value rules across the whole graph.

**Selection rationale:** a missing named pattern is never infeasibility and never a
permission gate. Consider the families, record which fragments matched and which were
freely synthesized, and carry that rationale into the existing brief sections. Uncertain
seam lowering gets an assumption with an early compile probe and a legal fallback, per
routing.md §4. Infeasibility still requires the feasibility.md proof standard.
