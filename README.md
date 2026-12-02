# Reasons

An implementation of Doyle's (1979) Truth Maintenance System. Tracks beliefs as nodes in a dependency network with automatic retraction cascades and restoration.

## Core Ideas

A **node** is a belief with a truth value: IN (believed) or OUT (retracted). Nodes can be **premises** (believed by default) or **derived** (believed because of justifications).

A **justification** is a reason for believing a node. Type SL (Support List) means the node is IN when all its antecedents are IN. A node can have multiple justifications — it's IN if *any* of them are valid.

When a node goes OUT, all dependents whose justifications become invalid go OUT too — this is the **retraction cascade**. When a retracted node comes back IN, dependents are automatically recomputed — **restoration without rederivation**.

A **nogood** records a contradiction: a set of nodes that cannot all be IN simultaneously. When a nogood is detected, the system uses **dependency-directed backtracking** to trace backward through the justification graph and retract the responsible *premise* with minimal disruption — not an arbitrary node.

Justifications support **non-monotonic reasoning** via the **outlist**: "believe X unless Y is believed." A justification is valid when all inlist nodes are IN *and* all outlist nodes are OUT. This enables default reasoning and **dialectical argumentation** — beliefs can be formally challenged and defended.

## Install

```bash
pip install ftl-reasons
```

Or with uv:

```bash
uv tool install ftl-reasons
```

Or run without installing:

```bash
uvx ftl-reasons <command>
```

## Usage

```bash
# Initialize database
reasons init

# Add premises
reasons add source-uses-langgraph "Source code uses LangGraph" --source "agents-python:src/graph.py"
reasons add graph-has-cycles "Graph contains cycles"

# Add derived nodes with SL justifications
reasons add topology-is-static "Graph topology is static" --sl source-uses-langgraph --label "observed from source"
reasons add no-runtime-modification "No runtime graph modification" --sl topology-is-static

# See what's believed
reasons status
#   [+] graph-has-cycles: Graph contains cycles  (premise)
#   [+] no-runtime-modification: No runtime graph modification  (1 justification)
#   [+] source-uses-langgraph: Source code uses LangGraph  (premise)
#   [+] topology-is-static: Graph topology is static  (1 justification)
#
# 4/4 IN

# Retract a premise — cascade propagates
reasons retract source-uses-langgraph
# Retracted: source-uses-langgraph, topology-is-static, no-runtime-modification

reasons status
#   [+] graph-has-cycles: Graph contains cycles  (premise)
#   [-] no-runtime-modification: No runtime graph modification  (1 justification)
#   [-] source-uses-langgraph: Source code uses LangGraph  (premise)
#   [-] topology-is-static: Graph topology is static  (1 justification)
#
# 1/4 IN

# Restore — dependents come back automatically
reasons assert source-uses-langgraph
# Asserted: source-uses-langgraph, topology-is-static, no-runtime-modification

# Record a contradiction
reasons add graph-is-dynamic "Graph is dynamically modified"
reasons nogood topology-is-static graph-is-dynamic
# Recorded nogood-001: topology-is-static, graph-is-dynamic
# Retracted: graph-is-dynamic

# Explain why a node is IN or OUT
reasons explain no-runtime-modification
#   [+] no-runtime-modification: SL justification valid — antecedents: topology-is-static
#   [+] topology-is-static: SL justification valid — antecedents: source-uses-langgraph [observed from source]
#   [+] source-uses-langgraph: premise

# Show node details
reasons show topology-is-static

# View propagation history
reasons log

# Export as JSON
reasons export

# Import from a beliefs CLI registry
reasons import-beliefs ~/git/physics-pi-meta/beliefs.md
# Imported 39 claims (2 retracted)
# Imported 8 nogoods

# nogoods.md is auto-detected next to beliefs.md, or specify explicitly:
reasons import-beliefs ~/git/physics-pi-meta/beliefs.md --nogoods ~/git/physics-pi-meta/nogoods.md

# After import, cascading works on the imported dependency graph:
reasons retract beliefs-improve-accuracy
# Retracted: beliefs-improve-accuracy, engineering-intuition-unreliable, beliefs-beat-expert-prompting, ...

# Search for nodes
reasons search "tool-use"
#   [+] tool-use-calibration-determines-benefit: Whether beliefs help a model...  (5 dependents)
#   [+] tool-deference-failure-mode: Models with poor tool-use calibration...
# 7 results

# List premises (foundations of the argument)
reasons list --premises
# List nodes that others depend on
reasons list --has-dependents
# List only OUT nodes
reasons list --status OUT

# Export as readable markdown
reasons export-markdown -o beliefs.md

# Check for source file changes
reasons check-stale
# 5 fresh, 14 STALE (of 19 checked)

# Token-budgeted summary for context injection
reasons compact --budget 500

# Non-monotonic reasoning: believe X unless Y
reasons add default-approx "Newtonian approximation holds" --unless strong-field
reasons assert strong-field  # default-approx goes OUT automatically
reasons retract strong-field  # default-approx restored

# Backfill source hashes
reasons hash-sources
# 26 backfilled

# Trace assumptions — what premises does a conclusion rest on?
reasons trace no-single-best-configuration
# no-single-best-configuration rests on 1 premise(s):
#   [+] beliefs-improve-accuracy  (7 dependents)

# Challenge a belief — target goes OUT
reasons challenge velocity-constraint "Not derived — postulated"
# Challenged velocity-constraint with challenge-velocity-constraint
# Changed: velocity-constraint, acoustic-metric-schwarzschild, ...

# Defend against a challenge — target restored
reasons defend velocity-constraint challenge-velocity-constraint \
  "Follows from variational principle on elastic medium"
# Defended velocity-constraint with defense-challenge-velocity-constraint
# Changed: challenge-velocity-constraint, velocity-constraint, ...

# List challenged nodes
reasons list --challenged
```

## Commands

| Command | Description |
|---------|-------------|
| `reasons init` | Create reasons.db |
| `reasons add ID "text"` | Add a premise |
| `reasons add ID "text" --sl a,b` | Add with SL justification (all antecedents must be IN) |
| `reasons add ID "text" --sl a --unless y` | Add with outlist (must be OUT for justification to hold) |
| `reasons add ID "text" --cp a,b` | Add with CP justification (assumptions must be consistent) |
| `reasons retract ID` | Mark OUT + cascade to dependents |
| `reasons assert ID` | Mark IN + cascade restoration |
| `reasons status` | Show all nodes with truth values |
| `reasons show ID` | Show node details, justifications, dependents |
| `reasons explain ID` | Trace why a node is IN or OUT |
| `reasons challenge ID "reason"` | Challenge a node — target goes OUT |
| `reasons defend TARGET CHALLENGE "reason"` | Defend against a challenge — target restored |
| `reasons nogood A B ...` | Record contradiction, backtrack to responsible premise |
| `reasons trace ID` | Trace backward to find all premises a node rests on |
| `reasons hash-sources` | Backfill source hashes for unhashed nodes (`--force` to re-hash all) |
| `reasons propagate` | Recompute all truth values |
| `reasons log` | Show propagation audit trail |
| `reasons search QUERY` | Search nodes by text or ID (case-insensitive) |
| `reasons list` | List with filters (`--status`, `--premises`, `--has-dependents`, `--challenged`) |
| `reasons import-beliefs FILE` | Import a beliefs.md registry (auto-detects nogoods.md) |
| `reasons export` | Export network as JSON |
| `reasons export-markdown` | Export as beliefs.md-compatible markdown (`-o FILE` to write) |
| `reasons check-stale` | Check IN nodes for source file hash changes |
| `reasons compact` | Token-budgeted summary (`--budget N`, `--no-truncate`) |
| `reasons model-calls refuse\|allow\|status` | Refuse model calls for this store (a level kept in the store itself; `--except-embeddings` refuses language models only), allow them again, or show both switches and the level |

### Refusing model calls

Commands that send store text to a language model (`ask`, `derive`, `contradictions`, `review-*`, `repair*`, `propose-update`, `verify`, `list-negative`, `classify-defeaters`, and `report`, `report-gated`, `build-wiki` with `--model`) refuse before reading the store when a switch refuses them. They print the reason on stderr and exit with code 3; nothing is sent. The level is read from the store again before every model call, so a level set during a run, from another shell, process or thread, stops the rest of that run: no later call is sent and the command exits with code 3 (a call already sent by another worker of a `--parallel` pool completes). The Python API raises `ModelCallsRefused`, which derives from `BaseException` so that no `except Exception` handler swallows it.

Modes that call no model keep working: `derive --dry-run` and `verify --dry-run`, `list-negative --no-llm`, `ask --no-synth` (without `--dual`), `contradictions --accept`, and `report`, `report-gated`, `build-wiki` without `--model`. The `--dry-run` of `review-beliefs`, `review-premises`, `repair`, `repair-premises`, `repair-smuggled` and the dry run of `classify-defeaters` (its default without `--apply`) do call a model (they only skip writing), so they are refused.

| Switch | Effect |
|--------|--------|
| `REASONS_NO_MODEL` | Set to anything other than empty or `0`: refuses every model call in this environment, embeddings included, for every store |
| `reasons model-calls refuse` | Sets the store's level to `refuse`: every model call on this store is refused, embeddings included, until `reasons model-calls allow` |
| `reasons model-calls refuse --except-embeddings` | Sets the level to `refuse-language-models`: language-model calls are refused, embedding calls go to their configured endpoint |

Any other value refuses every model call; `status` prints it and says it is not a known level. Only a missing level allows.

In SQLite the level lives in a table of its own, `model_call_refusal`, written and read by single statements, so no save of the network, by this version or by an older one that does not know the table, touches it. In PostgreSQL it is the key `model_calls` of `rms_network_meta`, which no writer clears. After a write the level is checkpointed into the main database file: a copy of the main `.db` file carries it once the command has reported it written, and a copy taken with its `-wal` and `-shm` files beside it always does. When another connection holds the store and keeps the level from reaching the main file, the command says so on stderr and exits with code 4.

`export` writes the level into its metadata. `import-json`, `merge`, and `import-agent` or `sync-agent` from a JSON export raise the store's level to the stricter of its own and the file's (`refuse` over `refuse-language-models` over none; an unknown value counts as `refuse`), before any node of the file is written, and exit with code 4 under the same condition. A markdown beliefs file carries no level. `init --force` makes a new store, without the level.

Limits: a version of `reasons` older than this feature ignores the level. A store file moved, removed or replaced by another file during a run refuses the rest of the run; a file copied over it in place cannot be told from it, and the level of the file now at the path is the one obeyed. Functions of the Python API that are handed nodes and no store (for example `reasons.review.review_beliefs(nodes)`) consult the environment variable alone, unless called inside a function that was handed the store. Text passed with `--full-sources` or `--sources-db` is governed like the rest of the command: refused when the command is.

## Tests

```bash
uv run --extra test pytest tests/ -v
```

211 tests covering propagation, retraction cascades, restoration, multiple justifications, diamond dependencies, nogoods, dependency-directed backtracking, non-monotonic justifications (outlist), dialectical argumentation (challenge/defend), explain traces, SQLite round-trips, beliefs.md import, export-markdown, check-stale, hash-sources, compact, search, and list.

## References

Doyle, J. (1979). A Truth Maintenance System. *Artificial Intelligence*, 12(3), 231–272.
