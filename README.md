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

# Check for premises rewritten since a justification was written
# (a premise amended in place stays IN, so nothing is retracted)
reasons check-links
#   SUSPECT  kettle-boils j0 <- boiling-point (antecedent)
# 1 suspect link(s) of 12 checked
reasons review-link kettle-boils   # after re-reading the premise

# A store rebuilt from scratch on every build stamps every link fresh;
# carry the previous build's fingerprints to see what changed between builds.
# Carry once per build, before reviewing: the same export applied again after
# a review-link brings the flag back (it errs toward a flag).
reasons stamp-links --from prev/network.json   # after building the new store
reasons check-links
reasons review-link NODE                       # after reading each flagged premise
reasons export -o network.json                 # the next build carries from this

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
| `reasons assert ID` | End a retraction + cascade restoration (a derived node follows its justifications) |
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
| `reasons search QUERY` | Search nodes by text or ID (case-insensitive); OUT nodes are left out unless `--show-out`, and stderr says how many matched |
| `reasons lookup QUERY` | Keyword lookup; nodes whose ID the query names (the ID, or a run of its hyphen- or colon-separated parts) come first; OUT nodes as for `search` |
| `reasons embed` | Compute embedding vectors for nodes with none or a changed text (`--url`, `--model`, `--force`, `--check`, `--status`, `--visible-to`) |
| `reasons similar QUERY` | List nodes nearest in meaning to a query, with scores (`--top N`, `--show-out`, `--format`) |
| `reasons list` | List with filters (`--status`, `--premises`, `--has-dependents`, `--challenged`) |
| `reasons import-beliefs FILE` | Import a beliefs.md registry (auto-detects nogoods.md) |
| `reasons export` | Export network as JSON |
| `reasons export-markdown` | Export as beliefs.md-compatible markdown (`-o FILE` to write) |
| `reasons check-stale` | Check IN nodes for source file hash changes (a node pinned to lines is stale only when those lines' text changed; text found at other lines is reported as MOVED). A pin made before lines hashes existed is checked against the whole file until it has one; `--git` takes it from the pinned commit where that text still stands at the pinned lines, `--upgrade-hashes` from an unchanged file. Binary or non-UTF-8 files are checked whole |
| `reasons check-quotes` | Check that quotations in belief text (`«…»`, `“…”`, `"…"`) stand in the source files; exits 1 on a missing one (`--all`, `--node ID`, `--format json`, `--strict`, `--visible-to`) |
| `reasons check-links` | List justifications whose antecedent or outlist text changed since written (exit 1 if any), and each link with no fingerprint, which is unwatched (exit 3 if no link is suspect but one is unstamped) |
| `reasons review-link ID` | Clear suspect links of a node after review (`--index N` for one justification) |
| `reasons stamp-links` | Take missing link fingerprints from current text, which records that text as read (stores written before fingerprints) |
| `reasons stamp-links --from FILE` | Take fingerprints from an earlier export for justifications whose structure is unchanged (stores rebuilt from scratch); never clears a suspect link |
| `reasons pin-lines ID START END` | Pin a node to lines of its source file (refused past the file's end) and store a hash of their text |
| `reasons compact` | Token-budgeted summary (`--budget N`, `--no-truncate`) |

## Suspect links and older versions

A version of `reasons` from before link fingerprints opens a store written
by this one and writes to it without error, but it rewrites every
justification without its fingerprints: after any write by such a version
every link of the store is unstamped, flags included, and a premise
rewritten before that write is no longer seen. `reasons check-links` then
lists every link as `UNSTAMPED` and exits 3. `reasons stamp-links` without
`--from` would record the present text of each target as read, so it is not
the remedy here; `reasons stamp-links --from FILE`, with an export this
version took before the older version wrote the store, restores the
fingerprints that export held, flags included, for each justification whose
structure is unchanged. The older version's write cannot be prevented from
this side.

## Semantic search

`reasons search` matches words. `reasons similar` ranks nodes by the cosine
of embedding vectors, taken from any OpenAI-compatible endpoint
(`POST {url}/v1/embeddings`), such as a local llama.cpp server started with
`--embeddings`. No extra dependency is needed.

```bash
export REASONS_EMBED_URL=http://localhost:8080
export REASONS_EMBED_MODEL=my-embedding-model
reasons embed                      # vectors for new nodes and changed texts only
reasons similar "how is the cache invalidated" --top 5
# Models trained with an instruction before the query:
reasons similar "cache invalidation" --query-prefix "query: "
```

Some local servers have returned altered vectors for the items of a
multi-input request and for concurrent requests (seen with one llama.cpp build
run with more than one slot, not with a later one), which makes every
similarity wrong without an error. So `embed` sends one text per request, in sequence, by
default; a larger `--batch-size` first checks that each text embedded alone and
in a batch gives the same vector, and stops if not. `reasons embed --check` runs
that check alone. Vectors are L2-normalised before they are stored, and a
model whose vectors change dimension under the same name is an error in both
`embed` and `similar`; embed it under another `--model` name.

`embed` sends the text of every node it embeds to the endpoint, OUT and
access-tagged nodes included by default. Where the endpoint is not on the
machine, `--status IN` and `--visible-to TAG,TAG` limit what is sent.

Vectors are stored in the database per node and model, with the hash of the
text they were computed from; `similar` reports nodes whose vector is missing
or stale and ranks them only after `reasons embed` (or with `--embed-missing`).
SQLite only.

A similarity score is a hint for a reader: two beliefs that read alike may
say opposite things, and two that read differently may say the same. It is
no ground to merge, retract or justify a belief; that takes a reader, or
the network's own justifications and nogoods.

## Tests

```bash
uv run --extra test pytest tests/ -v
```

211 tests covering propagation, retraction cascades, restoration, multiple justifications, diamond dependencies, nogoods, dependency-directed backtracking, non-monotonic justifications (outlist), dialectical argumentation (challenge/defend), explain traces, SQLite round-trips, beliefs.md import, export-markdown, check-stale, hash-sources, compact, search, and list.

## References

Doyle, J. (1979). A Truth Maintenance System. *Artificial Intelligence*, 12(3), 231–272.
