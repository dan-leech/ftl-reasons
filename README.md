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

## When a source changes

A premise often rests on a few lines of a file. `check-stale` reports when
those lines changed; `check-sources --retract` acts on it. A node pinned to
lines (`pin-lines`) has a broken ground when the text of its lines no longer
stands there and has not moved, or when its source file is gone. The node is
retracted with the evidence, its dependents follow by the normal cascade, and
it stays OUT until someone re-reads it with `review-source`.

- **Moved, drifted or changed.** Where the pinned commit can be read, git's
  line mapping from that commit to the file as it is now (uncommitted edits
  included) decides: a pin whose lines the mapping leaves unchanged, at other
  numbers, has MOVED; a pin any of whose lines it touches has changed, even if
  the same text appears elsewhere. `--retract` re-pins a move at HEAD when the
  file is as committed there, prints the new pin, and also advances the commit
  of a fresh pin to HEAD (only where the file is as committed there), so the
  next mapping spans only the changes since; each advanced pin is printed as a
  `pin-lines` line (ADVANCED) for the data a store is rebuilt from.
  Where the pinned commit cannot be read (no `--sha`, a commit missing from a
  shallow clone, a file outside git), the text is searched for: found once
  elsewhere it has DRIFTED: unverified, since a drift may be a change. It is
  reported with the text now at the old lines and the pin it would take,
  never broken and never re-pinned by itself; `review-source` shows the
  pinned text, the text now at the old lines and the text at the proposed
  lines, and `--accept` takes the pin. Found nowhere or more than once, the
  text has changed. CI that checks pins should fetch
  the pinned history.
- **What counts as a change.** Line endings do not (CRLF is read as LF).
  Trailing spaces and tab-to-space reformatting inside the pinned lines do:
  they change the text. A change just outside the pinned lines is not seen.
- **Gone or unresolved.** Sources resolve only through the store's directory
  and the registered repositories (not the current directory); an absolute
  source's root is its own directory. A root is trusted when one of the
  sources cited under it is there and still agrees with what the store
  recorded: its pinned text stands somewhere in it, or its whole-file hash is
  unchanged, or the root's git repository holds the pinned commit with the
  pinned text. Under a trusted root a file that is not there is gone only
  where git records its removal: its path is a file in the tree of the pinned
  commit (without a pinned commit, of some ancestor of HEAD, and that file has
  the recorded whole-file hash or holds the pinned text), that commit is an
  ancestor of HEAD, and the path is not in HEAD's tree. Absence alone (a root
  outside git, a file deleted but not in a commit, a path the history reachable
  from HEAD never held) is UNRESOLVED, never broken. Under any other
  root (a store copied away from its sources, even beside an unrelated file
  of a cited name; a wrong or missing path; a repository not registered) every
  source is UNRESOLVED: reported, counted apart, never broken. The cost: a
  root outside git, or whose pins carry no readable commit, in which every
  cited file has changed reads as unresolved, not broken, until one of them
  is reviewed or re-pinned; so does a root whose last cited file is removed.
- **Exit codes.** 0: all judged, nothing broken. 3: a ground is broken
  (retracted, with `--retract`). 4: nothing broken, something not judged (a
  source unresolved, or a pin drifted). 1 is an error and 2 a usage error, as for every command. A build
  that retracts and goes on can run `reasons check-sources --retract || [ $? -eq 3 ]`.
- **Quotations.** A quotation in a node's text (`«…»`, `“…”`, `"…"`) breaks
  the node only when it was recorded as found and is no longer found in the
  node's sources. `check-sources --retract`, `review-source --accept` and
  `record-quotes` record the quotations found (beside the pin);
  `record-quotes ID --was-seen --quote TEXT` (or `--none`) takes the record from data.
  A `--quote` not found now is refused unless `--was-seen` says it was found
  at an earlier read (checked against the file at the pinned commit where git
  has it). A quotation never recorded as found (a scare quote, a
  misquotation) is reported as UNVERIFIED and breaks nothing. A recorded
  quotation found in a cited file also makes its root trusted; under an
  untrusted root a node's quotations are not judged, as nothing of it is. A
  recorded quotation that is gone breaks the node whatever its pin says; a pin that
  moved or drifted while every recorded quotation is found is reported as
  such. `review-source --accept` replaces the record with the quotations found
  then: a gone quotation is dropped, meaning the text holds without it.
- **Whole file only.** A node without pinned lines is only reported when its
  file changes: its whole-file hash changes with any edit of the file.

```bash
reasons add parser-strict "The parser rejects unknown keys" --source docs/guide.md
reasons pin-lines parser-strict 3 4
#   PINNED  parser-strict  lines 3-4  sha 1f2e3d4c5b6a
#   data:   reasons pin-lines parser-strict 3 4 --lines-hash 9c1a... --sha 1f2e3d4c5b6a...
reasons add input-safe "Bad input cannot reach the core" --sl parser-strict

# ... docs/guide.md lines 3-4 are edited and committed ...

reasons check-sources            # report only; exits 3
#   BROKEN  parser-strict
#           text of lines 3-4 of docs/guide.md changed
reasons check-sources --retract
# Retracted parser-strict
#   [-] input-safe

reasons explain parser-strict
#   [-] parser-strict: retracted premise
#         text of lines 3-4 of docs/guide.md changed
#           lines hash 9c1a... -> 4b7e...
#         commit seen: 7d8e...; retracted 2026-01-05T10:00:00+00:00
#         awaiting review: reasons review-source parser-strict

reasons review-source --pending  # what awaits review
reasons review-source parser-strict   # shows old and new text; changes nothing
reasons review-source parser-strict --accept --by alice
# REVIEWED  parser-strict  by alice
# Restored parser-strict
#   new pin: reasons pin-lines parser-strict 3 4 --lines-hash 4b7e... --sha 7d8e...

# Or, if the premise no longer holds:
reasons review-source parser-strict --keep-out --by alice --note "unknown keys are ignored now"
```

`--accept` restores a node only when check-sources retracted it and nothing
has retracted it since: each break gives the retraction an id, and any later
retraction (`reasons retract`, even in the same second) replaces it. Such a
node stays OUT with its own reason, and the review says why it was not
restored. Where the old text cannot be read (no pinned commit, or a commit
the repository does not hold), `--accept` asks for `--lines START END`
instead of re-pinning to numbers that may now hold other text.

**A store rebuilt from data.** A store built afresh at every build pins each
node to the file as it is then, so nothing is ever stale. Keep the pin in the
data instead, as `pin-lines`, `check-sources --retract` (for a move) and
`review-source --accept` print it, and apply it when building:

```bash
# build script, run at any commit
reasons init --force
reasons add parser-strict "The parser rejects unknown keys" --source docs/guide.md
reasons pin-lines parser-strict 3 4 --lines-hash 9c1a... --sha 1f2e3d4c5b6a...
reasons add input-safe "Bad input cannot reach the core" --sl parser-strict
reasons check-sources --retract  # lines 3-4 changed since 1f2e3d: parser-strict OUT
```

A quotation record travels the same way: `reasons record-quotes ID --was-seen --quote "..."`
in the build script, as `record-quotes` and `review-source --accept` print it.
After a review or a move, paste the new pin and record into the data. Pins and break
records travel with `export` and `import-json`. These commands are SQLite
only.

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
| `reasons check-stale` | Check IN nodes for source file hash changes (a node pinned to lines is stale only when those lines' text changed; text found at other lines is reported as MOVED). A pin made before lines hashes existed is checked against the whole file until it has one; `--git` takes it from the pinned commit where that text still stands at the pinned lines, `--upgrade-hashes` from an unchanged file. Binary or non-UTF-8 files are checked whole |
| `reasons pin-lines ID START END` | Pin a node to lines of its source file (refused past the file's end) and store a hash of their text; prints the pin as a command to keep with data. `--lines-hash H [--sha S]` stores a pin from data as given, without reading the file (the hash must be 64 hex characters; a commit not in the repository is kept as unverified, with a warning; a pin without `--sha` on a file in git is warned about, since its moves can only drift) |
| `reasons check-quotes` | Check that quotations in belief text (`«…»`, `“…”`, `"…"`) stand in the source files; exits 1 on a missing one (`--all`, `--node ID`, `--format json`, `--strict`, `--visible-to`) |
| `reasons check-sources` | Judge the pinned lines and source files of IN nodes: pinned text changed (not moved by git's line mapping) or a file under a trusted root whose removal git records breaks a node; text found once elsewhere without a readable pinned commit is DRIFTED (reported, not broken); a source under an untrusted, missing or unregistered root, or a file absent with no such record, is UNRESOLVED and never broken. Report only. Exit codes: 0 all judged and nothing broken, 3 broken, 4 nothing broken but something not judged (unresolved or drifted). `--retract` retracts the broken (dependents follow) and re-pins true moves (`--node ID`, `--repo NAME`, `--format json`) |
| `reasons record-quotes ID` | Record which quotations in a node's text stand in its sources now, or as given from data (`--quote TEXT`, repeatable, or `--none`; a quotation not found now needs `--was-seen`); check-sources breaks a node only on a recorded quotation that is gone. Prints the record as a command to keep with data |
| `reasons review-source ID` | Show a node's pinned text as pinned and as it stands, and the pin a review would take; changes nothing. `--accept` re-pins and restores the node if check-sources retracted it; `--keep-out` records that it no longer holds (`--lines START END`, `--by NAME`, `--note TEXT`; `--pending` lists what awaits review) |
| `reasons compact` | Token-budgeted summary (`--budget N`, `--no-truncate`) |

## Tests

```bash
uv run --extra test pytest tests/ -v
```

211 tests covering propagation, retraction cascades, restoration, multiple justifications, diamond dependencies, nogoods, dependency-directed backtracking, non-monotonic justifications (outlist), dialectical argumentation (challenge/defend), explain traces, SQLite round-trips, beliefs.md import, export-markdown, check-stale, hash-sources, compact, search, and list.

## References

Doyle, J. (1979). A Truth Maintenance System. *Artificial Intelligence*, 12(3), 231–272.
