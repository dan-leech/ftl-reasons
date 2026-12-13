# Reasons

An implementation of Doyle's (1979) Truth Maintenance System. Tracks beliefs as nodes in a dependency network with automatic retraction cascades and restoration.

## Core Ideas

A **node** is a belief with a truth value: IN (believed) or OUT (retracted). Nodes can be **premises** (believed by default) or **derived** (believed because of justifications).

A **justification** is a reason for believing a node. Type SL (Support List) means the node is IN when all its antecedents are IN. A node can have multiple justifications — it's IN if *any* of them are valid.

When a node goes OUT, all dependents whose justifications become invalid go OUT too — this is the **retraction cascade**. When a retracted node comes back IN, dependents are automatically recomputed — **restoration without rederivation**. In the SQLite store (the default) support is **well-founded**: a node is IN only through a chain of valid justifications that ends in premises, so a cycle of justifications never holds itself IN; retracting the premise a cycle rests on takes the whole cycle OUT. The PostgreSQL backend still propagates by iteration and does not give this guarantee. A store written by an earlier version is not relabelled when it is loaded: run `reasons propagate` once on it.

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
  the recorded whole-file hash), that commit is an ancestor of HEAD, and the
  path is not in HEAD's tree. Absence alone (a root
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
  The command calls no model and writes no `model_calls` level, so its 3
  never means a refused model call and its 4 never a level kept from the main
  database file (see Refusing model calls); it runs whatever the level is.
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
restored. A retraction or removal that `sync-agent` brings after the break,
or a merge that takes the file's retracted node, counts as a later
retraction. A command that ends the retraction instead (`assert`,
`add-justification`, `convert-to-premise`, a sync that brings the node IN)
ends the break's claim: the node no longer awaits review, and the next
`check-sources` judges it again. Where the old text cannot be read (no pinned commit, or a commit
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
After a review or a move, paste the new pin and record into the data. Pins,
quotation records and break records travel with `export` and `import-json`,
and with `merge` for a node the store does not hold yet or whose state the
strategy takes from the file (`--strategy theirs`, or `newest` where the
file's node is the newer); a break that arrives that way is reviewed and
restored as in the store that made it. Under `--strategy ours`, `newest`
where the store's node is the newer, and `interactive`, the store's node
stays as it is and the file's break does not arrive; `import-json` skips a
node the store already holds. `import-agent` and `sync-agent` carry the pins
and the quotation records but not the token of a peer's break: the node
arrives retracted and `review-source --pending` lists it, yet `--accept`
re-pins it without restoring it, since that retraction is the peer's to lift.
These commands are SQLite only.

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
| `reasons search QUERY` | Search nodes by the words of their text or ID (case-insensitive): nodes holding all words of the query, else nodes holding some of them, by rank, and stderr says so (see [Search](#search)); OUT nodes are left out unless `--show-out`, and stderr says how many matched |
| `reasons lookup QUERY` | Keyword lookup; nodes whose ID the query names (the ID, or a run of its hyphen- or colon-separated parts) come first; OUT nodes as for `search` |
| `reasons embed` | Compute embedding vectors for nodes with none or a changed text (`--url`, `--model`, `--force`, `--check`, `--status`, `--visible-to`) |
| `reasons similar QUERY` | List nodes nearest in meaning to a query, with scores (`--top N`, `--show-out`, `--format`) |
| `reasons list` | List with filters (`--status`, `--premises`, `--has-dependents`, `--challenged`) |
| `reasons import-beliefs FILE` | Import a beliefs.md registry (auto-detects nogoods.md) |
| `reasons export` | Export network as JSON |
| `reasons export-markdown` | Export as beliefs.md-compatible markdown (`-o FILE` to write) |
| `reasons check-stale` | Check IN nodes for source file hash changes (a node pinned to lines is stale only when those lines' text changed; text found at other lines is reported as MOVED). A pin made before lines hashes existed is checked against the whole file until it has one; `--git` takes it from the pinned commit where that text still stands at the pinned lines, `--upgrade-hashes` from an unchanged file. Binary or non-UTF-8 files are checked whole |
| `reasons check-quotes` | Check that quotations in belief text (`«…»`, `“…”`, `"…"`) stand in the source files; exits 1 on a missing one (`--all`, `--node ID`, `--format json`, `--strict`, `--visible-to`) |
| `reasons check-links` | List justifications whose antecedent or outlist text changed since written (exit 1 if any), and each link with no fingerprint, which is unwatched (exit 3 if no link is suspect but one is unstamped; this command calls no model, so its 3 never means a refused model call) |
| `reasons review-link ID` | Clear suspect links of a node after review (`--index N` for one justification) |
| `reasons stamp-links` | Take missing link fingerprints from current text, which records that text as read (stores written before fingerprints) |
| `reasons stamp-links --from FILE` | Take fingerprints from an earlier export for justifications whose structure is unchanged (stores rebuilt from scratch); never clears a suspect link |
| `reasons pin-lines ID START END` | Pin a node to lines of its source file (refused past the file's end) and store a hash of their text; prints the pin as a command to keep with data. `--lines-hash H [--sha S]` stores a pin from data as given, without reading the file (the hash must be 64 hex characters; a commit not in the repository is kept as unverified, with a warning; a pin without `--sha` on a file in git is warned about, since its moves can only drift) |
| `reasons check-sources` | Judge the pinned lines and source files of IN nodes: pinned text changed (not moved by git's line mapping) or a file under a trusted root whose removal git records breaks a node; text found once elsewhere without a readable pinned commit is DRIFTED (reported, not broken); a source under an untrusted, missing or unregistered root, or a file absent with no such record, is UNRESOLVED and never broken. Report only. Exit codes: 0 all judged and nothing broken, 3 broken, 4 nothing broken but something not judged (unresolved or drifted). `--retract` retracts the broken (dependents follow) and re-pins true moves (`--node ID`, `--repo NAME`, `--format json`) |
| `reasons record-quotes ID` | Record which quotations in a node's text stand in its sources now, or as given from data (`--quote TEXT`, repeatable, or `--none`; a quotation not found now needs `--was-seen`); check-sources breaks a node only on a recorded quotation that is gone. Prints the record as a command to keep with data |
| `reasons review-source ID` | Show a node's pinned text as pinned and as it stands, and the pin a review would take; changes nothing. `--accept` re-pins and restores the node if check-sources retracted it; `--keep-out` records that it no longer holds (`--lines START END`, `--by NAME`, `--note TEXT`; `--pending` lists what awaits review) |
| `reasons compact` | Token-budgeted summary (`--budget N`, `--no-truncate`) |
| `reasons batch FILE` | Run many commands on one store in one process, one JSON array of arguments a line (`-` reads standard input); prints one JSON line a step. See [Batches](#batches) |
| `reasons model-calls refuse\|allow\|status` | Refuse model calls for this store (a level kept in the store itself; `--except-embeddings` refuses language models only), allow them again, or show both switches and the level; a command refused by a switch exits 3, and `refuse`, `allow` and the imports that carry a level (`import-json`, `merge`, `import-agent`, `sync-agent`) exit 4 when the level is written but not yet in the main database file (`check-links` uses 3 for unstamped links, and `check-sources` 3 for a broken ground and 4 for something not judged; neither calls a model or writes a level) |

### Refusing model calls

Commands that send store text to a language model (`ask`, `derive`, `contradictions`, `review-*`, `repair*`, `propose-update`, `verify`, `list-negative`, `classify-defeaters`, and `report`, `report-gated`, `build-wiki` with `--model`) refuse before reading the store when a switch refuses them. They print the reason on stderr and exit with code 3; nothing is sent. The level is read from the store again before every model call, so a level set during a run, from another shell, process or thread, stops the rest of that run: no later call is sent and the command exits with code 3 (a call already sent by another worker of a `--parallel` pool completes). The Python API raises `ModelCallsRefused`, which derives from `BaseException` so that no `except Exception` handler swallows it.

Modes that call no model keep working: `derive --dry-run` and `verify --dry-run`, `list-negative --no-llm`, `ask --no-synth` (without `--dual`), `contradictions --accept`, and `report`, `report-gated`, `build-wiki` without `--model`. The `--dry-run` of `review-beliefs`, `review-premises`, `repair`, `repair-premises`, `repair-smuggled` and the dry run of `classify-defeaters` (its default without `--apply`) do call a model (they only skip writing), so they are refused.

| Switch | Effect |
|--------|--------|
| `REASONS_NO_MODEL` | Set to anything other than empty or `0`: refuses every model call in this environment, embeddings included, for every store |
| `reasons model-calls refuse` | Sets the store's level to `refuse`: every model call on this store is refused, embeddings included, until `reasons model-calls allow` |
| `reasons model-calls refuse --except-embeddings` | Sets the level to `refuse-language-models`: language-model calls are refused, embedding calls go to their configured endpoint |

`embed`, `embed --check` and `similar` send node text (or the query) to an embedding endpoint: they are refused by `REASONS_NO_MODEL` and by `refuse`, and left to run by `refuse --except-embeddings`; the level is read again before every request. `api.embed_nodes`, `api.embed_check` and `api.similar` raise `ModelCallsRefused` likewise unless handed an `embedder` of their own.

Any other value refuses every model call; `status` prints it and says it is not a known level. Only a missing level allows.

In SQLite the level lives in a table of its own, `model_call_refusal`, written and read by single statements, so no save of the network, by this version or by an older one that does not know the table, touches it. In PostgreSQL it is the key `model_calls` of `rms_network_meta`, which no writer clears. After a write the level is checkpointed into the main database file: a copy of the main `.db` file carries it once the command has reported it written, and a copy taken with its `-wal` and `-shm` files beside it always does. When another connection holds the store and keeps the level from reaching the main file, the command says so on stderr and exits with code 4.

`export` writes the level into its metadata. `import-json`, `merge`, and `import-agent` or `sync-agent` from a JSON export raise the store's level to the stricter of its own and the file's (`refuse` over `refuse-language-models` over none; an unknown value counts as `refuse`), before any node of the file is written, and exit with code 4 under the same condition. A markdown beliefs file carries no level. `init --force` makes a new store, without the level.

Limits: a version of `reasons` older than this feature ignores the level. A store file moved, removed or replaced by another file during a run refuses the rest of the run; a file copied over it in place cannot be told from it, and the level of the file now at the path is the one obeyed. The level is read from the file at the store's path, and that file's identity is compared before and after each read, which is how a replaced store is noticed and the call refused; what is not seen is another file standing at the path only while one read opens it, with the store's own file back before the comparison. A run that must not call a model whatever happens to the store's file sets `REASONS_NO_MODEL`. Functions of the Python API that are handed nodes and no store (for example `reasons.review.review_beliefs(nodes)`) consult the environment variable alone, unless called inside a function that was handed the store. Text passed with `--full-sources` or `--sources-db` is governed like the rest of the command: refused when the command is.

### Batches

Every command loads the whole store and every writing command saves it
whole, so a caller that issues many commands against one store spends most
of its time loading and saving. `reasons --db STORE batch FILE` runs the
commands of FILE, one JSON array of arguments a line, in one process:

```
["add", "a", "Premise A", "--source", "repo/doc.md"]
["add", "b", "Derived B", "--sl", "a"]
["tag", "b", "topic:x"]
["show", "b"]
```

Wherever a batch stops, the store and what each step printed are what the
steps run so far leave when each runs alone, one process each.

Each step runs through the same dispatch as the command line. Commands
that reach the store only through the network it loads (`add`,
`add-justification`, `remove-justification`, `retract`, `assert`, `nogood`,
`set-metadata`, `add-repo`, `pin-lines`, `hash-sources`, `stamp-links`,
`convert-to-premise`, `challenge`, `defend`, `supersede`, `propagate`,
`review-link`, `backfill-hashes`, `status`, `explain`, `log`, `repos`,
`list-nogoods`, `what-if`, `check-links`, `check-integrity`, `check-stale`,
`record-quotes`, `check-quotes`, `check-sources`; the list is
`cli.BATCH_HELD_COMMANDS`) run under a hold: the first of a run of them
loads the store, every one of them reads and changes that network, and the
run ends with one save. Any other command (`tag`, `untag`, `add-source`,
`show`, `export`, `list`, `model-calls`, the proposal commands and the
rest) first ends the hold, saving what it holds, and then runs exactly as
it runs alone; the next held command loads the store again. So do
`check-sources --retract`, `check-stale` with `--upgrade-hashes` or
`--git`, and `set-metadata` of the key `tags`, `access_tags` or a key that
begins with an underscore. Grouping held commands together makes a batch
faster; an order that alternates them with other commands is as correct
and slower.

A held command is one that leaves the network as a save and a load would
give it back, and that does not change what a save keeps from the file.
What a save and a load derive, and why each held command keeps it:

- A save keeps the rows of `node_tags` it finds (the `tag` command writes
  them) and adds those made from the metadata `tags` and `access_tags`. A
  value replaced between two saves therefore leaves rows that one save would
  not write. No held command replaces either: `access_tags` only grows
  (`add` sets it on a new node, a justification adds those of its
  antecedents), and `set-metadata` of either key runs with no hold open.
- A save keeps the rows of `node_sources` it finds unless the node's own
  source is written again under the same reference. No held command changes
  the source of an existing node (`pin-sources` and the imports do; they
  run with no hold open); `pin-lines` changes the pinned lines of the same
  reference.
- A load drops the retraction mark from a node stored IN. Every held
  command that sets a value goes through the evaluation that sets a
  retracted node OUT, and `set-metadata` of an underscore key runs with no
  hold open.
- A load builds the dependents of every node, the references to nodes not
  yet added and the set of unsettled nodes from the justifications and the
  marks; the held commands keep the three up to date as they change them.
  The list of components an operation left unsettled is cleared by every
  operation that reports it.

Where a batch departs from its steps run alone:

- `network_meta.updated_at` is the time of a save, and a batch saves fewer
  times, so it holds the time of the batch's last save. Every other clock
  value is the time of the step that wrote it (`network_meta.created_at` is
  the time the store was created).
- The numbers of the rows of `justifications`, `propagation_log` and
  `node_sources` are given again at every save, so `add-source` prints a
  smaller row number in a batch than alone.
- The steps a rebuilt hold runs again (see below) write the time of the
  rebuild, later than the time of their first run, in the order alone
  gives; what they printed is what their first run printed.

The equality test of `tests/test_batch.py` compares the held network with
its save and load after every held step, and the store and every step's
output with the same steps run alone.

Standard output is one JSON line a step, `{"step", "command", "held",
"exit", "stdout", "stderr"}`, with what the step printed, and a last line
`{"batch": "done" | "stopped" | "refused", "steps", "run", "failed",
"saves", "holds_rebuilt"}`, with `"refused_step"`, `"node"` and
`"reason"` after a refusal. Every line is ASCII JSON; nothing else is
printed on standard output. A step's output is captured in the encoding and
error mode of the stream it stands for, so a print that fails alone (an
arrow under an ASCII output encoding) fails in the batch at the same call.

The whole file is checked before the first step runs, and the batch is
refused, with nothing run, for a line that is not a JSON array of strings,
a step the command line would not parse, a step that names a store or
another global option (`--db`, `--pg`, `--domain-id`, `--project-id`
before a `--`; the store of every step is the batch's), `init`, `batch`,
`cluster-list` and `deduplicate` (they build a sentence-embedding model),
and every command that can call a model or an embedding endpoint, whatever
its options (the commands of [Refusing model calls](#refusing-model-calls),
`embed` and `similar`). A batch runs on a SQLite store only, and must be
the only writer of its store while it runs: the save that ends a hold
rewrites every table.

A step that exits non-zero stops the batch, after the hold is saved with
what it holds, as the steps before it would have saved it alone; with
`--keep-going` the batch goes on. A step during which a writing command
raised an error leaves the network in a state its process would not have
saved: the hold is dropped, its earlier steps are run again from the store
with their output dropped, and the batch continues from there; if one of
them does not exit as it did the first time, the batch stops with an error
of its own and saves nothing of that hold. `failed` lists the failed steps,
`holds_rebuilt` the holds run again, and the batch exits 1 when a step
failed.

A held step that opens the store's own file or one of its journal files
(`-wal`, `-shm`, `-journal`; compared by real path, so also through a
symbolic link or a repository path), as a node's source for one, is
refused, because the bytes of those files depend on how many times the
store was saved. The hold is rebuilt without the step and saved, the batch
stops whether or not `--keep-going` is given, the last line says
`"refused"`, and the batch exits 3. While a hold is open the batch keeps a
connection on the store open, as a command run alone has the store open
while it reads its sources, so those journal files exist then as they do
alone. Outside a batch nothing of this applies.

`tests/bench_batch.py` times a batch against one process per command.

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

## Search

`reasons search QUERY` matches the words of node IDs and texts through the
SQLite FTS5 index. Words are stemmed (`expire` finds `expires`), a
hyphenated word is matched as a whole, and words of one character and
common words (`the`, `how`, `not`) are dropped from the query, the common
ones only where it has other words.

- The nodes that hold all words of the query are listed, best rank first.
- Where no node holds them all and the query has two or more words, the
  nodes that hold at least one are listed instead, by rank and then by ID:
  a node sharing more of the query's rarer words comes earlier. Stderr then
  says `no node matches all terms of "QUERY"; matched on some of them`;
  standard output has the same format either way.
- Where no word of the query is in the index, the whole query is looked for
  as a substring of IDs and texts.
- `one two|three` searches each alternative between pipes as a query of its
  own and merges the lists by best position; stderr names each alternative
  that matched on some of its terms only.

The match on some terms is the command's. The Python function `api.search`
asks for it with `partial_match="any-term"`, as the command does; its
default, `partial_match="subsets"`, is what the function did before the
command changed and is unchanged: where no node holds all terms of a query
of three or more terms, subsets of the terms are tried, from one term fewer
down to half the terms and at most 50 queries, and the nodes holding all
terms of the first subset that matches anything are returned; a query of
two terms that no node holds together returns nothing. The MCP `search`
tool, `ask` (its beliefs) and `repair` (its candidate premises) call the
function with its default and are unchanged.

Limits:

- The index returns at most 200 matches for one query or one alternative,
  on all terms or on some. The cap is applied before the namespace,
  visibility and tag filters: where more than 200 nodes outside the filter
  hold a term, a filtered search can print `No results found.`, with no
  line on stderr, although a node inside the filter holds the term too
  (this was so before the match on some terms, which more nodes satisfy and
  which makes it likelier).
- Stderr carries the line on a some-terms match only where one of those
  matches passes the filters (an OUT one counts).
- A match on some terms may share a single common word with the query. The
  rank puts such nodes after those sharing more or rarer words, and the
  line on stderr is the only sign that the matches are of this kind; a
  caller of `api.search` learns it from the `relaxed` list it passes.
- Whether a query is matched on all terms or on some is decided before
  `--show-out`, `--namespace`, `--visible-to` and the tag filters apply: a
  query whose only all-terms match is OUT, in another namespace or not
  visible prints `No results found.` and is not matched on some terms.
- `reasons lookup` has a matching of its own (every word as a substring of
  a node's block; for a query of three or more words, then subsets of them
  down to half) and does not list nodes by some terms as `search` does.
- With PostgreSQL (`--pg`) `search` lists only the nodes whose text holds
  all words of the query or whose ID contains the query, at most 20: there
  is no match on some terms, no alternative between pipes, no substring
  match on texts and no line on stderr.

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

2,444 tests covering propagation, retraction cascades, restoration, multiple justifications, diamond dependencies, nogoods, dependency-directed backtracking, non-monotonic justifications (outlist), dialectical argumentation (challenge/defend), explain traces, SQLite round-trips, beliefs.md import, export-markdown, check-stale, check-quotes, hash-sources, compact, search, and list.

## References

Doyle, J. (1979). A Truth Maintenance System. *Artificial Intelligence*, 12(3), 231–272.
