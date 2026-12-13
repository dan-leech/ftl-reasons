"""Dependency network with automatic truth value propagation.

Implements Doyle's (1979) TMS algorithm:
- Nodes have justifications (SL or CP)
- Truth values propagate automatically through the dependency graph
- Retraction cascades: when a node goes OUT, dependents are recomputed
- Restoration: when a node comes back IN, dependents are recomputed
- Retracted nodes stay in the network (enables restoration without rederivation)
- Support is well-founded: a node is IN only through a chain of valid
  justifications that ends in premises, never through a cycle that holds
  itself IN (see the propagation section of Network)
"""

import copy as _copy
from collections import deque
from datetime import datetime, timezone

from . import Node, Justification, Nogood


# Values _copied shares, being immutable, and classes it copies by their
# attributes; anything else it gives to copy.deepcopy.
_ATOMS = frozenset({str, int, float, bool, type(None)})
_RECORDS = frozenset({Node, Justification, Nogood})


def _copied(value):
    """A copy of value built as copy.deepcopy builds it, without its memo.

    The same new objects in the same order: a list or dict filled in order,
    a set built from a list of its elements, a record (Node, Justification,
    Nogood) as a new instance whose attributes are copies of value's, in
    their order. Unlike copy.deepcopy, an object reachable twice is copied
    twice; tests/test_propagation_property.py compares the pickles of
    both copies, which keep any such sharing, at every what-if step of the
    property families and after a supersede with a text.
    """
    kind = type(value)
    if kind in _ATOMS:
        return value
    atoms = _ATOMS
    if kind is list:
        return [v if type(v) in atoms else _copied(v) for v in value]
    if kind is dict:
        return {k if type(k) in atoms else _copied(k): v if type(v) in atoms else _copied(v)
                for k, v in value.items()}
    if kind is set:
        return set([v if type(v) in atoms else _copied(v) for v in value])
    if kind is tuple:
        return tuple(v if type(v) in atoms else _copied(v) for v in value)
    if kind in _RECORDS:
        record = object.__new__(kind)
        record.__dict__.update({k: v if type(v) in atoms else _copied(v)
                                for k, v in value.__dict__.items()})
        return record
    return _copy.deepcopy(value)


class Network:
    """The dependency network — core data structure of the RMS."""

    def __init__(self):
        self.nodes: dict[str, Node] = {}
        self.nogoods: list[Nogood] = []
        self.repos: dict[str, str] = {}  # name → path mapping
        self.log: list[dict] = []  # propagation audit trail
        self.meta: dict[str, str] = {}  # schema_version, project_name, etc.
        # Nodes left without a consistent value by the last operation, one list
        # per strongly connected component (see _label_component): unsettled,
        # where the component has no admissible labelling given the values it
        # rests on outside it (a different labelling of a component upstream
        # may give it one, so the whole network can still have one);
        # undecided, where the search for one stopped at SEARCH_BOUND.
        self.unsettled: list[list[str]] = []
        self.undecided: list[list[str]] = []
        # Values the work-list reached before it handed over to _relabel; the
        # search tries them first.
        self._reached: dict[str, str] = {}
        # Ids referenced by some justification before a node of that id exists,
        # mapped to the nodes that reference them; built on first use.
        self._pending_refs: dict[str, set[str]] | None = None
        # Nodes marked unsettled; built on first use from the marks.
        self._unsettled_ids: set[str] | None = None
        # Nodes on a cycle of antecedent references or resting on one through
        # antecedents (_cycle_reach), and a topological order of the others;
        # built on first use, kept by the edits that add antecedent
        # references where they can, and dropped where they cannot.
        self._cycle_reach_ids: set[str] | None = None
        self._acyclic_order: dict[str, int] = {}
        # Expansions of _prove_founded so far, and what proofs without the
        # set may still spend before it is built (_unfounded_among); None
        # until the first such proof after the set was dropped.
        self._proof_expansions = 0
        self._proof_budget: int | None = None

    def copy(self) -> "Network":
        """A copy that shares no mutable object with this network.

        What copy.deepcopy(self) gives, built by _copied: every node,
        justification and container new, the kept engine state (cycle set,
        order, unsettled marks, reached values) with them, strings and
        numbers shared. 17 ms on the 5648 nodes of the map store against 53
        ms for copy.deepcopy, which spends the rest on its memo. Nothing of
        self is written.
        """
        clone = object.__new__(type(self))
        clone.__dict__.update({k: _copied(v) for k, v in self.__dict__.items()})
        return clone

    def _rebuild_dependents(self) -> None:
        """Rebuild the dependents reverse index from justifications.

        This is the single canonical implementation. All other rebuild
        call sites should delegate here.
        """
        self._pending_refs = None
        self._unsettled_ids = None
        self._cycle_reach_ids = None
        self._proof_budget = None
        for node in self.nodes.values():
            node.dependents = set()
        for node in self.nodes.values():
            for j in node.justifications:
                for ant_id in j.antecedents:
                    if ant_id in self.nodes:
                        self.nodes[ant_id].dependents.add(node.id)
                for out_id in j.outlist:
                    if out_id in self.nodes:
                        self.nodes[out_id].dependents.add(node.id)

    def verify_dependents(self) -> list[str]:
        """Compare live dependents index against what justifications imply.

        Returns a list of error strings. Empty list means consistent.
        """
        expected: dict[str, set[str]] = {nid: set() for nid in self.nodes}
        for node in self.nodes.values():
            for j in node.justifications:
                for ant_id in j.antecedents:
                    if ant_id in self.nodes:
                        expected[ant_id].add(node.id)
                for out_id in j.outlist:
                    if out_id in self.nodes:
                        expected[out_id].add(node.id)

        errors = []
        for nid in self.nodes:
            live = self.nodes[nid].dependents
            exp = expected.get(nid, set())
            extras = live - exp
            missing = exp - live
            if extras:
                errors.append(f"{nid}: extra dependents {extras}")
            if missing:
                errors.append(f"{nid}: missing dependents {missing}")
        return errors

    def add_node(
        self,
        id: str,
        text: str,
        justifications: list[Justification] | None = None,
        source: str = "",
        source_url: str = "",
        source_hash: str = "",
        date: str = "",
        metadata: dict | None = None,
        created_at: str = "",
        updated_at: str = "",
        reviewed_at: str = "",
        verified_at: str = "",
        retracted_at: str = "",
        stamp: bool = True,
    ) -> Node:
        """Add a node to the network and propagate.

        If no justifications are provided, the node is a premise (IN by default).
        If justifications are provided, truth value is computed from them.
        Nodes added earlier whose justifications name this id are evaluated
        again now that it exists.

        A justification naming the node in its own outlist is accepted here,
        because every import goes through this method and must read back what
        an earlier version wrote; it is logged as a warning, and the node is
        labelled by the rule for a cycle through an outlist. The commands that
        create nodes (api.add_node) refuse it.

        The node's own links are stamped from the present text of their
        targets; with stamp=False they are left for the caller to stamp
        (a merge stamps them once every text it changes is in place).
        """
        if id in self.nodes:
            raise ValueError(f"Node '{id}' already exists")
        self.unsettled, self.undecided = [], []

        if not created_at:
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            created_at = now
            updated_at = now

        node = Node(
            id=id,
            text=text,
            justifications=justifications or [],
            source=source,
            source_url=source_url,
            source_hash=source_hash,
            date=date,
            metadata=metadata or {},
            created_at=created_at,
            updated_at=updated_at,
            reviewed_at=reviewed_at,
            verified_at=verified_at,
            retracted_at=retracted_at,
        )
        self._insert_node(node, None, stamp)
        return node

    def _insert_node(self, node: Node, initial: dict[str, str] | None,
                     stamp: bool = True) -> None:
        """Put a new node into the network, take the value its
        justifications give, and propagate to the nodes that named its id
        before it existed, recording in initial (when given) the value each
        node had before it changed. stamp as in add_node."""
        id = node.id
        pending = self._pending_references()
        self.nodes[id] = node

        # Register as dependent of antecedents (inlist) and outlist nodes.
        # Both can affect this node's truth value when they change. A
        # reference to an id not yet created waits in the pending index.
        for j in node.justifications:
            for ref in (*j.antecedents, *j.outlist):
                if ref in self.nodes:
                    self.nodes[ref].dependents.add(id)
                else:
                    pending.setdefault(ref, set()).add(id)
        referrers = self._arrive(node, pending)

        if stamp:
            for j in node.justifications:
                self._stamp_links(j)
        reach = self._cycle_reach_ids
        if reach is not None:
            antecedents = {a for j in node.justifications for a in j.antecedents}
            if id in antecedents or not antecedents.isdisjoint(reach):
                self._join_cycle_reach(id)
            else:
                # Last in the order; a node that named it before it existed
                # and is ordered before it is moved after it, unless it rests
                # on it, which closes a cycle.
                self._acyclic_order[id] = len(self._acyclic_order)
                if not all(self._order_antecedent_edge(id, r)
                           for r in sorted(node.dependents)
                           if r not in reach and any(
                               id in j.antecedents for j in self.nodes[r].justifications)):
                    self._join_cycle_reach(id)

        # Compute Merkle hashes
        if not node.text_hash:
            from .merkle import compute_text_hash, compute_content_hash
            node.text_hash = compute_text_hash(node.text)
            for j in node.justifications:
                if not j.content_hash:
                    j.content_hash = compute_content_hash(node, j, self)

        self._inherit_access_tags(node)

        # Compute initial truth value. A node created with the retraction
        # mark (an import of an export written before 2026-04-18, which kept
        # the mark inside the metadata) is retracted: OUT, with a time.
        if node.metadata.get("_retracted"):
            self._mark_retracted(node)
            node.truth_value = "OUT"
        elif node.justifications:
            # A justification naming the node itself among its antecedents
            # gives it no support: it is evaluated as OUT first.
            node.truth_value = "OUT"
            node.truth_value = self._compute_truth(node)
        else:
            # Premise — IN by default
            node.truth_value = "IN"

        self._log("add", id, node.truth_value)
        if any(id in j.outlist for j in node.justifications):
            self._log("warn", id, "node is in the outlist of its own justification")
        if node.dependents:
            # Nodes that named this id rest on it now; one of them may lie on
            # a component left without a labelling, which may now have one.
            # Before it existed the node counted as OUT.
            self._propagate(id, initial, before="OUT", relabel=bool(self._unsettled_marks()))

    def _arrive(self, node: Node, pending: dict[str, set[str]]) -> list[str]:
        """Register the nodes that named node.id before it existed.

        The single arrival path of a node (_insert_node, which add_node and
        challenge take): each node
        waiting in the pending index (built before the node was inserted)
        for this id becomes its dependent, and its links to this id take
        the fingerprint of the arriving text. _stamp_links fills only a
        missing fingerprint, so a link that already holds one (an import
        that carries it) keeps it and a flag is never cleared. Returns the
        referrers; the caller evaluates them.
        """
        referrers = []
        for referrer in sorted(pending.pop(node.id, ())):
            if referrer not in self.nodes:
                continue
            naming = [j for j in self.nodes[referrer].justifications
                      if node.id in j.antecedents or node.id in j.outlist]
            if not naming:
                continue
            node.dependents.add(referrer)
            for j in naming:
                self._stamp_links(j, only=node.id)
            referrers.append(referrer)
        return referrers

    def retract(self, node_id: str, reason: str = "", token: str = "") -> list[str]:
        """Mark a node OUT and propagate the retraction cascade.

        Args:
            node_id: Node to retract
            reason: Why this node is being retracted (stored in metadata,
                also when the node is already OUT)
            token: Names this retraction, so that restore() can undo it and
                only it (stored as metadata ``retract_token``). Every
                retraction replaces the token, so a later one, made in the
                same second too, keeps restore() from undoing it.

        Returns list of all node IDs whose truth value changed.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        node = self.nodes[node_id]
        self.unsettled, self.undecided = [], []
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        old_value = node.truth_value
        if token:
            node.metadata["retract_token"] = token
        else:
            node.metadata.pop("retract_token", None)
        node.metadata["_retracted"] = True
        node.retracted_at = now
        node.updated_at = now
        if reason:
            node.metadata["retract_reason"] = reason
        if old_value == "IN":
            node.truth_value = "OUT"
            self._log("retract", node_id, reason or "OUT")
        return self._settle(node_id, old_value)

    def assert_node(self, node_id: str) -> list[str]:
        """End a node's retraction and propagate restoration.

        A premise becomes IN. A derived node takes the value its
        justifications give: IN where one of them is valid, OUT otherwise,
        and then it comes IN by itself once one becomes valid.

        Returns list of all node IDs whose truth value changed.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        node = self.nodes[node_id]
        self.unsettled, self.undecided = [], []
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if node.metadata.get("_retracted"):
            self._clear_retraction(node)
            node.updated_at = now
        old_value = node.truth_value
        new_value = self._evaluate(node)
        if old_value != new_value:
            node.truth_value = new_value
            node.retracted_at = ""
            node.updated_at = now
            self._log("assert", node_id, new_value)
        return self._settle(node_id, old_value)

    @staticmethod
    def _mark_retracted(node: Node) -> None:
        """Set a node's retraction mark with a retraction time.

        The mark and the time are set and cleared together: export and
        import read a retraction from them, so a mark without a time would
        not survive a round trip. A time already set is kept. Changes no
        truth value.
        """
        node.metadata["_retracted"] = True
        if not node.retracted_at:
            node.retracted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _clear_retraction(node: Node) -> None:
        """End a node's retraction: every command that ends one ends it here.

        The mark and its time are cleared together, and with them what
        named the retraction: the token (see retract), and the claim of a
        break record still awaiting review (metadata ``source_break``,
        written by check-sources --retract), which is closed as ended,
        since no review can lift a retraction that is gone.
        """
        node.metadata.pop("_retracted", None)
        node.metadata.pop("retract_token", None)
        node.retracted_at = ""
        record = node.metadata.get("source_break")
        if isinstance(record, dict) and record.get("status") == "awaiting_review":
            node.metadata["source_break"] = {
                **record, "status": "ended",
                "ended_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    def restore(self, node_id: str, token: str) -> list[str]:
        """Undo the retraction made with token, and only that one.

        Does nothing (returns []) unless the node is retracted and its
        latest retraction carries token (see retract). Otherwise the
        retraction is lifted as assert_node lifts one: the mark, its time
        and the token are cleared together, a premise is IN again, a
        derived node takes the value its justifications give, and the
        edit is settled like any other. Returns the node IDs whose truth
        value changed.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        node = self.nodes[node_id]
        if (not token or not node.metadata.get("_retracted")
                or node.metadata.get("retract_token") != token):
            return []
        self.unsettled, self.undecided = [], []
        self._clear_retraction(node)
        node.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        old_value = node.truth_value
        new_value = self._evaluate(node)
        self._log("restore", node_id, new_value)
        node.truth_value = new_value
        return self._settle(node_id, old_value)

    def record_event(self, action: str, target: str, value: str) -> None:
        """Append an event to the propagation log (shown by `reasons log`)."""
        self._log(action, target, value)

    def _inherit_access_tags(self, node: "Node") -> None:
        """Merge access_tags from all justification antecedents into this node."""
        if not node.justifications:
            return
        inherited = set(node.metadata.get("access_tags", []))
        for j in node.justifications:
            for ant_id in j.antecedents:
                if ant_id in self.nodes:
                    inherited.update(
                        self.nodes[ant_id].metadata.get("access_tags", [])
                    )
        if inherited:
            node.metadata["access_tags"] = sorted(inherited)

    def _propagate_access_tags(self, changed_id: str) -> None:
        """Push access_tags forward to dependents that derive from this node."""
        queue = deque([changed_id])
        visited = {changed_id}
        while queue:
            current_id = queue.popleft()
            current = self.nodes[current_id]
            for dep_id in current.dependents:
                if dep_id in visited or dep_id not in self.nodes:
                    continue
                dep = self.nodes[dep_id]
                old_tags = dep.metadata.get("access_tags", [])
                self._inherit_access_tags(dep)
                new_tags = dep.metadata.get("access_tags", [])
                if old_tags != new_tags:
                    visited.add(dep_id)
                    queue.append(dep_id)

    def trace_access_tags(self, node_id: str) -> list[str]:
        """Return the access_tags of the node and of every node it rests on
        through antecedents, transitively, as one sorted list.

        Walks back through the antecedents of every justification, valid
        or not, collecting the access_tags of each node visited, premises
        and derived nodes alike; outlist nodes are not followed, and an id
        that names no node is skipped.

        Raises KeyError if node_id is not in the network.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        all_tags: set[str] = set()
        visited: set[str] = set()

        def _walk(nid: str) -> None:
            if nid in visited or nid not in self.nodes:
                return
            visited.add(nid)
            node = self.nodes[nid]
            all_tags.update(node.metadata.get("access_tags", []))
            for j in node.justifications:
                for ant_id in j.antecedents:
                    _walk(ant_id)

        _walk(node_id)
        return sorted(all_tags)

    def trace_assumptions(self, node_id: str) -> list[str]:
        """Trace backward through justification chains to find all premises.

        Returns the ids of the premises (nodes with no justifications)
        reached through the antecedents of any of the node's justifications,
        transitively, each once, in the order a depth-first walk meets them.
        These are the assumptions the conclusion rests on.

        Raises KeyError if node_id is not in the network.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        premises = []
        visited = set()

        def _walk(nid: str) -> None:
            if nid in visited or nid not in self.nodes:
                return
            visited.add(nid)
            node = self.nodes[nid]
            if not node.justifications:
                # This is a premise
                if nid not in premises:
                    premises.append(nid)
                return
            # Walk through all justifications' antecedents
            for j in node.justifications:
                for ant_id in j.antecedents:
                    _walk(ant_id)

        _walk(node_id)
        return premises

    def _entrenchment(self, node_id: str) -> int:
        """Compute entrenchment score for a node.

        Higher score = more entrenched = harder to retract.
        Premises (evidence) are more entrenched than derived nodes (speculation).
        Nodes with more dependents are more entrenched (more things break).
        Source-backed nodes are more entrenched than unsourced.

        The score is used by find_culprits to prefer retracting less-entrenched
        nodes (speculative assumptions) over more-entrenched ones (evidence).
        """
        if node_id not in self.nodes:
            return 0
        node = self.nodes[node_id]
        score = 0

        # Premises (no justifications) are evidence — protect them
        if not node.justifications:
            score += 100

        # Source-backed nodes are more trustworthy
        if node.source:
            score += 50
        if node.source_hash:
            score += 25

        # More dependents = more entrenched (more things break if retracted)
        score += len(node.dependents) * 10

        # Metadata-based type scoring
        btype = node.metadata.get("beliefs_type", "").upper()
        type_scores = {
            "AXIOM": 90, "WARNING": 90,
            "OBSERVATION": 80,
            "DERIVED": 40,
            "PREDICTED": 30,
            "NOTE": 10,
        }
        score += type_scores.get(btype, 20)

        return score

    def find_culprits(self, nogood_node_ids: list[str]) -> list[dict]:
        """Find premises that could be retracted to resolve a contradiction.

        For each nogood node, traces back to its premises. Then identifies
        which premises, if retracted, would cause at least one nogood node
        to go OUT (resolving the contradiction).

        Sorted by entrenchment (least entrenched first). This ensures
        evidence/observations are protected and speculative assumptions
        are retracted first.

        Returns:
            [{"premise": str, "would_resolve": list[str], "dependent_count": int, "entrenchment": int}]
        """
        # Collect assumptions for each nogood node
        assumptions_by_node: dict[str, list[str]] = {}
        all_premises: set[str] = set()
        for nid in nogood_node_ids:
            if nid not in self.nodes:
                continue
            node = self.nodes[nid]
            if node.truth_value != "IN":
                continue
            assumptions = self.trace_assumptions(nid)
            assumptions_by_node[nid] = assumptions
            all_premises.update(assumptions)

        # For each premise, check which nogood nodes depend on it
        candidates = []
        for premise_id in all_premises:
            would_resolve = []
            for nid, assumptions in assumptions_by_node.items():
                if premise_id in assumptions:
                    would_resolve.append(nid)
            if would_resolve:
                entrenchment = self._entrenchment(premise_id)
                candidates.append({
                    "premise": premise_id,
                    "would_resolve": would_resolve,
                    "dependent_count": len(self.nodes[premise_id].dependents),
                    "entrenchment": entrenchment,
                })

        # Sort: least entrenched first (retract speculative assumptions first)
        candidates.sort(key=lambda c: (c["entrenchment"], c["premise"]))
        return candidates

    def add_nogood(self, node_ids: list[str]) -> list[str]:
        """Record a contradiction and use dependency-directed backtracking to resolve.

        Traces backward through justification chains to find the premises
        (assumptions) responsible for the contradiction, then retracts the
        premise with the fewest dependents (minimal disruption).

        Returns list of all node IDs whose truth value changed.
        """
        # Verify all nodes exist
        for nid in node_ids:
            if nid not in self.nodes:
                raise KeyError(f"Node '{nid}' not found")
        self.unsettled, self.undecided = [], []

        slug = "-".join(sorted(node_ids))
        nogood_id = f"nogood-{slug}"
        if any(ng.id == nogood_id for ng in self.nogoods):
            suffix = 2
            while any(ng.id == f"{nogood_id}-{suffix}" for ng in self.nogoods):
                suffix += 1
            nogood_id = f"{nogood_id}-{suffix}"
        nogood = Nogood(
            id=nogood_id,
            nodes=list(node_ids),
            discovered=datetime.now().isoformat(timespec="seconds"),
        )
        self.nogoods.append(nogood)
        self._log("nogood", nogood_id, str(node_ids))

        # Check if contradiction is active (all nodes IN)
        all_in = all(self.nodes[nid].truth_value == "IN" for nid in node_ids)
        if not all_in:
            return []

        # Dependency-directed backtracking: find responsible premises
        culprits = self.find_culprits(node_ids)

        if culprits:
            # Retract the premise with fewest dependents
            victim_id = culprits[0]["premise"]
            self._log("backtrack", victim_id, f"culprit for {nogood_id}")
        else:
            # Fallback: retract the nogood node with fewest dependents
            candidates = [(nid, len(self.nodes[nid].dependents)) for nid in node_ids]
            candidates.sort(key=lambda x: x[1])
            victim_id = candidates[0][0]

        return self.retract(victim_id)

    def supersede(self, old_id: str, new_id: str, transitive: bool = False) -> dict:
        """Mark old_id as superseded by new_id using the outlist mechanism.

        Adds new_id to old_id's outlist. When new_id is IN, old_id
        automatically goes OUT. If new_id is later retracted, old_id
        comes back IN — the supersession is reversible.

        With transitive=True, also adds new_id to the outlist of any
        ancestor in the supersession chain (nodes that old_id supersedes,
        transitively). This ensures only the latest version in a chain
        is ever IN.

        Records supersession in both nodes' metadata for display.

        Returns: {"old_id": str, "new_id": str, "changed": list[str]}
        """
        if old_id not in self.nodes:
            raise KeyError(f"Node '{old_id}' not found")
        if new_id not in self.nodes:
            raise KeyError(f"Node '{new_id}' not found")
        if old_id == new_id:
            raise ValueError(f"Node '{old_id}' cannot supersede itself")
        self.unsettled, self.undecided = [], []

        targets = [old_id]
        if transitive:
            queue = [old_id]
            seen = {old_id, new_id}  # new_id never goes into its own outlist
            while queue:
                nid = queue.pop(0)
                for ancestor in self.nodes[nid].metadata.get("supersedes", []):
                    if ancestor not in seen and ancestor in self.nodes:
                        seen.add(ancestor)
                        targets.append(ancestor)
                        queue.append(ancestor)

        initial: dict[str, str] = {}
        for target_id in targets:
            target_node = self.nodes[target_id]

            if target_node.justifications:
                for j in target_node.justifications:
                    if new_id not in j.outlist:
                        j.outlist.append(new_id)
            else:
                target_node.justifications.append(
                    Justification(type="SL", antecedents=[], outlist=[new_id])
                )
            for j in target_node.justifications:
                self._stamp_links(j)

            self.nodes[new_id].dependents.add(target_id)

            target_node.metadata["superseded_by"] = new_id

            old_value = target_node.truth_value
            new_value = self._evaluate(target_node)
            if old_value != new_value:
                target_node.truth_value = new_value
                self._log("supersede", target_id, f"superseded by {new_id}")
            else:
                self._log("supersede", target_id, f"superseded by {new_id} (unchanged)")
            self._settle(target_id, old_value, initial)

        supersedes = self.nodes[new_id].metadata.get("supersedes", [])
        if old_id not in supersedes:
            supersedes.append(old_id)
        self.nodes[new_id].metadata["supersedes"] = supersedes

        return self._with_unsettled(
            {"old_id": old_id, "new_id": new_id, "changed": self._changed_since(initial)})

    def add_justification(self, node_id: str, justification: "Justification") -> dict:
        """Add a justification to an existing node and propagate.

        The node is registered as a dependent of every antecedent and
        outlist node already in the network; the justification is appended,
        its missing link fingerprints are taken from the current text of
        those nodes, and its content_hash is computed if empty. Access tags
        are inherited from the antecedents and pushed to dependents.

        A new reason to believe a retracted node ends its retraction: the
        node takes the value its justifications give.

        A premise given a justification becomes a derived node: it is IN
        only while the justification is valid and founded, so a premise
        given a justification that rests on itself goes OUT with what
        rests on it.

        A justification with the node in its own outlist is refused
        (ValueError). Nodes left without a consistent value (a cycle
        through an outlist with no labelling) are listed under "unsettled"
        in the result.

        Args:
            node_id: id of the node to justify
            justification: the justification to append (mutated in place:
                link_hashes and content_hash are filled)

        Raises KeyError if node_id is not in the network.

        Returns: {"node_id": str, "old_truth_value": str,
                  "new_truth_value": str, "changed": list[str]} where
            changed lists the nodes whose truth value the operation
            changed, node_id first when its own value changed; it is empty
            when no value changed.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        self._refuse_own_outlist(node_id, justification)
        self.unsettled, self.undecided = [], []

        node = self.nodes[node_id]
        old_value = node.truth_value
        # An IN premise loses the support of being a premise.
        was_premise = (not node.justifications and old_value == "IN"
                       and not node.metadata.get("_retracted"))

        pending = self._pending_references()
        for ref in (*justification.antecedents, *justification.outlist):
            if ref in self.nodes:
                self.nodes[ref].dependents.add(node_id)
            else:
                pending.setdefault(ref, set()).add(node_id)
        reach = self._cycle_reach_ids
        if reach is not None and node_id not in reach:
            # With node_id in the set, every node on a new cycle through it
            # rests on it and is in the set already. Otherwise an antecedent
            # in the set joins node_id and what rests on it to the set; one
            # before node_id in the order leaves the order topological; one
            # after it may close a cycle, and the set is computed again when
            # needed.
            antecedents = [a for a in justification.antecedents if a in self.nodes]
            if any(a in reach for a in antecedents) or not all(
                    self._order_antecedent_edge(a, node_id) for a in antecedents):
                self._join_cycle_reach(node_id)

        node.justifications.append(justification)
        self._stamp_links(justification)

        if not justification.content_hash:
            from .merkle import compute_content_hash
            if not node.text_hash:
                from .merkle import compute_text_hash
                node.text_hash = compute_text_hash(node.text)
            justification.content_hash = compute_content_hash(node, justification, self)

        self._inherit_access_tags(node)
        self._propagate_access_tags(node_id)

        if node.metadata.get("_retracted"):
            self._clear_retraction(node)
        node.truth_value = self._evaluate(node)
        self._log("add-justification", node_id, node.truth_value)
        changed = self._settle(node_id, old_value, lost_support=was_premise)
        return self._with_unsettled({
            "node_id": node_id,
            "old_truth_value": old_value,
            "new_truth_value": node.truth_value,
            "changed": changed,
        })

    @staticmethod
    def _refuse_own_outlist(node_id: str, justification: "Justification") -> None:
        """A justification that names its own node in its outlist can never
        hold the node IN; it can only leave it without a consistent value."""
        if node_id in justification.outlist:
            raise ValueError(
                f"Node '{node_id}' cannot be in the outlist of its own justification"
            )

    def challenge(self, target_id: str, reason: str, challenge_id: str | None = None) -> dict:
        """Challenge a node — create a challenge node and add it to the target's outlist.

        The challenge node is a premise (IN by default) and is added to the
        outlist of every justification the target has, so the target goes
        OUT whatever justification held it IN. It can come IN again when the
        challenge goes OUT (a defence, or a retraction of the challenge) or
        through a justification added later.

        If the target is a premise (no justifications), it is converted
        to a justified node with an SL justification that has the
        challenge in its outlist.

        The challenge node is added as add_node adds a node, so nodes that
        named its id before it existed are evaluated again.

        Returns: {"challenge_id": str, "target_id": str, "changed": list[str]}
        """
        if target_id not in self.nodes:
            raise KeyError(f"Node '{target_id}' not found")

        target = self.nodes[target_id]

        # Generate challenge ID
        if challenge_id is None:
            challenge_id = f"challenge-{target_id}"
            # Handle multiple challenges to the same target
            suffix = 1
            while challenge_id in self.nodes:
                suffix += 1
                challenge_id = f"challenge-{target_id}-{suffix}"

        if challenge_id in self.nodes:
            raise ValueError(f"Challenge node '{challenge_id}' already exists")
        self.unsettled, self.undecided = [], []

        # Create the challenge node (premise — IN by default); nodes that
        # named its id before it existed rest on it from now on.
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        challenge_node = Node(
            id=challenge_id,
            text=reason,
            metadata={"challenge_target": target_id},
            created_at=now,
            updated_at=now,
        )
        initial: dict[str, str] = {}
        self._insert_node(challenge_node, initial)

        # Add challenge to target's outlist
        if target.justifications:
            # Add challenge to outlist of all existing justifications
            for j in target.justifications:
                j.outlist.append(challenge_id)
        else:
            # Target is a premise — convert to justified node
            # It was IN because it was a premise; now it's IN because
            # of an SL justification with the challenge in the outlist
            target.justifications.append(
                Justification(type="SL", antecedents=[], outlist=[challenge_id])
            )
        for j in target.justifications:
            self._stamp_links(j)

        # Register challenge node as affecting target
        challenge_node.dependents.add(target_id)

        # Track challenge on target metadata
        challenges = target.metadata.get("challenges", [])
        challenges.append(challenge_id)
        target.metadata["challenges"] = challenges

        # Recompute target truth value and propagate
        old_value = target.truth_value
        new_value = self._evaluate(target)
        if old_value != new_value:
            target.truth_value = new_value
            self._log("challenge", target_id, new_value)
        else:
            self._log("challenge", target_id, f"unchanged ({old_value})")
        changed = self._settle(target_id, old_value, initial)

        return self._with_unsettled(
            {"challenge_id": challenge_id, "target_id": target_id, "changed": changed})

    def defend(
        self,
        target_id: str,
        challenge_id: str,
        reason: str,
        defense_id: str | None = None,
    ) -> dict:
        """Defend a node against a challenge — create a defense that neutralises the challenge.

        The defense node has the challenge in its outlist: "the defense
        holds unless the challenge is sustained." Since the defense is
        a premise (IN by default), the challenge gets the defense in
        its outlist, which makes the challenge go OUT, which restores
        the target.

        Returns: {"defense_id": str, "challenge_id": str, "target_id": str, "changed": list[str]}
        """
        if target_id not in self.nodes:
            raise KeyError(f"Node '{target_id}' not found")
        if challenge_id not in self.nodes:
            raise KeyError(f"Challenge '{challenge_id}' not found")

        if defense_id is None:
            defense_id = f"defense-{challenge_id}"
            suffix = 1
            while defense_id in self.nodes:
                suffix += 1
                defense_id = f"defense-{challenge_id}-{suffix}"

        if defense_id in self.nodes:
            raise ValueError(f"Defense node '{defense_id}' already exists")

        # The defense challenges the challenge — same mechanism
        result = self.challenge(challenge_id, reason, challenge_id=defense_id)

        # Update metadata
        self.nodes[defense_id].metadata["defense_target"] = challenge_id
        self.nodes[defense_id].metadata["defends"] = target_id

        return self._with_unsettled({
            "defense_id": defense_id,
            "challenge_id": challenge_id,
            "target_id": target_id,
            "changed": result["changed"],
        })

    def convert_to_premise(self, node_id: str) -> dict:
        """Strip all justifications from a node, making it a premise.

        Use after import when a 'Depends on:' relationship was contextual
        (derived in the context of investigating X) rather than logical
        (true only if X is true). The node becomes IN by default, and a
        retracted node is no longer retracted.

        Returns: {"node_id": str, "old_justifications": int, "truth_value": str, "changed": list[str]}
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        node = self.nodes[node_id]
        old_count = len(node.justifications)
        self.unsettled, self.undecided = [], []

        # Remove this node from the dependents set of its antecedents/outlist
        for j in node.justifications:
            for ant_id in j.antecedents:
                if ant_id in self.nodes:
                    self.nodes[ant_id].dependents.discard(node_id)
            for out_id in j.outlist:
                if out_id in self.nodes:
                    self.nodes[out_id].dependents.discard(node_id)

        node.justifications = []
        node.supporting_justification = None
        if node.metadata.get("_retracted"):
            self._clear_retraction(node)

        # A premise is IN by default
        old_value = node.truth_value
        new_value = self._evaluate(node)
        if old_value != new_value:
            node.truth_value = new_value
            self._log("convert-to-premise", node_id, new_value)
        else:
            self._log("convert-to-premise", node_id, f"{new_value} (unchanged)")
        changed = self._settle(node_id, old_value)

        return self._with_unsettled({
            "node_id": node_id,
            "old_justifications": old_count,
            "truth_value": node.truth_value,
            "changed": changed,
        })

    def remove_justification(self, node_id: str, index: int) -> dict:
        """Remove a single justification by index and propagate.

        A retracted node stays retracted and OUT. A node that stays IN
        through another justification after losing one that held it is
        labelled again with what rests on it, as it may now be held only
        by a cycle through itself (see _settle).

        Returns: {"node_id": str, "old_truth_value": str,
                  "new_truth_value": str, "removed": dict (type, antecedents,
                  outlist, label of the removed justification),
                  "remaining": int, "changed": list[str]}, and "unsettled"
                  or "undecided" where the operation left components without
                  a consistent value.

        Raises KeyError if the node does not exist, ValueError if it is a
        premise or has only one justification, IndexError if index is out
        of range.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        node = self.nodes[node_id]

        if not node.justifications:
            raise ValueError(f"Node '{node_id}' is a premise (no justifications)")

        if index < 0 or index >= len(node.justifications):
            raise IndexError(
                f"Justification index {index} out of range "
                f"(node has {len(node.justifications)})"
            )

        if len(node.justifications) == 1:
            raise ValueError(
                f"Node '{node_id}' has only one justification; "
                f"use 'convert-to-premise' or 'retract' instead"
            )

        self.unsettled, self.undecided = [], []
        old_value = node.truth_value
        held = old_value == "IN" and self._justification_valid(node.justifications[index])
        removed = node.justifications.pop(index)

        # Clean up dependents for antecedents/outlist that no longer appear
        # in any remaining justification
        remaining_refs = set()
        for j in node.justifications:
            remaining_refs.update(j.antecedents)
            remaining_refs.update(j.outlist)

        for ant_id in removed.antecedents:
            if ant_id not in remaining_refs and ant_id in self.nodes:
                self.nodes[ant_id].dependents.discard(node_id)
        for out_id in removed.outlist:
            if out_id not in remaining_refs and out_id in self.nodes:
                self.nodes[out_id].dependents.discard(node_id)

        node.truth_value = self._evaluate(node)
        self._log("remove-justification", node_id, node.truth_value)
        changed = self._settle(node_id, old_value, lost_support=held)

        removed_dict = {
            "type": removed.type,
            "antecedents": removed.antecedents,
            "outlist": removed.outlist,
            "label": removed.label,
        }
        return self._with_unsettled({
            "node_id": node_id,
            "old_truth_value": old_value,
            "new_truth_value": node.truth_value,
            "removed": removed_dict,
            "remaining": len(node.justifications),
            "changed": changed,
        })

    def summarize(
        self,
        summary_id: str,
        text: str,
        over: list[str],
        source: str = "",
    ) -> dict:
        """Create a summary node that abstracts over a group of nodes.

        The summary is IN when ALL summarized nodes are IN (SL justification).
        In compact output, the summary replaces the individual nodes it covers,
        saving token budget while preserving the high-level picture.

        Returns: {"summary_id": str, "over": list[str], "truth_value": str}
        """
        for nid in over:
            if nid not in self.nodes:
                raise KeyError(f"Node '{nid}' not found")

        if summary_id in self.nodes:
            raise ValueError(f"Node '{summary_id}' already exists")

        node = self.add_node(
            id=summary_id,
            text=text,
            justifications=[
                Justification(
                    type="SL",
                    antecedents=list(over),
                    label="summarizes",
                ),
            ],
            source=source,
            metadata={"summarizes": list(over)},
        )

        # Mark the summarized nodes as covered
        for nid in over:
            covered = self.nodes[nid].metadata.get("summarized_by", [])
            if summary_id not in covered:
                covered.append(summary_id)
            self.nodes[nid].metadata["summarized_by"] = covered

        return {
            "summary_id": summary_id,
            "over": list(over),
            "truth_value": node.truth_value,
        }

    def _stamp_links(self, j: Justification, overwrite: bool = False,
                     only: str | None = None) -> list[str]:
        """Record the text fingerprint of each antecedent and outlist node.

        The single place where link fingerprints are taken. Without
        overwrite only missing entries are filled, so stamping never
        clears a suspect link; review_links() passes overwrite=True.
        With only, the link to that one id alone (a node arriving).
        Ids not in the network are skipped. Returns the ids written.
        """
        from .merkle import compute_text_hash
        written = []
        for link_id in dict.fromkeys(list(j.antecedents) + list(j.outlist)):
            if only is not None and link_id != only:
                continue
            if link_id not in self.nodes:
                continue
            if overwrite or link_id not in j.link_hashes:
                new = compute_text_hash(self.nodes[link_id].text)
                if j.link_hashes.get(link_id) != new:
                    written.append(link_id)
                j.link_hashes[link_id] = new
        return written

    def _flagging_first(self, link_id: str, candidates: list[str]) -> str:
        """Choose among fingerprints recorded for one link.

        The one that no longer matches the node's current text wins, else
        the first: an export or a replaced list cannot tell a review from a
        fill-missing stamp, so a fingerprint that flags is replaced only by
        review-link in the store that holds it.
        """
        from .merkle import compute_text_hash
        current = compute_text_hash(self.nodes[link_id].text)
        for h in candidates:
            if h != current:
                return h
        return candidates[0]

    def _carry_links(self, old: list, new: list) -> None:
        """Carry fingerprints from a replaced justification list to its successor.

        When a node's justifications are replaced (sync-agent, merge), each
        link of the new list takes, among its own fingerprint (theirs, in a
        merge) and those recorded for the same id in the old list, the one
        chosen by _flagging_first, so a link to a node whose text changed
        stays suspect whatever else the replacement changed. Links never
        seen before are left for _stamp_links to fill.
        """
        held: dict[str, list[str]] = {}
        for j in old:
            for link_id, h in j.link_hashes.items():
                held.setdefault(link_id, []).append(h)
        for j in new:
            for link_id in dict.fromkeys(list(j.antecedents) + list(j.outlist)):
                if link_id not in self.nodes:
                    continue
                own = [j.link_hashes[link_id]] if link_id in j.link_hashes else []
                candidates = own + held.get(link_id, [])
                if candidates:
                    j.link_hashes[link_id] = self._flagging_first(link_id, candidates)

    def carry_links_from(self, old_nodes: dict) -> dict:
        """Take fingerprints from an earlier export of a rebuilt store.

        For each justification here whose type, antecedent set and outlist
        set equal those of one or more justifications of the same node in
        old_nodes (export "nodes", validated by the caller), each link the
        old export stamped takes the fingerprint _flagging_first picks among
        them, unless the link here is already suspect (that would clear it).
        A justification with no equal keeps its own stamp. Changes no truth
        value.

        Returns: {"carried": links whose fingerprint changed,
                  "matched": justifications with an equal,
                  "no_equal": justifications without one,
                  "gone": old-export nodes absent here,
                  "old_has_fingerprints": bool}
        """
        from .merkle import compute_text_hash

        def shape(jtype, antecedents, outlist):
            return (jtype, frozenset(antecedents), frozenset(outlist))

        carried = matched = no_equal = 0
        for nid in sorted(self.nodes):
            olds = (old_nodes.get(nid) or {}).get("justifications") or []
            for j in self.nodes[nid].justifications:
                mine_shape = shape(j.type, j.antecedents, j.outlist)
                equals = [
                    o for o in olds
                    if shape(o.get("type"), o.get("antecedents") or [],
                             o.get("outlist") or []) == mine_shape
                ]
                if not equals:
                    no_equal += 1
                    continue
                matched += 1
                for link_id in dict.fromkeys(list(j.antecedents) + list(j.outlist)):
                    if link_id not in self.nodes:
                        continue
                    candidates = [
                        (o.get("link_hashes") or {})[link_id] for o in equals
                        if (o.get("link_hashes") or {}).get(link_id)
                    ]
                    if not candidates:
                        continue
                    mine = j.link_hashes.get(link_id)
                    if mine and mine != compute_text_hash(self.nodes[link_id].text):
                        continue  # already suspect: never cleared here
                    h = self._flagging_first(link_id, candidates)
                    if mine != h:
                        j.link_hashes[link_id] = h
                        carried += 1
        old_has = any(
            o.get("link_hashes")
            for nd in old_nodes.values() for o in (nd.get("justifications") or [])
        )
        gone = sum(1 for nid in old_nodes if nid not in self.nodes)
        return {"carried": carried, "matched": matched, "no_equal": no_equal,
                "gone": gone, "old_has_fingerprints": old_has}

    def _suspect_in(self, j: Justification) -> list[tuple[str, str, str, str]]:
        """Links of one justification whose node text changed since stamping.

        The single place where fingerprints are compared. Returns
        (link_id, role, old_hash, new_hash) in antecedent-then-outlist
        order; links without a stored fingerprint are not suspect.
        """
        from .merkle import compute_text_hash
        found = []
        seen = set()
        for role, ids in (("antecedent", j.antecedents), ("outlist", j.outlist)):
            for link_id in ids:
                if link_id in seen:
                    continue
                seen.add(link_id)
                old = j.link_hashes.get(link_id)
                if not old or link_id not in self.nodes:
                    continue
                new = compute_text_hash(self.nodes[link_id].text)
                if new != old:
                    found.append((link_id, role, old, new))
        return found

    def suspect_links(self) -> list[dict]:
        """List links whose antecedent or outlist text changed since written.

        Sorted by node id, then justification index, then link position.
        Changes no truth value.
        """
        result = []
        for nid in sorted(self.nodes):
            for idx, j in enumerate(self.nodes[nid].justifications):
                for link_id, role, old, new in self._suspect_in(j):
                    result.append({
                        "node_id": nid,
                        "index": idx,
                        "link_id": link_id,
                        "role": role,
                        "old_hash": old,
                        "new_hash": new,
                    })
        return result

    def unstamped_links(self) -> int:
        """Count links to existing nodes that carry no fingerprint."""
        return len(self.unstamped_link_list())

    def unstamped_link_list(self) -> list[dict]:
        """Links to existing nodes that carry no fingerprint: a change of
        the target's text is not seen on them.

        Sorted by node id, then justification index, then link position
        (antecedents before outlist). Changes nothing.
        """
        result = []
        for nid in sorted(self.nodes):
            for idx, j in enumerate(self.nodes[nid].justifications):
                seen = set()
                for role, ids in (("antecedent", j.antecedents), ("outlist", j.outlist)):
                    for link_id in ids:
                        if link_id in seen:
                            continue
                        seen.add(link_id)
                        if link_id in self.nodes and link_id not in j.link_hashes:
                            result.append({"node_id": nid, "index": idx,
                                           "link_id": link_id, "role": role})
        return result

    def stamp_links(self, node_ids=None) -> int:
        """Fill missing fingerprints from current text; never overwrite.

        With node_ids, only those nodes' justifications. Returns the
        number of links stamped.
        """
        ids = self.nodes if node_ids is None else [n for n in node_ids if n in self.nodes]
        count = 0
        for nid in ids:
            for j in self.nodes[nid].justifications:
                count += len(self._stamp_links(j))
        return count

    def review_links(self, node_id: str, index: int | None = None) -> list[str]:
        """Re-stamp a node's justification links after a person re-read them.

        index selects one justification; None reviews all. Returns the ids
        whose fingerprint changed (the links that were suspect or missing).
        Changes no truth value.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        node = self.nodes[node_id]
        if index is None:
            targets = list(node.justifications)
        else:
            if index < 0 or index >= len(node.justifications):
                raise IndexError(
                    f"Justification index {index} out of range "
                    f"(node has {len(node.justifications)})"
                )
            targets = [node.justifications[index]]
        restamped = []
        for j in targets:
            for link_id in self._stamp_links(j, overwrite=True):
                if link_id not in restamped:
                    restamped.append(link_id)
        self._log("review-link", node_id,
                  ",".join(restamped) if restamped else "unchanged")
        return restamped

    def explain(self, node_id: str, _visited: set | None = None,
                _path: set | None = None) -> list[dict]:
        """Trace why a node is IN or OUT.

        Returns a list of explanation steps tracing back through justifications.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        if _visited is None:
            _visited = set()
        if _path is None:
            _path = set()

        if node_id in _path:
            return [{"node": node_id, "truth_value": self.nodes[node_id].truth_value,
                     "reason": "circular dependency"}]
        if node_id in _visited:
            return []
        _visited.add(node_id)
        _path = _path | {node_id}

        node = self.nodes[node_id]
        steps = []

        # A break by check-sources (or a review that kept the node out): the
        # evidence, unless its review restored the node or another command
        # ended the retraction it made.
        record = node.metadata.get("source_break")
        if not (node.truth_value == "OUT" and record
                and record.get("status") not in ("reviewed", "ended")):
            record = None

        if not node.justifications:
            step = {
                "node": node_id,
                "truth_value": node.truth_value,
                "reason": "premise" if node.truth_value == "IN" else "retracted premise",
            }
            if record:
                step["source_break"] = record
            steps.append(step)
            return steps

        if record and node.metadata.get("_retracted"):
            steps.append({"node": node_id, "truth_value": "OUT", "reason": "retracted",
                          "source_break": record})
            return steps

        if node.truth_value == "IN":
            # Use designated supporting justification when available
            j = None
            si = node.supporting_justification
            if si is not None and 0 <= si < len(node.justifications):
                candidate = node.justifications[si]
                if self._justification_valid(candidate):
                    j = candidate
            if j is None:
                for candidate in reversed(node.justifications):
                    if self._justification_valid(candidate):
                        j = candidate
                        break
            if j is not None:
                step = {
                    "node": node_id,
                    "truth_value": "IN",
                    "reason": f"{j.type} justification valid",
                    "antecedents": list(j.antecedents),
                    "label": j.label,
                }
                if j.outlist:
                    step["outlist"] = list(j.outlist)
                suspect = [s[0] for s in self._suspect_in(j)]
                if suspect:
                    step["suspect"] = suspect
                steps.append(step)
                for ant_id in j.antecedents:
                    steps.extend(self.explain(ant_id, _visited, _path))
        else:
            # All justifications invalid — explain why
            for j in node.justifications:
                failed = [
                    a for a in j.antecedents
                    if a in self.nodes and self.nodes[a].truth_value == "OUT"
                ]
                violated_outlist = [
                    o for o in j.outlist
                    if o in self.nodes and self.nodes[o].truth_value == "IN"
                ]
                step = {
                    "node": node_id,
                    "truth_value": "OUT",
                    "reason": f"{j.type} justification invalid",
                    "failed_antecedents": failed,
                    "label": j.label,
                }
                if violated_outlist:
                    step["violated_outlist"] = violated_outlist
                suspect = [s[0] for s in self._suspect_in(j)]
                if suspect:
                    step["suspect"] = suspect
                steps.append(step)

        return steps

    def get_belief_set(self) -> list[str]:
        """Return all node IDs currently IN."""
        return [nid for nid, node in self.nodes.items() if node.truth_value == "IN"]

    def recompute_all(self) -> list[str]:
        """Bring every truth value to an admissible labelling (defined in
        the propagation section below).

        Labels the nodes out of place, and what rests on them, as _relabel
        does a region: strongly connected components in dependency order,
        each from the definition (see _label_component). Out of place are a
        retracted node that is IN, a derived node its justifications
        disagree with, a node marked unsettled, and a derived node that is
        IN without founded support under the present labels
        (_founded_nodes, one least-fixpoint pass), so that a store written
        by an earlier version, which let a cycle hold itself IN, is
        repaired. A retracted node (premise or derived) is OUT until it is
        asserted. Returns list of node IDs whose truth values changed;
        components left without a consistent value, given the values they
        rest on, are listed in self.unsettled.
        """
        self.unsettled, self.undecided = [], []
        # Edits made outside this class (merge, dedup, import of an agent)
        # end with a call here or with _rebuild_dependents; the cycles of
        # references they may have made are found again when needed.
        self._cycle_reach_ids = None
        self._proof_budget = None
        founded = self._founded_nodes()
        # One sweep finds the nodes out of place. Only they and what rests on
        # them are labelled again; every other node agrees with its inputs,
        # none of which change, and is founded.
        seeds = []
        for nid, node in self.nodes.items():
            metadata = node.metadata
            if metadata.get("_retracted"):
                if node.truth_value != "OUT":
                    seeds.append(nid)
            elif metadata.get("_unsettled") or (
                    node.justifications and (
                        self._compute_truth(node) != node.truth_value
                        or (node.truth_value == "IN" and nid not in founded))):
                seeds.append(nid)
        if not seeds:
            return []
        initial: dict[str, str] = {}
        self._relabel(seeds, initial)
        changed = self._changed_since(initial)
        for nid in changed:
            self._log("recompute", nid, self.nodes[nid].truth_value)
        return changed

    def _founded_nodes(self) -> set[str]:
        """The nodes IN with founded support under the present labels: the
        least set holding every IN premise that is not retracted and every
        IN node, not retracted, with a justification whose outlist nodes
        are all OUT and whose antecedents are all in the set. Linear in the
        size of the network: each justification waits on a count of its
        antecedents not yet in the set."""
        nodes = self.nodes
        founded: set[str] = set()
        queue: deque[str] = deque()
        waiting: dict[str, list[tuple[str, int]]] = {}
        missing: dict[tuple[str, int], int] = {}
        for nid, node in nodes.items():
            if node.truth_value != "IN" or node.metadata.get("_retracted"):
                continue
            if not node.justifications:
                founded.add(nid)
                queue.append(nid)
                continue
            for k, j in enumerate(node.justifications):
                if not self._justification_valid(j):
                    continue
                antecedents = set(j.antecedents)
                if not antecedents:
                    founded.add(nid)
                    queue.append(nid)
                    break
                missing[(nid, k)] = len(antecedents)
                for a in antecedents:
                    waiting.setdefault(a, []).append((nid, k))
        while queue:
            for key in waiting.get(queue.popleft(), ()):
                missing[key] -= 1
                if missing[key] == 0 and key[0] not in founded:
                    founded.add(key[0])
                    queue.append(key[0])
        return founded

    # --- propagation -----------------------------------------------------
    #
    # The labelling every operation leaves is admissible (Doyle 1979: every
    # IN node has well-founded support; Elkan 1990: such labellings are the
    # stable models of the justifications read as a normal logic program):
    # (i) consistent: a retracted node is OUT; a premise keeps its value (IN
    #     unless retracted); a derived node that is not retracted is IN iff
    #     some justification is valid, every antecedent IN and every outlist
    #     node OUT (an id with no node counts as OUT);
    # (ii) founded: the IN derived nodes are exactly the least fixpoint of
    #     the reduct: start from the IN premises and repeatedly add a node,
    #     not retracted, with a justification whose outlist nodes are all
    #     OUT under the labelling and whose antecedents are all already
    #     added. Equivalently, every IN node has a chain of valid
    #     justifications down to IN premises that does not pass through
    #     itself; a cycle cannot hold itself IN.
    # After an edit of node X, only X's dependents, transitively, can be out
    # of place. _propagate re-evaluates them with a work-list and falls back
    # to _relabel, which labels them component by component, as soon as the
    # work-list shows that the changes run around a cycle, or that a node
    # which lost the justification holding it stayed IN through another and
    # rests on a cycle through itself (_unfounded_among).

    # Bound on the consistency checks one search for a labelling of a
    # component with an outlist edge may make (see _solve_component): such a
    # component can need a search over its nodes' values, exponential in its
    # size, and this keeps one operation from running unbounded. Components
    # met in practice (challenge and defence, supersession) have a few nodes.
    SEARCH_BOUND = 100_000

    def _settle(self, node_id: str, before: str, initial: dict[str, str] | None = None,
                lost_support: bool = False) -> list[str]:
        """Propagate an edit of node_id, whose value was `before` just
        before the edit, and return the nodes whose value now differs from
        the one recorded in initial (the values before the operation, which
        may edit several nodes), node_id first when it changed.

        lost_support: the edit took away what held the node IN and left it
        IN through a justification (remove_justification of the one that
        held it, add_justification to a premise).
        No value changed, but the node may now be held only by a cycle
        through itself; if it is (_unfounded_among), the node and what
        rests on it are labelled again.

        While some component is marked unsettled, node_id and every node
        resting on it are labelled again from the definition (_relabel),
        whether or not a value changed: the edit can join node_id, or a node
        whose value it changes, to a marked component, or split one, and a
        component must be marked throughout or labelled. The cost is linear
        in the nodes resting on node_id, apart from the bounded search in a
        component with an outlist edge; with no mark the work-list pass
        alone runs."""
        if initial is None:
            initial = {}
        initial.setdefault(node_id, before)
        node = self.nodes[node_id]
        if self._unsettled_marks():
            self._propagate(node_id, initial, before=before, relabel=True)
        elif node.truth_value != before:
            self._propagate(node_id, initial, before=before)
        elif lost_support and self._unfounded_among([node_id]):
            self._propagate(node_id, initial, before=before, relabel=True)
        return self._changed_since(initial)

    def _changed_since(self, initial: dict[str, str]) -> list[str]:
        return [nid for nid, value in initial.items()
                if nid in self.nodes and self.nodes[nid].truth_value != value]

    def _with_unsettled(self, result: dict) -> dict:
        if self.unsettled:
            result["unsettled"] = [list(c) for c in self.unsettled]
        if self.undecided:
            result["undecided"] = [list(c) for c in self.undecided]
        return result

    def _pending_references(self) -> dict[str, set[str]]:
        """References to ids that do not exist yet, built on first use."""
        if self._pending_refs is None:
            pending: dict[str, set[str]] = {}
            for node in self.nodes.values():
                for j in node.justifications:
                    for ref in (*j.antecedents, *j.outlist):
                        if ref not in self.nodes:
                            pending.setdefault(ref, set()).add(node.id)
            self._pending_refs = pending
        return self._pending_refs

    def _unsettled_marks(self) -> set[str]:
        if self._unsettled_ids is None:
            self._unsettled_ids = {n for n, x in self.nodes.items() if x.metadata.get("_unsettled")}
        return self._unsettled_ids

    def _cycle_reach(self) -> set[str]:
        """The nodes on a cycle of antecedent references (a node naming
        itself among its antecedents included) and the nodes resting on
        one through antecedents, transitively; built on first use and kept
        while edits allow (see _insert_node and add_justification).

        A node IN without founded support under a consistent labelling is
        in this set: each of its valid justifications has an antecedent
        that is IN and unfounded too, so following antecedents back among
        such nodes never ends and reaches a cycle. Outlist references play
        no part in it.

        Built by peeling (Kahn): a node all of whose antecedents are peeled
        is peeled, first in first out from the nodes with none, in order of
        creation; the nodes never peeled are the set, and the peeling order
        of the others is kept in _acyclic_order, a topological order of
        their antecedent references. One pass over the network.
        """
        reach = self._cycle_reach_ids
        if reach is None:
            nodes = self.nodes
            feeds: dict[str, list[str]] = {}  # node -> nodes naming it as an antecedent
            waiting: dict[str, int] = {}
            peeled: list[str] = []
            for nid, node in nodes.items():
                antecedents = {a for j in node.justifications for a in j.antecedents
                               if a in nodes} if node.justifications else ()
                if not antecedents:
                    peeled.append(nid)
                    continue
                waiting[nid] = len(antecedents)
                for a in antecedents:
                    fed = feeds.get(a)
                    if fed is None:
                        feeds[a] = [nid]
                    else:
                        fed.append(nid)
            k = 0
            while k < len(peeled):
                for d in feeds.get(peeled[k], ()):
                    waiting[d] -= 1
                    if waiting[d] == 0:
                        peeled.append(d)
                k += 1
            order = {v: k for k, v in enumerate(peeled)}
            reach = {n for n in waiting if n not in order}
            self._cycle_reach_ids = reach
            self._acyclic_order = order
        return reach

    def _order_antecedent_edge(self, src: str, dst: str) -> bool:
        """Keep _acyclic_order topological once dst names src among its
        antecedents, both outside _cycle_reach; False when that closes a
        cycle (dst reaches src through antecedent references, or src is
        dst), the order then left as it was.

        Pearce and Kelly (2006): with src after dst, only the nodes between
        them in the order are visited, those resting on dst and those src
        rests on, and their positions are dealt out again, the ones src
        rests on first, each group in its old order."""
        if src == dst:
            return False
        order = self._acyclic_order
        low, high = order[dst], order[src]
        if high < low:
            return True
        nodes, reach = self.nodes, self._cycle_reach_ids
        forward, seen, stack = [], {dst}, [dst]
        while stack:
            v = stack.pop()
            forward.append(v)
            for d in nodes[v].dependents:
                if d in seen or d not in nodes or (reach is not None and d in reach):
                    continue
                if not any(v in j.antecedents for j in nodes[d].justifications):
                    continue
                if d == src:
                    return False
                if order[d] < high:
                    seen.add(d)
                    stack.append(d)
        backward, seen, stack = [], {src}, [src]
        while stack:
            v = stack.pop()
            backward.append(v)
            for j in nodes[v].justifications:
                for a in j.antecedents:
                    if a not in seen and a in nodes and order[a] > low:
                        seen.add(a)
                        stack.append(a)
        backward.sort(key=order.__getitem__)
        forward.sort(key=order.__getitem__)
        moved = backward + forward
        for v, k in zip(moved, sorted(order[v] for v in moved)):
            order[v] = k
        return True

    def _join_cycle_reach(self, node_id: str) -> None:
        """Add node_id and the nodes resting on it through antecedents,
        transitively, to _cycle_reach."""
        nodes = self.nodes
        reach = self._cycle_reach_ids
        if reach is None:
            return
        stack = [node_id]
        while stack:
            v = stack.pop()
            if v in reach:
                continue
            reach.add(v)
            stack.extend(d for d in nodes[v].dependents if d in nodes and d not in reach and any(
                v in j.antecedents for j in nodes[d].justifications))

    def _unfounded_among(self, candidates: list[str]) -> bool:
        """Whether some candidate is IN without founded support, the
        labelling being consistent (the values final).

        An IN node outside _cycle_reach is founded, so only candidates in
        it are checked: first whether a valid justification names no node
        in it, then by a search for a proof (_prove_founded), and where
        that search is inconclusive by the least fixpoint of the reduct
        over the IN nodes in it that the candidates rest on through valid
        justifications, transitively (the nodes they rest on outside it
        are founded)."""
        nodes = self.nodes
        if self._cycle_reach_ids is None:
            # Before the set is built (one pass over the network), a proof
            # with every antecedent to be proved is tried, as long as the
            # expansions spent on such proofs since the set was dropped stay
            # below an eighth of the nodes: proofs are short where chains
            # are, and the network that keeps needing them pays for the pass
            # once, at most an eighth more than building it at once.
            held = [v for v in candidates if nodes[v].truth_value == "IN"]
            if not held:
                return False
            if self._proof_budget is None:
                self._proof_budget = len(nodes) // 8
            if self._proof_budget > 0:
                spent = self._proof_expansions
                proved = self._prove_founded(held, None, self._proof_budget)
                self._proof_budget -= self._proof_expansions - spent
                if proved is True:
                    return False
        reach = self._cycle_reach()
        todo = [v for v in candidates
                if v in reach and nodes[v].truth_value == "IN" and not any(
                    self._justification_valid(j) and reach.isdisjoint(j.antecedents)
                    for j in nodes[v].justifications)]
        if not todo:
            return False
        proved = self._prove_founded(todo, reach)
        if proved is not None:
            return not proved
        closure: set[str] = set()
        stack = list(todo)
        while stack:
            v = stack.pop()
            if v in closure:
                continue
            closure.add(v)
            for j in nodes[v].justifications:
                if self._justification_valid(j):
                    stack.extend(a for a in j.antecedents if a in reach and a not in closure)
        founded: set[str] = set()
        queue: deque[str] = deque()
        waiting: dict[str, list[tuple[str, int]]] = {}
        missing: dict[tuple[str, int], int] = {}
        for v in sorted(closure):
            if not nodes[v].justifications and self._is_founded_premise(nodes[v]):
                founded.add(v)
                queue.append(v)
                continue
            for k, j in enumerate(nodes[v].justifications):
                if not self._justification_valid(j):
                    continue
                inside = {a for a in j.antecedents if a in closure}
                if not inside:
                    founded.add(v)
                    queue.append(v)
                    break
                missing[(v, k)] = len(inside)
                for a in inside:
                    waiting.setdefault(a, []).append((v, k))
        while queue:
            for key in waiting.get(queue.popleft(), ()):
                missing[key] -= 1
                if missing[key] == 0 and key[0] not in founded:
                    founded.add(key[0])
                    queue.append(key[0])
        return not founded.issuperset(todo)

    @staticmethod
    def _is_founded_premise(node: Node) -> bool:
        """A premise (no justifications) that is IN and not retracted."""
        return (not node.justifications and node.truth_value == "IN"
                and not node.metadata.get("_retracted"))

    # Bound on the nodes one _prove_founded search expands before it leaves
    # the answer to the exact least fixpoint; the search is a shortcut for
    # the common case, a proof found a few steps down, and the bound keeps a
    # search that wanders from costing more than the fixpoint it stands for.
    PROOF_SEARCH_BOUND = 2_000

    def _prove_founded(self, todo: list[str], reach: set[str] | None,
                       bound: int | None = None) -> bool | None:
        """Whether every node in todo is founded, decided by a depth-first
        search for a proof: a node is proved by a valid justification whose
        antecedents in reach are all proved (those outside it are founded),
        trying first the justifications with fewest antecedents in reach and
        stopping at the first that is proved. True when all are proved,
        False when one fails without the search having skipped a node on
        its own path (a definite failure), None when a failure rests on such
        a skip (a cycle the search does not settle) or the search expands
        more than bound nodes (PROOF_SEARCH_BOUND by default); the caller
        then decides exactly. A premise IN and not retracted is proved.
        reach None: every antecedent is to be proved. The expansions are
        counted in _proof_expansions."""
        nodes = self.nodes
        status: dict[str, bool] = {}
        first = self._proof_expansions
        limit = self.PROOF_SEARCH_BOUND if bound is None else bound

        def options(v: str) -> list[list[str]]:
            self._proof_expansions += 1
            node = nodes[v]
            if not node.justifications:
                # A premise (the set reach may still hold one that was on a
                # cycle before it became a premise): proved while IN and not
                # retracted.
                return [[]] if self._is_founded_premise(node) else []
            found = [[a for a in j.antecedents if reach is None or a in reach]
                     for j in nodes[v].justifications if self._justification_valid(j)]
            found.sort(key=len)
            return found

        for start in todo:
            # frame: node, its options, option index, antecedent index, skipped
            stack: list[list] = [[start, options(start), 0, 0, False]]
            on_path = {start}
            while stack:
                if self._proof_expansions - first > limit:
                    return None
                frame = stack[-1]
                v, opts, oi, ai = frame[0], frame[1], frame[2], frame[3]
                if oi == len(opts):
                    if frame[4]:
                        return None
                    status[v] = False
                    stack.pop()
                    on_path.discard(v)
                    if stack:
                        stack[-1][2] += 1
                        stack[-1][3] = 0
                    continue
                if ai == len(opts[oi]):
                    status[v] = True
                    stack.pop()
                    on_path.discard(v)
                    if stack:
                        stack[-1][3] += 1
                    continue
                a = opts[oi][ai]
                known = status.get(a)
                if known is True:
                    frame[3] += 1
                elif known is False:
                    frame[2] += 1
                    frame[3] = 0
                elif a in on_path:
                    frame[4] = True
                    frame[2] += 1
                    frame[3] = 0
                else:
                    on_path.add(a)
                    stack.append([a, options(a), 0, 0, False])
            if not status[start]:
                return False
        return True

    def _held_by(self, node: Node, ref: str, value: str) -> bool:
        """Whether some justification of node naming ref among its
        antecedents (value IN) or in its outlist (value OUT) was valid
        while ref had that value and every other node its present one:
        the support node loses when ref leaves that value."""
        nodes = self.nodes

        def holds(x: str, wanted: str) -> bool:
            if x == ref:
                return value == wanted
            if wanted == "IN":
                return x in nodes and nodes[x].truth_value == "IN"
            return x not in nodes or nodes[x].truth_value == "OUT"

        for j in node.justifications:
            if j.type not in ("SL", "CP"):
                continue
            if ref not in (j.antecedents if value == "IN" else j.outlist):
                continue
            if all(holds(a, "IN") for a in j.antecedents) and \
                    all(holds(o, "OUT") for o in j.outlist):
                return True
        return False

    def _propagate(self, changed_id: str, initial: dict[str, str] | None, *,
                   before: str, relabel: bool = False) -> list[str]:
        """Bring the dependents of changed_id, transitively, to the values
        the definition gives, after changed_id's value or justifications
        changed (before: its value just before the edit, the support its
        dependents lose). Records in initial the value each node had before
        its first change, logs each node whose value differs at the end, and
        returns those nodes except changed_id.
        """
        pass_initial: dict[str, str] = {}
        if relabel or self.nodes[changed_id].metadata.get("_unsettled") or \
                not self._reevaluate(changed_id, pass_initial, before):
            self._reached = {nid: self.nodes[nid].truth_value for nid in pass_initial}
            for nid, value in pass_initial.items():
                self.nodes[nid].truth_value = value
            pass_initial.clear()
            try:
                self._relabel([changed_id], pass_initial)
            finally:
                self._reached = {}
        changed = []
        for nid, value in pass_initial.items():
            if initial is not None:
                initial.setdefault(nid, value)
            if nid != changed_id and self.nodes[nid].truth_value != value:
                changed.append(nid)
                self._log("propagate", nid, self.nodes[nid].truth_value)
        return changed

    def _reevaluate(self, changed_id: str, initial: dict[str, str], before: str) -> bool:
        """A work-list over the dependents of changed_id, whose value was
        `before` just before the edit: each node is queued again whenever
        something in its inlist or outlist changes, also after it was
        evaluated in this pass, and a node already queued is not queued
        twice. Returns True when the queue empties, which leaves every node
        it reached agreeing with its justifications, and founded.

        Returns False, leaving the rest to _relabel, as soon as it meets a
        node marked unsettled or the changes are seen to run around a
        cycle, or when the queue empties with a node that lost founded
        support while keeping its value.
        Two tests prove a cycle:
        - A node queued at generation g (the dependents of changed_id are
          generation 1, the dependents of a node changed at generation g are
          g + 1) rests on a chain of g nodes, changed_id and g - 1 changed
          ones, each a dependent of the one before; without a cycle they are
          distinct, so g never exceeds the number of nodes changed so far.
          This bounds the pass: without a cycle g is bounded and each
          generation finite.
        - Each queued node remembers the node whose change queued it. When a
          node changes a second time, the walk back along those causes
          stops at changed_id unless it meets a node twice, which closes a
          cycle of references. This finds a cycle within its first turn,
          where the first test waits until g passes the number of changed
          nodes.
        Neither needs an assumption about the values before the pass.

        Founded support: a node IN whose justification that was valid
        loses validity (an antecedent goes IN -> OUT, an outlist node OUT ->
        IN) is marked when it is queued; evaluated while marked, if it stays
        IN through another justification it may be held by a cycle through
        itself, and is kept as a candidate. When the queue empties, the
        values are final and consistent, and the pass hands over if a
        candidate still IN is not founded (_unfounded_among). This is
        complete: if some node is IN without founded support when the
        queue empties, take, among such nodes, one whose last change in the
        pass came first (a node that did not change counts as earliest, the
        earliest of them by its old founded order); the justification that
        held it then is invalid at the end, or valid through an antecedent
        that changed later and so went OUT in between. Either way it lost
        that justification after its last change, was marked, and was
        evaluated while marked and stayed IN: it is a candidate.
        """
        nodes = self.nodes
        queue: deque[str] = deque()
        generation: dict[str, int] = {}
        cause: dict[str, str] = {}
        lost: set[str] = set()
        candidates: list[str] = []

        def enqueue_dependents(node_id: str, g: int, old_value: str) -> None:
            for dep_id in sorted(nodes[node_id].dependents):
                if dep_id not in nodes:
                    if dep_id not in generation:
                        self._log("warn", dep_id, f"dangling dependent of {node_id}")
                    continue
                dep = nodes[dep_id]
                if dep.truth_value == "IN" and self._held_by(dep, node_id, old_value):
                    lost.add(dep_id)
                if dep_id in generation:
                    continue
                generation[dep_id] = g
                cause[dep_id] = node_id
                queue.append(dep_id)

        def closes_a_cycle(node_id: str) -> bool:
            seen = {node_id}
            current = cause.get(node_id)
            while current is not None:
                if current in seen:
                    return True
                seen.add(current)
                current = cause.get(current)
            return False

        enqueue_dependents(changed_id, 1, before)
        while queue:
            dep_id = queue.popleft()
            g = generation.pop(dep_id)
            was_held = dep_id in lost
            lost.discard(dep_id)
            dep = nodes[dep_id]
            metadata = dep.metadata
            if metadata.get("_retracted"):
                continue
            # len(initial) + 1 counts changed_id with the nodes changed so far
            if g > len(initial) + 1 or metadata.get("_unsettled"):
                return False
            new_value = self._compute_truth(dep)
            if new_value == dep.truth_value:
                if was_held:
                    candidates.append(dep_id)
                continue
            if dep_id in initial:
                if closes_a_cycle(dep_id):
                    return False
            else:
                initial[dep_id] = dep.truth_value
            old_value = dep.truth_value
            dep.truth_value = new_value
            enqueue_dependents(dep_id, g + 1, old_value)
        return not (candidates and self._unfounded_among(sorted(set(candidates))))

    def _relabel(self, seeds: list[str], initial: dict[str, str]) -> None:
        """Label the seeds and every node resting on them, transitively.

        The region is split into strongly connected components (of the
        graph from each node to its dependents; a retracted node is a
        constant: it leads nowhere unless it is a seed, and no edge enters
        it), and the components are labelled in dependency order, so each
        sees final values for everything it rests on outside itself. Each
        node is in one component and each component is labelled once, so
        the pass ends; its cost is linear in the region, apart from the
        search inside a component with an outlist edge (_solve_component),
        which SEARCH_BOUND limits.
        """
        region: list[str] = []
        members: set[str] = set()
        seed_set = {s for s in seeds if s in self.nodes}
        stack = sorted(seed_set, reverse=True)
        while stack:
            nid = stack.pop()
            if nid in members:
                continue
            members.add(nid)
            region.append(nid)
            if nid not in seed_set and self.nodes[nid].metadata.get("_retracted"):
                continue
            stack.extend(sorted((d for d in self.nodes[nid].dependents
                                 if d in self.nodes and d not in members), reverse=True))
        for component in self._components(region, members):
            self._label_component(component, initial)

    def _successors(self, node_id: str, members: set[str]) -> list[str]:
        """The dependents of node_id in the region. A retracted node rests
        on nothing, so no edge enters it; it keeps its edges to its
        dependents, so that it is labelled before them."""
        nodes = self.nodes
        return sorted(d for d in nodes[node_id].dependents
                      if d in members and not nodes[d].metadata.get("_retracted"))

    def _components(self, region: list[str], members: set[str]) -> list[list[str]]:
        """Strongly connected components of the region, the components a
        node rests on before it."""
        return self._tarjan(region, lambda v: self._successors(v, members))

    @staticmethod
    def _tarjan(roots: list[str], successors) -> list[list[str]]:
        """Strongly connected components of the graph reached from roots
        (Tarjan, without recursion), in topological order: a component
        comes before every component its nodes lead to."""
        index: dict[str, int] = {}
        low: dict[str, int] = {}
        on_stack: set[str] = set()
        stack: list[str] = []
        components: list[list[str]] = []
        counter = 0
        for root in roots:
            if root in index:
                continue
            index[root] = low[root] = counter
            counter += 1
            stack.append(root)
            on_stack.add(root)
            work = [(root, iter(successors(root)))]
            while work:
                v, succ = work[-1]
                descended = False
                for w in succ:
                    if w not in index:
                        index[w] = low[w] = counter
                        counter += 1
                        stack.append(w)
                        on_stack.add(w)
                        work.append((w, iter(successors(w))))
                        descended = True
                        break
                    if w in on_stack:
                        low[v] = min(low[v], index[w])
                if descended:
                    continue
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[v])
                if low[v] == index[v]:
                    component = []
                    while True:
                        w = stack.pop()
                        on_stack.discard(w)
                        component.append(w)
                        if w == v:
                            break
                    components.append(component)
        components.reverse()  # Tarjan emits a component after those it leads to
        return components

    def _label_component(self, component: list[str], initial: dict[str, str]) -> None:
        """Label one component admissibly (consistent and founded, see the
        propagation section), everything outside it it rests on final.

        - A retracted node is OUT; a premise keeps its value.
        - A single node not referring to itself takes its justifications'
          value.
        - A component with no outlist edge inside it (a cycle through
          antecedents only) has one admissible labelling, the least
          fixpoint (_least_labelling): every node OUT, then a node with a
          valid justification IN, repeatedly, from the values outside the
          component. Present values are not consulted, so a cycle that
          nothing outside it supports is OUT, whatever it was before.
        - A component with an outlist edge inside it may have several
          admissible labellings or none: the present one is kept if it is
          consistent and founded, else the first found by a search over the
          nodes in order of id, trying each node's present value first,
          that accepts a complete assignment only if it is consistent and
          founded (_solve_component). With none (an odd cycle through an
          outlist, or a cycle every consistent labelling of which holds
          itself IN) or none found within SEARCH_BOUND, its nodes are set
          OUT, marked unsettled, logged once and listed in self.unsettled
          (self.undecided for a stopped search); any later operation that
          reaches one of them labels the component again. "None" holds for
          this component given the values outside it: a component upstream
          that admits several labellings is not labelled again to find one
          under which this component has a labelling.
        """
        def set_value(nid: str, value: str) -> None:
            node = self.nodes[nid]
            if node.truth_value != value:
                initial.setdefault(nid, node.truth_value)
                node.truth_value = value

        variables = []
        for nid in sorted(component):
            node = self.nodes[nid]
            if node.metadata.get("_retracted"):
                set_value(nid, "OUT")
                self._clear_unsettled(nid)
            elif not node.justifications:
                self._clear_unsettled(nid)
            else:
                variables.append(nid)
        if not variables:
            return
        inside = set(variables)
        refs = {
            v: {r for j in self.nodes[v].justifications
                for r in (*j.antecedents, *j.outlist) if r in inside}
            for v in variables
        }
        if len(variables) == 1 and variables[0] not in refs[variables[0]]:
            v = variables[0]
            set_value(v, self._compute_truth(self.nodes[v]))
            self._clear_unsettled(v)
            return

        through_outlist = any(
            o in inside for v in variables
            for j in self.nodes[v].justifications for o in j.outlist)
        stopped = False
        if through_outlist:
            solution, stopped = self._solve_component(variables, refs)
        else:
            solution = self._least_labelling(variables, inside)
        if solution is None:
            for v in variables:
                set_value(v, "OUT")
                self.nodes[v].supporting_justification = None
                self.nodes[v].metadata["_unsettled"] = True
                self._unsettled_marks().add(v)
            names = sorted(variables)
            if stopped:
                self.undecided.append(names)
                self._log("warn", names[0],
                          f"search stopped after {self.SEARCH_BOUND} checks before a labelling "
                          f"was found for {', '.join(names)}; left OUT")
            else:
                self.unsettled.append(names)
                self._log("warn", names[0],
                          f"no consistent founded value for {', '.join(names)} (a cycle through "
                          f"an outlist, given the values it rests on); left OUT")
            return
        for v in variables:
            set_value(v, solution[v])
        for v in variables:
            self._compute_truth(self.nodes[v])  # the supporting justification
            self._clear_unsettled(v)

    def _clear_unsettled(self, node_id: str) -> None:
        if self.nodes[node_id].metadata.pop("_unsettled", None):
            self._unsettled_marks().discard(node_id)

    def _least_labelling(self, variables: list[str], inside: set[str]) -> dict[str, str]:
        """The least fixpoint of a component with no outlist edge inside:
        every node OUT, then each node with a valid justification IN,
        repeatedly. Inside such a component a node going IN can only give
        support, so each node moves at most once. The values in the network
        are restored before returning."""
        nodes = self.nodes
        present = {v: nodes[v].truth_value for v in variables}
        for v in variables:
            nodes[v].truth_value = "OUT"
        queue = deque(variables)
        while queue:
            node = nodes[queue.popleft()]
            if node.truth_value == "OUT" and self._compute_truth(node) == "IN":
                node.truth_value = "IN"
                queue.extend(d for d in sorted(node.dependents)
                             if d in inside and nodes[d].truth_value == "OUT")
        solution = {v: nodes[v].truth_value for v in variables}
        for v in variables:
            nodes[v].truth_value = present[v]
        return solution

    def _founded_in(self, variables: list[str], inside: set[str]) -> bool:
        """Whether the present values of a component's nodes are founded,
        everything outside it final: the least fixpoint of the reduct
        inside the component (nodes added when a justification has every
        outlist node OUT under the present values and every antecedent IN
        outside the component or added already) holds every node that is
        IN."""
        nodes = self.nodes
        held = [v for v in variables if nodes[v].truth_value == "IN"]
        founded: set[str] = set()
        grown = True
        while grown:
            grown = False
            for v in held:
                if v in founded:
                    continue
                for j in nodes[v].justifications:
                    if j.type in ("SL", "CP") and all(
                            o not in nodes or nodes[o].truth_value == "OUT"
                            for o in j.outlist) and all(
                            a in nodes and nodes[a].truth_value == "IN"
                            and (a not in inside or a in founded)
                            for a in j.antecedents):
                        founded.add(v)
                        grown = True
                        break
        return len(founded) == len(held)

    def _solve_component(self, variables: list[str],
                         refs: dict[str, set[str]]) -> tuple[dict[str, str] | None, bool]:
        """An admissible labelling (consistent and founded) of a component
        with an outlist edge, and whether the search stopped at
        SEARCH_BOUND checks before deciding.

        Tried in turn, each consistency check of a node counting against
        the bound (the foundedness check of a complete candidate does not):
        - the present values (the values before the operation);
        - the values the work-list reached before it handed over, if any;
        - re-evaluation inside the component from the present values, one
          node at a time, as long as the bound allows;
        - a depth-first search over the nodes, those with the most
          dependents inside the component first (then by id), each node's
          present value tried first. A node's own check runs as soon as it
          and everything it refers to inside the component have a value, so
          a node that many others rest on, assigned early, lets their checks
          cut a wrong partial assignment at once. A complete consistent
          assignment that is not founded is rejected and the search goes on.
        Each candidate is accepted only if consistent and founded
        (_founded_in). None with stopped False means no admissible
        labelling exists. The values in the network are restored before
        returning.
        """
        nodes = self.nodes
        present = {v: nodes[v].truth_value for v in variables}
        inside = set(variables)
        budget = [self.SEARCH_BOUND]

        def consistent(names) -> bool:
            for w in names:
                budget[0] -= 1
                if self._compute_truth(nodes[w]) != nodes[w].truth_value:
                    return False
            return True

        def restore() -> None:
            for v in variables:
                nodes[v].truth_value = present[v]

        candidates = [present]
        reached = {v: self._reached.get(v, present[v]) for v in variables}
        if reached != present:
            candidates.append(reached)
        for candidate in candidates:
            for v in variables:
                nodes[v].truth_value = candidate[v]
            if consistent(variables) and self._founded_in(variables, inside):
                restore()
                return candidate, False
            if budget[0] < 0:
                restore()
                return None, True

        restore()
        dependents_inside = {v: 0 for v in variables}
        for v in variables:
            for r in refs[v]:
                dependents_inside[r] += 1
        queue = deque(sorted(variables))
        queued = set(variables)
        # Re-evaluation is a cheap first attempt, not the search: it gets a
        # few evaluations per node, so that an odd cycle, on which it never
        # settles, leaves the bound to the search.
        steps = 4 * len(variables) + 16
        while queue and steps > 0:
            v = queue.popleft()
            queued.discard(v)
            steps -= 1
            budget[0] -= 1
            value = self._compute_truth(nodes[v])
            if value != nodes[v].truth_value:
                nodes[v].truth_value = value
                for d in sorted(nodes[v].dependents):
                    if d in present and d not in queued:
                        queued.add(d)
                        queue.append(d)
        if not queue and consistent(variables) and self._founded_in(variables, inside):
            solution = {v: nodes[v].truth_value for v in variables}
            restore()
            return solution, False
        restore()

        order = sorted(variables, key=lambda v: (-dependents_inside[v], v))
        position = {v: i for i, v in enumerate(order)}
        check_at: list[list[str]] = [[] for _ in order]
        for v in order:
            check_at[max([position[v]] + [position[r] for r in refs[v]])].append(v)
        flip = {"IN": "OUT", "OUT": "IN"}
        tried = [0] * len(order)  # 0: present value next, 1: the other, 2: both done
        i = 0
        while 0 <= i < len(order):
            if tried[i] == 2:
                tried[i] = 0
                i -= 1
                if i >= 0:
                    tried[i] += 1
                continue
            v = order[i]
            nodes[v].truth_value = present[v] if tried[i] == 0 else flip[present[v]]
            if not consistent(check_at[i]):
                tried[i] += 1
            elif i + 1 < len(order) or self._founded_in(variables, inside):
                i += 1
            else:
                tried[i] += 1  # complete and consistent, but held IN by itself
            if budget[0] < 0:
                break
        solution = {v: nodes[v].truth_value for v in order} if i == len(order) else None
        restore()
        return solution, solution is None and budget[0] < 0

    def _evaluate(self, node: Node) -> str:
        """The value the definition gives a node after an edit of it.

        A node a user has retracted is OUT, whatever its justifications
        say, until it is asserted, and has no supporting justification; a
        premise is otherwise IN; a derived node is IN where some
        justification is valid.
        """
        if node.metadata.get("_retracted"):
            node.supporting_justification = None
            return "OUT"
        if not node.justifications:
            return "IN"
        return self._compute_truth(node)

    def _compute_truth(self, node: Node) -> str:
        """Compute truth value from justifications.

        A node is IN if ANY justification is valid.  Prefers the newest
        (last-added) valid justification as the designated support.
        """
        if not node.justifications:
            return node.truth_value  # premise — keep current value

        for i in range(len(node.justifications) - 1, -1, -1):
            if self._justification_valid(node.justifications[i]):
                node.supporting_justification = i
                return "IN"
        node.supporting_justification = None
        return "OUT"

    def _justification_valid(self, j: Justification) -> bool:
        """Check if a justification is currently valid.

        SL: all antecedents (inlist) must be IN AND all outlist must be OUT.
        This enables non-monotonic reasoning: "believe X unless Y."
        """
        if j.type in ("SL", "CP"):
            inlist_ok = all(
                a in self.nodes and self.nodes[a].truth_value == "IN"
                for a in j.antecedents
            )
            outlist_ok = all(
                o not in self.nodes or self.nodes[o].truth_value == "OUT"
                for o in j.outlist
            )
            return inlist_ok and outlist_ok
        return False

    def _log(self, action: str, target: str, value: str) -> None:
        """Record a propagation event."""
        self.log.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "action": action,
            "target": target,
            "value": value,
        })
