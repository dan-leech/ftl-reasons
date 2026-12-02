"""MCP server for ftl-reasons — exposes belief network tools over stdio.

Usage:
    reasons-mcp                              # auto-discover reasons.db
    REASONS_DB=/path/to/reasons.db reasons-mcp  # explicit path

Add to Claude Code:
    claude mcp add reasons -- reasons-mcp
    claude mcp add reasons -e REASONS_DB=/path/to/reasons.db -- reasons-mcp
"""

import json
import os

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    raise ImportError(
        "The 'mcp' package is required for the MCP server. "
        "Install with: pip install 'ftl-reasons[mcp]'"
    )

from reasons import api
from reasons.model_calls import ModelCallsRefused

mcp = FastMCP("reasons")

_db: str | None = None


def _find_db() -> str:
    """Walk up from cwd looking for reasons.db, matching CLI behavior."""
    if os.environ.get("REASONS_DB"):
        return os.environ["REASONS_DB"]
    d = os.getcwd()
    while True:
        candidate = os.path.join(d, "reasons.db")
        if os.path.exists(candidate):
            return candidate
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return api.DEFAULT_DB


def _get_db() -> str:
    """Return the resolved database path, discovering lazily if needed."""
    global _db
    if _db is None:
        _db = _find_db()
    return _db


# --- Tier 1: Core ---


@mcp.tool()
def search(query: str, output_format: str = "markdown", depth: int = 1,
           include_out: bool = False, limit: int = 0, offset: int = 0) -> str:
    """Search beliefs by text with neighbor expansion.

    Args:
        query: Search terms (matches all terms in any order)
        output_format: Output format — "markdown", "json", "minimal", or "names-only"
        depth: Hops to expand along justification chains (default 1)
        include_out: Include OUT (retracted) beliefs in results (default: false)
        limit: Maximum number of matched results (0 for no limit)
        offset: Number of matched results to skip
    """
    return api.search(query, db_path=_get_db(), format=output_format, depth=depth,
                      include_out=include_out, limit=limit or None, offset=offset)


@mcp.tool()
def show(node_id: str) -> str:
    """Get full details for a belief: text, truth value, justifications, and dependents.

    Args:
        node_id: The belief identifier (e.g. "ansible-is-declarative")
    """
    try:
        return json.dumps(api.show_node(node_id, db_path=_get_db()), indent=2)
    except KeyError:
        return json.dumps({"error": f"Node '{node_id}' not found"})


@mcp.tool()
def explain(node_id: str) -> str:
    """Trace why a belief is IN or OUT by walking its justification chain.

    Args:
        node_id: The belief identifier to explain
    """
    try:
        return json.dumps(api.explain_node(node_id, db_path=_get_db()), indent=2)
    except KeyError:
        return json.dumps({"error": f"Node '{node_id}' not found"})


@mcp.tool()
def list_beliefs(status: str = "", premises_only: bool = False, namespace: str = "",
                 limit: int = 0, offset: int = 0,
                 output_format: str = "json") -> str:
    """List beliefs in the network with optional filters.

    Args:
        status: Filter by truth value — "IN", "OUT", or empty for all
        premises_only: Only show premise nodes (no derived beliefs)
        namespace: Filter by namespace prefix
        limit: Maximum number of results (0 for all)
        offset: Number of results to skip
        output_format: "json" (default) or "names-only" for bare IDs
    """
    result = api.list_nodes(
        status=status or None,
        premises_only=premises_only,
        namespace=namespace or None,
        limit=limit or None,
        offset=offset,
        db_path=_get_db(),
    )
    if output_format == "names-only":
        return "\n".join(n["id"] for n in result["nodes"])
    return json.dumps(result, indent=2)


@mcp.tool()
def add(node_id: str, text: str, sl: str = "", unless: str = "", label: str = "") -> str:
    """Add a belief to the network. Without sl, adds as a premise. With sl, adds as derived.

    Args:
        node_id: Identifier for the new belief (e.g. "ansible-is-declarative")
        text: The belief text
        sl: Comma-separated antecedent node IDs for SL justification (empty = premise)
        unless: Comma-separated outlist node IDs (must be OUT for justification to hold)
        label: Optional justification label
    """
    try:
        result = api.add_node(node_id, text, sl=sl, unless=unless, label=label, db_path=_get_db())
        return json.dumps(result, indent=2)
    except (ValueError, KeyError) as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def retract(node_id: str, reason: str = "") -> str:
    """Retract a belief, cascading OUT to all dependents.

    Args:
        node_id: The belief to retract
        reason: Why this belief is being retracted
    """
    try:
        return json.dumps(api.retract_node(node_id, reason=reason, db_path=_get_db()), indent=2)
    except KeyError:
        return json.dumps({"error": f"Node '{node_id}' not found"})


@mcp.tool()
def assert_belief(node_id: str) -> str:
    """Assert a retracted belief back to IN, cascading restoration to dependents.

    Args:
        node_id: The belief to assert
    """
    try:
        return json.dumps(api.assert_node(node_id, db_path=_get_db()), indent=2)
    except KeyError:
        return json.dumps({"error": f"Node '{node_id}' not found"})


# --- Tier 2: Reasoning ---


@mcp.tool()
def what_if(node_id: str, action: str = "retract", text: str = "",
            new_id: str = "") -> str:
    """Simulate retracting, asserting, or superseding a belief without modifying the database.

    Shows the cascade: which beliefs would change truth values.

    Args:
        node_id: The belief to simulate
        action: "retract", "assert", or "supersede"
        text: Replacement text (required for supersede)
        new_id: ID for the replacement node (supersede only, auto-generated if empty)
    """
    try:
        if action == "assert":
            result = api.what_if_assert(node_id, db_path=_get_db())
        elif action == "supersede":
            if not text:
                return json.dumps({"error": "text is required for what_if supersede"})
            result = api.what_if_supersede(node_id, text, new_id=new_id or None,
                                           db_path=_get_db())
        else:
            result = api.what_if_retract(node_id, db_path=_get_db())
        return json.dumps(result, indent=2)
    except KeyError:
        return json.dumps({"error": f"Node '{node_id}' not found"})


@mcp.tool()
def add_justification(node_id: str, sl: str = "", unless: str = "", label: str = "") -> str:
    """Add an additional justification to an existing belief.

    Can bring an OUT belief back to IN if the new justification is satisfied.

    Args:
        node_id: The belief to add a justification to
        sl: Comma-separated antecedent node IDs
        unless: Comma-separated outlist node IDs
        label: Optional justification label
    """
    try:
        result = api.add_justification(node_id, sl=sl, unless=unless, label=label, db_path=_get_db())
        return json.dumps(result, indent=2)
    except (ValueError, KeyError) as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def nogood(node_ids: list[str]) -> str:
    """Record a contradiction between beliefs and trigger backtracking.

    The TMS will retract the weakest premise to resolve the contradiction.

    Args:
        node_ids: List of belief IDs that form a contradiction
    """
    try:
        return json.dumps(api.add_nogood(node_ids, db_path=_get_db()), indent=2)
    except KeyError as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def trace(node_id: str) -> str:
    """Find all root premises a belief ultimately depends on.

    Args:
        node_id: The belief to trace
    """
    try:
        return json.dumps(api.trace_assumptions(node_id, db_path=_get_db()), indent=2)
    except KeyError:
        return json.dumps({"error": f"Node '{node_id}' not found"})


@mcp.tool()
def compact(budget: int = 500, include_out: bool = False,
            output_format: str = "default") -> str:
    """Get a token-budgeted summary of the entire belief network.

    Args:
        budget: Maximum token budget for the summary
        include_out: Include OUT (retracted) beliefs in summary (default: false)
        output_format: "default" or "names-only" for bare IDs (900x compression)
    """
    return api.compact(budget=budget, include_out=include_out, format=output_format,
                       db_path=_get_db())


# --- Tier 3: Proposals ---


@mcp.tool()
def propose_update(belief_ids: list[str] | None = None, model: str = "claude",
                   stale_only: bool = False, namespace: str = "",
                   sample: int = 0, proposer: str = "llm",
                   store: bool = True) -> str:
    """Run LLM-driven review of beliefs and create proposals for updates/retractions.

    Sends beliefs to an LLM for evaluation. Each proposed change is stored
    as a pending proposal (retract or supersede) in the proposals table.

    Args:
        belief_ids: Specific belief IDs to evaluate (default: all IN beliefs)
        model: LLM model to use (default: "claude")
        stale_only: Only evaluate beliefs flagged as stale
        namespace: Filter by namespace prefix (empty for all)
        sample: Randomly sample N beliefs (0 for all)
        proposer: Identity for stored proposals (default: "llm")
        store: Store proposals in the proposals table (default: true)
    """
    try:
        result = api.propose_update(
            belief_ids=belief_ids or None,
            model=model,
            stale_only=stale_only,
            namespace=namespace or None,
            sample=sample or None,
            db_path=_get_db(),
        )

        output = {
            "reviewed": result["reviewed"],
            "llm_proposals": len(result["proposals"]),
            "timestamp": result["timestamp"],
        }

        if store and result["proposals"]:
            store_result = api.store_llm_proposals(
                result, proposer=proposer, db_path=_get_db(),
            )
            output["stored"] = store_result["stored"]
            output["skipped"] = store_result["skipped"]
            output["stored_count"] = store_result["count"]
        else:
            output["proposals"] = result["proposals"]

        return json.dumps(output, indent=2)
    except ModelCallsRefused as e:
        # A BaseException, so the handler below does not take it; a refused
        # tool call answers with the refusal instead of ending the server.
        return json.dumps({"error": str(e), "model_calls_refused": True})
    except (KeyError, ValueError, RuntimeError, OSError) as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def propose_retract(target_id: str, reason: str = "", failure_mode: str = "",
                    basis: str = "prior-knowledge", evidence: str = "",
                    proposer: str = "", tags: list[str] | None = None) -> str:
    """Propose retracting a belief without changing truth values.

    Computes cascade impact and stores a pending proposal for review.

    Args:
        target_id: The belief to propose retracting
        reason: Why this belief should be retracted
        failure_mode: How the belief fails (e.g. "outdated", "incorrect")
        basis: Evidential basis (default: "prior-knowledge")
        evidence: Supporting evidence for the retraction
        proposer: Who is making this proposal
        tags: Access control tags for this proposal
    """
    try:
        result = api.propose_retraction(
            target_id, reason=reason, failure_mode=failure_mode,
            basis=basis, evidence=evidence, proposer=proposer,
            tags=tags, db_path=_get_db(),
        )
        return json.dumps(result, indent=2)
    except (KeyError, ValueError) as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def propose_supersede(old_id: str, new_text: str, new_id: str = "",
                      reason: str = "", failure_mode: str = "",
                      basis: str = "prior-knowledge", evidence: str = "",
                      proposer: str = "",
                      tags: list[str] | None = None) -> str:
    """Propose superseding a belief with updated text.

    The old belief would be retracted and a new one created with the same
    justification structure. Computes cascade impact.

    Args:
        old_id: The belief to supersede
        new_text: Replacement belief text
        new_id: ID for the replacement (auto-generated as {old_id}-vN if empty)
        reason: Why this belief should be superseded
        failure_mode: How the original belief fails
        basis: Evidential basis (default: "prior-knowledge")
        evidence: Supporting evidence
        proposer: Who is making this proposal
        tags: Access control tags for this proposal
    """
    try:
        result = api.propose_supersession(
            old_id, new_text, new_id=new_id or None,
            reason=reason, failure_mode=failure_mode,
            basis=basis, evidence=evidence, proposer=proposer,
            tags=tags, db_path=_get_db(),
        )
        return json.dumps(result, indent=2)
    except (KeyError, ValueError) as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def propose_add(node_id: str, text: str, sl: str = "", unless: str = "",
                label: str = "", source: str = "", source_url: str = "",
                reason: str = "", failure_mode: str = "",
                basis: str = "prior-knowledge", evidence: str = "",
                proposer: str = "",
                tags: list[str] | None = None) -> str:
    """Propose adding a new belief to the network.

    Does not modify the network. Stores the proposed node configuration
    for later review and acceptance.

    Args:
        node_id: Identifier for the proposed belief
        text: The belief text
        sl: Comma-separated antecedent node IDs for SL justification
        unless: Comma-separated outlist node IDs
        label: Optional justification label
        source: Source reference
        source_url: Source URL
        reason: Why this belief should be added
        failure_mode: Potential failure modes
        basis: Evidential basis (default: "prior-knowledge")
        evidence: Supporting evidence
        proposer: Who is making this proposal
        tags: Access control tags for this proposal
    """
    try:
        result = api.propose_addition(
            node_id, text, sl=sl, unless=unless, label=label,
            source=source, source_url=source_url,
            reason=reason, failure_mode=failure_mode,
            basis=basis, evidence=evidence, proposer=proposer,
            tags=tags, db_path=_get_db(),
        )
        return json.dumps(result, indent=2)
    except (KeyError, ValueError) as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def propose_nogood(node_ids: list[str], reason: str = "",
                   basis: str = "prior-knowledge", evidence: str = "",
                   proposer: str = "",
                   tags: list[str] | None = None) -> str:
    """Propose a contradiction (nogood) between beliefs.

    On acceptance, triggers dependency-directed backtracking to retract
    the weakest premise. Does not modify the network until accepted.

    Args:
        node_ids: List of node IDs that form the contradiction (at least 2)
        reason: Why these nodes are contradictory
        basis: Evidential basis (default: "prior-knowledge")
        evidence: Supporting evidence
        proposer: Who is making this proposal
        tags: Access control tags for this proposal
    """
    try:
        result = api.propose_nogood(
            node_ids, reason=reason, basis=basis,
            evidence=evidence, proposer=proposer,
            tags=tags, db_path=_get_db(),
        )
        return json.dumps(result, indent=2)
    except (KeyError, ValueError) as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def list_proposals(proposal_status: str = "pending", target_id: str = "",
                   proposer: str = "", tag: str = "") -> str:
    """List proposals with optional filters.

    Args:
        proposal_status: Filter by status — "pending", "accepted", "rejected", "withdrawn", "stale", or empty for all
        target_id: Filter by target belief ID
        proposer: Filter by proposer
        tag: Filter by tag
    """
    result = api.list_proposals(
        status=proposal_status or None,
        target_id=target_id or None,
        proposer=proposer or None,
        tag=tag or None,
        db_path=_get_db(),
    )
    return json.dumps(result, indent=2)


@mcp.tool()
def show_proposal(proposal_id: str) -> str:
    """Show full details of a proposal including snapshot, impact, and resolution history.

    Args:
        proposal_id: The proposal identifier (e.g. "prop-node-id-retract-0")
    """
    try:
        result = api.show_proposal(proposal_id, db_path=_get_db())
        return json.dumps(result, indent=2)
    except KeyError:
        return json.dumps({"error": f"Proposal '{proposal_id}' not found"})


@mcp.tool()
def accept_proposal(proposal_id: str, voter: str = "") -> str:
    """Accept a pending proposal — applies the change after drift re-validation.

    Re-validates the proposal against the live network state. If the target
    has changed since the proposal was created (drift), the proposal is
    marked stale instead of applied.

    Args:
        proposal_id: The proposal to accept
        voter: Who is accepting this proposal
    """
    try:
        result = api.accept_proposal(
            proposal_id, voter=voter, db_path=_get_db(),
        )
        return json.dumps(result, indent=2)
    except (KeyError, ValueError) as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def reject_proposal(proposal_id: str, voter: str = "",
                    reason: str = "") -> str:
    """Reject a pending proposal without changing truth values.

    Args:
        proposal_id: The proposal to reject
        voter: Who is rejecting this proposal
        reason: Why the proposal is being rejected
    """
    try:
        result = api.reject_proposal(
            proposal_id, voter=voter, reason=reason, db_path=_get_db(),
        )
        return json.dumps(result, indent=2)
    except (KeyError, ValueError) as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def withdraw_proposal(proposal_id: str, proposer: str = "") -> str:
    """Withdraw a pending proposal (typically by the original proposer).

    Args:
        proposal_id: The proposal to withdraw
        proposer: Who is withdrawing this proposal
    """
    try:
        result = api.withdraw_proposal(
            proposal_id, proposer=proposer, db_path=_get_db(),
        )
        return json.dumps(result, indent=2)
    except (KeyError, ValueError) as e:
        return json.dumps({"error": str(e)})


# --- Tier 4: Data management ---


@mcp.tool()
def status(output_format: str = "json") -> str:
    """Get a network overview: all nodes with truth values and counts.

    Args:
        output_format: "json" (default) or "names-only" for bare IDs
    """
    result = api.get_status(db_path=_get_db())
    if output_format == "names-only":
        return "\n".join(n["id"] for n in result["nodes"])
    return json.dumps(result, indent=2)


@mcp.tool()
def list_gated(output_format: str = "json") -> str:
    """Find OUT beliefs that are blocked by active outlist gates.

    These are beliefs that would come IN if their blocker was retracted.

    Args:
        output_format: "json" (default) or "names-only" for bare IDs
    """
    result = api.list_gated(db_path=_get_db())
    if output_format == "names-only":
        ids = []
        for blocker_id, info in sorted(result["blockers"].items()):
            ids.append(blocker_id)
            for gated in info["gated"]:
                ids.append(gated["id"])
        return "\n".join(ids)
    return json.dumps(result, indent=2)


@mcp.tool()
def export_markdown() -> str:
    """Export the entire belief network as markdown (beliefs.md format)."""
    return api.export_markdown(db_path=_get_db())


@mcp.tool()
def topics(limit: int = 20) -> str:
    """Extract topic clusters from belief identifiers.

    Args:
        limit: Maximum number of topics to return
    """
    return json.dumps(api.topics(limit=limit, db_path=_get_db()), indent=2)


def main():
    global _db
    _db = _find_db()
    mcp.run()


if __name__ == "__main__":
    main()
