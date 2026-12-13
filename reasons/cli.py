"""CLI for the Reason Maintenance System.

Thin wrappers around reasons.api — each command calls an api function
and formats the result dict for terminal output.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from importlib.metadata import version as _pkg_version

from . import api
from . import model_calls
from .command_scope import command_scope


# Exit code of a command refused because model calls are refused. A command
# that calls a model otherwise exits 0, 1 (an error) or 2 (argparse usage
# error), so 3 tells a caller that nothing was sent to a model without
# parsing stderr. check-links, which calls no model, also exits 3, for
# unstamped links (EXIT_UNSTAMPED_LINKS), and so does check-sources, which
# calls none either, for a broken ground (CHECK_SOURCES_BROKEN).
EXIT_MODEL_CALLS_REFUSED = 3

# Exit code of `model-calls refuse|allow` when the key was changed but
# another connection kept it from reaching the main database file, so a
# copy of that file alone taken now may not show the change. The imports
# that carry a level exit with it too. check-sources, which writes no level,
# exits 4 when something was not judged (CHECK_SOURCES_NOT_JUDGED).
EXIT_KEY_NOT_IN_MAIN_FILE = 4


def _exit_if_level_not_in_main_file(result, args):
    """After an import that carried a model_calls level: exit 4 with the
    warning when the level could not reach the main database file."""
    if result.get("model_calls_in_main_file") is False:
        print(_key_not_in_main_file_warning(args.db, "set from the file"),
              file=sys.stderr)
        sys.exit(EXIT_KEY_NOT_IN_MAIN_FILE)


def _key_not_in_main_file_warning(store, change):
    return (f"Warning: the {model_calls.STORE_KEY} key is {change}, but "
            f"another connection holds {store}, so a copy of its main file "
            f"taken now may not show it; copy it with its -wal file, or "
            f"run the command again once the store is closed")


def cmd_init(args):
    try:
        result = api.init_db(
            force=args.force,
            project_name=getattr(args, "project_name", "") or "",
            **_backend_kwargs(args),
        )
        if "db_path" in result:
            print(f"Initialized RMS database: {result['db_path']}")
        else:
            print(f"Initialized PostgreSQL domain: {result['domain_id']}")
    except FileExistsError as e:
        print(f"{e}", file=sys.stderr)
        print("Use --force to reinitialize.", file=sys.stderr)
        sys.exit(1)


def _warn_unsettled(result):
    """Print the components an operation left without a consistent value."""
    for names in result.get("unsettled", []):
        print(f"  Warning: no consistent value for {', '.join(names)} "
              f"(a cycle through an outlist, given the values it rests on); left OUT")
    for names in result.get("undecided", []):
        print(f"  Warning: search stopped before a labelling was found for "
              f"{', '.join(names)}; left OUT")


def _warn_multi_premise(premise_count, any_mode):
    """Print a tip when an SL has 3+ premises and --any was not used."""
    if premise_count >= 3 and not any_mode:
        print(f"  Tip: This SL requires ALL {premise_count} premises to be IN. If any single")
        print("  premise is sufficient, use --any to create separate justifications.")


def cmd_add(args):
    access_tags = None
    if getattr(args, "access_tags", None):
        access_tags = [t.strip() for t in args.access_tags.split(",") if t.strip()]
    try:
        result = api.add_node(
            node_id=args.node_id,
            text=args.text,
            sl=args.sl or "",
            cp=args.cp or "",
            unless=args.unless or "",
            label=args.label or "",
            source=args.source or "",
            source_url=args.source_url or "",
            namespace=getattr(args, "namespace", None),
            any_mode=getattr(args, "any", False),
            access_tags=access_tags,
            example=getattr(args, "example", None),
            source_type=getattr(args, "source_type", None) or "",
            accepted_pr=getattr(args, "accepted_pr", None) or "",
            **_backend_kwargs(args),
        )
        print(f"Added {result['node_id']} [{result['truth_value']}] ({result['type']})")
        _warn_unsettled(result)
        _warn_multi_premise(result.get("premise_count", 0), getattr(args, "any", False))
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_add_justification(args):
    try:
        result = api.add_justification(
            node_id=args.node_id,
            sl=args.sl or "",
            cp=args.cp or "",
            unless=args.unless or "",
            label=args.label or "",
            namespace=getattr(args, "namespace", None),
            any_mode=getattr(args, "any", False),
            **_backend_kwargs(args),
        )
        print(f"Added justification to {result['node_id']}")
        print(f"  Truth value: {result['old_truth_value']} → {result['new_truth_value']}")
        if result["changed"]:
            print(f"  Cascade: {', '.join(result['changed'])}")
        _warn_unsettled(result)
        _warn_multi_premise(result.get("premise_count", 0), getattr(args, "any", False))
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_remove_justification(args):
    try:
        result = api.remove_justification(
            node_id=args.node_id,
            index=args.index,
            **_backend_kwargs(args),
        )
        removed = result["removed"]
        ants = ", ".join(removed["antecedents"])
        label = f" [{removed['label']}]" if removed["label"] else ""
        print(f"Removed justification {args.index} from {result['node_id']}")
        print(f"  Was: {removed['type']}({ants}){label}")
        print(f"  Truth value: {result['old_truth_value']} → {result['new_truth_value']}")
        print(f"  Remaining justifications: {result['remaining']}")
        if result["changed"]:
            print(f"  Cascade: {', '.join(result['changed'])}")
        _warn_unsettled(result)
    except (KeyError, ValueError, IndexError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def _print_cascade(result):
    """Print cascade results, splitting went_out from went_in."""
    went_out = result.get("went_out", [])
    went_in = result.get("went_in", [])
    if went_out:
        print(f"  Went OUT ({len(went_out)}):")
        for nid in went_out:
            print(f"    [-] {nid}")
    if went_in:
        print(f"  Went IN ({len(went_in)}):")
        for nid in went_in:
            print(f"    [+] {nid}")


def _print_restoration_hints(hints):
    """Print hints when multi-premise SL nodes go OUT with surviving premises."""
    for hint in hints:
        surviving = ", ".join(hint["surviving_premises"])
        print(f"  Note: {hint['node_id']} went OUT because its justification required ALL of")
        print(f"    {hint['all_premises']}")
        print(f"    Surviving premises still IN: {surviving}")
        print("    If any single premise is sufficient, restore with:")
        print(f"      reasons add-justification {hint['node_id']} --sl {surviving} --any")


def cmd_retract(args):
    try:
        result = api.retract_node(args.node_id, reason=args.reason or "", **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if not result["changed"]:
        print(f"{args.node_id} is already OUT")
    else:
        print(f"Retracted {args.node_id}")
        _print_cascade(result)
        if result.get("restoration_hints"):
            _print_restoration_hints(result["restoration_hints"])
    _warn_unsettled(result)


def cmd_mark_duplicate(args):
    if getattr(args, "pg", None) or os.environ.get("REASONS_PG_CONNINFO"):
        print("Error: mark-duplicate is not supported with --pg (no PgApi implementation)", file=sys.stderr)
        sys.exit(1)
    try:
        result = api.mark_duplicate(
            args.source_id,
            args.canonical_id,
            db_path=args.db,
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Marked {result['source_id']} as duplicate of {result['canonical_id']}")
    print(f"  Status: Retracted with metadata duplicate_of={result['canonical_id']}")
    if result["changed"]:
        went_out = [nid for nid in result["changed"] if nid != args.source_id]
        if went_out:
            print(f"  Cascade: {len(went_out)} dependent belief(s) went OUT")


def cmd_mark_superseded(args):
    if getattr(args, "pg", None) or os.environ.get("REASONS_PG_CONNINFO"):
        print("Error: mark-superseded is not supported with --pg (no PgApi implementation)", file=sys.stderr)
        sys.exit(1)
    try:
        result = api.mark_superseded(
            args.old_id,
            args.new_id,
            db_path=args.db,
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Marked {result['old_id']} as superseded by {result['new_id']}")
    print(f"  Status: Retracted with metadata superseded_by={result['new_id']}")
    if result["changed"]:
        went_out = [nid for nid in result["changed"] if nid != args.old_id]
        if went_out:
            print(f"  Cascade: {len(went_out)} dependent belief(s) went OUT")


def cmd_defeat_justification(args):
    if getattr(args, "pg", None) or os.environ.get("REASONS_PG_CONNINFO"):
        print("Error: defeat-justification is not supported with --pg (no PgApi implementation)", file=sys.stderr)
        sys.exit(1)
    try:
        result = api.defeat_justification(
            args.node_id,
            args.justification_index,
            args.reason,
            defeater_type=args.type or "invalid-inference",
            defeater_id=getattr(args, "defeater_id", None),
            defeat_reason_type=getattr(args, "reason_type", None) or "",
            db_path=args.db,
        )
    except (KeyError, ValueError, IndexError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    dtype = result['defeater_type']
    rtype = result.get('defeat_reason_type', '')
    label = f"{dtype}, {rtype}" if rtype else dtype
    print(f"Defeated justification {result['justification_index']} of {result['node_id']}")
    print(f"  Defeater: {result['defeater_id']} ({label})")
    if result["changed"]:
        went_out = [nid for nid in result["changed"] if nid != result["node_id"]]
        if result["node_id"] in result["changed"]:
            print(f"  {result['node_id']} went OUT")
        if went_out:
            print(f"  Cascade: {len(went_out)} dependent belief(s) affected")


def cmd_defeat_with_scope(args):
    if getattr(args, "pg", None) or os.environ.get("REASONS_PG_CONNINFO"):
        print("Error: defeat-with-scope is not supported with --pg", file=sys.stderr)
        sys.exit(1)

    import json as json_mod
    scope_path = Path(args.scope_file)
    if not scope_path.exists():
        print(f"Error: file not found: {args.scope_file}", file=sys.stderr)
        sys.exit(1)

    data = json_mod.loads(scope_path.read_text())
    scope_findings = data.get("scope_findings", [])
    missing_property = data.get("missing_property", "")

    if not scope_findings:
        print("Error: scope_findings is empty in the provided file", file=sys.stderr)
        sys.exit(1)
    if not missing_property:
        print("Error: missing_property is empty in the provided file", file=sys.stderr)
        sys.exit(1)

    reason_type = getattr(args, "reason_type", None) or data.get("defeat_reason_type", "")

    try:
        result = api.defeat_with_scope(
            args.node_id,
            args.justification_index,
            scope_findings,
            missing_property,
            defeater_type=args.type or "invalid-inference",
            defeater_id=getattr(args, "defeater_id", None),
            defeat_reason_type=reason_type,
            db_path=args.db,
        )
    except (KeyError, ValueError, IndexError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Defeated justification {result['justification_index']} of {result['node_id']}")
    dtype = result['defeater_type']
    rtype = result.get('defeat_reason_type', '')
    label = f"{dtype}, {rtype}" if rtype else dtype
    print(f"  Defeater: {result['defeater_id']} ({label})")
    print(f"  Scope beliefs: {len(result['scope_belief_ids'])}")
    for sid in result["scope_belief_ids"]:
        print(f"    - {sid}")
    if result["changed"]:
        went_out = [nid for nid in result["changed"] if nid != result["node_id"]]
        if result["node_id"] in result["changed"]:
            print(f"  {result['node_id']} went OUT")
        if went_out:
            print(f"  Cascade: {len(went_out)} dependent belief(s) affected")


def cmd_migrate_defeaters(args):
    if getattr(args, "pg", None) or os.environ.get("REASONS_PG_CONNINFO"):
        print("Error: migrate-defeaters is not supported with --pg (no PgApi implementation)", file=sys.stderr)
        sys.exit(1)

    node_ids = getattr(args, "node_ids", None) or None
    dry_run = not args.apply

    result = api.migrate_retract_to_defeaters(
        node_ids=node_ids, dry_run=dry_run, db_path=args.db,
    )

    if dry_run:
        print("Dry run — no changes applied")
        print()

    if result["migrated"]:
        print(f"{'Would migrate' if dry_run else 'Migrated'}: {len(result['migrated'])}")
        for m in result["migrated"]:
            defeater = m.get("defeater_id", f"migrated-retraction-{m['id']}-j{m['justification_index']}")
            print(f"  {m['id']} j{m['justification_index']} -> {defeater}")
            print(f"    Reason: {m['retract_reason']}")

    if result["skipped"]:
        print(f"Skipped: {len(result['skipped'])}")
        for s in result["skipped"]:
            print(f"  {s['id']}: {s['reason']}")

    if result["errors"]:
        print(f"Errors: {len(result['errors'])}")
        for e in result["errors"]:
            print(f"  {e['id']}: {e['reason']}")

    if not result["migrated"] and not result["skipped"] and not result["errors"]:
        print("No candidates found")


def cmd_classify_defeaters(args):
    if getattr(args, "pg", None) or os.environ.get("REASONS_PG_CONNINFO"):
        print("Error: classify-defeaters is not supported with --pg", file=sys.stderr)
        sys.exit(1)

    dry_run = not args.apply
    result = api.classify_defeat_reason_types(
        defeater_type_filter=getattr(args, "type", None),
        model=args.model,
        timeout=args.timeout,
        dry_run=dry_run,
        db_path=args.db,
    )

    if dry_run:
        print("Dry run — no changes applied")
        print()

    if result["classified"]:
        print(f"{'Would classify' if dry_run else 'Classified'}: {len(result['classified'])}")
        for c in result["classified"]:
            print(f"  {c['id']}: {c['defeat_reason_type']}")

    if result["skipped"]:
        print(f"Skipped: {len(result['skipped'])}")
        for s in result["skipped"]:
            print(f"  {s['id']}: {s['reason']}")

    if result["errors"]:
        print(f"Errors: {len(result['errors'])}")
        for e in result["errors"]:
            print(f"  {e['id']}: {e['reason']}")

    if not result["classified"] and not result["skipped"] and not result["errors"]:
        print("No unclassified defeaters found")


def cmd_assert(args):
    try:
        result = api.assert_node(args.node_id, **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if not result["changed"] and result.get("truth_value") == "OUT":
        print(f"{args.node_id} stays OUT: no justification of it is valid")
    elif not result["changed"]:
        print(f"{args.node_id} is already IN")
    else:
        print(f"Asserted {args.node_id}")
        _print_cascade(result)
    _warn_unsettled(result)


def _print_what_if_results(result, action, node_id):
    """Shared output formatting for what-if retract and assert."""
    if not result["retracted"] and not result["restored"]:
        verb = "Retracting" if action == "retract" else "Asserting"
        print(f"{verb} {node_id} would affect no other nodes.")
        return

    verb = "retracted" if action == "retract" else "asserted"
    print(f"What if '{node_id}' were {verb}?\n")

    if result["retracted"]:
        print("  Would go OUT:")
        current_depth = 0
        for item in result["retracted"]:
            if item["depth"] != current_depth:
                current_depth = item["depth"]
                print(f"  --- depth {current_depth} ---")
            deps = f"  ({item['dependents']} dependents)" if item["dependents"] else ""
            text = item["text"][:80]
            print(f"  [-] {item['id']}: {text}{deps}")

    if result["restored"]:
        if result["retracted"]:
            print()
        print("  Would go IN:")
        current_depth = 0
        for item in result["restored"]:
            if item["depth"] != current_depth:
                current_depth = item["depth"]
                print(f"  --- depth {current_depth} ---")
            deps = f"  ({item['dependents']} dependents)" if item["dependents"] else ""
            text = item["text"][:80]
            print(f"  [+] {item['id']}: {text}{deps}")

    parts = []
    if result["retracted"]:
        parts.append(f"{len(result['retracted'])} would go OUT")
    if result["restored"]:
        parts.append(f"{len(result['restored'])} would go IN")
    print(f"\nTotal: {', '.join(parts)} (database NOT modified)")


def cmd_what_if(args):
    action = args.action
    try:
        if action == "retract":
            result = api.what_if_retract(args.node_id, **_backend_kwargs(args))
            if result.get("already_out"):
                print(f"{args.node_id} is already OUT — nothing to simulate.")
                return
        elif action == "supersede":
            text = getattr(args, "text", None)
            if not text:
                print("Error: --text is required for what-if supersede",
                      file=sys.stderr)
                sys.exit(1)
            custom_new_id = getattr(args, "new_id", None)
            result = api.what_if_supersede(
                args.node_id, text, new_id=custom_new_id,
                **_backend_kwargs(args))
            if result.get("already_out"):
                print(f"{args.node_id} is already OUT — nothing to simulate.")
                return
        else:
            result = api.what_if_assert(args.node_id, **_backend_kwargs(args))
            if result.get("already_in"):
                print(f"{args.node_id} is already IN — nothing to simulate.")
                return
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if action == "supersede":
        print(f"What if '{args.node_id}' were superseded by '{result['new_id']}'?\n")
        if result["retracted"] or result["restored"]:
            _print_what_if_results(result, action, args.node_id)
        else:
            print(f"Superseding {args.node_id} would affect no other nodes.")
            print(f"\nTotal: {args.node_id} → {result['new_id']} (database NOT modified)")
    else:
        _print_what_if_results(result, action, args.node_id)


def cmd_status(args):
    show_all = getattr(args, "all", False)
    namespace = getattr(args, "namespace", None)
    status_filter = getattr(args, "status", None)
    premises_only = getattr(args, "premises", False)
    limit = getattr(args, "limit", None)
    offset = getattr(args, "offset", 0)
    fmt = getattr(args, "format", "full")

    result = api.get_status(
        visible_to=_parse_visible_to(args),
        namespace=namespace,
        status_filter=status_filter,
        premises_only=premises_only,
        limit=limit,
        offset=offset,
        **_backend_kwargs(args),
    )

    if result["total"] == 0:
        print("No nodes in the network.")
        return

    if fmt == "names-only":
        for node in result["nodes"]:
            print(node["id"])
        return

    # Summary header (always shown)
    print(f"Beliefs: {result['in_count']} IN / {result['out_count']} OUT / {result['total']} total")
    print(f"  Premises: {result['premise_count']}  Derived: {result['derived_count']}")
    if result["challenged_count"]:
        print(f"  Challenged: {result['challenged_count']}")
    if result["superseded_count"]:
        print(f"  Superseded: {result['superseded_count']}")

    if result["by_namespace"]:
        print(f"\nNamespaces ({len(result['by_namespace'])}):")
        for ns in sorted(result["by_namespace"],
                         key=lambda k: -result["by_namespace"][k]["total"]):
            stats = result["by_namespace"][ns]
            print(f"  {ns:40s} {stats['in']:4d} IN / {stats['total']} total")

    # Node listing (only with --all or filters)
    if show_all or namespace or status_filter or premises_only or limit:
        shown = result["nodes"]
        if not shown:
            print("\nNo matching nodes.")
            return
        print(f"\nNodes ({len(shown)}" +
              (f" of {result['total']}" if limit else "") + "):")
        for node in shown:
            marker = "+" if node["truth_value"] == "IN" else "-"
            jcount = node["justification_count"]
            jinfo = f"  ({jcount} justification{'s' if jcount != 1 else ''})" if jcount else "  (premise)"
            print(f"  [{marker}] {node['id']}: {node['text']}{jinfo}")


def cmd_stats(args):
    import json as _json

    result = api.get_stats(**_backend_kwargs(args))
    if getattr(args, "json", False):
        print(_json.dumps(result, indent=2))
        return
    print(
        f"Beliefs:        {result['in_count']} IN, {result['out_count']} OUT ({result['total']} total)"
    )
    print(f"  Premises:     {result['premise_count']}")
    print(f"  Derived:      {result['derived_count']}")
    print(f"  Blocked:      {result['blocked_count']}")
    print(f"  Blockers:     {result['blocker_count']}")
    print(f"Nogoods:        {result['nogood_count']}")


def cmd_show(args):
    visible_to = _parse_visible_to(args)
    try:
        node = api.show_node(args.node_id, visible_to=visible_to, **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except PermissionError as e:
        print(f"Access denied: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"ID:     {node['id']}")
    print(f"Text:   {node['text']}")
    print(f"Status: {node['truth_value']}")
    if node["source"]:
        print(f"Source: {node['source']}")
    if node.get("source_url"):
        print(f"URL:    {node['source_url']}")
    if node["source_hash"]:
        print(f"Hash:   {node['source_hash']}")
    if node["metadata"].get("source_type"):
        print(f"Source type: {node['metadata']['source_type']}")
    if node["metadata"].get("accepted_pr"):
        print(f"Accepted PR: {node['metadata']['accepted_pr']}")
    if node["metadata"].get("pinned_sha"):
        sha = node["metadata"]["pinned_sha"][:12]
        lines = node["metadata"].get("pinned_lines", "")
        line_info = f" (lines {lines})" if lines else ""
        print(f"Pinned: {sha}{line_info}")

    if node["justifications"]:
        print(f"\nJustifications ({len(node['justifications'])}):")
        for j in node["justifications"]:
            ants = ", ".join(j["antecedents"])
            label = f" [{j['label']}]" if j["label"] else ""
            print(f"  {j['type']}({ants}){label}")
            if j.get("suspect"):
                print(f"    suspect: {', '.join(j['suspect'])} (text changed since this justification was written)")
    else:
        print("\nPremise (no justifications)")

    if node["metadata"].get("retract_reason"):
        print(f"\nRetract reason: {node['metadata']['retract_reason']}")

    record = node["metadata"].get("source_break")
    if record and record.get("status") not in ("reviewed", "ended"):
        print(f"\nSource break ({record['status'].replace('_', ' ')}):")
        _print_source_break(record, node["id"], "  ")

    if node["metadata"].get("example"):
        indented = node["metadata"]["example"].replace("\n", "\n  ")
        print(f"\nExample:\n  {indented}")

    timestamps = []
    for ts_key in ("created_at", "updated_at", "reviewed_at", "verified_at", "retracted_at"):
        ts_val = node.get(ts_key, "")
        if ts_val:
            label = ts_key.replace("_", " ").title().replace(" At", "")
            timestamps.append((label, ts_val))
    if timestamps:
        print()
        for label, val in timestamps:
            print(f"{label}: {val}")

    if node.get("tags"):
        print(f"\nTags: {', '.join(node['tags'])}")

    if node.get("sources"):
        print(f"\nSources ({len(node['sources'])}):")
        for s in node["sources"]:
            parts = [s["source_ref"]]
            if s.get("source_type"):
                parts.append(f"[{s['source_type']}]")
            if s.get("label"):
                parts.append(f"({s['label']})")
            print(f"  {' '.join(parts)}")

    if node["dependents"]:
        print(f"\nDependents: {', '.join(node['dependents'])}")


def cmd_tag(args):
    try:
        result = api.add_tags(args.node_id, args.tags, **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Tags for {result['node_id']}: {', '.join(result['tags'])}")


def cmd_untag(args):
    try:
        result = api.remove_tags(args.node_id, args.tags, **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    if result["removed"]:
        print(f"Removed: {', '.join(result['removed'])}")
    print(f"Tags for {result['node_id']}: {', '.join(result['tags']) or '(none)'}")


def cmd_tags(args):
    try:
        result = api.get_tags(args.node_id, **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    if not result["tags"]:
        print(f"{args.node_id} has no tags.")
        return
    for tag in result["tags"]:
        print(f"  {tag}")


def cmd_add_source(args):
    try:
        result = api.add_source(
            args.node_id,
            args.source_ref,
            source_type=getattr(args, "type", ""),
            source_url=getattr(args, "url", ""),
            label=getattr(args, "label", ""),
            **_backend_kwargs(args),
        )
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Added source #{result['source_id']} to {result['node_id']}")


def cmd_explain(args):
    fmt = getattr(args, "format", "full")
    try:
        result = api.explain_node(args.node_id, visible_to=_parse_visible_to(args), **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except PermissionError as e:
        print(f"Access denied: {e}", file=sys.stderr)
        sys.exit(1)

    if fmt == "names-only":
        for step in result["steps"]:
            print(step["node"])
        return

    for step in result["steps"]:
        nid = step["node"]
        tv = step["truth_value"]
        reason = step["reason"]
        marker = "+" if tv == "IN" else "-"
        line = f"  [{marker}] {nid}: {reason}"
        if "antecedents" in step:
            line += f" — antecedents: {', '.join(step['antecedents'])}"
        if "outlist" in step:
            line += f" — unless: {', '.join(step['outlist'])}"
        if "failed_antecedents" in step:
            line += f" — failed: {', '.join(step['failed_antecedents'])}"
        if "violated_outlist" in step:
            line += f" — violated unless: {', '.join(step['violated_outlist'])}"
        if "suspect" in step:
            line += f" — suspect: {', '.join(step['suspect'])}"
        if step.get("label"):
            line += f" [{step['label']}]"
        print(line)
        if "source_break" in step:
            _print_source_break(step["source_break"], nid, "        ")


def _print_source_break(record, node_id, indent):
    """The evidence of a break by check-sources, and where its review stands."""
    from .source_break import describe
    for e in record.get("evidence", []):
        print(f"{indent}{describe(e)}")
        if e["kind"] == "pinned_text_changed":
            new = e.get("new_hash") or "(lines past the end of the file)"
            print(f"{indent}  lines hash {e['old_hash']} -> {new}")
        elif e["kind"] == "source_gone" and e.get("old_hash"):
            print(f"{indent}  file hash was {e['old_hash']}")
    if record.get("broken_at"):
        print(f"{indent}commit seen: {record.get('commit_seen') or '(not in git)'}; "
              f"retracted {record['broken_at']}")
    if record.get("status") == "awaiting_review":
        print(f"{indent}awaiting review: reasons review-source {node_id}")
    elif record.get("reviewed_by"):
        print(f"{indent}{record['status'].replace('_', ' ')} by {record['reviewed_by']} "
              f"at {record.get('reviewed_at', '')}")


def cmd_convert_to_premise(args):
    try:
        result = api.convert_to_premise(args.node_id, **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Converted {result['node_id']} to premise (stripped {result['old_justifications']} justification(s))")
    if result["changed"]:
        print(f"Changed: {', '.join(result['changed'])}")
    _warn_unsettled(result)


def cmd_summarize(args):
    over = [n.strip() for n in args.over.split(",")]
    try:
        result = api.summarize(
            args.summary_id, args.text, over,
            source=args.source or "",
            **_backend_kwargs(args),
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Created summary {result['summary_id']} [{result['truth_value']}] over {len(result['over'])} nodes")


def cmd_supersede(args):
    new_id = args.new_id
    text = getattr(args, "text", None)
    custom_id = getattr(args, "id", None)

    if text and new_id:
        print("Error: cannot specify both new_id and --text", file=sys.stderr)
        sys.exit(1)
    if not text and not new_id:
        print("Error: either new_id or --text is required", file=sys.stderr)
        sys.exit(1)

    transitive = getattr(args, "transitive", False)

    try:
        if text:
            result = api.supersede_with_text(
                args.old_id, text, new_id=custom_id, db_path=args.db,
                transitive=transitive,
            )
        else:
            result = api.supersede(args.old_id, new_id, transitive=transitive,
                                   **_backend_kwargs(args))
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Superseded {result['old_id']} by {result['new_id']}")
    if result["changed"]:
        print(f"Changed: {', '.join(result['changed'])}")
    _warn_unsettled(result)


def cmd_set_metadata(args):
    try:
        result = api.set_metadata(
            args.node_id, args.key, args.value,
            **_backend_kwargs(args),
        )
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Set {result['key']} on {result['node_id']}")


def cmd_get_metadata(args):
    try:
        node = api.show_node(args.node_id, **_backend_kwargs(args))
    except (KeyError, PermissionError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    metadata = node.get("metadata") or {}
    if args.key:
        if args.key not in metadata:
            print(f"No metadata key '{args.key}' on {args.node_id}", file=sys.stderr)
            sys.exit(1)
        print(metadata[args.key])
    else:
        if not metadata:
            print(f"No metadata on {args.node_id}")
            return
        for k, v in sorted(metadata.items()):
            print(f"{k}: {v}")


def cmd_challenge(args):
    try:
        result = api.challenge(
            args.target_id, args.reason,
            challenge_id=args.id,
            **_backend_kwargs(args),
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Challenged {result['target_id']} with {result['challenge_id']}")
    if result["changed"]:
        print(f"Changed: {', '.join(result['changed'])}")
    _warn_unsettled(result)


def cmd_defend(args):
    try:
        result = api.defend(
            args.target_id, args.challenge_id, args.reason,
            defense_id=args.id,
            **_backend_kwargs(args),
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Defended {result['target_id']} against {result['challenge_id']} with {result['defense_id']}")
    if result["changed"]:
        print(f"Changed: {', '.join(result['changed'])}")
    _warn_unsettled(result)


def cmd_nogood(args):
    try:
        result = api.add_nogood(args.node_ids, **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Recorded {result['nogood_id']}: {', '.join(result['nodes'])}")
    if result["backtracked_to"]:
        print(f"Backtracked to premise: {result['backtracked_to']}")
    if result["changed"]:
        print(f"Retracted: {', '.join(result['changed'])}")
    _warn_unsettled(result)


def cmd_trace_access_tags(args):
    try:
        result = api.trace_access_tags(args.node_id, visible_to=_parse_visible_to(args),
                                        **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except PermissionError as e:
        print(f"Access denied: {e}", file=sys.stderr)
        sys.exit(1)

    if not result["access_tags"]:
        print(f"{args.node_id} has no access tags in its dependency chain (unrestricted).")
        return

    print(f"{args.node_id} depends on data tagged: {', '.join(result['access_tags'])}")


def cmd_trace(args):
    fmt = getattr(args, "format", "full")
    try:
        result = api.trace_assumptions(args.node_id, visible_to=_parse_visible_to(args), **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except PermissionError as e:
        print(f"Access denied: {e}", file=sys.stderr)
        sys.exit(1)

    if not result["premises"]:
        print(f"{args.node_id} is a premise (no dependencies).")
        return

    if fmt == "names-only":
        for pid in result["premises"]:
            print(pid)
        return

    print(f"{args.node_id} rests on {len(result['premises'])} premise(s):")
    for pid in result["premises"]:
        node = api.show_node(pid, **_backend_kwargs(args))
        marker = "+" if node["truth_value"] == "IN" else "-"
        deps = f"  ({len(node['dependents'])} dependents)" if node["dependents"] else ""
        print(f"  [{marker}] {pid}: {node['text'][:80]}{deps}")


def cmd_propagate(args):
    result = api.propagate(**_backend_kwargs(args))
    changed = result["changed"]
    if changed:
        print(f"Updated: {', '.join(changed)}")
    else:
        print("All truth values are current.")
    _warn_unsettled(result)


def cmd_log(args):
    result = api.get_log(last=args.last, **_backend_kwargs(args))

    if not result["entries"]:
        print("No propagation events.")
        return

    for entry in result["entries"]:
        print(f"  {entry['timestamp']}  {entry['action']:10s}  {entry['target']:20s}  {entry['value']}")


def cmd_add_repo(args):
    result = api.add_repo(args.name, args.path, **_backend_kwargs(args))
    print(f"Added repo {result['name']}: {result['path']}")


def cmd_repos(args):
    result = api.list_repos(**_backend_kwargs(args))
    if not result["repos"]:
        print("No repos registered.")
        return
    for name, path in sorted(result["repos"].items()):
        print(f"  {name}: {path}")
    print(f"\n{len(result['repos'])} repo(s)")


def cmd_import_agent(args):
    try:
        result = api.import_agent(
            agent_name=args.agent_name,
            beliefs_file=args.beliefs_file,
            nogoods_file=args.nogoods_file,
            only_in=args.only_in,
            **_backend_kwargs(args),
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Agent '{result['agent']}' imported:")
    if result['created_premise']:
        print(f"  Created premise: {result['active_node']}")
    else:
        print(f"  Premise exists:  {result['active_node']}")
    print(f"  Imported:  {result['claims_imported']} beliefs (as {result['prefix']}*)")
    if result['claims_skipped']:
        print(f"  Skipped:   {result['claims_skipped']} (already in network)")
    if result['claims_retracted']:
        print(f"  Retracted: {result['claims_retracted']} (STALE/OUT in source)")
    if result.get('claims_propagated'):
        print(f"  Propagated: {result['claims_propagated']} (truth values recomputed)")
    if result['nogoods_imported']:
        print(f"  Nogoods:   {result['nogoods_imported']}")
    print(f"\n  To revoke all: reasons retract {result['active_node']}")
    _exit_if_level_not_in_main_file(result, args)


def cmd_sync_agent(args):
    try:
        result = api.sync_agent(
            agent_name=args.agent_name,
            beliefs_file=args.beliefs_file,
            nogoods_file=args.nogoods_file,
            only_in=args.only_in,
            **_backend_kwargs(args),
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Agent '{result['agent']}' synced:")
    if result['created_premise']:
        print(f"  Created premise: {result['active_node']}")
    if result['beliefs_added']:
        print(f"  Added:     {result['beliefs_added']} new beliefs")
    if result['beliefs_updated']:
        print(f"  Updated:   {result['beliefs_updated']} beliefs")
    if result['beliefs_removed']:
        print(f"  Removed:   {result['beliefs_removed']} beliefs (retracted)")
    if result['beliefs_retracted']:
        print(f"  Retracted: {result['beliefs_retracted']} (OUT/STALE in source)")
    if result['beliefs_unchanged']:
        print(f"  Unchanged: {result['beliefs_unchanged']}")
    if result.get('beliefs_propagated'):
        print(f"  Propagated: {result['beliefs_propagated']} (truth values recomputed)")
    if result['nogoods_imported']:
        print(f"  Nogoods:   {result['nogoods_imported']}")
    _exit_if_level_not_in_main_file(result, args)


def cmd_import_beliefs(args):
    try:
        result = api.import_beliefs(
            beliefs_file=args.beliefs_file,
            nogoods_file=args.nogoods_file,
            **_backend_kwargs(args),
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Imported {result['claims_imported']} claims ({result['claims_retracted']} retracted)")
    if result['claims_skipped']:
        print(f"Skipped {result['claims_skipped']} (already in network)")
    if result['nogoods_imported']:
        print(f"Imported {result['nogoods_imported']} nogoods")


def cmd_import_json(args):
    try:
        result = api.import_json(args.json_file, **_backend_kwargs(args))
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Imported {result['nodes_imported']} nodes")
    if result['nogoods_imported']:
        print(f"Imported {result['nogoods_imported']} nogoods")
    _exit_if_level_not_in_main_file(result, args)


def cmd_import_hf(args):
    try:
        result = api.import_hf(
            repo_id=args.repo_id,
            init=args.init,
            token=args.token,
            **_backend_kwargs(args),
        )
    except (RuntimeError, FileExistsError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Imported {result['nodes_imported']} nodes from {result['repo_id']}")
    if result['nogoods_imported']:
        print(f"Imported {result['nogoods_imported']} nogoods")


def cmd_pull(args):
    cmd_import_hf(args)


def cmd_publish(args):
    try:
        result = api.publish_hf(
            repo_id=args.repo_id,
            token=args.token,
            private=getattr(args, "private", False),
            visible_to=_parse_visible_to(args),
            domain=getattr(args, "domain", None),
            license=getattr(args, "license", "mit"),
            base_network=getattr(args, "base_network", None),
            source_repos=getattr(args, "source_repos", None),
            **_backend_kwargs(args),
        )
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Published to {result['url']}")
    for f in result["files_uploaded"]:
        print(f"  uploaded {f}")


def cmd_import_api(args):
    try:
        result = api.import_api(
            url=args.url,
            agent_id=args.agent_id,
            api_key=args.api_key,
            init=args.init,
            **_backend_kwargs(args),
        )
    except (RuntimeError, FileExistsError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Imported {result['nodes_imported']} nodes")
    if result['nogoods_imported']:
        print(f"Imported {result['nogoods_imported']} nogoods")


def cmd_export_api(args):
    try:
        result = api.export_api(
            url=args.url,
            agent_id=args.agent_id,
            api_key=args.api_key,
            **_backend_kwargs(args),
        )
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Exported {result['nodes_exported']} nodes")
    if result['errors']:
        print(f"Errors: {result['errors']}")


def cmd_export(args):
    data = api.export_network(visible_to=_parse_visible_to(args), **_backend_kwargs(args))
    output = json.dumps(data, indent=2)
    if args.output == "-":
        print(output)
    else:
        Path(args.output).write_text(output)
        print(f"Written to {args.output}")


def cmd_export_markdown(args):
    md = api.export_markdown(visible_to=_parse_visible_to(args), **_backend_kwargs(args))
    if args.output == "-":
        print(md)
    else:
        Path(args.output).write_text(md)
        print(f"Written to {args.output}")


def cmd_export_card(args):
    md = api.export_card(
        visible_to=_parse_visible_to(args),
        domain=args.domain,
        license=args.license,
        base_network=args.base_network,
        source_repos=args.source_repos,
        **_backend_kwargs(args),
    )
    if args.output == "-":
        print(md)
    else:
        Path(args.output).write_text(md)
        print(f"Written to {args.output}")


def cmd_hash_sources(args):
    result = api.hash_sources(force=args.force, **_backend_kwargs(args))

    if not result["hashed"]:
        print("No nodes to hash (all sources already have hashes, or source files not found).")
        if not args.force:
            print("Use --force to re-hash nodes that already have hashes.")
        return

    for item in result["hashed"]:
        action = "backfilled" if item["was_empty"] else "re-hashed"
        print(f"  {action}  {item['node_id']}  {item['hash']}  ({item['source']})")

    backfilled = sum(1 for h in result["hashed"] if h["was_empty"])
    rehashed = result["count"] - backfilled
    parts = []
    if backfilled:
        parts.append(f"{backfilled} backfilled")
    if rehashed:
        parts.append(f"{rehashed} re-hashed")
    print(f"\n{', '.join(parts)}")


def cmd_check_stale(args):
    result = api.check_stale(upgrade_hashes=args.upgrade_hashes,
                             git_aware=getattr(args, "git", False),
                             **_backend_kwargs(args))

    if result.get("upgraded"):
        print(f"Upgraded {result['upgraded']} truncated hash(es) to full length.")
    if result.get("sha_bumped"):
        print(f"Auto-bumped {result['sha_bumped']} pinned SHA(s) (content unchanged).")
    if result.get("lines_backfilled"):
        print(f"Stored {result['lines_backfilled']} pinned-lines hash(es).")
    if result.get("lines_unhashed"):
        print(f"NOTE: {result['lines_unhashed']} node(s) pinned to lines have no "
              "lines hash and are checked against the whole file.")
        print("  Run 'reasons check-stale --upgrade-hashes' to store one where "
              "the file is unchanged, or 'reasons check-stale --git' to take it "
              "from the pinned commit.\n")

    moved = result.get("moved", [])
    if not result["stale"] and not moved:
        print(f"All {result['checked']} nodes with sources are fresh.")
        return

    truncated = [i for i in result["stale"] if i.get("reason") == "truncated_hash"]
    stale = [i for i in result["stale"] if i.get("reason") != "truncated_hash"]

    for item in stale:
        if item.get("reason") == "source_deleted":
            print(f"  DELETED  {item['node_id']}")
            print(f"           source: {item['source']}")
        else:
            print(f"  STALE  {item['node_id']}")
            print(f"         source: {item['source']}")
            if item.get("pinned_lines"):
                print(f"         lines: {item['pinned_lines']} (text changed)")
            print(f"         hash: {item['old_hash']} -> {item['new_hash']}")
        print()

    for item in moved:
        start, end = item["new_lines"].split("-")
        print(f"  MOVED  {item['node_id']}")
        print(f"         source: {item['source']}")
        print(f"         lines: {item['old_lines']} -> {item['new_lines']} (text unchanged)")
        if item.get("matches", 1) > 1:
            print(f"         text found in {item['matches']} places; nearest shown")
        print(f"         re-pin: reasons pin-lines {item['node_id']} {start} {end}")
        print()

    if truncated:
        print(f"WARNING: {len(truncated)} node(s) have truncated hashes.")
        print("  Run 'reasons check-stale --upgrade-hashes' to upgrade them.\n")

    fresh = result["checked"] - len(stale) - len(moved)
    if moved:
        print(f"{fresh} fresh, {len(moved)} moved, {len(stale)} stale "
              f"(of {result['checked']} checked)")
    else:
        print(f"{fresh} fresh, {len(stale)} stale (of {result['checked']} checked)")
    if stale:
        sys.exit(1)


def cmd_check_sources(args):
    _require_sqlite(args, "check-sources")
    try:
        result = api.check_sources(node_id=args.node, repo=args.repo,
                                   retract=args.retract, db_path=args.db)
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        from .source_break import describe
        repinned = {p["node_id"]: p for p in result["repinned"]}
        for v in result["broken"]:
            print(f"  BROKEN  {v['node_id']}")
            for e in v["evidence"]:
                print(f"          {describe(e)}")
        for v in result["moved"]:
            if v["node_id"] in repinned:
                done = f"re-pinned at {v['head'][:12]}"
            elif not v["committed"]:
                done = "not re-pinned: the file differs from HEAD"
            else:
                done = "text unchanged; --retract re-pins"
            print(f"  MOVED   {v['node_id']}  {v['source']} lines "
                  f"{v['old_lines']} -> {v['new_lines']} ({done})")
            if v["node_id"] in repinned:
                print(f"          new pin: {_pin_command(repinned[v['node_id']])}")
        for v in result["drifted"]:
            print(f"  DRIFTED {v['node_id']}  {v['source']} lines {v['old_lines']} -> "
                  f"{v['new_lines']} (unverified: may be a change; the pinned text stands "
                  f"once elsewhere, but {v['why']}; not broken, not re-pinned)")
            now = v.get("text_at_old_lines")
            if now is None:
                print(f"          now at lines {v['old_lines']}: (past the end of the file)")
            else:
                for i, line in enumerate(now.split("\n")):
                    label = f"now at lines {v['old_lines']}:" if i == 0 else " " * (
                        len(v["old_lines"]) + 14)
                    print(f"          {label} | {line}")
            print(f"          proposed pin: {_pin_command(v['pin'])}")
            print(f"          accept it with: reasons review-source {v['node_id']} --accept")
        by_why = {}
        for v in result["unresolved"]:
            by_why.setdefault(v["why"], []).append(v["node_id"])
        for why, ids in sorted(by_why.items()):
            shown = ", ".join(ids[:5]) + (f", ... ({len(ids)} in all)" if len(ids) > 5 else "")
            print(f"  UNRESOLVED  {why}: {shown}")
        for v in result.get("unverified", []):
            print(f"  UNVERIFIED {v['node_id']}  quotation never found, so never broken: "
                  + "; ".join(f'"{q}"' for q in v["quotes"]))
        for v in result["file_changed"]:
            print(f"  CHANGED {v['node_id']}  {v['source']} (whole file; no pinned lines "
                  "to judge, not broken)")
        for pin in result.get("advanced", []):
            print(f"  ADVANCED {pin['node_id']}  new pin: {_pin_command(pin)}")
        if args.retract:
            broken = {v["node_id"] for v in result["broken"]}
            for nid in sorted(broken):
                print(f"Retracted {nid}")
            for nid in result["went_out"]:
                if nid not in broken:
                    print(f"  [-] {nid}")
            for nid in result["went_in"]:
                print(f"  [+] {nid}")
        kinds = [e["kind"] for v in result["broken"] for e in v["evidence"][:1]]
        print(f"{result['checked']} checked: {len(result['broken'])} broken "
              f"({kinds.count('quotation_missing')} quotation gone, "
              f"{kinds.count('pinned_text_changed')} pinned text changed, "
              f"{kinds.count('source_gone')} gone), {len(result['moved'])} moved, "
              f"{len(result['drifted'])} drifted (unverified), "
              f"{len(result.get('unverified', []))} quotation(s) never seen, "
              f"{len(result['unresolved'])} unresolved, {len(result['file_changed'])} "
              "changed (whole file)")
        if result["unresolved"]:
            print("Unresolved sources are never broken: register their repository "
                  "(reasons add-repo NAME PATH), or narrow the check with --repo.")
        if result["broken"] and not args.retract:
            print("Run 'reasons check-sources --retract' to retract the broken; "
                  "'reasons review-source ID' shows one and brings it back.")
    if result["broken"]:
        sys.exit(CHECK_SOURCES_BROKEN)
    if result["unresolved"] or result["drifted"]:
        sys.exit(CHECK_SOURCES_NOT_JUDGED)


# Exit codes of check-sources beyond 0 (all judged, nothing broken). They
# keep clear of 1 (an error) and 2 (a usage error), so that a build can stop
# on a broken ground alone. In the commands that call a model 3 means a
# refused call (EXIT_MODEL_CALLS_REFUSED), and in those that write or carry
# the model_calls level 4 means a level not yet in the main file
# (EXIT_KEY_NOT_IN_MAIN_FILE); check-sources does neither.
CHECK_SOURCES_BROKEN = 3
CHECK_SOURCES_NOT_JUDGED = 4  # nothing broken; something unresolved or drifted


def _print_text(label, text):
    print(f"  {label}")
    if text is None:
        return
    for line in text.split("\n"):
        print(f"    | {line}")


def cmd_review_source(args):
    _require_sqlite(args, "review-source")
    if args.pending:
        pending = api.awaiting_review(db_path=args.db)
        if not pending:
            print("Nothing awaits review.")
            return
        print(f"Awaiting review ({len(pending)}):")
        for item in pending:
            print(f"  {item['node_id']} [{item['truth_value']}] since {item['broken_at']}")
            print(f"      {item['reason']}")
        return
    if not args.node_id:
        print("Error: give a node id, or --pending", file=sys.stderr)
        sys.exit(1)
    if args.lines and (args.lines[0] < 1 or args.lines[1] < args.lines[0]):
        print("Error: --lines START END with 1 <= START <= END", file=sys.stderr)
        sys.exit(1)
    import getpass
    try:
        reviewer = args.by or getpass.getuser()
    except Exception:
        reviewer = "unknown"
    try:
        result = api.review_source(
            args.node_id, accept=args.accept, keep_out=args.keep_out,
            lines=tuple(args.lines) if args.lines else None,
            reviewer=reviewer, note=args.note or "", db_path=args.db)
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    from .source_break import describe
    status = result["status"]
    if status == "preview":
        print(f"PREVIEW  {result['node_id']}  (nothing changed)")
    elif status == "kept_out":
        print(f"KEPT OUT  {result['node_id']}  by {reviewer}")
    else:
        print(f"REVIEWED  {result['node_id']}  by {reviewer}")
    for e in result["evidence"]:
        print(f"  evidence: {describe(e)}")
    if result.get("drifted"):
        print("  DRIFTED (unverified: may be a change). Three texts:")
        _print_text("pinned text:", result["old_text"])
        _print_text(f"now at the old lines {result['pinned_lines']}:",
                    result["text_at_old_lines"])
        _print_text(f"at the proposed lines {result['pin']['pinned_lines']}:",
                    result["new_text"])
    elif result["old_text"] is not None:
        _print_text("old text (as pinned):", result["old_text"])
    elif result["old_text_why"]:
        print(f"  old text: not available ({result['old_text_why']})")
    if result["new_text"] is not None and not result.get("drifted"):
        _print_text(f"new text (lines {result['pin']['pinned_lines']} now):",
                    result["new_text"])
    if status == "kept_out":
        print(f"  {result['node_id']} is kept OUT: it no longer holds.")
        _print_cascade(result)
        return
    if status == "preview":
        if result["pin"]:
            print(f"  pin on --accept: {_pin_command(result['pin'])}")
        else:
            print("  no lines to pin: read the file and give --accept --lines START END")
        if result["would_restore"]:
            print(f"  --accept re-pins and restores {result['node_id']}; "
                  "--keep-out if it no longer holds")
        else:
            print(f"  --accept re-pins only; it would not restore: "
                  f"{result['not_restored_why']}")
        return
    if result["restored"]:
        print(f"Restored {result['node_id']}")
        _print_cascade(result)
    elif result["not_restored_why"]:
        print(f"Not restored: {result['not_restored_why']}.")
    if "quotations_seen" in result:
        print(f"  new record: {_record_command(result['node_id'], result['quotations_seen'])}")
    if result["pin"]:
        print(f"  new pin: {_pin_command(result['pin'])}")
        if result["uncommitted"]:
            print("  NOTE: the file differs from the commit the pin names; that commit "
                  "does not hold this text. Commit, then review again for a pin to keep.")


def cmd_check_quotes(args):
    _require_sqlite(args, "check-quotes")
    try:
        result = api.check_quotes(
            node_id=args.node,
            include_out=args.all,
            min_length=args.min_length,
            visible_to=_parse_visible_to(args),
            db_path=args.db,
        )
    except (KeyError, ValueError, PermissionError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    counts = result["counts"]
    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        for node in result["nodes"]:
            print(f"{node['node_id']} [{node['truth_value']}]")
            for ref in node["unresolved_sources"]:
                print(f"  (unresolved source: {ref})")
            for q in node["quotations"]:
                if q["status"] == "UNRESOLVED":
                    where = "(no source file)"
                else:
                    where = q["source"]
                    if q["line"] is not None:
                        where = f"{where} line {q['line']}"
                    if q["pinned_lines"]:
                        where = f"{where} (pinned {q['pinned_lines']})"
                print(f"  {q['status']:<16} {where}")
                print(f"    \"{q['quote']}\"")
                if q["status"] != "FOUND":
                    for piece in q.get("pieces", []):
                        line = f" line {piece['line']}" if piece["line"] is not None else ""
                        print(f"      {piece['status']:<16}{line} \"{piece['text']}\"")
            print()

        total = sum(counts.values())
        if not total:
            print(f"No quotations of at least {result['min_length']} characters "
                  f"in {result['nodes_checked']} node(s) checked.")
        else:
            print(f"{total} quotation(s) in {len(result['nodes'])} node(s): "
                  f"{counts['FOUND']} found, {counts['FOUND ELSEWHERE']} found elsewhere, "
                  f"{counts['MISSING']} missing, {counts['UNRESOLVED']} unresolved")

    if counts["MISSING"] or (args.strict and counts["UNRESOLVED"]):
        sys.exit(1)


def _record_command(node_id, seen):
    """The quotations record as a record-quotes command, to keep with the data."""
    import shlex
    if not seen:
        return f"reasons record-quotes {node_id} --none"
    parts = []
    for quote in seen:
        if any(ch in quote for ch in '"\\$`'):
            parts.append(f"--quote {shlex.quote(quote)}")
        else:
            parts.append(f'--quote "{quote}"')
    return f"reasons record-quotes {node_id} --was-seen " + " ".join(parts)


def cmd_record_quotes(args):
    _require_sqlite(args, "record-quotes")
    quotes = [] if args.none else args.quote
    try:
        result = api.record_quotes(args.node_id, quotes=quotes, was_seen=args.was_seen,
                                   db_path=args.db)
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    how = "as given" if quotes is not None else "found now"
    print(f"  RECORDED  {args.node_id}  {len(result['quotations_seen'])} quotation(s), {how}")
    for quote in result["never_found"]:
        print(f'  never found, so never breaks the node: "{quote}"')
    print(f"  data:   {_record_command(args.node_id, result['quotations_seen'])}")


def cmd_check_integrity(args):
    _require_sqlite(args, "check-integrity")
    result = api.check_integrity(db_path=args.db)

    if result["text_mutations"]:
        print(f"Text mutations: {len(result['text_mutations'])}")
        for f in result["text_mutations"]:
            print(f"  {f['node_id']}: text changed since creation")
        print()

    if result["chain_mutations"]:
        print(f"Chain mutations: {len(result['chain_mutations'])}")
        for f in result["chain_mutations"]:
            print(f"  {f['node_id']} j{f['justification_index']}: antecedent text changed")
        print()

    if result["missing_hashes"]:
        print(f"Missing hashes: {result['missing_hashes']} (run 'reasons backfill-hashes' to compute)")
        print()

    total = len(result["text_mutations"]) + len(result["chain_mutations"])
    if total:
        print(f"{total} integrity issue(s) found")
        sys.exit(1)
    else:
        print("All Merkle hashes verified — no mutations detected")


# Exit status of check-links when no link is suspect but some link has no
# fingerprint. 1 is taken by suspect links and by errors, 2 by argparse for
# a usage error. The same 3 means a refused model call in the commands that
# call a model (EXIT_MODEL_CALLS_REFUSED); check-links calls none.
EXIT_UNSTAMPED_LINKS = 3


def cmd_check_links(args):
    _require_sqlite(args, "check-links")
    result = api.check_links(db_path=args.db)

    for item in result["suspect"]:
        print(f"  SUSPECT  {item['node_id']} j{item['index']} <- {item['link_id']} ({item['role']})")
        print(f"           text hash: {item['old_hash']} -> {item['new_hash']}")
        print()

    for item in result["unstamped_links"]:
        print(f"  UNSTAMPED  {item['node_id']} j{item['index']} <- {item['link_id']} ({item['role']})")
    if result["unstamped"]:
        print(f"Unstamped links: {result['unstamped']}. An unstamped link is unwatched: "
              f"a change of its target's text is not seen.")
        print("'reasons stamp-links' without --from records the present text of each as read; "
              "'reasons stamp-links --from OLD_EXPORT' takes the fingerprints an earlier export holds.")

    count = result["suspect_count"]
    print(f"{count} suspect link(s) of {result['checked']} checked")
    if count:
        print("Re-read the changed premises, then run 'reasons review-link NODE' to clear.")
        sys.exit(1)
    if result["unstamped"]:
        sys.exit(EXIT_UNSTAMPED_LINKS)


def cmd_review_link(args):
    _require_sqlite(args, "review-link")
    try:
        result = api.review_link(args.node_id, index=args.index, db_path=args.db)
    except (KeyError, IndexError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    scope = "all justifications" if result["index"] is None else f"justification {result['index']}"
    if result["restamped"]:
        print(f"Reviewed {result['node_id']} ({scope}): re-stamped {', '.join(result['restamped'])}")
    else:
        print(f"Reviewed {result['node_id']} ({scope}): no link had changed")


def cmd_stamp_links(args):
    _require_sqlite(args, "stamp-links")
    try:
        result = api.stamp_links(db_path=args.db, from_export=args.from_export)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    if args.from_export:
        if not result["old_has_fingerprints"]:
            print(f"{args.from_export} has no link fingerprints; nothing to carry")
        print(f"From {args.from_export}: carried {result['carried']} link(s); "
              f"justifications matched {result['matched']}, no equal {result['no_equal']}; "
              f"old-export nodes gone {result['gone']}")
    print(f"Links stamped: {result['stamped']}")


def cmd_backfill_hashes(args):
    _require_sqlite(args, "backfill-hashes")
    result = api.backfill_hashes(db_path=args.db)
    print(f"Nodes updated: {result['nodes_updated']}")
    print(f"Justifications updated: {result['justifications_updated']}")


def cmd_pin_sources(args):
    _require_sqlite(args, "pin-sources")
    result = api.pin_sources(
        force=args.force,
        pin_urls=getattr(args, "pin_urls", False),
        db_path=args.db,
    )

    if not result["pinned"]:
        print("No nodes to pin (all sources already pinned, or source files not in git).")
        if not args.force:
            print("Use --force to re-pin nodes that already have a pinned_sha.")
        return

    for item in result["pinned"]:
        action = "pinned" if item["was_empty"] else "re-pinned"
        print(f"  {action}  {item['node_id']}  {item['pinned_sha'][:12]}  ({item['source']})")

    new = sum(1 for p in result["pinned"] if p["was_empty"])
    re = result["count"] - new
    parts = []
    if new:
        parts.append(f"{new} pinned")
    if re:
        parts.append(f"{re} re-pinned")
    print(f"\n{', '.join(parts)}")


def cmd_pin_update(args):
    _require_sqlite(args, "pin-update")
    result = api.pin_update(node_ids=args.node_ids, db_path=args.db)

    for item in result["updated"]:
        if "error" in item:
            print(f"  ERROR  {item['node_id']}: {item['error']}")
        else:
            old = item['old_sha'][:12] if item['old_sha'] else "(none)"
            print(f"  UPDATED  {item['node_id']}  {old} -> {item['new_sha'][:12]}")

    if result["errors"]:
        print(f"\n{result['count']} updated, {result['errors']} errors")
    else:
        print(f"\n{result['count']} updated")


def cmd_pin_lines(args):
    _require_sqlite(args, "pin-lines")
    if args.sha and not args.lines_hash:
        print("Error: --sha is taken only with --lines-hash", file=sys.stderr)
        sys.exit(1)
    try:
        result = api.pin_lines(
            node_id=args.node_id,
            line_start=args.start,
            line_end=args.end,
            lines_hash=args.lines_hash,
            sha=args.sha,
            db_path=args.db,
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    lines = result["pinned_lines"]
    sha = result["pinned_sha"][:12] if result.get("pinned_sha") else "(none)"
    auto = " (auto-pinned SHA)" if result.get("auto_pinned") else ""
    print(f"  PINNED  {result['node_id']}  lines {lines}  sha {sha}{auto}")
    if result.get("sha_verified") is False:
        print(f"  WARNING: commit {result['pinned_sha']} was not found in the repository "
              "of the source (or the source was not found); kept as unverified, so the "
              "pinned text cannot be read back from git")
    if result.get("sha_missing"):
        print("  WARNING: pinned without --sha while the file is in a git repository; "
              "with no commit a move cannot be told from a change, so moved text is "
              "only reported as drifted")
    if not result.get("lines_hash"):
        print("  (no lines hash: source not found, binary or not UTF-8; "
              "check-stale checks the whole file)")
    else:
        print(f"  data:   {_pin_command(result)}")


def _pin_command(pin):
    """The pin as a pin-lines command, to keep with the data a store is built from."""
    start, end = pin["pinned_lines"].split("-")
    command = (f"reasons pin-lines {pin['node_id']} {start} {end} "
               f"--lines-hash {pin['pinned_lines_hash']}")
    if pin.get("pinned_sha"):
        command += f" --sha {pin['pinned_sha']}"
    return command


def cmd_compact(args):
    include_out = getattr(args, "show_out", False)
    fmt = getattr(args, "format", "default")
    summary = api.compact(
        budget=args.budget,
        truncate=not args.no_truncate,
        visible_to=_parse_visible_to(args),
        include_out=include_out,
        format=fmt,
        **_backend_kwargs(args),
    )
    print(summary)


def _parse_visible_to(args):
    val = getattr(args, "visible_to", None)
    if val is not None:
        return [t.strip() for t in val.split(",") if t.strip()]
    return None


def _parse_tag_filters(args) -> dict[str, list[str]] | None:
    """Build tag filter dict from CLI args."""
    filters: dict[str, list[str]] = {}
    for key in ("topic", "origin", "priority", "stream", "tag"):
        vals = getattr(args, key, None)
        if vals:
            filters[key] = vals
    ws = getattr(args, "workflow_status", None)
    if ws:
        filters["status"] = ws
    return filters or None


def _backend_kwargs(args):
    pg = getattr(args, "pg", None) or os.environ.get("REASONS_PG_CONNINFO")
    did = (getattr(args, "domain_id", None)
           or getattr(args, "project_id", None)
           or os.environ.get("REASONS_DOMAIN_ID")
           or os.environ.get("REASONS_PROJECT_ID"))
    if pg:
        if not did:
            print("Error: --domain-id is required with --pg", file=sys.stderr)
            sys.exit(1)
        return {"pg_conninfo": pg, "domain_id": did}
    return {"db_path": args.db}


def _require_sqlite(args, command_name):
    pg = getattr(args, "pg", None) or os.environ.get("REASONS_PG_CONNINFO")
    if pg:
        print(f"Error: {command_name} is not supported with --pg", file=sys.stderr)
        sys.exit(1)


def cmd_search(args):
    fmt = getattr(args, "format", "markdown")
    include_out = getattr(args, "show_out", False)
    sort = getattr(args, "sort", "relevance")
    namespace = getattr(args, "namespace", None)
    limit = getattr(args, "limit", None)
    offset = getattr(args, "offset", 0)
    regex = getattr(args, "regex", False)
    out_hidden: list[str] = []
    relaxed: list[str] = []
    result = api.search(args.query, visible_to=_parse_visible_to(args), format=fmt,
                        include_out=include_out, sort=sort, namespace=namespace,
                        tag=_parse_tag_filters(args),
                        limit=limit, offset=offset, regex=regex,
                        out_hidden=out_hidden,
                        partial_match="any-term", relaxed=relaxed,
                        **_backend_kwargs(args))
    print(result)
    _print_relaxed(relaxed)
    _print_out_hidden(out_hidden)


def _print_relaxed(relaxed):
    """Say on stderr which queries matched on some of their terms only (stdout unchanged)."""
    if relaxed:
        named = ", ".join(f'"{q}"' for q in relaxed)
        print(f"no node matches all terms of {named}; matched on some of them",
              file=sys.stderr)


def _print_out_hidden(out_hidden):
    """Say on stderr how many matching OUT nodes were left out (stdout unchanged)."""
    n = len(set(out_hidden))
    if n:
        verb = "node is" if n == 1 else "nodes are"
        print(f"{n} matching {verb} OUT; add --show-out", file=sys.stderr)


def cmd_embed(args):
    _require_sqlite(args, "embed")
    from .embeddings import EmbeddingError
    if args.check:
        try:
            check = api.embed_check(
                url=args.url,
                model=args.model,
                timeout=args.timeout,
                threshold=args.fidelity_threshold,
                status=args.status,
                visible_to=_parse_visible_to(args),
                db_path=args.db,
            )
        except (EmbeddingError, ValueError) as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        print(f"Fidelity check (model: {check['model']}, {len(check['texts'])} {check['source']} texts): "
              "cosine of each text embedded alone against the same text in one request")
        for text, cos in zip(check["texts"], check["cosines"]):
            short = text if len(text) <= 60 else text[:57] + "..."
            print(f"  {cos:.6f}  {short}")
        verdict = "PASS" if check["passed"] else "FAIL"
        print(f"{verdict}: lowest {check['min']:.6f}, threshold {check['threshold']}")
        if not check["passed"]:
            print("The server alters the items of multi-input requests (seen with a llama.cpp "
                  "server run with more than one slot). Use --batch-size 1, or run the server "
                  "with a single slot (llama.cpp: --parallel 1).", file=sys.stderr)
            sys.exit(1)
        return
    try:
        result = api.embed_nodes(
            url=args.url,
            model=args.model,
            batch_size=args.batch_size,
            force=args.force,
            timeout=args.timeout,
            fidelity=not args.no_fidelity_check,
            fidelity_threshold=args.fidelity_threshold,
            status=args.status,
            visible_to=_parse_visible_to(args),
            db_path=args.db,
        )
    except (EmbeddingError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    if result.get("fidelity"):
        print(f"Fidelity check passed (lowest cosine {result['fidelity']['min']:.6f} "
              f"over {len(result['fidelity']['texts'])} texts)")
    print(f"Embedded {result['embedded']} node(s), {result['current']} already current "
          f"(model: {result['model']})")
    if result["removed"]:
        print(f"Removed {result['removed']} vector(s) of nodes no longer in the network")


def cmd_similar(args):
    _require_sqlite(args, "similar")
    from .embeddings import EmbeddingError, format_similar
    try:
        result = api.similar(
            args.query,
            top=args.top,
            include_out=args.show_out,
            visible_to=_parse_visible_to(args),
            url=args.url,
            model=args.model,
            query_prefix=args.query_prefix,
            embed_missing=args.embed_missing,
            batch_size=args.batch_size,
            timeout=args.timeout,
            db_path=args.db,
        )
    except (EmbeddingError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    unranked = result["missing"] + result["stale"]
    if unranked:
        print(f"Note: {result['missing']} node(s) have no vector and {result['stale']} a stale one "
              f"for model {result['model']!r}; they are not ranked. "
              f"Run 'reasons embed --model {result['model']}' or pass --embed-missing.",
              file=sys.stderr)
    print(format_similar(result, args.format))


def cmd_lookup(args):
    include_out = getattr(args, "show_out", False)
    fmt = getattr(args, "format", "full")
    out_hidden: list[str] = []
    result = api.lookup(args.query, visible_to=_parse_visible_to(args),
                        include_out=include_out, format=fmt,
                        out_hidden=out_hidden,
                        **_backend_kwargs(args))
    print(result)
    _print_out_hidden(out_hidden)


def cmd_search_sources(args):
    from .ask import search_source_chunks
    results = search_source_chunks(args.query, args.db, top_k=args.top_k)
    if not results:
        print("No matching chunks found.")
        return
    fmt = getattr(args, "format", "text")
    if fmt == "json":
        print(json.dumps(results, indent=2))
        return
    for i, row in enumerate(results, 1):
        header = f"[{i}] {row['filename']}"
        if row.get("section"):
            header += f" > {row['section']}"
        print(f"### {header}\n")
        print(row["text"])
        if i < len(results):
            print("\n---\n")


def cmd_ask(args):
    _require_sqlite(args, "ask")
    from .ask import ask

    mcp_servers = []
    try:
        if args.mcp:
            from .mcp_client import McpBridge
            for cmd in args.mcp:
                bridge = McpBridge(cmd)
                bridge.connect()
                mcp_servers.append(bridge)

        result = ask(
            question=args.question,
            db_path=args.db,
            timeout=args.timeout,
            no_synth=args.no_synth,
            format=getattr(args, "format", None),
            model=args.model or "claude",
            simple=args.simple,
            sources_db=args.full_sources,
            natural=args.natural,
            dual=args.dual,
            mcp_servers=mcp_servers or None,
        )
        print(result)
    finally:
        for bridge in mcp_servers:
            bridge.close()


def cmd_cluster_list(args):
    _require_sqlite(args, "cluster-list")
    result = api.list_clusters(
        status=args.status,
        n_clusters=args.n_clusters,
        seed=args.seed,
        embedding_model=args.embedding_model,
        visible_to=_parse_visible_to(args),
        db_path=args.db,
    )

    if not result["clusters"]:
        print("No beliefs to cluster.")
        return

    fmt = args.format

    if fmt == "json":
        print(json.dumps(result, indent=2))
        return

    if fmt == "markdown":
        for i, cluster in enumerate(result["clusters"], 1):
            size = len(cluster["beliefs"])
            print(f"\n## Cluster {i} ({size} belief{'s' if size != 1 else ''})\n")
            for b in cluster["beliefs"]:
                print(f"- **{b['id']}**: {b['text']}")
        return

    total = 0
    for i, cluster in enumerate(result["clusters"], 1):
        size = len(cluster["beliefs"])
        total += size
        print(f"\nCluster {i} ({size} belief{'s' if size != 1 else ''}):")
        for b in cluster["beliefs"]:
            marker = "+" if args.status == "IN" else "-"
            print(f"  [{marker}] {b['id']}")
            text = b['text'][:100] + "..." if len(b['text']) > 100 else b['text']
            print(f"      {text}")

    print(f"\n{result['n_clusters']} cluster(s), {total} beliefs")
    print(f"Model: {result['embedding_model']}")


def cmd_deduplicate(args):
    _require_sqlite(args, "deduplicate")
    if args.accept:
        accept_path = Path(args.accept)
        if not accept_path.exists():
            print(f"File not found: {accept_path}", file=sys.stderr)
            sys.exit(1)
        plan = api.parse_dedup_plan(accept_path.read_text())
        if not plan:
            print("No clusters found in plan file.")
            return
        result = api.apply_dedup_plan(plan, db_path=args.db)
        for err in result["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
        if result["retracted"]:
            print(f"Retracted {len(result['retracted'])} duplicates "
                  f"(from {result['applied']} cluster(s)).")
            for nid in result["retracted"]:
                print(f"  RETRACTED {nid}")
        else:
            print("No duplicates to retract.")
        return

    result = api.deduplicate(
        threshold=args.threshold,
        auto=args.auto,
        semantic=args.semantic,
        embedding_model=args.embedding_model,
        db_path=args.db,
    )

    if not result["clusters"]:
        print("No duplicate clusters found.")
        return

    for i, cluster in enumerate(result["clusters"], 1):
        print(f"\nCluster {i} ({cluster['size']} beliefs):")
        for b in cluster["beliefs"]:
            deps = f"  [{b['dependents']} dependents]" if b["dependents"] else ""
            kept = "  <- kept" if cluster.get("kept") == b["id"] else ""
            retracted = "  RETRACTED" if b["id"] in result["retracted"] else ""
            print(f"  {b['id']}{deps}{kept}{retracted}")
            print(f"    {b['text'][:100]}")

    print(f"\n{len(result['clusters'])} cluster(s), "
          f"{sum(c['size'] for c in result['clusters'])} beliefs involved")
    if result["retracted"]:
        print(f"Retracted {len(result['retracted'])} duplicates.")
    elif not args.auto:
        output = args.output
        api.write_dedup_plan(result["clusters"], output)
        print(f"\nWrote {output} — review, then run:")
        print(f"  reasons deduplicate --accept {output}")


def _derive_one_round(args, round_num=None, report_state=None,
                      cluster_cache=None, prompt_template=None):
    """Run a single derive round. Returns number of beliefs added (0 = saturated).

    Used by cmd_derive for both single-round and --exhaust mode.
    If report_state is provided, appends round results and writes the report.
    """
    import subprocess

    from .derive import (
        build_prompt,
        parse_proposals,
        validate_proposals,
        apply_proposals,
        write_proposals_file,
    )

    prefix = f"[round {round_num}] " if round_num is not None else ""

    # Load network (fresh each round)
    try:
        result = api.export_network(db_path=args.db)
    except Exception as e:
        print(f"{prefix}Error loading network: {e}", file=sys.stderr)
        return -1

    nodes = result.get("nodes", {})
    if not nodes:
        print(f"{prefix}No nodes in the network.", file=sys.stderr)
        return -1

    prompt, stats = build_prompt(
        nodes, domain=args.domain, topic=args.topic,
        budget=args.budget, sample=args.sample, seed=args.seed,
        min_depth=args.min_depth, max_depth_filter=args.max_depth,
        premises_only=args.premises, has_dependents=args.has_dependents,
        cluster=args.cluster, intra_cluster=args.intra_cluster,
        round_num=round_num or 0, cluster_cache=cluster_cache,
        embedding_model=args.embedding_model, n_clusters=args.n_clusters,
        prompt_template=prompt_template,
    )

    print(f"{prefix}Network: {stats['total_in']} IN beliefs, "
          f"{stats['total_derived']} derived, max depth {stats['max_depth']}",
          file=sys.stderr)
    if stats.get("topic"):
        print(f"{prefix}Topic filter: {stats['topic']}", file=sys.stderr)
    if stats.get("min_depth") is not None or stats.get("max_depth_filter") is not None:
        lo = stats.get("min_depth", 0)
        hi = stats.get("max_depth_filter", "∞")
        print(f"{prefix}Depth filter: {lo}–{hi}", file=sys.stderr)
    if stats.get("cluster"):
        cluster_mode = "intra" if stats.get("intra_cluster") else "inter"
        print(f"{prefix}Clustering ({cluster_mode}): {stats['n_clusters']} clusters, "
              f"model={stats['embedding_model']}", file=sys.stderr)
        if stats.get("focus_cluster") is not None:
            print(f"{prefix}Focus: cluster {stats['focus_cluster']}", file=sys.stderr)
    elif stats.get("sample"):
        print(f"{prefix}Sampling: {stats['budget']} beliefs (random)", file=sys.stderr)
    elif stats.get("budget", 300) != 300:
        print(f"{prefix}Budget: {stats['budget']} beliefs", file=sys.stderr)
    if stats["agents"]:
        print(f"{prefix}Agents: {', '.join(stats['agent_names'])}", file=sys.stderr)

    if args.dry_run:
        print(f"\n=== Prompt ({len(prompt)} chars) ===\n")
        print(prompt[:3000])
        if len(prompt) > 3000:
            print(f"\n... ({len(prompt) - 3000} more chars)")
        return 0

    # Model invocation via CLI
    model = args.model or "claude"

    print(f"{prefix}Deriving with {model}...", file=sys.stderr)

    from .llm import invoke_model
    try:
        response = invoke_model(prompt, model=model, timeout=args.timeout)
    except FileNotFoundError as e:
        print(f"{prefix}Error: {e}", file=sys.stderr)
        return -1
    except subprocess.TimeoutExpired:
        print(f"{prefix}Model timed out after {args.timeout}s", file=sys.stderr)
        return -1
    except Exception as e:
        print(f"{prefix}Error: {e}", file=sys.stderr)
        return -1

    # Parse and validate proposals
    proposals = parse_proposals(response)

    if not proposals:
        print(f"{prefix}No new proposals — network saturated.", file=sys.stderr)
        if report_state is not None:
            report_state["rounds"].append({
                "round": round_num or 1,
                "network_stats": stats,
                "proposals_found": 0, "valid": 0,
                "skipped": [], "applied": [], "added": 0,
            })
            _write_derive_report(report_state, "partial")
        return 0

    valid, skipped = validate_proposals(proposals, nodes)

    for p, reason in skipped:
        print(f"  SKIP {p['id']}: {reason}", file=sys.stderr)

    print(f"\n{prefix}{len(valid)} valid proposals "
          f"({len(skipped)} skipped)", file=sys.stderr)

    round_result = {
        "round": round_num or 1,
        "network_stats": stats,
        "proposals_found": len(proposals),
        "valid": len(valid),
        "skipped": [{"id": p["id"], "reason": reason} for p, reason in skipped],
        "applied": [],
        "added": 0,
    }

    if not valid:
        if report_state is not None:
            report_state["rounds"].append(round_result)
            _write_derive_report(report_state, "partial")
        return 0

    if args.auto or args.exhaust:
        results = apply_proposals(valid, db_path=args.db)
        added = 0
        for p, result in results:
            if isinstance(result, dict):
                print(f"  Added {p['id']} [{result['truth_value']}]")
                round_result["applied"].append({
                    "id": p["id"], "truth_value": result["truth_value"],
                })
                added += 1
            else:
                print(f"  FAIL {p['id']}: {result}", file=sys.stderr)
        round_result["added"] = added
        if added:
            print(f"\n{prefix}Added {added} derived beliefs.", file=sys.stderr)
        if report_state is not None:
            report_state["rounds"].append(round_result)
            _write_derive_report(report_state, "partial")
        return added
    else:
        output_path = Path(args.output)
        write_proposals_file(valid, output_path)
        print(f"\n{prefix}Wrote {output_path} ({len(valid)} proposals)")
        round_result["added"] = 0
        round_result["proposed"] = len(valid)
        if report_state is not None:
            report_state["rounds"].append(round_result)
            _write_derive_report(report_state, "partial")
        return len(valid)


def _write_derive_report(report_state, status):
    """Write derive JSON report to disk."""
    import json
    if report_state.get("report_path") is None:
        return
    total = sum(r["added"] for r in report_state["rounds"])
    report = {
        "timestamp": report_state["ts"],
        "status": status,
        "model": report_state["model"],
        "timeout": report_state["timeout"],
        "exhaust": report_state["exhaust"],
        "filters": report_state["filters"],
        "rounds": report_state["rounds"],
        "total_added": total,
    }
    report_state["report_path"].write_text(json.dumps(report, indent=2))


def cmd_derive(args):
    _require_sqlite(args, "derive")
    from datetime import datetime
    from .llm import reset_cost_tracker, format_cost_summary
    reset_cost_tracker()

    prompt_template = None
    if args.prompt_file:
        prompt_path = Path(args.prompt_file)
        if not prompt_path.exists():
            print(f"Error: prompt file not found: {prompt_path}",
                  file=sys.stderr)
            sys.exit(1)
        prompt_template = prompt_path.read_text()

    if (args.cluster or args.intra_cluster) and args.sample:
        print("Error: --cluster/--intra-cluster and --sample are mutually exclusive.",
              file=sys.stderr)
        sys.exit(1)

    if args.cluster and args.intra_cluster:
        print("Error: --cluster and --intra-cluster are mutually exclusive.",
              file=sys.stderr)
        sys.exit(1)

    cluster_cache = None
    if args.cluster or args.intra_cluster:
        try:
            from .cluster import ClusterCache
            print("Loading embedding model...", file=sys.stderr)
            cluster_cache = ClusterCache(
                model_name=args.embedding_model or "all-MiniLM-L6-v2"
            )
        except ImportError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    report_state = None
    if not args.no_report:
        ts = datetime.now().isoformat(timespec="seconds")
        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"derive-{ts.replace(':', '')}.json"
        model = args.model or "claude"
        report_state = {
            "report_path": report_path,
            "ts": ts,
            "model": model,
            "timeout": args.timeout,
            "exhaust": args.exhaust,
            "filters": {
                "domain": args.domain,
                "topic": args.topic,
                "min_depth": args.min_depth,
                "max_depth": args.max_depth,
                "premises": args.premises,
                "has_dependents": args.has_dependents,
                "budget": args.budget,
                "sample": args.sample,
                "cluster": args.cluster,
                "intra_cluster": args.intra_cluster,
                "embedding_model": args.embedding_model,
                "n_clusters": args.n_clusters,
                "prompt_file": args.prompt_file,
            },
            "rounds": [],
        }

    if args.exhaust:
        max_rounds = args.max_rounds
        total_added = 0
        for round_num in range(1, max_rounds + 1):
            print(f"\n{'=' * 40}", file=sys.stderr)
            print(f"Round {round_num}/{max_rounds}", file=sys.stderr)
            print(f"{'=' * 40}", file=sys.stderr)
            added = _derive_one_round(args, round_num=round_num,
                                      report_state=report_state,
                                      cluster_cache=cluster_cache,
                                      prompt_template=prompt_template)
            if added < 0:
                print(f"\nExhaust stopped: error in round {round_num}.",
                      file=sys.stderr)
                sys.exit(1)
            if added == 0:
                print(f"\nExhaust complete: saturated after {round_num} rounds. "
                      f"Total added: {total_added}.", file=sys.stderr)
                break
            total_added += added
        else:
            print(f"\nExhaust complete: hit max rounds ({max_rounds}). "
                  f"Total added: {total_added}.", file=sys.stderr)
    else:
        added = _derive_one_round(args, report_state=report_state,
                                  cluster_cache=cluster_cache,
                                  prompt_template=prompt_template)
        if added < 0:
            sys.exit(1)

    if report_state is not None:
        _write_derive_report(report_state, "complete")
        print(f"  Report: {report_state['report_path']}")

    cost = format_cost_summary()
    if cost:
        print(f"  {cost}", file=sys.stderr)


def cmd_accept(args):
    _require_sqlite(args, "accept")
    from .derive import parse_proposals, validate_proposals, apply_proposals

    proposals_path = Path(args.file)
    if not proposals_path.exists():
        print(f"File not found: {proposals_path}", file=sys.stderr)
        sys.exit(1)

    text = proposals_path.read_text()
    proposals = parse_proposals(text)

    if not proposals:
        print("No proposals found in file.")
        return

    # Load network for validation
    result = api.export_network(db_path=args.db)
    nodes = result.get("nodes", {})

    valid, skipped = validate_proposals(proposals, nodes)

    for p, reason in skipped:
        print(f"  SKIP {p['id']}: {reason}", file=sys.stderr)

    if not valid:
        print("No valid proposals to accept.")
        return

    results = apply_proposals(valid, db_path=args.db)
    added = 0
    for p, result in results:
        if isinstance(result, dict):
            print(f"  Added {p['id']} [{result['truth_value']}]")
            added += 1
        else:
            print(f"  FAIL {p['id']}: {result}", file=sys.stderr)

    print(f"\nAccepted {added} of {len(proposals)} proposals "
          f"({len(skipped)} skipped).", file=sys.stderr)


def _parse_tags(args):
    raw = getattr(args, "tags", None)
    if not raw:
        return None
    return [t.strip() for t in raw.split(",") if t.strip()]


def cmd_propose_retract(args):
    try:
        result = api.propose_retraction(
            args.target_id,
            reason=args.reason or "",
            failure_mode=getattr(args, "failure_mode", "") or "",
            basis=getattr(args, "basis", "prior-knowledge") or "prior-knowledge",
            evidence=getattr(args, "evidence", "") or "",
            proposer=getattr(args, "proposer", "") or "",
            tags=_parse_tags(args),
            **_backend_kwargs(args),
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Created proposal: {result['proposal_id']}")
    impact = result.get("impact", {})
    affected = impact.get("total_affected", 0)
    print(f"  Target: {result['target_id']}")
    print("  Action: retract")
    print(f"  Impact: {affected} node(s) affected")
    if result.get("staled"):
        print(f"  Staled: {', '.join(result['staled'])}")


def cmd_propose_supersede(args):
    try:
        result = api.propose_supersession(
            args.old_id,
            args.text,
            new_id=getattr(args, "new_id", None),
            reason=args.reason or "",
            failure_mode=getattr(args, "failure_mode", "") or "",
            basis=getattr(args, "basis", "prior-knowledge") or "prior-knowledge",
            evidence=getattr(args, "evidence", "") or "",
            proposer=getattr(args, "proposer", "") or "",
            tags=_parse_tags(args),
            **_backend_kwargs(args),
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Created proposal: {result['proposal_id']}")
    impact = result.get("impact", {})
    affected = impact.get("total_affected", 0)
    print(f"  Target: {result['target_id']} → {result['new_id']}")
    print("  Action: supersede")
    print(f"  Impact: {affected} node(s) affected")
    if result.get("staled"):
        print(f"  Staled: {', '.join(result['staled'])}")


def cmd_propose_add(args):
    try:
        result = api.propose_addition(
            args.node_id,
            args.text,
            sl=getattr(args, "sl", "") or "",
            unless=getattr(args, "unless", "") or "",
            label=getattr(args, "label", "") or "",
            source=getattr(args, "source", "") or "",
            source_url=getattr(args, "source_url", "") or "",
            reason=getattr(args, "reason", "") or "",
            basis=getattr(args, "basis", "prior-knowledge") or "prior-knowledge",
            evidence=getattr(args, "evidence", "") or "",
            proposer=getattr(args, "proposer", "") or "",
            tags=_parse_tags(args),
            **_backend_kwargs(args),
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Created proposal: {result['proposal_id']}")
    print(f"  Node: {result['node_id']}")
    print("  Action: add")
    if result.get("staled"):
        print(f"  Staled: {', '.join(result['staled'])}")


def cmd_propose_nogood(args):
    try:
        result = api.propose_nogood(
            args.node_ids,
            reason=getattr(args, "reason", "") or "",
            basis=getattr(args, "basis", "prior-knowledge") or "prior-knowledge",
            evidence=getattr(args, "evidence", "") or "",
            proposer=getattr(args, "proposer", "") or "",
            tags=_parse_tags(args),
            **_backend_kwargs(args),
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Created proposal: {result['proposal_id']}")
    print(f"  Nodes: {', '.join(result['node_ids'])}")
    print("  Action: nogood")
    if result.get("staled"):
        print(f"  Staled: {', '.join(result['staled'])}")


def cmd_proposals(args):
    try:
        result = api.list_proposals(
            status=getattr(args, "status", "pending") or "pending",
            target_id=getattr(args, "target", None),
            proposer=getattr(args, "proposer", None),
            tag=getattr(args, "tag", None),
            **_backend_kwargs(args),
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if not result["proposals"]:
        print("No proposals found.")
        return

    for p in result["proposals"]:
        impact = p.get("impact", {}).get("total_affected", 0)
        parts = [f"[{p['status'].upper()}]", p["id"], f"({p['action']})", p["target_id"]]
        if p.get("new_id") and p["action"] == "supersede":
            parts.append(f"→ {p['new_id']}")
        if p.get("proposer"):
            parts.append(f"by {p['proposer']}")
        if impact:
            parts.append(f"({impact} affected)")
        print("  " + " ".join(parts))

    print(f"\n{result['count']} proposal(s)")


def cmd_proposal(args):
    try:
        p = api.show_proposal(args.proposal_id, **_backend_kwargs(args))
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Proposal: {p['id']}")
    print(f"  Status:   {p['status'].upper()}")
    print(f"  Action:   {p['action']}")
    print(f"  Target:   {p['target_id']}")
    if p.get("new_id"):
        print(f"  New ID:   {p['new_id']}")
    if p.get("proposed_text"):
        text = p["proposed_text"][:120]
        print(f"  Text:     {text}")
    if p.get("reason"):
        print(f"  Reason:   {p['reason']}")
    if p.get("basis"):
        print(f"  Basis:    {p['basis']}")
    if p.get("evidence"):
        print(f"  Evidence: {p['evidence']}")
    if p.get("proposer"):
        print(f"  Proposer: {p['proposer']}")
    print(f"  Created:  {p['created_at']}")
    if p.get("resolved_at"):
        print(f"  Resolved: {p['resolved_at']} by {p.get('resolved_by', '?')}")

    impact = p.get("impact", {})
    if isinstance(impact, dict) and impact.get("total_affected"):
        print(f"  Impact:   {impact['total_affected']} node(s) affected")
    elif isinstance(impact, dict) and impact.get("retracted"):
        retracted = impact["retracted"]
        print(f"  Impact:   {len(retracted)} would go OUT")
        for item in retracted[:5]:
            print(f"    [-] {item['id']}")
        if len(retracted) > 5:
            print(f"    ... and {len(retracted) - 5} more")


def cmd_accept_proposal(args):
    try:
        result = api.accept_proposal(
            args.proposal_id,
            voter=getattr(args, "voter", "") or "",
            **_backend_kwargs(args),
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if result["applied"]:
        print(f"Accepted proposal {result['proposal_id']}")
        print(f"  Action: {result['action']}")
        r = result.get("result", {})
        if "retract_result" in r:
            went_out = r["retract_result"].get("went_out", [])
            print(f"  Cascade: {len(went_out)} node(s) went OUT")
        elif "supersede_result" in r:
            sr = r["supersede_result"]
            print(f"  Replaced: {sr.get('old_id', '?')} → {sr.get('new_id', '?')}")
        elif "add_result" in r:
            ar = r["add_result"]
            print(f"  Added: {ar.get('node_id', '?')} [{ar.get('truth_value', '?')}]")
    else:
        print(f"Proposal {result['proposal_id']} marked STALE (not applied)")
        print(f"  Reason: {result.get('reason', '?')}")


def cmd_reject_proposal(args):
    try:
        result = api.reject_proposal(
            args.proposal_id,
            voter=getattr(args, "voter", "") or "",
            reason=getattr(args, "reason", "") or "",
            **_backend_kwargs(args),
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Rejected proposal {result['proposal_id']}")
    if result.get("reason"):
        print(f"  Reason: {result['reason']}")


def cmd_withdraw_proposal(args):
    try:
        result = api.withdraw_proposal(
            args.proposal_id,
            proposer=getattr(args, "proposer", "") or "",
            **_backend_kwargs(args),
        )
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Withdrawn proposal {result['proposal_id']}")


def cmd_list(args):
    sort = args.sort if args.sort != "id" else None
    if args.by_impact:
        sort = "impact"
    fmt = getattr(args, "format", "full")
    result = api.list_nodes(
        status=args.status,
        premises_only=args.premises,
        has_dependents=args.has_dependents,
        challenged=args.challenged,
        namespace=getattr(args, "namespace", None),
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        visible_to=_parse_visible_to(args),
        not_reviewed_since=args.not_reviewed_since,
        never_reviewed=args.never_reviewed,
        by_impact=sort == "impact",
        sort=sort,
        label=args.label,
        tag=_parse_tag_filters(args),
        limit=args.limit,
        offset=args.offset,
        **_backend_kwargs(args),
    )

    if args.never_reviewed and args.not_reviewed_since is not None:
        print("Warning: --never-reviewed makes --not-reviewed-since a no-op",
              file=sys.stderr)

    if not result["nodes"]:
        print("No matching nodes.")
        return

    if fmt == "names-only":
        for node in result["nodes"]:
            print(node["id"])
        return

    show_review = args.never_reviewed or args.not_reviewed_since is not None
    for node in result["nodes"]:
        marker = "+" if node["truth_value"] == "IN" else "-"
        jinfo = f"  ({node['justification_count']} justification{'s' if node['justification_count'] != 1 else ''})" if node["justification_count"] else "  (premise)"
        deps = f"  [{node['dependent_count']} dependents]" if node["dependent_count"] else ""
        stype = f"  <{node['source_type']}>" if node.get("source_type") else ""
        review_info = ""
        if show_review:
            if node.get("last_reviewed"):
                review_info = f"  (reviewed: {node['last_reviewed']}, {node.get('review_result', '?')})"
            elif node.get("justification_count", 0) > 0:
                review_info = "  (never reviewed)"
        print(f"  [{marker}] {node['id']}{jinfo}{deps}{stype}{review_info}")

    shown = len(result["nodes"])
    total = result["count"]
    if shown < total:
        print(f"\nShowing {shown} of {total} nodes")
    else:
        print(f"\n{total} node{'s' if total != 1 else ''}")


def cmd_list_gated(args):
    fmt = getattr(args, "format", "full")
    result = api.list_gated(
        visible_to=_parse_visible_to(args),
        **_backend_kwargs(args),
    )

    if not result["blockers"]:
        print("No active gates found. All gated beliefs are satisfied.")
        return

    if fmt == "names-only":
        for blocker_id, info in sorted(result["blockers"].items()):
            print(blocker_id)
            for gated in info["gated"]:
                print(gated["id"])
        return

    for blocker_id, info in sorted(result["blockers"].items()):
        print(f"  [{blocker_id}] {info['text']}")
        for gated in info["gated"]:
            print(f"    ⊢ {gated['id']}: {gated['text']}")
        print()

    print(f"{result['blocker_count']} blocker(s) gating {result['gated_count']} belief(s)")


def cmd_list_nogoods(args):
    nogoods = api.list_nogoods(**_backend_kwargs(args))
    if not nogoods:
        print("No nogoods recorded.")
        return
    for ng in nogoods:
        nodes_str = ", ".join(ng["nodes"])
        print(f"  [{ng['id']}] {nodes_str}")
        if ng.get("discovered"):
            print(f"    discovered: {ng['discovered']}")
        if ng.get("resolution"):
            print(f"    resolution: {ng['resolution']}")
    print(f"\n{len(nogoods)} nogood(s)")


def cmd_merge(args):
    """Merge a remote network.json into the local reasons.db."""
    try:
        result = api.merge_networks(
            args.theirs_file,
            strategy=args.strategy,
            dry_run=args.dry_run,
            **_backend_kwargs(args),
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print("Dry run — no changes applied\n")

    differs = result.get("value_differs", [])

    def print_differs(added):
        for d in differs:
            if d["added"] == added:
                print(f"    {d['id']}: exported {d['exported']}, {d['value']} here "
                      f"(its justifications give {d['value']} in this store)")

    if result["added"]:
        print(f"Added {result['added']} beliefs from remote")
        print_differs(True)
    if result["only_ours"]:
        print(f"Kept {result['only_ours']} beliefs only in local")

    if result["conflicts"]:
        if result["resolved"]:
            print(
                f"\nConflicts: {result['conflicts']} total, {result['resolved']} resolved"
            )
            if result["kept_ours"]:
                print(f"  Kept ours: {result['kept_ours']}")
            if result["kept_theirs"]:
                print(f"  Kept theirs: {result['kept_theirs']}")
                print_differs(False)
        else:
            print(f"\nConflicts: {result['conflicts']} unresolved")

        if args.strategy == "interactive" or not result["resolved"]:
            print()
            for c in result["conflict_details"]:
                print(f"  ~ {c['id']}")
                for field in c["fields"]:
                    if field == "text":
                        print(f"    text ours:   {c['ours_text']}")
                        print(f"    text theirs: {c['theirs_text']}")
                    elif field == "truth_value":
                        print(
                            f"    truth ours: {c['ours_truth']}  theirs: {c['theirs_truth']}"
                        )
                    else:
                        print(f"    {field} differs")
            if not args.dry_run:
                print("\nRe-run with --strategy ours|theirs|newest to resolve")
    elif not result["added"] and not result["only_ours"]:
        print("Already in sync — nothing to merge")

    if not args.dry_run and (result["added"] or result["resolved"]):
        print("\nDone. Run `reasons export` to update network.json")
    _exit_if_level_not_in_main_file(result, args)


def cmd_sync_status(args):
    """Compare reasons.db against network.json and report differences."""
    network_file = args.network_file
    output_json = getattr(args, "json", False)
    short = getattr(args, "short", False)

    if not Path(network_file).exists():
        if output_json:
            print(json.dumps({"in_sync": False, "error": f"{network_file} not found"}))
        else:
            print(f"No {network_file} found — nothing to compare against.")
            print("Run `reasons export` to create it.")
        return

    result = api.sync_status(network_file, **_backend_kwargs(args))

    if output_json:
        out = {
            "in_sync": result["in_sync"],
            "counts": {
                "new": len(result["new_in_db"]),
                "removed": len(result["only_in_file"]),
                "changed": len(result["changed"]),
            },
        }
        if not short:
            out["new_in_db"] = result["new_in_db"]
            out["only_in_file"] = result["only_in_file"]
            out["changed"] = result["changed"]
        print(json.dumps(out, indent=2))
        return

    if result["in_sync"]:
        print("In sync — reasons.db matches network.json")
        return

    if not short:
        if result["new_in_db"]:
            print(f"New in reasons.db ({len(result['new_in_db'])}):")
            for entry in result["new_in_db"]:
                print(f"  + {entry['id']}: {entry['text'][:60]}")
            print()

        if result["only_in_file"]:
            print(f"Only in {network_file} ({len(result['only_in_file'])}):")
            for entry in result["only_in_file"]:
                print(f"  - {entry['id']}: {entry['text'][:60]}")
            print()

        if result["changed"]:
            print(f"Changed ({len(result['changed'])}):")
            for entry in result["changed"]:
                print(f"  ~ {entry['id']} ({entry['field']})")
            print()

    total = len(result["new_in_db"]) + len(result["only_in_file"]) + len(result["changed"])
    print(f"{total} difference(s): {len(result['new_in_db'])} new, {len(result['only_in_file'])} removed, {len(result['changed'])} changed")


def cmd_report_gated(args):
    model = getattr(args, "model", None) or ""
    if model:
        from .llm import reset_cost_tracker
        reset_cost_tracker()

    result = api.report_gated(
        visible_to=_parse_visible_to(args),
        model=model,
        timeout=args.timeout,
        **_backend_kwargs(args),
    )

    report = result["report"]
    output_path = getattr(args, "output", None)
    if output_path:
        with open(output_path, "w") as f:
            f.write(report)
        print(f"Report written to {output_path}")
    else:
        print(report)

    print(
        f"  {result['blocker_count']} blocker(s), "
        f"{result['gated_count']} gated belief(s), "
        f"{result['retracted_count']} retracted premise(s)",
        file=sys.stderr,
    )

    if model:
        from .llm import format_cost_summary
        cost = format_cost_summary()
        if cost:
            print(f"  {cost}", file=sys.stderr)


def cmd_report(args):
    model = getattr(args, "model", None) or ""
    if model:
        from .llm import reset_cost_tracker
        reset_cost_tracker()

    result = api.report_belief(
        args.node_id,
        sources_db=getattr(args, "sources_db", None),
        model=model,
        timeout=args.timeout,
        **_backend_kwargs(args),
    )

    report = result["report"]
    output_path = getattr(args, "output", None)
    if output_path:
        with open(output_path, "w") as f:
            f.write(report)
        print(f"Report written to {output_path}")
    else:
        print(report)

    print(
        f"  {result['premise_count']} root premise(s)",
        file=sys.stderr,
    )

    if model:
        from .llm import format_cost_summary
        cost = format_cost_summary()
        if cost:
            print(f"  {cost}", file=sys.stderr)


def cmd_verify(args):
    from .llm import reset_cost_tracker, format_cost_summary
    reset_cost_tracker()

    result = api.verify_belief(
        args.node_id,
        trace=getattr(args, "trace", False),
        retract=getattr(args, "retract", False),
        dry_run=getattr(args, "dry_run", False),
        model=getattr(args, "model", "claude") or "claude",
        timeout=args.timeout,
        **_backend_kwargs(args),
    )

    beliefs = result["beliefs_checked"]

    if result["dry_run"]:
        print(f"--dry-run: {len(beliefs)} belief(s) would be verified:")
        for b in beliefs:
            has_src = "yes" if b.get("source") else "NO"
            print(f"  {b['id']} [source: {has_src}]")
        return

    markers = {
        "CONFIRMED": "+", "STALE": "-",
        "PARTIAL": "~", "INCONCLUSIVE": "?",
    }
    verdicts = result["results"]

    confirmed, stale, partial, inconclusive = [], [], [], []
    for b in beliefs:
        bid = b["id"]
        v = verdicts.get(bid, {})
        verdict = v.get("verdict", "INCONCLUSIVE")
        reason = v.get("reason", "")
        quote = v.get("quote")
        marker = markers.get(verdict, "?")

        print(f"\n  [{marker}] {verdict}: {bid}")
        if reason:
            print(f"      {reason}")
        if quote:
            print(f'      Quote: "{quote}"')

        if verdict == "CONFIRMED":
            confirmed.append(bid)
        elif verdict == "STALE":
            stale.append(bid)
        elif verdict == "PARTIAL":
            partial.append(bid)
        else:
            inconclusive.append(bid)

    if result["is_derived"] and getattr(args, "trace", False):
        total = len(beliefs)
        print(f"\n  Antecedent summary: {len(confirmed)}/{total} confirmed, "
              f"{len(stale)} stale, {len(partial)} partial, "
              f"{len(inconclusive)} inconclusive")

    if result.get("retract_failed"):
        print(f"\n  WARNING: failed to retract: {', '.join(result['retract_failed'])}", file=sys.stderr)
    if result.get("stamp_failed"):
        print(f"\n  WARNING: failed to stamp verified_at: {', '.join(result['stamp_failed'])}", file=sys.stderr)

    print(f"\nResults: {len(confirmed)} confirmed, {len(stale)} stale, "
          f"{len(partial)} partial, {len(inconclusive)} inconclusive")

    cost = format_cost_summary()
    if cost:
        print(f"  {cost}", file=sys.stderr)


def cmd_list_negative(args):
    result = api.list_negative(
        visible_to=_parse_visible_to(args),
        model=getattr(args, "model", None) or "claude",
        skip_llm=getattr(args, "no_llm", False),
        **_backend_kwargs(args),
    )

    if not result["negative"]:
        print("No negative beliefs found.")
        return

    for item in result["negative"]:
        print(f"  [-] {item['id']}: {item['text']}")

    print(f"\n{result['count']} negative belief(s) "
          f"({result['candidates']} candidates from {result['total']} IN nodes)")


def cmd_topics(args):
    result = api.topics(
        limit=args.limit,
        **_backend_kwargs(args),
    )
    if getattr(args, "json", False):
        import json
        print(json.dumps(result, indent=2))
        return
    if not result["topics"]:
        print("No topics found.")
        return
    for item in result["topics"]:
        print(f"  {item['topic']} ({item['count']})")
    print(f"\n{len(result['topics'])} topics from {result['total_nodes']} nodes")


def cmd_build_wiki(args):
    _require_sqlite(args, "build-wiki")
    model = getattr(args, "model", None) or ""
    if model:
        from .llm import reset_cost_tracker
        reset_cost_tracker()
    result = api.build_wiki(
        output_dir=args.output,
        status=args.status or None,
        max_topics=args.max_topics,
        cluster=args.cluster,
        n_clusters=args.n_clusters,
        seed=args.seed,
        embedding_model=args.embedding_model,
        visible_to=_parse_visible_to(args),
        model=model,
        timeout=args.timeout,
        parallel=getattr(args, "parallel", 0) or 0,
        db_path=args.db,
    )
    print(f"Wiki written to {result['output_dir']}/")
    print(f"  {result['total_nodes']} beliefs across {result['pages']} pages")
    if result.get("removed"):
        print(f"  Removed {len(result['removed'])} page(s) of an earlier build: "
              f"{', '.join(result['removed'])}")
    if result.get("kept"):
        print(f"  Kept {len(result['kept'])} page(s) of an earlier build edited since: "
              f"{', '.join(result['kept'])}")
    if result.get("left"):
        print(f"  No pages written, so nothing was removed: {len(result['left'])} "
              f"page(s) of an earlier build left in place: {', '.join(result['left'])}")
    if result.get("overwritten"):
        print(f"  Overwrote {len(result['overwritten'])} file(s) no earlier build "
              f"recorded: {', '.join(result['overwritten'])} (not recorded, so no "
              "later build removes them)")
    if model:
        from .llm import format_cost_summary
        cost = format_cost_summary()
        if cost:
            print(f"  {cost}", file=sys.stderr)


def cmd_review_beliefs(args):
    _require_sqlite(args, "review-beliefs")
    import json
    from datetime import datetime
    from .llm import reset_cost_tracker, format_cost_summary
    reset_cost_tracker()

    model = getattr(args, "model", None) or "claude"
    ts = datetime.now().isoformat(timespec="seconds")
    write_report = not args.no_report

    report_path = None
    if write_report:
        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"review-beliefs-{ts.replace(':', '')}.json"

    def _build_report(results, status):
        invalid = sum(1 for r in results if not r.get("valid", True))
        insufficient = sum(1 for r in results if not r.get("sufficient", True))
        unnecessary = sum(1 for r in results if not r.get("necessary", True))
        return {
            "timestamp": ts,
            "status": status,
            "model": model,
            "timeout": args.timeout,
            "dry_run": args.dry_run,
            "filters": {
                "belief_ids": args.ids or None,
                "min_depth": args.min_depth,
                "depends_on": args.depends_on,
                "namespace": args.namespace,
                "sample": args.sample,
                "visible_to": _parse_visible_to(args),
            },
            "reviewed": len(results),
            "total_derived": None,
            "summary": {
                "invalid": invalid,
                "insufficient": insufficient,
                "unnecessary": unnecessary,
            },
            "results": results,
        }

    def _write_report(results, status):
        if report_path is not None:
            report_path.write_text(json.dumps(_build_report(results, status), indent=2))

    on_batch = (lambda results: _write_report(results, "partial")) if write_report else None

    result = api.review_beliefs(
        belief_ids=args.ids or None,
        model=model,
        timeout=args.timeout,
        min_depth=args.min_depth,
        depends_on=args.depends_on,
        namespace=args.namespace,
        sample=args.sample,
        visible_to=_parse_visible_to(args),
        dry_run=args.dry_run,
        on_batch=on_batch,
        include_out=args.include_out,
        db_path=args.db,
    )

    reviews = result["results"]
    if not reviews:
        print("No derived beliefs to review.")
        return

    invalid = [r for r in reviews if not r.get("valid", True)]

    for r in reviews:
        flags = []
        if not r.get("valid", True):
            flags.append("INVALID")
        if not r.get("sufficient", True):
            flags.append("INSUFFICIENT")
        if not r.get("necessary", True):
            unneeded = r.get("unnecessary_antecedents", [])
            flag = "UNNECESSARY"
            if unneeded:
                flag += f"({', '.join(unneeded)})"
            flags.append(flag)

        if flags:
            print(f"  [{' | '.join(flags)}] {r['id']}")
            if r.get("comment"):
                print(f"    {r['comment']}")

    print(f"\nReviewed {result['reviewed']} of {result['total_derived']} derived beliefs")
    print(f"  Invalid: {result['invalid']}  Insufficient: {result['insufficient']}"
          f"  Unnecessary: {result['unnecessary']}")

    if report_path is not None:
        report = _build_report(reviews, "complete")
        report["total_derived"] = result["total_derived"]
        report_path.write_text(json.dumps(report, indent=2))
        print(f"  Report: {report_path}")

    if args.output:
        with open(args.output, "w") as f:
            f.write("# Belief Review Findings\n\n")
            for r in reviews:
                v = "PASS" if r.get("valid", True) else "FAIL"
                s = "PASS" if r.get("sufficient", True) else "FAIL"
                n = "PASS" if r.get("necessary", True) else "FAIL"
                f.write(f"### {r['id']}\n")
                f.write(f"- Valid: {v}\n- Sufficient: {s}\n- Necessary: {n}\n")
                if r.get("unnecessary_antecedents"):
                    f.write(f"- Unnecessary antecedents: {', '.join(r['unnecessary_antecedents'])}\n")
                if r.get("comment"):
                    f.write(f"- Comment: {r['comment']}\n")
                f.write("\n")
        print(f"\nWrote findings to {args.output}")

    if args.auto_retract and not args.dry_run and invalid:
        print(f"\nRetracting {len(invalid)} invalid belief(s)...")
        for r in invalid:
            reason = f"review-beliefs: {r.get('comment', 'invalid')}"
            try:
                node_data = api.export_network(db_path=args.db)["nodes"].get(r["id"], {})
                if node_data.get("truth_value") == "OUT":
                    api.set_metadata(r["id"], "retract_reason", reason, db_path=args.db)
                    print(f"  UPDATED reason for {r['id']}")
                else:
                    api.retract_node(r["id"], reason=reason, db_path=args.db)
                    print(f"  RETRACTED {r['id']}")
            except Exception as e:
                print(f"  ERROR retracting {r['id']}: {e}", file=sys.stderr)

    if args.auto_defeat and not args.dry_run and invalid:
        print(f"\nDefeating {len(invalid)} invalid belief(s) with scope beliefs...")
        for r in invalid:
            scope_findings = r.get("scope_findings", [])
            missing_property = r.get("missing_property", r.get("comment", "invalid"))
            reason_type = r.get("defeat_reason_type", "")
            try:
                if scope_findings:
                    result = api.defeat_with_scope(
                        r["id"], 0, scope_findings, missing_property,
                        defeater_type="invalid-inference",
                        defeat_reason_type=reason_type, db_path=args.db)
                    rt = f" [{reason_type}]" if reason_type else ""
                    print(f"  DEFEATED {r['id']} with {len(result['scope_belief_ids'])} scope belief(s){rt}")
                else:
                    api.defeat_justification(
                        r["id"], 0, r.get("comment", "invalid"),
                        defeater_type="invalid-inference",
                        defeat_reason_type=reason_type, db_path=args.db)
                    rt = f" [{reason_type}]" if reason_type else ""
                    print(f"  DEFEATED {r['id']} (bare defeater, no scope findings){rt}")
            except Exception as e:
                print(f"  ERROR defeating {r['id']}: {e}", file=sys.stderr)

    cost = format_cost_summary()
    if cost:
        print(f"  {cost}", file=sys.stderr)


def cmd_review_justifications(args):
    _require_sqlite(args, "review-justifications")
    from .llm import reset_cost_tracker, format_cost_summary
    reset_cost_tracker()

    model = getattr(args, "model", None) or "claude"

    result = api.review_justifications(
        belief_ids=[args.node] if args.node else None,
        model=model,
        timeout=args.timeout,
        min_antecedents=args.min_antecedents,
        parallel=args.parallel,
        db_path=args.db,
    )

    reviews = result["results"]
    if not reviews:
        print("No multi-antecedent SL justifications to review.")
        return

    for r in reviews:
        cls = r.get("classification", "ALL")
        if cls in ("ANY", "MIXED"):
            print(f"  [{cls}] {r['id']}")
            if r.get("comment"):
                print(f"    {r['comment']}")
            if cls == "ANY":
                indep = r.get("independent_antecedents", [])
                if indep:
                    sl = ",".join(indep)
                    print(f"    Fix: reasons add-justification {r['id']} --sl {sl} --any")
            elif cls == "MIXED":
                req = r.get("required_antecedents", [])
                indep = r.get("independent_antecedents", [])
                if req:
                    print(f"    Required together: {', '.join(req)}")
                if indep:
                    print(f"    Independent: {', '.join(indep)}")

    print(f"\nReviewed {result['reviewed']} justifications")
    print(f"  Keep ALL: {result['keep_all']}  Convert ANY: {result['convert_any']}"
          f"  Mixed: {result['convert_mixed']}")

    if args.output:
        with open(args.output, "w") as f:
            f.write("# Justification Review\n\n")
            for r in reviews:
                cls = r.get("classification", "ALL")
                f.write(f"### {r['id']}\n")
                f.write(f"- Classification: {cls}\n")
                if r.get("required_antecedents"):
                    f.write(f"- Required: {', '.join(r['required_antecedents'])}\n")
                if r.get("independent_antecedents"):
                    f.write(f"- Independent: {', '.join(r['independent_antecedents'])}\n")
                if r.get("comment"):
                    f.write(f"- Comment: {r['comment']}\n")
                f.write("\n")
        print(f"\nWrote findings to {args.output}")

    cost = format_cost_summary()
    if cost:
        print(f"  {cost}", file=sys.stderr)


def cmd_review_premises(args):
    _require_sqlite(args, "review-premises")
    import json
    from datetime import datetime
    from .llm import reset_cost_tracker, format_cost_summary
    reset_cost_tracker()

    model = getattr(args, "model", None) or "claude"
    ts = datetime.now().isoformat(timespec="seconds")
    write_report = not args.no_report

    report_path = None
    if write_report:
        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"review-premises-{ts.replace(':', '')}.json"

    def _build_report(results, status, total_premises=None, skipped=0):
        inaccurate = sum(1 for r in results if not r.get("accurate", True))
        overgeneralized = sum(1 for r in results
                             if r.get("accurate", True) and not r.get("well_scoped", True))
        return {
            "timestamp": ts,
            "status": status,
            "model": model,
            "timeout": args.timeout,
            "dry_run": args.dry_run,
            "filters": {
                "belief_ids": args.ids or None,
                "sample": args.sample,
                "visible_to": _parse_visible_to(args),
            },
            "reviewed": len(results),
            "total_premises": total_premises,
            "skipped_no_source": skipped,
            "summary": {
                "inaccurate": inaccurate,
                "overgeneralized": overgeneralized,
            },
            "results": results,
        }

    def _write_report(results, status):
        if report_path is not None:
            report_path.write_text(json.dumps(_build_report(results, status), indent=2))

    on_batch = (lambda results: _write_report(results, "partial")) if write_report else None

    result = api.review_premises(
        belief_ids=args.ids or None,
        model=model,
        timeout=args.timeout,
        sample=args.sample,
        visible_to=_parse_visible_to(args),
        dry_run=args.dry_run,
        on_batch=on_batch,
        parallel=getattr(args, "parallel", 0),
        db_path=args.db,
    )

    reviews = result["results"]
    if not reviews:
        print("No premises to review (no premises with resolvable sources found).")
        cost = format_cost_summary()
        if cost:
            print(f"  {cost}", file=sys.stderr)
        return

    inaccurate = [r for r in reviews if not r.get("accurate", True)]

    for r in reviews:
        flags = []
        if not r.get("accurate", True):
            err = r.get("error_type", "inaccurate")
            flags.append(f"INACCURATE({err})")
        if not r.get("well_scoped", True):
            flags.append("OVERGENERALIZED")

        if flags:
            print(f"  [{' | '.join(flags)}] {r['id']}")
            if r.get("comment"):
                print(f"    {r['comment']}")

    print(f"\nReviewed {result['reviewed']} of {result['total_premises']} premises"
          f" ({result['skipped_no_source']} skipped, no source)")
    print(f"  Inaccurate: {result['inaccurate']}  Overgeneralized: {result['overgeneralized']}")

    if report_path is not None:
        report = _build_report(reviews, "complete",
                               total_premises=result["total_premises"],
                               skipped=result["skipped_no_source"])
        report_path.write_text(json.dumps(report, indent=2))
        print(f"  Report: {report_path}")

    if args.auto_retract and not args.dry_run and inaccurate:
        print(f"\nRetracting {len(inaccurate)} inaccurate premise(s)...")
        for r in inaccurate:
            try:
                api.retract_node(r["id"],
                                 reason=f"review-premises: {r.get('error_type', 'inaccurate')}: {r.get('comment', '')}",
                                 db_path=args.db)
                print(f"  RETRACTED {r['id']}")
            except Exception as e:
                print(f"  ERROR retracting {r['id']}: {e}", file=sys.stderr)

    cost = format_cost_summary()
    if cost:
        print(f"  {cost}", file=sys.stderr)


def cmd_repair_premises(args):
    _require_sqlite(args, "repair-premises")
    import json
    from datetime import datetime
    from .llm import reset_cost_tracker, format_cost_summary
    reset_cost_tracker()

    model = getattr(args, "model", None) or "claude"
    ts = datetime.now().isoformat(timespec="seconds")
    write_report = not args.no_report

    report_path = None
    if write_report:
        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"repair-premises-{ts.replace(':', '')}.json"

    review_file = getattr(args, "review_file", None)
    belief_ids = args.ids or None

    if not review_file and not belief_ids:
        print("Error: provide premise IDs or --review-file", file=sys.stderr)
        return

    def _write_report(results, status):
        if report_path is not None:
            report = {
                "timestamp": ts,
                "status": status,
                "model": model,
                "dry_run": args.dry_run,
                "results": results,
            }
            report_path.write_text(json.dumps(report, indent=2))

    on_result = (lambda results: _write_report(results, "partial")) if write_report else None

    result = api.repair_premises(
        review_file=review_file,
        belief_ids=belief_ids,
        model=model,
        timeout=args.timeout,
        dry_run=args.dry_run,
        parallel=getattr(args, "parallel", 0),
        on_result=on_result,
        db_path=args.db,
    )

    repairs = result["results"]
    if not repairs:
        print("No inaccurate premises to repair.")
        cost = format_cost_summary()
        if cost:
            print(f"  {cost}", file=sys.stderr)
        return

    for r in repairs:
        action = r.get("action", "error")
        if action == "rewrite":
            label = "REWRITE"
        elif action == "retract":
            label = "RETRACT"
        else:
            label = "ERROR"
        print(f"  [{label}] {r['id']}")
        if r.get("rationale"):
            print(f"    {r['rationale']}")
        if action == "rewrite" and r.get("corrected_text"):
            text = r["corrected_text"][:100]
            if len(r["corrected_text"]) > 100:
                text += "..."
            print(f"    -> {text}")

    print(f"\nRepaired {len(repairs)} of {result['total_inaccurate']} inaccurate premises")
    print(f"  Rewritten: {result['rewritten']}  Retracted: {result['retracted']}"
          f"  Failed: {result['failed']}")

    if report_path is not None:
        _write_report(repairs, "complete")
        print(f"  Report: {report_path}")

    cost = format_cost_summary()
    if cost:
        print(f"  {cost}", file=sys.stderr)


def cmd_propose_update(args):
    _require_sqlite(args, "propose-update")
    import json as _json
    from datetime import datetime
    from .llm import reset_cost_tracker, format_cost_summary
    reset_cost_tracker()

    from .propose_update import format_proposals_file

    model = getattr(args, "model", None) or "claude"
    ts = datetime.now().isoformat(timespec="seconds")
    write_report = not args.no_report
    output_format = getattr(args, "format", "markdown") or "markdown"

    report_path = None
    if write_report:
        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"propose-update-{ts.replace(':', '')}.json"

    def on_batch(results):
        if report_path is not None:
            report_path.write_text(_json.dumps({
                "timestamp": ts,
                "status": "partial",
                "model": model,
                "proposals": results,
            }, indent=2))

    result = api.propose_update(
        belief_ids=args.ids or None,
        model=model,
        timeout=args.timeout,
        stale_only=args.stale_only,
        namespace=args.namespace,
        sample=args.sample,
        on_batch=on_batch,
        db_path=args.db,
    )

    proposals = result["proposals"]
    cascades = result.get("cascades", {})

    if not proposals:
        print("No updates proposed.")
        return

    for p in proposals:
        action = p["action"].upper()
        basis = p.get("basis", "")
        fm = p.get("failure_mode", "")
        print(f"  [{action}] {p['id']}  ({fm}, {basis})")
        if p.get("comment"):
            print(f"    {p['comment']}")

    print(f"\nReviewed {result['reviewed']} beliefs, {len(proposals)} update(s) proposed")

    if output_format == "markdown":
        net_result = api.export_network(db_path=args.db)
        nodes = net_result.get("nodes", {})
        output_file = args.output or "proposed-updates.md"
        content = format_proposals_file(proposals, nodes=nodes, cascades=cascades)
        Path(output_file).write_text(content)
        print(f"\nWrote proposals to {output_file}")
    else:
        output_file = args.output or "proposed-updates.json"
        Path(output_file).write_text(_json.dumps({
            "timestamp": ts,
            "model": model,
            "reviewed": result["reviewed"],
            "proposals": proposals,
            "cascades": {k: v for k, v in cascades.items()},
        }, indent=2))
        print(f"\nWrote proposals to {output_file}")

    if write_report and report_path is not None:
        report_path.write_text(_json.dumps({
            "timestamp": ts,
            "status": "complete",
            "model": model,
            "reviewed": result["reviewed"],
            "proposals": proposals,
        }, indent=2))
        print(f"  Report: {report_path}")

    if getattr(args, "store", False) and proposals:
        store_result = api.store_llm_proposals(
            result, proposer=getattr(args, "proposer", "llm"),
            db_path=args.db,
        )
        print(f"\nStored {store_result['count']} proposal(s) in proposals table")
        for s in store_result["stored"]:
            print(f"  {s['proposal_id']} ({s['action']} {s['node_id']})")
        for sk in store_result["skipped"]:
            print(f"  SKIP {sk['node_id']}: {sk['reason']}")

    cost = format_cost_summary()
    if cost:
        print(f"  {cost}", file=sys.stderr)


def cmd_repair_smuggled(args):
    _require_sqlite(args, "repair-smuggled")

    model = getattr(args, "model", None) or "claude"
    review_file = getattr(args, "review_file", None)
    belief_ids = args.ids if args.ids else None

    if not review_file and not belief_ids:
        print("Error: provide either --review-file or belief IDs", file=sys.stderr)
        sys.exit(1)

    result = api.repair_smuggled(
        review_file=review_file,
        belief_ids=belief_ids,
        model=model,
        timeout=args.timeout,
        dry_run=args.dry_run,
        db_path=args.db,
    )

    repairs = result["repairs"]
    for r in repairs:
        status = r["status"].upper()
        print(f"  [{status}] {r['id']}")
        if r.get("smuggled_claim"):
            print(f"    Smuggled: {r['smuggled_claim']}")
        if r.get("matched_premises"):
            print(f"    Linked: {', '.join(r['matched_premises'])}")
        if r.get("rationale"):
            print(f"    Rationale: {r['rationale']}")
        if r.get("error"):
            print(f"    Error: {r['error']}")

    print(f"\nTotal invalid: {result['total_invalid']}")
    print(f"  Repaired: {result['repaired']}  No candidates: {result['no_candidates']}"
          f"  No match: {result['no_match']}  Extract failed: {result['extraction_failed']}"
          f"  Errors: {result['errors']}")

    if args.dry_run:
        print("\n  (dry run -- no changes applied)")


def cmd_repair(args):
    _require_sqlite(args, "repair")
    from .llm import reset_cost_tracker, format_cost_summary
    reset_cost_tracker()

    model = getattr(args, "model", None) or "claude"
    review_file = getattr(args, "review_file", None)
    belief_ids = args.ids if args.ids else None

    if not review_file and not belief_ids:
        print("Error: provide either --review-file or belief IDs", file=sys.stderr)
        sys.exit(1)

    result = api.repair(
        review_file=review_file,
        belief_ids=belief_ids,
        model=model,
        timeout=args.timeout,
        dry_run=args.dry_run,
        db_path=args.db,
    )

    for r in result["results"]:
        status = r["status"].upper()
        pattern = r.get("pattern") or "?"
        print(f"  [{status}] {r['id']} ({pattern})")
        if r.get("rationale"):
            print(f"    {r['rationale']}")
        if r.get("smuggled_claim"):
            print(f"    Smuggled: {r['smuggled_claim']}")
        if r.get("matched_premises"):
            print(f"    Linked: {', '.join(r['matched_premises'])}")
        if r.get("softened_text"):
            print(f"    Softened: {r['softened_text']}")
        if r.get("error"):
            print(f"    Error: {r['error']}")

    print(f"\nTotal invalid: {result['total_invalid']}")
    print(f"  Linked: {result['linked']}  Softened: {result['softened']}"
          f"  Abandoned: {result['abandoned']}  Research: {result['needs_research']}"
          f"  Failed: {result['failed']}  Errors: {result['errors']}")

    if args.dry_run:
        print("\n  (dry run -- no changes applied)")

    cost = format_cost_summary()
    if cost:
        print(f"  {cost}", file=sys.stderr)


def cmd_contradictions(args):
    _require_sqlite(args, "detect-contradictions")

    if args.accept:
        accept_path = Path(args.accept)
        if not accept_path.exists():
            print(f"File not found: {accept_path}", file=sys.stderr)
            sys.exit(1)
        plan = api.parse_contradiction_plan(accept_path.read_text())
        if not plan:
            print("No APPLY entries found in plan file.")
            return
        result = api.apply_contradiction_plan(plan, db_path=args.db)
        for err in result["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
        if result["nogoods"]:
            print(f"Applied {result['applied']} nogood(s):")
            for n in result["nogoods"]:
                changed = n.get("changed", [])
                print(f"  {n['id']}: nogood={n.get('nogood_id', '?')}, "
                      f"changed {len(changed)} node(s)")
        else:
            print("No nogoods to apply.")
        return

    from .llm import reset_cost_tracker, format_cost_summary
    reset_cost_tracker()

    model = getattr(args, "model", None) or "claude"
    output = args.output
    result = api.detect_contradictions(
        belief_ids=args.ids or None,
        model=model,
        timeout=args.timeout,
        sample=args.sample,
        auto_apply=args.auto_apply,
        semantic=args.semantic,
        embedding_model=args.embedding_model,
        output_path=output if not args.auto_apply else None,
        db_path=args.db,
    )

    contradictions = result["contradictions"]
    if not contradictions:
        print(f"No contradictions detected among {result['checked']} IN beliefs.")
        return

    for c in contradictions:
        severity = c.get("severity", "")
        sev_str = f" ({severity})" if severity else ""
        print(f"  [NOGOOD] {c['id']}{sev_str}")
        print(f"    Claims: {', '.join(c['claims'])}")
        if c.get("analysis"):
            print(f"    Analysis: {c['analysis']}")

    print(f"\nChecked {result['checked']} of {result['total_in']} IN beliefs")
    print(f"  Found: {result['found']}  Applied: {result['applied']}")

    if args.auto_apply and result.get("applied_details"):
        print(f"\nApplied {result['applied']} nogood(s):")
        for d in result["applied_details"]:
            changed = d.get("changed", [])
            print(f"  {d.get('id', '?')}: nogood={d.get('nogood_id', '?')}, "
                  f"changed {len(changed)} node(s)")
    elif not args.auto_apply:
        print(f"\nWrote {output} — review, then run:")
        print(f"  reasons contradictions --accept {output}")

    cost = format_cost_summary()
    if cost:
        print(f"  {cost}", file=sys.stderr)


def cmd_model_calls(args):
    kwargs = _backend_kwargs(args)
    store = _model_store(args)
    if args.except_embeddings and args.action != "refuse":
        print("Error: --except-embeddings goes with refuse", file=sys.stderr)
        sys.exit(1)
    try:
        if args.action == "refuse":
            result = api.refuse_model_calls(
                except_embeddings=args.except_embeddings, **kwargs)
        elif args.action == "allow":
            result = api.allow_model_calls(**kwargs)
        else:
            result = api.model_calls_status(**kwargs)
    except Exception as e:  # noqa: BLE001 - one line, never a traceback
        reason = model_calls.redact(e, store).replace("\n", " ")
        print(f"Error: cannot {args.action} model calls for this store: "
              f"{reason}", file=sys.stderr)
        sys.exit(1)

    print(f"Model calls: {'refused' if result['refused'] else 'allowed'}")
    print("Embedding calls: "
          f"{'refused' if result['embeddings_refused'] else 'allowed'}")
    value = result["value"]
    if value is None:
        key_state = "not set"
    elif result["known_level"]:
        key_state = f"{value} ({model_calls.KNOWN_LEVELS[value]})"
    else:
        key_state = (f"{value!r} (not a known level; refuses every model "
                     f"call)")
    print(f"  store {result['store']}: key {model_calls.STORE_KEY}: {key_state}")
    if result["env_refuses"]:
        env_state = "set, refuses every model call"
    else:
        env_state = "not set"
    print(f"  environment {model_calls.NO_MODEL_ENV}: {env_state}")
    if result.get("in_main_file") is False:
        change = "set" if args.action == "refuse" else "removed"
        print(_key_not_in_main_file_warning(result["store"], change),
              file=sys.stderr)
        sys.exit(EXIT_KEY_NOT_IN_MAIN_FILE)


# Commands that send store text to a model, each with whether this
# invocation does: a mode such as --dry-run or --no-llm calls no model and
# keeps working when model calls are refused.
_MODEL_CALLING_COMMANDS = {
    "ask": lambda a: a.dual or not a.no_synth,
    "build-wiki": lambda a: bool(a.model),
    "classify-defeaters": lambda a: True,
    "contradictions": lambda a: not a.accept,
    "derive": lambda a: not a.dry_run,
    "list-negative": lambda a: not a.no_llm,
    "propose-update": lambda a: True,
    "repair": lambda a: True,
    "repair-premises": lambda a: True,
    "repair-smuggled": lambda a: True,
    "report": lambda a: bool(a.model),
    "report-gated": lambda a: bool(a.model),
    "research": lambda a: True,
    "review-beliefs": lambda a: True,
    "review-justifications": lambda a: True,
    "review-premises": lambda a: True,
    "verify": lambda a: not a.dry_run,
}

# Commands that send store text to an embedding endpoint, in the same form.
# They are refused by REASONS_NO_MODEL and by the key at level refuse (or an
# unknown value), not at refuse-language-models.
_EMBEDDING_CALLING_COMMANDS = {
    "embed": lambda a: True,
    "similar": lambda a: True,
}

# Of the model-calling commands, the ones that run on PostgreSQL; the rest
# refuse --pg themselves.
_PG_MODEL_CALLING_COMMANDS = {"list-negative", "report", "report-gated", "verify"}


def _model_store(args):
    """The store a command works on: a SQLite path, a PgStore, or None."""
    pg = getattr(args, "pg", None) or os.environ.get("REASONS_PG_CONNINFO")
    if pg:
        did = (getattr(args, "domain_id", None)
               or getattr(args, "project_id", None)
               or os.environ.get("REASONS_DOMAIN_ID")
               or os.environ.get("REASONS_PROJECT_ID"))
        return model_calls.PgStore(pg, did) if did else None
    return getattr(args, "db", None)


def _refuse_model_calls_early(args, store):
    """Exit before a model-calling command reads anything, if refused."""
    kind = model_calls.LANGUAGE_MODEL
    calls_model = _MODEL_CALLING_COMMANDS.get(args.command)
    if calls_model is None:
        kind = model_calls.EMBEDDING
        calls_model = _EMBEDDING_CALLING_COMMANDS.get(args.command)
    if calls_model is None or not calls_model(args):
        return
    if (isinstance(store, model_calls.PgStore)
            and args.command not in _PG_MODEL_CALLING_COMMANDS):
        store = None
    refused = model_calls.refusal(None)
    if refused is None and store is not None:
        try:
            value = model_calls.read_store_key(store)
        except Exception as e:  # noqa: BLE001 - unreadable fails closed
            reason = model_calls.redact(e, store).replace("\n", " ")
            print(f"Error: cannot read the {model_calls.STORE_KEY} key of "
                  f"{model_calls.describe_store(store)}, so the command "
                  f"does not run: {reason}", file=sys.stderr)
            sys.exit(1)
        refused = model_calls.store_refusal(store, value, kind)
    if refused is not None:
        print(f"Error: {refused}", file=sys.stderr)
        sys.exit(EXIT_MODEL_CALLS_REFUSED)


# Commands a batch runs under a hold of its store (api.begin_hold): each
# reaches the store through api._with_network alone, so one load and one
# save serve a run of them. A command not listed here runs in a batch with
# no hold open, exactly as it runs alone. A member must leave the network
# in a state that a save and a load would give back unchanged, and must not
# change what a save carries from the file (the rows of node_tags and
# node_sources it keeps); the README lists what a save and a load derive
# and why each member keeps it. The equality test of tests/test_batch.py
# emits every member.
BATCH_HELD_COMMANDS = frozenset({
    # write through the store's context
    "add", "add-justification", "remove-justification", "retract", "assert",
    "nogood", "set-metadata", "add-repo", "pin-lines", "hash-sources",
    "stamp-links", "convert-to-premise", "challenge", "defend", "supersede",
    "propagate", "review-link", "backfill-hashes",
    # read through it, or write with a flag (check-stale, check-sources)
    "status", "explain", "log", "repos", "list-nogoods", "what-if",
    "check-links", "check-integrity", "check-stale",
    # read through it plus the sources added with add-source, which no held
    # command writes; record-quotes writes through the context
    "record-quotes", "check-quotes", "check-sources",
})

# Metadata keys a held set-metadata must not write. A save writes node_tags
# rows from "tags" and "access_tags" and keeps the rows it finds, so a value
# replaced between two saves leaves rows that one save at the end would not
# write; a load drops "_retracted" from an IN node, and the other
# underscore keys are the network's own marks, which a load reads back.
_UNHELD_METADATA_KEYS = ("tags", "access_tags")


def _runs_held(args):
    """Whether a batch runs this parsed step under the hold of its store.

    check-sources --retract and check-stale --upgrade-hashes or --git write
    and then report a finding by a non-zero exit; they run with no hold
    open. set-metadata of a key in _UNHELD_METADATA_KEYS or of a key that
    begins with an underscore runs with no hold open.
    """
    if args.command not in BATCH_HELD_COMMANDS:
        return False
    if args.command == "check-sources" and args.retract:
        return False
    if args.command == "check-stale" and (args.upgrade_hashes or args.git):
        return False
    if args.command == "set-metadata" and (
            args.key in _UNHELD_METADATA_KEYS or args.key.startswith("_")):
        return False
    return True


# Commands a batch refuses before any step runs: init makes or replaces the
# store the batch holds, a batch inside a batch would hold it twice, and a
# command that can call a model or an embedding endpoint is refused by name
# whatever its options. cluster-list and deduplicate build a
# sentence-embedding model (cluster.ClusterCache) and are not on the lists
# of model-calling commands above.
BATCH_REFUSED_COMMANDS = (
    {"init": "it creates or replaces the store",
     "batch": "a batch does not run inside a batch",
     "cluster-list": "it builds a sentence-embedding model",
     "deduplicate": "it can build a sentence-embedding model"}
    | {name: "it can call a model" for name in _MODEL_CALLING_COMMANDS}
    | {name: "it can call an embedding endpoint"
       for name in _EMBEDDING_CALLING_COMMANDS}
)

# Options that name a store; the store of every step is the batch's.
_STORE_OPTIONS = ("--db", "--pg", "--domain-id", "--project-id")


def _names_a_store(step):
    """Whether a step's arguments name a store (or come before the command).

    Tokens after "--" are positionals and name nothing.
    """
    if step[0].startswith("-"):
        return True
    for token in step[1:]:
        if token == "--":
            break
        option = token.split("=", 1)[0]
        if option in _STORE_OPTIONS and not (step[0] == "search-sources"
                                             and option == "--db"):
            return True
    return False


def _read_batch_steps(source):
    """[(line number, argument list)] of a steps file, blank lines skipped.

    The file is read as UTF-8, as JSON is, whatever the locale.
    """
    if source == "-":
        raw = getattr(sys.stdin, "buffer", None)
        text = raw.read().decode("utf-8") if raw is not None else sys.stdin.read()
    else:
        text = Path(source).read_bytes().decode("utf-8")
    steps = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            step = json.loads(line)
        except ValueError as e:
            raise ValueError(f"line {number}: not JSON ({e})") from None
        if (not isinstance(step, list) or not step
                or not all(isinstance(a, str) for a in step)):
            raise ValueError(f"line {number}: not a non-empty JSON array of strings")
        steps.append((number, step))
    return steps


def _validate_batch(steps, db):
    """Parse every step; return the parsed arguments or raise ValueError."""
    import contextlib
    import io

    parser = _build_parser()
    parsed = []
    for k, (number, step) in enumerate(steps, 1):
        where = f"step {k} (line {number})"
        if _names_a_store(step):
            raise ValueError(f"{where}: names a store or a global option; "
                             f"the store of every step is the batch's --db")
        refused = BATCH_REFUSED_COMMANDS.get(step[0])
        if refused:
            raise ValueError(f"{where}: {step[0]} is refused in a batch: {refused}")
        err = io.StringIO()
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(err):
                args = parser.parse_args(["--db", db] + step)
        except SystemExit:
            lines = err.getvalue().strip().splitlines()
            why = lines[-1] if lines else "not a command line"
            raise ValueError(f"{where}: {why}") from None
        parsed.append(args)
    return parsed


def _capture_like(stream):
    """A text stream that encodes as stream does: same encoding, same error
    mode, nothing buffered, so that a print that fails on stream fails on
    the capture at the same call."""
    import io

    encoding = getattr(stream, "encoding", None) or "utf-8"
    errors = getattr(stream, "errors", None) or "strict"
    return io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors=errors,
                            newline="\n", write_through=True)


def _captured(capture):
    capture.flush()
    return capture.buffer.getvalue().decode(capture.encoding, "surrogateescape")


def _print_as_alone(error):
    """Print the traceback of an error a step did not catch as the
    interpreter prints it for the command run alone: the frames from the
    outermost down to main(), then those from the step's dispatch down."""
    import itertools
    import traceback

    exc = traceback.TracebackException.from_exception(error)
    frame = sys._getframe()
    while frame is not None and frame.f_code is not main.__code__:
        frame = frame.f_back
    frames = []
    while frame is not None:
        frames.append(frame)
        frame = frame.f_back
    frames.reverse()
    # The frames with the position of the call each stands at, as the
    # interpreter's own traceback records it (Python 3.11 and later mark
    # it under the line, and show the source of python -c); before 3.11,
    # extract_stack gives what a traceback holds.
    extended = getattr(traceback.StackSummary, "_extract_from_extended_frame_gen", None)
    if extended is not None and hasattr(main.__code__, "co_positions"):
        def with_positions():
            for f in frames:
                found = next(itertools.islice(f.f_code.co_positions(), f.f_lasti // 2, None),
                             None) if f.f_lasti >= 0 else None
                yield f, (found if found is not None and found[0] is not None
                          else (f.f_lineno, None, None, None))
        outer = list(extended(with_positions(), limit=None, lookup_lines=True,
                              capture_locals=False))
    else:
        outer = list(traceback.extract_stack(frames[-1])) if frames else []
    exc.stack = traceback.StackSummary.from_list(outer + list(exc.stack)[1:])
    print("".join(exc.format()), end="", file=sys.stderr)


def _run_batch_step(args):
    """Run one parsed step through the dispatch; (exit code, stdout, stderr).

    A step that opens a held store's own file (api.StoreFileRead) returns
    exit None; the batch refuses it.
    """
    import contextlib

    out, err = _capture_like(sys.stdout), _capture_like(sys.stderr)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            _dispatch(args)
            code = 0
        except SystemExit as e:
            if e.code is None:
                code = 0
            elif isinstance(e.code, int):
                code = e.code
            else:
                print(e.code, file=sys.stderr)
                code = 1
        except api.StoreFileRead:
            code = None
        except Exception as e:  # noqa: BLE001 - reported as the step's error
            _print_as_alone(e)
            code = 1
    return code, _captured(out), _captured(err)


def _end_batch_hold(db, save):
    """End the batch's hold with nothing of it on standard output (a
    subscriber notified by the save may print); True when it saved."""
    import contextlib

    with contextlib.redirect_stdout(sys.stderr):
        return api.end_hold(db, save=save)


def _node_reading(db, path):
    """The first node, by id, of the held network whose source resolves to
    path, or None."""
    from .check_stale import resolve_source_path

    with api._with_network(db) as net:
        repos = {name: Path(p) for name, p in net.repos.items()}
        db_dir = Path(db).resolve().parent
        for nid in sorted(net.nodes):
            node = net.nodes[nid]
            if not node.source:
                continue
            found = resolve_source_path(node.source, repos, db_dir,
                                        agent=(node.metadata or {}).get("agent"))
            if found is not None and os.path.realpath(found) == path:
                return nid
    return None


def _rebuild_hold(db, held_steps, at_step):
    """Drop the open hold and run its earlier steps again from the store
    with their output dropped; an error message when one of them does not
    exit as it did, else None. On an error nothing of the hold is kept."""
    _end_batch_hold(db, save=False)
    api.begin_hold(db)
    for j, again_args, first_code in held_steps:
        again, _, _ = _run_batch_step(again_args)
        state = api.hold_state(db)
        if again != first_code or state["failed"] or state["refused"]:
            _end_batch_hold(db, save=False)
            return (f"the hold dropped at step {at_step} was run again from the "
                    f"store and step {j} exited {again} where it exited "
                    f"{first_code}; nothing of that hold is saved")
    return None


# Exit code of a batch that refused a step it had begun (see cmd_batch);
# a failed step gives 1.
BATCH_REFUSED_EXIT = 3


def cmd_batch(args):
    """Run the steps of a file on one store; see the README, Batches.

    The contract: wherever the batch stops, the store and what each step
    printed are what the steps run so far leave when each runs alone. A
    step that exits non-zero keeps what the hold holds (alone, its own
    completed writes are saved too). A step during which a write context
    raised changed the held network in a way no save would have kept: the
    hold is dropped and its earlier steps are run again from the file,
    their output dropped; a second run that does not exit as the first
    did ends the batch and saves nothing of that hold. A held step that
    opens the store's own file (api.StoreFileRead) is refused: the hold
    is rebuilt without it and saved, and the batch stops, --keep-going or
    not, with exit BATCH_REFUSED_EXIT.
    """
    pg = getattr(args, "pg", None) or os.environ.get("REASONS_PG_CONNINFO")
    if pg:
        print("Error: batch runs on a SQLite store only (--pg or "
              "REASONS_PG_CONNINFO is set)", file=sys.stderr)
        sys.exit(1)
    db = args.db
    try:
        parsed = _validate_batch(_read_batch_steps(args.steps), db)
    except (OSError, ValueError) as e:
        print(f"Error: batch refused, no step was run: {e}", file=sys.stderr)
        sys.exit(1)

    failed: list[int] = []
    run = 0
    saves = 0
    rebuilt = 0
    rebuild_error = None
    refusal = None
    held_steps: list[tuple[int, object, int]] = []  # (step, args, exit) of the open hold
    try:
        for k, step_args in enumerate(parsed, 1):
            held = _runs_held(step_args)
            if not held and api.hold_open(db):
                saves += _end_batch_hold(db, save=True)
            if held and not api.hold_open(db):
                api.begin_hold(db)
                held_steps = []
            code, out, err = _run_batch_step(step_args)
            if held and api.hold_state(db)["refused"]:
                path = api.hold_state(db)["refused"]
                node = _node_reading(db, path)
                rebuilt += 1
                rebuild_error = _rebuild_hold(db, held_steps, k)
                refusal = {"refused_step": k, "node": node, "reason": (
                    f"step {k} ({step_args.command}) opens {path}, a file of the "
                    f"store itself" + (f" and the source of node {node}" if node else "")
                    + ", whose bytes depend on how many times the store was saved, "
                    "so a batch does not run it")}
                break
            run = k
            print(json.dumps({"step": k, "command": step_args.command,
                              "held": held, "exit": code,
                              "stdout": out, "stderr": err}), flush=True)
            if held and api.hold_state(db)["failed"]:
                rebuilt += 1
                rebuild_error = _rebuild_hold(db, held_steps, k)
                if rebuild_error:
                    break
            elif held:
                held_steps.append((k, step_args, code))
            if code != 0:
                failed.append(k)
                if not args.keep_going:
                    break
        if api.hold_open(db) and not rebuild_error:
            saves += _end_batch_hold(db, save=True)
    finally:
        if api.hold_open(db):
            _end_batch_hold(db, save=False)

    if refusal and not rebuild_error:
        state = "refused"
    elif run == len(parsed) and not rebuild_error:
        state = "done"
    else:
        state = "stopped"
    print(json.dumps({"batch": state, "steps": len(parsed), "run": run,
                      "failed": failed, "saves": saves, "holds_rebuilt": rebuilt}
                     | (refusal or {})), flush=True)
    if rebuild_error:
        print(f"Error: batch stopped at step {run + bool(refusal)}: {rebuild_error}",
              file=sys.stderr)
        sys.exit(1)
    if refusal:
        print(f"Error: batch refused {refusal['reason']}", file=sys.stderr)
        sys.exit(BATCH_REFUSED_EXIT)
    if failed:
        stopped = "" if args.keep_going else ", where the batch stopped"
        print(f"Error: batch step(s) failed: {', '.join(map(str, failed))}{stopped}",
              file=sys.stderr)
        sys.exit(1)


def cmd_namespaces(args):
    result = api.list_namespaces(**_backend_kwargs(args))
    if not result["namespaces"]:
        print("No namespaces found. Use --namespace/-n with 'add' or 'import-agent' to create one.")
        return
    for ns in result["namespaces"]:
        status = "ACTIVE" if ns["active"] else "INACTIVE"
        print(f"  {ns['namespace']:30s} {status:8s} {ns['in_beliefs']:3d} IN / {ns['total_beliefs']} total")
    print(f"\n{len(result['namespaces'])} namespace(s)")


def _build_parser():
    """The command line's parser: one subparser for each command."""
    parser = argparse.ArgumentParser(
        prog="reasons",
        description="Reasons — automatic belief retraction and dependency-directed backtracking",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {_pkg_version('ftl-reasons')}")
    parser.add_argument("--db", default=api.DEFAULT_DB, help="Path to database (default: reasons.db)")
    parser.add_argument("--pg", default=None, metavar="CONNINFO",
                        help="PostgreSQL connection string (or set REASONS_PG_CONNINFO)")
    parser.add_argument("--domain-id", default=None,
                        help="Domain ID for PostgreSQL (or set REASONS_DOMAIN_ID)")
    parser.add_argument("--project-id", default=None,
                        help="(deprecated alias for --domain-id)")
    sub = parser.add_subparsers(dest="command")

    # init
    p = sub.add_parser("init", help="Initialize a new RMS database")
    p.add_argument("--force", action="store_true", help="Overwrite existing database")
    p.add_argument("--project-name", default="", help="Name for this belief network (defaults to DB filename stem)")

    # add
    p = sub.add_parser("add", help="Add a node")
    p.add_argument("node_id", help="Node identifier")
    p.add_argument("text", help="Node text")
    p.add_argument("--sl", metavar="A,B", help="SL justification: comma-separated antecedent IDs")
    p.add_argument("--cp", metavar="A,B", help="CP justification: comma-separated antecedent IDs")
    p.add_argument("--unless", metavar="X,Y", help="Outlist: comma-separated node IDs that must be OUT")
    p.add_argument("--any", action="store_true", help="Expand SL into one justification per premise (OR instead of AND)")
    p.add_argument("--label", help="Justification label")
    p.add_argument("--source", help="Provenance (repo:path)")
    p.add_argument("--source-url", help="URL for the source document")
    p.add_argument("-n", "--namespace", help="Namespace prefix (auto-creates ns:active premise)")
    p.add_argument("--access-tags", metavar="TAG,TAG", help="Data source provenance tags (comma-separated)")
    p.add_argument("--example", default=None, help="Code example demonstrating the belief")
    p.add_argument("--source-type", choices=["code", "document", "self-description", "derived"],
                   help="Epistemic source type (code, document, self-description, derived)")
    p.add_argument("--accepted-pr", default=None,
                   help="URL of the PR that accepted this belief")

    # add-justification
    p = sub.add_parser("add-justification", help="Add a justification to an existing node")
    p.add_argument("node_id", help="Node to add justification to")
    p.add_argument("--sl", metavar="A,B", help="SL justification: comma-separated antecedent IDs")
    p.add_argument("--cp", metavar="A,B", help="CP justification: comma-separated antecedent IDs")
    p.add_argument("--unless", metavar="X,Y", help="Outlist: comma-separated node IDs that must be OUT")
    p.add_argument("--any", action="store_true", help="Expand SL into one justification per premise (OR instead of AND)")
    p.add_argument("--label", help="Justification label")
    p.add_argument("-n", "--namespace", help="Namespace prefix")

    # remove-justification
    p = sub.add_parser("remove-justification", help="Remove a justification by index")
    p.add_argument("node_id", help="Node to remove justification from")
    p.add_argument("index", type=int, help="0-based justification index (see 'show' output)")

    # retract
    p = sub.add_parser("retract", help="Retract a node (mark OUT + cascade)")
    p.add_argument("node_id", help="Node to retract")
    p.add_argument("--reason", help="Why this node is being retracted")

    # assert
    p = sub.add_parser("assert", help="Assert a node (end its retraction + cascade)")
    p.add_argument("node_id", help="Node to assert")

    # mark-duplicate
    p = sub.add_parser("mark-duplicate", help="Mark a node as duplicate of a canonical version")
    p.add_argument("source_id", help="Duplicate node to retract")
    p.add_argument("--of", dest="canonical_id", required=True, help="Canonical node ID")

    # mark-superseded
    p = sub.add_parser("mark-superseded", help="Retract a node as superseded with metadata (hard retract; see 'supersede' for outlist-based)")
    p.add_argument("old_id", help="Obsolete node to retract")
    p.add_argument("--by", dest="new_id", required=True, help="Replacement node ID")

    # defeat-justification
    p = sub.add_parser("defeat-justification", help="Defeat a justification by adding a defeater to its outlist")
    p.add_argument("node_id", help="Node whose justification to defeat")
    p.add_argument("justification_index", type=int, help="Justification index (0-based)")
    p.add_argument("reason", help="Why this justification is invalid")
    p.add_argument("--type", choices=["invalid-inference", "over-generalizes", "duplicate-of", "superseded-by"],
                   help="Type of defeater (default: invalid-inference)")
    p.add_argument("--reason-type", dest="reason_type",
                   choices=["unsupported-conjunct", "over-generalizes", "false-causal-claim",
                            "internal-contradiction", "circular-reasoning", "missing-bridge",
                            "scope-mismatch"],
                   help="Logical failure mode classification")
    p.add_argument("--defeater-id", help="Custom defeater belief ID")

    # defeat-with-scope
    p = sub.add_parser("defeat-with-scope", help="Defeat a justification with scope beliefs as antecedents")
    p.add_argument("node_id", help="Node whose justification to defeat")
    p.add_argument("justification_index", type=int, help="Justification index (0-based)")
    p.add_argument("--scope-file", required=True,
                   help="JSON file with scope_findings and missing_property")
    p.add_argument("--type", choices=["invalid-inference", "over-generalizes", "duplicate-of", "superseded-by"],
                   help="Type of defeater (default: invalid-inference)")
    p.add_argument("--reason-type", dest="reason_type",
                   choices=["unsupported-conjunct", "over-generalizes", "false-causal-claim",
                            "internal-contradiction", "circular-reasoning", "missing-bridge",
                            "scope-mismatch"],
                   help="Logical failure mode classification")
    p.add_argument("--defeater-id", help="Custom defeater belief ID")

    # migrate-defeaters
    p = sub.add_parser("migrate-defeaters", help="Convert string-based retract_reason to graph-native defeaters")
    p.add_argument("node_ids", nargs="*", help="Specific nodes to migrate (default: all candidates)")
    p.add_argument("--apply", action="store_true", help="Apply changes (default is dry-run)")

    # classify-defeaters
    p = sub.add_parser("classify-defeaters", help="Classify unclassified defeaters by logical failure mode via LLM")
    p.add_argument("--model", "-m", required=True, help="LLM model for classification")
    p.add_argument("--apply", action="store_true", help="Apply changes (default is dry-run)")
    p.add_argument("--type", help="Only classify defeaters with this defeater_type")
    p.add_argument("--timeout", type=int, default=300, help="LLM timeout in seconds (default: 300)")

    # what-if
    p = sub.add_parser("what-if", help="Simulate retracting, asserting, or superseding a node (read-only)")
    p.add_argument("action", choices=["retract", "assert", "supersede"], help="Action to simulate")
    p.add_argument("node_id", help="Node to simulate")
    p.add_argument("--text", help="Replacement text (required for supersede)")
    p.add_argument("--new-id", help="Custom ID for the new node (supersede only)")

    # status
    p = sub.add_parser("status", help="Show network summary (use --all for full listing)")
    p.add_argument("--all", action="store_true", help="Show all nodes (default: summary only)")
    p.add_argument("-n", "--namespace", help="Filter to a namespace")
    p.add_argument("--status", choices=["IN", "OUT"], default=None, help="Filter by truth value")
    p.add_argument("--premises", action="store_true", help="Show only premises")
    p.add_argument("--limit", type=int, default=None, help="Max nodes to show")
    p.add_argument("--offset", type=int, default=0, help="Number of nodes to skip")
    p.add_argument("--format", choices=["full", "names-only"], default="full",
                   help="Output format (default: full)")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only show nodes whose access_tags are a subset of these tags")

    # stats
    p = sub.add_parser("stats", help="Show network statistics (fast, no full load)")
    p.add_argument("--json", action="store_true", help="Output as JSON")

    # show
    p = sub.add_parser("show", help="Show node details")
    p.add_argument("node_id", help="Node to show")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only show if access_tags are a subset of these tags")

    # tag / untag / tags
    p = sub.add_parser("tag", help="Add tags to a node")
    p.add_argument("node_id", help="Node to tag")
    p.add_argument("tags", nargs="+", help="Tags to add (e.g. topic:networking access:internal)")

    p = sub.add_parser("untag", help="Remove tags from a node")
    p.add_argument("node_id", help="Node to untag")
    p.add_argument("tags", nargs="+", help="Tags to remove")

    p = sub.add_parser("tags", help="List tags for a node")
    p.add_argument("node_id", help="Node to show tags for")

    # add-source
    p = sub.add_parser("add-source", help="Add a source to a node")
    p.add_argument("node_id", help="Node to add source to")
    p.add_argument("source_ref", help="Source reference (e.g. repo:path/file.md)")
    p.add_argument("--type", default="", help="Source type (code, document, git-commit, etc.)")
    p.add_argument("--url", default="", help="Source URL")
    p.add_argument("--label", default="", help="Source label")

    # explain
    p = sub.add_parser("explain", help="Explain why a node is IN or OUT")
    p.add_argument("--format", choices=["full", "names-only"], default="full",
                   help="Output format (default: full)")
    p.add_argument("node_id", help="Node to explain")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only show if access_tags are a subset of these tags")

    # convert-to-premise
    p = sub.add_parser("convert-to-premise", help="Strip justifications, make a node a premise")
    p.add_argument("node_id", help="Node to convert")

    # summarize
    p = sub.add_parser("summarize", help="Create a summary node over a group of nodes")
    p.add_argument("summary_id", help="Summary node ID")
    p.add_argument("text", help="High-level summary text")
    p.add_argument("--over", required=True, metavar="A,B,C", help="Comma-separated node IDs to summarize")
    p.add_argument("--source", help="Provenance (repo:path)")

    # supersede
    p = sub.add_parser("supersede", help="Reversible supersession via outlist (old comes back if new is retracted)")
    p.add_argument("old_id", help="Belief being superseded")
    p.add_argument("new_id", nargs="?", default=None, help="Belief that supersedes it (omit when using --text)")
    p.add_argument("--text", default=None, help="Create a successor node with this text and supersede")
    p.add_argument("--id", default=None, help="Custom ID for the successor node (used with --text)")
    p.add_argument("--transitive", action="store_true",
                   help="Also defeat all ancestors in the supersession chain (version chain semantics)")

    # set-metadata
    p = sub.add_parser("set-metadata", help="Set a metadata key on a belief")
    p.add_argument("node_id", help="Belief to update")
    p.add_argument("key", help="Metadata key")
    p.add_argument("value", help="Metadata value")

    # get-metadata
    p = sub.add_parser("get-metadata", help="Show metadata for a belief")
    p.add_argument("node_id", help="Belief to inspect")
    p.add_argument("key", nargs="?", default=None, help="Specific key to show (default: all)")

    # challenge
    p = sub.add_parser("challenge", help="Challenge a node — target goes OUT")
    p.add_argument("target_id", help="Node to challenge")
    p.add_argument("reason", help="Why the node is being challenged")
    p.add_argument("--id", help="Custom challenge node ID (default: challenge-TARGET)")

    # defend
    p = sub.add_parser("defend", help="Defend a node against a challenge")
    p.add_argument("target_id", help="Node being defended")
    p.add_argument("challenge_id", help="Challenge to defend against")
    p.add_argument("reason", help="Defense argument")
    p.add_argument("--id", help="Custom defense node ID")

    # nogood
    p = sub.add_parser("nogood", help="Record a contradiction")
    p.add_argument("node_ids", nargs="+", help="Node IDs that cannot all be IN")

    # trace
    p = sub.add_parser("trace-access-tags", help="Trace all access tags in a node's dependency chain")
    p.add_argument("node_id", help="Node to trace")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only allow if access_tags are a subset of these tags")

    p = sub.add_parser("trace", help="Trace backward to find premises a node rests on")
    p.add_argument("node_id", help="Node to trace")
    p.add_argument("--format", choices=["full", "names-only"], default="full",
                   help="Output format (default: full)")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only show premises whose access_tags are a subset of these tags")

    # propagate
    sub.add_parser("propagate", help="Recompute all truth values")

    # log
    p = sub.add_parser("log", help="Show propagation history")
    p.add_argument("--last", type=int, help="Show only last N entries")

    # add-repo
    p = sub.add_parser("add-repo", help="Register a repo name and path")
    p.add_argument("name", help="Repo name (used in source paths)")
    p.add_argument("path", help="Filesystem path to the repo")

    # repos
    sub.add_parser("repos", help="List registered repos")

    # derive
    p = sub.add_parser("derive", help="Derive deeper reasoning chains from existing beliefs")
    p.add_argument("-o", "--output", default="proposed-derivations.md",
                   help="Output file for proposals (default: proposed-derivations.md)")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude). Prefixes: ollama:<model>, api:<model>, vertex:<model>")
    p.add_argument("--auto", action="store_true",
                   help="Automatically add proposals (no review step)")
    p.add_argument("--dry-run", action="store_true",
                   help="Show prompt without invoking the model")
    p.add_argument("--domain", default=None,
                   help="Domain description for context (auto-detected from agents)")
    p.add_argument("--topic", default=None,
                   help="Keyword filter — only include beliefs matching these keywords")
    p.add_argument("--budget", type=int, default=300,
                   help="Maximum number of beliefs in prompt (default: 300)")
    p.add_argument("--sample", action="store_true",
                   help="Randomly sample beliefs instead of alphabetical truncation")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed for reproducible sampling")
    p.add_argument("--timeout", type=int, default=600,
                   help="Model timeout in seconds (default: 600)")
    p.add_argument("--premises", action="store_true",
                   help="Only include premises (no justifications)")
    p.add_argument("--has-dependents", action="store_true",
                   help="Only include nodes that others depend on")
    p.add_argument("--min-depth", type=int, default=None,
                   help="Only include beliefs at this depth or deeper (0=premises)")
    p.add_argument("--max-depth", type=int, default=None,
                   help="Only include beliefs at this depth or shallower")
    p.add_argument("--exhaust", action="store_true",
                   help="Repeat derive until no new proposals (implies --auto)")
    p.add_argument("--max-rounds", type=int, default=10,
                   help="Maximum rounds for --exhaust (default: 10)")
    p.add_argument("--report-dir", default="reviews/",
                   help="Directory for JSON reports (default: reviews/)")
    p.add_argument("--no-report", action="store_true",
                   help="Suppress JSON report generation")
    p.add_argument("--cluster", action="store_true",
                   help="Use semantic clustering to sample across domains")
    p.add_argument("--intra-cluster", action="store_true",
                   help="Focus on one cluster per round (rotate in --exhaust mode)")
    p.add_argument("--embedding-model", default=None,
                   help="Sentence-transformers model for --cluster/--intra-cluster "
                        "(default: all-MiniLM-L6-v2)")
    p.add_argument("--n-clusters", type=int, default=None,
                   help="Override automatic cluster count for --cluster/--intra-cluster")
    p.add_argument("--prompt-file", default=None,
                   help="Custom prompt template file (overrides built-in DERIVE_PROMPT)")

    # accept
    p = sub.add_parser("accept", help="Accept proposals from a derive proposals file")
    p.add_argument("file", nargs="?", default="proposed-derivations.md",
                   help="Proposals file (default: proposed-derivations.md)")

    # propose-retract
    p = sub.add_parser("propose-retract", help="Propose retracting a hive belief (no truth change)")
    p.add_argument("target_id", help="Node to propose retracting")
    p.add_argument("--reason", help="Why this node should be retracted")
    p.add_argument("--basis", default="prior-knowledge",
                   choices=["source-divergence", "detected-contradiction", "prior-knowledge"],
                   help="Basis for retraction (default: prior-knowledge)")
    p.add_argument("--failure-mode", help="Failure mode category")
    p.add_argument("--evidence", help="Supporting evidence")
    p.add_argument("--proposer", help="Who is proposing (e.g. worker-bee)")
    p.add_argument("--tags", help="Comma-separated tags for access control")

    # propose-supersede
    p = sub.add_parser("propose-supersede", help="Propose superseding a hive belief (no truth change)")
    p.add_argument("old_id", help="Node to propose superseding")
    p.add_argument("--text", required=True, help="Replacement text for the new node")
    p.add_argument("--new-id", help="Custom ID for the new node (auto-generated if omitted)")
    p.add_argument("--reason", help="Why this node should be superseded")
    p.add_argument("--basis", default="prior-knowledge",
                   choices=["source-divergence", "detected-contradiction", "prior-knowledge"],
                   help="Basis for supersession (default: prior-knowledge)")
    p.add_argument("--failure-mode", help="Failure mode category")
    p.add_argument("--evidence", help="Supporting evidence")
    p.add_argument("--proposer", help="Who is proposing")
    p.add_argument("--tags", help="Comma-separated tags for access control")

    # propose-add
    p = sub.add_parser("propose-add", help="Propose adding a new belief to the hive (no truth change)")
    p.add_argument("node_id", help="ID for the proposed node")
    p.add_argument("--text", required=True, help="Belief text")
    p.add_argument("--sl", help="Comma-separated antecedent IDs for SL justification")
    p.add_argument("--unless", help="Comma-separated outlist IDs")
    p.add_argument("--label", help="Justification label")
    p.add_argument("--source", help="Provenance (repo:path)")
    p.add_argument("--source-url", help="Source URL")
    p.add_argument("--reason", help="Why this belief should be added")
    p.add_argument("--basis", default="prior-knowledge",
                   choices=["source-divergence", "detected-contradiction", "prior-knowledge"],
                   help="Basis (default: prior-knowledge)")
    p.add_argument("--evidence", help="Supporting evidence")
    p.add_argument("--proposer", help="Who is proposing")
    p.add_argument("--tags", help="Comma-separated tags for access control")

    # propose-nogood
    p = sub.add_parser("propose-nogood", help="Propose a contradiction (nogood) between beliefs")
    p.add_argument("node_ids", nargs="+", help="Node IDs that form the contradiction (at least 2)")
    p.add_argument("--reason", help="Why these nodes are contradictory")
    p.add_argument("--basis", default="prior-knowledge",
                   choices=["source-divergence", "detected-contradiction", "prior-knowledge"],
                   help="Basis (default: prior-knowledge)")
    p.add_argument("--evidence", help="Supporting evidence")
    p.add_argument("--proposer", help="Who is proposing")
    p.add_argument("--tags", help="Comma-separated tags for access control")

    # proposals (list)
    p = sub.add_parser("proposals", help="List hive proposals")
    p.add_argument("--status", default="pending",
                   choices=["pending", "accepted", "rejected", "withdrawn", "stale"],
                   help="Filter by status (default: pending)")
    p.add_argument("--target", help="Filter by target node ID")
    p.add_argument("--proposer", help="Filter by proposer")
    p.add_argument("--tag", help="Filter by tag")

    # proposal (show)
    p = sub.add_parser("proposal", help="Show details of a hive proposal")
    p.add_argument("proposal_id", help="Proposal ID to show")

    # accept-proposal
    p = sub.add_parser("accept-proposal", help="Accept a pending hive proposal (applies the change)")
    p.add_argument("proposal_id", help="Proposal ID to accept")
    p.add_argument("--voter", help="Who is accepting")

    # reject-proposal
    p = sub.add_parser("reject-proposal", help="Reject a pending hive proposal (no truth change)")
    p.add_argument("proposal_id", help="Proposal ID to reject")
    p.add_argument("--voter", help="Who is rejecting")
    p.add_argument("--reason", help="Why the proposal is rejected")

    # withdraw-proposal
    p = sub.add_parser("withdraw-proposal", help="Withdraw a pending hive proposal (no truth change)")
    p.add_argument("proposal_id", help="Proposal ID to withdraw")
    p.add_argument("--proposer", help="Who is withdrawing")

    # import-agent
    p = sub.add_parser("import-agent", help="Import another agent's beliefs with namespacing",
                       description="Import another agent's beliefs with namespacing. "
                                   "From a JSON export: A model_calls level in the file raises the store's to the stricter of the two, before any node is written; exit 4 if another connection keeps it from the main database file.")
    p.add_argument("agent_name", help="Agent name (used as namespace prefix)")
    p.add_argument("beliefs_file", help="Path to the agent's beliefs.md or network.json")
    p.add_argument("--nogoods", dest="nogoods_file", help="Path to nogoods.md (auto-detected if next to beliefs.md)")
    p.add_argument("--only-in", action="store_true", help="Only import beliefs with status IN")

    # sync-agent
    p = sub.add_parser("sync-agent", help="Sync another agent's beliefs (remote wins)",
                       description="Sync another agent's beliefs (remote wins). "
                                   "From a JSON export: A model_calls level in the file raises the store's to the stricter of the two, before any node is written; exit 4 if another connection keeps it from the main database file.")
    p.add_argument("agent_name", help="Agent name (must match previous import)")
    p.add_argument("beliefs_file", help="Path to the agent's beliefs.md or network.json")
    p.add_argument("--nogoods", dest="nogoods_file", help="Path to nogoods.md (auto-detected if next to beliefs.md)")
    p.add_argument("--only-in", action="store_true", help="Only sync beliefs with status IN")

    # import-beliefs
    p = sub.add_parser("import-beliefs", help="Import a beliefs.md registry")
    p.add_argument("beliefs_file", help="Path to beliefs.md")
    p.add_argument("--nogoods", dest="nogoods_file", help="Path to nogoods.md (auto-detected if next to beliefs.md)")

    # import-json
    p = sub.add_parser("import-json", help="Import network from JSON (produced by export)",
                       description="Import network from JSON (produced by export). "
                                   "A model_calls level in the file raises the store's to the stricter of the two, before any node is written; exit 4 if another connection keeps it from the main database file.")
    p.add_argument("json_file", help="Path to JSON file")

    # import-hf
    p = sub.add_parser("import-hf", help="Import network from HuggingFace repo")
    p.add_argument("repo_id", help="HuggingFace repo (bare name, user/repo, or URL)")
    p.add_argument("--init", action="store_true",
                   help="Initialize reasons.db if it doesn't exist")
    p.add_argument("--token", help="HuggingFace token (default: from HF_TOKEN or ~/.cache/huggingface/token)")

    # pull (alias for import-hf with default org)
    p = sub.add_parser("pull", help="Pull EEM from HuggingFace (default org: EEM-Hub)")
    p.add_argument("repo_id", help="EEM name (bare name defaults to EEM-Hub/name)")
    p.add_argument("--init", action="store_true",
                   help="Initialize reasons.db if it doesn't exist")
    p.add_argument("--token", help="HuggingFace token (default: from HF_TOKEN or ~/.cache/huggingface/token)")

    # publish
    p = sub.add_parser("publish", help="Publish EEM to HuggingFace (default org: EEM-Hub)")
    p.add_argument("repo_id", help="EEM name (bare name defaults to EEM-Hub/name)")
    p.add_argument("--token", help="HuggingFace token (default: from HF_TOKEN or ~/.cache/huggingface/token)")
    p.add_argument("--private", action="store_true", help="Create a private repo")
    p.add_argument("--domain", nargs="*", help="Domain tags (e.g. kubernetes devops)")
    p.add_argument("--license", default="mit", help="License identifier (default: mit)")
    p.add_argument("--base-network", help="Parent EEM this was derived from")
    p.add_argument("--source-repos", nargs="*", help="Source repository identifiers")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only publish nodes whose access_tags are a subset of these tags")

    # import-api
    p = sub.add_parser("import-api", help="Import beliefs from agentic-mind-service")
    p.add_argument("--url", help="Service URL (default: MIND_SERVICE_URL env)")
    p.add_argument("--agent-id", help="Agent UUID (default: MIND_AGENT_ID env)")
    p.add_argument("--api-key", help="API key (default: MIND_API_KEY env)")
    p.add_argument("--init", action="store_true",
                   help="Initialize reasons.db if it doesn't exist")

    # export-api
    p = sub.add_parser("export-api", help="Export beliefs to agentic-mind-service")
    p.add_argument("--url", help="Service URL (default: MIND_SERVICE_URL env)")
    p.add_argument("--agent-id", help="Agent UUID (default: MIND_AGENT_ID env)")
    p.add_argument("--api-key", help="API key (default: MIND_API_KEY env)")

    # export
    p = sub.add_parser("export", help="Export network as JSON")
    p.add_argument("-o", "--output", default="network.json", nargs="?", const="network.json",
                   help="Output file (default: network.json). Use --output=- for stdout")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only export nodes whose access_tags are a subset of these tags")

    # export-markdown
    p = sub.add_parser("export-markdown", help="Export network as beliefs.md-compatible markdown")
    p.add_argument("-o", "--output", default="beliefs.md", nargs="?", const="beliefs.md",
                   help="Output file (default: beliefs.md). Use --output=- for stdout")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only export nodes whose access_tags are a subset of these tags")

    # export-card
    p = sub.add_parser("export-card", help="Export network as HuggingFace EEM card (README.md)")
    p.add_argument("-o", "--output", default="README.md", nargs="?", const="README.md",
                   help="Output file (default: README.md). Use --output=- for stdout")
    p.add_argument("--domain", nargs="*", help="Domain tags (e.g. kubernetes devops)")
    p.add_argument("--license", default="mit", help="License identifier (default: mit)")
    p.add_argument("--base-network", help="Parent EEM this was derived from")
    p.add_argument("--source-repos", nargs="*", help="Source repository identifiers")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only export nodes whose access_tags are a subset of these tags")

    # hash-sources
    p = sub.add_parser("hash-sources", help="Backfill source hashes for nodes without them")
    p.add_argument("--force", action="store_true", help="Re-hash all nodes, even those with existing hashes")

    # check-stale
    p = sub.add_parser(
        "check-stale", help="Check IN nodes for source file staleness",
        description="Check IN nodes for source file staleness. A node pinned "
                    "to lines (pin-lines) is stale only when the text of those "
                    "lines changed; text that stands at other lines now is "
                    "reported as MOVED and does not count as stale. A pin made "
                    "before lines hashes existed is checked against the whole "
                    "file until it has one; --git reads its pinned text from "
                    "the pinned commit and, where that text still stands at the "
                    "pinned lines, reads the node fresh and stores the hash, so "
                    "both ways then agree. Binary or non-UTF-8 files are checked "
                    "whole.")
    p.add_argument("--upgrade-hashes", action="store_true",
                   help="Upgrade truncated hashes to full length in place, and store "
                        "a lines hash for nodes pinned to lines whose file is unchanged")
    p.add_argument("--git", action="store_true",
                   help="Use git commit SHA for faster staleness detection")

    # check-sources
    p = sub.add_parser(
        "check-sources",
        help="Judge what nodes rest on in their source files; --retract breaks the broken",
        description="Judge the ground of IN nodes. A node breaks when the text of its "
                    "pinned lines is not at its lines and has not moved, or when its source "
                    "file is gone from a trusted root: not there, and removed by a commit "
                    "since the pinned commit (a file merely absent is UNRESOLVED). "
                    "MOVED: git's line mapping from the "
                    "pinned commit to the working tree leaves the pinned lines unchanged at "
                    "other numbers; --retract re-pins them at HEAD when the file is as "
                    "committed. DRIFTED: the pinned commit cannot be read and the text "
                    "stands once elsewhere; reported with a proposed pin, never broken or "
                    "re-pinned (review-source --accept takes it). A root (the store's "
                    "directory or a registered repository) is trusted when it holds at "
                    "least one of the sources cited under it; under any other root a "
                    "source is UNRESOLVED and never broken. A node without pinned lines "
                    "is reported when its whole file changed, never broken. Report only "
                    "unless --retract. Exit codes: "
                    "0 all judged and nothing broken; 3 a ground is broken (retracted "
                    "with --retract); 4 nothing broken, something not judged (a source "
                    "unresolved, or a pin drifted); "
                    "1 an error; 2 a usage error.")
    p.add_argument("--retract", action="store_true",
                   help="Retract each node whose ground is broken, recording the evidence; "
                        "dependents follow by the cascade")
    p.add_argument("--node", metavar="ID", help="Judge only this node")
    p.add_argument("--repo", metavar="NAME",
                   help="Judge only nodes whose source is in this registered repository")
    p.add_argument("--format", choices=["text", "json"], default="text",
                   help="Output format (default: text)")

    # review-source
    p = sub.add_parser(
        "review-source",
        help="Show a node's pinned text, old and new; --accept re-pins and restores",
        description="Show what a node rests on: the evidence of its break, the old text "
                    "of its pinned lines (from git at the pinned commit) and the text "
                    "there now, and the pin --accept would take. Changes nothing unless "
                    "--accept (re-pin at the file's current commit, and restore the node "
                    "if check-sources --retract retracted it and nothing retracted it "
                    "since) or --keep-out (the node no longer holds). The new pin is "
                    "printed as a pin-lines command, to keep with the data a store is "
                    "built from.")
    p.add_argument("node_id", nargs="?", help="Node to review")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--accept", action="store_true",
                       help="Re-pin to the text shown and restore the node if this check "
                            "retracted it. The quotations record becomes the quotations "
                            "found now: a gone one is dropped, as the text holds without it")
    group.add_argument("--keep-out", action="store_true",
                       help="Re-read, and the node no longer holds: retract it with that "
                            "reason; it no longer awaits review")
    p.add_argument("--lines", nargs=2, type=int, metavar=("START", "END"),
                   help="Pin these lines instead of the pinned numbers")
    p.add_argument("--by", metavar="NAME", help="Who reviewed (default: the login name)")
    p.add_argument("--note", help="A note kept with the review")
    p.add_argument("--pending", action="store_true",
                   help="List the nodes check-sources retracted that await review")

    # check-quotes
    p = sub.add_parser("check-quotes",
                       help="Check that quotations in belief text stand in their source files (no LLM)")
    p.add_argument("--node", metavar="ID", help="Check only this node (whatever its truth value)")
    p.add_argument("--all", action="store_true", help="Include OUT nodes (default: IN only)")
    p.add_argument("--min-length", type=int, default=12,
                   help="Shortest quotation or ellipsis piece checked, after collapsing whitespace (default: 12)")
    p.add_argument("--format", choices=["text", "json"], default="text",
                   help="Output format (default: text)")
    p.add_argument("--strict", action="store_true",
                   help="Also exit 1 when a quotation's source cannot be resolved to a file")
    p.add_argument("--visible-to", metavar="TAG,TAG",
                   help="Only check nodes whose access_tags are a subset of these tags")

    # record-quotes
    p = sub.add_parser(
        "record-quotes",
        help="Record which quotations of a node stand in its sources",
        description="Record the quotations of a node's text found in its sources now, "
                    "or, with --quote / --none, the record as given from data. A --quote "
                    "not found now is refused unless --was-seen says it was found at an "
                    "earlier read. "
                    "check-sources breaks a node only on a recorded quotation that is "
                    "gone. Prints the record as a command to keep with the data.")
    p.add_argument("node_id", help="Node whose quotations to record")
    p.add_argument("--quote", action="append", metavar="TEXT",
                   help="A quotation recorded as found (repeatable): the record from data")
    p.add_argument("--none", action="store_true",
                   help="Record that no quotation was found (from data)")
    p.add_argument("--was-seen", action="store_true",
                   help="A --quote not found now was found at an earlier read (as in data "
                        "kept from an earlier build); checked against the file at the "
                        "node's pinned commit where git has it")

    # check-integrity
    p = sub.add_parser("check-integrity", help="Verify Merkle hashes for text mutation detection")

    # backfill-hashes
    p = sub.add_parser("backfill-hashes", help="Compute Merkle hashes for nodes/justifications missing them")

    # check-links / review-link / stamp-links
    p = sub.add_parser("check-links",
                       help="List justifications whose antecedent or outlist text changed since "
                            "written, and links with no fingerprint (exit 1 if any is suspect, "
                            "3 if none is but some link is unstamped)")
    p = sub.add_parser("review-link", help="Clear suspect links of a node after re-reading its premises")
    p.add_argument("node_id", help="Node whose justification links were reviewed")
    p.add_argument("--index", type=int, default=None,
                   help="Review only this justification (default: all)")
    p = sub.add_parser("stamp-links",
                       help="Take missing link fingerprints from current text (never overwrites)")
    p.add_argument("--from", dest="from_export", default=None, metavar="OLD_EXPORT",
                   help="Carry fingerprints from an earlier export of a store rebuilt from scratch")

    # pin-sources
    p = sub.add_parser("pin-sources", help="Pin source links to git commit SHA")
    p.add_argument("--force", action="store_true",
                   help="Re-pin even nodes that already have a pinned_sha")
    p.add_argument("--pin-urls", action="store_true",
                   help="Rewrite source_url from branch URLs to SHA-pinned URLs")

    # pin-update
    p = sub.add_parser("pin-update", help="Bump pinned_sha to current HEAD for beliefs")
    p.add_argument("node_ids", nargs="+", help="Belief IDs to update")

    # pin-lines
    p = sub.add_parser("pin-lines", help="Pin a belief to specific source file lines")
    p.add_argument("node_id", help="Belief ID to pin")
    p.add_argument("start", type=int, help="Start line number (1-based)")
    p.add_argument("end", type=int, help="End line number (inclusive)")
    p.add_argument("--lines-hash", metavar="HASH",
                   help="Store this hash of the lines' text as given, without reading "
                        "the file (a pin carried in data from an earlier read)")
    p.add_argument("--sha", metavar="SHA",
                   help="With --lines-hash: the commit the lines were read at")

    # compact
    p = sub.add_parser("compact", help="Token-budgeted belief state summary")
    p.add_argument("--budget", type=int, default=500, help="Token budget (default: 500)")
    p.add_argument("--no-truncate", action="store_true", help="Show full node text")
    p.add_argument("--format", choices=["default", "names-only"], default="default",
                   help="Output format (default: standard compact)")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only include nodes whose access_tags are a subset of these tags")
    p.add_argument("--show-out", action="store_true", help="Include OUT (retracted) beliefs in summary")

    # search
    p = sub.add_parser("search", help="Search nodes using full-text search with neighbor expansion")
    p.add_argument("query",
                   help="Search terms (FTS5): nodes holding all terms, best rank first; where "
                        "no node holds them all, nodes holding some of them, by rank, and "
                        "stderr says so. Use pipes for OR: term1|term2")
    p.add_argument("--format", choices=["markdown", "json", "minimal", "names-only"], default="markdown",
                   help="Output format (default: markdown)")
    p.add_argument("--sort", choices=["relevance", "newest", "oldest"], default="relevance",
                   help="Result ordering (default: relevance)")
    p.add_argument("-n", "--namespace", help="Filter results to a namespace")
    p.add_argument("--limit", type=int, default=None, help="Maximum number of matched results")
    p.add_argument("--offset", type=int, default=0, help="Number of matched results to skip")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only show nodes whose access_tags are a subset of these tags")
    p.add_argument("--show-out", action="store_true",
                   help="Include OUT (retracted) beliefs in results (without it, "
                        "stderr says how many matching beliefs are OUT)")
    p.add_argument("--regex", action="store_true", help="Treat query as a regex pattern (experimental, may be slow)")
    p.add_argument("--topic", action="append", metavar="TOPIC", help="Filter by topic tag (can repeat)")
    p.add_argument("--workflow-status", action="append", metavar="STATUS", help="Filter by workflow status tag (can repeat)")
    p.add_argument("--origin", action="append", metavar="ORIGIN", help="Filter by origin/provenance tag (can repeat)")
    p.add_argument("--priority", action="append", metavar="PRIORITY", help="Filter by priority tag (can repeat)")
    p.add_argument("--stream", action="append", metavar="STREAM", help="Filter by workstream tag (can repeat)")
    p.add_argument("--tag", action="append", metavar="PREFIX:VALUE", help="Filter by exact prefixed tag (can repeat)")

    # embed
    p = sub.add_parser("embed", help="Compute embedding vectors for nodes (OpenAI-compatible endpoint)")
    p.add_argument("--url", default=None,
                   help="Endpoint base URL; POSTs to {url}/v1/embeddings (or set REASONS_EMBED_URL)")
    p.add_argument("--model", default=None, help="Embedding model name (or set REASONS_EMBED_MODEL)")
    p.add_argument("--batch-size", type=int, default=1,
                   help="Texts per request (default: 1; above 1 runs a fidelity check first, since "
                        "some servers alter the items of multi-input requests)")
    p.add_argument("--force", action="store_true", help="Re-embed all nodes, even those with current vectors")
    p.add_argument("--timeout", type=float, default=60.0, help="Seconds to wait per request (default: 60)")
    p.add_argument("--no-fidelity-check", action="store_true",
                   help="With --batch-size above 1, skip the check that batched vectors equal single-text ones")
    p.add_argument("--fidelity-threshold", type=float, default=0.999,
                   help="Lowest cosine admitted by the fidelity check (default: 0.999)")
    p.add_argument("--check", action="store_true",
                   help="Only run the fidelity check against the endpoint, print the cosines, store nothing")
    p.add_argument("--status", choices=["IN", "OUT", "all"], default="all",
                   help="Which nodes to embed; their texts are sent to the endpoint (default: all)")
    p.add_argument("--visible-to", metavar="TAG,TAG",
                   help="Only embed nodes whose access_tags are a subset of these tags")

    # similar
    p = sub.add_parser("similar", help="List nodes nearest in meaning to a query (embedding cosine)")
    p.add_argument("query", help="Text to search for")
    p.add_argument("--top", type=int, default=10, help="Number of results (default: 10)")
    p.add_argument("--format", choices=["markdown", "json", "names-only"], default="markdown",
                   help="Output format (default: markdown)")
    p.add_argument("--show-out", action="store_true", help="Include OUT (retracted) beliefs in results")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only show nodes whose access_tags are a subset of these tags")
    p.add_argument("--url", default=None,
                   help="Endpoint base URL; POSTs to {url}/v1/embeddings (or set REASONS_EMBED_URL)")
    p.add_argument("--model", default=None, help="Embedding model name (or set REASONS_EMBED_MODEL)")
    p.add_argument("--query-prefix", default=None,
                   help="Text put before the query, for models trained with an instruction "
                        "(or set REASONS_EMBED_QUERY_PREFIX)")
    p.add_argument("--embed-missing", action="store_true",
                   help="Embed nodes with missing or stale vectors before ranking")
    p.add_argument("--batch-size", type=int, default=1,
                   help="Texts per request with --embed-missing (default: 1; above 1 runs the fidelity check)")
    p.add_argument("--timeout", type=float, default=60.0, help="Seconds to wait per request (default: 60)")

    # lookup
    p = sub.add_parser("lookup", help="Simple keyword search over beliefs (no neighbor expansion)")
    p.add_argument("query", help="Search terms (all must match, case-insensitive)")
    p.add_argument("--format", choices=["full", "names-only"], default="full",
                   help="Output format (default: full)")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only show nodes whose access_tags are a subset of these tags")
    p.add_argument("--show-out", action="store_true",
                   help="Include OUT (retracted) beliefs in results (without it, "
                        "stderr says how many matching beliefs are OUT)")

    # ask
    p = sub.add_parser("ask", help="Ask a question about beliefs (FTS5 search + LLM synthesis)")
    p.add_argument("question", help="Natural language question")
    p.add_argument("--no-synth", action="store_true",
                   help="Show belief matches only, no LLM synthesis")
    p.add_argument("--format", choices=["compact", "markdown", "json", "minimal"],
                   default=None,
                   help="Output format for --no-synth (default: compact)")
    p.add_argument("--timeout", type=int, default=600,
                   help="LLM timeout in seconds (default: 600)")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude). Prefixes: ollama:<model>, api:<model>, vertex:<model>")
    p.add_argument("--simple", action="store_true",
                   help="Single-pass synthesis with pre-retrieved beliefs (better for smaller models)")
    p.add_argument("--full-sources", default=None, metavar="FTS_DB",
                   help="Also search source document chunks from FTS5 index (e.g. rag_fts.db)")
    p.add_argument("--natural", action="store_true",
                   help="Strip belief IDs, status, and justification metadata from context")
    p.add_argument("--dual", action="store_true",
                   help="Run TMS and FTS RAG separately, then merge (requires --full-sources)")
    p.add_argument("--mcp", action="append", default=None,
                   help="MCP server command as data source (repeatable, e.g. --mcp snowflake-mcp)")

    # search-sources
    p = sub.add_parser("search-sources", help="Search source document chunks from an FTS5 index (no LLM)")
    p.add_argument("query", help="Search query")
    p.add_argument("--db", required=True, metavar="FTS_DB",
                   help="Path to FTS5 chunks database (e.g. rag_fts.db)")
    p.add_argument("--top-k", type=int, default=10,
                   help="Number of results to return (default: 10)")
    p.add_argument("--format", choices=["text", "json"], default="text",
                   help="Output format (default: text)")

    # deduplicate
    p = sub.add_parser("deduplicate", help="Find and optionally retract duplicate IN beliefs")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Similarity threshold (Jaccard for ID mode, cosine for --semantic; default: 0.5)")
    p.add_argument("--semantic", action="store_true",
                   help="Use embedding similarity instead of ID token similarity")
    p.add_argument("--embedding-model", default=None,
                   help="Sentence-transformers model (default: all-MiniLM-L6-v2)")
    p.add_argument("--auto", action="store_true",
                   help="Automatically retract duplicates (keeps one per cluster)")
    p.add_argument("-o", "--output", default="proposed-dedup.md",
                   help="Output file for dedup plan (default: proposed-dedup.md)")
    p.add_argument("--accept", metavar="FILE",
                   help="Apply a reviewed dedup plan file")

    # cluster-list
    p = sub.add_parser("cluster-list", help="List semantic similarity clusters")
    p.add_argument("--status", choices=["IN", "OUT"], default="IN",
                   help="Filter by truth value (default: IN)")
    p.add_argument("--n-clusters", type=int, default=None,
                   help="Override automatic cluster count")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed for reproducible clustering")
    p.add_argument("--embedding-model", default=None,
                   help="Sentence-transformers model (default: all-MiniLM-L6-v2)")
    p.add_argument("--visible-to", metavar="TAG,TAG",
                   help="Only show nodes whose access_tags are a subset of these tags")
    p.add_argument("--format", choices=["text", "json", "markdown"], default="text",
                   help="Output format (default: text)")

    # namespaces
    p = sub.add_parser("list-gated", help="List OUT nodes blocked by IN outlist nodes")
    p.add_argument("--format", choices=["full", "names-only"], default="full",
                   help="Output format (default: full)")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only show nodes whose access_tags are a subset of these tags")

    # merge
    p = sub.add_parser("merge", help="Merge a remote network.json into local reasons.db",
                       description="Merge a remote network.json into local reasons.db. "
                                   "A model_calls level in the file raises the store's to the stricter of the two, before any node is written; exit 4 if another connection keeps it from the main database file.")
    p.add_argument("theirs_file", nargs="?", default="network.json",
                   help="Path to remote network.json to merge in (default: network.json)")
    p.add_argument("--strategy", choices=["ours", "theirs", "newest", "interactive"],
                   default="interactive", help="Conflict resolution strategy (default: interactive)")
    p.add_argument("--dry-run", action="store_true", help="Show what would change without applying")

    # sync-status
    p = sub.add_parser("sync-status", help="Compare reasons.db against network.json")
    p.add_argument(
        "network_file",
        nargs="?",
        default="network.json",
        help="Path to network.json (default: network.json)",
    )
    p.add_argument("--json", action="store_true", help="Output as JSON for programmatic use")
    p.add_argument("--short", action="store_true", help="Show only the summary line")

    # list-nogoods
    p = sub.add_parser("list-nogoods", help="List all recorded nogoods")

    # report-gated
    p = sub.add_parser("report-gated", help="Generate a problems/open-issues report from gated beliefs")
    p.add_argument("-o", "--output", default=None, help="Write report to file (default: stdout)")
    p.add_argument("-m", "--model", default=None,
                   help="LLM model for narrative synthesis (default: structured report)")
    p.add_argument("--timeout", type=int, default=300, help="LLM timeout in seconds (default: 300)")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only include nodes whose access_tags are a subset of these tags")

    # report
    p = sub.add_parser("report", help="Trace a belief to its root premises with source evidence")
    p.add_argument("node_id", help="Belief ID to report on")
    p.add_argument("--sources-db", default=None, metavar="FTS_DB",
                   help="FTS5 chunks database for source evidence (e.g. rag_fts.db)")
    p.add_argument("-o", "--output", default=None, help="Write report to file (default: stdout)")
    p.add_argument("-m", "--model", default=None,
                   help="LLM model for narrative synthesis (default: structured report)")
    p.add_argument("--timeout", type=int, default=300, help="LLM timeout in seconds (default: 300)")

    # verify
    p = sub.add_parser("verify", help="Verify beliefs against their source documents")
    p.add_argument("node_id", help="Belief ID to verify")
    p.add_argument("--trace", action="store_true",
                   help="Trace derived beliefs to leaf premises and verify each")
    p.add_argument("--retract", action="store_true",
                   help="Retract beliefs with STALE verdicts")
    p.add_argument("--dry-run", action="store_true",
                   help="Show what would be verified without calling LLM")
    p.add_argument("-m", "--model", default="claude",
                   help="LLM model to use (default: claude)")
    p.add_argument("--timeout", type=int, default=120, help="LLM timeout in seconds (default: 120)")

    p = sub.add_parser("list-negative", help="Find IN beliefs describing problems/defects/risks (LLM-classified)")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only show nodes whose access_tags are a subset of these tags")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude). Prefixes: ollama:<model>, api:<model>, vertex:<model>")
    p.add_argument("--no-llm", action="store_true",
                   help="Skip LLM classification; return keyword-filtered candidates directly")

    sub.add_parser("namespaces", help="List all agent namespaces in the database")

    # topics
    p = sub.add_parser("topics", help="Extract topics from node IDs by word frequency")
    p.add_argument("--limit", type=int, default=20, help="Max topics to show (default: 20)")
    p.add_argument("--json", action="store_true", help="Machine-readable JSON output")

    # build-wiki
    p = sub.add_parser(
        "build-wiki", help="Export beliefs as interlinked markdown wiki pages",
        description="Export beliefs as interlinked markdown wiki pages. Each build "
                    "records the files it creates in DIR/.build-wiki-manifest and "
                    "removes the pages an earlier build created that this build no "
                    "longer writes. It never removes a file it did not create, a "
                    "page edited since it was written, or anything outside DIR; a "
                    "build that finds no beliefs removes nothing. A file of yours "
                    "at a page's name is overwritten, reported, and not recorded; "
                    "a file that already holds the same bytes the build writes "
                    "there counts as the tool's output.")
    p.add_argument("-o", "--output", default="wiki", metavar="DIR",
                   help="Output directory (default: wiki)")
    p.add_argument("-m", "--model", default=None,
                   help="LLM model for page generation (e.g. claude, gemini). Without this, pages are structured dumps")
    p.add_argument("--timeout", type=int, default=300, help="LLM timeout in seconds (default: 300)")
    p.add_argument("--parallel", type=int, default=0, help="Number of concurrent LLM workers (default: 0 = sequential)")
    p.add_argument("--status", choices=["IN", "OUT"], default=None, help="Filter by truth value")
    p.add_argument("--max-topics", type=int, default=20, help="Max topics for word-frequency grouping (default: 20)")
    p.add_argument("--cluster", action="store_true", help="Use semantic clustering instead of topic grouping")
    p.add_argument("--n-clusters", type=int, default=None, help="Override automatic cluster count")
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducible clustering")
    p.add_argument("--embedding-model", default=None, help="Sentence-transformers model for clustering")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only export nodes whose access_tags are a subset of these tags")

    # review-beliefs
    p = sub.add_parser("review-beliefs", help="Review derived beliefs for validity, sufficiency, and necessity")
    p.add_argument("ids", nargs="*", help="Specific belief IDs to review (default: all derived)")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude). Prefixes: ollama:<model>, api:<model>, vertex:<model>")
    p.add_argument("--timeout", type=int, default=600,
                   help="LLM timeout in seconds (default: 600)")
    p.add_argument("--min-depth", type=int, default=None,
                   help="Only review beliefs at this depth or deeper")
    p.add_argument("--depends-on", default=None,
                   help="Only review beliefs depending on this node")
    p.add_argument("-n", "--namespace", default=None,
                   help="Filter by agent namespace (use empty string '' for local beliefs only)")
    p.add_argument("--sample", type=int, default=None,
                   help="Randomly sample N beliefs to review")
    p.add_argument("--dry-run", action="store_true",
                   help="Report findings without taking action")
    p.add_argument("--auto-retract", action="store_true",
                   help="Retract beliefs found invalid")
    p.add_argument("--auto-defeat", action="store_true",
                   help="Defeat invalid beliefs with justified scope defeaters")
    p.add_argument("-o", "--output", default=None,
                   help="Write findings to markdown file")
    p.add_argument("--visible-to", metavar="TAG,TAG",
                   help="Only review nodes whose access_tags are a subset of these tags")
    p.add_argument("--report-dir", default="reviews",
                   help="Directory for JSON reports (default: reviews/)")
    p.add_argument("--no-report", action="store_true",
                   help="Skip JSON report generation")
    p.add_argument("--include-out", action="store_true",
                   help="Include OUT beliefs (e.g. to re-review previously retracted beliefs)")

    # review-justifications
    p = sub.add_parser("review-justifications",
                       help="Review SL justifications for ALL vs ANY misclassification")
    p.add_argument("--node", default=None, help="Review a specific belief")
    p.add_argument("--min-antecedents", type=int, default=2,
                   help="Only review justifications with at least N antecedents (default: 2)")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude)")
    p.add_argument("--timeout", type=int, default=600,
                   help="LLM timeout in seconds (default: 600)")
    p.add_argument("--parallel", type=int, default=0,
                   help="Number of concurrent LLM workers (default: 0 = sequential)")
    p.add_argument("-o", "--output", default=None,
                   help="Write findings to markdown file")

    # review-premises
    p = sub.add_parser("review-premises", help="Review premises against source material for factual accuracy")
    p.add_argument("ids", nargs="*", help="Specific premise IDs to review (default: all IN premises)")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude). Prefixes: ollama:<model>, api:<model>, vertex:<model>")
    p.add_argument("--timeout", type=int, default=600,
                   help="LLM timeout in seconds (default: 600)")
    p.add_argument("--sample", type=int, default=None,
                   help="Randomly sample N premises to review")
    p.add_argument("--dry-run", action="store_true",
                   help="Report findings without taking action")
    p.add_argument("--auto-retract", action="store_true",
                   help="Retract premises found inaccurate")
    p.add_argument("--visible-to", metavar="TAG,TAG",
                   help="Only review nodes whose access_tags are a subset of these tags")
    p.add_argument("--report-dir", default="reviews",
                   help="Directory for JSON reports (default: reviews/)")
    p.add_argument("--no-report", action="store_true",
                   help="Skip JSON report generation")
    p.add_argument("--parallel", type=int, default=0, metavar="N",
                   help="Number of concurrent workers (0 = sequential)")

    # repair-premises
    p = sub.add_parser("repair-premises", help="Repair inaccurate premises by rewriting from source or retracting")
    p.add_argument("ids", nargs="*", help="Premise IDs to repair (requires --review-file or re-reviews these IDs)")
    p.add_argument("--review-file", default=None,
                   help="Path to review-premises JSON report")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude). Prefixes: ollama:<model>, api:<model>, vertex:<model>")
    p.add_argument("--timeout", type=int, default=600,
                   help="LLM timeout in seconds (default: 600)")
    p.add_argument("--dry-run", action="store_true",
                   help="Report findings without applying changes")
    p.add_argument("--parallel", type=int, default=0, metavar="N",
                   help="Number of concurrent workers (0 = sequential)")
    p.add_argument("--report-dir", default="reviews",
                   help="Directory for JSON reports (default: reviews/)")
    p.add_argument("--no-report", action="store_true",
                   help="Skip JSON report generation")

    # propose-update
    p = sub.add_parser("propose-update",
        help="Propose structured updates or retractions for beliefs (LLM-driven)")
    p.add_argument("ids", nargs="*", help="Specific belief IDs to evaluate (default: all IN)")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude). Prefixes: ollama:<model>, api:<model>, vertex:<model>")
    p.add_argument("--timeout", type=int, default=600,
                   help="LLM timeout in seconds (default: 600)")
    p.add_argument("--stale-only", action="store_true",
                   help="Only evaluate beliefs flagged as stale")
    p.add_argument("-n", "--namespace", default=None,
                   help="Filter by agent namespace (use empty string '' for local beliefs only)")
    p.add_argument("--sample", type=int, default=None,
                   help="Randomly sample N beliefs to evaluate")
    p.add_argument("-o", "--output", default=None,
                   help="Output file path (default: proposed-updates.md or .json)")
    p.add_argument("--format", choices=["markdown", "json"], default="markdown",
                   help="Output format (default: markdown)")
    p.add_argument("--report-dir", default="reviews",
                   help="Directory for JSON reports (default: reviews/)")
    p.add_argument("--no-report", action="store_true",
                   help="Skip JSON report generation")
    p.add_argument("--store", action="store_true",
                   help="Store proposals in the proposals table for lifecycle tracking")
    p.add_argument("--proposer", default="llm",
                   help="Proposer identity when using --store (default: llm)")

    # repair-smuggled
    p = sub.add_parser("repair-smuggled",
        help="Repair smuggled premises by finding and linking existing premises")
    p.add_argument("ids", nargs="*", help="Belief IDs to review and repair")
    p.add_argument("--review-file", default=None,
                   help="Path to review-beliefs JSON report")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude)")
    p.add_argument("--timeout", type=int, default=600,
                   help="LLM timeout in seconds (default: 600)")
    p.add_argument("--dry-run", action="store_true",
                   help="Report findings without applying repairs")

    # repair (formerly research)
    p = sub.add_parser("repair",
        help="Repair flagged beliefs: search-and-link, soften, or abandon")
    p.add_argument("ids", nargs="*", help="Belief IDs to repair")
    p.add_argument("--review-file", default=None,
                   help="Path to review-beliefs JSON report")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude)")
    p.add_argument("--timeout", type=int, default=600,
                   help="LLM timeout in seconds (default: 600)")
    p.add_argument("--dry-run", action="store_true",
                   help="Report findings without applying changes")

    # research (backward-compatible alias for repair)
    p = sub.add_parser("research", help="Alias for 'repair' (deprecated)")
    p.add_argument("ids", nargs="*", help="Belief IDs to repair")
    p.add_argument("--review-file", default=None,
                   help="Path to review-beliefs JSON report")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude)")
    p.add_argument("--timeout", type=int, default=600,
                   help="LLM timeout in seconds (default: 600)")
    p.add_argument("--dry-run", action="store_true",
                   help="Report findings without applying changes")

    # contradictions
    p = sub.add_parser("contradictions", help="Detect contradictions between IN beliefs")
    p.add_argument("ids", nargs="*", help="Specific belief IDs to check (default: all IN)")
    p.add_argument("-m", "--model", default=None,
                   help="Model to use (default: claude). Prefixes: ollama:<model>, api:<model>, vertex:<model>")
    p.add_argument("--timeout", type=int, default=600,
                   help="LLM timeout in seconds (default: 600)")
    p.add_argument("--sample", type=int, default=None,
                   help="Randomly sample N beliefs to check")
    p.add_argument("--auto-apply", action="store_true",
                   help="Auto-apply detected nogoods via dependency-directed backtracking")
    p.add_argument("--semantic", action="store_true",
                   help="Group beliefs by semantic similarity before LLM analysis")
    p.add_argument("--embedding-model", default=None,
                   help="Sentence-transformers model (default: all-MiniLM-L6-v2)")
    p.add_argument("-o", "--output", default="proposed-contradictions.md",
                   help="Output file for contradiction plan (default: proposed-contradictions.md)")
    p.add_argument("--accept", metavar="FILE",
                   help="Apply a reviewed contradiction plan file")

    # model-calls
    p = sub.add_parser(
        "model-calls",
        help="Refuse, allow or show model calls for this store "
             "(refused commands exit 3; REASONS_NO_MODEL also refuses)")
    p.add_argument("action", choices=["refuse", "allow", "status"],
                   help="refuse: set the store's model_calls key; "
                        "allow: remove it; status: show both switches")
    p.add_argument("--except-embeddings", action="store_true",
                   help="With refuse: refuse language-model calls only and "
                        "leave embedding calls to their endpoint")

    # list
    p = sub.add_parser("list", help="List nodes with filters")
    p.add_argument("--status", choices=["IN", "OUT"], help="Filter by truth value")
    p.add_argument("--premises", action="store_true", help="Only show premises (no justifications)")
    p.add_argument("--has-dependents", action="store_true", help="Only show nodes that others depend on")
    p.add_argument("--challenged", action="store_true", help="Only show nodes with active challenges")
    p.add_argument("-n", "--namespace", help="Filter to nodes in this namespace")
    p.add_argument("--min-depth", type=int, default=None,
                   help="Only show beliefs at this depth or deeper (0=premises)")
    p.add_argument("--max-depth", type=int, default=None,
                   help="Only show beliefs at this depth or shallower")
    p.add_argument("--visible-to", metavar="TAG,TAG", help="Only show nodes whose access_tags are a subset of these tags")
    p.add_argument("--not-reviewed-since", type=int, default=None, metavar="DAYS",
                   help="Derived beliefs not reviewed in the last N days (or never)")
    p.add_argument("--never-reviewed", action="store_true",
                   help="Derived beliefs that have never been reviewed")
    p.add_argument("--by-impact", action="store_true",
                   help="Sort output by dependent count (descending)")
    p.add_argument("--sort", default="id",
                   choices=["id", "created", "updated", "impact", "depth"],
                   help="Sort order (default: id)")
    p.add_argument("--label", help="Filter to nodes with a justification matching this label")
    p.add_argument("--topic", action="append", metavar="TOPIC", help="Filter by topic tag (can repeat)")
    p.add_argument("--workflow-status", action="append", metavar="STATUS", help="Filter by workflow status tag (can repeat)")
    p.add_argument("--origin", action="append", metavar="ORIGIN", help="Filter by origin/provenance tag (can repeat)")
    p.add_argument("--priority", action="append", metavar="PRIORITY", help="Filter by priority tag (can repeat)")
    p.add_argument("--stream", action="append", metavar="STREAM", help="Filter by workstream tag (can repeat)")
    p.add_argument("--tag", action="append", metavar="PREFIX:VALUE", help="Filter by exact prefixed tag (can repeat)")
    p.add_argument("--format", choices=["full", "names-only"], default="full",
                   help="Output format (default: full)")
    p.add_argument("--limit", type=int, default=None, help="Maximum number of nodes to return")
    p.add_argument("--offset", type=int, default=0, help="Number of nodes to skip (for pagination)")

    # batch
    p = sub.add_parser(
        "batch",
        help="Run many commands on one store in one process (one load and save per run of held commands)")
    p.add_argument("steps", help="File of steps, one JSON array of arguments a line "
                   "(e.g. [\"add\", \"a\", \"Text\"]), or - for standard input")
    p.add_argument("--keep-going", action="store_true",
                   help="Run the steps after a failed step too (the batch still exits 1)")

    return parser


def _command_table():
    """Command name -> the function that runs it."""
    return {
        "init": cmd_init,
        "add": cmd_add,
        "add-justification": cmd_add_justification,
        "remove-justification": cmd_remove_justification,
        "retract": cmd_retract,
        "assert": cmd_assert,
        "mark-duplicate": cmd_mark_duplicate,
        "mark-superseded": cmd_mark_superseded,
        "defeat-justification": cmd_defeat_justification,
        "defeat-with-scope": cmd_defeat_with_scope,
        "migrate-defeaters": cmd_migrate_defeaters,
        "classify-defeaters": cmd_classify_defeaters,
        "what-if": cmd_what_if,
        "status": cmd_status,
        "stats": cmd_stats,
        "show": cmd_show,
        "tag": cmd_tag,
        "untag": cmd_untag,
        "tags": cmd_tags,
        "add-source": cmd_add_source,
        "explain": cmd_explain,
        "nogood": cmd_nogood,
        "propagate": cmd_propagate,
        "log": cmd_log,
        "add-repo": cmd_add_repo,
        "repos": cmd_repos,
        "derive": cmd_derive,
        "accept": cmd_accept,
        "propose-retract": cmd_propose_retract,
        "propose-supersede": cmd_propose_supersede,
        "propose-add": cmd_propose_add,
        "propose-nogood": cmd_propose_nogood,
        "proposals": cmd_proposals,
        "proposal": cmd_proposal,
        "accept-proposal": cmd_accept_proposal,
        "reject-proposal": cmd_reject_proposal,
        "withdraw-proposal": cmd_withdraw_proposal,
        "import-agent": cmd_import_agent,
        "sync-agent": cmd_sync_agent,
        "import-beliefs": cmd_import_beliefs,
        "import-json": cmd_import_json,
        "import-hf": cmd_import_hf,
        "pull": cmd_pull,
        "publish": cmd_publish,
        "import-api": cmd_import_api,
        "export-api": cmd_export_api,
        "export": cmd_export,
        "export-markdown": cmd_export_markdown,
        "export-card": cmd_export_card,
        "hash-sources": cmd_hash_sources,
        "check-stale": cmd_check_stale,
        "check-sources": cmd_check_sources,
        "record-quotes": cmd_record_quotes,
        "review-source": cmd_review_source,
        "check-quotes": cmd_check_quotes,
        "check-integrity": cmd_check_integrity,
        "backfill-hashes": cmd_backfill_hashes,
        "check-links": cmd_check_links,
        "review-link": cmd_review_link,
        "stamp-links": cmd_stamp_links,
        "pin-sources": cmd_pin_sources,
        "pin-update": cmd_pin_update,
        "pin-lines": cmd_pin_lines,
        "compact": cmd_compact,
        "convert-to-premise": cmd_convert_to_premise,
        "summarize": cmd_summarize,
        "supersede": cmd_supersede,
        "get-metadata": cmd_get_metadata,
        "set-metadata": cmd_set_metadata,
        "challenge": cmd_challenge,
        "defend": cmd_defend,
        "trace": cmd_trace,
        "trace-access-tags": cmd_trace_access_tags,
        "search": cmd_search,
        "lookup": cmd_lookup,
        "embed": cmd_embed,
        "similar": cmd_similar,
        "ask": cmd_ask,
        "search-sources": cmd_search_sources,
        "deduplicate": cmd_deduplicate,
        "cluster-list": cmd_cluster_list,
        "list": cmd_list,
        "list-gated": cmd_list_gated,
        "merge": cmd_merge,
        "sync-status": cmd_sync_status,
        "list-nogoods": cmd_list_nogoods,
        "report-gated": cmd_report_gated,
        "report": cmd_report,
        "verify": cmd_verify,
        "list-negative": cmd_list_negative,
        "topics": cmd_topics,
        "build-wiki": cmd_build_wiki,
        "review-beliefs": cmd_review_beliefs,
        "review-justifications": cmd_review_justifications,
        "review-premises": cmd_review_premises,
        "repair-premises": cmd_repair_premises,
        "propose-update": cmd_propose_update,
        "repair-smuggled": cmd_repair_smuggled,
        "repair": cmd_repair,
        "research": cmd_repair,
        "contradictions": cmd_contradictions,
        "namespaces": cmd_namespaces,
        "model-calls": cmd_model_calls,
        "batch": cmd_batch,
    }


def _dispatch(args):
    """Run one parsed command: the path of every command, alone or in a batch."""
    commands = _command_table()
    store = _model_store(args)
    _refuse_model_calls_early(args, store)
    try:
        with command_scope(), model_calls.using_store(store):
            commands[args.command](args)
    except model_calls.ModelCallsRefused as e:
        # Raised during the run (the key set meanwhile in this process):
        # it passes every per-batch handler and ends the command here.
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(EXIT_MODEL_CALLS_REFUSED)


def main():
    parser = _build_parser()
    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)
    _dispatch(args)
