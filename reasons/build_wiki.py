"""Build a static wiki from the belief network.

Exports beliefs as interlinked markdown pages grouped by topic
(word-frequency) or semantic cluster. Optionally uses an LLM to
synthesize each topic page into a coherent narrative.
"""

import os
import re
import sys


_TOPIC_STOP_WORDS = {
    "the", "is", "in", "to", "of", "and", "or", "not", "as", "by",
    "via", "can", "with", "from", "than", "that", "this", "be", "has",
    "have", "it", "its", "no", "do", "if", "so", "up", "out", "all",
    "but", "get", "set", "only", "per", "use", "may", "one", "two",
    "new", "any", "each", "must", "when", "how", "also", "into",
    "over", "more", "both", "same", "own", "used", "using", "based",
    "does", "then", "for",
}


def _assign_topics(node_ids, topics):
    """Assign each node to its best-matching topic based on ID segments.

    Returns {topic_label: [node_id, ...], ...} with "Other" for unmatched.
    """
    topic_set = {t["topic"] for t in topics}
    groups = {t["topic"]: [] for t in topics}
    groups["Other"] = []

    for nid in node_ids:
        words = [w for w in re.split(r'[-._:]', nid) if w and len(w) > 2]
        matched = False
        for word in words:
            if word in topic_set:
                groups[word].append(nid)
                matched = True
                break
        if not matched:
            groups["Other"].append(nid)

    return {k: v for k, v in groups.items() if v}


def _page_name(label):
    """Sanitize a topic/cluster label to a valid markdown filename."""
    safe = re.sub(r'[^a-z0-9]+', '-', label.lower()).strip('-')
    return safe or "other"


def _link(nid, node_to_page):
    page = node_to_page.get(nid)
    return f"[{nid}]({page}#{nid})" if page else nid


def _links(ids, node_to_page, hidden=None):
    """Link the visible IDs; name no hidden ID, only count them."""
    hidden = hidden or set()
    shown = [_link(i, node_to_page) for i in ids if i not in hidden]
    n_hidden = sum(1 for i in ids if i in hidden)
    if n_hidden:
        shown.append(f"{n_hidden} hidden node{'s' if n_hidden > 1 else ''}")
    return ", ".join(shown)


def _source_text(ref, url="", pinned_lines=""):
    text = f"[{ref}]({url})" if url else ref
    if pinned_lines:
        text += f" (lines {pinned_lines})"
    return text


def _format_sources(node_detail):
    """Source lines: the node's source, then sources added with add-source."""
    entries = []
    metadata = node_detail.get("metadata") or {}
    source = node_detail.get("source") or ""
    if source:
        entries.append(_source_text(source, node_detail.get("source_url") or "",
                                    metadata.get("pinned_lines") or ""))
    for row in node_detail.get("sources") or []:
        ref = row.get("source_ref") or ""
        if not ref or ref == source:
            continue
        entries.append(_source_text(ref, row.get("source_url") or "",
                                    row.get("pinned_lines") or ""))
    lines = []
    if entries:
        lines.append(f"**Source:** {entries[0]}")
    if len(entries) > 1:
        lines.append(f"**Also sourced from:** {'; '.join(entries[1:])}")
    return lines


def _used_by(node_id, nodes, hidden=None):
    """Nodes whose justifications name node_id, as antecedent or in an outlist.

    nodes maps IDs to network nodes. Returns {"antecedent": [ids],
    "outlist": [ids]}, sorted, with hidden nodes left out.
    """
    hidden = hidden or set()
    roles = {"antecedent": set(), "outlist": set()}
    node = nodes.get(node_id)
    for dep_id in (node.dependents if node is not None else ()):
        if dep_id in hidden or dep_id not in nodes:
            continue
        for j in nodes[dep_id].justifications:
            if node_id in j.antecedents:
                roles["antecedent"].add(dep_id)
            if node_id in j.outlist:
                roles["outlist"].add(dep_id)
    return {role: sorted(ids) for role, ids in roles.items()}


def _out_reason(node_detail, truth, node_to_page, hidden=None):
    """One line on why an OUT node is OUT, from the truth values of the network.

    truth maps every node ID of the network to "IN" or "OUT". Returns None
    for a node that is not OUT.
    """
    if node_detail.get("truth_value") != "OUT":
        return None
    metadata = node_detail.get("metadata") or {}
    reason = metadata.get("retract_reason")
    justifications = node_detail.get("justifications", [])
    if not justifications:
        text = "retracted premise"
        return f"{text} ({reason})" if reason else text
    if metadata.get("_retracted"):
        text = "retracted directly"
        return f"{text} ({reason})" if reason else text
    parts = []
    for idx, j in enumerate(justifications, 1):
        out_ants = [a for a in j.get("antecedents", []) if truth.get(a) != "IN"]
        in_outs = [o for o in j.get("outlist", []) if truth.get(o) == "IN"]
        failures = []
        if out_ants:
            failures.append(f"antecedent OUT: {_links(out_ants, node_to_page, hidden)}")
        if in_outs:
            failures.append(f"unless-node IN: {_links(in_outs, node_to_page, hidden)}")
        if not failures:
            failures.append("holds now (run `reasons propagate`)")
        label = f"justification {idx}" if len(justifications) > 1 else "justification"
        parts.append(f"{label}: {'; '.join(failures)}")
    return ". ".join(parts)


def _format_node(node_id, node_detail, node_to_page, all_details=None,
                 truth=None, hidden=None):
    """Render one node as markdown with cross-reference links.

    truth (every node's truth value) adds a "Why OUT" line to OUT nodes;
    hidden IDs are never named, only counted.
    """
    lines = []
    lines.append(f"### {node_id}")
    lines.append(f"**Status:** {node_detail['truth_value']}")
    if truth is not None:
        reason = _out_reason(node_detail, truth, node_to_page, hidden)
        if reason:
            lines.append(f"**Why OUT:** {reason}")
    lines.append("")

    # Render duplicate-of or superseded-by relationships
    metadata = node_detail.get("metadata") or {}
    if "duplicate_of" in metadata:
        canonical_id = metadata["duplicate_of"]
        page = node_to_page.get(canonical_id)
        if page:
            link = f"[{canonical_id}]({page}#{canonical_id})"
        else:
            link = canonical_id
        lines.append(f"**Duplicate of:** {link}")
        lines.append("")

    if "superseded_by" in metadata:
        new_id = metadata["superseded_by"]
        page = node_to_page.get(new_id)
        if page:
            link = f"[{new_id}]({page}#{new_id})"
        else:
            link = new_id
        lines.append(f"**Superseded by:** {link}")
        lines.append("")

    # Render defeaters from outlist
    if all_details:
        defeaters = []
        for j in node_detail.get("justifications", []):
            for o in j.get("outlist", []):
                o_detail = all_details.get(o)
                if o_detail:
                    o_meta = o_detail.get("metadata") or {}
                    if o_meta.get("defeats_node") == node_id:
                        defeaters.append((o, o_meta, o_detail.get("text", "")))
        if defeaters:
            for d_id, d_meta, d_text in defeaters:
                d_type = d_meta.get("defeater_type", "defeater")
                r_type = d_meta.get("defeat_reason_type", "")
                label = f"{d_type}, {r_type}" if r_type else d_type
                page = node_to_page.get(d_id)
                if page:
                    link = f"[{d_id}]({page}#{d_id})"
                else:
                    link = d_id
                lines.append(f"**Defeated by:** {link} ({label})")
            lines.append("")

    lines.append(node_detail["text"])
    lines.append("")

    lines.extend(_format_sources(node_detail))

    justifications = node_detail.get("justifications", [])
    si = node_detail.get("supporting_justification")
    if si is not None and 0 <= si < len(justifications):
        designated = justifications[si]
        antecedents = set(designated.get("antecedents", []))
        other_antecedents = set()
        for idx, j in enumerate(justifications):
            if idx != si:
                for a in j.get("antecedents", []):
                    if a not in antecedents:
                        other_antecedents.add(a)
    else:
        antecedents = set()
        other_antecedents = set()
        for j in justifications:
            for a in j.get("antecedents", []):
                antecedents.add(a)

    if antecedents:
        label = "**Depends on (active):**" if other_antecedents else "**Depends on:**"
        lines.append(f"{label} {_links(sorted(antecedents), node_to_page, hidden)}")
    if other_antecedents:
        lines.append(f"**Depends on (other):** {_links(sorted(other_antecedents), node_to_page, hidden)}")

    if len(justifications) == 1:
        outlist = justifications[0].get("outlist", [])
        if outlist:
            lines.append(f"**Unless:** {_links(outlist, node_to_page, hidden)}")
    elif len(justifications) > 1:
        for idx, j in enumerate(justifications, 1):
            parts = []
            if j.get("antecedents"):
                parts.append(f"depends on {_links(j['antecedents'], node_to_page, hidden)}")
            if j.get("outlist"):
                parts.append(f"unless {_links(j['outlist'], node_to_page, hidden)}")
            active = " (active)" if si == idx - 1 else ""
            lines.append(f"**Justification {idx}{active}:** {'; '.join(parts) or 'no antecedents'}")

    used_by = node_detail.get("used_by")
    if used_by is not None:
        if used_by.get("antecedent"):
            lines.append(f"**Used by (as antecedent):** {_links(used_by['antecedent'], node_to_page)}")
        if used_by.get("outlist"):
            lines.append(f"**Used by (in outlist):** {_links(used_by['outlist'], node_to_page)}")

    dependents = node_detail.get("dependents", [])
    if dependents and used_by is None:
        links = []
        for d in sorted(dependents):
            page = node_to_page.get(d)
            if page:
                links.append(f"[{d}]({page}#{d})")
            else:
                links.append(d)
        lines.append(f"**Supports:** {', '.join(links)}")

    lines.append("")
    return "\n".join(lines)


WIKI_PAGE_PROMPT = """\
You are writing a wiki page about "{topic}" for a knowledge base built from \
a belief network (Truth Maintenance System). The page should be a coherent, \
readable narrative that synthesizes the beliefs below into an informative article.

## Guidelines

- Write in clear, encyclopedic prose — not a list of beliefs
- Use markdown headers (##, ###) to organize sections
- Start with a brief overview paragraph
- Group related beliefs into thematic sections
- Mention the status (IN = currently held, OUT = retracted) only when relevant
- Include belief IDs in parentheses after key claims so readers can trace sources, \
  e.g. "The system uses SL justifications (sl-justification-mechanism)."
- Note important dependency relationships between beliefs
- If some beliefs contradict or qualify others, explain the nuance
- Do NOT include a title — the page already has one
- Keep the page concise but comprehensive

## Beliefs

{beliefs}

Write the wiki page content now.
"""


def _format_beliefs_for_prompt(node_ids, node_details):
    """Format beliefs into a structured text block for the LLM prompt."""
    lines = []
    for nid in sorted(node_ids):
        detail = node_details.get(nid)
        if not detail:
            continue
        lines.append(f"### {nid}")
        lines.append(f"Status: {detail['truth_value']}")
        lines.append(f"Text: {detail['text']}")

        justifications = detail.get("justifications", [])
        si = detail.get("supporting_justification")
        if si is not None and 0 <= si < len(justifications):
            antecedents = set(justifications[si].get("antecedents", []))
        else:
            antecedents = set()
            for j in justifications:
                for a in j.get("antecedents", []):
                    antecedents.add(a)
        if antecedents:
            lines.append(f"Depends on: {', '.join(sorted(antecedents))}")

        dependents = detail.get("dependents", [])
        if dependents:
            lines.append(f"Supports: {', '.join(sorted(dependents))}")
        lines.append("")
    return "\n".join(lines)


def generate_wiki_page(topic, node_ids, node_details, model, timeout):
    """Generate a wiki page for a topic group using an LLM."""
    from .llm import invoke_model

    beliefs_text = _format_beliefs_for_prompt(node_ids, node_details)
    prompt = WIKI_PAGE_PROMPT.format(topic=topic, beliefs=beliefs_text)
    return invoke_model(prompt, model=model, timeout=timeout)


def _linkify(content, current_page, node_to_page, all_ids):
    """Replace cross-page belief IDs with markdown links."""
    for nid in sorted(all_ids, key=len, reverse=True):
        target = node_to_page.get(nid)
        if not target or target == current_page:
            continue
        if nid not in content:
            continue
        if "[" + nid + "](" in content:
            continue
        link = "[" + nid + "](" + target + "#" + nid + ")"
        pattern = r'(?<![a-z0-9\-])' + re.escape(nid) + r'(?![a-z0-9\-])'
        content = re.sub(pattern, link, content)
    return content


_RESERVED_SLUGS = {"index"}


def build_wiki(node_details, groups, output_dir, model="", timeout=300,
               parallel=0, truth=None, hidden=None):
    """Write index.md and per-group pages to output_dir.

    Args:
        node_details: {node_id: show_node dict}, optionally with "used_by"
        groups: {group_label: [node_id, ...]}
        output_dir: directory to write markdown files into
        model: LLM model for page generation (empty = no LLM)
        timeout: LLM timeout in seconds
        parallel: number of concurrent LLM workers (0 = sequential)
        truth: {node_id: truth value} of the whole network, for "Why OUT"
        hidden: node IDs the reader may not see; never named on a page
    """
    os.makedirs(output_dir, exist_ok=True)

    used_slugs: dict[str, str] = {}
    label_to_file: dict[str, str] = {}
    for label in groups:
        slug = _page_name(label)
        if slug in _RESERVED_SLUGS:
            slug = f"{slug}-topic"
        while slug in used_slugs:
            slug = f"{slug}-2"
        used_slugs[slug] = label
        label_to_file[label] = slug + ".md"

    node_to_page = {}
    for label, nids in groups.items():
        page_file = label_to_file[label]
        for nid in nids:
            node_to_page[nid] = page_file

    index_lines = ["# Belief Wiki", ""]
    index_lines.append("| Topic | Beliefs | IN | OUT |")
    index_lines.append("|-------|---------|----|-----|")
    for label in sorted(groups, key=lambda l: (-len(groups[l]), l)):
        page_file = label_to_file[label]
        count = len(groups[label])
        values = [(node_details.get(nid) or {}).get("truth_value") for nid in groups[label]]
        index_lines.append(f"| [{label}]({page_file}) | {count} | "
                           f"{values.count('IN')} | {values.count('OUT')} |")
    index_lines.append("")

    total = sum(len(nids) for nids in groups.values())
    index_lines.append(f"*{total} beliefs across {len(groups)} pages*")
    index_lines.append("")

    with open(os.path.join(output_dir, "index.md"), "w") as f:
        f.write("\n".join(index_lines))

    total_groups = len(groups)
    generated_content: dict[str, str] = {}

    if model and parallel > 0:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _gen(label, nids):
            return label, generate_wiki_page(label, nids, node_details,
                                             model, timeout)

        with ThreadPoolExecutor(max_workers=parallel) as executor:
            futures = {
                executor.submit(_gen, label, nids): label
                for label, nids in groups.items()
            }
            done = 0
            for future in as_completed(futures):
                label = futures[future]
                done += 1
                try:
                    _, content = future.result()
                    generated_content[label] = content
                    print(f"  Generated {label} ({done}/{total_groups})",
                          file=sys.stderr)
                except Exception as e:
                    print(f"  WARN: {label} failed: {e} ({done}/{total_groups})",
                          file=sys.stderr)
    elif model:
        for i, (label, nids) in enumerate(groups.items(), 1):
            print(f"  Generating {label} ({i}/{total_groups})...",
                  file=sys.stderr)
            try:
                generated_content[label] = generate_wiki_page(
                    label, nids, node_details, model, timeout)
            except Exception as e:
                print(f"  WARN: {label} failed: {e}", file=sys.stderr)

    for label, nids in groups.items():
        page_file = label_to_file[label]
        page_lines = [f"# {label}", ""]
        page_lines.append(f"[Back to index](index.md)")
        page_lines.append("")
        if label in generated_content:
            page_lines.append(generated_content[label])
            page_lines.append("")
        else:
            for nid in sorted(nids):
                detail = node_details.get(nid)
                if detail:
                    page_lines.append(_format_node(nid, detail, node_to_page,
                                                   all_details=node_details,
                                                   truth=truth, hidden=hidden))
        page_text = "\n".join(page_lines)
        page_text = _linkify(page_text, page_file, node_to_page,
                             node_details.keys())
        with open(os.path.join(output_dir, page_file), "w") as f:
            f.write(page_text)

    return {"output_dir": output_dir, "pages": len(groups), "total_nodes": total}
