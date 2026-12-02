"""Tests for the build-wiki command."""

import os
import sys
from io import StringIO
from unittest.mock import patch

import pytest

from reasons import api
from reasons.build_wiki import (
    _assign_topics, _format_beliefs_for_prompt, _format_node, _linkify,
    _page_name, build_wiki, generate_wiki_page,
)


def run_cli(*args, db_path=None):
    from reasons.cli import main
    argv = ["reasons"]
    if db_path:
        argv += ["--db", db_path]
    argv += list(args)
    stdout, stderr = StringIO(), StringIO()
    with patch.object(sys, "argv", argv), \
         patch.object(sys, "stdout", stdout), \
         patch.object(sys, "stderr", stderr):
        try:
            main()
            code = 0
        except SystemExit as e:
            code = e.code if e.code is not None else 0
    return stdout.getvalue(), stderr.getvalue(), code


@pytest.fixture
def db(tmp_path):
    db_path = str(tmp_path / "test.db")
    api.add_node("caching-strategy-redis", "Use Redis for caching", db_path=db_path)
    api.add_node("caching-ttl-policy", "Set TTL on cache keys", db_path=db_path)
    api.add_node("testing-unit-coverage", "Aim for high unit test coverage", db_path=db_path)
    api.add_node("testing-integration-api", "Integration tests for API endpoints", db_path=db_path)
    api.add_node("deploy-ci-pipeline", "CI pipeline runs on every push",
                 sl="testing-unit-coverage", db_path=db_path)
    return db_path


class TestAssignTopics:

    def test_assigns_to_matching_topic(self):
        topics = [{"topic": "caching", "count": 3}, {"topic": "testing", "count": 2}]
        node_ids = ["caching-strategy-redis", "testing-unit-coverage"]
        groups = _assign_topics(node_ids, topics)
        assert "caching-strategy-redis" in groups["caching"]
        assert "testing-unit-coverage" in groups["testing"]

    def test_unmatched_goes_to_other(self):
        topics = [{"topic": "caching", "count": 3}]
        node_ids = ["caching-redis", "xyz-unknown-thing"]
        groups = _assign_topics(node_ids, topics)
        assert "xyz-unknown-thing" in groups["Other"]

    def test_empty_nodes(self):
        topics = [{"topic": "caching", "count": 1}]
        groups = _assign_topics([], topics)
        assert groups == {}

    def test_no_topics(self):
        groups = _assign_topics(["some-node"], [])
        assert "some-node" in groups["Other"]


class TestPageName:

    def test_simple(self):
        assert _page_name("caching") == "caching"

    def test_special_chars(self):
        assert _page_name("My Topic!") == "my-topic"

    def test_spaces(self):
        assert _page_name("hello world") == "hello-world"

    def test_empty_fallback(self):
        assert _page_name("!!!") == "other"


class TestFormatNode:

    def test_basic_output(self):
        detail = {
            "text": "Use Redis for caching",
            "truth_value": "IN",
            "justifications": [],
            "dependents": [],
        }
        result = _format_node("caching-redis", detail, {})
        assert "### caching-redis" in result
        assert "**Status:** IN" in result
        assert "Use Redis for caching" in result

    def test_cross_references(self):
        detail = {
            "text": "CI pipeline",
            "truth_value": "IN",
            "justifications": [{"antecedents": ["testing-unit"], "outlist": []}],
            "dependents": ["deploy-prod"],
        }
        node_to_page = {
            "testing-unit": "testing.md",
            "deploy-prod": "deploy.md",
        }
        result = _format_node("ci-pipeline", detail, node_to_page)
        assert "[testing-unit](testing.md#testing-unit)" in result
        assert "[deploy-prod](deploy.md#deploy-prod)" in result
        assert "**Depends on:**" in result
        assert "**Supports:**" in result

    def test_no_links_for_unknown_nodes(self):
        detail = {
            "text": "Some belief",
            "truth_value": "OUT",
            "justifications": [{"antecedents": ["unknown-node"], "outlist": []}],
            "dependents": [],
        }
        result = _format_node("test-node", detail, {})
        assert "unknown-node" in result
        assert "[unknown-node]" not in result

    def test_duplicate_of_metadata(self):
        detail = {
            "text": "Duplicate belief",
            "truth_value": "OUT",
            "justifications": [],
            "dependents": [],
            "metadata": {"duplicate_of": "canonical-node"},
        }
        node_to_page = {"canonical-node": "core.md"}
        result = _format_node("dup-node", detail, node_to_page)
        assert "**Duplicate of:** [canonical-node](core.md#canonical-node)" in result

    def test_duplicate_of_no_page(self):
        detail = {
            "text": "Duplicate belief",
            "truth_value": "OUT",
            "justifications": [],
            "dependents": [],
            "metadata": {"duplicate_of": "unknown-canonical"},
        }
        result = _format_node("dup-node", detail, {})
        assert "**Duplicate of:** unknown-canonical" in result
        assert "[unknown-canonical]" not in result

    def test_superseded_by_metadata(self):
        detail = {
            "text": "Old belief",
            "truth_value": "OUT",
            "justifications": [],
            "dependents": [],
            "metadata": {"superseded_by": "new-belief"},
        }
        node_to_page = {"new-belief": "updates.md"}
        result = _format_node("old-belief", detail, node_to_page)
        assert "**Superseded by:** [new-belief](updates.md#new-belief)" in result

    def test_none_metadata(self):
        detail = {
            "text": "Node with None metadata",
            "truth_value": "IN",
            "justifications": [],
            "dependents": [],
            "metadata": None,
        }
        result = _format_node("none-meta", detail, {})
        assert "### none-meta" in result
        assert "Duplicate of" not in result
        assert "Superseded by" not in result

    def test_defeated_by_metadata(self):
        defeater_detail = {
            "text": "This defeats target-node",
            "truth_value": "IN",
            "justifications": [],
            "dependents": [],
            "metadata": {
                "defeats_node": "target-node",
                "defeater_type": "invalid-inference",
            },
        }
        target_detail = {
            "text": "A defeated belief",
            "truth_value": "OUT",
            "justifications": [{"antecedents": ["base"], "outlist": ["defeater-1"]}],
            "dependents": [],
        }
        all_details = {
            "target-node": target_detail,
            "defeater-1": defeater_detail,
        }
        node_to_page = {"defeater-1": "misc.md"}
        result = _format_node("target-node", target_detail, node_to_page,
                              all_details=all_details)
        assert "**Defeated by:** [defeater-1](misc.md#defeater-1) (invalid-inference)" in result

    def test_defeated_by_no_page(self):
        defeater_detail = {
            "text": "This defeats target-node",
            "truth_value": "IN",
            "justifications": [],
            "dependents": [],
            "metadata": {"defeats_node": "target-node", "defeater_type": "defeater"},
        }
        target_detail = {
            "text": "A defeated belief",
            "truth_value": "OUT",
            "justifications": [{"antecedents": [], "outlist": ["def-1"]}],
            "dependents": [],
        }
        all_details = {"target-node": target_detail, "def-1": defeater_detail}
        result = _format_node("target-node", target_detail, {},
                              all_details=all_details)
        assert "**Defeated by:** def-1 (defeater)" in result

    def test_defeated_by_with_reason_type(self):
        defeater_detail = {
            "text": "This defeats target-node",
            "truth_value": "IN",
            "justifications": [],
            "dependents": [],
            "metadata": {
                "defeats_node": "target-node",
                "defeater_type": "invalid-inference",
                "defeat_reason_type": "scope-mismatch",
            },
        }
        target_detail = {
            "text": "A defeated belief",
            "truth_value": "OUT",
            "justifications": [{"antecedents": ["base"], "outlist": ["defeater-1"]}],
            "dependents": [],
        }
        all_details = {
            "target-node": target_detail,
            "defeater-1": defeater_detail,
        }
        node_to_page = {"defeater-1": "misc.md"}
        result = _format_node("target-node", target_detail, node_to_page,
                              all_details=all_details)
        assert "**Defeated by:** [defeater-1](misc.md#defeater-1) (invalid-inference, scope-mismatch)" in result

    def test_no_defeaters_without_all_details(self):
        detail = {
            "text": "A belief",
            "truth_value": "OUT",
            "justifications": [{"antecedents": [], "outlist": ["some-defeater"]}],
            "dependents": [],
        }
        result = _format_node("test-node", detail, {})
        assert "Defeated by" not in result


class TestBuildWiki:

    def test_creates_files(self, tmp_path):
        output_dir = str(tmp_path / "wiki")
        details = {
            "node-a": {"text": "A", "truth_value": "IN", "justifications": [], "dependents": []},
            "node-b": {"text": "B", "truth_value": "IN", "justifications": [], "dependents": []},
        }
        groups = {"alpha": ["node-a"], "beta": ["node-b"]}
        result = build_wiki(details, groups, output_dir)
        assert result["pages"] == 2
        assert result["total_nodes"] == 2
        assert os.path.isfile(os.path.join(output_dir, "index.md"))
        assert os.path.isfile(os.path.join(output_dir, "alpha.md"))
        assert os.path.isfile(os.path.join(output_dir, "beta.md"))

    def test_index_has_links(self, tmp_path):
        output_dir = str(tmp_path / "wiki")
        details = {
            "node-a": {"text": "A", "truth_value": "IN", "justifications": [], "dependents": []},
        }
        groups = {"mytopic": ["node-a"]}
        build_wiki(details, groups, output_dir)
        index = open(os.path.join(output_dir, "index.md")).read()
        assert "[mytopic](mytopic.md)" in index
        assert "1 beliefs across 1 pages" in index

    def test_page_has_back_link(self, tmp_path):
        output_dir = str(tmp_path / "wiki")
        details = {
            "node-a": {"text": "A", "truth_value": "IN", "justifications": [], "dependents": []},
        }
        groups = {"topic": ["node-a"]}
        build_wiki(details, groups, output_dir)
        page = open(os.path.join(output_dir, "topic.md")).read()
        assert "[Back to index](index.md)" in page

    def test_index_slug_collision(self, tmp_path):
        output_dir = str(tmp_path / "wiki")
        details = {
            "node-a": {"text": "A", "truth_value": "IN", "justifications": [], "dependents": []},
        }
        groups = {"index": ["node-a"]}
        result = build_wiki(details, groups, output_dir)
        assert result["pages"] == 1
        assert os.path.isfile(os.path.join(output_dir, "index.md"))
        assert os.path.isfile(os.path.join(output_dir, "index-topic.md"))
        index = open(os.path.join(output_dir, "index.md")).read()
        assert "Belief Wiki" in index

    def test_duplicate_slug_collision(self, tmp_path):
        output_dir = str(tmp_path / "wiki")
        details = {
            "node-a": {"text": "A", "truth_value": "IN", "justifications": [], "dependents": []},
            "node-b": {"text": "B", "truth_value": "IN", "justifications": [], "dependents": []},
        }
        groups = {"My Topic": ["node-a"], "My-Topic!": ["node-b"]}
        result = build_wiki(details, groups, output_dir)
        assert result["pages"] == 2
        files = [f for f in os.listdir(output_dir)
                 if f.endswith(".md") and f != "index.md"]
        assert len(files) == 2


class TestBuildWikiApi:

    def test_creates_wiki_directory(self, db, tmp_path):
        output_dir = str(tmp_path / "wiki_out")
        result = api.build_wiki(output_dir=output_dir, db_path=db)
        assert result["total_nodes"] == 5
        assert result["pages"] > 0
        assert os.path.isfile(os.path.join(output_dir, "index.md"))

    def test_status_filter(self, db, tmp_path):
        api.retract_node("caching-strategy-redis", db_path=db)
        output_dir = str(tmp_path / "wiki_in")
        result = api.build_wiki(output_dir=output_dir, status="IN", db_path=db)
        assert result["total_nodes"] < 5

    def test_empty_db(self, tmp_path):
        db = str(tmp_path / "empty.db")
        output_dir = str(tmp_path / "wiki_empty")
        result = api.build_wiki(output_dir=output_dir, db_path=db)
        assert result["total_nodes"] == 0
        assert result["pages"] == 0
        index = open(os.path.join(output_dir, "index.md")).read()
        assert "No beliefs found" in index

    def test_cross_references_resolve(self, db, tmp_path):
        output_dir = str(tmp_path / "wiki_xref")
        api.build_wiki(output_dir=output_dir, db_path=db)
        found_depends = False
        for fname in os.listdir(output_dir):
            if fname == "index.md":
                continue
            content = open(os.path.join(output_dir, fname)).read()
            if "**Depends on:**" in content:
                found_depends = True
        assert found_depends


class TestBuildWikiCli:

    def test_help(self):
        stdout, stderr, code = run_cli("build-wiki", "--help")
        assert code == 0
        assert "build-wiki" in stdout or "wiki" in stdout

    def test_creates_output(self, db, tmp_path):
        output_dir = str(tmp_path / "cli_wiki")
        stdout, stderr, code = run_cli("build-wiki", "-o", output_dir, db_path=db)
        assert code == 0
        assert "Wiki written to" in stdout
        assert os.path.isfile(os.path.join(output_dir, "index.md"))

    def test_status_filter(self, db, tmp_path):
        output_dir = str(tmp_path / "cli_wiki_in")
        stdout, stderr, code = run_cli("build-wiki", "-o", output_dir, "--status", "IN", db_path=db)
        assert code == 0


class TestLinkify:

    def test_creates_cross_page_links(self):
        content = "depends on node-alpha and node-beta"
        node_to_page = {"node-alpha": "page-a.md", "node-beta": "page-b.md"}
        result = _linkify(content, "page-c.md", node_to_page,
                          node_to_page.keys())
        assert "[node-alpha](page-a.md#node-alpha)" in result
        assert "[node-beta](page-b.md#node-beta)" in result

    def test_skips_same_page(self):
        content = "mentions node-alpha"
        node_to_page = {"node-alpha": "page-a.md"}
        result = _linkify(content, "page-a.md", node_to_page,
                          node_to_page.keys())
        assert result == content

    def test_skips_already_linked(self):
        content = "see [node-alpha](page-a.md#node-alpha)"
        node_to_page = {"node-alpha": "page-a.md"}
        result = _linkify(content, "page-b.md", node_to_page,
                          node_to_page.keys())
        assert result.count("[node-alpha]") == 1

    def test_longest_first(self):
        content = "about node-alpha-extended"
        node_to_page = {
            "node-alpha": "a.md",
            "node-alpha-extended": "b.md",
        }
        result = _linkify(content, "c.md", node_to_page, node_to_page.keys())
        assert "[node-alpha-extended](b.md#node-alpha-extended)" in result


class TestFormatBeliefsForPrompt:

    def test_formats_beliefs(self):
        details = {
            "node-a": {
                "text": "A is true",
                "truth_value": "IN",
                "justifications": [{"antecedents": ["node-b"], "outlist": []}],
                "dependents": ["node-c"],
            },
        }
        result = _format_beliefs_for_prompt(["node-a"], details)
        assert "### node-a" in result
        assert "Status: IN" in result
        assert "Text: A is true" in result
        assert "Depends on: node-b" in result
        assert "Supports: node-c" in result

    def test_skips_missing_nodes(self):
        result = _format_beliefs_for_prompt(["missing"], {})
        assert result.strip() == ""


class TestGenerateWikiPage:

    def test_calls_invoke_model(self):
        details = {
            "node-a": {
                "text": "A is true",
                "truth_value": "IN",
                "justifications": [],
                "dependents": [],
            },
        }
        with patch("reasons.llm.invoke_model",
                    return_value="Generated wiki content") as mock:
            result = generate_wiki_page("mytopic", ["node-a"], details,
                                        "claude", 300)
            assert result == "Generated wiki content"
            mock.assert_called_once()
            prompt = mock.call_args[0][0]
            assert "mytopic" in prompt
            assert "node-a" in prompt


class TestBuildWikiLlm:

    def test_llm_mode_uses_generated_content(self, tmp_path):
        output_dir = str(tmp_path / "wiki")
        details = {
            "node-a": {"text": "A", "truth_value": "IN",
                       "justifications": [], "dependents": []},
        }
        groups = {"alpha": ["node-a"]}
        with patch("reasons.build_wiki.generate_wiki_page",
                    return_value="LLM wrote this page"):
            result = build_wiki(details, groups, output_dir, model="claude")
        page = open(os.path.join(output_dir, "alpha.md")).read()
        assert "LLM wrote this page" in page
        assert result["pages"] == 1

    def test_no_llm_mode_no_invoke(self, tmp_path):
        output_dir = str(tmp_path / "wiki")
        details = {
            "node-a": {"text": "A", "truth_value": "IN",
                       "justifications": [], "dependents": []},
        }
        groups = {"alpha": ["node-a"]}
        with patch("reasons.build_wiki.generate_wiki_page") as mock:
            build_wiki(details, groups, output_dir)
            mock.assert_not_called()

    def test_llm_failure_falls_back(self, tmp_path):
        output_dir = str(tmp_path / "wiki")
        details = {
            "node-a": {"text": "A", "truth_value": "IN",
                       "justifications": [], "dependents": []},
        }
        groups = {"alpha": ["node-a"]}
        with patch("reasons.build_wiki.generate_wiki_page",
                    side_effect=RuntimeError("LLM failed")):
            build_wiki(details, groups, output_dir, model="claude")
        page = open(os.path.join(output_dir, "alpha.md")).read()
        assert "### node-a" in page

    def test_api_passes_model_through(self, db, tmp_path):
        output_dir = str(tmp_path / "wiki_llm")
        with patch("reasons.build_wiki.generate_wiki_page",
                    return_value="Generated page") as mock:
            result = api.build_wiki(output_dir=output_dir, model="claude",
                                    db_path=db)
        assert result["pages"] > 0
        assert mock.call_count == result["pages"]

    def test_parallel_generates_all_pages(self, tmp_path):
        output_dir = str(tmp_path / "wiki")
        details = {
            "node-a": {"text": "A", "truth_value": "IN",
                       "justifications": [], "dependents": []},
            "node-b": {"text": "B", "truth_value": "IN",
                       "justifications": [], "dependents": []},
        }
        groups = {"alpha": ["node-a"], "beta": ["node-b"]}
        with patch("reasons.build_wiki.generate_wiki_page",
                    return_value="Parallel content"):
            result = build_wiki(details, groups, output_dir,
                                model="claude", parallel=2)
        assert result["pages"] == 2
        for name in ["alpha.md", "beta.md"]:
            page = open(os.path.join(output_dir, name)).read()
            assert "Parallel content" in page


class TestProvenanceFormat:

    def test_source_with_url_and_pinned_lines(self):
        detail = {
            "text": "T", "truth_value": "IN", "justifications": [], "dependents": [],
            "source": "docs/cache.md", "source_url": "https://example.org/cache.md",
            "metadata": {"pinned_lines": "3-8"},
            "sources": [
                {"source_ref": "docs/cache.md", "source_url": "", "pinned_lines": "3-8"},
                {"source_ref": "docs/extra.md", "source_url": "", "pinned_lines": "10-12"},
                {"source_ref": "docs/plain.md", "source_url": "", "pinned_lines": ""},
            ],
        }
        result = _format_node("n", detail, {})
        assert "**Source:** [docs/cache.md](https://example.org/cache.md) (lines 3-8)" in result
        assert "**Also sourced from:** docs/extra.md (lines 10-12); docs/plain.md" in result

    def test_no_source_lines_without_sources(self):
        detail = {"text": "T", "truth_value": "IN", "justifications": [], "dependents": []}
        result = _format_node("n", detail, {})
        assert "**Source:**" not in result
        assert "**Also sourced from:**" not in result

    def test_source_added_only_with_add_source(self):
        detail = {"text": "T", "truth_value": "IN", "justifications": [], "dependents": [],
                  "source": "", "sources": [{"source_ref": "docs/only.md"}]}
        assert "**Source:** docs/only.md" in _format_node("n", detail, {})

    def test_unless_single_justification(self):
        detail = {"text": "T", "truth_value": "IN", "dependents": [],
                  "justifications": [{"antecedents": ["a"], "outlist": ["x", "y"]}]}
        result = _format_node("n", detail, {"x": "other.md"})
        assert "**Depends on:** a" in result
        assert "**Unless:** [x](other.md#x), y" in result
        assert "**Justification 1" not in result

    def test_each_justification_on_its_own_line(self):
        detail = {"text": "T", "truth_value": "IN", "dependents": [], "supporting_justification": 1,
                  "justifications": [{"antecedents": ["a"], "outlist": ["x"]},
                                     {"antecedents": ["b", "c"], "outlist": []}]}
        result = _format_node("n", detail, {})
        assert "**Justification 1:** depends on a; unless x" in result
        assert "**Justification 2 (active):** depends on b, c" in result
        assert "**Unless:**" not in result

    def test_used_by_says_which(self):
        detail = {"text": "T", "truth_value": "IN", "justifications": [], "dependents": ["d", "e"],
                  "used_by": {"antecedent": ["d"], "outlist": ["e"]}}
        result = _format_node("n", detail, {"d": "p.md", "e": "q.md"})
        assert "**Used by (as antecedent):** [d](p.md#d)" in result
        assert "**Used by (in outlist):** [e](q.md#e)" in result
        assert "**Supports:**" not in result

    def test_why_out_retracted_premise(self):
        detail = {"text": "T", "truth_value": "OUT", "justifications": [], "dependents": [],
                  "metadata": {"_retracted": True, "retract_reason": "source rewritten"}}
        result = _format_node("n", detail, {}, truth={"n": "OUT"})
        assert "**Why OUT:** retracted premise (source rewritten)" in result

    def test_why_out_per_justification(self):
        detail = {"text": "T", "truth_value": "OUT", "dependents": [], "metadata": {},
                  "justifications": [{"antecedents": ["a", "b"], "outlist": ["x"]},
                                     {"antecedents": ["c"], "outlist": ["y"]}]}
        truth = {"a": "OUT", "b": "IN", "x": "IN", "c": "IN", "y": "IN", "n": "OUT"}
        result = _format_node("n", detail, {"a": "p.md"}, truth=truth)
        assert ("**Why OUT:** justification 1: antecedent OUT: [a](p.md#a); unless-node IN: x. "
                "justification 2: unless-node IN: y") in result

    def test_no_why_out_for_in_node(self):
        detail = {"text": "T", "truth_value": "IN", "justifications": [], "dependents": []}
        assert "Why OUT" not in _format_node("n", detail, {}, truth={"n": "IN"})

    def test_hidden_ids_counted_not_named(self):
        detail = {"text": "T", "truth_value": "OUT", "dependents": [], "metadata": {},
                  "justifications": [{"antecedents": ["secret-a"], "outlist": ["secret-x"]}]}
        truth = {"secret-a": "OUT", "secret-x": "IN", "n": "OUT"}
        result = _format_node("n", detail, {}, truth=truth, hidden={"secret-a", "secret-x"})
        assert "secret" not in result
        assert "**Depends on:** 1 hidden node" in result
        assert "**Unless:** 1 hidden node" in result

    def test_index_counts_in_and_out(self, tmp_path):
        output_dir = str(tmp_path / "wiki")
        details = {
            "node-a": {"text": "A", "truth_value": "IN", "justifications": [], "dependents": []},
            "node-b": {"text": "B", "truth_value": "OUT", "justifications": [], "dependents": []},
            "node-c": {"text": "C", "truth_value": "OUT", "justifications": [], "dependents": []},
        }
        build_wiki(details, {"alpha": ["node-a", "node-b", "node-c"]}, output_dir)
        index = open(os.path.join(output_dir, "index.md")).read()
        assert "| Topic | Beliefs | IN | OUT |" in index
        assert "| [alpha](alpha.md) | 3 | 1 | 2 |" in index


@pytest.fixture
def provenance_db(tmp_path):
    db_path = str(tmp_path / "prov.db")
    api.add_node("cache-flush-rule", "The cache is flushed on write",
                 source="docs/cache.md", source_url="https://example.org/cache.md", db_path=db_path)
    api.set_metadata("cache-flush-rule", "pinned_lines", "3-8", db_path=db_path)
    api.add_source("cache-flush-rule", "docs/other.md", db_path=db_path)
    api.add_node("cache-stale-risk", "Stale reads are possible", db_path=db_path)
    api.add_node("parser-strict-mode", "The parser is strict", sl="cache-flush-rule",
                 unless="cache-stale-risk", db_path=db_path)
    api.add_justification("parser-strict-mode", sl="cache-stale-risk", db_path=db_path)
    api.add_node("parser-hidden-note", "A restricted note", sl="cache-flush-rule",
                 access_tags=["restricted"], db_path=db_path)
    api.add_node("parser-lenient-mode", "The parser is lenient", sl="cache-flush-rule",
                 db_path=db_path)
    return db_path


def _pages(output_dir):
    return {f: open(os.path.join(output_dir, f)).read() for f in os.listdir(output_dir)}


class TestProvenanceApi:

    def test_source_lines_on_page(self, provenance_db, tmp_path):
        out = str(tmp_path / "w")
        api.build_wiki(output_dir=out, db_path=provenance_db)
        page = _pages(out)["cache.md"]
        assert "**Source:** [docs/cache.md](https://example.org/cache.md) (lines 3-8)" in page
        assert "**Also sourced from:** docs/other.md" in page

    def test_multi_justification_node_and_cross_page_links(self, provenance_db, tmp_path):
        out = str(tmp_path / "w")
        api.build_wiki(output_dir=out, db_path=provenance_db)
        pages = _pages(out)
        page = pages["parser.md"]
        assert ("**Justification 1:** depends on [cache-flush-rule](cache.md#cache-flush-rule); "
                "unless [cache-stale-risk](cache.md#cache-stale-risk)") in page
        assert "**Justification 2 (active):** depends on [cache-stale-risk](cache.md#cache-stale-risk)" in page
        # every link on every page names a page that exists and a node on it
        import re
        for name, text in pages.items():
            for target, anchor in re.findall(r"\]\(([\w.-]+\.md)#([\w:.-]+)\)", text):
                assert target in pages, (name, target)
                assert f"### {anchor}\n" in pages[target], (name, anchor)

    def test_used_by_names_roles(self, provenance_db, tmp_path):
        out = str(tmp_path / "w")
        api.build_wiki(output_dir=out, db_path=provenance_db)
        page = _pages(out)["cache.md"]
        stale = page[page.index("### cache-stale-risk"):]
        assert "**Used by (as antecedent):** [parser-strict-mode](parser.md#parser-strict-mode)" in stale
        assert "**Used by (in outlist):** [parser-strict-mode](parser.md#parser-strict-mode)" in stale

    def test_why_out_premise_and_derived(self, provenance_db, tmp_path):
        api.retract_node("cache-flush-rule", reason="source rewritten", db_path=provenance_db)
        out = str(tmp_path / "w")
        api.build_wiki(output_dir=out, db_path=provenance_db)
        pages = _pages(out)
        assert "**Why OUT:** retracted premise (source rewritten)" in pages["cache.md"]
        lenient = pages["parser.md"][pages["parser.md"].index("### parser-lenient-mode"):]
        assert ("**Why OUT:** justification: antecedent OUT: "
                "[cache-flush-rule](cache.md#cache-flush-rule)") in lenient
        strict = pages["parser.md"][pages["parser.md"].index("### parser-strict-mode"):]
        assert "**Status:** IN" in strict.split("###")[1]
        assert "| [cache](cache.md) | 2 | 1 | 1 |" in pages["index.md"]

    def test_why_out_unless_node_in(self, tmp_path):
        db_path = str(tmp_path / "u.db")
        api.add_node("rule-a", "A holds", db_path=db_path)
        api.add_node("rule-exception", "An exception holds", db_path=db_path)
        api.add_node("rule-b", "B holds unless the exception", sl="rule-a",
                     unless="rule-exception", db_path=db_path)
        out = str(tmp_path / "w")
        api.build_wiki(output_dir=out, db_path=db_path)
        page = _pages(out)["rule.md"]
        assert "**Why OUT:** justification: unless-node IN: [rule-exception](rule.md#rule-exception)" in page
        assert "**Unless:** [rule-exception](rule.md#rule-exception)" in page

    def test_visible_to_does_not_name_hidden_dependent(self, provenance_db, tmp_path):
        out = str(tmp_path / "w")
        api.build_wiki(output_dir=out, visible_to=[], db_path=provenance_db)
        text = "".join(_pages(out).values())
        assert "parser-hidden-note" not in text
        assert "restricted note" not in text
        page = _pages(out)["cache.md"]
        assert ("**Used by (as antecedent):** [parser-lenient-mode](parser.md#parser-lenient-mode), "
                "[parser-strict-mode](parser.md#parser-strict-mode)") in page

    def test_without_visible_to_dependent_is_named(self, provenance_db, tmp_path):
        out = str(tmp_path / "w")
        api.build_wiki(output_dir=out, db_path=provenance_db)
        assert "parser-hidden-note" in _pages(out)["cache.md"]

    def test_status_filter_keeps_out_dependents_in_used_by(self, provenance_db, tmp_path):
        api.retract_node("parser-lenient-mode", db_path=provenance_db)
        out = str(tmp_path / "w")
        api.build_wiki(output_dir=out, status="IN", db_path=provenance_db)
        page = _pages(out)["cache.md"]
        # an OUT dependent is not on any page, so it is named without a link
        assert "parser-lenient-mode" in page
        assert "[parser-lenient-mode](" not in page


def _details(*ids):
    return {nid: {"text": nid, "truth_value": "IN", "justifications": [],
                  "dependents": []} for nid in ids}


class TestStalePages:
    """A build removes the pages an earlier build wrote and it no longer writes."""

    def test_second_build_leaves_no_orphan_page(self, tmp_path):
        out = str(tmp_path / "wiki")
        build_wiki(_details("node-a", "node-b"),
                   {"alpha": ["node-a"], "beta": ["node-b"]}, out)
        result = build_wiki(_details("node-a"), {"alpha": ["node-a"]}, out)
        assert not os.path.exists(os.path.join(out, "beta.md"))
        assert os.path.isfile(os.path.join(out, "alpha.md"))
        assert os.path.isfile(os.path.join(out, "index.md"))
        assert result["removed"] == ["beta.md"]

    def test_user_files_survive(self, tmp_path):
        out = tmp_path / "wiki"
        build_wiki(_details("node-a", "node-b"),
                   {"alpha": ["node-a"], "beta": ["node-b"]}, str(out))
        (out / "notes.md").write_text("my notes")
        (out / "image.png").write_bytes(b"\x89PNG")
        build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))
        assert (out / "notes.md").read_text() == "my notes"
        assert (out / "image.png").exists()

    def test_page_edited_after_the_build_is_kept(self, tmp_path):
        out = tmp_path / "wiki"
        build_wiki(_details("node-a", "node-b"),
                   {"alpha": ["node-a"], "beta": ["node-b"]}, str(out))
        (out / "beta.md").write_text("edited by hand")
        result = build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))
        assert (out / "beta.md").read_text() == "edited by hand"
        assert result["removed"] == []
        assert result["kept"] == ["beta.md"]

    def test_manifest_paths_outside_dir_are_ignored(self, tmp_path):
        import hashlib
        import json
        out = tmp_path / "wiki"
        out.mkdir()
        (tmp_path / "outside.md").write_text("outside")
        (out / "sub").mkdir()
        (out / "sub" / "deep.md").write_text("deep")
        digest = hashlib.sha256(b"outside").hexdigest()
        deep = hashlib.sha256(b"deep").hexdigest()
        manifest = {"files": {
            "../outside.md": digest,
            str(tmp_path / "outside.md"): digest,
            "sub/deep.md": deep,
        }}
        (out / ".build-wiki-manifest").write_text(json.dumps(manifest))
        result = build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))
        assert (tmp_path / "outside.md").read_text() == "outside"
        assert (out / "sub" / "deep.md").read_text() == "deep"
        assert result["removed"] == []

    def test_malformed_manifest_removes_nothing(self, tmp_path):
        out = tmp_path / "wiki"
        out.mkdir()
        (out / "old.md").write_text("old")
        (out / ".build-wiki-manifest").write_text("not json")
        build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))
        assert (out / "old.md").exists()

    def test_manifest_lists_the_files_written(self, tmp_path):
        import json
        out = tmp_path / "wiki"
        build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))
        manifest = json.loads((out / ".build-wiki-manifest").read_text())
        assert sorted(manifest["files"]) == ["alpha.md", "index.md"]

    def test_cli_reports_removed_pages_and_help_says_so(self, db, tmp_path):
        out = str(tmp_path / "wiki")
        run_cli("build-wiki", "-o", out, db_path=db)
        other = str(tmp_path / "other.db")
        api.add_node("zebra-one", "Z1", db_path=other)
        stdout, stderr, code = run_cli("build-wiki", "-o", out, db_path=other)
        assert code == 0
        assert "Removed" in stdout
        stdout, _, _ = run_cli("build-wiki", "--help")
        assert "manifest" in stdout


def _case_insensitive(path):
    probe = path / "case-probe"
    probe.write_text("x")
    try:
        return (path / "CASE-PROBE").exists()
    finally:
        probe.unlink()


def _manifest_with(out, entries):
    import hashlib
    import json
    files = {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()}
    (out / ".build-wiki-manifest").write_text(json.dumps({"files": files}))


class TestOwnership:
    """A build never removes a file the tool did not create."""

    def test_user_file_at_a_page_name_is_not_removed_later(self, tmp_path):
        out = tmp_path / "wiki"
        out.mkdir()
        (out / "beta.md").write_text("my own beta notes")
        first = build_wiki(_details("node-a", "node-b"),
                           {"alpha": ["node-a"], "beta": ["node-b"]}, str(out))
        assert first["overwritten"] == ["beta.md"]
        second = build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))
        assert (out / "beta.md").exists()
        assert second["removed"] == []

    def test_user_file_differing_in_case_is_not_removed_later(self, tmp_path):
        if not _case_insensitive(tmp_path):
            pytest.skip("needs a case-insensitive file system")
        out = tmp_path / "wiki"
        out.mkdir()
        (out / "README.md").write_text("about this folder")
        first = build_wiki(_details("node-a", "node-b"),
                           {"alpha": ["node-a"], "README": ["node-b"]}, str(out))
        assert first["overwritten"] == ["readme.md"]
        build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))
        assert (out / "README.md").exists()

    def test_own_page_rewritten_stays_recorded(self, tmp_path):
        out = tmp_path / "wiki"
        build_wiki(_details("node-a", "node-b"),
                   {"alpha": ["node-a"], "beta": ["node-b"]}, str(out))
        second = build_wiki(_details("node-a", "node-b", "node-c"),
                            {"alpha": ["node-a"], "beta": ["node-b", "node-c"]},
                            str(out))
        assert second["overwritten"] == []
        third = build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))
        assert third["removed"] == ["beta.md"]

    def test_build_without_pages_removes_nothing(self, db, tmp_path):
        out = tmp_path / "wiki"
        api.build_wiki(output_dir=str(out), db_path=db)
        pages = sorted(p.name for p in out.glob("*.md"))
        result = api.build_wiki(output_dir=str(out),
                                db_path=str(tmp_path / "mistyped.db"))
        assert sorted(p.name for p in out.glob("*.md")) == pages
        assert result["removed"] == []
        assert sorted(result["left"]) == [p for p in pages if p != "index.md"]
        # The pages stay recorded, so a later build with pages still cleans up.
        other = str(tmp_path / "other.db")
        api.add_node("zebra-one", "Z1", db_path=other)
        api.add_node("zebra-two", "Z2", db_path=other)
        api.build_wiki(output_dir=str(out), db_path=other)
        assert not any((out / p).exists() for p in result["left"])

    def test_cli_says_when_nothing_is_removed(self, db, tmp_path):
        out = str(tmp_path / "wiki")
        run_cli("build-wiki", "-o", out, db_path=db)
        stdout, _, code = run_cli("build-wiki", "-o", out,
                                  db_path=str(tmp_path / "mistyped.db"))
        assert code == 0
        assert "No pages written" in stdout
        assert "left in place" in stdout

    def test_cli_says_what_it_overwrote(self, tmp_path):
        db = str(tmp_path / "t.db")
        api.add_node("caching-a", "A", db_path=db)
        api.add_node("caching-b", "B", db_path=db)
        out = tmp_path / "wiki"
        out.mkdir()
        (out / "index.md").write_text("my own index")
        stdout, _, _ = run_cli("build-wiki", "-o", str(out), db_path=db)
        assert "Overwrote 1 file(s)" in stdout
        assert "index.md" in stdout

    def _interrupt_after(self, monkeypatch, name):
        import reasons.build_wiki as bw
        real = bw._write_file

        def write(path, data):
            real(path, data)
            if os.path.basename(path) == name:
                raise KeyboardInterrupt
        monkeypatch.setattr(bw, "_write_file", write)

    def test_page_written_before_an_interruption_is_recorded(self, tmp_path, monkeypatch):
        out = tmp_path / "wiki"
        build_wiki(_details("node-a", "node-b"),
                   {"alpha": ["node-a"], "beta": ["node-b"]}, str(out))
        with monkeypatch.context() as m:
            self._interrupt_after(m, "gamma.md")
            with pytest.raises(KeyboardInterrupt):
                build_wiki(_details("node-a", "node-c"),
                           {"alpha": ["node-a"], "gamma": ["node-c"]}, str(out))
        assert (out / "gamma.md").exists()
        result = build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))
        assert sorted(result["removed"]) == ["beta.md", "gamma.md"]
        assert sorted(p.name for p in out.glob("*.md")) == ["alpha.md", "index.md"]

    def test_interruption_at_the_final_manifest_leaves_pages_recorded(
            self, tmp_path, monkeypatch):
        import reasons.build_wiki as bw
        out = tmp_path / "wiki"
        build_wiki(_details("node-a", "node-b"),
                   {"alpha": ["node-a"], "beta": ["node-b"]}, str(out))
        real = bw._write_manifest
        calls = []

        def write_manifest(output_dir, files):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            real(output_dir, files)
        monkeypatch.setattr(bw, "_write_manifest", write_manifest)
        with pytest.raises(KeyboardInterrupt):
            build_wiki(_details("node-a", "node-c"),
                       {"alpha": ["node-a"], "gamma": ["node-c"]}, str(out))
        monkeypatch.setattr(bw, "_write_manifest", real)
        build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))
        assert sorted(p.name for p in out.glob("*.md")) == ["alpha.md", "index.md"]


class TestManifestContainment:
    """Each check on a manifest entry, alone, keeps a user's file."""

    def _build(self, out):
        return build_wiki(_details("node-a"), {"alpha": ["node-a"]}, str(out))

    def test_symlink_named_by_the_manifest_survives(self, tmp_path):
        out = tmp_path / "wiki"
        out.mkdir()
        (out / "notes.md").write_text("notes")
        os.symlink("notes.md", out / "link.md")
        _manifest_with(out, {"link.md": b"notes"})
        result = self._build(out)
        assert os.path.islink(out / "link.md")
        assert result["removed"] == []

    def test_spelling_of_a_user_file_inside_dir_is_ignored(self, tmp_path):
        out = tmp_path / "wiki"
        out.mkdir()
        (out / "notes.md").write_text("notes")
        _manifest_with(out, {"./notes.md": b"notes"})
        self._build(out)
        assert (out / "notes.md").exists()

    def test_file_in_a_subdirectory_is_ignored(self, tmp_path):
        out = tmp_path / "wiki"
        (out / "sub").mkdir(parents=True)
        (out / "sub" / "x.md").write_text("x")
        _manifest_with(out, {"sub/x.md": b"x"})
        self._build(out)
        assert (out / "sub" / "x.md").exists()

    def test_case_variant_of_a_page_is_ignored(self, tmp_path):
        out = tmp_path / "wiki"
        out.mkdir()
        page = self._build(out)
        content = (out / "alpha.md").read_bytes()
        _manifest_with(out, {"ALPHA.md": content, "alpha.md": content})
        self._build(out)
        assert (out / "alpha.md").exists()

    def test_temporary_manifest_symlink_is_not_written_through(self, tmp_path):
        out = tmp_path / "wiki"
        out.mkdir()
        target = tmp_path / "precious.txt"
        target.write_text("precious")
        os.symlink(target, out / ".build-wiki-manifest.tmp")
        self._build(out)
        assert target.read_text() == "precious"

    def test_page_written_under_another_case_is_not_removed(self, tmp_path):
        if not _case_insensitive(tmp_path):
            pytest.skip("needs a case-insensitive file system")
        ref = tmp_path / "ref"
        self._build(ref)
        content = (ref / "alpha.md").read_bytes()
        out = tmp_path / "wiki"
        out.mkdir()
        (out / "Alpha.md").write_bytes(content)
        _manifest_with(out, {"Alpha.md": content})
        self._build(out)
        assert (out / "alpha.md").exists()


AB = (_details("node-a", "node-b"), {"alpha": ["node-a"], "beta": ["node-b"]})
A = (_details("node-a"), {"alpha": ["node-a"]})


class TestConvergenceWithoutManifest:
    """A file whose bytes equal what the build writes is the tool's output."""

    @pytest.mark.parametrize("how", ["no manifest", "deleted", "truncated"])
    def test_cleanup_starts_after_one_build(self, tmp_path, how):
        out = tmp_path / "wiki"
        build_wiki(*AB, str(out))
        manifest = out / ".build-wiki-manifest"
        if how == "truncated":
            manifest.write_text(manifest.read_text()[:20])
        else:
            manifest.unlink()
        first = build_wiki(*AB, str(out))
        assert first["overwritten"] == []
        second = build_wiki(*A, str(out))
        assert second["removed"] == ["beta.md"]
        assert sorted(p.name for p in out.glob("*.md")) == ["alpha.md", "index.md"]

    def test_dir_of_an_older_version_converges(self, tmp_path):
        out = tmp_path / "wiki"
        out.mkdir()
        for name in ("alpha.md", "beta.md", "index.md"):
            (out / name).write_text("old page from an earlier version")
        first = build_wiki(*AB, str(out))
        assert first["overwritten"] == ["alpha.md", "beta.md", "index.md"]
        second = build_wiki(*AB, str(out))
        assert second["overwritten"] == []
        build_wiki(*A, str(out))
        assert not (out / "beta.md").exists()


def _survives(path, text):
    return path.exists() and path.read_text() == text


class TestUserFilesSurvive:
    """No build removes a file whose present content the tool did not write."""

    def test_user_file_replaces_deleted_page_topic_gone(self, tmp_path):
        out = tmp_path / "wiki"
        build_wiki(*AB, str(out))
        (out / "beta.md").unlink()
        (out / "beta.md").write_text("mine")
        result = build_wiki(*A, str(out))
        assert _survives(out / "beta.md", "mine")
        assert result["kept"] == ["beta.md"]

    def test_user_file_rewritten_then_edited_then_topic_gone(self, tmp_path):
        out = tmp_path / "wiki"
        build_wiki(*AB, str(out))
        (out / "beta.md").write_text("mine")
        second = build_wiki(*AB, str(out))
        assert second["overwritten"] == ["beta.md"]
        (out / "beta.md").write_text("mine again")
        build_wiki(*A, str(out))
        assert _survives(out / "beta.md", "mine again")

    def test_edited_page_topic_gone_two_builds(self, tmp_path):
        out = tmp_path / "wiki"
        build_wiki(*AB, str(out))
        (out / "beta.md").write_text("edited")
        build_wiki(*A, str(out))
        build_wiki(*A, str(out))
        assert _survives(out / "beta.md", "edited")

    def test_old_page_text_restored_after_it_left_the_manifest(self, tmp_path):
        out = tmp_path / "wiki"
        build_wiki(*AB, str(out))
        old = (out / "beta.md").read_text()
        (out / "beta.md").unlink()
        build_wiki(*A, str(out))
        (out / "beta.md").write_text(old)
        build_wiki(*A, str(out))
        assert _survives(out / "beta.md", old)

    def test_interrupted_before_pages_then_user_file_at_recorded_name(
            self, tmp_path, monkeypatch):
        import reasons.build_wiki as bw
        out = tmp_path / "wiki"
        build_wiki(*A, str(out))

        def interrupt(path, data):
            raise KeyboardInterrupt
        with monkeypatch.context() as m:
            m.setattr(bw, "_write_file", interrupt)
            with pytest.raises(KeyboardInterrupt):
                build_wiki(*AB, str(out))
        (out / "beta.md").write_text("user beta")
        build_wiki(*A, str(out))
        assert _survives(out / "beta.md", "user beta")

    def test_case_variant_with_the_page_text_survives(self, tmp_path):
        out = tmp_path / "wiki"
        build_wiki(*AB, str(out))
        text = (out / "beta.md").read_text()
        (out / "beta.md").unlink()
        (out / "Beta.md").write_text(text)
        build_wiki(*A, str(out))
        assert (out / "Beta.md").exists()

    def test_user_upper_case_file_survives_rebuild_and_drop(self, tmp_path):
        out = tmp_path / "wiki"
        build_wiki(*AB, str(out))
        (out / "beta.md").unlink()
        (out / "BETA.md").write_text("mine")
        build_wiki(*AB, str(out))
        build_wiki(*A, str(out))
        assert (out / "BETA.md").exists() or (out / "beta.md").exists()

    def test_symlink_at_a_page_name_is_reported_and_not_recorded(self, tmp_path):
        out = tmp_path / "wiki"
        build_wiki(*AB, str(out))
        target = tmp_path / "target.md"
        target.write_bytes((out / "beta.md").read_bytes())
        (out / "beta.md").unlink()
        os.symlink(target, out / "beta.md")
        result = build_wiki(*AB, str(out))
        assert result["overwritten"] == ["beta.md"]
        build_wiki(*A, str(out))
        assert os.path.islink(out / "beta.md") and target.exists()

    def test_help_says_equal_bytes_count_as_the_tools(self):
        stdout, _, _ = run_cli("build-wiki", "--help")
        assert "same bytes" in " ".join(stdout.split())
