"""Results page (flexbench.bench_report): every number on it comes from bench.summarize
or from a count of the rows, it is ASCII and self-contained, and the CLI writes it
beside the scores.

Most tests use synthetic rows shaped like bench._row (no simulator): the built-in
policies once per case plus a fake model answered twice per case with token counts.
Two tests read real built-in runs; the one through the bench command is slow.
"""
from __future__ import annotations

import html.parser
import json
import os
import random
import re
import subprocess
import sys

import pytest

from flexbench import bench, bench_report, cases

SEEDS = (101, 102)
MODEL = "fake-model"
SERVED = "fake-model-2026-11-01"
ORDER = ["oracle", MODEL, "baseline", "naive"]                # rows of the main table
BUILTIN_ORDER = ["oracle", "baseline", "naive"]
COLUMNS = [MODEL, "baseline", "naive", "oracle"]              # by assay and by kind: contenders first
MAIN_HEAD = ["Policy", "Overall", "Fault call", "Localization", "Next experiment", "Recovery",
             "Invalid answers", "Repeats", "Median latency", "Total cost", "Version served"]
SCORE_COLS = ["overall", "fault_call", "localization", "next_choice", "recovery"]
NEW_FIELDS = ("repeat", "model_served", "input_tokens", "output_tokens")
VOID = {"meta", "br", "hr", "img", "input", "link", "col", "wbr", "area", "base", "source", "track", "embed"}
SCORE_RE = re.compile(r"(?<![\d.])\d+\.\d{3}(?!\.?\d)")      # a full stop may follow


# ----------------------------------------------------------------------------- synthetic rows

def _scores(rng: random.Random, p_right: float) -> dict:
    call = float(rng.random() < p_right)
    nxt = float(bool(call) and rng.random() < p_right)
    rec = rng.choice([0.0, 0.5, 1.0])
    return {"fault_call": call, "localization": round(rng.random(), 3) if call else 0.0, "next_choice": nxt,
            "recovery": rec, "overall": round((call + nxt + rec) / 3.0, 3)}


def synthetic_rows(model: bool = True, seed: int = 7) -> list[dict]:
    """4 assays x 2 held-out seeds x 8 kinds; the built-ins answer once, the fake model twice."""
    rng = random.Random(seed)
    perfect = {m: 1.0 for m in bench.METRICS}
    rows = []
    for assay in bench.CASE_ASSAYS:
        for s in SEEDS:
            for i, kind in enumerate(cases.KINDS):
                case = {"case_id": f"{assay}-{s:04d}-{i}", "assay": assay, "kind": kind,
                        "is_fault": kind.startswith("fault_")}
                for pol, p_right in (("baseline", 0.8), ("naive", 0.5), ("oracle", None)):
                    sc = perfect if p_right is None else _scores(rng, p_right)
                    rows.append({**case, "policy": pol, "version": bench.BUILTIN[pol]["version"],
                                 "latency_s": round(rng.uniform(0.0, 0.002), 4), "cost_usd": 0.0,
                                 "decision": {"call": "handling_error" if case["is_fault"] else "genuine"},
                                 "ec50_err_log": 0.1, "emax_err": 0.05, **sc})
                if not model:
                    continue
                for rep in (0, 1):
                    bad = rng.random() < 0.08          # some answers are invalid
                    sc = {m: 0.0 for m in bench.METRICS} if bad else _scores(rng, 0.9)
                    tin, tout = rng.randint(9000, 14000), rng.randint(300, 3000)
                    rows.append({**case, "policy": MODEL, "version": SERVED, "repeat": rep, "model_served": SERVED,
                                 "input_tokens": tin, "output_tokens": tout,
                                 "latency_s": round(rng.uniform(4.0, 40.0), 2),
                                 "cost_usd": round((4 * tin + 20 * tout) / 1e6, 6),
                                 "decision": {"call": "invalid" if bad else "genuine"},
                                 "ec50_err_log": None, "emax_err": None, **sc})
    return rows


def _write(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ----------------------------------------------------------------------------- reading the page

class Page(html.parser.HTMLParser):
    """Tables by id (rows of cell texts), the visible text, every tag and attribute, and nesting errors."""

    def __init__(self, page: str):
        super().__init__(convert_charrefs=True)
        self.tables: dict = {}
        self.text, self.styles, self.tags, self.attrs, self.errors = [], [], [], [], []
        self._stack, self._table, self._row, self._cell, self._in_style = [], None, None, None, False
        self.feed(page)
        self.close()
        if self._stack:
            self.errors.append(f"never closed: {[t for t, _ in self._stack]}")

    @property
    def visible_text(self) -> str:
        return " ".join(self.text)

    def body(self, tid: str) -> list[list[str]]:
        return self.tables[tid][1:]

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append(tag)
        self.attrs += attrs
        if tag == "table":
            parent, pa = self._stack[-1] if self._stack else ("", {})
            if parent != "div" or "scroll" not in (pa.get("class") or "").split():
                self.errors.append(f"table {a.get('id')} is not inside a scroll container")
            self._table = a.get("id")
            self.tables[self._table] = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag == "style":
            self._in_style = True
        if tag not in VOID:
            self._stack.append((tag, a))

    def handle_startendtag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs += attrs

    def handle_endtag(self, tag):
        if not self._stack or self._stack[-1][0] != tag:
            self.errors.append(f"</{tag}> closes {self._stack[-1][0] if self._stack else 'nothing'}")
        else:
            self._stack.pop()
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.tables[self._table].append(self._row)
            self._row = None
        elif tag == "table":
            self._table = None
        elif tag == "style":
            self._in_style = False

    def handle_data(self, data):
        if self._in_style:
            self.styles.append(data)
            return
        self.text.append(data)
        if self._cell is not None:
            self._cell.append(data)


def parse(page: str) -> Page:
    p = Page(page)
    assert not p.errors, p.errors
    return p


def check_main(p: Page, summ: dict, order: list[str]) -> None:
    """The main table: rows in order, every number as summarize gives it."""
    assert p.tables["main"][0] == MAIN_HEAD
    body = p.body("main")
    assert [r[0] for r in body] == [bench_report.policy_label(x) for x in order]
    for r, pol in zip(body, order):
        s = summ["policies"][pol]
        assert r[1:6] == [f"{s[m]:.3f}" for m in SCORE_COLS], pol
        assert r[6] == str(s["invalid"]), pol
        assert r[8] == (f"{s['latency_median_s']:.1f} s" if s["latency_median_s"] is not None else "-"), pol
        assert r[9] == (f"${s['cost_usd_total']:.2f}" if s["cost_usd_total"] is not None else "-"), pol
    assert f"{summ['n_cases']} cases" in p.visible_text


@pytest.fixture(scope="module")
def rows():
    return synthetic_rows()


@pytest.fixture(scope="module")
def page(rows):
    return bench_report.render(rows, source="bench/scores.jsonl", generated="2026-12-06")


@pytest.fixture(scope="module")
def builtin_rows():
    return synthetic_rows(model=False)


@pytest.fixture(scope="module")
def builtin_page(builtin_rows):
    return bench_report.render(builtin_rows, source="bench/scores.jsonl", generated="2026-12-06")


# ----------------------------------------------------------------------------- numbers

def test_main_table_numbers_equal_summarize(rows, page):
    summ = bench.summarize(rows)
    p = parse(page)
    check_main(p, summ, ORDER)
    body = p.body("main")
    assert [r[0] for r in body] == ["Oracle (ceiling)", MODEL, "Scripted rules", "Naive (floor)"]
    assert summ["policies"][MODEL]["invalid"] > 0          # the fake model has invalid answers to show
    assert [r[7] for r in body] == ["1", "2", "1", "1"]     # repeats: answers per case
    for r, pol in zip(body, ORDER):                          # and what summarize counts, when it does
        if "repeats" in summ["policies"][pol]:
            assert r[7] == str(summ["policies"][pol]["repeats"])
    assert body[1][10] == SERVED
    assert [body[i][10] for i in (0, 2, 3)] == [summ["policies"][x]["version"] for x in BUILTIN_ORDER]


def test_every_score_and_dollar_figure_on_the_page_comes_from_summarize(rows, page):
    whole = bench.summarize(rows)
    per_repeat = [bench.summarize([r for r in rows if r["policy"] == MODEL and r["repeat"] == k]) for k in (0, 1)]
    scores, dollars = set(), set()
    sd = whole["policies"][MODEL].get("overall_sd_across_repeats")      # newer bench.summarize only
    if sd is not None:
        scores.add(f"{sd:.3f}")
    for s in [whole] + per_repeat:
        for p in s["policies"].values():
            scores.update(f"{p[m]:.3f}" for m in bench.METRICS)
            dollars.add(f"${p['cost_usd_total']:.2f}")
        for key in ("by_kind", "by_assay"):
            for v in s[key].values():
                scores.update(f"{x:.3f}" for x in v.values())
    text = parse(page).visible_text
    on_page = SCORE_RE.findall(text)
    # main table, the model's 2 repeats, the run-to-run SD, by assay, by kind
    assert len(on_page) == (5 * len(ORDER) + 2 + (sd is not None)
                            + (len(bench.CASE_ASSAYS) + len(cases.KINDS)) * len(ORDER))
    assert set(on_page) <= scores
    assert set(re.findall(r"\$\d[\d,]*\.\d\d", text)) <= dollars


def test_each_repeat_of_the_model_has_its_own_row_with_tokens(rows, page):
    t = parse(page).tables["repeats"]
    assert t[0] == ["Model", "Repeat", "Cases", "Overall", "Invalid answers", "Input tokens", "Output tokens",
                    "Cost"]
    assert len(t) == 3
    n_cases = bench.summarize(rows)["n_cases"]
    for r, k in zip(t[1:], (0, 1)):
        mine = [x for x in rows if x["policy"] == MODEL and x["repeat"] == k]
        s = bench.summarize(mine)["policies"][MODEL]
        assert r == [MODEL, str(k + 1), f"{n_cases:,}", f"{s['overall']:.3f}", str(s["invalid"]),
                     f"{sum(x['input_tokens'] for x in mine):,}", f"{sum(x['output_tokens'] for x in mine):,}",
                     f"${s['cost_usd_total']:.2f}"]
        if "input_tokens_total" in s:                        # newer bench.summarize counts them too
            assert r[5:7] == [f"{s['input_tokens_total']:,}", f"{s['output_tokens_total']:,}"]
    sd = bench.summarize(rows)["policies"][MODEL].get("overall_sd_across_repeats")
    if sd is not None:
        assert f"standard deviation of overall between repeats" in parse(page).visible_text
        assert f"{MODEL} {sd:.3f}." in parse(page).visible_text


def test_by_assay_and_by_kind_equal_summarize_and_pair_each_kind_with_its_look_alike(rows, page):
    summ = bench.summarize(rows)
    p = parse(page)
    heads = [bench_report.policy_label(x) for x in COLUMNS] + ["Cases"]
    assert heads == [MODEL, "Scripted rules", "Naive (floor)", "Oracle (ceiling)", "Cases"]
    a = p.tables["by-assay"]
    assert a[0] == ["Assay"] + heads
    assert [r[0] for r in a[1:]] == ["IP-One", "cAMP Gs", "cAMP Gi", "beta-arrestin"]
    for r, assay in zip(a[1:], bench.CASE_ASSAYS):
        assert r[-1] == str(len(SEEDS) * len(cases.KINDS))
        assert r[1:-1] == [f"{summ['by_assay'][assay][x]:.3f}" for x in COLUMNS]
    k = p.tables["by-kind"]
    assert k[0] == ["Case kind"] + heads
    # a heading for each pair, then its genuine kind, then the handling error that looks like it
    assert [len(r) == 1 for r in k[1:]] == [True, False, False] * len(cases.PAIRS)
    headings = [r[0] for r in k[1:] if len(r) == 1]
    assert headings == [bench_report.PAIR_LABEL[pair] for pair in cases.PAIRS]
    data = [r for r in k[1:] if len(r) > 1]
    assert [r[0] for r in data] == [bench_report.KIND_LABEL[x] for x in cases.KINDS]
    for r, kind in zip(data, cases.KINDS):
        assert r[0].startswith("Handling error:" if kind.startswith("fault_") else "Genuine:"), kind
        assert r[-1] == str(len(SEEDS) * len(bench.CASE_ASSAYS))
        assert r[1:-1] == [f"{summ['by_kind'][kind][x]:.3f}" for x in COLUMNS]


def test_the_what_this_is_list_counts_the_cases(page, rows):
    text = parse(page).visible_text
    n = bench.summarize(rows)["n_cases"]
    assert f"{n} cases (4 assays x 2 seeds x 8 kinds); held-out seeds 101 and 102" in text
    for words in ("IP-One, cAMP Gs, cAMP Gi and beta-arrestin", "Scripted = the deterministic rules baseline",
                  "floor and the ceiling", "Models answer through their APIs with the same prompt",
                  "the derived responses with curve fits", "number of repeats is shown", "list prices",
                  "No robot data yet"):
        assert words in text
    assert "No model has answered yet" not in text


# ----------------------------------------------------------------------------- built-ins only, labels

def test_a_page_with_only_the_built_ins_names_the_planned_models(builtin_rows, builtin_page):
    p = parse(builtin_page)
    check_main(p, bench.summarize(builtin_rows), BUILTIN_ORDER)
    assert "repeats" not in p.tables
    assert [r[7] for r in p.body("main")] == ["1", "1", "1"]
    text = p.visible_text
    assert "Not run yet" in text
    for key, label in bench.PLANNED_MODELS.items():
        assert f"{label} ({key})" in text
    # said in "What this is", before any table, not only at the end of the page
    assert -1 < text.find("No model has answered yet") < text.find("Scores by policy")
    assert "Models answer through their APIs" not in text


def test_a_page_with_a_model_does_not_call_models_not_run(page):
    text = parse(page).visible_text
    assert "Not run yet" not in text and "Planned:" not in text
    assert "report no output tokens" not in text and "report no cost" not in text


def _no_reply(r: dict, how: str) -> dict:
    """A model row as bench writes it when no reply is read: a dry run or a missing API key (the adapter
    prints call invalid with zero tokens and cost), or a timeout (bench's own invalid answer: no tokens,
    no cost, no model)."""
    zero = {m: 0.0 for m in bench.METRICS}
    if how == "dry run":
        return {**r, **zero, "model_served": SERVED, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                "latency_s": 0.0, "decision": {"call": "invalid", "rationale": "dry run", "model": SERVED,
                                               "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}}
    kept = {k: v for k, v in r.items() if k not in ("model_served", "input_tokens", "output_tokens")}
    return {**kept, **zero, "version": "unknown", "cost_usd": None, "latency_s": 600.0,
            "decision": {"call": "invalid", "rationale": "no answer within 600 s", "latency_s": 600.0}}


def test_a_model_run_where_no_reply_was_read_is_not_shown_as_the_model_scoring_0(rows):
    n = sum(1 for r in rows if r["policy"] == MODEL)
    dry = [_no_reply(r, "dry run") if r["policy"] == MODEL else r for r in rows]
    p = parse(bench_report.render(dry))
    check_main(p, bench.summarize(dry), ORDER)
    assert p.body("main")[1][10] == "-"                   # nothing was served, so no version is named
    text = p.visible_text
    assert (f"{MODEL}: {n} of {n} answers are invalid and report no output tokens, as when no reply from the "
            "model is read") in text
    assert "With every answer like this, these scores probably say nothing about the model." in text
    assert "report no cost" not in text                   # a dry run reports $0, which is right


def test_answers_that_timed_out_are_counted_and_the_cost_says_what_it_leaves_out(rows):
    n = sum(1 for r in rows if r["policy"] == MODEL)
    timed, k = [], 0
    for r in rows:
        if r["policy"] == MODEL and k < 3:
            r, k = _no_reply(r, "timeout"), k + 1
        timed.append(r)
    p = parse(bench_report.render(timed))
    check_main(p, bench.summarize(timed), ORDER)
    assert p.body("main")[1][10] == SERVED
    text = p.visible_text
    assert f"{MODEL}: 3 of {n} answers are invalid and report no output tokens" in text
    assert "probably say nothing about the model" not in text
    assert f"{MODEL}: 3 of {n} answers report no cost, so the total cost leaves them out." in text


def test_a_planned_model_shows_its_name_between_the_oracle_and_the_rules(rows):
    key, label = next(iter(bench.PLANNED_MODELS.items()))
    renamed = [dict(r, policy=key) if r["policy"] == MODEL else r for r in rows]
    p = parse(bench_report.render(renamed))
    assert [r[0] for r in p.body("main")] == ["Oracle (ceiling)", label, "Scripted rules", "Naive (floor)"]
    assert label in p.tables["by-kind"][0]


def test_answers_served_by_more_than_one_model_version_are_all_named(rows):
    mixed = [dict(r) for r in rows]
    for r in [r for r in mixed if r["policy"] == MODEL][:3]:
        r["model_served"] = "fake-fallback-1"
    n = sum(1 for r in rows if r["policy"] == MODEL)
    p = parse(bench_report.render(mixed))
    assert p.body("main")[1][10] == f"{SERVED} ({n - 3}), fake-fallback-1 (3)"


# ----------------------------------------------------------------------------- old or odd rows

def test_rows_without_the_new_fields_still_render(rows):
    old = [{k: v for k, v in r.items() if k not in NEW_FIELDS} for r in rows]
    p = parse(bench_report.render(old))
    check_main(p, bench.summarize(old), ORDER)
    assert [r[7] for r in p.body("main")] == ["1", "2", "1", "1"]     # counted from the answers per case
    assert p.body("main")[1][10] == SERVED                           # the version field names the model
    t = p.body("repeats")
    assert [r[5:7] for r in t] == [["-", "-"], ["-", "-"]]           # no token counts reported
    for r, k in zip(t, (0, 1)):                                      # the k-th answer to a case is repeat k
        mine = [x for x in rows if x["policy"] == MODEL and x["repeat"] == k]
        assert r[3] == f"{bench.summarize(mine)['policies'][MODEL]['overall']:.3f}"


def test_rows_without_latency_cost_or_version_still_render(rows):
    bare = [{k: v for k, v in r.items() if k not in ("latency_s", "cost_usd", "version")} for r in rows]
    p = parse(bench_report.render(bare))
    body = p.body("main")
    assert all(r[8] == "-" and r[9] == "-" for r in body)
    assert [r[10] for r in body] == ["-", SERVED, "-", "-"]
    s = bench.summarize(rows)["policies"]
    assert [r[1] for r in body] == [f"{s[x]['overall']:.3f}" for x in ORDER]


def test_a_name_outside_ascii_is_written_as_a_character_reference(rows):
    name = "mod" + chr(0xE8) + "le"        # e with a grave accent
    odd = [dict(r, policy=name) if r["policy"] == MODEL else r for r in rows]
    page = bench_report.render(odd)
    page.encode("ascii")
    assert "mod&#232;le" in page
    assert parse(page).body("main")[1][0] == name


def test_a_second_copy_of_a_row_counts_once_and_is_said(rows):
    copies = [r for r in rows if r["policy"] == MODEL][:3]
    p = parse(bench_report.render(rows + [dict(r) for r in copies]))
    check_main(p, bench.summarize(rows), ORDER)
    assert ("Left out of every number below: 3 repeated rows (same case, policy and repeat as an earlier row; "
            "the first one counts).") in p.visible_text


def test_a_row_whose_repeat_is_not_a_whole_number_is_left_out_and_said(rows):
    """A list or an object as repeat used to crash bench.summarize; true, false or -1 mean nothing."""
    bad = ([0], {"k": 0}, True, False, -1, None, 1.5, "1")
    odd = [dict(r, repeat=b) for r, b in zip([r for r in rows if r["policy"] == MODEL], bad)]
    p = parse(bench_report.render(rows + odd))
    check_main(p, bench.summarize(rows), ORDER)
    assert (f"Left out of every number below: {len(bad)} rows whose repeat is not a whole number of 0 or "
            "more.") in p.visible_text
    good, left_out, repeated, bad_repeat = bench_report.usable(rows + odd)
    assert (len(good), left_out, repeated, bad_repeat) == (len(rows), 0, 0, len(bad))
    # a row without repeat (written before repeats) still counts
    assert bench_report.usable([{k: v for k, v in r.items() if k != "repeat"} for r in rows])[1:] == (0, 0, 0)


def test_a_model_that_answered_fewer_cases_is_named(rows):
    n_all = bench.summarize(rows)["n_cases"]
    gone = {f"barr-{s:04d}-{i}" for s in SEEDS for i in range(len(cases.KINDS))}
    fewer = [r for r in rows if not (r["policy"] == MODEL and r["case_id"] in gone)]
    p = parse(bench_report.render(fewer))
    check_main(p, bench.summarize(fewer), ORDER)
    assert (f"Not every policy answered every case: {MODEL} answered {n_all - len(gone)} of the {n_all} "
            "cases.") in p.visible_text
    assert "Not every policy" not in parse(bench_report.render(rows)).visible_text


# ----------------------------------------------------------------------------- self-contained, ASCII

def test_pages_are_ascii_and_self_contained(page, builtin_page):
    for pg in (page, builtin_page):
        pg.encode("ascii")
        p = parse(pg)                  # also: every tag closes in order, every table can scroll sideways
        assert p.tags.count("table") == len(p.tables) >= 3
        assert not {"script", "link", "img", "iframe", "object", "embed", "svg", "video", "audio", "source",
                    "base", "form", "a"} & set(p.tags)
        for name, value in p.attrs:
            if name in ("src", "href"):
                assert "http" not in (value or ""), (name, value)
        assert not [n for n, _ in p.attrs if n in ("src", "href", "srcset", "action")]
        css = "".join(p.styles)
        assert "url(" not in css and "@import" not in css and "@font-face" not in css
        assert 'font-family:"Helvetica Neue",Helvetica,Arial,sans-serif' in css and "font-weight:300" in css
        assert "background:#fff" in css and ".scroll{overflow-x:auto" in css
        # outside the scroll containers, every block that can hold a name from the rows wraps a long word,
        # so a long policy or folder name cannot widen the page on a phone
        rules = dict(re.findall(r"(?m)^([a-z][a-z,.]*)\{([^}]*)\}", css))
        for sel in ("p,li", "code", "footer"):
            assert "overflow-wrap:" in rules[sel], sel
        assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in pg
        assert p.visible_text.count(bench_report.TITLE) == 2        # the tab title and the heading


def test_the_new_files_are_ascii(root):
    for f in ("flexbench/bench_report.py", "tests/test_bench_report.py"):
        (root / f).read_bytes().decode("ascii")


# ----------------------------------------------------------------------------- files and the command line

def test_unreadable_lines_and_rows_without_scores_are_left_out_and_said(tmp_path, rows):
    lines = [json.dumps(r) for r in rows]
    lines.insert(3, "not json")                          # line 4
    lines.append(json.dumps(rows[0])[:40])               # a line cut short when a run stopped
    lines.append(json.dumps({"policy": "baseline"}))     # no case and no scores
    lines.append("[1, 2]")                               # JSON, but not a row
    d = tmp_path / "bench"
    d.mkdir()
    (d / "scores.jsonl").write_text("\n".join(lines) + "\n")
    assert bench_report.main([str(tmp_path)]) == 0
    p = parse((d / "results.html").read_text(encoding="ascii"))
    n = len(lines)
    assert (f"Left out of every number below: 3 unreadable lines (lines 4, {n - 2} and {n}) and "
            "1 row without a case, a policy or scores.") in p.visible_text
    check_main(p, bench.summarize(rows), ORDER)


def test_rows_jsonl_is_read_when_there_is_no_scores_jsonl(tmp_path, rows, builtin_rows):
    d = tmp_path / "bench"
    _write(d / "rows.jsonl", rows)
    assert bench_report.main([str(tmp_path)]) == 0
    p = parse((d / "results.html").read_text(encoding="ascii"))
    assert MODEL in [r[0] for r in p.body("main")]
    assert "Built from bench/rows.jsonl" in p.visible_text
    _write(d / "scores.jsonl", builtin_rows)              # scores.jsonl wins when both are there
    assert bench_report.main([str(tmp_path)]) == 0
    p = parse((d / "results.html").read_text(encoding="ascii"))
    assert MODEL not in [r[0] for r in p.body("main")]
    assert "Built from bench/scores.jsonl" in p.visible_text


def test_the_command_writes_the_page(tmp_path, rows, root):
    d = tmp_path / "bench"
    _write(d / "scores.jsonl", rows)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-m", "flexbench.bench_report", str(tmp_path)], capture_output=True,
                       text=True, cwd=root, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.startswith("results page: ")
    check_main(parse((d / "results.html").read_text(encoding="ascii")), bench.summarize(rows), ORDER)
    other = tmp_path / "share" / "page.html"
    assert bench_report.main([str(tmp_path), "--html", str(other)]) == 0
    check_main(parse(other.read_text(encoding="ascii")), bench.summarize(rows), ORDER)


def test_a_rows_file_newer_than_the_scores_gets_a_note(tmp_path, rows, builtin_rows, capsys):
    d = tmp_path / "bench"
    _write(d / "scores.jsonl", builtin_rows)
    _write(d / "rows.jsonl", rows)
    old = (d / "scores.jsonl").stat().st_mtime - 60
    os.utime(d / "scores.jsonl", (old, old))              # bench stopped after writing more rows
    assert bench_report.main([str(tmp_path)]) == 0
    err = capsys.readouterr().err
    assert "rows.jsonl is newer than scores.jsonl" in err
    assert MODEL not in [r[0] for r in parse((d / "results.html").read_text(encoding="ascii")).body("main")]
    assert bench_report.main([str(d / "rows.jsonl")]) == 0      # the rows file itself, passed by name
    assert MODEL in [r[0] for r in parse((d / "results.html").read_text(encoding="ascii")).body("main")]
    assert "newer" not in capsys.readouterr().err


def test_no_scores_means_no_page(tmp_path, capsys):
    assert bench_report.main([str(tmp_path)]) == 1
    assert "no bench/scores.jsonl" in capsys.readouterr().err
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "scores.jsonl").write_text("garbage\n")
    assert bench_report.main([str(tmp_path)]) == 1
    assert "holds no scored rows" in capsys.readouterr().err
    assert not list(tmp_path.rglob("results.html"))


def _check_real(out_dir) -> None:
    """A page from a real built-in run: it parses, and its numbers are summarize's."""
    assert bench_report.main([str(out_dir)]) == 0
    p = parse((out_dir / "bench" / "results.html").read_text(encoding="ascii"))
    back = [json.loads(x) for x in (out_dir / "bench" / "scores.jsonl").read_text().splitlines() if x.strip()]
    summ = bench.summarize(back)
    check_main(p, summ, BUILTIN_ORDER)
    for r in p.body("by-assay"):
        assert r[0] == "IP-One" and r[-1] == str(summ["n_cases"])
        assert r[1:-1] == [f"{summ['by_assay']['ip1'][x]:.3f}" for x in ("baseline", "naive", "oracle")]
    assert "Not run yet" in p.visible_text


def test_a_page_from_a_real_built_in_run(tmp_path):
    cs = bench.make_cases(["ip1"], [102])        # a held-out seed that fits fast
    bench.save(tmp_path / "bench", cs, bench.run(cs))
    _check_real(tmp_path)


@pytest.mark.slow
def test_a_page_from_the_bench_command(tmp_path, root):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-m", "flexbench", "bench", "--assays", "ip1", "--seeds", "101",
                        "--out", str(tmp_path)], capture_output=True, text=True, cwd=root, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    _check_real(tmp_path)
