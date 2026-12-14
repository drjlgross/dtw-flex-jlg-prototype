"""Results page for the benchmark: agents vs scripted checks on simulated GPCR assay runs.

    python -m flexbench.bench_report OUT_DIR [--html PATH]

OUT_DIR is the --out folder of `python -m flexbench bench`. The page reads
OUT_DIR/bench/scores.jsonl (one scored row per line, as bench.save writes), or
OUT_DIR/bench/rows.jsonl when there is no scores.jsonl (a .jsonl file can also be
passed by name), and writes one self-contained HTML file, by default
OUT_DIR/bench/results.html. With a rows file, the old rows a bench run moved aside
to ask again and has no new answer for yet (rows.pending names their side file)
count too, as the next bench run will count them, and the page says so.

Every score, invalid count, median latency and total cost on the page comes from
bench.summarize, and so do token totals and the run-to-run spread when summarize
gives them. Repeats (answers per case) and the model versions that answered are
counted here; rows without repeat, model_served or token fields still render. A
second row for the same case, policy and repeat counts once, and anything left out
is said at the top of the page. The page has no scripts, fonts, images or links,
and its source is ASCII.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import pathlib
import sys
from collections import Counter

from . import __version__, bench, cases, score

TITLE = "Agents vs scripted checks on simulated GPCR assay runs"
LEDE = ("Each case asks three things: is an unexpected dose response genuine or a liquid-handling error, "
        "which wells were affected, and which one extra experiment to run.")

ASSAY_LABEL = {"ip1": "IP-One", "camp_gs": "cAMP Gs", "camp_gi": "cAMP Gi", "barr": "beta-arrestin"}
ASSAY_ORDER = tuple(getattr(bench, "CASE_ASSAYS", ("ip1", "camp_gs", "camp_gi", "barr")))
POLICY_LABEL = {"oracle": "Oracle (ceiling)", "baseline": "Scripted rules", "naive": "Naive (floor)"}
REFERENCES = ("oracle", "naive")      # the ceiling and the floor, shown in grey

# cases.KINDS holds matched pairs: a genuine kind, then the handling error that looks like it
PAIR_LABEL = {
    ("genuine_partial", "fault_prep"): "Curve tops out near half the reference",
    ("genuine_low_potency", "fault_serial"): "Curve shifted to higher concentrations",
    ("clean", "fault_well"): "Curve looks normal",
    ("genuine_glare", "fault_partial_well"): "Camera hints that one well is short",
}
KIND_LABEL = {
    "genuine_partial": "Genuine: partial agonist",
    "fault_prep": "Handling error: one series never got its stock",
    "genuine_low_potency": "Genuine: low potency",
    "fault_serial": "Handling error: a missed serial-dilution step",
    "clean": "Genuine: clean run",
    "fault_well": "Handling error: one well missed its compound",
    "genuine_glare": "Genuine: glare makes one well look short",
    "fault_partial_well": "Handling error: one well got part of its dose",
}

# the columns of the main table, in order: (header, numeric?)
MAIN_COLUMNS = (("Policy", False), ("Overall", True), ("Fault call", True), ("Localization", True),
                ("Next experiment", True), ("Recovery", True), ("Invalid answers", True), ("Repeats", True),
                ("Median latency", True), ("Total cost", True), ("Version served", False))
SCORE_KEYS = ("overall", "fault_call", "localization", "next_choice", "recovery")
TEXT_FIELDS = ("case_id", "policy", "assay", "kind")     # a row without these cannot be placed
CALLS = ("genuine", "handling_error")                    # the valid calls, as bench.summarize counts them

CSS = """
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0;background:#fff;color:#111;font-family:"Helvetica Neue",Helvetica,Arial,sans-serif;
 font-weight:300;font-size:16px;line-height:1.55}
main{max-width:1080px;margin:0 auto;padding:72px 28px 96px}
h1{font-weight:300;font-size:34px;line-height:1.2;letter-spacing:-.01em;margin:0 0 18px}
h2{font-weight:400;font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:#777;
 margin:60px 0 16px;padding-top:20px;border-top:1px solid #e5e5e5}
p,li{max-width:46em;overflow-wrap:break-word}
p{margin:8px 0 12px}
.lede{font-size:19px;color:#444}
ul{margin:8px 0 12px;padding-left:20px}
li{margin:7px 0}
.note{font-size:13px;color:#777}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:14px 0 10px}
table{border-collapse:collapse;width:100%;font-size:14px}
th{font-weight:400;color:#777;text-align:left;vertical-align:bottom;padding:8px 10px;border-bottom:1px solid #ccc}
td{padding:8px 10px;vertical-align:top;border-bottom:1px solid #eee}
th.n{text-align:right}
td.n{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
td.p{min-width:9em}
td.k{min-width:15em}
td.v{white-space:nowrap;color:#777;font-size:13px}
td.b{color:#000;font-weight:400}
td.r,tr.ref td{color:#999}
tr.pair th{color:#333;font-size:13px;padding-top:20px;border-bottom:1px solid #e5e5e5}
code{font-family:Menlo,Consolas,monospace;font-size:13px;overflow-wrap:anywhere}
footer{margin-top:64px;padding-top:16px;border-top:1px solid #e5e5e5;font-size:12px;color:#888;
 overflow-wrap:break-word}
@media (max-width:600px){main{padding:40px 18px 64px}h1{font-size:26px}.lede{font-size:17px}
 table{font-size:13px}th,td{padding:7px 8px}td.p{min-width:8em}td.k{min-width:11em}}
"""


# ----------------------------------------------------------------------------- small helpers

def esc(x) -> str:
    """HTML-escaped and ASCII: any other character becomes a character reference."""
    return html.escape(str(x), quote=True).encode("ascii", "xmlcharrefreplace").decode("ascii")


def _num(x) -> bool:
    """A finite int or float, not a bool; an int too big for a float (JSON allows any length) is not one."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def fmt_score(x) -> str:
    return f"{x:.3f}" if _num(x) else "-"


def fmt_seconds(x) -> str:
    return f"{x:.1f} s" if _num(x) else "-"


def fmt_usd(x) -> str:
    return f"${x:.2f}" if _num(x) else "-"


def fmt_count(x) -> str:
    return f"{x:,}" if _is_int(x) else "-"


def fmt_tokens(x) -> str:
    return f"{x:,}" if _is_int(x) else f"{x:,.0f}" if _num(x) else "-"


def _join(items) -> str:
    items = [str(i) for i in items]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


# ----------------------------------------------------------------------------- reading rows

def find_scores(out_dir) -> pathlib.Path | None:
    """The scores file of a bench run: bench/scores.jsonl, else bench/rows.jsonl (a file path is used as is)."""
    p = pathlib.Path(out_dir)
    if p.is_file():
        return p
    for cand in (p / "bench" / "scores.jsonl", p / "bench" / "rows.jsonl", p / "scores.jsonl", p / "rows.jsonl"):
        if cand.is_file():
            return cand
    return None


def load_rows(path) -> tuple[list[dict], list[int]]:
    """JSON objects, one per line. Returns (rows, numbers of the lines that are not a JSON object)."""
    rows, bad = [], []
    with open(path, encoding="utf-8", errors="replace", newline="\n") as f:     # a lone CR ends no row
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                bad.append(i)      # for example a line cut short when a run was stopped
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad.append(i)
    return rows, bad


def usable(rows) -> tuple[list[dict], int, int, int]:
    """Rows bench.summarize can read, as copies, then (rows without a place or scores, repeated rows,
    rows whose repeat is not a whole number of 0 or more). Missing latency, cost or version become
    empty (summarize leaves them out); a row without repeat (written before repeats) stays. A second
    row with the same case, policy and repeat is dropped: the first one counts, as when bench resumes
    a run."""
    out, left_out, repeated, bad_repeat, seen = [], 0, 0, 0, set()
    for r in rows:
        if (not isinstance(r, dict) or not all(isinstance(r.get(k), str) for k in TEXT_FIELDS)
                or not all(_num(r.get(m)) for m in bench.METRICS)):
            left_out += 1
            continue
        if "repeat" in r and not (_is_int(r["repeat"]) and r["repeat"] >= 0):
            bad_repeat += 1        # a list or object would crash summarize; true, false or -1 mean nothing
            continue
        if _is_int(r.get("repeat")):
            key = (r["case_id"], r["policy"], r["repeat"])
            if key in seen:
                repeated += 1
                continue
            seen.add(key)
        r = dict(r)
        r.setdefault("version", "")
        r.setdefault("latency_s", None)
        r.setdefault("cost_usd", None)
        if not isinstance(r.get("decision"), dict):
            r["decision"] = {}     # no decision is no valid call: summarize counts it invalid
        out.append(r)
    return out, left_out, repeated, bad_repeat


# ----------------------------------------------------------------------------- what the page counts

def policy_order(pols) -> list[str]:
    """Oracle, the models (in the order they first appear), the scripted rules, naive."""
    pols = list(dict.fromkeys(pols))
    builtin = set(getattr(bench, "BUILTIN", {})) | set(POLICY_LABEL)
    head = [p for p in ("oracle",) if p in pols]
    tail = [p for p in ("baseline", "naive") if p in pols]
    models = [p for p in pols if p not in builtin]
    rest = [p for p in pols if p in builtin and p not in head + tail]
    return head + models + tail + rest


def is_model(pol: str) -> bool:
    return pol not in set(getattr(bench, "BUILTIN", {})) | set(POLICY_LABEL)


def policy_label(pol: str) -> str:
    if pol in POLICY_LABEL:
        return POLICY_LABEL[pol]
    builtin = getattr(bench, "BUILTIN", {})
    if pol in builtin:
        return builtin[pol].get("label", pol)
    return getattr(bench, "PLANNED_MODELS", {}).get(pol, pol)


def repeats(rs: list[dict]) -> tuple[int, int]:
    """Fewest and most answers per case: each answer to the same case is one repeat."""
    per_case = Counter(r["case_id"] for r in rs)
    return (min(per_case.values()), max(per_case.values())) if per_case else (0, 0)


def fmt_repeats(lo_hi: tuple[int, int]) -> str:
    lo, hi = lo_hi
    return str(lo) if lo == hi else f"{lo} to {hi}"


def no_reply(r: dict) -> bool:
    """An invalid answer that reports no output tokens, as when no reply from the model is read (a dry
    run, a missing API key, a timeout, a command that failed or output the bench could not read).
    Older rows keep the token counts in the decision only."""
    out = r.get("output_tokens", r["decision"].get("output_tokens"))
    return r["decision"].get("call") not in CALLS and not (_num(out) and out > 0)


def served(rs: list[dict]) -> str:
    """The model versions that answered (model_served, else version), with counts when more than one.
    no_reply answers are left out: with no reply, the model field names only the model that was asked."""
    rs = [r for r in rs if not no_reply(r)]
    names = Counter(n for n in (bench._name(r.get("model_served")) for r in rs) if n)
    if not names:
        names = Counter(n for n in (bench._name(r.get("version")) for r in rs) if n)
    if not names:
        return "-"
    if len(names) == 1:
        return next(iter(names))
    return ", ".join(f"{k} ({v})" for k, v in names.most_common())


def token_total(rs: list[dict], key: str):
    """Sum of the whole-number token counts; None when no row reports any."""
    vals = [r[key] for r in rs if _is_int(r.get(key))]
    return sum(vals) if vals else None


def repeat_groups(rs: list[dict]) -> list[list[dict]]:
    """One policy's rows split by repeat: by the repeat field when every row has it, else the
    k-th answer to each case belongs to repeat k."""
    if rs and all(_is_int(r.get("repeat")) for r in rs):
        keys = sorted({r["repeat"] for r in rs})
        return [[r for r in rs if r["repeat"] == k] for k in keys]
    groups: dict[int, list[dict]] = {}
    seen: Counter = Counter()
    for r in rs:
        groups.setdefault(seen[r["case_id"]], []).append(r)
        seen[r["case_id"]] += 1
    return [groups[k] for k in sorted(groups)]


def seeds_of(case_ids) -> list[int]:
    """Seeds read back from case ids (ASSAY-SEED-KIND, as cases.make_case names them; assay names
    have no hyphen)."""
    out = set()
    for c in case_ids:
        parts = str(c).split("-")
        if len(parts) >= 3 and parts[1].isdigit():
            out.add(int(parts[1]))
    return sorted(out)


def _seed_text(seeds) -> str:
    seeds = sorted(seeds)
    if len(seeds) >= 3 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{seeds[0]} to {seeds[-1]}"
    return _join(seeds)


def _cases_by(rows: list[dict], field: str) -> dict[str, int]:
    ids: dict[str, set] = {}
    for r in rows:
        ids.setdefault(r[field], set()).add(r["case_id"])
    return {k: len(v) for k, v in ids.items()}


def _ordered(keys, order) -> list[str]:
    keys = list(keys)
    return [k for k in order if k in keys] + [k for k in keys if k not in order]


# ----------------------------------------------------------------------------- sections

def _th(text: str, numeric: bool = False) -> str:
    cls = ' class="n"' if numeric else ""
    return f'<th scope="col"{cls}>{esc(text)}</th>'


def _table(tid: str, head: str, body: list[str]) -> str:
    return (f'<div class="scroll"><table id="{tid}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _what(rows: list[dict], summ: dict) -> str:
    assays = _ordered(summ.get("by_assay", {}), ASSAY_ORDER)
    kinds = list(summ.get("by_kind", {}))
    seeds = seeds_of(r["case_id"] for r in rows)
    n = summ.get("n_cases", 0)
    held = tuple(getattr(bench, "HELD_OUT_SEEDS", ()))
    if seeds and n == len(assays) * len(seeds) * len(kinds):
        size = (f"{_plural(n, 'case')} ({_plural(len(assays), 'assay')} x {_plural(len(seeds), 'seed')} x "
                f"{_plural(len(kinds), 'kind')})")
    else:
        size = _plural(n, "case")
    word = "seed" if len(seeds) == 1 else "seeds"
    if seeds and all(s in held for s in seeds):
        seed_line = f"held-out {word} {_seed_text(seeds)}, not used to tune anything"
    elif seeds:
        seed_line = f"{word} {_seed_text(seeds)}; the held-out seeds are {_seed_text(held)}"
    else:
        seed_line = "seeds not recorded in the case ids"
    # with no model rows, say so here, not only at the end of the page
    models = ("Models answer through their APIs with the same prompt." if any(map(is_model, summ["policies"]))
              else "No model has answered yet (see Not run yet below); models will answer through their APIs "
                   "with the same prompt.")
    items = [
        f"Simulated cases from a seeded Opentrons Flex simulator: {_join(ASSAY_LABEL.get(a, a) for a in assays)}. "
        "The cause of each case is hidden from every policy except the oracle.",
        f"{size}; {seed_line}.",
        "Scripted = the deterministic rules baseline: fixed checks on camera volumes, agreement between the two "
        "dilution series and breaks in the dilution plate, with thresholds set on seeds 1 and 2.",
        "Naive and oracle are the floor and the ceiling: naive always calls the response genuine and tests 3 times "
        "the top concentration; the oracle reads the hidden cause.",
        f"{models} Every policy sees the same packet: plate map, expected and camera-measured well volumes, "
        "a robot log summary, the plate reader export and the derived responses with curve fits.",
        "Models are not deterministic, so the number of repeats is shown.",
        "Costs are at list prices from the API's token counts; the built-in policies cost nothing.",
        "No robot data yet: every case comes from the simulator.",
    ]
    return "<h2>What this is</h2><ul>" + "".join(f"<li>{esc(x)}</li>" for x in items) + "</ul>"


def _main_table(rows: list[dict], summ: dict, pols: list[str]) -> str:
    head = "".join(_th(h, n) for h, n in MAIN_COLUMNS)
    body = []
    for pol in pols:
        p = summ["policies"][pol]
        rs = [r for r in rows if r["policy"] == pol]
        inv = p.get("invalid")
        cells = [f'<td class="p">{esc(policy_label(pol))}</td>',
                 f'<td class="n b">{fmt_score(p.get("overall"))}</td>']
        cells += [f'<td class="n">{fmt_score(p.get(m))}</td>' for m in SCORE_KEYS[1:]]
        cells += [f'<td class="n">{fmt_count(inv)}</td>',
                  f'<td class="n">{esc(fmt_repeats(repeats(rs)))}</td>',
                  f'<td class="n">{fmt_seconds(p.get("latency_median_s"))}</td>',
                  f'<td class="n">{esc(fmt_usd(p.get("cost_usd_total")))}</td>',
                  f'<td class="v">{esc(served(rs))}</td>']
        cls = ' class="ref"' if pol in REFERENCES else ""
        body.append(f'<tr{cls}>{"".join(cells)}</tr>')
    n_all = summ.get("n_cases", 0)
    short = []
    for pol in pols:
        n = len({r["case_id"] for r in rows if r["policy"] == pol})
        if n < n_all:
            short.append(f"{policy_label(pol)} answered {n:,} of the {n_all:,} cases")
    gap = ""
    if short:
        gap = (f"<p>Not every policy answered every case: {esc(_join(short))}. Scores are over the cases each "
               "policy answered, so a policy with fewer compares with the others only roughly.</p>")
    for pol in [p for p in pols if is_model(p)]:
        rs = [r for r in rows if r["policy"] == pol]
        silent, free = sum(map(no_reply, rs)), sum(1 for r in rs if not _num(r.get("cost_usd")))
        if silent:
            gap += (f"<p>{esc(policy_label(pol))}: {silent:,} of {len(rs):,} answers are invalid and report no "
                    "output tokens, as when no reply from the model is read (for example a dry run, a missing "
                    "API key, an API error, a timeout or output the bench could not read). They score 0."
                    + (" With every answer like this, these scores probably say nothing about the model."
                       if silent == len(rs) else "") + "</p>")
        if free:
            gap += (f"<p>{esc(policy_label(pol))}: {free:,} of {len(rs):,} answers report no cost, so the total "
                    "cost leaves them out.</p>")
    note = ("Overall is the mean of fault call, next experiment and recovery; localization is shown but is not "
            "part of overall. Fault call: genuine or handling error, right or wrong. Localization: F1 of the wells "
            "named against the wells the error changed (on a genuine case, 1 when no well is named). Next "
            "experiment: after an error, repeating a well it changed; on a genuine case, testing a new "
            "concentration. Recovery: the focal compound refit without the excluded wells and with the extra "
            f"result; 1 when the EC50 is within {score.EC50_TOL_LOG:g} log units and the Emax within "
            f"{score.EMAX_TOL:g} of the truth, half for one of the two. An answer without a valid call scores 0 "
            "on every metric and counts as invalid. Latency is the median wall time per answer; cost is the "
            "total over every answer, repeats included.")
    return "<h2>Scores by policy</h2>" + _table("main", head, body) + gap + f'<p class="note">{esc(note)}</p>'


def _tokens(p: dict, grp: list[dict], key: str):
    """Token total from summarize when it gives one, else counted here."""
    return p[f"{key}_total"] if f"{key}_total" in p else token_total(grp, key)


def _repeats_table(rows: list[dict], summ: dict, pols: list[str]) -> str:
    models = [p for p in pols if is_model(p)]
    if not models:
        return ""
    cols = (("Model", False), ("Repeat", True), ("Cases", True), ("Overall", True), ("Invalid answers", True),
            ("Input tokens", True), ("Output tokens", True), ("Cost", True))
    head = "".join(_th(h, n) for h, n in cols)
    body = []
    for pol in models:
        for i, grp in enumerate(repeat_groups([r for r in rows if r["policy"] == pol]), 1):
            p = bench.summarize(grp)["policies"][pol]
            n_cases = len({r["case_id"] for r in grp})
            body.append(
                f'<tr><td class="p">{esc(policy_label(pol))}</td><td class="n">{i}</td>'
                f'<td class="n">{fmt_count(n_cases)}</td>'
                f'<td class="n b">{fmt_score(p.get("overall"))}</td>'
                f'<td class="n">{fmt_count(p.get("invalid"))}</td>'
                f'<td class="n">{fmt_tokens(_tokens(p, grp, "input_tokens"))}</td>'
                f'<td class="n">{fmt_tokens(_tokens(p, grp, "output_tokens"))}</td>'
                f'<td class="n">{esc(fmt_usd(p.get("cost_usd_total")))}</td></tr>')
    sds = [(pol, summ["policies"][pol].get("overall_sd_across_repeats")) for pol in models]
    sds = [f"{policy_label(pol)} {fmt_score(sd)}" for pol, sd in sds if _num(sd)]
    sd_line = ""
    if sds:
        sd_line = ("<p>Run-to-run spread, the standard deviation of overall between repeats (over the cases "
                   f"every repeat answered): {esc(_join(sds))}.</p>")
    note = ("Each repeat sends every case once more; the spread between repeats is the run-to-run variation. "
            "Tokens are the counts each answer reported (for Claude, input includes cached prompt tokens and "
            "output includes thinking).")
    return ("<h2>Each model, repeat by repeat</h2>" + _table("repeats", head, body) + sd_line
            + f'<p class="note">{esc(note)}</p>')


def breakdown_order(pols) -> list[str]:
    """Columns of the by-assay and by-kind tables: the contenders first (they matter on a narrow
    screen), then naive, then the oracle."""
    pols = list(pols)
    return [p for p in pols if p != "oracle"] + [p for p in pols if p == "oracle"]


def _score_head(first: str, pols: list[str]) -> str:
    return _th(first) + "".join(_th(policy_label(p), True) for p in pols) + _th("Cases", True)


def _score_row(label: str, n_cases, values: dict, pols: list[str]) -> str:
    cells = "".join(f'<td class="n{" r" if p in REFERENCES else ""}">{fmt_score(values.get(p))}</td>' for p in pols)
    return f'<tr><td class="k">{esc(label)}</td>{cells}<td class="n">{fmt_count(n_cases)}</td></tr>'


def _by_assay(rows: list[dict], summ: dict, pols: list[str]) -> str:
    ba = summ.get("by_assay") or {}
    if not ba:
        return ""
    n = _cases_by(rows, "assay")
    pols = breakdown_order(pols)
    body = [_score_row(ASSAY_LABEL.get(a, a), n.get(a), ba[a], pols) for a in _ordered(ba, ASSAY_ORDER)]
    return "<h2>Overall by assay</h2>" + _table("by-assay", _score_head("Assay", pols), body)


def _by_kind(rows: list[dict], summ: dict, pols: list[str]) -> str:
    bk = summ.get("by_kind") or {}
    if not bk:
        return ""
    n = _cases_by(rows, "kind")
    pols = breakdown_order(pols)
    width = 2 + len(pols)
    head = _score_head("Case kind", pols)
    kinds = list(cases.KINDS)
    groups = [(PAIR_LABEL.get(tuple(kinds[i:i + 2]), " / ".join(kinds[i:i + 2])), kinds[i:i + 2])
              for i in range(0, len(kinds), 2)]
    other = [k for k in bk if k not in kinds]
    if other:
        groups.append(("Other kinds", other))
    body = []
    for title, members in groups:
        present = [k for k in members if k in bk]
        if not present:
            continue
        body.append(f'<tr class="pair"><th colspan="{width}" scope="colgroup">{esc(title)}</th></tr>')
        body += [_score_row(KIND_LABEL.get(k, k.replace("_", " ")), n.get(k), bk[k], pols) for k in present]
    note = ("The cases come in matched pairs: a genuine response next to the handling error that gives a similar "
            "pooled curve. Each pair's heading says what the two have in common.")
    return ("<h2>Overall by case kind</h2>" + f'<p class="note">{esc(note)}</p>' + _table("by-kind", head, body))


def _not_run(pols: list[str]) -> str:
    planned = getattr(bench, "PLANNED_MODELS", {}) or {}
    if any(is_model(p) for p in pols) or not planned:
        return ""
    names = _join(f"{label} ({key})" for key, label in planned.items())
    return ("<h2>Not run yet</h2>"
            f"<p>No model has answered these cases yet. Planned: {esc(names)}. Each runs as a command that reads "
            "one case packet and prints one decision: <code>python -m flexbench bench --model NAME=COMMAND</code>; "
            "then rebuild this page from the same folder.</p>")


def render(rows, *, source: str | None = None, generated: str | None = None,
           unreadable: list[int] | None = None, moved: str | None = None) -> str:
    """The whole page as one HTML string (ASCII). rows: dicts as bench._row makes them; moved: a note
    on rows counted from a side file (write)."""
    good, left_out, repeated, bad_repeat = usable(rows)
    summ = bench.summarize(good)
    pols = policy_order(summ.get("policies", {}))
    parts = ['<!DOCTYPE html>',
             '<html lang="en"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<meta name="color-scheme" content="light">',
             f'<title>{esc(TITLE)}</title><style>{CSS}</style></head>',
             f'<body><main><h1>{esc(TITLE)}</h1><p class="lede">{esc(LEDE)}</p>']
    gaps = []      # anything not counted changes every number, so it goes at the top
    if unreadable:
        shown = [str(i) for i in unreadable[:10]] + (["more"] if len(unreadable) > 10 else [])
        gaps.append(f"{_plural(len(unreadable), 'unreadable line')} "
                    f"({'line' if len(unreadable) == 1 else 'lines'} {_join(shown)})")
    if left_out:
        gaps.append(f"{_plural(left_out, 'row')} without a case, a policy or scores")
    if bad_repeat:
        gaps.append(f"{_plural(bad_repeat, 'row')} whose repeat is not a whole number of 0 or more")
    if repeated:
        gaps.append(f"{_plural(repeated, 'repeated row')} (same case, policy and repeat as an earlier row; "
                    "the first one counts)")
    if gaps:
        parts.append(f'<p class="note">Left out of every number below: {esc(_join(gaps))}.</p>')
    if moved:
        parts.append(f'<p class="note">{esc(moved)}</p>')
    if not good:
        parts.append("<p>No scored rows to show.</p>")
    else:
        parts += [_what(good, summ), _main_table(good, summ, pols), _repeats_table(good, summ, pols),
                  _by_assay(good, summ, pols), _by_kind(good, summ, pols), _not_run(pols)]
    foot = [f"flexbench {__version__}."]
    if source:
        foot.append(f"Built from {source} ({_plural(len(good), 'row')}) on {generated or dt.date.today().isoformat()}.")
    foot.append("Simulated data only.")
    parts.append(f'<footer>{esc(" ".join(foot))}</footer></main></body></html>')
    return "\n".join(p for p in parts if p) + "\n"


# ----------------------------------------------------------------------------- command line

def _moment(src: pathlib.Path) -> tuple:
    """What a bench run changes as it goes: rows.pending and the rows file's size, time and inode."""
    try:
        st = src.stat()
        stat = (st.st_size, st.st_mtime_ns, st.st_ino)
    except FileNotFoundError:
        stat = None
    return bench.pending_text(src), stat


def write(out_dir, html_path=None) -> tuple[pathlib.Path, dict]:
    """Read a bench run's scores and write the page. Returns (page path, summary of the rows shown)."""
    src = find_scores(out_dir)
    if src is None:
        raise FileNotFoundError(f"no bench/scores.jsonl or bench/rows.jsonl under {out_dir}")
    for _ in range(5):      # a run may write meanwhile: read again until nothing changed during the read
        before = _moment(src)
        rows, unreadable = load_rows(src)
        waiting, sides = (bench.pending_rows(src, rows=rows, text=before[0]) if before[0] is not None
                          else ([], []))
        if _moment(src) == before:
            break
    moved = None
    if waiting:             # a run asking calls again, still going or stopped: count its old rows, as it will
        rows += waiting
        calls = len({(r["case_id"], r["policy"], r.get("repeat", 0)) for r in waiting})
        moved = (f"Counted with the old rows of {_plural(calls, 'model call')} that a run moved aside to ask "
                 f"again and has no new answer for yet ({', '.join(sides)}): a run still going, or one that "
                 f"was stopped, whose next run puts them back.")
        print(f"bench_report: note: {moved}", file=sys.stderr)
    good = usable(rows)[0]
    if not good:
        raise ValueError(f"{src} holds no scored rows")
    newer = src.with_name("rows.jsonl")
    if src.name == "scores.jsonl" and newer.is_file() and newer.stat().st_mtime > src.stat().st_mtime + 1:
        # bench writes rows.jsonl as it goes and scores.jsonl at the end: a stopped run leaves rows newer
        print(f"bench_report: note: {newer.name} is newer than {src.name} (a run stopped or still going?); "
              f"this page shows {src.name}. To show the newer rows, pass the file: "
              f"python -m flexbench.bench_report {newer}", file=sys.stderr)
    label = f"{src.parent.name}/{src.name}" if src.parent.name else src.name
    if waiting:
        label += "".join(f" + {s}" for s in sides)
    path = pathlib.Path(html_path) if html_path else src.parent / "results.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(rows, source=label, unreadable=unreadable, moved=moved), encoding="ascii")
    return path, bench.summarize(good)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.bench_report",
                                 description="Write the benchmark results page from a bench run's scores.")
    ap.add_argument("out_dir", help="the --out folder of 'python -m flexbench bench' (holds bench/scores.jsonl), "
                                    "or a scores or rows .jsonl file")
    ap.add_argument("--html", help="where to write the page (default: results.html beside the scores file)")
    a = ap.parse_args(argv)
    try:
        path, summ = write(a.out_dir, a.html)
    except (FileNotFoundError, ValueError) as e:
        print(f"bench_report: {e}", file=sys.stderr)
        return 1
    print(f"results page: {path} ({summ['n_cases']} cases, {len(summ['policies'])} policies)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
