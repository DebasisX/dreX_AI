"""Render a drex-bench/1 results file to LaTeX (and PDF through report/compile.py).

Layout
  1. Title, machine, model, method (sizes, repetitions, warm-ups, cooldown) and the engines measured.
  2. Summary: per competitor family, workloads won and the geometric-mean speedup of the best DREX engine
     over that family's best configuration.
  3. One section per batch size: a table (mean +- std tok/s of every engine, best bold, speedup column)
     and one pgfplots bar chart per workload kind (pp / tg / pg).
  4. Appendix: the per-model strategy DREX selected (placement, roofline) when the run recorded it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..results import geomean, workload_names
from ..workloads import KINDS, parse_name

PALETTE = ["1F6F8B", "E07A5F", "3D405B", "81B29A", "F2CC8F", "9C6644", "6D597A", "B56576"]


def esc(s: Any) -> str:
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(repl.get(ch, ch) for ch in str(s))


def _mean(e: Dict[str, Any], w: str) -> float:
    r = e.get("results", {}).get(w)
    return float(r["mean"]) if r else 0.0


def _cell(e: Dict[str, Any], w: str, bold: bool) -> str:
    r = e.get("results", {}).get(w)
    if not r:
        return r"\textcolor{gray}{--}"
    v = f"{r['mean']:,.1f}"
    return (rf"\textbf{{{v}}}" if bold else v) + rf"{{\tiny\,$\pm${r['std']:,.1f}}}"


def _is_competitor(family: str) -> bool:
    return not family.startswith("drex")


def best_of(results: Dict[str, Any], family_pred, w: str) -> Tuple[float, Optional[str]]:
    best, who = 0.0, None
    for eid, e in results["engines"].items():
        if family_pred(e.get("family", "")):
            v = _mean(e, w)
            if v > best:
                best, who = v, eid
    return best, who


def summary_rows(results: Dict[str, Any]) -> List[Tuple[str, int, int, float, float]]:
    """(family, wins, compared, geomean speedup, min speedup) of best DREX vs each other family."""
    names = workload_names(results)
    fams = sorted({e.get("family", "") for e in results["engines"].values()} - {"drex"})
    rows = []
    for fam in fams:
        ratios = []
        for w in names:
            d, _ = best_of(results, lambda f: f == "drex", w)
            o, _ = best_of(results, lambda f, fam=fam: f == fam, w)
            if d > 0 and o > 0:
                ratios.append(d / o)
        if ratios:
            rows.append((fam, sum(r > 1.0 for r in ratios), len(ratios), geomean(ratios), min(ratios)))
    return rows


def _chart(results: Dict[str, Any], ws: List[str], kind: str, batch: int) -> str:
    engines = [(eid, e) for eid, e in results["engines"].items() if any(_mean(e, w) > 0 for w in ws)]
    if not engines or not ws:
        return ""
    labels = [w.split("@")[0] for w in ws]
    plots = []
    for i, (eid, e) in enumerate(engines):
        # numeric x positions: workload names contain commas, which pgfplots symbolic coords cannot hold
        coords = " ".join(f"({j},{_mean(e, w):.3f})" for j, w in enumerate(ws) if _mean(e, w) > 0)
        plots.append(rf"\addplot[fill=c{i % len(PALETTE)},draw=none] coordinates {{{coords}}};")
    legend = ",".join(esc(e["label"]) for _, e in engines)
    title = {"pp": "Prompt processing", "tg": "Text generation", "pg": "Prompt + generation"}[kind]
    return rf"""
\begin{{center}}
\begin{{tikzpicture}}
\begin{{axis}}[ybar, bar width=5pt, width=\textwidth, height=5.2cm, ymin=0,
  title={{\small {title}, batch {batch}}}, ylabel={{tok/s}}, xtick={{{",".join(str(j) for j in range(len(labels)))}}},
  xticklabels={{{",".join("{" + esc(lb) + "}" for lb in labels)}}}, x tick label style={{font=\scriptsize, rotate=30, anchor=east}}, yticklabel style={{font=\scriptsize}},
  legend style={{font=\scriptsize, at={{(0.5,-0.32)}}, anchor=north, legend columns=-1}},
  scaled y ticks=false, y tick label style={{/pgf/number format/fixed}}, ymajorgrids, grid style={{gray!25}},
  xmin=-0.6, xmax={len(labels) - 0.4}]
{chr(10).join(plots)}
\legend{{{legend}}}
\end{{axis}}
\end{{tikzpicture}}
\end{{center}}"""


def _table(results: Dict[str, Any], ws: List[str]) -> str:
    engines = list(results["engines"].items())
    others = {e.get("family") for _, e in engines if _is_competitor(e.get("family", ""))}
    has_speedup = any(e.get("family") == "drex" for _, e in engines) and others
    cols = "l" + "r" * len(engines) + ("r" if has_speedup else "")
    head = " & ".join([r"\textbf{Workload}"] + [rf"\textbf{{{esc(e['label'])}}}" for _, e in engines]
                      + ([r"\textbf{dreX vs best other}"] if has_speedup else []))
    rows = []
    for w in ws:
        top = max((_mean(e, w) for _, e in engines), default=0.0)
        cells = [rf"\texttt{{{esc(w)}}}"] + [_cell(e, w, top > 0 and _mean(e, w) == top) for _, e in engines]
        if has_speedup:
            d, _ = best_of(results, lambda f: f == "drex", w)
            o, _ = best_of(results, _is_competitor, w)
            if d > 0 and o > 0:
                r = d / o
                color = "WinGreen" if r >= 1 else "LossRed"
                cells.append(rf"\textcolor{{{color}}}{{\textbf{{{r:.2f}$\times$}}}}")
            else:
                cells.append(r"\textcolor{gray}{--}")
        rows.append(" & ".join(cells) + r" \\")
    return rf"""
{{\scriptsize
\begin{{longtable}}{{@{{}}{cols}@{{}}}}
\toprule
{head} \\
\midrule
\endhead
{chr(10).join(rows)}
\bottomrule
\end{{longtable}}}}"""


def _strategy_appendix(results: Dict[str, Any]) -> str:
    parts = []
    for eid, e in results["engines"].items():
        m = e.get("meta", {})
        strat = m.get("strategy") or {}
        if not (m.get("placement") or strat):
            continue
        lines = []
        if m.get("placement"):
            lines.append(rf"\item Placement: {esc(m['placement'])}")
        if strat.get("summary"):
            lines.append(rf"\item Strategy: \textit{{{esc(strat['summary'])}}}")
        for r in (strat.get("report", {}) or {}).get("roofline", [])[:6]:
            if r.get("known"):
                lines.append(rf"\item {esc(r['phase'])} on {esc(r['device'])}: {esc(r['bound'])}-bound, "
                             rf"ceiling {r['ceiling_ms']:.2f} ms, achieved {r['achieved_ms']:.2f} ms "
                             rf"({100 * r['efficiency']:.0f}\% of ceiling)")
        starts = m.get("tuning_starts") or []
        if starts:
            lines.append(rf"\item Strategy search before measuring: {len(starts)} start(s), "
                         rf"{sum(s.get('seconds', 0.0) for s in starts):.1f} s in total")
        parts.append(rf"\subsection*{{{esc(e['label'])}}}" + "\n\\begin{itemize}\\setlength\\itemsep{0pt}\n" + "\n".join(lines) + "\n\\end{itemize}")
    if not parts:
        return ""
    return "\n\\section{Selected DREX strategies}\n" + "\n".join(parts)


def _size(b: Any) -> str:
    return f" ({b / 2**20:,.0f} MiB)" if b else ""


def _machine(m: Dict[str, Any]) -> str:
    cores = ""
    if m.get("cores_physical") or m.get("cores_logical"):
        cores = f" ({m.get('cores_physical') or '?'}C/{m.get('cores_logical') or '?'}T)"
    return esc(f"{m.get('cpu', '?')}{cores}" + (f", {m['os']}" if m.get("os") else ""))


def _method(cfg: Dict[str, Any]) -> str:
    parts = []
    if cfg.get("warmups") is not None and cfg.get("reps") is not None:
        parts.append(f"{cfg['warmups']} warm-up + {cfg['reps']} timed runs per workload")
    if cfg.get("cooldown_s"):
        parts.append(f"{cfg['cooldown_s']:g} s cooldown")
    parts.append("greedy decoding")
    if cfg.get("imported_from"):
        parts.append(f"imported from a {cfg['imported_from']} report")
    return esc(", ".join(parts))


def build_tex(results: Dict[str, Any]) -> str:
    mach, model, cfg = results.get("machine", {}), results.get("model", {}), results.get("config", {})
    names = workload_names(results)
    by_batch: Dict[int, List[str]] = {}
    for w in names:
        by_batch.setdefault(parse_name(w).batch, []).append(w)

    colors = "\n".join(rf"\definecolor{{c{i}}}{{HTML}}{{{c}}}" for i, c in enumerate(PALETTE))
    engines = "\n".join(
        rf"\item \textbf{{{esc(e['label'])}}} ({esc(e.get('family', ''))}{', ' + esc(e['version']) if e.get('version') else ''})"
        + (rf" -- {len(e['errors'])} workload(s) failed" if e.get("errors") else "")
        for e in results["engines"].values())
    accel = ", ".join(esc(a.get("name", "?")) for a in mach.get("accelerators", [])) or "none recorded"
    summary = summary_rows(results)
    summary_tex = ""
    if summary:
        rows = "\n".join(rf"{esc(f)} & {w} / {n} & {g:.2f}$\times$ & {mn:.2f}$\times$ \\" for f, w, n, g, mn in summary)
        summary_tex = rf"""
\section{{Summary}}
Best dreX configuration against the best configuration of each other engine, per workload.
\begin{{center}}
\begin{{tabular}}{{lrrr}}
\toprule
\textbf{{Compared with}} & \textbf{{dreX ahead}} & \textbf{{Geomean speedup}} & \textbf{{Lowest}} \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\end{{center}}"""

    sections = []
    for b in sorted(by_batch):
        ws = by_batch[b]
        charts = "".join(_chart(results, [w for w in ws if parse_name(w).kind == k], k, b) for k in KINDS)
        sections.append(rf"\section{{Batch size {b}}}" + _table(results, ws) + charts)

    return rf"""\documentclass[10pt]{{article}}
\usepackage[a4paper,margin=18mm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern,booktabs,longtable,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.17}}
\definecolor{{WinGreen}}{{HTML}}{{2A7F62}}
\definecolor{{LossRed}}{{HTML}}{{B23A48}}
{colors}
\hypersetup{{colorlinks=true,linkcolor=c0,urlcolor=c0}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{4pt}}
\begin{{document}}
{{\LARGE\bfseries {esc(results.get('title', 'DREX benchmark'))}}}\\[2pt]
{{\small {esc(results.get('created', ''))}}}

\begin{{tabular}}{{@{{}}ll@{{}}}}
Machine & {_machine(mach)} \\
Accelerators & {accel} \\
Model & {esc(model.get('name', '?'))}{_size(model.get('size_bytes'))} \\
Input sizes & {esc(', '.join(map(str, cfg.get('input_sizes', []))))} \\
Output sizes & {esc(', '.join(map(str, cfg.get('output_sizes', []))))} \\
Batch sizes & {esc(', '.join(map(str, cfg.get('batch_sizes', []))))} \\
Method & {_method(cfg)} \\
\end{{tabular}}

Rates are tokens per second over the whole batch: \texttt{{ppP}} prefill of P tokens, \texttt{{tgN}} N decode steps after a 1-token prompt,
\texttt{{pgP,N}} both together; \texttt{{@bB}} marks B sequences run together. Values are mean $\pm$ standard deviation.

\textbf{{Engines}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
{engines}
\end{{itemize}}
{summary_tex}
{''.join(sections)}
{_strategy_appendix(results)}
\end{{document}}
"""
