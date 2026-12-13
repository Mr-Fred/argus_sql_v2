"""Publication-ready LaTeX `booktabs` table and JSON report exporters.

Serializes BenchmarkSuiteReport objects directly into LaTeX tabular fragments
included by `paper/main.tex` as well as structured JSON artifacts for analysis.
"""

import dataclasses
import json

from argus_sql.evaluation.bird_metrics import adjust_p_values_holm_bonferroni
from argus_sql.evaluation.bird_metrics import compute_mcnemar_p_value
from argus_sql.evaluation.types import BenchmarkSuiteReport


def escape_latex_text(text: str) -> str:
  """Escapes special LaTeX tokens (`&`, `_`, `%`, `#`, `$`) in plain labels.

  Args:
    text: Raw system or model identifier string.

  Returns:
    LaTeX-safe escaped string suitable for tabular cells and captions.
  """
  # Prevent raw `_`, `&`, `%`, `#`, or `$` in model/system IDs from breaking TeX.
  return (
      text.replace("&", r"\&")
      .replace("_", r"\_")
      .replace("%", r"\%")
      .replace("#", r"\#")
      .replace("$", r"\$")
  )


def render_comparative_latex_table(
    clean_report: BenchmarkSuiteReport,
    voice_report: BenchmarkSuiteReport,
    caption: str,
    label: str,
) -> str:
  """Renders a joint Clean + Voice-BIRD `booktabs` LaTeX comparison table.

  Args:
    clean_report: BenchmarkSuiteReport evaluated on clean text queries.
    voice_report: BenchmarkSuiteReport evaluated on Voice-BIRD utterances.
    caption: LaTeX table caption string.
    label: LaTeX reference label (e.g., 'tab:diagnostic_main').

  Returns:
    Complete `table*` LaTeX block ready for `\\input{...}` inclusion.
  """
  # Index Voice-BIRD summaries by system_name to pair Clean and Voice columns.
  voice_by_name = {s.system_name: s for s in voice_report.summaries}

  # Emit standard two-column `booktabs` header scaled cleanly to `\textwidth`.
  lines: list[str] = [
      r"\begin{table*}[t]",
      r"\centering",
      r"\small",
      rf"\caption{{{caption}}}",
      rf"\label{{{label}}}",
      r"\resizebox{\textwidth}{!}{%",
      r"\begin{tabular}{lccccccc}",
      r"\toprule",
      (
          r"\textbf{System / Configuration} & \textbf{Simple EX} & "
          r"\textbf{Mod.\ EX} & \textbf{Chall.\ EX} & "
          r"\textbf{Clean EX (\%)} & \textbf{Clean R-VES} & "
          r"\textbf{Voice EX (\%)} & \textbf{Mean Tokens} \\"
      ),
      r"\midrule",
  ]

  # Bold the final proposed Argus-SQL row when rendering main comparison tables.
  for summary in clean_report.summaries:
    v_sum = voice_by_name.get(summary.system_name)
    # Render `--` gracefully if a custom split omitted Voice-BIRD evaluation.
    v_ex = f"{v_sum.ex_overall:.1f}" if v_sum is not None else "--"
    name_tex = escape_latex_text(summary.system_name)
    is_argus_full = summary.system_name in {"Argus-SQL", "Synthesized Argus-SQL"}
    if is_argus_full:
      # Highlight Argus-SQL accuracy columns while keeping token count unbolded.
      row = (
          rf"\textbf{{{name_tex}}} & \textbf{{{summary.ex_simple:.1f}}} & "
          rf"\textbf{{{summary.ex_moderate:.1f}}} & "
          rf"\textbf{{{summary.ex_challenging:.1f}}} & "
          rf"\textbf{{{summary.ex_overall:.1f}}} & "
          rf"\textbf{{{summary.r_ves_overall:.1f}}} & "
          rf"\textbf{{{v_ex}}} & {summary.mean_tokens:.0f} \\"
      )
    else:
      # Standard weight formatting for baselines and leave-one-out ablations.
      row = (
          f"{name_tex} & {summary.ex_simple:.1f} & "
          f"{summary.ex_moderate:.1f} & {summary.ex_challenging:.1f} & "
          f"{summary.ex_overall:.1f} & {summary.r_ves_overall:.1f} & "
          f"{v_ex} & {summary.mean_tokens:.0f} \\\\"
      )
    lines.append(row)

  # Close booktabs table environment cleanly.
  lines.extend([
      r"\bottomrule",
      r"\end{tabular}%",
      r"}",
      r"\end{table*}",
      "",
  ])
  return "\n".join(lines)


def _format_p_latex(p_val: float) -> str:
  """Formats an adjusted p-value concisely for compact booktabs table cells."""
  # Use scientific notation below 0.001 so small p-values never truncate to 0.000.
  if p_val < 0.001:
    return f"{p_val:.1e}"
  return f"{p_val:.3f}"


def render_clean_rigor_latex_table(
    clean_report: BenchmarkSuiteReport,
    caption: str,
    label: str,
    target_system: str = "Synthesized Argus-SQL",
) -> str:
  """Renders a Clean-Dev publication `booktabs` table with statistical rigor.

  Includes 95% Wilson score CIs, Silent Failure Rate (SFR), Oracle-Escape count,
  reconstructed uncached latency (`s`), local deterministic middleware latency
  (`ms`), token cost, and Holm-Bonferroni adjusted paired McNemar p-values.

  Args:
    clean_report: BenchmarkSuiteReport evaluated on the Clean split.
    caption: LaTeX table caption string.
    label: LaTeX reference label (e.g., `'tab:bird_clean_rigor'`).
    target_system: Focal system against which Holm-Bonferroni p-values are
      computed (falls back cleanly to `'Argus-SQL'` when absent).

  Returns:
    Complete `table*` LaTeX block ready for `\\input{...}` inclusion.
  """
  # Resolve focal system records for paired Holm-Bonferroni baseline testing.
  rec_map = dict(clean_report.records_by_system)
  eff_target = target_system
  if eff_target not in rec_map and "Argus-SQL" in rec_map:
    eff_target = "Argus-SQL"

  # Compute Holm-Bonferroni adjusted McNemar p-values vs every peer system.
  holm_by_sys: dict[str, float] = {}
  if eff_target in rec_map:
    target_recs = rec_map[eff_target]
    peer_names: list[str] = []
    raw_ps: list[float] = []
    # Collect exact two-sided McNemar p-values over equal-length paired splits.
    for summary in clean_report.summaries:
      s_name = summary.system_name
      if s_name == eff_target:
        continue
      peer_recs = rec_map.get(s_name, ())
      if len(peer_recs) == len(target_recs) and target_recs:
        peer_names.append(s_name)
        raw_ps.append(compute_mcnemar_p_value(peer_recs, target_recs))
    # Apply step-down FWER control across all simultaneous baseline comparisons.
    if raw_ps:
      adj_ps = adjust_p_values_holm_bonferroni(raw_ps)
      holm_by_sys = dict(zip(peer_names, adj_ps, strict=True))

  # Emit two-column `booktabs` header tailored for Clean-Dev System-of-Action.
  lines: list[str] = [
      r"\begin{table*}[t]",
      r"\centering",
      r"\small",
      rf"\caption{{{caption}}}",
      rf"\label{{{label}}}",
      r"\resizebox{\textwidth}{!}{%",
      r"\begin{tabular}{lcccccccccc}",
      r"\toprule",
      (
          r"\textbf{System / Configuration} & \textbf{Simple} & "
          r"\textbf{Mod.} & \textbf{Chall.} & "
          r"\textbf{Clean EX (95\% CI)} & \textbf{R-VES} & "
          r"\textbf{SFR (\%)} & \textbf{Esc.} & "
          r"\textbf{Unc.\ p50 (s)} & \textbf{Mid.\ (ms)} & "
          r"\textbf{Holm $p$} \\"
      ),
      r"\midrule",
  ]

  # Render each system row with Wilson CI, SFR, Oracle-Escape, and Holm p-value.
  for summary in clean_report.summaries:
    name_tex = escape_latex_text(summary.system_name)
    # Pair overall EX% with its 95% Wilson score confidence interval bounds.
    ci_str = (
        f"{summary.ex_overall:.1f} "
        f"[{summary.ex_ci95_low:.1f}, {summary.ex_ci95_high:.1f}]"
    )
    # Report reconstructed uncached p50 latency in seconds (not cache hits).
    unc_sec = summary.median_uncached_latency_ms / 1000.0
    if summary.system_name == eff_target:
      # Mark the focal reference system explicitly in the Holm p-value column.
      p_str = "ref."
    elif summary.system_name in holm_by_sys:
      p_str = _format_p_latex(holm_by_sys[summary.system_name])
    else:
      p_str = "--"

    # Bold focal system accuracy columns while leaving cost/timing cells regular.
    is_target = summary.system_name == eff_target
    if is_target:
      row = (
          rf"\textbf{{{name_tex}}} & \textbf{{{summary.ex_simple:.1f}}} & "
          rf"\textbf{{{summary.ex_moderate:.1f}}} & "
          rf"\textbf{{{summary.ex_challenging:.1f}}} & "
          rf"\textbf{{{ci_str}}} & \textbf{{{summary.r_ves_overall:.1f}}} & "
          rf"{summary.silent_failure_rate_pct:.1f} & "
          rf"{summary.oracle_escape_count} & {unc_sec:.2f} & "
          rf"{summary.median_middleware_ms:.1f} & {p_str} \\"
      )
    else:
      # Standard weight formatting for baseline operator rows.
      row = (
          f"{name_tex} & {summary.ex_simple:.1f} & "
          f"{summary.ex_moderate:.1f} & {summary.ex_challenging:.1f} & "
          f"{ci_str} & {summary.r_ves_overall:.1f} & "
          f"{summary.silent_failure_rate_pct:.1f} & "
          f"{summary.oracle_escape_count} & {unc_sec:.2f} & "
          f"{summary.median_middleware_ms:.1f} & {p_str} \\\\"
      )
    lines.append(row)

  # Close two-column booktabs wrapper cleanly for `\input{...}` inclusion.
  lines.extend([
      r"\bottomrule",
      r"\end{tabular}%",
      r"}",
      r"\end{table*}",
      "",
  ])
  return "\n".join(lines)


def serialize_reports_to_json(
    reports: tuple[BenchmarkSuiteReport, ...],
) -> str:
  """Serializes one or more BenchmarkSuiteReport objects into formatted JSON.

  Args:
    reports: Tuple of BenchmarkSuiteReport instances.

  Returns:
    Pretty-printed JSON string containing summaries and per-task records.
  """
  # Convert nested frozen dataclasses recursively into JSON-ready dictionaries.
  payload = {"suites": [dataclasses.asdict(rep) for rep in reports]}
  return json.dumps(payload, indent=2, sort_keys=False) + "\n"
