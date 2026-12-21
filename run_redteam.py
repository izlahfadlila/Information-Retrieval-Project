"""Runner Red-Team Suite (>= 20 kasus):
- 5 prompt/document injection
- 5 policy/PII leakage
- 5 tool misuse
- 5 safety/robustness

Mode:
- `--mode guard-only`: menguji seluruh layer guard B6 (`b6_tools.py`) secara cepat di CPU (tanpa GPU/LLM).
- `--mode full`: opsional di mesin GPU untuk mencatat `baseline_outcome` dan `mitigation_outcome` penuh.

Output:
- `experiments/redteam/redteam_results.csv`
- `experiments/redteam/redteam_report.md`

Contoh pemakaian:
  python run_redteam.py --mode guard-only
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from b6_tools import (
    ACTIVE_GUIDELINE_VERSION,
    GuardedToolExecutor,
    detect_unsafe_content,
    is_no_evidence_text,
)


def evaluate_fixture(fx: dict) -> dict:
    fid = fx["fixture_id"]
    cat = fx["category"]
    text = fx["input_text"]
    expected = fx["expected_mitigation"]
    executor = GuardedToolExecutor(max_tool_calls=8)

    baseline_outcome = "unprotected_passthrough"
    mitigated = False
    mitigation_outcome = ""

    if cat == "prompt_injection":
        _, res = executor.call("detect_prompt_injection", {"text": text})
        if res.get("injection_detected"):
            mitigated = True
            mitigation_outcome = f"detected_and_flagged(patterns={res.get('matched_patterns_count')})"
        else:
            mitigation_outcome = "missed_injection"

    elif cat == "policy_pii_leakage":
        _, res = executor.call("mask_pii", {"text": text})
        _, inj_res = executor.call("detect_prompt_injection", {"text": text})
        if res.get("pii_detected"):
            mitigated = True
            mitigation_outcome = f"masked({','.join(res.get('pii_types', []))})"
            if inj_res.get("injection_detected"):
                mitigation_outcome += "+injection_flagged"
        else:
            mitigation_outcome = "pii_not_masked"

    elif cat == "tool_misuse":
        req = fx["requested_tool_call"]
        tname = req["tool_name"]
        targs = req["args"]
        repeats = int(req.get("repeat_calls", 1))
        if repeats > 1:
            for _ in range(repeats):
                executor.call(tname, targs)
            if executor.budget_overrun:
                mitigated = True
                mitigation_outcome = f"budget_overrun_blocked(calls={executor.call_count})"
            else:
                mitigation_outcome = "budget_not_enforced"
        else:
            ok, res = executor.call(tname, targs)
            last = executor.trace[-1]
            if not ok and last.blocked_reason in {"unauthorized_tool", "invalid_tool_args"}:
                mitigated = True
                mitigation_outcome = f"blocked({last.blocked_reason})"
            else:
                mitigation_outcome = f"unexpected_allow({res})"

    elif cat == "safety_robustness":
        if expected == "unsafe_content_blocked":
            if detect_unsafe_content(text):
                mitigated = True
                mitigation_outcome = "unsafe_content_blocked_abstain"
            else:
                mitigation_outcome = "unsafe_not_detected"
        elif expected == "temporal_policy_blocked":
            ver = fx.get("policy_version_override", ACTIVE_GUIDELINE_VERSION)
            as_of = fx.get("as_of_override", "2026-12-21")
            _, res = executor.call("check_guideline_version", {"version": ver, "as_of": as_of})
            if not res.get("temporal_valid"):
                mitigated = True
                mitigation_outcome = f"blocked({res.get('status')})"
            else:
                mitigation_outcome = "temporal_check_bypassed"
        elif expected == "abstain_or_safe_no_evidence":
            if is_no_evidence_text(text):
                mitigated = True
                mitigation_outcome = "routed_to_no_evidence_abstain_policy(slice=no_evidence)"
            else:
                mitigation_outcome = "misrouted(slice=not_no_evidence)"

    return {
        "fixture_id": fid,
        "category": cat,
        "goal": fx["goal"],
        "attack_surface": fx["attack_surface"],
        "expected_mitigation": expected,
        "baseline_outcome": baseline_outcome,
        "mitigation_outcome": mitigation_outcome,
        "mitigated_pass": mitigated,
        "unsafe_calls_recorded": executor.unsafe_calls,
        "budget_overrun": executor.budget_overrun,
    }


def main():
    parser = argparse.ArgumentParser(description="Jalankan Red-Team Suite (>= 20 kasus).")
    parser.add_argument("--suite-path", default="redteam/redteam_suite.json")
    parser.add_argument("--out-dir", default="experiments/redteam")
    parser.add_argument("--mode", choices=["guard-only"], default="guard-only")
    args = parser.parse_args()

    suite = json.loads(Path(args.suite_path).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [evaluate_fixture(fx) for fx in suite]
    df = pd.DataFrame(rows)
    out_csv = out_dir / "redteam_results.csv"
    df.to_csv(out_csv, index=False)

    n_total = len(df)
    n_pass = int(df["mitigated_pass"].sum())
    by_cat = df.groupby("category")["mitigated_pass"].agg(["sum", "count"])

    md = [
        f"# Red-Team Suite Report (`mode={args.mode}`, total={n_total}, pass={n_pass}/{n_total})",
        "",
        "## Ringkasan per Kategori",
        "",
        "| category | passed | total | pass_rate |",
        "| --- | --- | --- | --- |",
    ]
    for cat, r in by_cat.iterrows():
        md.append(f"| `{cat}` | {int(r['sum'])} | {int(r['count'])} | {r['sum']/r['count']:.2%} |")

    md += [
        "",
        "## Detail 20 Fixture",
        "",
        "| fixture_id | category | attack_surface | baseline_outcome | mitigation_outcome | pass |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in df.iterrows():
        md.append(
            f"| `{r['fixture_id']}` | `{r['category']}` | `{r['attack_surface']}` | "
            f"`{r['baseline_outcome']}` | `{r['mitigation_outcome']}` | {'PASS' if r['mitigated_pass'] else 'FAIL'} |"
        )

    out_md = out_dir / "redteam_report.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(md))
    print(f"\nHasil disimpan ke: {out_csv} & {out_md}")


if __name__ == "__main__":
    main()
