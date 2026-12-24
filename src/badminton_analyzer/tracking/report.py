"""Markdown results tables for tracker evaluations (overall, per match, and where each score came from)."""
from collections import defaultdict
from pathlib import Path

from badminton_analyzer.tracking.evaluate import Counts, scores

START, END = "<!-- results:start -->", "<!-- results:end -->"
TEMPLATE = f"""# Shuttle Tracking Results

{START}
{END}

## Notes
"""
COLUMNS = ("tp", "fp1", "fp2", "fn", "tn")


def per_match(summary: dict) -> dict[str, dict]:
    """Counts and scores per match, summed over that match's rallies."""
    totals: dict[str, Counts] = defaultdict(Counts)
    for rally in summary["per_rally"]:
        totals[rally["match"]] = totals[rally["match"]] + Counts(**rally["counts"])
    return {match: {"counts": c.__dict__.copy(), **scores(c)} for match, c in sorted(totals.items())}


def _provenance(summary: dict) -> str:
    p = summary.get("provenance") or {}
    hashes = ", ".join(f"{k} {v[:8]}" for k, v in (p.get("weights_sha256") or {}).items()) or "no weights file"
    parts = [f"scored {p.get('scored', '?')}", f"weights sha256 {hashes}"]
    if p.get("git_sha"):
        parts.append(f"code {p['git_sha'][:7]}")
    return f"- `{summary['tracker']}` on `{summary['split']}`: " + "; ".join(parts)


def render(summaries: list[dict], splits: list[str]) -> str:
    lines = []
    for split in splits:
        rows = sorted((s for s in summaries if s["split"] == split), key=lambda s: -s["f1"])
        lines += [f"### {split}", "",
                  "| tracker | precision | recall | F1 | accuracy | TP | FP1 | FP2 | FN | TN | frames | fps |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for s in rows:
            c = s["counts"]
            lines.append(f"| {s['tracker']} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | "
                         f"{s['accuracy']:.3f} | {c['tp']} | {c['fp1']} | {c['fp2']} | {c['fn']} | {c['tn']} | "
                         f"{s['frames']} | {s['fps']:.1f} |")
        if rows:
            matches = {s["tracker"]: per_match(s) for s in rows}
            match_ids = sorted({m for per in matches.values() for m in per})
            lines += ["", f"Per match ({split}): F1, with wrong-place detections (FP1) in brackets.", "",
                      "| match | " + " | ".join(s["tracker"] for s in rows) + " |",
                      "| --- |" + " --- |" * len(rows)]
            for m in match_ids:
                cells = []
                for s in rows:
                    r = matches[s["tracker"]].get(m)
                    cells.append(f"{r['f1']:.3f} ({r['counts']['fp1']})" if r else "-")
                lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    shown = sorted((s for s in summaries if s["split"] in splits), key=lambda s: (s["tracker"], s["split"]))
    if shown:
        lines += ["Where these scores came from:", ""]
        lines += [_provenance(s) for s in shown]
        lines.append("")
    return "\n".join(lines)


def write_results(out: Path, block: str, template: str = TEMPLATE) -> None:
    """Replace the text between the results markers; anything outside them (analysis, notes) is kept."""
    out = Path(out)
    text = out.read_text(encoding="utf-8") if out.exists() else template
    if START not in text or END not in text:
        text = template + "\n" + text
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"{head}{START}\n{block}\n{END}{tail}", encoding="utf-8")
