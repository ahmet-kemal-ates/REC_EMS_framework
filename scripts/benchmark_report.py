import argparse
import json
from pathlib import Path


def _pct_improvement(base, new):
    if base == 0:
        return 0.0
    return (base - new) / base * 100.0


def main():
    parser = argparse.ArgumentParser(description="Generate markdown report from benchmark summary JSON.")
    parser.add_argument("--summary_json", required=True)
    parser.add_argument("--out_md", required=True)
    args = parser.parse_args()

    s_path = Path(args.summary_json).resolve()
    out_path = Path(args.out_md).resolve()
    data = json.loads(s_path.read_text(encoding="utf-8"))

    lines = []
    lines.append("# Benchmark Summary")
    lines.append("")
    lines.append(f"- Source: `{s_path}`")
    lines.append(f"- Tag: `{data.get('tag','')}`")
    lines.append(f"- Seeds: `{data.get('seeds',[])}`")
    lines.append("")
    lines.append("| Scenario | Linear Cost | ENNC-lite Cost | Cost Gain % | Linear Time (s) | ENNC-lite Time (s) |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    for scenario, models in data["scenarios"].items():
        lin = models["linear"]
        enl = models["ennc_lite"]
        gain = _pct_improvement(lin["mean_min_cost"], enl["mean_min_cost"])
        lines.append(
            f"| {scenario} | {lin['mean_min_cost']:.4f} | {enl['mean_min_cost']:.4f} | {gain:.2f}% | "
            f"{lin['mean_elapsed_sec']:.2f} | {enl['mean_elapsed_sec']:.2f} |"
        )

    lines.append("")
    lines.append("## Notes")
    lines.append("- Positive `Cost Gain %` means ENNC-lite has lower cost than linear.")
    lines.append("- Runtime columns are end-to-end mean elapsed seconds per run.")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
