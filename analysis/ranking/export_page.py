"""Write the ranking page's data files: results/ranking/page/<name>.json as {rows, meta}.

    ~/miniconda3/envs/fraud-fl/bin/python analysis/ranking/export_page.py

Reads only results/ranking/*.csv|json (written by rank_models.py). Each file carries
the code that made its numbers, read from disk, so a reader can check it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "results/ranking"
OUT = IN / "page"
CODE = [ROOT / "analysis/ranking/rank_models.py"]


def clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def rows(df: pd.DataFrame) -> list[dict]:
    return [{k: clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def write(name: str, df: pd.DataFrame, inputs: str, extra_code=()):
    meta = [{"label": p.relative_to(ROOT).as_posix(), "value": p.read_text(), "type": "code", "lang": "python"}
            for p in [*CODE, *extra_code]]
    meta.append({"label": "Input", "value": inputs})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows(df), "meta": meta}, ensure_ascii=False))
    print(f"{name}: {len(df)} rows")


def main():
    S = pd.read_csv(IN / "rank_summary.csv")
    S.insert(0, "id", S.scope + "|" + S.entry)
    write("summary", S, "results/seeds/_bundle/metrics_long.csv (960 ok rows) via results/ranking/rank_summary.csv")

    write("scorecard", pd.read_csv(IN / "predictions_scorecard.csv"),
          "results/ranking/rank_summary.csv, friedman_nemenyi.json, gbm_worst_case_flags.csv; rules in docs/predictions-ranking.md")

    write("arms", pd.read_csv(IN / "arm_mean_ranks.csv"), "results/ranking/rank_summary.csv, scopes B_none, B_smote, B")

    br = pd.read_csv(IN / "block_ranks.csv")
    br = br[br.scope == "A"].drop(columns="scope")
    br.insert(0, "id", br.block + "|" + br.entry)
    write("blockranks", br, "results/ranking/block_ranks.csv, scope A (all 16 blocks)")

    f = json.loads((IN / "friedman_nemenyi.json").read_text())
    fr = [{"scope": s, "N": f[s]["N"], "k": f[s]["k"], "chi2_F": f[s]["chi2_F"], "p_chi2": f[s]["p_chi2"],
           "F_ID": f[s]["F_ID"], "df1": f[s]["df1"], "df2": f[s]["df2"], "p_F": f[s]["p_F"],
           "q_alpha": f[s]["q_alpha"], "CD": f[s]["CD"], "rejects": f[s]["rejects_at_alpha"], "note": f[s]["note"]}
          for s in ("A", "B")]
    write("friedman", pd.DataFrame(fr), "results/ranking/friedman_nemenyi.json")

    p = pd.read_csv(IN / "wilcoxon_holm_pairs.csv")
    p.insert(0, "id", p.scope + "|" + p.a + "|" + p.b)
    write("pairs", p, "results/ranking/wilcoxon_holm_pairs.csv (seed-mean AUPRC per block)")

    write("groups", pd.read_csv(IN / "within_block_groups.csv"),
          "results/ranking/within_block_groups.csv (paired Wilcoxon over 10 seeds per block, Holm over 15 pairs)")

    l = pd.read_csv(IN / "lodo_ranks.csv")
    l.insert(0, "id", l.scope + "|" + l.dropped + "|" + l.entry)
    write("lodo", l, "results/ranking/lodo_ranks.csv")

    fl = pd.read_csv(IN / "sensitivity_flips.csv")
    order = fl[fl.level == "mean_rank_order"].drop(columns=["level", "block", "entry", "rank_10seed", "rank_variant"])
    order.insert(0, "id", order.scope + "|" + order.variant)
    order["discordant_pairs"] = order.discordant_pairs.fillna("")
    write("sensitivity", order, "results/ranking/sensitivity_flips.csv (mean-rank order)")
    blk = fl[fl.level == "block"][["block", "entry", "rank_10seed", "rank_variant", "kendall_tau"]]
    blk.insert(0, "id", blk.block + "|" + blk.entry)
    write("flips42", blk, "results/ranking/sensitivity_flips.csv (scope A, seed 42 vs 10-seed mean, per block)")

    g = pd.read_csv(IN / "gbm_worst_case_flags.csv")
    g.insert(0, "id", g.scope + "|" + g.kind + "|" + g.block)
    write("gbmflags", g, "results/ranking/gbm_worst_case_flags.csv; n_iter from results/seeds/seed<N>/clean_summary.csv; "
          "p = 1.0 counts from results/ranking/gbm_saturation_replay.csv and analysis/10seeds/cache/ulb_gbm_*.csv",
          extra_code=[ROOT / "analysis/ranking/gbm_saturation.py"])


if __name__ == "__main__":
    main()
