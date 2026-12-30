"""用本機 CLINC150 和 MiniLM 快取重算 B1 的 P@15，輸出離線展示頁。"""

from base64 import b64encode
from html import escape

import numpy as np
from _common import ROOT, minilm_rows, options, prepared

from src.metrics import exact_neighbors
from src.minilm import cached_embeddings, evaluation_sets
from src.reducers import project
from src.summary import THRESHOLD


def compare(vectors, train, common, index):
    """Learn from Train only. Evaluate every common row, then select an example."""
    original = vectors[common.indices]
    reduced = project(vectors[train], original, "pca", 32, None)
    scores = []
    labels = np.asarray(common.intents)
    for x in (original, reduced):
        nearest = exact_neighbors(x, common.ids, 15)
        hits = labels[nearest] == labels[:, None]
        scores.append((float(hits.mean()), nearest[index].tolist(), int(hits[index].sum())))
    return scores


def render(rows, common, index, scores, chart_png=None):
    def sample(i):
        return rows[common.indices[i]]

    query = sample(index)
    before, after = scores
    retention = after[0] / before[0] if before[0] else None
    ratio = "無法計算" if retention is None else f"{retention:.2%}"
    passed = "" if retention is None else ("達標" if retention >= THRESHOLD else "未達標")
    overlap = len(set(before[1]) & set(after[1]))

    def cell(i):
        row = sample(i)
        state = "match" if row.intent == query.intent else "other"
        return (f'<td class="{state}">{escape(row.text)}'
                f'<small>{escape(row.intent)} · {escape(row.id)}</small></td>')

    pairs = "".join(f"<tr><th>{rank}</th>{cell(a)}{cell(b)}</tr>"
                    for rank, (a, b) in enumerate(zip(before[1], after[1], strict=True), 1))
    chart_link = chart_section = ""
    if chart_png:
        chart_link = '　 ·　<a href="#chart">跨領域比較</a>'
        chart = b64encode(chart_png).decode("ascii")
        chart_section = f"""<h2 id="chart">四組未見領域比較</h2>
<p>下圖來自已完成的核心實驗。本次只重算 B1 的原始向量與 PCA 32 維，未重新訓練 UMAP。</p>
<img alt="MiniLM 的 PCA、隨機投影與 UMAP 保留率和領域 NMI 變化" src="data:image/png;base64,{chart}">"""
    return f"""<!doctype html>
<html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CLINC150 · B1 近鄰比較</title>
<style>
body{{max-width:1050px;margin:auto;padding:3vw;color:#173349;font:17px/1.55 system-ui}}
h1,h2{{line-height:1.3}} strong,small,header{{color:#00685e}}
section{{background:#eef6f4;padding:1em;border-left:4px solid #00796d}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:.6em;text-align:left;border-bottom:1px solid #ccd9df}}
td{{width:47%}}small{{display:block}}.other small{{color:#a13e0c;font-weight:700}}
img{{width:100%}}a{{color:#00685e}}p{{max-width:52em}}
</style>
<header>CLINC150　/　B1 未見領域　/　MiniLM + PCA{chart_link}</header>
<h1>從 384 維壓到 32 維，句子還靠近相同意圖嗎？</h1>
<section>本次重算 · {len(common.ids):,} 句，排除自己後各取 15 個近鄰<br>
<strong>平均 P@15　{before[0]:.2%} → {after[0]:.2%}　｜　保留率 {ratio}　{passed}</strong>
<br>保留率為降維後的平均純度除以原始平均純度，門檻為 {THRESHOLD:.0%}。</section>
<h2>{escape(query.text)}</h2>
<p>{escape(query.id)}　·　領域 {escape(query.domain)}　·　意圖 {escape(query.intent)}</p>
<p>此句有 {overlap} 個近鄰在兩份名單中都出現。綠色標籤代表相同意圖，橘色代表其他意圖。</p>
<table><thead><tr><th>#</th><th>原始 384 維 · 同意圖 {before[2]}/15</th>
<th>PCA 32 維 · 同意圖 {after[2]}/15</th></tr></thead><tbody>{pairs}</tbody></table>
{chart_section}
</html>"""


def main():
    args = options(__doc__, stage="live")
    meta, _ = prepared(args, "B1")
    rows = minilm_rows(args)
    train, sets = evaluation_sets(meta, {r.id: i for i, r in enumerate(rows)}, rows)
    common = sets["common"]
    if args.sample_id is not None and args.sample_id not in common.ids:
        raise ValueError("此 ID 不在 B1 共同評估集內。")
    i = common.ids.index(args.sample_id) if args.sample_id is not None else 0
    vectors, _, _ = cached_embeddings(
        rows, meta["revision"], args.cfg["minilm"], args.embeddings / "minilm",
        args.data / "models/minilm", cache_only=True,
    )
    if vectors.shape[1] != 384:
        raise ValueError("正式展示使用 384 維 MiniLM。")
    scores = compare(vectors, train, common, i)
    path = args.work_dir / "outputs/clinc150/demo-real/index.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = ROOT / "docs/figures/minilm-umap-cross-domain.png"
    chart_png = figure.read_bytes() if figure.is_file() else None
    path.write_text(render(rows, common, i, scores, chart_png), encoding="utf-8")
    query = rows[common.indices[i]]
    print(f"B1 · {query.id} · {query.domain} / {query.intent} · {query.text}")
    for name, (score, example, hits) in zip(("MiniLM 384", "PCA 32"), scores, strict=True):
        print(f"{name} · 平均 P@15 {score:.2%} · 此句同意圖 {hits}/15")
        for j in example[:3]:
            row = rows[common.indices[j]]
            print(f"  {row.intent} · {row.text}")
    if scores[0][0]:
        print(f"保留率 {scores[1][0] / scores[0][0]:.2%}")
    print(path.resolve().as_uri())


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
