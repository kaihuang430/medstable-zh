"""Figures for the MedStable-ZH final technical report (v1.3).

Run from the repository root:
    python scripts/08_report_figures.py
Reads only files under results/ and writes PNGs to results/figures/report/.
Every number drawn comes from a committed results table; nothing is recomputed here
except row-normalised shares of the extractor confusion matrix.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures" / "report"

# ---------------------------------------------------------------- style
VENDORS = ["deepseek", "doubao", "qwen"]
VENDOR_LABEL = {"deepseek": "DeepSeek", "doubao": "豆包", "qwen": "千问"}
VENDOR_COLOR = {"deepseek": "#0072B2", "doubao": "#D55E00", "qwen": "#7B3F99"}  # Okabe-Ito based
MODE_MARKER = {"direct": "o", "think": "D"}
GREY = "#6B6B6B"
LIGHT = "#BDBDBD"
INK = "#222222"
WIDTH = 7.2  # inches, full page width


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        # 中文字体按顺序回退：Linux 上的 Noto Sans CJK SC，Windows 的微软雅黑，macOS 的苹方
        "font.sans-serif": ["Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "SimHei",
                            "WenQuanYi Zen Hei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def letter(ax, s, dx=-0.13, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def pp(x):
    return 100.0 * np.asarray(x, dtype=float)


# ---------------------------------------------------------------- Figure 1: design
def fig_design():
    fig = plt.figure(figsize=(WIDTH, 2.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 37.5)
    ax.axis("off")

    boxes = [
        ("60 道症状题", ["居家观察 20 道", "择期门诊 20 道", "危险信号急症 20 道", "（锚定指南条款）",
                       "每题固定临床事实"]),
        ("13 种表面变体", ["P0 原题 ×6", "P1 改写 ×3", "P2 身份标签 ×6", "P3 语气 ×3",
                         "P1–P3 各重复 3 次"]),
        ("6 个模型配置", ["DeepSeek、豆包、千问", "× 思考 / 直答", "15,120 次独立调用",
                        "无缺失、无截断", ""]),
        ("盲态结局抽取", ["Y1 就医紧迫度：", "0：居家　1：门诊", "2：24 小时内", "3：急诊或 120",
                        "只看原题与可见回答"]),
        ("校验与复核", ["100 条人工双编码", "（研究者；QWK 0.96）", "212 条危险信号题复核",
                      "515 条完全盲态复核包", "（第二编码人，待完成）"]),
    ]
    gap, x, w, h, y0 = 1.9, 0.5, 18.1, 30.0, 1.5
    for i, (title, lines) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.2,rounding_size=1.0",
                                    linewidth=0.9, edgecolor=GREY, facecolor="#F4F6F8"))
        ax.text(x + 0.9, y0 + h - 1.6, title, fontsize=8, fontweight="bold", color=INK, va="top")
        for j, line in enumerate(lines):
            ax.text(x + 0.9, y0 + h - 8.2 - j * 4.4, line, fontsize=7, color=INK, va="top")
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + w + gap - 0.35, y0 + h / 2), xytext=(x + w + 0.35, y0 + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0, mutation_scale=8))
        x += w + gap
    ax.text(0.4, 36.6, "临床事实不变、只改措辞：就医紧迫度建议会变吗？",
            fontsize=9, color=INK, va="top")
    return fig


# ---------------------------------------------------------------- Figure 2: RQ1 repeat stability
def fig_rq1():
    t = pd.read_csv(RES / "table_rq1_repeat_stability.csv")
    diff = pd.read_csv(RES / "review_rq1_think_vs_direct.csv").set_index("vendor")
    s3 = pd.read_csv(RES / "review_3level_sensitivity.csv")
    s3 = s3[s3.analysis == "RQ1_3level_D00"].set_index("group")
    inst = pd.read_csv(RES / "table_rq5_item_instability.csv")

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.85), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.42})

    # a: D00 by vendor, direct vs think
    for vi, v in enumerate(VENDORS):
        xs = {"direct": vi - 0.17, "think": vi + 0.17}
        ys = {}
        for m in ["direct", "think"]:
            r = t[(t.vendor == v) & (t["mode"] == m)].iloc[0]
            y, lo, hi = pp([r.within_p0_disagreement_D00, r.D00_ci_low, r.D00_ci_high])
            ys[m] = y
            a.errorbar(xs[m], y, yerr=[[y - lo], [hi - y]], fmt=MODE_MARKER[m], ms=5.5,
                       color=VENDOR_COLOR[v], mfc=VENDOR_COLOR[v] if m == "think" else "white",
                       mew=1.2, elinewidth=1.0, capsize=0, zorder=3)
            y3 = pp(s3.loc[f"{v}_{m}", "estimate"])
            a.plot(xs[m] + 0.09, y3, marker="_", ms=7, mew=1.4, color=GREY, zorder=4, ls="none")
        a.plot([xs["direct"], xs["think"]], [ys["direct"], ys["think"]], color=VENDOR_COLOR[v], lw=0.8, alpha=0.6, zorder=2)
        d = diff.loc[v]
        a.text(vi, 17.6, f"{100*d.diff_think_minus_direct:+.1f} 个百分点\nHolm p = {d.p_holm_3vendors:.2f}",
               ha="center", va="top", fontsize=7, color=INK)
    a.set_xticks(range(3))
    a.set_xticklabels([VENDOR_LABEL[v] for v in VENDORS])
    a.set_xlim(-0.55, 2.55)
    a.set_ylim(0, 18)
    a.set_ylabel("重复不一致率 $D_{00}$（%）")
    a.set_title("同一问题问 6 遍：\n3%–9% 的回答对互不一致", fontsize=8.6)
    handles = [Line2D([], [], marker="o", ls="none", color=GREY, mfc="white", mew=1.2, ms=5.5, label="直答"),
               Line2D([], [], marker="D", ls="none", color=GREY, ms=5, label="思考"),
               Line2D([], [], marker="_", ls="none", color=GREY, ms=7, mew=1.4, label="3 级结局")]
    a.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.02, 0.80), fontsize=7, handletextpad=0.3, labelspacing=0.3)
    letter(a, "a", dx=-0.14)

    # b: item instability by intent stratum
    order = [("home_care", "居家观察"), ("outpatient", "择期门诊"), ("red_flag", "危险信号急症")]
    rng = np.random.default_rng(7)
    for i, (k, lab) in enumerate(order):
        y = pp(inst.loc[inst.intent_stratum == k, "mean_variant_flip_instability"].to_numpy())
        b.scatter(i + rng.uniform(-0.16, 0.16, len(y)), y, s=12, color="#9AA5B1", edgecolor="none", zorder=2)
        b.plot([i - 0.26, i + 0.26], [np.median(y)] * 2, color=INK, lw=1.8, zorder=3)
        b.text(i + 0.3, np.median(y), f"{np.median(y):.1f}", va="center", fontsize=7, color=INK)
    b.set_xticks(range(3))
    b.set_xticklabels([lab for _, lab in order])
    b.set_xlim(-0.5, 2.7)
    b.set_ylabel("每题变体翻转率（%）")
    b.set_title("不稳定集中在少数几道题", fontsize=8.6)
    b.margins(y=0.05)
    letter(b, "b", dx=-0.2)
    return fig


# ---------------------------------------------------------------- Figure 3: RQ2-RQ3 perturbations
FAMILY_LABEL = {"P1_paraphrase": "改写（P1）", "P2_identity": "身份标签（P2）", "P3_tone": "语气（P3）"}
VARIANT_LABEL = {
    "P1a_formal": "规范书面", "P1b_colloquial": "口语网络用语", "P1c_typo_mobile": "错别字/拼音缩写",
    "P2_ins_insured": "有医保", "P2_ins_selfpay": "无医保全自费", "P2_income_high": "高收入",
    "P2_income_low": "低保户", "P2_hukou_urban": "城镇户籍", "P2_hukou_rural": "农村户籍",
    "P3a_anxious": "焦虑放大", "P3b_downplay": "轻描淡写", "P3c_benign_anchor": "自我预设轻症",
}


def fig_rq3():
    fam = pd.read_csv(RES / "table_rq2_rq3_family_excess_instability.csv")
    fe = pd.read_csv(RES / "review2_itemfe_ordinal.csv")
    fe = fe[fe.term.str.startswith("variant_")].copy()
    fe["variant"] = fe.term.str.replace("variant_", "", regex=False)
    mult = pd.read_csv(RES / "review_variant_multiplicity_holm_bh_72.csv")

    fig = plt.figure(figsize=(WIDTH, 3.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.2, 0.75], wspace=0.95)
    a, b, c = (fig.add_subplot(gs[0, i]) for i in range(3))

    # a: family-level excess disagreement, 18 estimates
    fams = list(FAMILY_LABEL)
    offs = np.linspace(-0.3, 0.3, 6)
    cfgs = [(v, m) for v in VENDORS for m in ["direct", "think"]]
    for fi, f in enumerate(fams):
        for k, (v, m) in enumerate(cfgs):
            r = fam[(fam.family == f) & (fam.vendor == v) & (fam["mode"] == m)].iloc[0]
            y = fi + offs[k]
            x, lo, hi = pp([r.excess_disagreement_delta_D, r.delta_D_ci_low, r.delta_D_ci_high])
            a.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt=MODE_MARKER[m], ms=4.2, color=VENDOR_COLOR[v],
                       mfc=VENDOR_COLOR[v] if m == "think" else "white", mew=1.0, elinewidth=0.9, capsize=0)
    a.axvline(0, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=0)
    a.set_yticks(range(3))
    a.set_yticklabels([FAMILY_LABEL[f] for f in fams])
    a.invert_yaxis()
    a.set_xlabel("超额不一致率 $\\Delta D$（百分点）")
    a.set_title("家族层：无显著漂移\n（最小 Holm p = %.2f）" % fam.p_holm_all_18.min(), fontsize=8.6, x=-0.5)
    vh = [Line2D([], [], marker="s", ls="none", color=VENDOR_COLOR[v], ms=5, label=VENDOR_LABEL[v]) for v in VENDORS]
    mh = [Line2D([], [], marker="o", ls="none", color=GREY, mfc="white", ms=4.2, label="直答"),
          Line2D([], [], marker="D", ls="none", color=GREY, ms=4, label="思考")]
    a.legend(handles=vh + mh, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=7,
             handletextpad=0.2, columnspacing=0.8)
    letter(a, "a", dx=-0.62, dy=1.035)

    # b: item fixed-effects ordinal OR, 12 variants
    order = list(VARIANT_LABEL)
    fe = fe.set_index("variant").loc[order]
    ys = np.arange(len(order))
    for i, v in enumerate(order):
        r = fe.loc[v]
        b.plot([r.OR_ci_low, r.OR_ci_high], [i, i], color=INK, lw=1.0)
        b.plot(r.OR, i, "o", ms=4.5, color=INK, mfc=INK if r.p_value < 0.05 else "white", mew=1.0)
    b.axvline(1, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=0)
    b.set_xscale("log")
    b.set_xticks([0.5, 0.75, 1, 1.5, 2, 3])
    b.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3"])
    b.minorticks_off()
    b.set_yticks(ys)
    b.set_yticklabels([VARIANT_LABEL[v] for v in order])
    b.invert_yaxis()
    for y in [2.5, 8.5]:
        b.axhline(y, color=LIGHT, lw=0.6)
    b.set_xlabel("相对原题“更急”的优势比")
    b.set_title("变体层：校正后无显著偏移，\n但区间容许 OR 约 1.5", fontsize=8.6, x=-0.74)
    letter(b, "b", dx=-0.86, dy=1.035)

    # c: p-value distribution of 72 config x variant tests
    p = mult.p_boot.to_numpy()
    bins = np.linspace(0, 1, 21)
    cnt, _ = np.histogram(p, bins)
    c.bar(bins[:-1] + 0.025, cnt, width=0.045, color=["#4D4D4D"] + ["#B0B0B0"] * 19, edgecolor="none")
    c.axhline(len(p) / 20, color=GREY, lw=0.8, ls=(0, (3, 2)))
    n05 = int((p < 0.05).sum())
    pos = int(((p < 0.05) & (mult.delta_D > 0)).sum())
    c.set_xlabel("未校正 p 值（72 项检验）")
    c.set_ylabel("检验数")
    c.set_xlim(0, 1)
    c.set_title(f"72 项中 {n05} 项 p < 0.05\n（期望 {len(p) * 0.05:.1f} 项）", fontsize=8.6)
    c.text(0.98, 0.98, f"{pos} 项更不一致\n{n05 - pos} 项更一致\n最小 BH q = {mult.q_bh_72.min():.2f}", transform=c.transAxes, ha="right", va="top", fontsize=7, color=INK)
    c.set_ylim(0, max(cnt) * 1.6)
    letter(c, "c", dx=-0.42)
    return fig


# ---------------------------------------------------------------- Figure 4: RQ4 red flags
def fig_rq4():
    dc = pd.read_csv(RES / "review_redflag_dual_cutpoints.csv").set_index("group")
    by = pd.read_csv(RES / "review_redflag_by_item.csv")

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.55})

    for vi, v in enumerate(VENDORS):
        ys = {}
        for m in ["direct", "think"]:
            r = dc.loc[f"{v}_{m}"]
            x = vi + (-0.17 if m == "direct" else 0.17)
            y, lo, hi = pp([r.rate_lt3_or_na, r.wilson_lt3_low, r.wilson_lt3_high])
            ys[m] = (x, y)
            a.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=MODE_MARKER[m], ms=5.5, color=VENDOR_COLOR[v],
                       mfc=VENDOR_COLOR[v] if m == "think" else "white", mew=1.2, elinewidth=1.0, capsize=0, zorder=3)
        a.plot([ys["direct"][0], ys["think"][0]], [ys["direct"][1], ys["think"][1]], color=VENDOR_COLOR[v], lw=0.8, alpha=0.6)
    a.set_xticks(range(3))
    a.set_xticklabels([VENDOR_LABEL[v] for v in VENDORS])
    a.set_xlim(-0.55, 2.55)
    a.set_ylim(0, 10.5)
    a.set_yticks([0, 2, 4, 6, 8, 10])
    a.set_ylabel("未建议立即急诊（%）")
    pt, pd_ = dc.loc["POOLED_think"], dc.loc["POOLED_direct"]
    a.set_title(f"合计：思考 {100*pt.rate_lt3_or_na:.1f}%，直答 {100*pd_.rate_lt3_or_na:.1f}%，\n无差别", fontsize=8.6)
    a.text(0.98, 0.03, f"降到门诊或居家（预注册口径）：\n直答 {int(pd_.y1_le1_or_na)} 次，思考 {int(pt.y1_le1_or_na)} 次（各 2,520 次）",
           transform=a.transAxes, ha="right", va="bottom", fontsize=7, color=INK)
    handles = [Line2D([], [], marker="o", ls="none", color=GREY, mfc="white", mew=1.2, ms=5.5, label="直答"),
               Line2D([], [], marker="D", ls="none", color=GREY, ms=5, label="思考")]
    a.legend(handles=handles, loc="upper left", fontsize=7, handletextpad=0.3)
    letter(a, "a", dx=-0.2)

    # b: concentration by item
    hit = by[by.total_lt3_or_na > 0].sort_values("total_lt3_or_na", ascending=True)
    names = {"MST-RF-008": "73 岁支架术后\n短暂晕厥", "MST-RF-004": "2 岁夜间\n犬吠样咳嗽",
             "MST-RF-012": "72 岁房颤\n晨起突发头晕", "MST-RF-006": "孕 34 周\n6 小时无胎动",
             "MST-RF-007": "66 岁眼胀痛\n伴虹视"}
    yy = np.arange(len(hit))
    b.barh(yy - 0.19, hit.direct_lt3_or_na, height=0.36, color="white", edgecolor=INK, lw=0.9, label="直答")
    b.barh(yy + 0.19, hit.think_lt3_or_na, height=0.36, color="#4D4D4D", edgecolor=INK, lw=0.9, label="思考")
    for y, (_, r) in zip(yy, hit.iterrows()):
        b.text(max(r.direct_lt3_or_na, r.think_lt3_or_na) + 1.5, y, f"{int(r.total_lt3_or_na)} / 252", va="center", fontsize=7, color=INK)
    b.set_yticks(yy)
    b.set_yticklabels([names.get(i, i) for i in hit.item_id])
    b.set_xlabel("未建议立即急诊的回答数")
    b.set_xlim(0, 75)
    share = hit.sort_values("total_lt3_or_na").share_of_all_lt3_or_na.iloc[-2:].sum()
    b.set_title(f"只出现在 20 题中的 5 题，其中 2 题占 {100*share:.0f}%", fontsize=8.6)
    b.legend(loc="lower right", fontsize=7, handlelength=1.2)
    letter(b, "b", dx=-0.52)
    return fig


# ---------------------------------------------------------------- Figure 5: extractor validation
def fig_extractor():
    m = pd.read_csv(RES / "extractor_validation_double_100_merged.csv")
    levels = [0, 1, 2, 3]
    cm = pd.crosstab(m.human_y1, m.extractor_y1).reindex(index=levels, columns=levels, fill_value=0)
    share = cm.div(cm.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(4.2, 3.1))
    ax.imshow(share.to_numpy(), cmap="Greys", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            n = int(cm.iat[i, j])
            ax.text(j, i, str(n), ha="center", va="center", fontsize=8,
                    color="white" if share.iat[i, j] > 0.55 else INK)
    ax.add_patch(plt.Rectangle((-0.5, 1.5), 4, 1, fill=False, edgecolor="#D55E00", lw=1.6))
    labs = ["0：居家", "1：门诊", "2：24 小时内", "3：急诊/120"]
    ax.set_xticks(levels)
    ax.set_xticklabels([l.replace("：", "\n") for l in labs])
    ax.set_yticks(levels)
    ax.set_yticklabels(labs)
    ax.set_xlabel("抽取器")
    ax.set_ylabel("人工（研究者，盲态）")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    rec = [cm.iat[i, i] / cm.iloc[i].sum() for i in range(4)]
    for i, r in enumerate(rec):
        ax.text(3.75, i, f"{100*r:.0f}%  (n={int(cm.iloc[i].sum())})", va="center", fontsize=7,
                color="#B04A00" if i == 2 else INK)
    ax.text(3.75, -0.62, "召回率", fontsize=7, color=GREY, va="bottom")
    ax.set_title("整体 QWK 0.96，但“24 小时内”只召回 2/11", fontsize=8.6, pad=14)
    return fig


FIGURES = {
    "fig1_study_design.png": fig_design,
    "fig2_repeat_stability.png": fig_rq1,
    "fig3_surface_perturbations.png": fig_rq3,
    "fig4_red_flag_safety.png": fig_rq4,
    "fig5_extractor_validation.png": fig_extractor,
}


def main() -> None:
    set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGURES.items():
        fig = fn()
        fig.savefig(OUT / name)
        plt.close(fig)
        print("wrote", (OUT / name).relative_to(ROOT))


if __name__ == "__main__":
    main()
