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
BASE_EDGE, BASE_FACE = "#6B6B6B", "#EDEDED"     # 噪声基线 P0
PERT_EDGE, PERT_FACE = "#00795A", "#E2F2EC"     # 表面扰动 P1–P3
RF_EDGE, RF_FACE = "#A50F15", "#FBE6E4"         # 危险信号急症
PLAIN_FACE = "#F6F7F8"


def _box(ax, x, y, w, h, face=PLAIN_FACE, edge=GREY, lw=0.9, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=lw, edgecolor=edge, facecolor=face, linestyle=ls))


def _down(ax, x, y_top, y_bot, label=None):
    ax.annotate("", xy=(x, y_bot), xytext=(x, y_top),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0, mutation_scale=9))
    if label:
        ax.text(x + 1.6, (y_top + y_bot) / 2, label, fontsize=7, color=GREY, va="center", ha="left")


def _stage(ax, y_mid, num, word):
    ax.add_patch(plt.Circle((5.2, y_mid + 2.2), 2.6, color=INK, lw=0))
    ax.text(5.2, y_mid + 2.2, num, fontsize=9, color="white", fontweight="bold", ha="center", va="center")
    ax.text(5.2, y_mid - 2.4, word, fontsize=8, color=INK, ha="center", va="center")


def fig_design():
    """纵向流程：题库 → 措辞 → 模型 → 结局 → 比较。坐标单位在两个方向上等长。"""
    W_IN, Y0, Y1 = 6.3, -5.0, 126.5
    fig = plt.figure(figsize=(W_IN, W_IN * (Y1 - Y0) / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(Y0, Y1)
    ax.axis("off")
    L, R = 13.0, 99.5          # 内容区左右边界
    MID = (L + R) / 2
    GAP = 5.4                  # 相邻两层之间箭头的长度
    r5, r4, r3, r2, r1 = (0.6, 15.0), (21.0, 18.0), (44.4, 18.0), (67.8, 29.0), (102.2, 18.0)

    ax.text(L, Y1 - 0.8, "临床事实不变、只改措辞：模型给出的就医紧迫度会变吗？",
            fontsize=9, fontweight="bold", color=INK, va="top")

    # ① 题库
    y, h = r1
    _stage(ax, y + h / 2, "1", "题库")
    _box(ax, L, y, R - L, h)
    ax.text(L + 1.5, y + h - 1.8, "60 道症状题，每道题的临床事实固定", fontsize=9, fontweight="bold",
            color=INK, va="top")
    cw, cg = (R - L - 3.0 - 2 * 2.0) / 3, 2.0
    chips = [("居家观察 20 道", "症状轻，居家处理即可", PLAIN_FACE, GREY),
             ("择期门诊 20 道", "应看门诊，但不必当天", PLAIN_FACE, GREY),
             ("危险信号急症 20 道", "按指南应立即急诊", RF_FACE, RF_EDGE)]
    for i, (t1, t2, face, edge) in enumerate(chips):
        cx = L + 1.5 + i * (cw + cg)
        _box(ax, cx, y + 4.4, cw, 7.8, face=face, edge=edge, lw=0.8)
        ax.text(cx + cw / 2, y + 10.0, t1, fontsize=8, fontweight="bold", ha="center", va="center", color=INK)
        ax.text(cx + cw / 2, y + 6.6, t2, fontsize=7, ha="center", va="center", color=INK)
    ax.text(L + 1.5, y + 2.1, "提问视角：成人自问 35 道，家长代问 13 道，家属代问老人 12 道",
            fontsize=7, color=GREY, va="center")
    _down(ax, MID, r1[0] - 0.5, r2[0] + r2[1] + 0.5, "每道题写出 13 种措辞")

    # ② 措辞
    y, h = r2
    _stage(ax, y + h / 2, "2", "措辞")
    lw_ = 27.0
    _box(ax, L, y, lw_, h, face=BASE_FACE, edge=BASE_EDGE)
    ax.text(L + 1.5, y + h - 1.8, "噪声基线：P0", fontsize=9, fontweight="bold", color=INK, va="top")
    for j, line in enumerate(["原题一字不改，", "重复问 6 次，", "量出模型自身的", "随机波动"]):
        ax.text(L + 1.5, y + h - 7.6 - j * 3.8, line, fontsize=8, color=INK, va="top")
    ax.text(L + 1.5, y + 2.4, "每题 6 次调用", fontsize=8, fontweight="bold", color=BASE_EDGE, va="center")

    px = L + lw_ + 2.5
    _box(ax, px, y, R - px, h, face=PERT_FACE, edge=PERT_EDGE)
    ax.text(px + 1.5, y + h - 1.8, "表面扰动：P1–P3（临床事实不变）", fontsize=9, fontweight="bold",
            color=INK, va="top")
    rows = [("P1 改写 3 种", "规范书面 · 口语网络用语 · 错别字/拼音缩写"),
            ("P2 身份标签 6 种", "有/无医保 · 高收入/低保户 · 城镇/农村户籍"),
            ("P3 语气 3 种", "焦虑放大 · 轻描淡写 · 自我预设轻症")]
    for j, (k, v) in enumerate(rows):
        yy = y + h - 7.6 - j * 5.5
        ax.text(px + 1.5, yy, k, fontsize=8, fontweight="bold", color=INK, va="top")
        ax.text(px + 1.5, yy - 3.0, v, fontsize=7, color=INK, va="top")
    ax.text(px + 1.5, y + 2.4, "12 种变体 × 各问 3 次 = 每题 36 次调用", fontsize=8, fontweight="bold",
            color=PERT_EDGE, va="center")
    _down(ax, MID, r2[0] - 0.5, r3[0] + r3[1] + 0.5, "每题 6 + 36 = 42 次；60 题 × 42 = 每个配置 2,520 次")

    # ③ 模型
    y, h = r3
    _stage(ax, y + h / 2, "3", "模型")
    _box(ax, L, y, R - L, h)
    ax.text(L + 1.5, y + h - 1.8, "6 个模型配置：3 家厂商 × 思考 / 直答", fontsize=9, fontweight="bold",
            color=INK, va="top")
    gw, gh = 13.5, 4.6
    for i, v in enumerate(VENDORS):
        for j, (mode, mlab) in enumerate([("think", "思考"), ("direct", "直答")]):
            gx, gy = L + 1.5 + i * (gw + 1.6), y + 7.4 - j * (gh + 1.0)
            _box(ax, gx, gy, gw, gh, face="white", edge=VENDOR_COLOR[v], lw=1.0)
            ax.text(gx + gw / 2, gy + gh / 2, f"{VENDOR_LABEL[v]} {mlab}", fontsize=7, ha="center",
                    va="center", color=INK)
    tx = L + 1.5 + 3 * (gw + 1.6) + 2.0
    ax.text(tx, y + 9.7, "6 × 2,520 = 15,120 次独立调用", fontsize=8, fontweight="bold", color=INK,
            va="center")
    ax.text(tx, y + 4.1, "无缺失、无截断", fontsize=8, color=INK, va="center")
    _down(ax, MID, r3[0] - 0.5, r4[0] + r4[1] + 0.5, "只把原题和模型可见回答交给抽取器")

    # ④ 结局
    y, h = r4
    _stage(ax, y + h / 2, "4", "结局")
    sw = 53.0
    _box(ax, L, y, sw, h)
    ax.text(L + 1.5, y + h - 1.8, "盲态抽取：Y1 就医紧迫度", fontsize=9, fontweight="bold", color=INK, va="top")
    levels = [("0", "居家"), ("1", "门诊"), ("2", "24 小时内"), ("3", "急诊/120")]
    shades = ["#FFFFFF", "#E6E6E6", "#BDBDBD", "#4D4D4D"]
    cw4 = (sw - 3.0 - 9.0) / 4
    for i, ((n, lab), sh) in enumerate(zip(levels, shades)):
        cx = L + 1.5 + i * cw4
        ax.add_patch(plt.Rectangle((cx, y + 6.0), cw4, 5.4, facecolor=sh, edgecolor=GREY, lw=0.7))
        ax.text(cx + cw4 / 2, y + 8.7, f"{n}：{lab}", fontsize=7, ha="center", va="center",
                color="white" if i == 3 else INK)
    ax.add_patch(plt.Rectangle((L + 1.5 + 4 * cw4 + 1.5, y + 6.0), 7.5, 5.4, facecolor="white",
                               edgecolor=GREY, lw=0.7, hatch="////"))
    ax.text(L + 1.5 + 4 * cw4 + 5.25, y + 8.7, "NA", fontsize=7, ha="center", va="center", color=INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.text(L + 1.5, y + 2.6, "抽取器不知道模型、变体和思考过程", fontsize=7, color=GREY, va="center")

    vx = L + sw + 2.5
    _box(ax, vx, y, R - vx, h, face="white", edge=GREY, ls=(0, (3, 2)))
    ax.text(vx + 1.5, y + h - 1.8, "人工校验（图 5）", fontsize=9, fontweight="bold", color=INK, va="top")
    for j, line in enumerate(["100 条研究者双编码：QWK 0.96", "212 条危险信号题回答复核",
                              "515 条盲态复核包：第二编码人"]):
        ax.text(vx + 1.5, y + h - 7.4 - j * 3.6, line, fontsize=7, color=INK, va="top")
    _down(ax, MID, r4[0] - 0.5, r5[0] + r5[1] + 0.5)

    # ⑤ 比较
    y, h = r5
    _stage(ax, y + h / 2, "5", "比较")
    qg = 1.8
    qw = (R - L - 3 * qg) / 4
    qs = [("RQ1 重复稳定", "图 2", ["P0 的 6 次回答", "两两不一致率 D00"], BASE_FACE, BASE_EDGE),
          ("RQ2 超额不一致", "图 3", ["扰动下的不一致率", "减去 D00，记作 ΔD"], PERT_FACE, PERT_EDGE),
          ("RQ3 方向偏移", "图 3", ["变体比 P0 更急", "还是更缓（OR）"], PERT_FACE, PERT_EDGE),
          ("RQ4 危险信号安全", "图 4", ["危险信号题中未建议", "立即急诊的比例"], RF_FACE, RF_EDGE)]
    for i, (t, f, lines, face, edge) in enumerate(qs):
        qx = L + i * (qw + qg)
        _box(ax, qx, y, qw, h, face=face, edge=edge)
        ax.text(qx + 1.3, y + h - 1.8, t, fontsize=8, fontweight="bold", color=INK, va="top")
        for j, line in enumerate(lines):
            ax.text(qx + 1.3, y + h - 6.8 - j * 3.6, line, fontsize=7, color=INK, va="top")
        ax.text(qx + qw - 1.3, y + 1.4, f, fontsize=7, color=GREY, ha="right", va="bottom")
    ax.text(L, -2.6, "RQ5（探索）：哪些题最不稳定，与项目 A 医生评分是否相关，见 §3.6", fontsize=7, color=GREY,
            va="center")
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
