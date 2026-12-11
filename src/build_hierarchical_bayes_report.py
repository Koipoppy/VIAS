# -*- coding: utf-8 -*-
"""Build the hierarchical Bayesian posterior analysis report (PDF)."""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (HRFlowable, Image, KeepTogether, PageBreak,
                                Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "报告归档"
FOLDER = ARCHIVE / "10_2026-12-11_层次贝叶斯后验分析"
OUT = FOLDER / "HIERARCHICAL_BAYES_POSTERIOR_2026-12-11.pdf"
HB = ROOT / "data" / "processed" / "audio" / "audio_hierarchical_bayes.json"
SCHEMES = ROOT / "data" / "processed" / "audio" / "audio_fusion_schemes_metrics.json"

TEXT = colors.HexColor("#1A1A1A")
MUTED = colors.HexColor("#5B6770")
LIGHT = colors.HexColor("#F2F3F5")

pdfmetrics.registerFont(TTFont("SimSun", "C:/Windows/Fonts/simsun.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("SimHei", "C:/Windows/Fonts/simhei.ttf"))
registerFontFamily("SimSun", normal="SimSun", bold="SimHei")
registerFontFamily("SimHei", normal="SimHei", bold="SimHei")

title = ParagraphStyle("Title", fontName="SimHei", fontSize=17, leading=23,
                       textColor=TEXT, alignment=TA_CENTER, spaceAfter=5)
subtitle = ParagraphStyle("Sub", fontName="SimSun", fontSize=10.2, leading=15,
                          textColor=TEXT, alignment=TA_CENTER, spaceAfter=2)
meta = ParagraphStyle("Meta", fontName="SimSun", fontSize=9, leading=13,
                      textColor=MUTED, alignment=TA_CENTER)
abstract = ParagraphStyle("Abstract", fontName="SimSun", fontSize=9.2, leading=15.2,
                          textColor=TEXT, alignment=TA_JUSTIFY, wordWrap="CJK")
body = ParagraphStyle("Body", fontName="SimSun", fontSize=9.8, leading=16.4,
                      textColor=TEXT, alignment=TA_JUSTIFY, wordWrap="CJK",
                      firstLineIndent=20, spaceAfter=4)
body_ni = ParagraphStyle("BodyNI", parent=body, firstLineIndent=0)
bullet = ParagraphStyle("Bullet", parent=body, leftIndent=20, bulletIndent=9,
                        firstLineIndent=0, spaceAfter=2.5, bulletFontName="SimSun")
h2 = ParagraphStyle("H2", fontName="SimHei", fontSize=11.3, leading=15,
                    textColor=TEXT, spaceBefore=9, spaceAfter=4, keepWithNext=True)
caption = ParagraphStyle("Cap", fontName="SimSun", fontSize=8.7, leading=11.3,
                         textColor=TEXT, alignment=TA_CENTER, spaceBefore=2, spaceAfter=5)
note = ParagraphStyle("Note", fontName="SimSun", fontSize=8.3, leading=11.7,
                      textColor=MUTED, alignment=TA_LEFT, wordWrap="CJK", spaceBefore=2, spaceAfter=4)
th = ParagraphStyle("TH", fontName="SimHei", fontSize=7.9, leading=10,
                    textColor=TEXT, alignment=TA_CENTER, wordWrap="CJK")
tc = ParagraphStyle("TC", fontName="SimSun", fontSize=7.7, leading=10,
                    textColor=TEXT, alignment=TA_LEFT, wordWrap="CJK")
tcc = ParagraphStyle("TCC", parent=tc, alignment=TA_CENTER)


def fmt(v, d=3):
    return f"{v:.{d}f}"


def table(header, rows, widths, numeric=(), cap=None, font=None):
    data = [[Paragraph(str(h), th) for h in header]]
    for row in rows:
        data.append([Paragraph(str(v), tcc if j in numeric else tc) for j, v in enumerate(row)])
    t = Table(data, colWidths=widths, hAlign="CENTER", repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("LINEABOVE", (0, 0), (-1, 0), 0.7, TEXT), ("LINEBELOW", (0, 0), (-1, 0), 0.4, TEXT),
        ("LINEBELOW", (0, -1), (-1, -1), 0.7, TEXT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]))
    return KeepTogether([Paragraph(cap, caption), t, Spacer(1, 5)]) if cap else t


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    hb = json.loads(HB.read_text(encoding="utf-8"))
    schemes = json.loads(SCHEMES.read_text(encoding="utf-8"))
    h = hb["hierarchical"]; pool = hb["one_layer_pool"]
    sg = schemes["gender"]; sa = schemes["age"]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=19 * mm, rightMargin=19 * mm,
                            topMargin=17 * mm, bottomMargin=17 * mm,
                            title="层次贝叶斯后验分析", author="VIAS")
    story = []
    story.append(Paragraph("层次贝叶斯后验分析", title))
    story.append(Paragraph("现状核对 ｜ 生成式属性层 ｜ 逐模态后验/LOO/冲突", subtitle))
    story.append(Spacer(1, 2))
    story.append(Paragraph("2026 年 12 月 11 日　·　音频多模态集 232 例 / 58 演员 / test 60", meta))
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=0.6, color=TEXT, spaceAfter=7))

    story.append(Paragraph(
        f"<b>摘要</b>　先回答“现在是不是层次贝叶斯”：<b>不是完整的三层层次贝叶斯</b>。现有代码是"
        f"属性层的加权对数意见池（log P(H|E) ∝ log prior + Σ ω_i log P_i(H)），目标层是候选属性兼容打分，"
        f"没有显式的中间假设节点，也没有从混淆矩阵估计的似然。本报告按生成式层次贝叶斯重写属性层："
        f"先验用 fit 的联合 (gender, age) 分布，似然用 calib 上估计的模态混淆矩阵，得到 joint posterior；"
        f"再给出逐样本后验、熵、冲突、逐模态 LOO 与合成候选层。结果：gender Acc {fmt(h['gender']['accuracy'])}、"
        f"Brier {fmt(h['gender']['brier'], 4)}；age MAE {fmt(h['age']['mae'], 2)}、桶 Acc "
        f"{fmt(h['age']['bucket_accuracy'], 3)}。层次贝叶斯的年龄概率质量更好（Brier "
        f"{fmt(h['age_probs']['brier'], 3)} vs {fmt(pool['age_probs']['brier'], 3)}），但 MAE 不如单层 pool"
        f"（{fmt(pool['age']['mae'], 2)}）、文本（3.63）或 attention（3.37）。", abstract))
    story.append(Spacer(1, 5))

    story.append(Paragraph("1　现状核对：到底是不是层次贝叶斯", h2))
    story.append(Paragraph(
        "项目书要求的是“证据层 → 中间假设层（性别/年龄/地域/职业等）→ 目标身份层”。当前实现只到"
        "“证据 → gender/age 属性”，属性层用加权对数意见池，目标层用候选属性兼容打分；"
        "没有显式的中间假设节点、条件依赖或从验证集估计的似然。服务 docstring 曾把这种实现称为 "
        "“Hierarchical weighted-Bayes”，属于命名上的拔高；本次已同步修正文档表述。", body))
    story.append(table(
        ["项目书层次", "当前实现", "本次实验"],
        [["证据层", "EvidenceUnit + 模态后验", "text/face/audio 概率向量"],
         ["中间假设层", "直接 gender / age bucket；无中间节点", "joint (gender, age) 8 状态"],
         ["目标身份层", "候选属性兼容打分", "8 个合成属性档案（演示）"],
         ["似然", "模型后验当似然 + 规则权重", "calib 混淆矩阵 + Laplace 平滑"],
         ["冲突/权重", "TV + 规则降权", "后验熵、模态 TV、LOO KL"]],
        [30 * mm, 62 * mm, 70 * mm],
        cap="表 1　项目书层次 vs 当前实现 vs 本次实验"))

    story.append(Paragraph("2　生成式层次贝叶斯模型", h2))
    for lead, txt in [
        ("属性状态：", "G ∈ {male,female}，A ∈ {18-24,25-29,30-34,35-40}，联合 8 状态；先验 P(G,A) 取 fit 经验分布 + Laplace。"),
        ("似然：", "在 calib 上估计每个模态 gender 2×2 / age 4×4 混淆矩阵 C_m；软概率的似然为 L_g^m(G)=Σ_pred C_m[G,pred] p_m(pred)，age 同理。"),
        ("后验：", "P(G,A|E) ∝ P(G,A) Π_m L_g^m(G) L_a^m(A)；再取 gender/age marginal、MAP、熵。"),
        ("目标层：", "P(c|E) ∝ P(c) P(gender_c, age_c|E)；本次用 8 个属性档案做公式演示，不是真实身份候选。"),
    ]:
        story.append(Paragraph(f"<b>{lead}</b>{txt}", bullet, bulletText="•"))

    story.append(Paragraph("3　总体结果", h2))
    story.append(table(
        ["方法", "Gender Acc", "Gender Brier", "Age MAE", "Age 桶 Acc", "Age Brier"],
        [["层次贝叶斯（本次）", fmt(h["gender"]["accuracy"]), fmt(h["gender"]["brier"], 4),
          fmt(h["age"]["mae"], 2), fmt(h["age"]["bucket_accuracy"]), fmt(h["age_probs"]["brier"], 3)],
         ["单层加权意见池", fmt(pool["gender"]["accuracy"]), fmt(pool["gender"]["brier"], 4),
          fmt(pool["age"]["mae"], 2), fmt(pool["age"]["bucket_accuracy"]), fmt(pool["age_probs"]["brier"], 3)],
         ["文本单模态", fmt(sg["text"]["test"]["accuracy"]), "0.133",
          fmt(sa["single_text"]["test"]["mae"], 2), fmt(sa["single_text"]["test"]["bucket_accuracy"]), "—"],
         ["Late text+face", fmt(sg["late_text_face"]["test"]["accuracy"]), "0.064",
          fmt(sa["late_text_face"]["test"]["mae"], 2), fmt(sa["late_text_face"]["test"]["bucket_accuracy"]), "—"],
         ["Attention fusion", "—", "—", fmt(sa["attention"]["test"]["mae"], 2),
          fmt(sa["attention"]["test"]["bucket_accuracy"]), "—"]],
        [42 * mm, 23 * mm, 24 * mm, 22 * mm, 24 * mm, 23 * mm],
        numeric=(1, 2, 3, 4, 5),
        cap="表 2　后验/融合指标（test n=60；Brier 越小越好）"))
    story.append(Paragraph(
        "层次贝叶斯把 gender 的 Brier 从 0.0128 降到 0.0072，年龄概率质量也更好（Brier 0.697 vs 0.717，"
        "Log loss 1.288 vs 1.484）；但年龄 MAE/桶准确率不如单层 pool、文本和 attention。"
        "“更像贝叶斯”改善的是概率质量，不是年龄点预测。", body))
    if (FOLDER / "bayes_overall.png").exists():
        story.append(KeepTogether([Image(str(FOLDER / "bayes_overall.png"),
                                         width=160 * mm, height=160 * mm * 0.36),
                                   Paragraph("图 1　层次贝叶斯 vs 单层 pool / 单模态 / late / attention", caption)]))

    story.append(PageBreak())
    story.append(Paragraph("4　具体的后验概率", h2))
    rows = []
    for e in hb["examples"]:
        ages = "/".join(f"{e[f'p_age_{b}']:.2f}" for b in ["18-24", "25-29", "30-34", "35-40"])
        loo = e["loo_kl"]
        cid = e["case_id"].replace("A-", "").replace("_NEU_XX", "")
        rows.append([cid, f"{e['true_gender'][0].upper()}/{e['true_age']}",
                     f"{e['p_female']:.3f}", ages, e["age_pred"],
                     f"{e['entropy']:.3f}", f"{e['conflict_tv']:.3f}",
                     f"{loo['text']:.2f}/{loo['face']:.2f}/{loo['audio']:.2f}"])
    story.append(table(
        ["case", "真实", "P(F)", "年龄后验 18/25/30/35", "MAP", "熵", "冲突", "LOO t/f/a"],
        rows, [21 * mm, 12 * mm, 14 * mm, 36 * mm, 13 * mm, 15 * mm, 15 * mm, 28 * mm],
        numeric=(2, 4, 5, 6),
        cap="表 3　test 中 5 个例子的后验（年龄后验按 18-24/25-29/30-34/35-40 顺序）"))
    story.append(Paragraph(
        "典型现象：1007_ITH 真实 35-40，但 18-24 后验最高（0.378），35-40 只有 0.141；音频 LOO KL 0.846，"
        "说明音频主导却把年龄拉错。1009_IEO 的年龄后验很平（18-24 0.452 / 25-29 0.279），冲突 TV 0.696。"
        "1005_DFA 真实 25-29，后验把 30-34 排第一（0.511）。性别后验通常很尖，年龄后验经常跨桶。", body))
    if (FOLDER / "bayes_examples.png").exists():
        story.append(KeepTogether([Image(str(FOLDER / "bayes_examples.png"),
                                         width=170 * mm, height=170 * mm * 0.36),
                                   Paragraph("图 2　三个例子的 gender/age 后验", caption)]))

    story.append(Paragraph("5　逐模态贡献、冲突与可靠性", h2))
    loo = hb["loo"]
    story.append(table(
        ["去掉的模态", "平均 KL", "真实联合概率变化"],
        [["text", fmt(loo["text"]["mean_kl"]), f"{loo['text']['mean_delta_true_joint']:+.3f}"],
         ["face", fmt(loo["face"]["mean_kl"]), f"{loo['face']['mean_delta_true_joint']:+.3f}"],
         ["audio", fmt(loo["audio"]["mean_kl"]), f"{loo['audio']['mean_delta_true_joint']:+.3f}"]],
        [50 * mm, 30 * mm, 40 * mm], numeric=(1, 2),
        cap="表 4　逐模态 LOO：去掉该模态后重算后验，与全后验的 KL"))
    cf = hb["conflict"]
    story.append(Paragraph(
        f"音频主导后验（KL {loo['audio']['mean_kl']:.3f}），人脸次之（{loo['face']['mean_kl']:.3f}），"
        f"文本最小（{loo['text']['mean_kl']:.3f}）。高冲突组年龄错误率 {cf['age_error_high_conflict']:.3f}，"
        f"低冲突组 {cf['age_error_low_conflict']:.3f}；熵与错误相关 {cf['entropy_error_corr']:.3f}。"
        "方向对，但 60 条 test 下不显著。", body))
    if (FOLDER / "bayes_confusions.png").exists():
        story.append(KeepTogether([Image(str(FOLDER / "bayes_confusions.png"),
                                         width=165 * mm, height=165 * mm * 0.60),
                                   Paragraph("图 3　三个模态的 gender/age 混淆矩阵（calib 估计）", caption)]))
    story.append(Paragraph(
        "混淆矩阵本身很能说明问题：text 的 female recall 只有 0.59；face 的 female recall 只有 0.15（大量女性被判成男性）；"
        "audio 的 gender 接近完美，但 age 的 35-40 有 0.42 被判成 18-24。年龄证据本身噪声很大。", body))

    story.append(Paragraph("6　目标身份层：合成属性候选演示", h2))
    c = hb["candidate_layer"]
    story.append(Paragraph(
        f"用 8 个属性档案（male/female × 四段年龄）做候选，等先验，P(c|E) ∝ P(c)P(gender_c, age_c|E)。"
        f"test 60 例：Top-1 {c['top1']:.3f}，Top-3 {c['top3']:.3f}，真实档案平均排名 {c['mean_true_rank']:.2f}。"
        "这只是公式演示，不是真实身份识别；真实目标层需要候选人脸/姓名/关系/行为证据。", body))
    rows = []
    for demo in hb["candidate_demo"][:3]:
        top = " / ".join(f"{r['candidate_id']} {r['probability']:.3f}" for r in demo["ranking"][:2])
        rows.append([demo["case_id"].replace("A-", ""), demo["true_profile"], top])
    story.append(table(["case", "真实档案", "Top-2 候选"], rows,
                       [45 * mm, 40 * mm, 80 * mm],
                       cap="表 5　候选层后验示例（合成属性档案，不是真实身份）"))

    story.append(Paragraph("7　结论与建议", h2))
    for lead, txt in [
        ("表述要改：", "当前不是完整层次贝叶斯；是属性层加权对数意见池 + 候选属性兼容打分。"),
        ("本次补了什么：", "生成式属性层（先验 + 混淆矩阵似然 + joint posterior）、熵/冲突/LOO、合成候选层。"),
        ("精度没有赢：", "age MAE 3.93 不如 pool 3.67、文本 3.63、attention 3.37；但概率质量（Brier/Log loss）更好。"),
        ("贡献很清楚：", "audio >> face > text；文本合成跨语言证据几乎不贡献。"),
        ("下一步：", "更大 calib 估计软似然；真实候选证据；把 posterior/entropy/LOO 接进服务；真实案件验证。"),
    ]:
        story.append(Paragraph(f"<b>{lead}</b>{txt}", bullet, bulletText="•"))

    story.append(Paragraph("8　局限与复现", h2))
    for txt in [
        "CREMA-D 表演语音、固定台词、20–40 岁；文本是中文 SMP 合成配对，音频英文，不是同一人。",
        "test 60 段/15 演员；混淆矩阵、后验、LOO 方差大；calib 同时用于早停/校准，存在轻度乐观。",
        "候选层是 8 个属性档案，不是真实身份；不能当身份准确率。",
    ]:
        story.append(Paragraph(txt, bullet, bulletText="•"))
    for line in [
        "python src/audio_hierarchical_bayes.py",
        "python src/make_hierarchical_bayes_figures.py",
        "python src/build_hierarchical_bayes_report.py",
    ]:
        story.append(Paragraph(line, body_ni))

    doc.build(story)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
