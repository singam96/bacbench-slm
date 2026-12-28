// Builds slides.pptx, the editable twin of slides.tex.
// Run:  NODE_PATH=<dir with node_modules> node make_pptx.js slides.pptx
// Figures come from img/*.png (rendered from ../paper/figures/*.pdf).
const pptxgen = require("pptxgenjs");
const path = require("path");

const OUT = process.argv[2] || "slides.pptx";
const IMG = (n) => path.join(__dirname, "img", n);

// ---------- placeholders (edit these) ----------
const CONF = "[Conference name]";
const PAPER_ID = "[Paper ID]";
const SESSION = ["Session No. [   ]", "Track: [   ]", "[Date]"];
const SHORT = "Genome-level AMR prediction from protein embeddings";
const TOTAL = 22;

// ---------- theme ----------
const C = {
  brand: "1B998B", dark: "0E5F57", amber: "E8A317", blue: "5AB4E5",
  pink: "D17BAA", orange: "D96C1B", ink: "1F2933", grey: "8A8A8A", paleBrand: "E4F3F1",
};
const HEAD = "Calibri", BODY = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.title = "Genome-level antibiotic resistance prediction in Escherichia coli";
pres.author = "Remya K, Dr. Shibily Joseph";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { rect: { x: 0, y: 0, w: 13.33, h: 1.0, fill: { color: C.brand } } },
    { rect: { x: 11.0, y: 0.15, w: 2.1, h: 0.7, fill: { color: "FFFFFF" } } },
    { text: { text: "Conference logo", options: { x: 11.0, y: 0.15, w: 2.1, h: 0.7, align: "center", valign: "middle", fontSize: 10, color: C.grey, fontFace: BODY } } },
    { rect: { x: 0, y: 7.12, w: 13.33, h: 0.38, fill: { color: C.dark } } },
    { text: { text: CONF, options: { x: 0.3, y: 7.12, w: 3.5, h: 0.38, fontSize: 10, color: "FFFFFF", valign: "middle", fontFace: BODY } } },
    { text: { text: SHORT, options: { x: 3.8, y: 7.12, w: 5.7, h: 0.38, fontSize: 10, color: "FFFFFF", align: "center", valign: "middle", fontFace: BODY } } },
    {
      placeholder: {
        options: { name: "title", type: "title", x: 0.6, y: 0.0, w: 10.2, h: 1.0, fontSize: 32, bold: true, color: "FFFFFF", fontFace: HEAD, valign: "middle", align: "left", margin: 0 },
        text: "",
      },
    },
  ],
});

let n = 0;
function content(title) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  n += 1;
  s.addText(title, { placeholder: "title" });
  s.addText(`${n} / ${TOTAL}`, { x: 10.5, y: 7.12, w: 2.6, h: 0.38, fontSize: 10, color: "FFFFFF", align: "right", valign: "middle", fontFace: BODY, margin: 0 });
  return s;
}

// bullets: array of items; item = string | [boldLead, rest] | {t, sub:true}
function bullets(items, opts = {}) {
  const size = opts.size || 20;
  const runs = [];
  items.forEach((it, i) => {
    const last = i === items.length - 1;
    const bl = { bullet: { indent: 18 }, paraSpaceAfter: opts.gap == null ? 10 : opts.gap };
    const parts = typeof it === "string" ? [["", it]] : [it];
    const [lead, rest] = parts[0];
    if (lead) {
      runs.push({ text: lead, options: { bold: true, ...bl } });
      runs.push({ text: rest, options: { breakLine: !last } });
    } else {
      runs.push({ text: rest, options: { ...bl, breakLine: !last } });
    }
  });
  return { runs, size };
}
function addBullets(s, items, box, opts = {}) {
  const { runs, size } = bullets(items, opts);
  s.addText(runs, { isTextBox: true, x: box.x, y: box.y, w: box.w, h: box.h, fontSize: size, fontFace: BODY, color: C.ink, valign: "top", margin: 0 });
}
function heading(s, text, x, y, w) {
  s.addText(text, { isTextBox: true, x, y, w, h: 0.45, fontSize: 20, bold: true, fontFace: BODY, color: C.dark, margin: 0 });
}

// ============ 1. Title ============
{
  const s = pres.addSlide();
  n += 1;
  s.background = { color: "FFFFFF" };
  const bw = 2.7, gap = 0.45, x0 = (13.33 - (4 * bw + 3 * gap)) / 2;
  for (let i = 0; i < 4; i++) {
    s.addShape(pres.ShapeType.roundRect, { x: x0 + i * (bw + gap), y: 0.4, w: bw, h: 0.95, rectRadius: 0.05, fill: { color: "FFFFFF" }, line: { color: C.grey, width: 1, dashType: "dash" } });
    s.addText("Logo", { x: x0 + i * (bw + gap), y: 0.4, w: bw, h: 0.95, align: "center", valign: "middle", fontSize: 11, color: C.grey, fontFace: BODY });
  }
  s.addText(PAPER_ID, { x: 0.8, y: 1.75, w: 11.73, h: 0.55, align: "center", fontSize: 28, bold: true, color: C.brand, fontFace: HEAD });
  s.addText("Genome-level Antibiotic Resistance Prediction in Escherichia coli from Protein Language Model Embeddings", {
    x: 1.0, y: 2.4, w: 11.33, h: 1.7, align: "center", valign: "middle", fontSize: 34, bold: true, color: "000000", fontFace: HEAD,
  });
  s.addText("Remya K\u00B9, Dr. Shibily Joseph\u00B2", { x: 0.8, y: 4.25, w: 11.73, h: 0.5, align: "center", fontSize: 22, color: C.ink, fontFace: BODY });
  s.addText("Government Engineering College, Thrissur", { x: 0.8, y: 4.8, w: 11.73, h: 0.45, align: "center", fontSize: 18, color: C.ink, fontFace: BODY });
  s.addText(SESSION.join("\n"), { x: 0.8, y: 5.5, w: 11.73, h: 1.2, align: "center", valign: "top", fontSize: 16, color: C.grey, fontFace: BODY });
  s.addNotes("Placeholders to fill in: paper ID, conference name and logos, session number, track and date.");
}

// ============ 2. Outline ============
{
  const s = content("Outline");
  addBullets(s, ["Introduction", "Related Works", "Objectives", "Data", "Methodology", "Experimental Results", "Limitations and Future Work", "Conclusion", "References"],
    { x: 0.9, y: 1.5, w: 8, h: 5.3 }, { size: 24, gap: 12 });
}

// ============ 3. Introduction ============
{
  const s = content("Introduction");
  heading(s, "Antimicrobial resistance (AMR): key points", 0.7, 1.35, 11.9);
  addBullets(s, [
    ["Problem: ", "bacteria survive drugs that used to kill them, a growing clinical threat"],
    ["Today: ", "phenotypic susceptibility tests take a day or more after culturing the isolate"],
    ["Opportunity: ", "whole-genome sequencing is increasingly routine"],
    ["Goal: ", "predict the resistance phenotype directly from the genome, so effective treatment starts sooner"],
    ["Classical approaches: ", "look up known resistance genes and mutations, or train models on gene presence/absence or k-mer features"],
  ], { x: 0.7, y: 2.0, w: 11.9, h: 4.8 }, { size: 20, gap: 12 });
}
{
  const s = content("Introduction");
  heading(s, "Why a genome is a \u201Cbag\u201D of proteins", 0.7, 1.35, 11.9);
  addBullets(s, [
    "A genome is naturally a set of proteins; the resistance label belongs to the whole genome",
    "Resistance is often driven by a tiny subset (a drug-inactivating enzyme, a mutated target) hidden among thousands of unrelated proteins",
    ["This is multiple-instance learning: ", "label on the bag, not on the instances"],
    ["Protein language models ", "(ESM-2) give each protein a dense vector learned from evolutionary-scale data"],
    ["Challenge: ", "a typical E. coli genome has about 4,700 distinct proteins; encoding all of them at every training step is too costly"],
  ], { x: 0.7, y: 2.0, w: 11.9, h: 4.8 }, { size: 20, gap: 12 });
}

// ============ 5. Related works ============
{
  const s = content("Related Works");
  addBullets(s, [
    ["Alcock et al. (2020), Feldgarden et al. (2019): ", "CARD and AMRFinder match sequences against catalogues of known resistance genes. Interpretable, but limited to what is catalogued"],
    ["Arango-Argoty et al. (2018): ", "DeepARG, deep learning to find resistance genes in metagenomes"],
    ["Moradigaravand et al. (2018): ", "predict resistance in E. coli from pan-genome content"],
    ["Nguyen et al. (2019): ", "k-mer machine learning to predict MICs in Salmonella"],
    ["Lin et al. (2023), Elnaggar et al. (2022): ", "protein language models give dense per-protein representations"],
    ["Zaheer et al. (2017), Ilse et al. (2018): ", "permutation-invariant and attention-based multiple-instance learning"],
    ["This work: ", "which head to put on top of cached protein embeddings to turn thousands of proteins into one genome-level prediction"],
  ], { x: 0.7, y: 1.35, w: 11.9, h: 5.6 }, { size: 17, gap: 8 });
}

// ============ 6. Objectives ============
{
  const s = content("Objectives");
  addBullets(s, [
    "Define a genome-level, multi-antibiotic prediction task on the E. coli subset of BacBench, with masked training for antibiotics a genome was not tested against",
    ["Make it feasible to read all proteins of a genome: ", "embed each distinct protein once (about 21x fewer sequences) on a single 22 GB GPU"],
    "Compare five aggregation heads (mean, attention, Transformer, CNN, BiLSTM) on identical embeddings, labels and split",
    "Report per-antibiotic results and show that, with cached embeddings, every head trains in minutes",
  ], { x: 0.7, y: 1.5, w: 11.9, h: 5.3 }, { size: 22, gap: 16 });
}

// ============ 7. Data ============
{
  const s = content("Data");
  heading(s, "BacBench antibiotic-resistance corpus", 0.7, 1.35, 7);
  addBullets(s, [
    "Filtered to E. coli (taxid 562): 7,211 genomes",
    ["6,055 genomes ", "with at least one label, for 37 antibiotics"],
    "Label per antibiotic: resistant, susceptible or untested",
    ["29.0 M ", "protein occurrences reduce to 1.35 M distinct sequences"],
    "About 4,758 distinct proteins per genome (max 5,818)",
    "Random split, seed 42: 5,450 train, 605 validation",
  ], { x: 0.7, y: 1.95, w: 7.3, h: 4.9 }, { size: 18, gap: 10 });
  const tiles = [["6,055", "labelled genomes", C.paleBrand, C.dark], ["37", "antibiotics", "FBEFD0", "9A6A00"], ["21x", "fewer unique proteins", "FADFCB", C.orange]];
  tiles.forEach((t, i) => {
    const y = 1.55 + i * 1.78;
    s.addShape(pres.ShapeType.roundRect, { x: 8.9, y, w: 3.7, h: 1.55, rectRadius: 0.08, fill: { color: t[2] }, line: { color: t[2] } });
    s.addText(t[0], { x: 8.9, y: y + 0.12, w: 3.7, h: 0.8, align: "center", valign: "middle", fontSize: 36, bold: true, color: t[3], fontFace: HEAD });
    s.addText(t[1], { x: 8.9, y: y + 0.9, w: 3.7, h: 0.45, align: "center", valign: "top", fontSize: 14, color: C.ink, fontFace: BODY });
  });
}
{
  const s = content("Data");
  s.addImage({ path: IMG("label_prevalence.png"), x: 0.5, y: 1.3, w: 8.4, h: 8.4 * 911 / 1451 });
  addBullets(s, [
    "Few genomes are tested against every drug, so labelled counts vary strongly",
    "Ampicillin (43.8% resistant) and tetracycline (40.3%) are best balanced",
    "Meropenem, amikacin and azithromycin have under 50 resistant genomes",
    ["Only antibiotics with 10 or more resistant validation genomes (21) ", "enter the macro averages"],
  ], { x: 9.2, y: 1.5, w: 3.8, h: 5.4 }, { size: 16, gap: 10 });
}

// ============ 9. Methodology: pipeline ============
{
  const s = content("Methodology");
  heading(s, "Pipeline: embed once, then train small heads", 0.7, 1.3, 11.9);
  const w = 8.6, h = w * 506 / 1584;
  s.addImage({ path: IMG("pipeline.png"), x: (13.33 - w) / 2, y: 1.8, w, h });
  addBullets(s, [
    "ESM-2 35M (frozen, half precision): residue vectors mean-pooled, truncated at 512 residues, one 480-d vector per protein",
    "Embedding 1.35 M sequences took about 32 minutes on one A10 GPU; the 1.3 GB matrix stays on the GPU",
    "One model predicts all 37 antibiotics; untested pairs are masked out of the loss",
  ], { x: 0.7, y: 4.95, w: 11.9, h: 2.0 }, { size: 17, gap: 8 });
}

// ============ 10. Attention head ============
{
  const s = content("Methodology");
  heading(s, "Gated attention head (multiple-instance learning)", 0.7, 1.3, 11.9);
  const boxes = [
    ["Protein embeddings", "e\u1D62 \u2208 \u211D\u2074\u2078\u2070", C.blue],
    ["Project", "LN, Linear, GELU\nh\u1D62 \u2208 \u211D\u00B9\u00B2\u2078", C.brand],
    ["Gated score per antibiotic", "a\u1D62\u2096", C.pink],
    ["Softmax over proteins", "\u03B1\u1D62\u2096", C.amber],
    ["Weighted sum, then output", "z\u2096, \u0177\u2096", C.orange],
  ];
  const bw = 2.1, gap = 0.4, x0 = (13.33 - (5 * bw + 4 * gap)) / 2;
  boxes.forEach((b, i) => {
    const x = x0 + i * (bw + gap);
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.95, w: bw, h: 1.35, rectRadius: 0.08, fill: { color: b[2] }, line: { color: b[2] } });
    s.addText([{ text: b[0], options: { bold: true, breakLine: true } }, { text: b[1], options: {} }],
      { x, y: 1.95, w: bw, h: 1.35, align: "center", valign: "middle", fontSize: 13, color: "FFFFFF", fontFace: BODY, margin: 3 });
    if (i < 4) s.addShape(pres.ShapeType.line, { x: x + bw + 0.03, y: 2.625, w: gap - 0.06, h: 0, line: { color: "7B8794", width: 2, endArrowType: "triangle" } });
  });
  s.addText([
    { text: "a\u1D62\u2096 = w\u2096\u1D40 ( tanh(V h\u1D62) \u2299 \u03C3(U h\u1D62) )", options: { breakLine: true } },
    { text: "\u03B1\u1D62\u2096 = exp(a\u1D62\u2096) / \u03A3\u2C7C exp(a\u2C7C\u2096)", options: { breakLine: true } },
    { text: "z\u2096 = \u03A3\u1D62 \u03B1\u1D62\u2096 h\u1D62", options: { breakLine: true } },
    { text: "\u0177\u2096 = \u03C3( v\u2096\u1D40 z\u2096 + b\u2096 )", options: {} },
  ], { x: 2.6, y: 3.55, w: 8.1, h: 1.9, align: "center", valign: "middle", fontSize: 20, color: C.ink, fontFace: "Cambria Math", paraSpaceAfter: 4 });
  addBullets(s, [
    "A separate attention map per antibiotic k, so different drugs can attend to different proteins",
    "20% of a genome's proteins hidden at random during training; 105,098 parameters",
  ], { x: 0.7, y: 5.75, w: 11.9, h: 1.2 }, { size: 17, gap: 6 });
}

// ============ 11. Other heads ============
{
  const s = content("Methodology");
  heading(s, "Five heads on identical embeddings", 0.7, 1.3, 11.9);
  s.addText("All heads first apply LayerNorm, Linear (480 to 128), GELU and dropout (0.2) to every protein vector.",
    { isTextBox: true, x: 0.7, y: 1.78, w: 11.9, h: 0.4, fontSize: 15, color: C.ink, fontFace: BODY, margin: 0 });
  const hd = (t, al) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: C.brand }, align: al || "left" } });
  const rows = [
    [hd("Head"), hd("Aggregation"), hd("Parameters", "right"), hd("Train time", "right")],
    ["Mean", "mean over proteins, linear read-out", "67,301", "2 min"],
    ["Attention (MIL)", "gated attention per antibiotic", "105,098", "3.5 min"],
    ["Transformer", "2-layer encoder over the set, mean+max pool", "337,509", "10 min"],
    ["1D CNN", "kernels 3/5/7/9 along the genome, mean+max pool", "496,229", "2 min"],
    ["BiLSTM", "bidirectional LSTM along the genome, mean+max pool", "346,725", "18 min"],
  ].map((r, i) => (i === 0 ? r : r.map((c, j) => ({ text: c, options: { align: j >= 2 ? "right" : "left" } }))));
  s.addTable(rows, { x: 0.7, y: 2.3, w: 11.9, colW: [2.2, 6.4, 1.7, 1.6], fontSize: 16, fontFace: BODY, color: C.ink, border: { type: "solid", pt: 0.75, color: "C9D1D9" }, rowH: 0.45, valign: "middle" });
  addBullets(s, [
    "Transformer trained on random 1,024-protein subsets; CNN and BiLSTM on contiguous 1,536-protein windows. At evaluation all heads read all proteins",
    "Reference: an end-to-end CNN encoder trained from scratch on 64 random proteins per genome",
  ], { x: 0.7, y: 5.4, w: 11.9, h: 1.6 }, { size: 16, gap: 8 });
}

// ============ 12. Training and evaluation ============
{
  const s = content("Methodology");
  heading(s, "Training", 0.7, 1.35, 5.8);
  addBullets(s, [
    "Masked binary cross-entropy over tested (genome, antibiotic) pairs",
    "Per-antibiotic positive weight w = clip(N\u207B / N\u207A, 1, 10)",
    "AdamW, lr 1e-3, weight decay 0.01",
    "Batch of 16 genomes, up to 30 epochs",
    "Early stopping (patience 8) on validation macro AUPRC",
  ], { x: 0.7, y: 1.95, w: 5.8, h: 4.9 }, { size: 18, gap: 10 });
  heading(s, "Evaluation", 7.0, 1.35, 5.6);
  addBullets(s, [
    ["AUROC and AUPRC ", "per antibiotic on its tested validation genomes"],
    "AUPRC reported alongside AUROC because most antibiotics are imbalanced",
    "Macro average over the 21 antibiotics with 10 or more resistant validation genomes",
    "Single run per head (seed 42), same split for all",
  ], { x: 7.0, y: 1.95, w: 5.6, h: 4.9 }, { size: 18, gap: 10 });
}

// ============ 13. Results table ============
{
  const s = content("Experimental Results");
  s.addText("Table I: Macro validation performance over 21 antibiotics (605 genomes)", { isTextBox: true, x: 0.7, y: 1.4, w: 11.9, h: 0.5, align: "center", fontSize: 20, bold: true, color: C.dark, fontFace: BODY, margin: 0 });
  const hd = (t, al) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: C.brand }, align: al || "left" } });
  const cell = (t, o = {}) => ({ text: t, options: o });
  const rows = [
    [hd("Head"), hd("Reads proteins as"), hd("AUROC", "center"), hd("AUPRC", "center")],
    [cell("Attention (gated MIL)"), cell("set"), cell("0.931", { bold: true, align: "center" }), cell("0.786", { align: "center" })],
    [cell("1D CNN"), cell("ordered sequence"), cell("0.925", { align: "center" }), cell("0.798", { bold: true, align: "center" })],
    [cell("Transformer"), cell("set"), cell("0.923", { align: "center" }), cell("0.772", { align: "center" })],
    [cell("BiLSTM (+10 epochs)"), cell("ordered sequence"), cell("0.912", { align: "center" }), cell("0.753", { align: "center" })],
    [cell("Mean pooling"), cell("set"), cell("0.843", { align: "center" }), cell("0.621", { align: "center" })],
    [cell("End-to-end CNN, 64 proteins/genome", { italic: true }), cell("set (sample)", { italic: true }), cell("0.593", { align: "center", italic: true }), cell("0.340", { align: "center", italic: true })],
  ];
  s.addTable(rows, { x: 1.4, y: 2.2, w: 10.5, colW: [4.4, 2.8, 1.65, 1.65], fontSize: 18, fontFace: BODY, color: C.ink, border: { type: "solid", pt: 0.75, color: "C9D1D9" }, rowH: 0.55, valign: "middle" });
  s.addText("Single run per head (seed 42). Best value per column in bold.", { isTextBox: true, x: 1.4, y: 6.35, w: 10.5, h: 0.4, fontSize: 14, color: C.grey, fontFace: BODY, margin: 0 });
}

// ============ 14. Results chart ============
{
  const s = content("Experimental Results");
  const w = 8.1, h = w * 640 / 1456;
  s.addImage({ path: IMG("macro_metrics.png"), x: 0.5, y: 2.0, w, h });
  addBullets(s, [
    ["Attention, CNN and Transformer ", "are within 0.008 AUROC and 0.026 AUPRC of each other"],
    ["Learned aggregation ", "lifts AUPRC from 0.621 (mean) to 0.786 (attention)"],
    "End-to-end baseline: 0.593 AUROC, below 0.60 for 13 of 21 antibiotics",
  ], { x: 8.95, y: 1.6, w: 4.0, h: 5.2 }, { size: 16, gap: 12 });
}

// ============ 15. Per-antibiotic ============
{
  const s = content("Experimental Results");
  const h = 5.55, w = h * 1528 / 1275;
  s.addImage({ path: IMG("per_antibiotic_heatmap.png"), x: 0.6, y: 1.3, w, h });
  heading(s, "Per-antibiotic AUROC", 7.7, 1.35, 5.2);
  addBullets(s, [
    ["Well predicted: ", "aztreonam, cefotaxime, levofloxacin, sulfisoxazole (0.97 or more for at least one head)"],
    ["Harder: ", "piperacillin-tazobactam (0.67-0.78), amoxicillin-clavulanic acid, cefoxitin, ampicillin (best 0.86-0.88)"],
    "Ampicillin has the most tested genomes yet is not among the best predicted",
    "Few-sample antibiotics (e.g. sulfamethoxazole, n = 35) are noisy; no confidence intervals computed",
  ], { x: 7.7, y: 1.9, w: 5.2, h: 5.0 }, { size: 15, gap: 8 });
}

// ============ 16. Key observations ============
{
  const s = content("Experimental Results");
  heading(s, "Key observations", 0.7, 1.35, 11.9);
  addBullets(s, [
    ["Aggregation matters. ", "On identical embeddings, learned heads reach macro AUROC above 0.90, against 0.843 for mean pooling"],
    ["Likely reason: ", "resistance determinants are a tiny fraction of about 4,700 proteins, and a mean dilutes them (not yet tested by inspecting attention weights)"],
    ["Set versus order: ", "CNN and BiLSTM (genome order) do not clearly beat attention and Transformer (set); contig order is partly an assembly artefact"],
    ["Pretrained, all proteins: ", "the gap to the end-to-end baseline (0.593 vs about 0.92) mixes pretraining, coverage of all proteins, and cost; an ablation is needed to separate them"],
    ["Cheap to compare: ", "with cached embeddings every head trains in 2-18 minutes"],
  ], { x: 0.7, y: 1.95, w: 11.9, h: 5.0 }, { size: 18, gap: 10 });
}

// ============ 17. Limitations ============
{
  const s = content("Limitations");
  addBullets(s, [
    ["Random split: ", "scores are likely optimistic for lineages unlike those in training"],
    ["Epoch chosen on the same 605 validation genomes ", "used for reporting"],
    ["Single seed: ", "the order of the three best heads is not established"],
    ["No gene presence/absence baseline yet: ", "the added value of protein embeddings is not quantified"],
    ["Rare antibiotics: ", "16 of 37, including carbapenems, have too few resistant validation genomes to be averaged"],
  ], { x: 0.7, y: 1.6, w: 11.9, h: 5.2 }, { size: 22, gap: 16 });
}

// ============ 18. Future work ============
{
  const s = content("Future Work");
  addBullets(s, [
    ["Fair evaluation: ", "lineage-aware split, independent test set, several seeds, confidence intervals"],
    ["Presence/absence baseline: ", "compare against gene-content models"],
    ["Interpretability: ", "do the proteins the attention head weighs most match known resistance genes (CARD)?"],
    ["Scale and transfer: ", "larger protein encoders and other species in the corpus"],
  ], { x: 0.7, y: 1.6, w: 11.9, h: 5.2 }, { size: 22, gap: 18 });
}

// ============ 19. Conclusion ============
{
  const s = content("Conclusion");
  addBullets(s, [
    ["Embedding each distinct protein once ", "with a pretrained protein language model makes genome-level resistance prediction over all proteins practical on one modest GPU"],
    ["Heads that learn how to aggregate proteins ", "clearly beat uniform averaging: macro AUROC 0.931 (attention) vs 0.843 (mean) over 21 antibiotics"],
    "The attention, CNN and Transformer heads cannot be separated with one run on 605 genomes; all train in minutes",
    "Results are on a random split; a lineage-aware evaluation is the next step",
  ], { x: 0.7, y: 1.5, w: 11.9, h: 4.8 }, { size: 20, gap: 14 });
  s.addText("Code and results: github.com/singam96/bacbench-slm", { isTextBox: true, x: 0.7, y: 6.4, w: 11.9, h: 0.4, fontSize: 14, color: C.grey, fontFace: "Consolas", margin: 0 });
}

// ============ 20-21. References ============
const REFS = [
  "B. P. Alcock et al., \u201CCARD 2020: antibiotic resistome surveillance with the comprehensive antibiotic resistance database,\u201D Nucleic Acids Res., vol. 48, no. D1, pp. D517\u2013D525, 2020.",
  "G. Arango-Argoty et al., \u201CDeepARG: a deep learning approach for predicting antibiotic resistance genes from metagenomic data,\u201D Microbiome, vol. 6, p. 23, 2018.",
  "J. Davis and M. Goadrich, \u201CThe relationship between precision-recall and ROC curves,\u201D in Proc. ICML, 2006.",
  "A. Elnaggar et al., \u201CProtTrans: toward understanding the language of life through self-supervised learning,\u201D IEEE TPAMI, vol. 44, no. 10, pp. 7112\u20137127, 2022.",
  "M. Feldgarden et al., \u201CValidating the AMRFinder tool and resistance gene database by using antimicrobial resistance genotype-phenotype correlations,\u201D Antimicrob. Agents Chemother., vol. 63, no. 11, e00483-19, 2019.",
  "S. Hochreiter and J. Schmidhuber, \u201CLong short-term memory,\u201D Neural Computation, vol. 9, no. 8, pp. 1735\u20131780, 1997.",
  "M. Ilse, J. Tomczak and M. Welling, \u201CAttention-based deep multiple instance learning,\u201D in Proc. ICML, PMLR 80, pp. 2127\u20132136, 2018.",
  "Z. Lin et al., \u201CEvolutionary-scale prediction of atomic-level protein structure with a language model,\u201D Science, vol. 379, no. 6637, pp. 1123\u20131130, 2023.",
  "I. Loshchilov and F. Hutter, \u201CDecoupled weight decay regularization,\u201D in Proc. ICLR, 2019.",
  "D. Moradigaravand et al., \u201CPrediction of antibiotic resistance in Escherichia coli from large-scale pan-genome data,\u201D PLoS Comput. Biol., vol. 14, no. 12, e1006258, 2018.",
  "M. Nguyen et al., \u201CUsing machine learning to predict antimicrobial MICs and associated genomic features for nontyphoidal Salmonella,\u201D J. Clin. Microbiol., vol. 57, no. 2, e01260-18, 2019.",
  "A. Vaswani et al., \u201CAttention is all you need,\u201D in Proc. NeurIPS, vol. 30, 2017.",
  "M. Zaheer et al., \u201CDeep sets,\u201D in Proc. NeurIPS, vol. 30, 2017.",
  "BacBench antibiotic-resistance protein sequences dataset, Hugging Face Datasets, macwiatrak/bacbench-antibiotic-resistance-protein-sequences.",
];
function refSlide(from, to) {
  const s = content("References");
  const runs = [];
  for (let i = from; i < to; i++) {
    runs.push({ text: `${i + 1}.  ${REFS[i]}`, options: { breakLine: i < to - 1, paraSpaceAfter: 7 } });
  }
  s.addText(runs, { isTextBox: true, x: 0.7, y: 1.35, w: 11.9, h: 5.6, fontSize: 14, color: C.ink, fontFace: BODY, valign: "top", margin: 0 });
}
refSlide(0, 7);
refSlide(7, 14);

// ============ 22. Thank you ============
{
  const s = pres.addSlide();
  n += 1;
  s.background = { color: "FFFFFF" };
  s.addText("Thank You!", { x: 0.8, y: 2.1, w: 11.73, h: 1.3, align: "center", fontSize: 60, bold: true, color: C.brand, fontFace: HEAD });
  s.addText("Questions?", { x: 0.8, y: 3.5, w: 11.73, h: 0.6, align: "center", fontSize: 26, color: C.ink, fontFace: BODY });
  s.addText("Remya K, Dr. Shibily Joseph", { x: 0.8, y: 4.6, w: 11.73, h: 0.4, align: "center", fontSize: 18, color: C.ink, fontFace: BODY });
  s.addText("Government Engineering College, Thrissur", { x: 0.8, y: 5.0, w: 11.73, h: 0.4, align: "center", fontSize: 18, color: C.ink, fontFace: BODY });
  s.addText("github.com/singam96/bacbench-slm", { x: 0.8, y: 5.5, w: 11.73, h: 0.4, align: "center", fontSize: 16, color: C.grey, fontFace: "Consolas" });
}

if (n !== TOTAL) console.warn(`WARNING: built ${n} slides but TOTAL is ${TOTAL}`);
// pptxgenjs writes one <a:pPr> per text run, so a paragraph made of a bold lead-in plus a plain
// remainder gets two (invalid, and the second one drops the bullet). Keep only the first per paragraph.
async function dedupeParagraphProps(file) {
  const JSZip = require("jszip");
  const fs = require("fs");
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const pPr = /<a:pPr\b[^>]*?(?:\/>|>[\s\S]*?<\/a:pPr>)/g;
  for (const name of Object.keys(zip.files)) {
    if (!/^ppt\/(slides|slideLayouts|slideMasters)\/[^/]+\.xml$/.test(name)) continue;
    const xml = await zip.file(name).async("string");
    const fixed = xml.replace(/<a:p>([\s\S]*?)<\/a:p>/g, (m, inner) => {
      let seen = false;
      return "<a:p>" + inner.replace(pPr, (p) => (seen ? "" : ((seen = true), p))) + "</a:p>";
    });
    if (fixed !== xml) zip.file(name, fixed);
  }
  // Re-pack without folder entries ([Content_Types].xml first), which some cloud services reject.
  const clean = new JSZip();
  const files = Object.keys(zip.files).filter((k) => !zip.files[k].dir);
  files.sort((a, b) => (a === "[Content_Types].xml" ? -1 : b === "[Content_Types].xml" ? 1 : 0));
  for (const name of files) clean.file(name, await zip.file(name).async("nodebuffer"), { createFolders: false });
  fs.writeFileSync(file, await clean.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

pres.writeFile({ fileName: OUT }).then(async (f) => {
  await dedupeParagraphProps(f);
  console.log("wrote", f, n, "slides");
});
