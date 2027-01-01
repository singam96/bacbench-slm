// NOTE: slides.pptx is now the hand-edited master (conference logos, title subtitle, department line, PowerPoint
// formatting). This script only generates the earlier, plain version of the deck; do not run it over slides.pptx.
// Builds slides.pptx, the editable twin of slides.tex.
// Run:  NODE_PATH=<dir with node_modules> node make_pptx.js slides.pptx
// Figures come from img/*.png (rendered from ../paper/figures/*.pdf).
const pptxgen = require("pptxgenjs");
const path = require("path");

const OUT = process.argv[2] || "slides.pptx";
const SUMMARY = require("../results/v2/summary/summary.json");
const FUSE_C = require("../results/v3/fusion/summary_card_logreg.json");
const FUSE3 = require("../results/v3/fusion3/summary.json");
const V3 = require("../results/v3/seeds_summary.json");
const TUNED = ["attn", "cnn", "exact", "card_logreg"];
const MAC = (k, m, f) => TUNED.includes(m) ? V3[`${k}/${f.replace("test_", "")}`].mean_sd[m][0].toFixed(3) : SUMMARY.macro[`${k}/${m}`][f][0].toFixed(3);
const IMG = (n) => path.join(__dirname, "img", n);

// ---------- placeholders (edit these) ----------
const CONF = "PESCCIMCON 2027";
const PAPER_ID = "Paper ID: 730";
const SESSION = ["Session No. [   ]", "Track: [   ]", "[Date]"];
const SHORT = "Genome-level AMR prediction from protein embeddings";
const TOTAL = 25;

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
  s.addNotes("Placeholders still to fill in: conference logos, session number, track and date.");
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
    ["Make it feasible to read all proteins of a genome: ", "embed each distinct protein once (about 21x fewer sequences) on a single 24 GB GPU"],
    ["Compare five aggregation heads ", "(mean, attention, Transformer, CNN, BiLSTM) on identical embeddings and labels with a held-out test set; the two best heads are tuned and run with 10 seeds"],
    ["Test them on a random and a lineage-aware split, ", "against gene presence/absence and CARD baselines"],
    "Check whether the attention head finds known resistance genes",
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
    "80/10/10 train/validation/test, random or lineage-aware, 10 seeds each",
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
  s.addImage({ path: IMG("label_prevalence_v2.png"), x: 0.5, y: 1.3, w: 6.6, h: 6.6 * 1040 / 1280 });
  addBullets(s, [
    "Few genomes are tested against every drug, so labelled counts vary strongly",
    "Ampicillin (43.8% resistant) and tetracycline (40.3%) are best balanced",
    "Meropenem, amikacin and azithromycin have under 50 resistant genomes",
    ["Only antibiotics with 10 or more resistant test genomes (19 to 21 per run) ", "enter the macro averages"],
  ], { x: 7.5, y: 1.5, w: 5.4, h: 5.4 }, { size: 17, gap: 12 });
}

// ============ 9. Methodology: pipeline ============
{
  const s = content("Methodology");
  heading(s, "Pipeline: embed once, then train small heads", 0.7, 1.3, 11.9);
  const w = 9.8, h = w * 506 / 1584;
  s.addImage({ path: IMG("pipeline.png"), x: (13.33 - w) / 2, y: 1.75, w, h });
  addBullets(s, [
    "ESM-2 35M (frozen, half precision): residue vectors mean-pooled, truncated at 512 residues, one 480-d vector per protein",
    "Embedding 1.35 M sequences took about an hour on one RTX A5000 GPU; the 1.3 GB matrix stays on the GPU",
    "One model predicts all 37 antibiotics; untested pairs are masked out of the loss",
  ], { x: 0.7, y: 5.0, w: 11.9, h: 2.0 }, { size: 18, gap: 8 });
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
    [hd("Head"), hd("Aggregation"), hd("Parameters", "right")],
    ["Mean", "mean over proteins, linear read-out", "67,301"],
    ["Attention (MIL)", "gated attention per antibiotic", "105,098"],
    ["Transformer", "2-layer encoder over the set, mean+max pool", "337,509"],
    ["1D CNN", "kernels 3/5/7/9 along the genome, mean+max pool", "496,229"],
    ["BiLSTM", "bidirectional LSTM along the genome, mean+max pool", "346,725"],
  ].map((r, i) => (i === 0 ? r : r.map((c, j) => ({ text: c, options: { align: j >= 2 ? "right" : "left" } }))));
  s.addTable(rows, { x: 0.7, y: 2.3, w: 11.9, colW: [2.4, 7.4, 2.1], fontSize: 16, fontFace: BODY, color: C.ink, border: { type: "solid", pt: 0.75, color: "C9D1D9" }, rowH: 0.45, valign: "middle" });
  addBullets(s, [
    "Transformer trained on random 1,024-protein subsets; CNN and BiLSTM on contiguous 1,536-protein windows. At evaluation all heads read all proteins",
    "Baselines: logistic regression on exact-protein presence/absence, on CARD genes, and an untrained CARD rule",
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
    "Batch of 16 genomes; attention and CNN: 60 epochs, tuned (attention lr 1e-3, CNN lr 3e-4); other heads: 30 epochs",
    "Early stopping on validation macro AUPRC (patience 8; 10 for the tuned heads); test scored once",
  ], { x: 0.7, y: 1.95, w: 5.8, h: 4.9 }, { size: 18, gap: 10 });
  heading(s, "Evaluation", 7.0, 1.35, 5.6);
  addBullets(s, [
    ["AUROC and AUPRC ", "per antibiotic on its tested test genomes"],
    "AUPRC reported alongside AUROC because most antibiotics are imbalanced",
    "Macro average over antibiotics with 10 or more resistant test genomes",
    "Mean and sd over 10 seeds (3 for untuned heads); paired differences per seed; bootstrap intervals",
  ], { x: 7.0, y: 1.95, w: 5.6, h: 4.9 }, { size: 18, gap: 10 });
}

// ============ 13. Results table ============
{
  const s = content("Experimental Results");
  s.addText("Table I: Macro test performance (mean over 10 seeds; † 3 seeds, 30 epochs)", { isTextBox: true, x: 0.7, y: 1.3, w: 11.9, h: 0.5, align: "center", fontSize: 20, bold: true, color: C.dark, fontFace: BODY, margin: 0 });
  const hd = (t, al, o = {}) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: C.brand }, align: al || "left", ...o } });
  const cell = (t, o = {}) => ({ text: t, options: o });
  const row = (label, m, o = {}) => [cell(label, o), ...["random", "lineage"].flatMap((k) => [cell(MAC(k, m, "test_auroc"), { align: "center", ...o }), cell(MAC(k, m, "test_auprc"), { align: "center", ...o })])];
  const rows = [
    [hd("Method"), hd("Random split", "center", { colspan: 2 }), hd("Lineage-aware split", "center", { colspan: 2 })],
    [hd(""), hd("AUROC", "center"), hd("AUPRC", "center"), hd("AUROC", "center"), hd("AUPRC", "center")],
    row("Attention (gated MIL), tuned", "attn"), row("1D CNN, tuned", "cnn"), row("Transformer †", "transformer"), row("BiLSTM †", "bilstm"), row("Mean pooling †", "mean"),
    row("Presence/absence (exact proteins)", "exact", { fill: { color: C.paleBrand }, bold: true }),
    row("CARD genes, logistic regression", "card_logreg", { fill: { color: C.paleBrand }, bold: true }),
    row("CARD rule † (no training)", "card_rule", { fill: { color: C.paleBrand } }),
  ];
  s.addTable(rows, { x: 1.2, y: 1.95, w: 10.9, colW: [4.5, 1.6, 1.6, 1.6, 1.6], fontSize: 17, fontFace: BODY, color: C.ink, border: { type: "solid", pt: 0.75, color: "C9D1D9" }, rowH: 0.46, valign: "middle" });
  s.addText("Embedding heads on top, gene-content baselines shaded. Standard deviations over seeds are 0.005 to 0.09; see the paper. † original protocol.", { isTextBox: true, x: 1.2, y: 6.75, w: 10.9, h: 0.3, fontSize: 13, color: C.grey, fontFace: BODY, margin: 0 });
}

// ============ 14. Results chart ============
{
  const s = content("Experimental Results");
  const w = 11.6, h = w * 778 / 2090;
  s.addImage({ path: IMG("macro_slide.png"), x: (13.33 - w) / 2, y: 1.15, w, h });
  addBullets(s, [
    ["Tuned attention and CNN are close to each other; ", "both trail the gene-content models"],
    ["Learned aggregation ", `beats mean pooling: AUROC ${MAC("random", "attn", "test_auroc")} vs ${MAC("random", "mean", "test_auroc")} (random)`],
    "Every head drops on the lineage-aware split",
    ["Gene content leads on both splits: ", "attention is level with CARD genes only in random-split AUROC"],
  ], { x: 0.9, y: 5.6, w: 11.5, h: 1.45 }, { size: 16, gap: 4 });
}

// ============ 15. Attention vs CARD ============
{
  const s = content("Experimental Results");
  const h = 5.3, w = h * 1280 / 920;
  s.addImage({ path: IMG("attention_vs_card.png"), x: 0.5, y: 1.25, w, h });
  heading(s, "Does attention find resistance genes?", 8.0, 1.3, 5.0);
  addBullets(s, [
    "Do the top-10 attended proteins include a CARD gene of the right drug class?",
    ["Aminoglycosides: yes. ", "gentamicin 98%, tobramycin 69%, streptomycin 65% (chance under 1%)"],
    ["Other drug classes: no. ", "0% in the top 10 for beta-lactams, tetracycline, sulfonamides, chloramphenicol"],
    "Predictions there probably use co-occurring proteins; CARD homolog models also miss point mutations",
  ], { x: 8.0, y: 1.85, w: 4.9, h: 5.1 }, { size: 15, gap: 8 });
}

// ============ Fusion ============
{
  const s = content("Experimental Results");
  heading(s, "Do the embeddings add to gene content?", 0.7, 1.25, 11.9);
  const hd = (t, al, o = {}) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: C.brand }, align: al || "left", ...o } });
  const data = [
    ["Presence/absence alone", "0.957", "0.881", "0.921", "0.795"],
    ["CARD genes alone", "0.948", "0.876", "0.923", "0.828"],
    ["Attention + CARD genes", "0.966", "0.901", "0.936", "0.835"],
    ["Presence/absence + CARD genes (no embeddings)", "0.973", "0.926", "0.950", "0.857", true],
    ["... plus attention head", "0.973", "0.925", "0.951", "0.857"]
  ];
  const rows = [
    [hd("Method (mean of 10 seeds)"), hd("Random split", "center", { colspan: 2 }), hd("Lineage-aware", "center", { colspan: 2 })],
    [hd(""), hd("AUROC", "center"), hd("AUPRC", "center"), hd("AUROC", "center"), hd("AUPRC", "center")],
    ...data.map((r) => [{ text: r[0], options: { bold: !!r[5] } }, ...r.slice(1, 5).map((v) => ({ text: v, options: { align: "center", bold: !!r[5] } }))]),
  ];
  s.addTable(rows, { x: 0.9, y: 1.8, w: 11.5, colW: [5.1, 1.6, 1.6, 1.6, 1.6], fontSize: 16, fontFace: BODY, color: C.ink, border: { type: "solid", pt: 0.75, color: "C9D1D9" }, rowH: 0.42, valign: "middle" });
  addBullets(s, [
    ["Fusing a head with a gene-content model helps ", "(+0.014 to +0.023 AUROC over CARD genes alone)"],
    ["But fusing the two gene-content models helps as much, ", "with no embeddings"],
    "Adding a head on top changes AUROC by at most +0.001 and helps in only 15 of 40 comparisons",
  ], { x: 0.9, y: 5.25, w: 11.5, h: 1.7 }, { size: 16, gap: 6 });
}

// ============ Fair-test checks (window, encoder) ============
{
  const s = content("Experimental Results");
  heading(s, "Is the Comparison Unfair to the Embeddings? Longer Window, Larger Encoder", 0.7, 1.25, 11.9);
  const hd = (t, al, o = {}) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: C.brand }, align: al || "left", ...o } });
  const D = [
    ["Attention, ESM-2 35M, 512 residues", "0.945", "0.826", "0.850", "0.692"],
    ["Attention, ESM-2 35M, 1,024 residues", "0.944", "0.817", "0.873", "0.733"],
    ["Attention, ESM-2 150M, 1,024 residues", "0.942", "0.834", "0.832", "0.709"],
    ["1D CNN, ESM-2 35M, 512 residues", "0.935", "0.798", "0.874", "0.726"],
    ["1D CNN, ESM-2 35M, 1,024 residues", "0.936", "0.795", "0.871", "0.725"],
    ["1D CNN, ESM-2 150M, 1,024 residues", "0.923", "0.765", "0.852", "0.710"],
    ["Presence/absence", "0.954", "0.872", "0.890", "0.781", "g"],
    ["CARD genes", "0.951", "0.874", "0.907", "0.819", "g"],
  ];
  const rows = [
    [hd("Head and encoder (seeds 0 to 2)"), hd("Random split", "center", { colspan: 2 }), hd("Lineage-aware", "center", { colspan: 2 })],
    [hd(""), hd("AUROC", "center"), hd("AUPRC", "center"), hd("AUROC", "center"), hd("AUPRC", "center")],
    ...D.map((r) => [{ text: r[0], options: r[5] ? { fill: { color: C.paleBrand }, bold: true } : {} }, ...r.slice(1, 5).map((v) => ({ text: v, options: { align: "center", ...(r[5] ? { fill: { color: C.paleBrand }, bold: true } : {}) } }))]),
  ];
  s.addTable(rows, { x: 0.9, y: 1.85, w: 11.5, colW: [5.1, 1.6, 1.6, 1.6, 1.6], fontSize: 14, fontFace: BODY, color: C.ink, border: { type: "solid", pt: 0.75, color: "C9D1D9" }, rowH: 0.33, valign: "middle" });
  addBullets(s, [
    ["A 1,024-residue window ", "barely moves attention on the random split; it helps only on the lineage-aware split (AUROC +0.023, AUPRC +0.041)"],
    ["ESM-2 150M does not help: ", "the CNN gets worse in every column, attention is mixed"],
    ["Tuning and a longer budget ", "lifted attention by +0.024 AUROC, but no tuned setting reaches presence/absence"],
  ], { x: 0.9, y: 5.6, w: 11.5, h: 1.45 }, { size: 15, gap: 4 });
}

// ============ Fair-test checks (unseen variants) ============
{
  const s = content("Experimental Results");
  heading(s, "Proteins Never Seen in Training: Do Embeddings Help There?", 0.7, 1.25, 11.9);
  const hd = (t, al, o = {}) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: C.brand }, align: al || "left", ...o } });
  const ce = (t, o = {}) => ({ text: t, options: { align: "center", ...o } });
  const rows = [
    [hd("Share of resistant genomes caught at 95% specificity"), hd("Familiar variant", "center", { colspan: 2 }), hd("Novel variant", "center", { colspan: 2 }), hd("Attention minus presence/absence (novel)", "center")],
    [hd(""), hd("Attention", "center"), hd("Pres./abs.", "center"), hd("Attention", "center"), hd("Pres./abs.", "center"), hd("95% interval", "center")],
    [{ text: "Random split" }, ce("82%"), ce("90%"), ce("81%"), ce("80%"), ce("+1 point (\u221211 to +14)", { bold: true })],
    [{ text: "Lineage-aware split" }, ce("72%"), ce("84%"), ce("67%"), ce("67%"), ce("0 points (\u22128 to +8)", { bold: true })],
  ];
  s.addTable(rows, { x: 0.9, y: 1.95, w: 11.5, colW: [3.4, 1.35, 1.35, 1.35, 1.35, 2.7], fontSize: 15, fontFace: BODY, color: C.ink, border: { type: "solid", pt: 0.75, color: "C9D1D9" }, rowH: 0.5, valign: "middle" });
  addBullets(s, [
    ["Novel: ", "none of the genome\u2019s resistance-gene sequences occurs in training (111 genome-antibiotic pairs in 52 genomes on the random split, 216 in 121 on the lineage-aware split)"],
    ["Where exact matching has no direct feature, ", "the attention head matches presence/absence but does not beat it"],
    ["The intervals are wide and include zero, ", "so this is a tie, not evidence that embeddings generalise better to unseen resistance proteins"],
  ], { x: 0.9, y: 4.6, w: 11.5, h: 2.4 }, { size: 17, gap: 10 });
}

// ============ 16. Key observations ============
{
  const s = content("Experimental Results");
  heading(s, "Key observations", 0.7, 1.35, 11.9);
  addBullets(s, [
    ["Aggregation matters: ", `tuned heads reach macro AUROC ${MAC("random", "cnn", "test_auroc")}-${MAC("random", "attn", "test_auroc")} against ${MAC("random", "mean", "test_auroc")} for mean pooling`],
    ["Random splits are optimistic: ", `attention falls from ${MAC("random", "attn", "test_auroc")} to ${MAC("lineage", "attn", "test_auroc")} AUROC on the lineage-aware split`],
    ["Gene content wins: ", `presence/absence reaches ${MAC("random", "exact", "test_auroc")} / ${MAC("lineage", "exact", "test_auroc")} AUROC (random / lineage); attention is behind in AUPRC in all 10 seeds`],
    ["Embeddings add nothing reliable: ", `gene-content fusion reaches ${FUSE_C["random/exact"].fused_tuned.auroc[0].toFixed(3)} / ${FUSE_C["lineage/exact"].fused_tuned.auroc[0].toFixed(3)}; adding a head does not help`],
    ["Fair-test checks: ", "tuning (+0.024 AUROC), a longer window and ESM-2 150M do not close the gap; on unseen variants heads match, not beat"],
    ["Where attention helps: ", "it ranks aminoglycoside genes at the top; for other drugs the known gene is mid-list"],
  ], { x: 0.7, y: 1.95, w: 11.9, h: 5.0 }, { size: 20, gap: 14 });
}

// ============ 17. Limitations ============
{
  const s = content("Limitations");
  addBullets(s, [
    ["Lineage-aware split is a proxy: ", "built from accessory-protein similarity, not a phylogenetic tree; seeds share genomes"],
    ["Limited tuning: ", "4 configurations for attention and CNN only; Transformer and BiLSTM not retuned"],
    ["Truncation at 512 residues: ", "42% of confident CARD hits are longer, against 19% of all proteins; 1,024 residues and ESM-2 150M tested, no clear gain"],
    ["CARD baselines ", "use homolog models only and miss resistance by point mutation"],
    ["Rare antibiotics: ", "about 17 of 37, including carbapenems, are too rare to average"],
  ], { x: 0.7, y: 1.6, w: 11.9, h: 5.2 }, { size: 24, gap: 20 });
}

// ============ 18. Future work ============
{
  const s = content("Future Work");
  addBullets(s, [
    ["Larger or fine-tuned ", "protein encoders (650M and above)"],
    ["Combine ", "embeddings with gene-content features"],
    ["Unseen proteins: ", "a larger stress test (only 111 to 216 qualifying pairs here)"],
    ["Other species ", "in the corpus; a phylogeny-based split"],
  ], { x: 0.7, y: 1.6, w: 11.9, h: 5.2 }, { size: 26, gap: 24 });
}

// ============ 19. Conclusion ============
{
  const s = content("Conclusion");
  addBullets(s, [
    ["Embedding each distinct protein once ", "makes genome-level resistance prediction over all proteins practical on one 24 GB GPU"],
    ["Learned aggregation clearly beats averaging; ", `tuned attention and CNN reach AUROC ${MAC("random", "cnn", "test_auroc")}-${MAC("random", "attn", "test_auroc")} (random) and ${MAC("lineage", "attn", "test_auroc")}-${MAC("lineage", "cnn", "test_auroc")} (lineage-aware)`],
    ["Under a held-out test, tuning, 10 seeds and a lineage-aware split, ", `gene content is stronger (presence/absence ${MAC("random", "exact", "test_auroc")} / ${MAC("lineage", "exact", "test_auroc")}; CARD genes ${MAC("random", "card_logreg", "test_auroc")} / ${MAC("lineage", "card_logreg", "test_auroc")})`],
    ["Fusing two gene-content models gives the best scores ", `(${FUSE_C["random/exact"].fused_tuned.auroc[0].toFixed(3)} / ${FUSE_C["lineage/exact"].fused_tuned.auroc[0].toFixed(3)}); embeddings add nothing reliable on top`],
    ["The attention head recovers aminoglycoside resistance genes, ", "where its predictions are interpretable"],
  ], { x: 0.7, y: 1.5, w: 11.9, h: 4.8 }, { size: 19, gap: 12 });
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
