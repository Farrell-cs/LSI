const path = require("path");
const pptxgen = require(path.join(__dirname, "pptx_tools", "node_modules", "pptxgenjs"));
const { applyTheme } = require(path.join(__dirname, "pptx_tools", "apply_theme.js"));

const ROOT = path.resolve(__dirname, "..");
const OUT_PPTX = path.join(ROOT, "docs", "LSI_Contest_EarlyExit_CNN.pptx");

const THEME = {
  name: "SiliconGraphite",
  headFontFace: "Franklin Gothic Medium",
  bodyFontFace: "Segoe UI",
  colors: {
    dk1: "18181B",
    lt1: "FFFFFF",
    dk2: "3F3F46",
    lt2: "F4F4F5",
    accent1: "0F766E",
    accent2: "B45309",
    accent3: "14B8A6",
    accent4: "D97706",
    accent5: "52525B",
    accent6: "CCFBF1",
    hlink: "0F766E",
    folHlink: "115E59",
  },
};

const M = 0.5;

function cell(text, opts = {}) {
  return {
    text: String(text),
    options: {
      fontSize: opts.fontSize || 10.6,
      bold: !!opts.bold,
      color: opts.color || "18181B",
      fill: { color: opts.fill || "FFFFFF" },
      align: opts.align || "left",
      valign: "middle",
      margin: [3, 5, 3, 5],
      border: { pt: 1, color: "3F3F46" },
    },
  };
}

function headerCell(text, align = "left", fontSize = 10.6) {
  return cell(text, {
    fontSize,
    bold: true,
    color: "FFFFFF",
    fill: "18181B",
    align,
  });
}

function bulletItems(items) {
  const runs = [];
  items.forEach((it, idx) => {
    const leadOpts = { bold: true, bullet: true };
    if (it.leadColor) leadOpts.color = it.leadColor;
    runs.push({ text: it.lead, options: leadOpts });
    const bodyOpts = {};
    if (idx < items.length - 1) bodyOpts.breakLine = true;
    runs.push({ text: it.body, options: bodyOpts });
  });
  return runs;
}

function addCitation(slide, C, text) {
  slide.addText(text, {
    x: M, y: 5.20, w: 8.38, h: 0.30,
    fontSize: 9.0, color: C.accent5, align: "left", valign: "middle", margin: 0, isTextBox: true,
  });
}

async function build() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  pres.title = "Ezo-Guard v4 Phase 2: 64-Ch Residual Layer-ISA INT8 Anytime CNN with Silicon CAM";
  pres.subject = "30th LSI Design Contest in Hokkaido — Class 1 Level 3 (XC7S25CSGA225-1)";
  pres.author = "[PLACEHOLDER: Team / University]";
  pres.company = "30th LSI Design Contest";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };

  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "ACADEMIC_DARK",
    background: { color: C.text1 },
    objects: [],
  });

  pres.defineSlideMaster({
    title: "ACADEMIC_CONTENT",
    background: { color: C.background1 },
    slideNumber: { x: 8.95, y: 5.20, w: 0.55, h: 0.30, fontSize: 9.2, color: C.accent5, align: "right" },
    objects: [
      {
        placeholder: {
          options: {
            name: "title", type: "title",
            x: M, y: 0.22, w: 9.0, h: 0.72,
            fontSize: 18.5, bold: true, color: C.text1, valign: "top", align: "left", margin: 0,
          },
          text: "Action Title",
        },
      },
    ],
  });

  // SLIDE 1 / 10: COVER
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_DARK" });
    s.addText("30TH LSI DESIGN CONTEST  ·  CLASS 1 (4 CLASSES, 32×32) — LEVEL 3 (XC7S25CSGA225-1)", {
      x: 0.55, y: 0.40, w: 8.9, h: 0.28,
      fontSize: 10.2, bold: true, color: C.accent3, charSpacing: 1.0, margin: 0, isTextBox: true,
    });
    s.addText("Ezo-Guard v4 (Phase 2): 64-Ch Residual Layer-ISA CNN\n90.72% CIFAR-4 & 81.41% STL-10 at 140.0 MHz on ZERO7", {
      x: 0.55, y: 0.80, w: 8.9, h: 1.05,
      fontSize: 22.0, bold: true, color: C.background1, align: "left", valign: "top", margin: 0, isTextBox: true,
    });
    s.addText(
      "64-Ch MobileNetV2 IRB (115.28 KB) · 0-Bubble Zero-Skip · 2-XOR H-Flip TTA · Pipelined CAM (sh=7) + N1 LED\n" +
      "Primary: Gigafirm ZERO7 (xc7s25csga225-1) + RPi 5 (20 MHz SPI0) · Secondary: Zybo Z7-10 @ 140.0 MHz",
      {
        x: 0.55, y: 2.04, w: 8.9, h: 0.82,
        fontSize: 11.6, color: "D4D4D8", align: "left", valign: "top", margin: 0, isTextBox: true,
      }
    );

    const stats = [
      ["90.72%", "CIFAR-4 4k · 81.41% STL-10"],
      ["1.142 ms", "875 FPS Avg · 1,395 Fast"],
      ["115.28 KB", "32 DSP48E1 · 42.5/45 BRAM"],
      ["0.391 W", "141.24 MHz · 0 DPIP-1"],
    ];
    stats.forEach(([val, lbl], i) => {
      const cx = 0.55 + i * 2.26;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x: cx, y: 3.16, w: 2.10, h: 1.15,
        fill: { color: "27272A" }, line: { color: "52525B", pt: 1 }, rectRadius: 0.06,
      });
      s.addText(val, {
        x: cx, y: 3.25, w: 2.10, h: 0.52,
        fontSize: 21, bold: true, color: i === 1 ? C.accent3 : C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true,
      });
      s.addText(lbl, {
        x: cx + 0.04, y: 3.80, w: 2.02, h: 0.40,
        fontSize: 10.0, color: "D4D4D8", align: "center", valign: "middle", margin: 0, isTextBox: true,
      });
    });

    s.addText("[PLACEHOLDER: Team / University]  ·  30th LSI Design Contest  ·  Class 1 — Level 3 (01 / 10)", {
      x: 0.55, y: 4.92, w: 8.9, h: 0.30,
      fontSize: 11.5, color: "A1A1AA", margin: 0, isTextBox: true,
    });
    s.addNotes(
      "[0:00-0:45] Introduce Ezo-Guard v4 Phase 2 for Class 1 (4 classes: cat, dog, deer, horse, 32x32 input) — Level 3 (XC7S25CSGA225-1) at 140.0 MHz on Spartan-7 ZERO7. " +
      "Highlight 90.72% CIFAR-4 / 81.41% STL-10 (Dog 72.75%, +11.13%), 1.142 ms (875 FPS core) CIFAR-4 avg (0.717 ms / 1,395 FPS Fast Exit, ~415 FPS wire-speed over 20 MHz SPI0 89B), " +
      "115.28 KB on-chip weights, 32 DSP48E1 (0 DPIP-1), 42.5/45 BRAM36, 9,253 LUTs, WNS +0.063 ns (141.24 MHz Fmax), and 0 DRC."
    );
  }

  // SLIDE 2 / 10: MOTIVATION & FOUR CORE PILLARS
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Four PL-only hardware pillars beat fixed CNNs on accuracy, latency, memory, and explainability", { placeholder: "title" });

    s.addText("Contest Constraints", {
      x: M, y: 1.12, w: 4.25, h: 0.32,
      fontSize: 16.5, bold: true, color: C.accent2, margin: 0, isTextBox: true,
    });
    s.addText(bulletItems([
      { lead: "Programmable depth: ", body: "hardcoded FSMs lock the accelerator to one fixed CNN graph." },
      { lead: "Tight XC7S25 budget: ", body: "≤ 14,600 LUTs, ≤ 80 DSP48E1, ≤ 45 BRAM36 (202.5 KB), 20 MHz crystal on B13." },
      { lead: "Real-photo accuracy & I/O: ", body: "cluttered wildlife photos, 20 MHz RPi 5 SPI0, and non-saturated CAM." },
    ]), {
      x: M, y: 1.50, w: 4.25, h: 2.35,
      fontSize: 13.5, color: C.text1, paraSpaceAfter: 9, margin: 0, isTextBox: true,
    });

    s.addText("Phase 2 4-Pillar PL Solution", {
      x: 5.05, y: 1.12, w: 4.45, h: 0.32,
      fontSize: 16.5, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText(bulletItems([
      { lead: "64-ch Layer-ISA (32×64b): ", body: "514-cyc OP_RES_ADD + 4 KB fm_skip runs 115.28 KB IRBs; live reload via 0x5AC5." },
      { lead: "0-Bubble ZSkip + 32 DSP48E1: ", body: "4-cyc DSP primitives (0 DPIP-1) + L1=2e-3 QAT cut IMG 4 cycles by −27.6%." },
      { lead: "3-Tier TTA + CAM (sh=7): ", body: "PC=3 skipped in TTA; 4,420-cyc CAM + 89B pkt (46.3× cut) + N1 WS2812B-V5." },
    ]), {
      x: 5.05, y: 1.50, w: 4.45, h: 2.35,
      fontSize: 13.2, color: C.text1, paraSpaceAfter: 9, margin: 0, isTextBox: true,
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: M, y: 4.05, w: 9.0, h: 0.92,
      fill: { color: "F4F4F5" }, line: { color: "0F766E", pt: 1.5 }, rectRadius: 0.06,
    });
    s.addText(
      "Analogy — 3-Lane Wildlife Checkpoint: Easy photos take the Tier-1 express lane (0.717 ms, 98.24% precision on EE-taken C4), " +
      "harder photos run 64-ch Tier-2 IRBs (1.217 ms), and near-ties get a Tier-3 mirrored second look before stamping a BBox and N1 LED.",
      {
        x: 0.68, y: 4.12, w: 8.64, h: 0.78,
        fontSize: 12.6, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true,
      }
    );

    addCitation(s, C, "Sources: MobileNetV2 (CVPR 2018); Xilinx WP486 (2017); BranchyNet (ICPR 2016); CAM (CVPR 2016).");
    s.addNotes("[0:45-1:45] Present the four Ezo-Guard v4 Phase 2 pillars with the 3-lane wildlife checkpoint analogy.");
  }

  // SLIDE 3 / 10: 64-CH LAYER-ISA & CONTROLLED ABLATIONS
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Scaled 64-ch MobileNetV2-IRB packs 115.28 KB weights into 32×64-bit Layer-ISA microcode", { placeholder: "title" });

    const rows = [
      [headerCell("PC", "center"), headerCell("Opcode"), headerCell("Shape"), headerCell("Weights", "right"), headerCell("Shift", "center"), headerCell("C4 Zeros", "right")],
      [cell("0–2", { align: "center", bold: true }), cell("CONV3X3 ×3"), cell("32→16→8×8 (32/64c)"), cell("56,160 B", { align: "right" }), cell("7/6/7", { align: "center" }), cell("0.6–56%", { align: "right" })],
      [cell("3–4", { align: "center", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("GAP_FC + BR", { bold: true, color: "0F766E", fill: "CCFBF1" }), cell("EE 64→4, →PC=16", { bold: true, color: "0F766E", fill: "CCFBF1" }), cell("256 B", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell(">> 5", { align: "center", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("THR=68", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" })],
      [cell("5, 9", { align: "center", fill: "FEF3C7", color: "B45309", bold: true }), cell("OP_RES_ADD", { fill: "FEF3C7", color: "B45309", bold: true }), cell("SAVE / ADD (514 cyc)", { fill: "FEF3C7", color: "B45309" }), cell("0 B", { align: "right", fill: "FEF3C7", color: "B45309" }), cell("eq-sc", { align: "center", fill: "FEF3C7", color: "B45309" }), cell("4 KB BRAM", { align: "right", fill: "FEF3C7", color: "B45309" })],
      [cell("6–8", { align: "center", fill: "F4F4F5" }), cell("IRB1 (PW/DW/PW)", { fill: "F4F4F5" }), cell("64→192→192→64 lin", { fill: "F4F4F5" }), cell("26,304 B", { align: "right", fill: "F4F4F5" }), cell("7/7/7", { align: "center", fill: "F4F4F5" }), cell("73.9% exp", { align: "right", bold: true, color: "0F766E", fill: "F4F4F5" })],
      [cell("10–14", { align: "center" }), cell("IRB2 + RES_ADD"), cell("64→256→256→64 lin"), cell("35,072 B", { align: "right" }), cell("7/7/7", { align: "center" }), cell("66.9% exp", { align: "right" })],
      [cell("15–16", { align: "center", bold: true, color: "B45309", fill: "FEF3C7" }), cell("GAP_FC + HALT", { bold: true, color: "B45309", fill: "FEF3C7" }), cell("DP 64→4 + TTA<264", { bold: true, color: "B45309", fill: "FEF3C7" }), cell("256 B", { align: "right", bold: true, color: "B45309", fill: "FEF3C7" }), cell(">> 5", { align: "center", bold: true, color: "B45309", fill: "FEF3C7" }), cell("CAM sh=7", { align: "right", bold: true, color: "B45309", fill: "FEF3C7" })],
    ];

    s.addTable(rows, {
      x: M, y: 1.12, w: 6.35, h: 3.72,
      colW: [0.65, 1.35, 1.72, 0.85, 0.70, 1.08],
      rowH: [0.42, 0.52, 0.54, 0.52, 0.54, 0.54, 0.54],
    });

    s.addText("Controlled Ablations", {
      x: 7.05, y: 1.12, w: 2.45, h: 0.32,
      fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText(bulletItems([
      { lead: "ECA (k=3) omitted: ", body: "without-ECA (89.78% C4 / 80.00% STL) beat with-ECA (89.60% / 79.78%), failing +0.5% gate." },
      { lead: "l1_sparsity = 2e-3: ", body: "swept {0, 2e-3, 5e-3, 1e-2}; preserves 37.6–73.9% zeros for Zero-Skip." },
      { lead: "ConvNeXt-Tiny KD: ", body: "98.20%/95.50% Val teacher + Stage 3 QAT EMA + MixUp/CutMix; val-tuned THR=68/264." },
    ]), {
      x: 7.05, y: 1.50, w: 2.45, h: 3.35,
      fontSize: 12.2, color: C.text1, paraSpaceAfter: 8, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Total weights: 3,673 × 256-bit conv (117,536 B = 114.78 KB) + 512 B FC = 118,048 B (115.28 KB) + 1,184 INT32 biases.");
    s.addNotes("[1:45-3:00] Explain 64-ch scaling in 115.28 KB weights, 256-ch & b_base>>1 ISA encoding, and controlled ECA & l1_sparsity ablations.");
  }

  // SLIDE 4 / 10: RTL PIPELINING, DSP48E1 PRIMITIVES & HOST INTERFACE
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("32 DSP48E1 primitives, 6-stage WB pipe, and pipelined CAM reach 141.24 MHz inside 42.5/45 BRAM36", { placeholder: "title" });

    s.addImage({
      path: path.join(ROOT, "diagrams", "01-rtl-block-diagram.png"),
      x: M, y: 1.12, w: 4.15, h: 1.96,
    });
    s.addImage({
      path: path.join(ROOT, "diagrams", "03-bram-dsp-dataflow.png"),
      x: M, y: 3.16, w: 4.15, h: 1.91,
    });

    s.addText("Phase 2 RTL & Timing Fixes", {
      x: 4.85, y: 1.12, w: 4.65, h: 0.32,
      fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText(bulletItems([
      {
        lead: "mac_array_2px (32 DSP48E1, 0 DPIP-1): ",
        body: "DREG/AREG/ADREG/BREG/MREG/PREG 4-cyc pipe packs 2×8b weights in 25b pre-adder × 8b A (64 MACs/cyc).",
      },
      {
        lead: "141.24 MHz Fmax (+40.4 MHz): ",
        body: "round_off_r pre-add + fc_shifted_reg in early_exit_head; 6-stage wb_postproc_8 (signed MaxPool, 5b shift).",
      },
      {
        lead: "0-Bubble ZSkip & 20 MHz SPI0: ",
        body: "pre-registered NZ lookahead, 514-cyc OP_RES_ADD, 1-ch/cyc CAM (sh=7), bit_cnt==6 prefetch, A7 Hi-Z, D8 RDY.",
      },
    ]), {
      x: 4.85, y: 1.50, w: 4.65, h: 3.55,
      fontSize: 12.2, color: C.text1, paraSpaceAfter: 9, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "13 PL-only Verilog-2001 modules: zero7_top, early_exit_cnn_top, conv_layer_ctrl, mac_array_2px, line_buffer_4bank, wb_postproc_8, early_exit_head, result_streamer, spi_slave, ws2812b_driver, uart_rx/tx, zybo_top.");
    s.addNotes("[3:00-4:00] Walk through Phase 2 RTL pipelining: DSP48E1 primitives killing 32 DPIP-1 warnings, breaking the 18-level rounding path, and 6-stage wb_postproc_8.");
  }

  // SLIDE 5 / 10: FSM, XSIM COVERAGE & ZERO-BUBBLE ZERO-SKIP
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Core compute averages 1.142 ms (875 FPS C4) with 9/9 core + 6/6 board-top XSim passing", { placeholder: "title" });

    s.addChart(pres.charts.BAR, [
      {
        name: "Cycles @ 140 MHz",
        labels: ["Fast Exit\n(0.717 ms)", "C4 Avg\n(1.142 ms)", "Deep IRB\n(1.217 ms)", "STL-10 Avg\n(1.333 ms)", "Tier-3 TTA\n(2.360 ms)"],
        values: [100343, 159913, 170424, 186636, 330449],
      },
    ], {
      x: M, y: 1.10, w: 5.35, h: 2.30,
      barDir: "col",
      chartColors: ["0F766E", "3F3F46", "B45309", "D97706", "4F46E5"],
      barGrouping: "clustered",
      showTitle: true,
      title: "Measured Core Compute Cycles (XSim @ 140.0 MHz)",
      titleFontFace: "+mj-lt",
      titleFontSize: 11,
      titleColor: "18181B",
      showLegend: false,
      showValue: true,
      dataLabelPosition: "outEnd",
      dataLabelFontFace: "+mn-lt",
      dataLabelFontSize: 9.2,
      dataLabelColor: "18181B",
      catAxisLabelFontFace: "+mn-lt",
      catAxisLabelFontSize: 8.8,
      catAxisLabelColor: "18181B",
      valAxisLabelFontFace: "+mn-lt",
      valAxisLabelFontSize: 9,
      valAxisLabelColor: "52525B",
      valAxisMinVal: 0,
      valAxisMaxVal: 360000,
      valAxisMajorUnit: 90000,
      valGridLine: { color: "D4D4D8", size: 0.75 },
      catGridLine: { style: "none" },
      chartArea: { fill: { color: "FFFFFF" } },
    });

    s.addImage({
      path: path.join(ROOT, "diagrams", "02-early-exit-fsm.png"),
      x: 1.42, y: 3.45, w: 3.50, h: 1.65,
    });

    s.addText("9/9 Core + 6/6 Board-Top XSim", {
      x: 6.05, y: 1.12, w: 3.45, h: 0.32,
      fontSize: 15.5, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText(bulletItems([
      { lead: "10/10 golden bit-exact: ", body: "4 Fast, 3 Deep, 3 TTA match 4,096B FM, 64B CAM, 4B BBox, logits & sum8." },
      { lead: "0-Bubble ZSkip (IMG 4): ", body: "233,211 → 168,862 cyc (−27.6%, 64,349 net saved, 0 !nz_valid_r bubbles)." },
      { lead: "Pipeline & top (6/6): ", body: "OP_RES_ADD 514 cyc; PC=3 TTA skip; 4,420 cyc CAM; 89B & 4,121B SPI0; 1215 UART." },
      { lead: "Safety & LED guards: ", body: "0x5AB5 THR, !busy (0/16 bad, Suite 8a), 0x5AC5 ISA, WS2812B-V5 + low_conf." },
    ]), {
      x: 6.05, y: 1.48, w: 3.45, h: 3.60,
      fontSize: 11.8, color: C.text1, paraSpaceAfter: 7, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Verified in Vivado 2026.1 XSim (sim/tb_early_exit_cnn.v 9/9 & sim/tb_zero7_top.v 6/6) vs pure-integer NumPy golden reference.");
    s.addNotes("[4:00-5:00] Highlight 0.717 ms Fast Exit (1.70x EE speedup), 1.142 ms C4 avg vs 1.333 ms STL-10 avg, −27.6% Zero-Skip on IMG 4 with 0 !nz_valid_r bubbles, and 9/9 + 6/6 XSim.");
  }

  // SLIDE 6 / 10: OFFICIAL TEST ACCURACY & PARETO SWEEP
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Phase 2 hits 90.72% on CIFAR-4 (1.142 ms) and 81.41% on STL-10 official test split (Dog +11.13%)", { placeholder: "title" });

    const accRows = [
      [headerCell("Official Test Split"), headerCell("EE-Only", "right"), headerCell("Deep-Only", "right"), headerCell("3-Tier Anytime (v4-P2)", "right"), headerCell("EE Rate", "right"), headerCell("TTA Rate", "right")],
      [cell("CIFAR-4 Official Test (4,000 imgs)", { bold: true }), cell("86.33%", { align: "right" }), cell("89.15%", { align: "right" }), cell("90.72% (+2.10% vs P1)", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("54.00%", { align: "right", bold: true }), cell("17.08%", { align: "right", bold: true })],
      [cell("STL-10 Official Test (3,200 photos)", { bold: true, fill: "F4F4F5" }), cell("76.75%", { align: "right", fill: "F4F4F5" }), cell("79.66%", { align: "right", fill: "F4F4F5" }), cell("81.41% (+4.79% vs P1)", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("42.31%", { align: "right", bold: true, fill: "F4F4F5" }), cell("28.66%", { align: "right", bold: true, fill: "F4F4F5" })],
    ];
    s.addTable(accRows, {
      x: M, y: 1.10, w: 9.0, h: 1.38,
      colW: [2.75, 0.88, 0.98, 2.15, 1.08, 1.16],
      rowH: [0.40, 0.48, 0.48],
    });

    // Exact Pareto values from sim/hex/model_meta.json
    const pRows = [
      [headerCell("EE THR", "right", 10.2), headerCell("C4 Exit", "right", 10.2), headerCell("C4 Acc", "right", 10.2), headerCell("STL Exit", "right", 10.2), headerCell("STL Acc", "right", 10.2), headerCell("C4 Avg Cyc (ms)", "right", 10.2)],
      [cell("0 (Fast)", { align: "right", fontSize: 10.2 }), cell("100.0%", { align: "right", fontSize: 10.2 }), cell("86.33%", { align: "right", fontSize: 10.2 }), cell("100.0%", { align: "right", fontSize: 10.2 }), cell("76.75%", { align: "right", fontSize: 10.2 }), cell("100,343 (0.717)", { align: "right", bold: true, fontSize: 10.2 })],
      [cell("20", { align: "right", fill: "F4F4F5", fontSize: 10.2 }), cell("85.7%", { align: "right", fill: "F4F4F5", fontSize: 10.2 }), cell("89.65%", { align: "right", fill: "F4F4F5", fontSize: 10.2 }), cell("79.3%", { align: "right", fill: "F4F4F5", fontSize: 10.2 }), cell("79.91%", { align: "right", fill: "F4F4F5", fontSize: 10.2 }), cell("122,687 (0.876)", { align: "right", fill: "F4F4F5", fontSize: 10.2 })],
      [cell("44", { align: "right", fontSize: 10.2 }), cell("68.7%", { align: "right", fontSize: 10.2 }), cell("90.60%", { align: "right", fontSize: 10.2 }), cell("59.3%", { align: "right", fontSize: 10.2 }), cell("81.16%", { align: "right", fontSize: 10.2 }), cell("145,194 (1.037)", { align: "right", fontSize: 10.2 })],
      [cell("68 (Def)", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1", fontSize: 10.2 }), cell("54.0%", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1", fontSize: 10.2 }), cell("90.72%", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1", fontSize: 10.2 }), cell("42.3%", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1", fontSize: 10.2 }), cell("81.41%", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1", fontSize: 10.2 }), cell("159,913 (1.142)", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1", fontSize: 10.2 })],
      [cell("Deep-Only", { align: "right", fill: "FEF3C7", color: "B45309", fontSize: 10.2 }), cell("0.0%", { align: "right", fill: "FEF3C7", color: "B45309", fontSize: 10.2 }), cell("89.15%", { align: "right", fill: "FEF3C7", color: "B45309", fontSize: 10.2 }), cell("0.0%", { align: "right", fill: "FEF3C7", color: "B45309", fontSize: 10.2 }), cell("79.66%", { align: "right", fill: "FEF3C7", color: "B45309", fontSize: 10.2 }), cell("170,424 (1.217)", { align: "right", fill: "FEF3C7", color: "B45309", fontSize: 10.2 })],
    ];
    s.addTable(pRows, {
      x: M, y: 2.64, w: 6.10, h: 2.40,
      colW: [0.94, 0.86, 0.86, 0.88, 0.88, 1.68],
      rowH: [0.38, 0.39, 0.39, 0.39, 0.42, 0.39],
    });

    s.addText("Honest Latency & Gains", {
      x: 6.75, y: 2.64, w: 2.75, h: 0.30,
      fontSize: 14.2, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText(bulletItems([
      { lead: "STL-10 Dog +11.13%: ", body: "61.62% → 72.75% (class: 77.3/72.8/89.3/86.4%); 186,636 cyc (+9.5% vs Deep)." },
      { lead: "CIFAR-4 speedup: ", body: "159,913 cyc (−6.2% vs Deep-only); class: 84.5 / 90.1 / 93.1 / 95.2%." },
      { lead: "Training disclosure: ", body: "val-tuned EE=68, TTA=264; ConvNeXt-Tiny KD + 19k C4, 1.8k STL, 3.68k Pet." },
    ]), {
      x: 6.75, y: 2.98, w: 2.75, h: 2.12,
      fontSize: 11.2, color: C.text1, paraSpaceAfter: 6, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Exact model_meta.json Pareto & official test splits (4,000 CIFAR-4 + 3,200 STL-10 real photos). EE-taken acc: 98.24% C4 / 95.49% STL.");
    s.addNotes("[5:00-6:15] Present Phase 2 test-set accuracy and honest Pareto latency: 90.72% CIFAR-4 (159,913 cyc / 1.142 ms, -6.2%) and 81.41% STL-10 (Dog 72.75%, 186,636 cyc / 1.333 ms).");
  }

  // SLIDE 7 / 10: DUAL-BOARD 140.0 MHz POST-ROUTE SIGNOFF & SAIF POWER
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("ZERO7 (141.24 MHz, 0.391 W fanless SAIF) & Zybo Z7-10 (140.28 MHz) close with 0 DRC / 0 DPIP-1", { placeholder: "title" });

    s.addChart(pres.charts.BAR, [
      {
        name: "ZERO7 XC7S25 (140.0 MHz)",
        labels: ["LUTs\n(9,253/9,001)", "FFs\n(9,578/9,490)", "DSP48E1\n(32 / 32)", "BRAM36\n(42.5 / 42.5)"],
        values: [63.38, 32.80, 40.00, 94.44],
      },
      {
        name: "Zybo Z7-10 (140.0 MHz)",
        labels: ["LUTs\n(9,253/9,001)", "FFs\n(9,578/9,490)", "DSP48E1\n(32 / 32)", "BRAM36\n(42.5 / 42.5)"],
        values: [51.14, 26.96, 40.00, 70.83],
      },
    ], {
      x: M, y: 1.12, w: 5.35, h: 3.92,
      barDir: "col",
      barGrouping: "clustered",
      chartColors: ["0F766E", "18181B"],
      showTitle: true,
      title: "Post-Route Utilization (% of Device Capacity)",
      titleFontFace: "+mj-lt",
      titleFontSize: 12,
      titleColor: "18181B",
      showLegend: true,
      legendPos: "b",
      legendFontFace: "+mn-lt",
      legendFontSize: 10,
      showValue: true,
      dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.0\"%\"",
      dataLabelFontFace: "+mn-lt",
      dataLabelFontSize: 7.5,
      dataLabelColor: "18181B",
      barGapWidthPct: 75,
      catAxisLabelFontFace: "+mn-lt",
      catAxisLabelFontSize: 9.5,
      catAxisLabelColor: "18181B",
      valAxisLabelFontFace: "+mn-lt",
      valAxisLabelFontSize: 9.5,
      valAxisLabelColor: "52525B",
      valAxisMinVal: 0,
      valAxisMaxVal: 110,
      valAxisMajorUnit: 20,
      valGridLine: { color: "D4D4D8", size: 0.75 },
      catGridLine: { style: "none" },
      chartArea: { fill: { color: "FFFFFF" } },
    });

    s.addText("Post-Route Sign-Off (Vivado 2026.1)", {
      x: 6.05, y: 1.12, w: 3.45, h: 0.32,
      fontSize: 14.5, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText(bulletItems([
      { lead: "ZERO7 xc7s25csga225-1: ", body: "WNS +0.063 ns (141.24 MHz), WHS +0.029 ns, 0 failing / 32,508; 4-lvl WB crit path." },
      { lead: "SAIF fanless power (0 LFM): ", body: "0.391 W (0.326 dyn + 0.065 stat, Tj 29.7 °C, ThetaJA 12.0 °C/W, Medium conf).", leadColor: "0F766E" },
      { lead: "DRC, Method & CDC clean: ", body: "0 DRC, 0 REQP-1839/1840, 0 DPIP-1, 0 method err, 0 Unsafe/Unknown CDC (3 Safe)." },
      { lead: "Zybo Z7-10 (-generic 140M): ", body: "9,001 LUTs (51.14%), WNS +0.014 ns (140.28 MHz), 0 DRC/DPIP-1, 0.565 W (Tj 31.5 °C)." },
    ]), {
      x: 6.05, y: 1.48, w: 3.45, h: 3.60,
      fontSize: 11.4, color: C.text1, paraSpaceAfter: 7, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Verified Vivado 2026.1 reports (vivado/*_xc7s25csga225.rpt, methodology/cdc, *_xc7z010clg400.rpt); 6,500 us SAIF.");
    s.addNotes("[6:15-7:30] Walk through ZERO7 & Zybo post-route metrics @ 140.0 MHz, 0.391 W SAIF fanless power (29.7 C Tj), 0 DRC / 0 DPIP-1 / 0 method errors / 0 Unsafe CDC.");
  }

  // SLIDE 8 / 10: VERIFIED HOST, OXFORD-PET BBOX IOU & E2E I/O
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Host INT8 parity (15/15), Pet BBox IoU (3.77× less 0xFF sat @ sh=7), and ~415 FPS 20 MHz SPI0", { placeholder: "title" });

    s.addImage({
      path: path.join(ROOT, "docs", "assets", "slide8_verified_capture.png"),
      x: M, y: 1.22, w: 5.80, h: 3.26,
    });
    s.addText(
      "Verified capture: test_rpi5_ezo_guard.py (15/15), tb_zero7_top (6/6), tb_early_exit_cnn (9/9), 8x8 CAM (cam_shift=7) + 4B BBox, and low_conf LED.",
      {
        x: M, y: 4.56, w: 5.80, h: 0.44,
        fontSize: 10.0, color: C.accent5, align: "left", valign: "top", margin: 0, isTextBox: true,
      }
    );

    s.addText("Verified Host, IoU & E2E I/O", {
      x: 6.48, y: 1.12, w: 3.02, h: 0.32,
      fontSize: 14.5, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText(bulletItems([
      { lead: "15/15 host INT8 parity: ", body: "rpi5_ezo_guard.py (b−128)&0xFF + 4,121B Full FM matches sim/hex/ byte-exact." },
      { lead: "Oxford-Pet Trimap IoU: ", body: "3,662 masks: cam_shift=7 cuts 0xFF sat 25.06%→6.64% (3.77×), 0.3888 mIoU, 0% zero-CAM.", leadColor: "0F766E" },
      { lead: "Wire-speed E2E I/O: ", body: "~415 FPS @ 20 MHz SPI0 (89B C4; ~504 Fast) vs ~3.63 / ~1.60 FPS @ 115k UART (89/4,121B).", leadColor: "B45309" },
      { lead: "low_conf LED gating: ", body: "suppresses Red Deer alert & drives N1 LED to dim white 0x040404 (IMG 7)." },
    ]), {
      x: 6.48, y: 1.48, w: 3.02, h: 3.58,
      fontSize: 11.4, color: C.text1, paraSpaceAfter: 7, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Verified via tests/test_rpi5_ezo_guard.py (15/15), python/eval_bbox_iou.py (3,662 masks), and XSim tb_zero7_top (6/6).");
    s.addNotes("[7:30-8:30] Walk through 15/15 host tests, Oxford-IIIT Pet BBox IoU saturation reduction (25.06% -> 6.64%), low_conf LED gating, and E2E I/O (~415 FPS SPI0 89B vs ~1.60 FPS UART 4,121B).");
  }

  // SLIDE 9 / 10: ENGINEERING TRADE-OFFS & LIMITS
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Board-less verification is complete while physical ZERO7 bench checks remain cleanly isolated", { placeholder: "title" });

    s.addText("Phase 2 Verified Wins", {
      x: M, y: 1.12, w: 4.30, h: 0.44,
      fontSize: 15.5, bold: true, color: C.accent1, valign: "top", margin: 0, isTextBox: true,
    });
    s.addText(bulletItems([
      { lead: "64-ch Layer-ISA & DSP48E1: ", body: "115.28 KB weights in 42.5/45 BRAM36; 32 DSP48E1 primitives (0 DPIP-1); WNS +0.063 ns @ 140 MHz." },
      { lead: "Zero-bubble & accuracy jump: ", body: "−27.6% Zero-Skip (IMG 4); 90.72% C4 (+2.10%) & 81.41% STL-10 (Dog +11.13%)." },
      { lead: "20 MHz SPI0 + WS2812B-V5: ", body: "bit_cnt==6 prefetch, A7 Hi-Z, D8 data_ready, 4,121B Full FM & 300 us reset (6/6 XSim)." },
    ]), {
      x: M, y: 1.62, w: 4.30, h: 3.35,
      fontSize: 12.8, color: C.text1, paraSpaceAfter: 10, margin: 0, isTextBox: true,
    });

    s.addText("Limits & [PENDING PHYSICAL ZERO7 BOARD ARRIVAL]", {
      x: 5.05, y: 1.12, w: 4.45, h: 0.44,
      fontSize: 13.8, bold: true, color: C.accent2, valign: "top", margin: 0, isTextBox: true,
    });
    s.addText(bulletItems([
      { lead: "Pending physical ZERO7 bring-up: ", body: "R4 polarity (RST_ACTIVE_LOW=1), N1 3.3V vs 5V V_IH, 20 MHz SPI0 SI, USB watt-meter & thermal [PENDING PHYSICAL ZERO7 BOARD ARRIVAL]." },
      { lead: "CAM sat vs mIoU trade-off: ", body: "cam_shift=7 cuts 0xFF sat 3.77× (25.06%→6.64%) with 0.3888 mIoU at fixed 0.5*max." },
      { lead: "32×32 dog vs cat ceiling: ", body: "downscaled 32×32 STL-10 limits fur detail (72.75% dog vs 89.25% deer)." },
    ]), {
      x: 5.05, y: 1.62, w: 4.45, h: 3.35,
      fontSize: 12.4, color: C.text1, paraSpaceAfter: 9, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "10-minute presentation script & 10-question Judge Q&A in docs/ARCHITECTURE_GUIDE.md; full checklist in HANDOFF.md.");
    s.addNotes("[8:30-9:20] Address engineering trade-offs honestly: separate board-less verified RTL/Vivado/host results from physical ZERO7 bench items marked [PENDING PHYSICAL ZERO7 BOARD ARRIVAL].");
  }

  // SLIDE 10 / 10: CONCLUSIONS & REFERENCES
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_DARK" });
    s.addText("CONCLUSIONS & REFERENCES  ·  30TH LSI DESIGN CONTEST  ·  CLASS 1 — LEVEL 3 (10 / 10)", {
      x: 0.55, y: 0.36, w: 8.9, h: 0.28,
      fontSize: 11, bold: true, color: C.accent3, charSpacing: 1.5, margin: 0, isTextBox: true,
    });
    s.addText("Ezo-Guard v4 Phase 2 closes 140.0 MHz on ZERO7 (0.391 W) with 0 DRC & 0 DPIP-1", {
      x: 0.55, y: 0.68, w: 8.9, h: 0.66,
      fontSize: 20.0, bold: true, color: C.background1, valign: "top", margin: 0, isTextBox: true,
    });

    s.addText([
      { text: "1. Official test accuracy & BBox IoU: ", options: { bold: true, color: C.accent3 } },
      { text: "90.72% on CIFAR-4 (1.142 ms / 875 FPS core) and 81.41% on STL-10 (Dog 72.75%, +11.13%); cam_shift=7 cuts 0xFF sat 3.77×.", options: { breakLine: true } },
      { text: "2. Full board-less verification: ", options: { bold: true, color: C.accent3 } },
      { text: "tb_early_exit_cnn (9/9), tb_zero7_top (6/6), test_rpi5_ezo_guard.py (15/15); −27.6% Zero-Skip (0 bubbles).", options: { breakLine: true } },
      { text: "3. Dual-board 140.0 MHz sign-off: ", options: { bold: true, color: C.accent3 } },
      { text: "ZERO7 9,253 LUTs, 42.5 BRAM36, WNS +0.063 ns (141.24 MHz), 0.391 W fanless SAIF; Zybo 140.28 MHz (0.565 W), 0 DRC/CDC err.", options: { breakLine: true } },
      { text: "4. E2E I/O & board bring-up: ", options: { bold: true, color: C.accent3 } },
      { text: "~415 FPS wire-speed @ 20 MHz SPI0 (89B); physical R4/N1/bench power [PENDING PHYSICAL ZERO7 BOARD ARRIVAL].", options: {} },
    ], {
      x: 0.55, y: 1.42, w: 8.9, h: 2.38,
      fontSize: 12.8, color: C.background1, paraSpaceAfter: 7, margin: 0, isTextBox: true,
    });

    s.addShape(pres.shapes.RECTANGLE, {
      x: 0.55, y: 3.88, w: 8.9, h: 0.015,
      fill: { color: "52525B" }, line: { color: "52525B", pt: 0 },
    });

    s.addText(
      "[1] M. Sandler et al., \"MobileNetV2,\" CVPR 2018, pp. 4510–4520.  " +
      "[2] AMD Xilinx, Deep Learning with INT8 Optimization (WP486), 2017.\n" +
      "[3] S. Teerapittayanon et al., \"BranchyNet,\" ICPR 2016, pp. 2464–2469.  " +
      "[4] B. Zhou et al., \"Learning Deep Features for Discriminative Localization,\" CVPR 2016.",
      {
        x: 0.55, y: 3.98, w: 8.9, h: 0.90,
        fontSize: 9.6, color: "D4D4D8", margin: 0, isTextBox: true,
      }
    );

    s.addText("Questions or feedback welcome  ·  [PLACEHOLDER: Team / University]  ·  Artifacts: rtl/ · python/ · vivado/ · scripts/ · submission/", {
      x: 0.55, y: 4.98, w: 8.9, h: 0.30,
      fontSize: 11.0, color: "A1A1AA", margin: 0, isTextBox: true,
    });
    s.addNotes("[9:20-10:00] Keep Slide 10 visible during the 5-minute Q&A.");
  }

  await pres.writeFile({ fileName: OUT_PPTX });
  await applyTheme(OUT_PPTX, THEME);
  console.log("Built and themed v4-Phase2 10-slide deck:", OUT_PPTX);
}

build().catch((err) => {
  console.error(err);
  process.exit(1);
});
