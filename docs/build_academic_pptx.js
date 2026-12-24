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
      fontSize: opts.fontSize || 11.2,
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

function headerCell(text, align = "left") {
  return cell(text, {
    fontSize: 11.2,
    bold: true,
    color: "FFFFFF",
    fill: "18181B",
    align,
  });
}

function addCitation(slide, C, text) {
  slide.addText(text, {
    x: M, y: 5.2, w: 8.4, h: 0.28,
    fontSize: 10, color: C.accent5, align: "left", margin: 0, isTextBox: true,
  });
}

async function build() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  pres.title = "Programmable Layer-ISA INT8 Early-Exit CNN with Live X-Ray CAM";
  pres.subject = "30th LSI Design Contest in Hokkaido — 10-Slide Finalist Deck";
  pres.author = "Farrell";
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
    slideNumber: { x: 8.95, y: 5.2, w: 0.55, h: 0.28, fontSize: 10, color: C.accent5, align: "right" },
    objects: [
      {
        placeholder: {
          options: {
            name: "title", type: "title",
            x: M, y: 0.22, w: 9.0, h: 0.8,
            fontSize: 21.5, bold: true, color: C.text1, valign: "top", align: "left", margin: 0,
          },
          text: "Action Title",
        },
      },
    ],
  });

  // SLIDE 1 / 10: COVER
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_DARK" });
    s.addText("30TH LSI DESIGN CONTEST IN HOKKAIDO  ·  10-SLIDE FINALIST DECK", {
      x: 0.6, y: 0.55, w: 8.8, h: 0.32,
      fontSize: 12, bold: true, color: C.accent3, charSpacing: 2, margin: 0, isTextBox: true,
    });
    s.addText("Layer-ISA INT8 Early-Exit CNN Runs at 1,693 FPS\nwith 87.1% Accuracy on Spartan-7 ZERO7", {
      x: 0.6, y: 1.05, w: 8.8, h: 1.55,
      fontSize: 30, bold: true, color: C.background1, align: "left", valign: "top", margin: 0, isTextBox: true,
    });
    s.addText("64-bit Programmable Layer-ISA · 2-Pixel WP486 SIMD (64 MACs/cyc) · Broadcast Zero-Skip · Unified 8×8×32 CAM\nPrimary: Gigafirm ZERO7 (xc7s25csga225-1) · Prototype: Zybo Z7-10 (xc7z010clg400-1) @ 100.0 MHz", {
      x: 0.6, y: 2.68, w: 8.8, h: 0.62,
      fontSize: 13.5, color: "D4D4D8", margin: 0, isTextBox: true,
    });

    const stats = [
      ["87.12%", "CIFAR-4 4k · 75.9% STL-10"],
      ["0.591 ms", "1,693 FPS Fast @ 100 MHz"],
      ["64 MAC/c", "32 DSP48E1 · 48.9% BRAM"],
      ["0.347 W", "WNS +0.338 ns · 6,790 LUT"],
    ];
    stats.forEach(([val, lbl], i) => {
      const cx = 0.6 + i * 2.25;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x: cx, y: 3.55, w: 2.08, h: 1.05,
        fill: { color: "27272A" }, line: { color: "52525B", pt: 1 }, rectRadius: 0.06,
      });
      s.addText(val, {
        x: cx, y: 3.63, w: 2.08, h: 0.5,
        fontSize: 22, bold: true, color: i === 1 ? C.accent3 : C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true,
      });
      s.addText(lbl, {
        x: cx, y: 4.14, w: 2.08, h: 0.36,
        fontSize: 10.5, color: "D4D4D8", align: "center", valign: "middle", margin: 0, isTextBox: true,
      });
    });

    s.addText("Farrell  ·  Hardware-Software Co-Design  ·  30th LSI Design Contest (01 / 10)", {
      x: 0.6, y: 4.98, w: 8.8, h: 0.32,
      fontSize: 12, color: "A1A1AA", margin: 0, isTextBox: true,
    });
    s.addNotes("[0:00-0:40] Introduce our v3 30th LSI Design Contest entry: a pure-PL 64-bit Programmable Layer-ISA INT8 Early-Exit CNN running at 100.0 MHz on Spartan-7 ZERO7 and Zybo Z7-10. Highlight 87.12% CIFAR-4 / 75.91% STL-10 accuracy, 0.591 ms (1,693 FPS) Fast Exit, 64 MACs/cyc in 32 DSP48E1, 48.9% BRAM, and 0.347 W post-route.");
  }

  // SLIDE 2 / 10: MOTIVATION & FIVE CORE PILLARS
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Five simple PL-only ideas beat hardcoded CNNs on speed, memory, flexibility, and live explainability", { placeholder: "title" });

    s.addText("Contest Constraints", {
      x: M, y: 1.15, w: 4.2, h: 0.34,
      fontSize: 17, bold: true, color: C.accent2, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "Theme — any number of layers: ", options: { bold: true } },
      { text: "hardcoded FSMs lock you to one fixed graph.", options: { breakLine: true } },
      { text: "Tight XC7S25 budget: ", options: { bold: true } },
      { text: "≤ 14,600 LUTs, ≤ 80 DSP48E1, ≤ 45 BRAM36 (202.5 KB), 20 MHz crystal on B13.", options: { breakLine: true } },
      { text: "Unseen contest-day photos: ", options: { bold: true } },
      { text: "real-photo generalization + fast RPi SPI0 I/O + live CAM.", options: {} },
    ], {
      x: M, y: 1.54, w: 4.2, h: 2.35,
      fontSize: 14.8, color: C.text1, bullet: true, paraSpaceAfter: 10, margin: 0, isTextBox: true,
    });

    s.addText("Our 5-Pillar Pure-PL Solution", {
      x: 5.1, y: 1.15, w: 4.4, h: 0.34,
      fontSize: 17, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "64-bit Layer-ISA (prog_mem): ", options: { bold: true } },
      { text: "16 instructions, live-reloadable via 0x5A 0xC5.", options: { breakLine: true } },
      { text: "2-px WP486 SIMD + 4-lane WB: ", options: { bold: true } },
      { text: "64 MACs/cyc in 32 DSPs; u_wb cut 72.4% to 623 LUTs.", options: { breakLine: true } },
      { text: "Zero-Skip + Early Exit + SPI0: ", options: { bold: true } },
      { text: "−22.9% cycles on IMG 5; 20 MHz SPI0 (~1.2 ms RX) + 8×8×32 CAM.", options: {} },
    ], {
      x: 5.1, y: 1.54, w: 4.4, h: 2.35,
      fontSize: 14.8, color: C.text1, bullet: true, paraSpaceAfter: 10, margin: 0, isTextBox: true,
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: M, y: 4.12, w: 9.0, h: 0.88,
      fill: { color: "F4F4F5" }, line: { color: "0F766E", pt: 1.5 }, rectRadius: 0.06,
    });
    s.addText("Analogy — Smart Assembly Line with an Express Exit: A mini-CPU issues whole-layer instructions. Clear animals exit right after conv3 (97.2% precision on CIFAR-4), while harder photos continue through hybrid DSConv layers.", {
      x: 0.7, y: 4.2, w: 8.6, h: 0.72,
      fontSize: 13.8, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Sources: Xilinx WP486 (2017); BranchyNet (ICPR 2016); CAM (CVPR 2016); MobileNets (2017); AMD DS180.");
    s.addNotes("[0:40-1:35] Present the five pillars with the smart assembly line analogy.");
  }

  // SLIDE 3 / 10: 64-BIT LAYER-ISA & HYBRID DSCONV MODEL
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Hybrid dense + DSConv program fits 47.5 KB of INT8 weights inside 16×64-bit Layer-ISA microcode", { placeholder: "title" });

    const rows = [
      [headerCell("PC", "center"), headerCell("Opcode"), headerCell("Shape"), headerCell("Weights", "right"), headerCell("Shift", "center"), headerCell("ReLU Zeros", "right")],
      [cell("0", { align: "center", bold: true }), cell("CONV3X3"), cell("32×32×3 → 16×16×32 +P"), cell("864 B", { align: "right" }), cell(">> 7", { align: "center" }), cell("0.6%", { align: "right" })],
      [cell("1–2", { align: "center", fill: "F4F4F5" }), cell("CONV3X3", { fill: "F4F4F5" }), cell("16→8 +P, 8×8×32", { fill: "F4F4F5" }), cell("18,432 B", { align: "right", fill: "F4F4F5" }), cell("7 / 8", { align: "center", fill: "F4F4F5" }), cell("40–50%", { align: "right", fill: "F4F4F5" })],
      [cell("3–4", { align: "center", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("GAP_FC + BR", { bold: true, color: "0F766E", fill: "CCFBF1" }), cell("EE 32→4, →PC=11", { bold: true, color: "0F766E", fill: "CCFBF1" }), cell("128 B", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell(">> 5", { align: "center", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("THR=34", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" })],
      [cell("5", { align: "center", bold: true }), cell("CONV3X3"), cell("8×8×32 → 8×8×64"), cell("18,432 B", { align: "right" }), cell(">> 7", { align: "center" }), cell("81.4%", { align: "right", bold: true, color: "0F766E" })],
      [cell("6–7", { align: "center", fill: "F4F4F5" }), cell("DW5 + PW5", { fill: "F4F4F5" }), cell("64 → 64 → 96", { fill: "F4F4F5" }), cell("6,720 B", { align: "right", fill: "F4F4F5" }), cell("7 / 7", { align: "center", fill: "F4F4F5" }), cell("52–57%", { align: "right", fill: "F4F4F5" })],
      [cell("8–10", { align: "center", bold: true, color: "B45309", fill: "FEF3C7" }), cell("DW6+PW6+FC", { bold: true, color: "B45309", fill: "FEF3C7" }), cell("96 → 32 → 4 logits", { bold: true, color: "B45309", fill: "FEF3C7" }), cell("4,064 B", { align: "right", bold: true, color: "B45309", fill: "FEF3C7" }), cell("7 / 5", { align: "center", bold: true, color: "B45309", fill: "FEF3C7" }), cell("62–64%", { align: "right", bold: true, color: "B45309", fill: "FEF3C7" })],
    ];

    s.addTable(rows, {
      x: M, y: 1.15, w: 6.35, h: 3.72,
      colW: [0.65, 1.15, 1.85, 0.9, 0.72, 1.08],
      rowH: [0.42, 0.52, 0.52, 0.56, 0.52, 0.52, 0.56],
    });

    s.addText("Public-Only QAT + CLE", {
      x: 7.05, y: 1.15, w: 2.45, h: 0.34,
      fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "Zero test leakage: ", options: { bold: true } },
      { text: "CIFAR-4 (19k/1k/4k), STL-10 (1.8k/0.2k/3.2k), Oxford-IIIT Pet trainval (balanced 25% each).", options: { breakLine: true } },
      { text: "CLE + INT8 QAT: ", options: { bold: true } },
      { text: "Cross-Layer Equalization + BN folding + power-of-2 shifts.", options: { breakLine: true } },
      { text: "100% unified CAM: ", options: { bold: true } },
      { text: "both exits end at 8×8×32 (2,048 B FM / 2,065 B pkt).", options: {} },
    ], {
      x: 7.05, y: 1.56, w: 2.45, h: 3.3,
      fontSize: 13.5, color: C.text1, bullet: true, paraSpaceAfter: 10, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Total weights: 1,512 × 256-bit conv (48,384 B = 47.25 KB) + 256 B FC = 48,640 B (47.5 KB) + 448 INT32 biases. PC=11..15 = HALT.");
    s.addNotes("[1:35-2:35] Explain why we kept conv1-4 dense and made conv5-6 depthwise-separable, and point out 81.4% ReLU zeros in conv4.");
  }

  // SLIDE 4 / 10: RTL MICROARCHITECTURE & WP486 DATAFLOW
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("2-pixel WP486 SIMD, 4-lane pipelined WB (−72.4% LUTs), and zero-skip run inside 22/45 BRAM36", { placeholder: "title" });

    s.addImage({
      path: path.join(ROOT, "diagrams", "01-rtl-block-diagram.png"),
      x: M, y: 1.15, w: 5.95, h: 2.2,
    });
    s.addImage({
      path: path.join(ROOT, "diagrams", "03-bram-dsp-dataflow.png"),
      x: M, y: 3.43, w: 5.95, h: 1.66,
    });

    s.addText("Key RTL Optimizations", {
      x: 6.65, y: 1.15, w: 2.85, h: 0.34,
      fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "64 MACs/cyc (32 DSPs): ", options: { bold: true } },
      { text: "2 neighboring pixels share 1 weight word via WP486 pre-adder packing.", options: { breakLine: true } },
      { text: "4-lane 2-stage WB: ", options: { bold: true } },
      { text: "u_wb shrunk 2,254 → 623 LUTs (−72.4%), closing 100.0 MHz.", options: { breakLine: true } },
      { text: "4-bank LB + NZ mask: ", options: { bold: true } },
      { text: "registered 1-bit zero-skip check skips all 64 MACs in 1 gate.", options: {} },
    ], {
      x: 6.65, y: 1.56, w: 2.85, h: 3.4,
      fontSize: 14, color: C.text1, bullet: true, paraSpaceAfter: 12, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Modules: early_exit_cnn_top, conv_layer_ctrl, mac_array_2px, wb_postproc_8, line_buffer_4bank, spi_slave, zero7_top, zybo_top.");
    s.addNotes("[2:35-3:40] Walk through the Layer-ISA block diagram and streaming dataflow with WP486, 4-lane WB, and non-zero bitmask skipping.");
  }

  // SLIDE 5 / 10: FSM, 7/7 XSIM & ZERO-SKIP SPEEDUP
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("100 MHz latency hits 0.591 ms (1,693 FPS) with zero-skip saving 22.9% and 7/7 XSim suites bit-exact", { placeholder: "title" });

    s.addChart(pres.charts.BAR, [
      {
        name: "Cycles @ 100 MHz",
        labels: ["Fast Exit\n(0.591 ms)", "C4 Avg THR=34\n(0.713 ms)", "Deep Path\n(0.849 ms)", "IMG 5 No-ZSkip\n(1.151 ms)"],
        values: [59057, 71308, 84914, 115096],
      },
    ], {
      x: M, y: 1.12, w: 5.5, h: 2.6,
      barDir: "col",
      chartColors: ["0F766E", "3F3F46", "B45309", "71717A"],
      barGrouping: "clustered",
      showTitle: true,
      title: "Measured Inference Cycles (Vivado 2026.1 XSim @ 100 MHz)",
      titleFontFace: "+mj-lt",
      titleFontSize: 11.5,
      titleColor: "18181B",
      showLegend: false,
      showValue: true,
      dataLabelPosition: "outEnd",
      dataLabelFontFace: "+mn-lt",
      dataLabelFontSize: 10.5,
      dataLabelColor: "18181B",
      catAxisLabelFontFace: "+mn-lt",
      catAxisLabelFontSize: 9.5,
      catAxisLabelColor: "18181B",
      valAxisLabelFontFace: "+mn-lt",
      valAxisLabelFontSize: 9.5,
      valAxisLabelColor: "52525B",
      valAxisMaxVal: 135000,
      valGridLine: { color: "D4D4D8", size: 0.75 },
      catGridLine: { style: "none" },
      chartArea: { fill: { color: "FFFFFF" } },
    });

    s.addImage({
      path: path.join(ROOT, "diagrams", "02-early-exit-fsm.png"),
      x: M, y: 3.76, w: 5.5, h: 1.38,
    });

    s.addText("7 / 7 XSim Suites Passed", {
      x: 6.22, y: 1.15, w: 3.28, h: 0.34,
      fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "10/10 real images bit-exact: ", options: { bold: true } },
      { text: "5 CIFAR-4 + 5 STL-10 match all 20,480/20,480 FM bytes & checksums.", options: { breakLine: true } },
      { text: "Zero-Skip proof (IMG 5): ", options: { bold: true } },
      { text: "115,096 → 88,710 cyc (−22.9% / 26,386 saved), bit-exact.", options: { breakLine: true } },
      { text: "SPI0 20 MHz + UART E2E: ", options: { bold: true } },
      { text: "3,072 B RX → 2,065 B TX verified bit-for-bit on both buses.", options: { breakLine: true } },
      { text: "Live safety & ISA tests: ", options: { bold: true } },
      { text: "0x5AB5 THR, !busy (0/16 bad), 0x5AC5 PC=4→HALT (62,331 cyc).", options: {} },
    ], {
      x: 6.22, y: 1.54, w: 3.28, h: 3.5,
      fontSize: 13.5, color: C.text1, bullet: true, paraSpaceAfter: 9, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Verified in Vivado 2026.1 XSim (sim/tb_early_exit_cnn.v) vs pure-integer NumPy golden reference.");
    s.addNotes("[3:40-4:45] Highlight 0.591 ms Fast Exit (1,693 FPS), −22.9% Zero-Skip savings on IMG 5, and all 7 automated XSim suites passing bit-exact.");
  }

  // SLIDE 6 / 10: UNBIASED ACCURACY & PARETO SWEEP
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Full-test INT8 accuracy reaches 87.12% on CIFAR-4 and 75.91% on STL-10 real photos", { placeholder: "title" });

    const accRows = [
      [headerCell("Untouched Official Test Set"), headerCell("EE-Only", "right"), headerCell("Deep-Only", "right"), headerCell("Combined (THR=34)", "right"), headerCell("EE Rate", "right"), headerCell("EE-Taken Acc", "right")],
      [cell("CIFAR-4 Full Test (4,000 imgs)", { bold: true }), cell("82.75%", { align: "right" }), cell("87.22%", { align: "right" }), cell("87.12% (−0.10% drop)", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("52.62%", { align: "right", bold: true }), cell("97.20%", { align: "right", bold: true })],
      [cell("STL-10 Real Photos (3,200 imgs)", { bold: true, fill: "F4F4F5" }), cell("72.59%", { align: "right", fill: "F4F4F5" }), cell("75.91%", { align: "right", fill: "F4F4F5" }), cell("75.91% (0.00% drop)", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("43.72%", { align: "right", bold: true, fill: "F4F4F5" }), cell("90.71%", { align: "right", bold: true, fill: "F4F4F5" })],
    ];
    s.addTable(accRows, {
      x: M, y: 1.12, w: 9.0, h: 1.45,
      colW: [2.5, 1.0, 1.1, 2.0, 1.15, 1.25],
      rowH: [0.42, 0.5, 0.5],
    });

    const pRows = [
      [headerCell("UART THR", "right"), headerCell("C4 Exit", "right"), headerCell("C4 Acc", "right"), headerCell("STL Exit", "right"), headerCell("STL Acc", "right"), headerCell("Avg Cyc (ms)", "right")],
      [cell("0 (Fast)", { align: "right" }), cell("100.0%", { align: "right" }), cell("82.75%", { align: "right" }), cell("100.0%", { align: "right" }), cell("72.59%", { align: "right" }), cell("59,057 (0.591)", { align: "right", bold: true })],
      [cell("16", { align: "right", fill: "F4F4F5" }), cell("75.8%", { align: "right", fill: "F4F4F5" }), cell("86.67%", { align: "right", fill: "F4F4F5" }), cell("69.4%", { align: "right", fill: "F4F4F5" }), cell("75.34%", { align: "right", fill: "F4F4F5" }), cell("65,314 (0.653)", { align: "right", fill: "F4F4F5" })],
      [cell("24", { align: "right" }), cell("65.3%", { align: "right" }), cell("87.02%", { align: "right" }), cell("56.7%", { align: "right" }), cell("75.69%", { align: "right" }), cell("68,030 (0.680)", { align: "right" })],
      [cell("34 (Def)", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("52.6%", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("87.12%", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("43.7%", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("75.91%", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" }), cell("71,308 (0.713)", { align: "right", bold: true, color: "0F766E", fill: "CCFBF1" })],
      [cell("32767", { align: "right", fill: "FEF3C7", color: "B45309" }), cell("0.0%", { align: "right", fill: "FEF3C7", color: "B45309" }), cell("87.22%", { align: "right", fill: "FEF3C7", color: "B45309" }), cell("0.0%", { align: "right", fill: "FEF3C7", color: "B45309" }), cell("75.91%", { align: "right", fill: "FEF3C7", color: "B45309" }), cell("84,914 (0.849)", { align: "right", fill: "FEF3C7", color: "B45309" })],
    ];
    s.addTable(pRows, {
      x: M, y: 2.75, w: 6.05, h: 2.28,
      colW: [0.95, 0.85, 0.9, 0.85, 0.9, 1.6],
      rowH: [0.36, 0.36, 0.36, 0.36, 0.42, 0.36],
    });

    s.addText("Key Findings", {
      x: 6.72, y: 2.75, w: 2.78, h: 0.34,
      fontSize: 15.5, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "Zero real-photo drop: ", options: { bold: true } },
      { text: "STL-10 keeps full 75.91% while exiting 43.7% early.", options: { breakLine: true } },
      { text: "KD ablation honesty: ", options: { bold: true } },
      { text: "ResNet-18 KD hit 87.98% C4 / 75.38% STL; kept Run 2 for real photos.", options: { breakLine: true } },
      { text: "Per-class C4: ", options: { bold: true } },
      { text: "81.3 / 85.0 / 90.8 / 91.4% (dog jumped with Pet trainval).", options: {} },
    ], {
      x: 6.72, y: 3.12, w: 2.78, h: 2.0,
      fontSize: 13.2, color: C.text1, bullet: true, paraSpaceAfter: 8, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Unbiased bit-exact INT8 evaluation across all 4,000 official CIFAR-4 and 3,200 official STL-10 test images.");
    s.addNotes("[4:45-5:45] Present full official test-set accuracy, Pareto sweep, and honest ResNet-18 KD ablation decision.");
  }

  // SLIDE 7 / 10: DUAL-BOARD 100.0 MHz POST-ROUTE SIGNOFF
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Real post-route builds close 100.0 MHz on both ZERO7 Spartan-7 and Zybo Z7-10 with DRC-clean bitstreams", { placeholder: "title" });

    s.addChart(pres.charts.BAR, [
      {
        name: "ZERO7 XC7S25 (Primary)",
        labels: ["LUTs\n(6,790)", "FFs\n(7,107)", "DSP48E1\n(32)", "BRAM36\n(22)"],
        values: [46.51, 24.34, 40.00, 48.89],
      },
      {
        name: "Zybo Z7-10 (Prototype)",
        labels: ["LUTs\n(6,776)", "FFs\n(7,090)", "DSP48E1\n(32)", "BRAM36\n(22)"],
        values: [38.50, 20.14, 40.00, 36.67],
      },
    ], {
      x: M, y: 1.15, w: 5.55, h: 3.85,
      barDir: "col",
      barGrouping: "clustered",
      chartColors: ["0F766E", "18181B"],
      showTitle: true,
      title: "Real Post-Route Utilization (% of Device Capacity)",
      titleFontFace: "+mj-lt",
      titleFontSize: 12.5,
      titleColor: "18181B",
      showLegend: true,
      legendPos: "b",
      legendFontFace: "+mn-lt",
      legendFontSize: 10.5,
      showValue: true,
      dataLabelPosition: "outEnd",
      dataLabelFontFace: "+mn-lt",
      dataLabelFontSize: 10,
      dataLabelColor: "18181B",
      catAxisLabelFontFace: "+mn-lt",
      catAxisLabelFontSize: 10.5,
      catAxisLabelColor: "18181B",
      valAxisLabelFontFace: "+mn-lt",
      valAxisLabelFontSize: 10,
      valAxisLabelColor: "52525B",
      valAxisMaxVal: 65,
      valGridLine: { color: "D4D4D8", size: 0.75 },
      catGridLine: { style: "none" },
      chartArea: { fill: { color: "FFFFFF" } },
    });

    s.addText("Post-Route Sign-Off (Vivado 2026.1)", {
      x: 6.28, y: 1.15, w: 3.22, h: 0.34,
      fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "ZERO7 xc7s25csga225-1: ", options: { bold: true } },
      { text: "WNS +0.338 ns (Fmax 103.5 MHz), WHS +0.030 ns, 0.347 W (26.3 °C).", options: { breakLine: true } },
      { text: "Zybo xc7z010clg400-1: ", options: { bold: true } },
      { text: "WNS +0.258 ns (Fmax 102.6 MHz), WHS +0.020 ns, 0.378 W (29.4 °C).", options: { breakLine: true } },
      { text: "Massive headroom: ", options: { bold: true, color: C.accent1 } },
      { text: "53.5% LUTs, 60% DSPs, and 51.1% BRAM36 still free on ZERO7.", options: { breakLine: true } },
      { text: "Both bitstreams ready: ", options: { bold: true } },
      { text: "zero7_top_xc7s25.bit & fpga_board_top_zybo_z7.bit (0 DRC errors).", options: {} },
    ], {
      x: 6.28, y: 1.56, w: 3.22, h: 3.45,
      fontSize: 13.6, color: C.text1, bullet: true, paraSpaceAfter: 9, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Verified real Vivado 2026.1 post-route reports in vivado/*_xc7s25csga225.rpt and vivado/*_xc7z010clg400.rpt.");
    s.addNotes("[5:45-6:45] Both Spartan-7 ZERO7 and Zybo Z7-10 now have REAL post-route Vivado 2026.1 timing closure at 100.0 MHz and DRC-clean bitstreams, with over half the BRAM and LUTs still free on ZERO7.");
  }

  // SLIDE 8 / 10: LIVE WEBSERIAL X-RAY DASHBOARD
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("WebSerial X-Ray dashboard exposes unseen photos, threshold tuning, Zero-Skip, and the 16-entry ISA", { placeholder: "title" });

    s.addImage({
      path: path.join(ROOT, "dashboard", "verify_desktop.png"),
      x: M, y: 1.15, w: 5.55, h: 3.9,
    });

    s.addText("Live Contest-Day Demo Flow", {
      x: 6.28, y: 1.15, w: 3.22, h: 0.34,
      fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "1. Any unseen photo / webcam: ", options: { bold: true } },
      { text: "drag-drop or capture → 32×32 INT8 → TX 0x5AA5 + 3,072 B.", options: { breakLine: true } },
      { text: "2. Live Pareto slider (0x5AB5): ", options: { bold: true, color: C.accent1 } },
      { text: "sweeps Fast Exit (0) to Deep Only (32767) with C4/STL telemetry.", options: { breakLine: true } },
      { text: "3. Zero-Skip (0x5AD5) & Stress: ", options: { bold: true, color: C.accent2 } },
      { text: "toggle Zero-Skip + Noise / Blur / Occlusion to watch cycles & CAM shift.", options: { breakLine: true } },
      { text: "4. Live 16-entry Layer-ISA: ", options: { bold: true } },
      { text: "highlights executed PC 0–4 vs PC 5–10 alongside 8×8×32 thermal CAM.", options: {} },
    ], {
      x: 6.28, y: 1.56, w: 3.22, h: 3.45,
      fontSize: 13.6, color: C.text1, paraSpaceAfter: 9, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Zero-dependency WebSerial dashboard verified in headless Chrome (0 console errors) with dual-path offline mock mode.");
    s.addNotes("[6:45-7:50] Walk judges through the upgraded v3 dashboard: unseen photo upload, live threshold slider, Zero-Skip toggle, stress-test perturbations, and the 16-entry Layer-ISA viewer.");
  }

  // SLIDE 9 / 10: ENGINEERING TRADE-OFFS & LIMITS
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_CONTENT" });
    s.addText("Clean trade-offs keep the RTL student-explainable while leaving clear headroom for board testing", { placeholder: "title" });

    s.addText("Key Architectural Wins", {
      x: M, y: 1.18, w: 4.3, h: 0.34,
      fontSize: 16.5, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "True generality: ", options: { bold: true } },
      { text: "64-bit prog_mem supports any layer graph up to 16 ops and reloads live via SPI0.", options: { breakLine: true } },
      { text: "Balanced resource footprint: ", options: { bold: true } },
      { text: "46.5% LUT, 40% DSP, 48.9% BRAM on ZERO7 at 100.0 MHz (0.347 W).", options: { breakLine: true } },
      { text: "Verified zero-skip & I/O safety: ", options: { bold: true } },
      { text: "−22.9% cycles on IMG 5, !busy guard, 2/3-FF syncs, official Zero7.xdc.", options: {} },
    ], {
      x: M, y: 1.58, w: 4.3, h: 3.35,
      fontSize: 14.5, color: C.text1, bullet: true, paraSpaceAfter: 12, margin: 0, isTextBox: true,
    });

    s.addText("Honest Limits & Next Step", {
      x: 5.15, y: 1.18, w: 4.35, h: 0.34,
      fontSize: 16.5, bold: true, color: C.accent2, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "On-board ZERO7 bring-up: ", options: { bold: true } },
      { text: "bitstream & XDC are verified; physical RPi 5 SPI0 link test awaits board access.", options: { breakLine: true } },
      { text: "UART debug throughput: ", options: { bold: true } },
      { text: "115.2k UART takes 266.7 ms/img; 20 MHz SPI0 cuts RX to ~1.2 ms.", options: { breakLine: true } },
      { text: "32×32 dog vs cat ceiling: ", options: { bold: true } },
      { text: "downscaled STL-10 limits fine texture (63.3% dog vs 85.1% deer).", options: {} },
    ], {
      x: 5.15, y: 1.58, w: 4.35, h: 3.35,
      fontSize: 14.5, color: C.text1, bullet: true, paraSpaceAfter: 12, margin: 0, isTextBox: true,
    });

    addCitation(s, C, "Complete technical handoff in HANDOFF.md; 3-minute script & Judge Q&A in docs/ARCHITECTURE_GUIDE.md.");
    s.addNotes("[7:50-8:45] Address engineering trade-offs honestly: physical ZERO7 RPi SPI0 test pending board access, UART vs SPI0 speed, and 32x32 image detail ceiling.");
  }

  // SLIDE 10 / 10: CONCLUSIONS & REFERENCES
  {
    const s = pres.addSlide({ masterName: "ACADEMIC_DARK" });
    s.addText("CONCLUSIONS & REFERENCES  ·  30TH LSI DESIGN CONTEST (10 / 10)", {
      x: 0.6, y: 0.38, w: 8.8, h: 0.3,
      fontSize: 12, bold: true, color: C.accent3, charSpacing: 1.8, margin: 0, isTextBox: true,
    });
    s.addText("Programmable Layer-ISA INT8 Early-Exit CNN closes 100 MHz on Spartan-7 ZERO7 at 1,693 FPS", {
      x: 0.6, y: 0.72, w: 8.8, h: 0.68,
      fontSize: 22, bold: true, color: C.background1, margin: 0, isTextBox: true,
    });

    s.addText([
      { text: "1. Unbiased public-data accuracy: ", options: { bold: true, color: C.accent3 } },
      { text: "87.12% on full 4,000 CIFAR-4 (52.6% EE) and 75.91% on full 3,200 STL-10 real photos (43.7% EE, 0% drop).", options: { breakLine: true } },
      { text: "2. 7/7 bit-exact XSim suites: ", options: { bold: true, color: C.accent3 } },
      { text: "0.591 ms Fast / 0.849 ms Deep @ 100 MHz, −22.9% zero-skip, 20 MHz SPI0 + UART, live ISA reload.", options: { breakLine: true } },
      { text: "3. Real dual-board post-route bitstreams: ", options: { bold: true, color: C.accent3 } },
      { text: "ZERO7 6,790 LUT (46.5%), 32 DSP (40%), 22/45 BRAM (48.9%), WNS +0.338 ns, 0.347 W, 0 DRC errors.", options: { breakLine: true } },
      { text: "4. Contest-day explainable demo: ", options: { bold: true, color: C.accent3 } },
      { text: "WebSerial X-Ray dashboard with photo upload, live THR/Zero-Skip controls, ISA viewer, and 8×8×32 CAM.", options: {} },
    ], {
      x: 0.6, y: 1.48, w: 8.8, h: 2.32,
      fontSize: 14.8, color: C.background1, paraSpaceAfter: 9, margin: 0, isTextBox: true,
    });

    s.addShape(pres.shapes.RECTANGLE, {
      x: 0.6, y: 3.88, w: 8.8, h: 0.015,
      fill: { color: "52525B" }, line: { color: "52525B", pt: 0 },
    });

    s.addText(
      "[1] Y. Fu et al., Deep Learning with INT8 Optimization on Xilinx Devices (WP486), Xilinx, 2017.  " +
      "[2] S. Teerapittayanon et al., \"BranchyNet,\" ICPR 2016, pp. 2464–2469.\n" +
      "[3] B. Zhou et al., \"Learning Deep Features for Discriminative Localization,\" CVPR 2016, pp. 2921–2929.  " +
      "[4] Howard et al., \"MobileNets,\" 2017.  [5] AMD, DS180, 2020.",
      {
        x: 0.6, y: 3.98, w: 8.8, h: 0.92,
        fontSize: 9.8, color: "D4D4D8", margin: 0, isTextBox: true,
      }
    );

    s.addText("Questions or feedback welcome  ·  Farrell  ·  Artifacts: rtl/ · python/ · vivado/ · dashboard/ · submission/", {
      x: 0.6, y: 4.98, w: 8.8, h: 0.3,
      fontSize: 11.5, color: "A1A1AA", margin: 0, isTextBox: true,
    });
    s.addNotes("[8:45-9:30] Keep Slide 10 visible during the 5-minute Q&A.");
  }

  await pres.writeFile({ fileName: OUT_PPTX });
  await applyTheme(OUT_PPTX, THEME);
  console.log("Built and themed v3 10-slide deck:", OUT_PPTX);
}

build().catch((err) => {
  console.error(err);
  process.exit(1);
});
