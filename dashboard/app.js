(() => {
  "use strict";

  const CLASS_NAMES = ["Cat", "Dog", "Deer", "Horse"];
  const LED_COLORS = [
    { name: "Cyan", hex: "#06b6d4" },
    { name: "Blue", hex: "#2563eb" },
    { name: "Red", hex: "#dc2626" },
    { name: "Amber", hex: "#d97706" },
  ];

  const HW_CONFIG = {
    baudRates: [115200],
    clockHz: 140_000_000,
    rxHeader: [0xaa, 0x55],
    txImgHeader: [0x5a, 0xa5],
    txThrHeader: [0x5a, 0xb5],
    txZskipHeader: [0x5a, 0xd5],
    thrCmdFormat: "i16_le",
    imgWidth: 32,
    imgHeight: 32,
    imgBytes: 3072,
    fmGrid: 8,
    fmChannels: 64,
    camShift: 7,
    defaultFastCycles: 100343,
    defaultDeepCycles: 170424,
    defaultTtaCycles: 330449,
    defaultThreshold: 68,
    defaultTtaThreshold: 264,
    sliderMax: 200,
    alwaysDeepThreshold: 32767,
    autoPlayMs: 1250,
    layers: [
      { id: "conv1", name: "Conv1", sub: "16×16×32", tier: "fast" },
      { id: "conv2", name: "Conv2", sub: "8×8×64", tier: "fast" },
      { id: "conv3", name: "Conv3", sub: "8×8×64", tier: "fast" },
      { id: "ee", name: "EE Head", sub: "BR_EE→16", tier: "fast" },
      { id: "irb1", name: "IRB1+Res", sub: "64→192→64", tier: "deep" },
      { id: "irb2", name: "IRB2+Res", sub: "64→256→64", tier: "deep" },
      { id: "deep", name: "Deep Head", sub: "GAP+FC", tier: "deep" },
      { id: "tta", name: "Tier-3 TTA", sub: "H-Flip×2", tier: "tta" },
    ],
    isa: [
      { pc: 0, op: "CONV3X3", detail: "3→32+P", group: "fast" },
      { pc: 1, op: "CONV3X3", detail: "32→64+P", group: "fast" },
      { pc: 2, op: "CONV3X3", detail: "64→64", group: "fast" },
      { pc: 3, op: "GAP_FC", detail: "EE 64→4", group: "fast" },
      { pc: 4, op: "BR_EE", detail: "→PC=16", group: "fast" },
      { pc: 5, op: "RES_ADD", detail: "SAVE skip", group: "res" },
      { pc: 6, op: "PW1X1", detail: "64→192", group: "deep" },
      { pc: 7, op: "DW3X3", detail: "192→192", group: "deep" },
      { pc: 8, op: "PW1X1", detail: "192→64 L", group: "deep" },
      { pc: 9, op: "RES_ADD", detail: "ADD+ReLU", group: "res" },
      { pc: 10, op: "RES_ADD", detail: "SAVE skip", group: "res" },
      { pc: 11, op: "PW1X1", detail: "64→256", group: "deep" },
      { pc: 12, op: "DW3X3", detail: "256→256", group: "deep" },
      { pc: 13, op: "PW1X1", detail: "256→64 L", group: "deep" },
      { pc: 14, op: "RES_ADD", detail: "ADD+ReLU", group: "res" },
      { pc: 15, op: "GAP_FC", detail: "DP 64→4", group: "deep" },
      { pc: 16, op: "HALT", detail: "CAM+TX", group: "fast" },
    ],
  };

  function getFmBytes() {
    return HW_CONFIG.fmGrid * HW_CONFIG.fmGrid * HW_CONFIG.fmChannels;
  }

  function getPacketLen(compactMode) {
    const isCompact = compactMode === undefined ? state.compactMode : Boolean(compactMode);
    return isCompact ? 24 + 64 + 1 : 24 + getFmBytes() + 1;
  }

  const THERMAL_STOPS = [
    [0.0, 11, 13, 18],
    [0.22, 95, 22, 18],
    [0.46, 182, 52, 16],
    [0.7, 234, 122, 22],
    [0.88, 246, 199, 60],
    [1.0, 255, 249, 220],
  ];

  const STRESS_LEVELS = {
    low: { noiseSigma: 14, blurPasses: 1, occludeSize: 8, marginPenalty: 0.25 },
    med: { noiseSigma: 28, blurPasses: 2, occludeSize: 11, marginPenalty: 0.55 },
    high: { noiseSigma: 46, blurPasses: 3, occludeSize: 14, marginPenalty: 0.85 },
  };

  const THERMAL_LUT = buildThermalLut();

  const dom = {
    connBadge: document.getElementById("connBadge"),
    dataSourceBadge: document.getElementById("dataSourceBadge"),
    pktStatsBadge: document.getElementById("pktStatsBadge"),
    baudSelect: document.getElementById("baudSelect"),
    connectBtn: document.getElementById("connectBtn"),
    sendFrameBtn: document.getElementById("sendFrameBtn"),
    zeroSkipToggle: document.getElementById("zeroSkipToggle"),
    ttaToggle: document.getElementById("ttaToggle"),
    compactToggle: document.getElementById("compactToggle"),
    mockToggle: document.getElementById("mockToggle"),
    autoPlayBtn: document.getElementById("autoPlayBtn"),
    resetStatsBtn: document.getElementById("resetStatsBtn"),
    statusMessage: document.getElementById("statusMessage"),
    activeSampleMeta: document.getElementById("activeSampleMeta"),
    photoFileInput: document.getElementById("photoFileInput"),
    uploadPhotoBtn: document.getElementById("uploadPhotoBtn"),
    webcamBtn: document.getElementById("webcamBtn"),
    clearCustomBtn: document.getElementById("clearCustomBtn"),
    webcamDrawer: document.getElementById("webcamDrawer"),
    webcamVideo: document.getElementById("webcamVideo"),
    captureSnapBtn: document.getElementById("captureSnapBtn"),
    closeWebcamBtn: document.getElementById("closeWebcamBtn"),
    sampleGrid: document.getElementById("sampleGrid"),
    previewModeBadge: document.getElementById("previewModeBadge"),
    ttaBadge: document.getElementById("ttaBadge"),
    lowConfBadge: document.getElementById("lowConfBadge"),
    activeHeadBadge: document.getElementById("activeHeadBadge"),
    inputDropCard: document.getElementById("inputDropCard"),
    inputCardTitle: document.getElementById("inputCardTitle"),
    int8StatsTag: document.getElementById("int8StatsTag"),
    inputFootNote: document.getElementById("inputFootNote"),
    inputCanvas: document.getElementById("inputCanvas"),
    camCanvas: document.getElementById("camCanvas"),
    camTitle: document.getElementById("camTitle"),
    camModeTag: document.getElementById("camModeTag"),
    camFootNote: document.getElementById("camFootNote"),
    camRangeReadout: document.getElementById("camRangeReadout"),
    opacitySlider: document.getElementById("opacitySlider"),
    opacityValue: document.getElementById("opacityValue"),
    classInspector: document.getElementById("classInspector"),
    rawGridToggle: document.getElementById("rawGridToggle"),
    bboxToggle: document.getElementById("bboxToggle"),
    stressSummary: document.getElementById("stressSummary"),
    stressNoiseBtn: document.getElementById("stressNoiseBtn"),
    stressBlurBtn: document.getElementById("stressBlurBtn"),
    stressOccludeBtn: document.getElementById("stressOccludeBtn"),
    stressStrengthGroup: document.getElementById("stressStrengthGroup"),
    stressRerollBtn: document.getElementById("stressRerollBtn"),
    stressResetBtn: document.getElementById("stressResetBtn"),
    truthMatchBadge: document.getElementById("truthMatchBadge"),
    predClassName: document.getElementById("predClassName"),
    pathIndicator: document.getElementById("pathIndicator"),
    pathMainLabel: document.getElementById("pathMainLabel"),
    pathSubLabel: document.getElementById("pathSubLabel"),
    marginReadout: document.getElementById("marginReadout"),
    marginFill: document.getElementById("marginFill"),
    thresholdMarker: document.getElementById("thresholdMarker"),
    marginDecision: document.getElementById("marginDecision"),
    thresholdValTag: document.getElementById("thresholdValTag"),
    thresholdSlider: document.getElementById("thresholdSlider"),
    thresholdSliderVal: document.getElementById("thresholdSliderVal"),
    thrCmdBadge: document.getElementById("thrCmdBadge"),
    thrFastPresetBtn: document.getElementById("thrFastPresetBtn"),
    thrDefaultPresetBtn: document.getElementById("thrDefaultPresetBtn"),
    thrDeepPresetBtn: document.getElementById("thrDeepPresetBtn"),
    paretoReadout: document.getElementById("paretoReadout"),
    logitChart: document.getElementById("logitChart"),
    clockRateSelect: document.getElementById("clockRateSelect"),
    cycleCountVal: document.getElementById("cycleCountVal"),
    latencyLabel: document.getElementById("latencyLabel"),
    latencyMsVal: document.getElementById("latencyMsVal"),
    instSpeedupVal: document.getElementById("instSpeedupVal"),
    baselineLabel: document.getElementById("baselineLabel"),
    avgSpeedupVal: document.getElementById("avgSpeedupVal"),
    streamCountLabel: document.getElementById("streamCountLabel"),
    exitRatioText: document.getElementById("exitRatioText"),
    exitRatioFill: document.getElementById("exitRatioFill"),
    skippedCyclesVal: document.getElementById("skippedCyclesVal"),
    ledColorTag: document.getElementById("ledColorTag"),
    protocolTelemetry: document.getElementById("protocolTelemetry"),
    pipelineSummary: document.getElementById("pipelineSummary"),
    pipelineStages: document.getElementById("pipelineStages"),
    isaGrid: document.getElementById("isaGrid"),
    hwTargetsVal: document.getElementById("hwTargetsVal"),
    hwDspVal: document.getElementById("hwDspVal"),
    hwBramVal: document.getElementById("hwBramVal"),
    hwUartVal: document.getElementById("hwUartVal"),
  };

  const offscreen32 = document.createElement("canvas");
  offscreen32.width = 32;
  offscreen32.height = 32;
  const offscreen32Ctx = offscreen32.getContext("2d", { willReadFrequently: true });
  const inputCtx = dom.inputCanvas.getContext("2d");
  const camCtx = dom.camCanvas.getContext("2d", { willReadFrequently: true });

  const state = {
    dataset: null,
    dataSource: "fallback",
    mockMode: true,
    zeroSkipEn: true,
    ttaEn: true,
    compactMode: false,
    showBbox: true,
    selectedSampleIdx: 0,
    customImage: null,
    opacity: 0.62,
    inspectClass: "pred",
    rawGrid: false,
    autoPlayTimer: null,
    activeThreshold: HW_CONFIG.defaultThreshold,
    thrDebounceTimer: null,
    stress: {
      noise: false,
      blur: false,
      occlude: false,
      strength: "med",
      seed: 1337,
    },
    webcamStream: null,
    lastRgb: null,
    lastPacket: null,
    lastMockKind: "bitexact",
    serial: {
      port: null,
      reader: null,
      reading: false,
      connected: false,
      baudRate: HW_CONFIG.baudRates[0],
    },
    stats: {
      packetsOk: 0,
      checksumErrors: 0,
      totalFrames: 0,
      fastFrames: 0,
      totalCycles: 0,
      fastBaseline: HW_CONFIG.defaultFastCycles,
      deepBaseline: HW_CONFIG.defaultDeepCycles,
    },
  };

  class PacketParser {
    constructor(onPacket, onChecksumError) {
      this.onPacket = onPacket;
      this.onChecksumError = onChecksumError;
      this.buf = new Uint8Array(8192);
      this.len = 0;
    }

    reset() {
      this.len = 0;
    }

    push(chunk) {
      if (!chunk || chunk.length === 0) return;
      if (this.len + chunk.length > this.buf.length) {
        const grown = new Uint8Array(Math.max(this.buf.length * 2, this.len + chunk.length));
        grown.set(this.buf.subarray(0, this.len));
        this.buf = grown;
      }
      this.buf.set(chunk, this.len);
      this.len += chunk.length;
      this.parseAvailable();
    }

    consume(n) {
      if (n <= 0) return;
      if (n >= this.len) {
        this.len = 0;
        return;
      }
      this.buf.copyWithin(0, n, this.len);
      this.len -= n;
    }

    parseAvailable() {
      const fmBytes = getFmBytes();
      const [hdr0, hdr1] = HW_CONFIG.rxHeader;

      while (this.len >= 4) {
        let syncIdx = -1;
        for (let i = 0; i <= this.len - 2; i++) {
          if (this.buf[i] === hdr0 && this.buf[i + 1] === hdr1) {
            syncIdx = i;
            break;
          }
        }

        if (syncIdx === -1) {
          const keepLast = this.buf[this.len - 1] === hdr0 ? 1 : 0;
          this.consume(this.len - keepLast);
          return;
        }

        if (syncIdx > 0) {
          this.consume(syncIdx);
        }

        if (this.len < 4) {
          return;
        }

        const flags = this.buf[3];
        const compactMode = (flags & 0x08) !== 0 ? 1 : 0;
        const pktLen = compactMode ? 89 : 24 + fmBytes + 1;

        if (this.len < pktLen) {
          return;
        }

        let sum = 0;
        for (let i = 2; i < pktLen - 1; i++) {
          sum = (sum + this.buf[i]) & 0xff;
        }
        const rxChecksum = this.buf[pktLen - 1];

        if (sum !== rxChecksum) {
          this.onChecksumError(sum, rxChecksum);
          this.consume(2);
          continue;
        }

        const view = new DataView(this.buf.buffer, this.buf.byteOffset, pktLen);
        const predClass = this.buf[2] & 0x03;
        const exitFlag = flags & 0x01;
        const ttaUsed = (flags >> 1) & 0x01;
        const lowConf = (flags >> 2) & 0x01;
        const cycleCount = view.getUint32(4, true);
        const skippedCycles = view.getUint32(8, true);
        const logits = [
          view.getInt16(12, true),
          view.getInt16(14, true),
          view.getInt16(16, true),
          view.getInt16(18, true),
        ];
        const bbox = [this.buf[20], this.buf[21], this.buf[22], this.buf[23]];

        let fm = null;
        let hwCam = null;
        if (compactMode) {
          hwCam = new Uint8Array(64);
          for (let i = 0; i < 64; i++) {
            hwCam[i] = this.buf[24 + i];
          }
        } else {
          fm = new Int8Array(fmBytes);
          for (let i = 0; i < fmBytes; i++) {
            const b = this.buf[24 + i];
            fm[i] = b > 127 ? b - 256 : b;
          }
        }

        this.consume(pktLen);
        this.onPacket({
          predClass,
          exitFlag,
          ttaUsed,
          lowConf,
          compactMode,
          cycleCount,
          skippedCycles,
          logits,
          bbox,
          fm,
          hwCam,
          pktLen,
          checksum: rxChecksum,
        });
      }
    }
  }

  const parser = new PacketParser(handleParsedPacket, handleChecksumError);

  function buildThermalLut() {
    const lut = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let s0 = THERMAL_STOPS[0];
      let s1 = THERMAL_STOPS[THERMAL_STOPS.length - 1];
      for (let k = 0; k < THERMAL_STOPS.length - 1; k++) {
        if (t >= THERMAL_STOPS[k][0] && t <= THERMAL_STOPS[k + 1][0]) {
          s0 = THERMAL_STOPS[k];
          s1 = THERMAL_STOPS[k + 1];
          break;
        }
      }
      const span = Math.max(1e-6, s1[0] - s0[0]);
      const f = (t - s0[0]) / span;
      lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
      lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
      lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
    }
    return lut;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function clampInt(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function computeTop2Margin(logits) {
    let top1Val = logits[0];
    let top1Idx = 0;
    let top2Val = -32768;
    for (let i = 1; i < 4; i++) {
      if (logits[i] > top1Val) {
        top2Val = top1Val;
        top1Val = logits[i];
        top1Idx = i;
      } else if (logits[i] > top2Val) {
        top2Val = logits[i];
      }
    }
    return { pred: top1Idx, margin: top1Val - top2Val };
  }

  function encodeResultPacket(opts) {
    const {
      predClass,
      exitFlag,
      ttaUsed = 0,
      lowConf = 0,
      compactMode = 0,
      cycleCount,
      skippedCycles = 0,
      logits,
      bbox = [1, 1, 6, 6],
      fm = null,
      hwCam = null,
    } = opts;
    const isCompact = Boolean(compactMode);
    const fmBytes = getFmBytes();
    const pktLen = isCompact ? 89 : 24 + fmBytes + 1;
    const pkt = new Uint8Array(pktLen);
    const view = new DataView(pkt.buffer);
    pkt[0] = HW_CONFIG.rxHeader[0];
    pkt[1] = HW_CONFIG.rxHeader[1];
    pkt[2] = predClass & 0x03;
    pkt[3] =
      (exitFlag & 1) |
      ((ttaUsed & 1) << 1) |
      ((lowConf & 1) << 2) |
      ((isCompact ? 1 : 0) << 3);
    view.setUint32(4, cycleCount >>> 0, true);
    view.setUint32(8, skippedCycles >>> 0, true);
    for (let c = 0; c < 4; c++) {
      view.setInt16(12 + c * 2, logits[c] | 0, true);
    }
    for (let b = 0; b < 4; b++) {
      pkt[20 + b] = clampInt(bbox[b] | 0, 0, 7);
    }
    if (isCompact) {
      for (let i = 0; i < 64; i++) {
        pkt[24 + i] = clampInt((hwCam && hwCam[i]) || 0, 0, 255);
      }
    } else {
      for (let i = 0; i < fmBytes; i++) {
        pkt[24 + i] = ((fm && fm[i]) || 0) & 0xff;
      }
    }
    let sum = 0;
    for (let i = 2; i < pktLen - 1; i++) {
      sum = (sum + pkt[i]) & 0xff;
    }
    pkt[pktLen - 1] = sum;
    return pkt;
  }

  function buildFlagsCommand() {
    const flagByte =
      (state.zeroSkipEn ? 0x01 : 0x00) |
      (state.ttaEn ? 0x02 : 0x00) |
      (state.compactMode ? 0x04 : 0x00);
    return new Uint8Array([HW_CONFIG.txZskipHeader[0], HW_CONFIG.txZskipHeader[1], flagByte]);
  }

  function buildThresholdCommand(thr) {
    const clamped = clampInt(Math.round(thr), 0, 255);
    if (HW_CONFIG.thrCmdFormat === "u8") {
      return new Uint8Array([HW_CONFIG.txThrHeader[0], HW_CONFIG.txThrHeader[1], clamped]);
    }
    const clamped16 = clampInt(Math.round(thr), 0, 32767);
    return new Uint8Array([
      HW_CONFIG.txThrHeader[0],
      HW_CONFIG.txThrHeader[1],
      clamped16 & 0xff,
      (clamped16 >> 8) & 0xff,
    ]);
  }

  function formatHexBytes(bytes) {
    return Array.from(bytes)
      .map((b) => `0x${b.toString(16).toUpperCase().padStart(2, "0")}`)
      .join(" ");
  }

  function isStressActive() {
    return state.stress.noise || state.stress.blur || state.stress.occlude;
  }

  function applyStressToRgb(baseRgb) {
    if (!baseRgb) return null;
    const out = new Uint8Array(HW_CONFIG.imgBytes);
    for (let i = 0; i < HW_CONFIG.imgBytes; i++) {
      out[i] = clampInt(baseRgb[i], 0, 255);
    }
    if (!isStressActive()) return out;

    const cfg = STRESS_LEVELS[state.stress.strength] || STRESS_LEVELS.med;

    if (state.stress.blur) {
      let src = out;
      for (let pass = 0; pass < cfg.blurPasses; pass++) {
        const tmp = new Uint8Array(HW_CONFIG.imgBytes);
        for (let y = 0; y < 32; y++) {
          for (let x = 0; x < 32; x++) {
            for (let c = 0; c < 3; c++) {
              let acc = 0;
              let cnt = 0;
              for (let dy = -1; dy <= 1; dy++) {
                const yy = y + dy;
                if (yy < 0 || yy >= 32) continue;
                for (let dx = -1; dx <= 1; dx++) {
                  const xx = x + dx;
                  if (xx < 0 || xx >= 32) continue;
                  acc += src[(yy * 32 + xx) * 3 + c];
                  cnt++;
                }
              }
              tmp[(y * 32 + x) * 3 + c] = Math.round(acc / cnt);
            }
          }
        }
        src = tmp;
      }
      out.set(src);
    }

    if (state.stress.noise) {
      const rand = mulberry32(state.stress.seed);
      const sigma = cfg.noiseSigma;
      for (let i = 0; i < HW_CONFIG.imgBytes; i += 2) {
        const u1 = Math.max(1e-6, rand());
        const u2 = rand();
        const mag = Math.sqrt(-2 * Math.log(u1)) * sigma;
        const z0 = mag * Math.cos(2 * Math.PI * u2);
        const z1 = mag * Math.sin(2 * Math.PI * u2);
        out[i] = clampInt(Math.round(out[i] + z0), 0, 255);
        if (i + 1 < HW_CONFIG.imgBytes) {
          out[i + 1] = clampInt(Math.round(out[i + 1] + z1), 0, 255);
        }
      }
    }

    if (state.stress.occlude) {
      const size = cfg.occludeSize;
      const x0 = Math.floor((32 - size) / 2);
      const y0 = Math.floor((32 - size) / 2);
      for (let y = y0; y < y0 + size; y++) {
        for (let x = x0; x < x0 + size; x++) {
          const p = (y * 32 + x) * 3;
          out[p] = 18;
          out[p + 1] = 20;
          out[p + 2] = 24;
        }
      }
    }

    return out;
  }

  function getActiveBaseRgb() {
    if (state.customImage) {
      return state.customImage.rgb;
    }
    const sample = state.dataset && state.dataset.samples[state.selectedSampleIdx];
    return sample ? sample.rgb : null;
  }

  function getProcessedRgb() {
    return applyStressToRgb(getActiveBaseRgb());
  }

  function rgbToInt8Bytes(rgbU8) {
    const out = new Uint8Array(HW_CONFIG.imgBytes);
    let minVal = 127;
    let maxVal = -128;
    for (let i = 0; i < HW_CONFIG.imgBytes; i++) {
      const s = clampInt(rgbU8[i] - 128, -128, 127);
      if (s < minVal) minVal = s;
      if (s > maxVal) maxVal = s;
      out[i] = s & 0xff;
    }
    return { bytes: out, minVal, maxVal };
  }

  function buildFallbackDataset() {
    const ch = HW_CONFIG.fmChannels;
    const fcEeWeights = Array.from({ length: 4 }, (_, c) =>
      Array.from({ length: ch }, (_, k) => ((k % 4) === c ? 56 - Math.floor(k / 8) * 5 : -18))
    );
    const fcDeepWeights = Array.from({ length: 4 }, (_, c) =>
      Array.from({ length: ch }, (_, k) => ((k % 4) === c ? 68 - Math.floor(k / 8) * 4 : -22))
    );

    const specs = [
      { id: 0, cls: 0, eeMargin: 88, cx: 16, cy: 15, bg: [58, 76, 84], fg: [216, 162, 102], source: "cifar4" },
      { id: 1, cls: 1, eeMargin: 76, cx: 15, cy: 17, bg: [86, 114, 74], fg: [176, 128, 86], source: "cifar4" },
      { id: 2, cls: 2, eeMargin: 94, cx: 17, cy: 16, bg: [64, 98, 62], fg: [188, 146, 98], source: "cifar4" },
      { id: 3, cls: 3, eeMargin: 102, cx: 16, cy: 16, bg: [112, 148, 178], fg: [122, 82, 58], source: "cifar4" },
      { id: 4, cls: 2, eeMargin: 72, cx: 18, cy: 14, bg: [92, 84, 76], fg: [212, 206, 198], source: "stl10" },
      { id: 5, cls: 0, eeMargin: 36, cx: 14, cy: 17, bg: [104, 108, 96], fg: [148, 112, 84], source: "stl10" },
      { id: 6, cls: 1, eeMargin: 28, cx: 16, cy: 18, bg: [76, 92, 66], fg: [158, 124, 86], source: "stl10" },
      { id: 7, cls: 2, eeMargin: 44, cx: 15, cy: 16, bg: [96, 112, 88], fg: [94, 70, 56], source: "cifar4" },
      { id: 8, cls: 3, eeMargin: 18, cx: 17, cy: 17, bg: [78, 82, 88], fg: [164, 134, 108], source: "stl10" },
      { id: 9, cls: 0, eeMargin: 32, cx: 18, cy: 15, bg: [126, 140, 148], fg: [186, 152, 118], source: "cifar4" },
    ];

    const samples = specs.map((spec) => {
      const rgb = synthesizeSprite32(spec);
      const eeFm = synthesizeFeatureMap(spec, true);
      const deepFm = synthesizeFeatureMap(spec, false);
      const eeLogits = [0, 1, 2, 3].map((c) => (c === spec.cls ? spec.eeMargin - 4 : -4 - c));
      const deepLogits = [0, 1, 2, 3].map((c) => (c === spec.cls ? spec.eeMargin * 6 + 60 : -18 - c * 4));
      const exitFlag = spec.eeMargin >= HW_CONFIG.defaultThreshold ? 1 : 0;
      const deepMargin = computeTop2Margin(deepLogits).margin;
      const ttaUsed = exitFlag === 0 && deepMargin < HW_CONFIG.defaultTtaThreshold ? 1 : 0;

      return {
        id: spec.id,
        source: spec.source,
        true_class: spec.cls,
        true_label: CLASS_NAMES[spec.cls].toLowerCase(),
        pred_class: spec.cls,
        pred_label: CLASS_NAMES[spec.cls].toLowerCase(),
        exit_flag: exitFlag,
        tta_used: ttaUsed,
        margin: exitFlag ? spec.eeMargin : deepMargin,
        ee_margin: spec.eeMargin,
        logits: exitFlag ? eeLogits : deepLogits,
        ee_logits: eeLogits,
        deep_logits: deepLogits,
        rgb,
        fm: exitFlag ? eeFm : deepFm,
        ee_fm: eeFm,
        deep_fm: deepFm,
        cycles: exitFlag
          ? HW_CONFIG.defaultFastCycles
          : ttaUsed
            ? HW_CONFIG.defaultTtaCycles
            : HW_CONFIG.defaultDeepCycles,
      };
    });

    return {
      classes: ["cat", "dog", "deer", "horse"],
      fm_channels: HW_CONFIG.fmChannels,
      cam_shift: HW_CONFIG.camShift,
      clock_hz: HW_CONFIG.clockHz,
      ee_threshold: HW_CONFIG.defaultThreshold,
      tta_threshold: HW_CONFIG.defaultTtaThreshold,
      fast_cycles: HW_CONFIG.defaultFastCycles,
      deep_cycles: HW_CONFIG.defaultDeepCycles,
      tta_cycles: HW_CONFIG.defaultTtaCycles,
      fc_ee_weights: fcEeWeights,
      fc_deep_weights: fcDeepWeights,
      samples,
    };
  }

  function hash2d(x, y, seed) {
    let n = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
    n = (n ^ (n >>> 13)) * 1274126177;
    return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
  }

  function synthesizeSprite32(spec) {
    const rgb = new Array(HW_CONFIG.imgBytes);
    const { cx, cy, bg, fg, cls, id } = spec;
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const n = (hash2d(x, y, id + 11) - 0.5) * 16;
        let r = bg[0] + n;
        let g = bg[1] + n;
        let b = bg[2] + n;
        const body = (dx * dx) / (40 + cls * 6) + (dy * dy) / 36 <= 1;
        if (body) {
          r = fg[0] + n;
          g = fg[1] + n;
          b = fg[2] + n;
        }
        const idx = (y * 32 + x) * 3;
        rgb[idx] = clampInt(Math.round(r), 0, 255);
        rgb[idx + 1] = clampInt(Math.round(g), 0, 255);
        rgb[idx + 2] = clampInt(Math.round(b), 0, 255);
      }
    }
    return rgb;
  }

  function synthesizeFeatureMap(spec, isEe) {
    const chCount = HW_CONFIG.fmChannels;
    const fm = new Array(64 * chCount).fill(0);
    const gx = spec.cx / 4;
    const gy = spec.cy / 4;
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        const d2 = (x + 0.5 - gx) ** 2 + (y + 0.5 - gy) ** 2;
        const blob = Math.exp(-d2 / (isEe ? 6.5 : 4.2));
        for (let ch = 0; ch < chCount; ch++) {
          let v = 4 + hash2d(x * 3 + ch, y * 5 + spec.id, isEe ? 19 : 73) * 10;
          if (ch % 4 === spec.cls) {
            v += blob * (isEe ? 78 : 108);
          }
          fm[(y * 8 + x) * chCount + ch] = clampInt(Math.round(v), 0, 127);
        }
      }
    }
    return fm;
  }

  function setStatus(text) {
    dom.statusMessage.textContent = text;
  }

  function renderPipelineNodes() {
    dom.pipelineStages.innerHTML = "";
    dom.pipelineStages.style.gridTemplateColumns = `repeat(${HW_CONFIG.layers.length}, minmax(0, 1fr))`;
    HW_CONFIG.layers.forEach((layer) => {
      const span = document.createElement("span");
      span.className = "pipe-node";
      span.dataset.stage = layer.id;
      span.innerHTML = `${layer.name}<small>${layer.sub}</small>`;
      dom.pipelineStages.appendChild(span);
    });
  }

  function syncBaudOptions() {
    dom.baudSelect.innerHTML = "";
    HW_CONFIG.baudRates.forEach((rate, idx) => {
      const opt = document.createElement("option");
      opt.value = String(rate);
      opt.textContent = `${rate} (RTL)`;
      if (idx === 0) opt.selected = true;
      dom.baudSelect.appendChild(opt);
    });
    state.serial.baudRate = HW_CONFIG.baudRates[0];
  }

  function syncHardwareLabels() {
    const mhz = (HW_CONFIG.clockHz / 1_000_000).toFixed(0);
    if (dom.clockRateSelect) {
      const clkVal = String(HW_CONFIG.clockHz);
      if (!Array.from(dom.clockRateSelect.options).some((opt) => opt.value === clkVal)) {
        const opt = document.createElement("option");
        opt.value = clkVal;
        opt.textContent = `${mhz} MHz (ZERO7 Phase 2)`;
        dom.clockRateSelect.insertBefore(opt, dom.clockRateSelect.firstChild);
      }
      dom.clockRateSelect.value = clkVal;
    }
    dom.latencyLabel.textContent = `Latency @ ${mhz} MHz`;
    const thrBytes = formatHexBytes(buildThresholdCommand(state.activeThreshold));
    dom.thrCmdBadge.textContent = `TX ${thrBytes}`;
    if (dom.hwTargetsVal) {
      dom.hwTargetsVal.textContent = `ZERO7 Spartan-7 (xc7s25csga225-1) @ ${mhz} MHz`;
    }
    if (dom.hwDspVal) {
      dom.hwDspVal.textContent = "32 DSP48E1 (64 MAC/cyc WP486 · 40% cap) · 9,253 LUTs · 0.391 W SAIF";
    }
    if (dom.hwBramVal) {
      dom.hwBramVal.textContent = "42.5 / 45 BRAM36 (94.4% S7-25) · 115.28 KB Weights · 4 KB fm_skip";
    }
    const fullLenStr = getPacketLen(false).toLocaleString("en-US");
    dom.hwUartVal.textContent =
      `SPI0 20M / UART 115.2k · 0x5AA5/B5/C5/D5 · RX ${state.compactMode ? "89B (Compact)" : `${fullLenStr}B / 89B`}`;
  }

  function updateConnectionUI() {
    const { connected, baudRate } = state.serial;
    const serialSupported = "serial" in navigator;

    dom.connectBtn.disabled = !serialSupported;
    dom.baudSelect.disabled = connected || HW_CONFIG.baudRates.length <= 1;
    dom.sendFrameBtn.disabled = !connected;

    if (!serialSupported) {
      dom.connectBtn.textContent = "WebSerial Unavailable";
    } else {
      dom.connectBtn.textContent = connected ? "Disconnect FPGA" : "Connect FPGA";
    }

    dom.connBadge.className = "badge";
    if (connected && !state.mockMode) {
      dom.connBadge.classList.add("badge-connected");
      dom.connBadge.textContent = `FPGA · ${baudRate}`;
    } else if (connected && state.mockMode) {
      dom.connBadge.classList.add("badge-mock");
      dom.connBadge.textContent = "MOCK · LINK READY";
    } else if (state.mockMode) {
      dom.connBadge.classList.add("badge-mock");
      dom.connBadge.textContent = "MOCK MODE";
    } else {
      dom.connBadge.classList.add("badge-error");
      dom.connBadge.textContent = "DISCONNECTED";
    }

    dom.dataSourceBadge.textContent =
      state.dataSource === "json" ? "DATA: mock_data.json" : "DATA: BUILT-IN FALLBACK";
    dom.pktStatsBadge.textContent = `PKT ${state.stats.packetsOk} · ERR ${state.stats.checksumErrors}`;
  }

  function drawRgbToCanvas(ctx, rgbU8, size) {
    const imgData = offscreen32Ctx.createImageData(32, 32);
    const dst = imgData.data;
    for (let p = 0; p < 1024; p++) {
      dst[p * 4] = rgbU8[p * 3];
      dst[p * 4 + 1] = rgbU8[p * 3 + 1];
      dst[p * 4 + 2] = rgbU8[p * 3 + 2];
      dst[p * 4 + 3] = 255;
    }
    offscreen32Ctx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, size, size);
    ctx.drawImage(offscreen32, 0, 0, size, size);
  }

  function updateInt8Readout(rgbU8) {
    if (!rgbU8) return;
    const { minVal, maxVal } = rgbToInt8Bytes(rgbU8);
    dom.int8StatsTag.textContent = `INT8 [${minVal}..${maxVal}]`;
  }

  function getSampleExitForThreshold(sample, thr) {
    if (Number.isFinite(sample.ee_margin)) {
      return sample.ee_margin >= thr ? 1 : 0;
    }
    if (Array.isArray(sample.ee_logits)) {
      return computeTop2Margin(sample.ee_logits).margin >= thr ? 1 : 0;
    }
    if (sample.exit_flag === 1 && Number.isFinite(sample.margin)) {
      return sample.margin >= thr ? 1 : 0;
    }
    return sample.exit_flag === 1 && thr <= (state.dataset ? state.dataset.ee_threshold : HW_CONFIG.defaultThreshold)
      ? 1
      : 0;
  }

  function renderSamplePicker() {
    dom.sampleGrid.innerHTML = "";
    const samples = state.dataset.samples;
    const thr = state.activeThreshold;

    samples.forEach((sample, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const isSelected = !state.customImage && idx === state.selectedSampleIdx;
      btn.className = "sample-btn" + (isSelected ? " is-selected" : "");
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", String(isSelected));
      btn.dataset.idx = String(idx);

      const thumb = document.createElement("canvas");
      thumb.width = 32;
      thumb.height = 32;
      thumb.className = "sample-thumb";
      drawRgbToCanvas(thumb.getContext("2d"), sample.rgb, 32);

      const label = document.createElement("span");
      label.className = "sample-name";
      label.textContent = `#${sample.id} ${CLASS_NAMES[sample.true_class]}`;

      const tags = document.createElement("div");
      tags.className = "sample-tags";

      const isFast = getSampleExitForThreshold(sample, thr) === 1;
      const isTta = !isFast && state.ttaEn && Boolean(sample.tta_used);
      const pathTag = document.createElement("span");
      pathTag.className = `sample-tag ${isFast ? "tag-fast" : isTta ? "tag-tta" : "tag-deep"}`;
      pathTag.textContent = isFast ? "FAST" : isTta ? "TTA" : "DEEP";
      tags.appendChild(pathTag);

      if (sample.source) {
        const srcTag = document.createElement("span");
        srcTag.className = "sample-tag tag-src";
        srcTag.textContent = sample.source.toUpperCase().replace("CIFAR4", "C4");
        tags.appendChild(srcTag);
      }

      btn.append(thumb, label, tags);
      btn.addEventListener("click", () => selectSample(idx, true));
      dom.sampleGrid.appendChild(btn);
    });
  }

  function updateSampleSelectionUI() {
    const buttons = dom.sampleGrid.querySelectorAll(".sample-btn");
    const thr = state.activeThreshold;
    buttons.forEach((btn, idx) => {
      const active = !state.customImage && idx === state.selectedSampleIdx;
      btn.classList.toggle("is-selected", active);
      btn.setAttribute("aria-selected", String(active));
      const sample = state.dataset.samples[idx];
      if (sample) {
        const pathTag = btn.querySelector(".tag-fast, .tag-deep, .tag-tta");
        if (pathTag) {
          const isFast = getSampleExitForThreshold(sample, thr) === 1;
          const isTta = !isFast && state.ttaEn && Boolean(sample.tta_used);
          pathTag.className = `sample-tag ${isFast ? "tag-fast" : isTta ? "tag-tta" : "tag-deep"}`;
          pathTag.textContent = isFast ? "FAST" : isTta ? "TTA" : "DEEP";
        }
      }
    });

    dom.clearCustomBtn.hidden = !state.customImage;
    if (state.customImage) {
      dom.activeSampleMeta.textContent =
        `Custom Input: ${state.customImage.name} (${state.customImage.origW}×${state.customImage.origH} → 32×32 RGB)`;
      dom.inputCardTitle.textContent = "Custom 32×32 RGB";
    } else {
      const sample = state.dataset.samples[state.selectedSampleIdx];
      if (sample) {
        const srcLabel = sample.source ? ` · ${sample.source.toUpperCase()}` : "";
        const pathText = getSampleExitForThreshold(sample, thr) === 1 ? "Fast Exit" : "Deep Path";
        dom.activeSampleMeta.textContent =
          `Frame #${sample.id}${srcLabel} · True: ${CLASS_NAMES[sample.true_class]} · Path @ THR ${thr}: ${pathText}`;
      }
      dom.inputCardTitle.textContent = "Input 32×32 RGB";
    }
  }

  function updateParetoReadout() {
    const thr = state.activeThreshold;
    const pareto = state.dataset && Array.isArray(state.dataset.pareto) ? state.dataset.pareto : null;
    if (pareto && pareto.length > 0) {
      let best = pareto[0];
      let bestDiff = Math.abs(pareto[0].thr - thr);
      for (let i = 1; i < pareto.length; i++) {
        const d = Math.abs(pareto[i].thr - thr);
        if (d < bestDiff) {
          best = pareto[i];
          bestDiff = d;
        }
      }
      const acc = Number(best.acc_pct ?? best.combined_acc_pct ?? 0).toFixed(1);
      const exitRate = Number(best.exit_rate_pct ?? 0).toFixed(1);
      const thrTag = best.thr >= 1000 ? "DEEP" : best.thr;
      if (Number.isFinite(best.stl10_acc_pct)) {
        const stlAcc = Number(best.stl10_acc_pct).toFixed(1);
        dom.paretoReadout.textContent =
          `THR ${thrTag}: C4 ${acc}% (${exitRate}% EE) · STL ${stlAcc}%`;
      } else {
        dom.paretoReadout.textContent = `Full Test @ THR ${thrTag}: ${acc}% acc · ${exitRate}% fast`;
      }
      return;
    }

    if (state.dataset && state.dataset.samples) {
      let fastCount = 0;
      state.dataset.samples.forEach((s) => {
        if (getSampleExitForThreshold(s, thr) === 1) fastCount++;
      });
      const pct = ((fastCount / state.dataset.samples.length) * 100).toFixed(0);
      dom.paretoReadout.textContent = `Sample Pool @ THR ${thr}: ${pct}% fast (${fastCount}/${state.dataset.samples.length})`;
    }
  }

  function computeCam8x8(fmInt8, weights4xCh, clsIdx) {
    const wRow = weights4xCh[clsIdx];
    const chCount = Math.min(HW_CONFIG.fmChannels, wRow.length);
    const raw = new Float32Array(64);
    let maxPos = 0;
    let minRaw = Infinity;
    let maxRaw = -Infinity;

    for (let cell = 0; cell < 64; cell++) {
      let acc = 0;
      const base = cell * HW_CONFIG.fmChannels;
      for (let ch = 0; ch < chCount; ch++) {
        acc += wRow[ch] * fmInt8[base + ch];
      }
      raw[cell] = acc;
      if (acc > maxPos) maxPos = acc;
      if (acc < minRaw) minRaw = acc;
      if (acc > maxRaw) maxRaw = acc;
    }

    const norm = new Float32Array(64);
    if (maxPos > 0) {
      for (let i = 0; i < 64; i++) {
        norm[i] = raw[i] > 0 ? raw[i] / maxPos : 0;
      }
    } else if (maxRaw > minRaw) {
      const span = maxRaw - minRaw;
      for (let i = 0; i < 64; i++) {
        norm[i] = (raw[i] - minRaw) / span;
      }
    }

    return { norm, peak: Math.round(maxRaw) };
  }

  function computeHwCamAndBbox(fmInt8, weights4xCh, clsIdx) {
    const { norm, peak } = computeCam8x8(fmInt8, weights4xCh, clsIdx);
    const camU8 = new Uint8Array(64);
    let camMax = 0;
    for (let i = 0; i < 64; i++) {
      camU8[i] = clampInt(Math.round(norm[i] * 255), 0, 255);
      if (camU8[i] > camMax) camMax = camU8[i];
    }
    const halfMax = camMax >> 1;
    let x0 = 7;
    let y0 = 7;
    let x1 = 0;
    let y1 = 0;
    let found = false;
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        if (camU8[y * 8 + x] >= halfMax && camMax > 0) {
          if (x < x0) x0 = x;
          if (y < y0) y0 = y;
          if (x > x1) x1 = x;
          if (y > y1) y1 = y;
          found = true;
        }
      }
    }
    const bbox = found ? [x0, y0, x1, y1] : [0, 0, 7, 7];
    return { camU8, bbox, peak };
  }

  function renderCamOverlay() {
    if (!state.lastRgb || !state.lastPacket || !state.dataset) return;

    const pkt = state.lastPacket;
    const weights = pkt.exitFlag === 1 ? state.dataset.fc_ee_weights : state.dataset.fc_deep_weights;
    const targetCls = state.inspectClass === "pred" ? pkt.predClass : Number(state.inspectClass);

    let norm;
    let peak;
    if (pkt.compactMode && pkt.hwCam) {
      norm = new Float32Array(64);
      peak = 0;
      for (let i = 0; i < 64; i++) {
        norm[i] = pkt.hwCam[i] / 255;
        if (pkt.hwCam[i] > peak) peak = pkt.hwCam[i];
      }
    } else if (pkt.fm) {
      const res = computeCam8x8(pkt.fm, weights, targetCls);
      norm = res.norm;
      peak = res.peak;
    } else {
      return;
    }

    drawRgbToCanvas(camCtx, state.lastRgb, 256);

    const alpha = state.opacity;
    const invAlpha = 1 - alpha;
    const frame = camCtx.getImageData(0, 0, 256, 256);
    const data = frame.data;

    if (state.rawGrid) {
      for (let py = 0; py < 256; py++) {
        const gy = py >> 5;
        for (let px = 0; px < 256; px++) {
          const gx = px >> 5;
          const v = norm[gy * 8 + gx];
          const lutIdx = Math.min(255, Math.max(0, Math.round(v * 255))) * 3;
          const p = (py * 256 + px) * 4;
          data[p] = Math.round(data[p] * invAlpha + THERMAL_LUT[lutIdx] * alpha);
          data[p + 1] = Math.round(data[p + 1] * invAlpha + THERMAL_LUT[lutIdx + 1] * alpha);
          data[p + 2] = Math.round(data[p + 2] * invAlpha + THERMAL_LUT[lutIdx + 2] * alpha);
        }
      }
      camCtx.putImageData(frame, 0, 0);

      camCtx.strokeStyle = "rgba(255, 255, 255, 0.24)";
      camCtx.lineWidth = 1;
      camCtx.beginPath();
      for (let g = 1; g < 8; g++) {
        const pos = g * 32 + 0.5;
        camCtx.moveTo(pos, 0);
        camCtx.lineTo(pos, 256);
        camCtx.moveTo(0, pos);
        camCtx.lineTo(256, pos);
      }
      camCtx.stroke();
    } else {
      for (let py = 0; py < 256; py++) {
        const sy = Math.min(7, Math.max(0, (py + 0.5) / 32 - 0.5));
        const y0 = Math.floor(sy);
        const y1 = Math.min(7, y0 + 1);
        const fy = sy - y0;

        for (let px = 0; px < 256; px++) {
          const sx = Math.min(7, Math.max(0, (px + 0.5) / 32 - 0.5));
          const x0 = Math.floor(sx);
          const x1 = Math.min(7, x0 + 1);
          const fx = sx - x0;

          const v00 = norm[y0 * 8 + x0];
          const v10 = norm[y0 * 8 + x1];
          const v01 = norm[y1 * 8 + x0];
          const v11 = norm[y1 * 8 + x1];
          const v =
            (v00 * (1 - fx) + v10 * fx) * (1 - fy) +
            (v01 * (1 - fx) + v11 * fx) * fy;

          const lutIdx = Math.min(255, Math.max(0, Math.round(v * 255))) * 3;
          const p = (py * 256 + px) * 4;
          data[p] = Math.round(data[p] * invAlpha + THERMAL_LUT[lutIdx] * alpha);
          data[p + 1] = Math.round(data[p + 1] * invAlpha + THERMAL_LUT[lutIdx + 1] * alpha);
          data[p + 2] = Math.round(data[p + 2] * invAlpha + THERMAL_LUT[lutIdx + 2] * alpha);
        }
      }
      camCtx.putImageData(frame, 0, 0);
    }

    if (state.showBbox && Array.isArray(pkt.bbox) && pkt.bbox.length === 4) {
      const [bx0, by0, bx1, by1] = pkt.bbox;
      const rx = bx0 * 32 + 1;
      const ry = by0 * 32 + 1;
      const rw = Math.max(30, (bx1 - bx0 + 1) * 32 - 2);
      const rh = Math.max(30, (by1 - by0 + 1) * 32 - 2);
      const boxColor = (LED_COLORS[pkt.predClass] && LED_COLORS[pkt.predClass].hex) || "#22d3ee";
      camCtx.save();
      camCtx.strokeStyle = boxColor;
      camCtx.lineWidth = 2.5;
      camCtx.strokeRect(rx, ry, rw, rh);
      const tag = `${CLASS_NAMES[pkt.predClass].toUpperCase()} [${bx0},${by0}-${bx1},${by1}]`;
      camCtx.font = "bold 10px monospace";
      const tw = camCtx.measureText(tag).width + 8;
      const ty = ry >= 16 ? ry - 15 : ry + 2;
      camCtx.fillStyle = "rgba(15, 23, 42, 0.85)";
      camCtx.fillRect(rx, ty, tw, 14);
      camCtx.fillStyle = "#ffffff";
      camCtx.fillText(tag, rx + 4, ty + 10);
      camCtx.restore();
    }

    const fmDim = pkt.compactMode ? "8×8 Silicon CAM" : `${HW_CONFIG.fmGrid}×${HW_CONFIG.fmGrid}×${HW_CONFIG.fmChannels}`;
    dom.activeHeadBadge.textContent = pkt.exitFlag === 1 ? `FC_EE (${fmDim})` : `FC_DEEP (${fmDim})`;
    const suffix = pkt.compactMode ? " (HW CAM)" : state.inspectClass === "pred" ? " (Pred)" : " (Inspect)";
    dom.camTitle.textContent = `CAM: ${CLASS_NAMES[pkt.compactMode ? pkt.predClass : targetCls]}${suffix}`;
    dom.camModeTag.textContent = `${state.rawGrid ? "Raw 8×8" : "Bilinear"} · ${Math.round(alpha * 100)}%`;
    dom.camRangeReadout.textContent = pkt.compactMode ? `Peak: ${peak}/255` : `Peak: ${peak}`;
  }

  function renderLogitBars(logits, predClass, isFast) {
    let maxAbs = 16;
    for (let i = 0; i < 4; i++) {
      maxAbs = Math.max(maxAbs, Math.abs(logits[i]));
    }
    const minVal = Math.min(0, ...logits);
    const maxVal = Math.max(0, ...logits);
    const span = Math.max(maxAbs, maxVal - minVal, 1);
    const zeroPct = ((-minVal) / span) * 100;

    dom.logitChart.innerHTML = "";
    for (let c = 0; c < 4; c++) {
      const val = logits[c];
      const isWinner = c === predClass;
      const row = document.createElement("div");
      row.className = "logit-row" + (isWinner ? " is-winner" : "");

      const nameEl = document.createElement("span");
      nameEl.className = "logit-name";
      nameEl.textContent = CLASS_NAMES[c];

      const track = document.createElement("div");
      track.className = "logit-bar-track";

      const zeroLine = document.createElement("div");
      zeroLine.className = "logit-zero-line";
      zeroLine.style.left = `${zeroPct.toFixed(1)}%`;

      const fill = document.createElement("div");
      fill.className = `logit-bar-fill ${isFast ? "is-fast" : "is-deep"}`;
      const widthPct = (Math.abs(val) / span) * 100;
      if (val >= 0) {
        fill.style.left = `${zeroPct.toFixed(1)}%`;
        fill.style.width = `${widthPct.toFixed(1)}%`;
      } else {
        fill.style.left = `${Math.max(0, zeroPct - widthPct).toFixed(1)}%`;
        fill.style.width = `${widthPct.toFixed(1)}%`;
      }

      track.append(zeroLine, fill);

      const valEl = document.createElement("span");
      valEl.className = "logit-val";
      valEl.textContent = val > 0 ? `+${val}` : `${val}`;

      row.append(nameEl, track, valEl);
      dom.logitChart.appendChild(row);
    }
  }

  function renderIsaGrid(isFast) {
    if (!dom.isaGrid) return;
    dom.isaGrid.innerHTML = "";
    HW_CONFIG.isa.forEach((ins) => {
      const cell = document.createElement("div");
      let cls = "isa-cell";
      if (ins.group === "res") {
        cls += isFast ? " is-pad" : " is-res";
      } else if (ins.group === "deep") {
        cls += isFast ? " is-pad" : " is-deep";
      } else {
        cls += " is-fast";
      }
      cell.className = cls;
      cell.title = `PC=${ins.pc} ${ins.op} ${ins.detail}`;
      cell.innerHTML = `<strong>${ins.pc}:${ins.op}</strong> ${ins.detail}`;
      dom.isaGrid.appendChild(cell);
    });
  }

  function updatePipelineUI(isFast, isTta) {
    dom.pipelineSummary.textContent = isFast
      ? "PC 0–4 → PC 16 (IRB1/IRB2 Skipped)"
      : isTta
        ? "PC 0–15 × 2 (H-Flip TTA + Avg) → PC 16"
        : "PC 0–4 → IRB1+Res → IRB2+Res → PC 16";

    const layerMap = new Map(HW_CONFIG.layers.map((l) => [l.id, l.tier]));
    dom.pipelineStages.querySelectorAll(".pipe-node").forEach((node) => {
      const tier = layerMap.get(node.dataset.stage) || "fast";
      node.classList.remove("is-run-fast", "is-run-deep", "is-run-tta", "is-skip");
      if (isFast) {
        node.classList.add(tier === "fast" ? "is-run-fast" : "is-skip");
      } else if (tier === "tta") {
        node.classList.add(isTta ? "is-run-tta" : "is-skip");
      } else {
        node.classList.add(tier === "deep" ? "is-run-deep" : "is-run-fast");
      }
    });
    renderIsaGrid(isFast);
  }

  function updatePreviewBadges() {
    if (!state.mockMode) {
      dom.previewModeBadge.hidden = true;
      dom.camFootNote.textContent = "Live RTL feature map decoded from FPGA UART packet";
      return;
    }

    if (state.customImage) {
      dom.previewModeBadge.hidden = false;
      dom.previewModeBadge.textContent = "CUSTOM PHOTO · MOCK PREVIEW";
      dom.camFootNote.textContent = "Offline preview — connect FPGA for live RTL inference";
    } else if (isStressActive()) {
      dom.previewModeBadge.hidden = false;
      dom.previewModeBadge.textContent = "STRESS PREVIEW (MOCK)";
      dom.camFootNote.textContent = "Mock stress preview — connect FPGA for live RTL inference";
    } else if (state.lastMockKind === "approx_thr") {
      dom.previewModeBadge.hidden = false;
      dom.previewModeBadge.textContent = "MOCK THR ESTIMATE";
      dom.camFootNote.textContent = "Single-path cache — connect FPGA for live THR switch";
    } else {
      dom.previewModeBadge.hidden = true;
      dom.camFootNote.textContent = "Bit-exact golden feature map · active FC head";
    }
  }

  function handleParsedPacket(pkt) {
    state.lastPacket = pkt;
    state.stats.packetsOk += 1;
    state.stats.totalFrames += 1;
    if (pkt.exitFlag === 1) {
      state.stats.fastFrames += 1;
      if (pkt.cycleCount > 0) state.stats.fastBaseline = pkt.cycleCount;
    } else if (pkt.ttaUsed === 0 && pkt.cycleCount > 0) {
      state.stats.deepBaseline = pkt.cycleCount;
    }
    state.stats.totalCycles += pkt.cycleCount;

    const isFast = pkt.exitFlag === 1;
    const isTta = pkt.ttaUsed === 1;
    const { margin } = computeTop2Margin(pkt.logits);
    const thr = state.activeThreshold;

    if (dom.ttaBadge) dom.ttaBadge.hidden = !isTta;
    if (dom.lowConfBadge) dom.lowConfBadge.hidden = !pkt.lowConf;

    dom.predClassName.textContent = CLASS_NAMES[pkt.predClass];
    dom.pathIndicator.className = `path-indicator ${isFast ? "path-fast" : isTta ? "path-tta" : "path-deep"}`;
    dom.pathMainLabel.textContent = isFast ? "FAST EXIT" : isTta ? "TIER-3 TTA" : "DEEP IRB";
    dom.pathSubLabel.textContent = isFast
      ? "Tier-1 · PC 0–4 (3-Conv Trunk)"
      : isTta
        ? "Tier-3 · 2-XOR H-Flip TTA Avg"
        : "Tier-2 · PC 0–15 (2× MobileNetV2 IRB)";

    if (state.customImage) {
      dom.truthMatchBadge.className = state.mockMode ? "badge badge-warn" : "badge badge-connected";
      dom.truthMatchBadge.textContent = state.mockMode
        ? "CUSTOM PHOTO · MOCK PREVIEW"
        : "CUSTOM PHOTO · LIVE FPGA";
    } else {
      const sample = state.dataset ? state.dataset.samples[state.selectedSampleIdx] : null;
      if (sample) {
        const matched = sample.true_class === pkt.predClass;
        dom.truthMatchBadge.className = `badge ${matched ? "badge-connected" : "badge-error"}`;
        dom.truthMatchBadge.textContent = `TRUE: ${CLASS_NAMES[sample.true_class].toUpperCase()} · ${matched ? "MATCH" : "MISS"}`;
      }
    }

    const isDeepForced = thr >= HW_CONFIG.alwaysDeepThreshold;
    const sliderMax = Number(dom.thresholdSlider.max) || HW_CONFIG.sliderMax;
    const gaugeMax = isDeepForced
      ? Math.max(sliderMax, margin * 1.15, 24)
      : Math.max(thr * 2, margin * 1.15, 24);
    const marginPct = Math.min(100, (Math.max(0, margin) / gaugeMax) * 100);
    const thrPct = isDeepForced ? 96 : Math.min(96, (thr / gaugeMax) * 100);
    dom.marginReadout.textContent = isDeepForced ? `${margin} / THR MAX` : `${margin} / THR ${thr}`;
    dom.marginFill.style.width = `${marginPct.toFixed(1)}%`;
    dom.marginFill.classList.toggle("is-deep", !isFast);
    dom.thresholdMarker.style.left = `${thrPct.toFixed(1)}%`;
    dom.marginDecision.textContent = isFast
      ? "EXIT TAKEN (Block 1 Margin ≥ THR)"
      : "DEEP PATH (Block 1 Margin < THR)";
    dom.thresholdValTag.textContent = isDeepForced ? "EE_THR = 32767 (Deep)" : `EE_THR = ${thr}`;

    renderLogitBars(pkt.logits, pkt.predClass, isFast);

    const latencyMs = (pkt.cycleCount / HW_CONFIG.clockHz) * 1000;
    const baseline = Math.max(1, state.stats.deepBaseline);
    const instSpeedup = pkt.cycleCount > 0 ? baseline / pkt.cycleCount : 1;
    const avgCycles = state.stats.totalCycles / Math.max(1, state.stats.totalFrames);
    const avgSpeedup = avgCycles > 0 ? baseline / avgCycles : 1;
    const fastRatioPct = (state.stats.fastFrames / Math.max(1, state.stats.totalFrames)) * 100;

    const fps = pkt.cycleCount > 0 ? Math.round(HW_CONFIG.clockHz / pkt.cycleCount) : 0;
    dom.cycleCountVal.textContent = pkt.cycleCount.toLocaleString("en-US");
    dom.latencyMsVal.textContent = `${latencyMs.toFixed(3)}`;
    dom.latencyLabel.textContent = `Latency @ ${(HW_CONFIG.clockHz / 1_000_000).toFixed(0)} MHz (${fps.toLocaleString("en-US")} FPS)`;
    dom.instSpeedupVal.textContent = `${instSpeedup.toFixed(2)}×`;
    dom.baselineLabel.textContent = `vs ${baseline.toLocaleString("en-US")} Deep`;
    dom.avgSpeedupVal.textContent = `${avgSpeedup.toFixed(2)}×`;
    dom.streamCountLabel.textContent = `${state.stats.totalFrames} frame${state.stats.totalFrames === 1 ? "" : "s"}`;

    dom.exitRatioText.textContent =
      `${fastRatioPct.toFixed(1)}% (${state.stats.fastFrames} / ${state.stats.totalFrames})`;
    dom.exitRatioFill.style.width = `${fastRatioPct.toFixed(1)}%`;

    if (dom.skippedCyclesVal) {
      dom.skippedCyclesVal.textContent = (pkt.skippedCycles || 0).toLocaleString("en-US");
    }
    if (dom.ledColorTag) {
      const led = LED_COLORS[pkt.predClass] || LED_COLORS[0];
      dom.ledColorTag.textContent = `N1 LED: ${led.name} (${isFast ? "Solid" : "Pulse"})`;
    }

    const chkHex = `0x${pkt.checksum.toString(16).toUpperCase().padStart(2, "0")}`;
    const bboxStr = Array.isArray(pkt.bbox) ? `[${pkt.bbox.join(",")}]` : "[--]";
    dom.protocolTelemetry.textContent =
      `RX ${pkt.pktLen.toLocaleString("en-US")} B (${pkt.compactMode ? "Compact" : "Full"}) · BBox ${bboxStr} · Sum8 ${chkHex} OK`;

    updatePipelineUI(isFast, isTta);
    updatePreviewBadges();

    if (state.lastRgb) {
      drawRgbToCanvas(inputCtx, state.lastRgb, 256);
      updateInt8Readout(state.lastRgb);
    }
    renderCamOverlay();
    updateConnectionUI();
  }

  function handleChecksumError(expected, got) {
    state.stats.checksumErrors += 1;
    const expHex = `0x${expected.toString(16).toUpperCase().padStart(2, "0")}`;
    const gotHex = `0x${got.toString(16).toUpperCase().padStart(2, "0")}`;
    dom.protocolTelemetry.textContent = `RX Checksum Mismatch · Calc ${expHex} != Got ${gotHex} · Resyncing`;
    updateConnectionUI();
  }

  function buildStressedMockFm(baseFm, isOccluded) {
    const chCount = HW_CONFIG.fmChannels;
    const out = new Int8Array(baseFm.length);
    const cfg = STRESS_LEVELS[state.stress.strength] || STRESS_LEVELS.med;
    const rand = mulberry32(state.stress.seed ^ 0x51a7);
    const atten = 1 - cfg.marginPenalty * 0.35;

    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        const inCenter = isOccluded && x >= 2 && x <= 5 && y >= 2 && y <= 5;
        const scale = inCenter ? 0.18 : atten;
        for (let ch = 0; ch < chCount; ch++) {
          const idx = (y * 8 + x) * chCount + ch;
          const jitter = state.stress.noise ? (rand() - 0.5) * cfg.noiseSigma * 0.3 : 0;
          out[idx] = clampInt(Math.round(baseFm[idx] * scale + jitter), 0, 127);
        }
      }
    }
    return out;
  }

  function buildCustomMockPreview(rgbU8) {
    const chCount = HW_CONFIG.fmChannels;
    const fm = new Int8Array(64 * chCount);
    const wDeep = state.dataset.fc_deep_weights;
    let rSum = 0;
    let gSum = 0;
    let bSum = 0;
    for (let i = 0; i < 1024; i++) {
      rSum += rgbU8[i * 3];
      gSum += rgbU8[i * 3 + 1];
      bSum += rgbU8[i * 3 + 2];
    }
    const clsGuess =
      gSum > rSum * 1.05 ? 2 : rSum > bSum * 1.25 ? 0 : bSum > rSum ? 1 : 3;

    for (let gy = 0; gy < 8; gy++) {
      for (let gx = 0; gx < 8; gx++) {
        let energy = 0;
        for (let dy = 0; dy < 4; dy++) {
          for (let dx = 0; dx < 4; dx++) {
            const p = ((gy * 4 + dy) * 32 + (gx * 4 + dx)) * 3;
            const lum = (rgbU8[p] + rgbU8[p + 1] + rgbU8[p + 2]) / 3;
            energy += Math.abs(lum - 128);
          }
        }
        const normE = clampInt(Math.round((energy / 16) * 0.85), 0, 110);
        for (let ch = 0; ch < chCount; ch++) {
          const sign = wDeep[clsGuess][ch] >= 0 ? 1 : 0;
          fm[(gy * 8 + gx) * chCount + ch] = sign ? normE : Math.round(normE * 0.15);
        }
      }
    }
    const logits = [0, 1, 2, 3].map((c) => (c === clsGuess ? 12 : -4 - c));
    return {
      predClass: clsGuess,
      exitFlag: 0,
      cycles: state.stats.deepBaseline,
      logits,
      fm,
    };
  }

  function runMockInferenceForCurrentInput() {
    const processedRgb = getProcessedRgb();
    if (!processedRgb || !state.dataset) return;
    state.lastRgb = processedRgb;
    drawRgbToCanvas(inputCtx, processedRgb, 256);
    updateInt8Readout(processedRgb);

    if (state.customImage) {
      state.lastMockKind = "custom_preview";
      const preview = buildCustomMockPreview(processedRgb);
      const { camU8, bbox } = computeHwCamAndBbox(
        preview.fm,
        state.dataset.fc_deep_weights,
        preview.predClass
      );
      const pkt = encodeResultPacket({
        predClass: preview.predClass,
        exitFlag: preview.exitFlag,
        ttaUsed: 0,
        lowConf: 0,
        compactMode: state.compactMode ? 1 : 0,
        cycleCount: preview.cycles,
        skippedCycles: state.zeroSkipEn ? 64487 : 0,
        logits: preview.logits,
        bbox,
        fm: preview.fm,
        hwCam: camU8,
      });
      parser.push(pkt);
      setStatus(
        `Offline mock preview of "${state.customImage.name}" (32×32 INT8 ready). Connect FPGA via WebSerial for live RTL inference.`
      );
      return;
    }

    const sample = state.dataset.samples[state.selectedSampleIdx];
    if (!sample) return;

    const thr = state.activeThreshold;
    const fastCyc = state.dataset.fast_cycles || HW_CONFIG.defaultFastCycles;
    const deepCyc = state.dataset.deep_cycles || HW_CONFIG.defaultDeepCycles;
    const ttaCyc = state.dataset.tta_cycles || HW_CONFIG.defaultTtaCycles;
    const stressed = isStressActive();
    const cfg = STRESS_LEVELS[state.stress.strength] || STRESS_LEVELS.med;

    const hasDualPaths =
      Array.isArray(sample.ee_logits) &&
      Array.isArray(sample.deep_logits) &&
      Array.isArray(sample.ee_fm) &&
      Array.isArray(sample.deep_fm);

    let exitFlag = getSampleExitForThreshold(sample, thr);
    let ttaUsed = 0;
    let lowConf = 0;
    let logits;
    let fm;
    let hwCam = Array.isArray(sample.hw_cam) ? sample.hw_cam : null;
    let bbox = Array.isArray(sample.bbox) ? sample.bbox : [1, 1, 6, 6];
    let cycles;
    let skippedCycles = 0;
    const zskipScale = state.zeroSkipEn ? 1.0 : 1.381;

    if (stressed) {
      const stressPenaltyFactor =
        (state.stress.noise ? 0.45 : 0) +
        (state.stress.blur ? 0.35 : 0) +
        (state.stress.occlude ? 0.5 : 0);
      const totalDrop = Math.min(0.92, stressPenaltyFactor * cfg.marginPenalty);
      const baseEeMargin = Number.isFinite(sample.ee_margin)
        ? sample.ee_margin
        : computeTop2Margin(sample.ee_logits || sample.logits).margin;
      const stressedEeMargin = Math.max(0, Math.round(baseEeMargin * (1 - totalDrop)));

      exitFlag = stressedEeMargin >= thr ? 1 : 0;
      const baseLogits = exitFlag === 1
        ? (sample.ee_logits || sample.logits)
        : (sample.deep_logits || sample.logits);
      const baseFm = exitFlag === 1
        ? (sample.ee_fm || sample.fm)
        : (sample.deep_fm || sample.fm);

      const { pred } = computeTop2Margin(baseLogits);
      logits = baseLogits.map((v, c) =>
        c === pred ? Math.round(v * (1 - totalDrop * 0.45)) : Math.round(v * (1 - totalDrop * 0.15))
      );
      const stressedMargin = computeTop2Margin(logits).margin;
      if (exitFlag === 0 && state.ttaEn && stressedMargin < HW_CONFIG.defaultTtaThreshold) {
        ttaUsed = 1;
        lowConf = 1;
      }
      fm = buildStressedMockFm(baseFm, state.stress.occlude);
      const wActive = exitFlag === 1 ? state.dataset.fc_ee_weights : state.dataset.fc_deep_weights;
      const camRes = computeHwCamAndBbox(fm, wActive, pred);
      hwCam = camRes.camU8;
      bbox = camRes.bbox;
      cycles = Math.round((exitFlag === 1 ? fastCyc : ttaUsed ? ttaCyc : deepCyc) * zskipScale);
      skippedCycles = state.zeroSkipEn ? (exitFlag === 1 ? 27694 : ttaUsed ? 91204 : 64487) : 0;
      state.lastMockKind = "stress_preview";
    } else if (hasDualPaths) {
      const isDefaultPath = exitFlag === sample.exit_flag;
      if (exitFlag === 1) {
        logits = sample.ee_logits;
        fm = sample.ee_fm;
        cycles = Math.round((Number.isFinite(sample.xsim_cycles) && isDefaultPath ? sample.xsim_cycles : fastCyc) * zskipScale);
        skippedCycles = state.zeroSkipEn ? 27694 : 0;
      } else {
        const deepMargin = computeTop2Margin(sample.deep_logits).margin;
        ttaUsed = state.ttaEn && (Boolean(sample.tta_used) || deepMargin < HW_CONFIG.defaultTtaThreshold) ? 1 : 0;
        logits = ttaUsed && isDefaultPath ? sample.logits : sample.deep_logits;
        fm = ttaUsed && isDefaultPath ? sample.fm : sample.deep_fm;
        lowConf = ttaUsed
          ? ((isDefaultPath && Number.isFinite(sample.low_conf))
              ? (sample.low_conf ? 1 : 0)
              : (computeTop2Margin(logits).margin < HW_CONFIG.defaultTtaThreshold ? 1 : 0))
          : 0;
        const baseCyc =
          isDefaultPath && Number.isFinite(sample.xsim_cycles)
            ? sample.xsim_cycles
            : ttaUsed
              ? ttaCyc
              : deepCyc;
        cycles = Math.round(baseCyc * zskipScale);
        skippedCycles = state.zeroSkipEn ? (ttaUsed ? 91204 : 64487) : 0;
      }
      if (!isDefaultPath || !hwCam) {
        const { pred: pTmp } = computeTop2Margin(logits);
        const wActive = exitFlag === 1 ? state.dataset.fc_ee_weights : state.dataset.fc_deep_weights;
        const camRes = computeHwCamAndBbox(fm, wActive, pTmp);
        hwCam = camRes.camU8;
        bbox = camRes.bbox;
      }
      state.lastMockKind = "bitexact";
    } else {
      const isDefaultPath = exitFlag === sample.exit_flag;
      logits = sample.logits;
      fm = sample.fm;
      ttaUsed = exitFlag === 0 && state.ttaEn && Boolean(sample.tta_used) ? 1 : 0;
      lowConf = ttaUsed
        ? ((isDefaultPath && Number.isFinite(sample.low_conf))
            ? (sample.low_conf ? 1 : 0)
            : (computeTop2Margin(logits).margin < HW_CONFIG.defaultTtaThreshold ? 1 : 0))
        : 0;
      cycles = Math.round((exitFlag === 1 ? fastCyc : ttaUsed ? ttaCyc : deepCyc) * zskipScale);
      skippedCycles = state.zeroSkipEn ? (exitFlag === 1 ? 27694 : ttaUsed ? 91204 : 64487) : 0;
      state.lastMockKind = "bitexact";
    }

    const { pred } = computeTop2Margin(logits);
    const pkt = encodeResultPacket({
      predClass: pred,
      exitFlag,
      ttaUsed,
      lowConf,
      compactMode: state.compactMode ? 1 : 0,
      cycleCount: cycles,
      skippedCycles,
      logits,
      bbox,
      fm,
      hwCam,
    });
    parser.push(pkt);

    const modeDesc = stressed
      ? "mock stress preview"
      : `decoded via ${pkt.length.toLocaleString("en-US")}-byte v4 binary RX parser`;
    setStatus(`Frame #${sample.id} (${CLASS_NAMES[sample.true_class]}) ${modeDesc} @ THR=${thr}.`);
  }

  function selectSample(idx, triggerInference) {
    if (!state.dataset || !state.dataset.samples[idx]) return;
    state.customImage = null;
    state.selectedSampleIdx = idx;
    const processedRgb = getProcessedRgb();
    state.lastRgb = processedRgb;

    drawRgbToCanvas(inputCtx, processedRgb, 256);
    updateInt8Readout(processedRgb);
    updateSampleSelectionUI();

    if (triggerInference && state.mockMode) {
      runMockInferenceForCurrentInput();
    } else if (!state.mockMode) {
      const sample = state.dataset.samples[idx];
      setStatus(
        `Selected frame #${sample.id} (${CLASS_NAMES[sample.true_class]}). Click "Send Frame to FPGA" to transmit over UART.`
      );
    }
  }

  function centerCropSourceToRgb32(sourceEl, srcW, srcH) {
    const side = Math.min(srcW, srcH);
    const sx = Math.floor((srcW - side) / 2);
    const sy = Math.floor((srcH - side) / 2);

    offscreen32Ctx.clearRect(0, 0, 32, 32);
    offscreen32Ctx.imageSmoothingEnabled = true;
    offscreen32Ctx.imageSmoothingQuality = "high";
    offscreen32Ctx.drawImage(sourceEl, sx, sy, side, side, 0, 0, 32, 32);

    const rgba = offscreen32Ctx.getImageData(0, 0, 32, 32).data;
    const rgb = new Uint8Array(HW_CONFIG.imgBytes);
    for (let p = 0; p < 1024; p++) {
      rgb[p * 3] = rgba[p * 4];
      rgb[p * 3 + 1] = rgba[p * 4 + 1];
      rgb[p * 3 + 2] = rgba[p * 4 + 2];
    }
    return rgb;
  }

  function loadCustomImageFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setStatus("Unsupported file type. Drop or upload a PNG, JPEG, or WebP photo.");
      return;
    }

    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      try {
        const rgb = centerCropSourceToRgb32(img, img.naturalWidth, img.naturalHeight);
        state.customImage = {
          name: file.name,
          origW: img.naturalWidth,
          origH: img.naturalHeight,
          rgb,
        };
        stopAutoPlay();
        updateSampleSelectionUI();
        if (state.mockMode) {
          runMockInferenceForCurrentInput();
        } else if (state.serial.connected) {
          sendCurrentFrameToFpga();
        } else {
          const processed = getProcessedRgb();
          state.lastRgb = processed;
          drawRgbToCanvas(inputCtx, processed, 256);
          updateInt8Readout(processed);
          setStatus(`Loaded "${file.name}" (32×32 INT8 ready). Connect FPGA to stream over UART.`);
        }
      } finally {
        URL.revokeObjectURL(url);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      setStatus(`Failed to decode image "${file.name}".`);
    };
    img.src = url;
  }

  async function openWebcam() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("Webcam capture is unavailable in this browser context (requires localhost or HTTPS).");
      return;
    }
    if (state.webcamStream) {
      closeWebcam();
      return;
    }

    try {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment", width: { ideal: 320 }, height: { ideal: 320 } },
          audio: false,
        });
      } catch (_) {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }

      state.webcamStream = stream;
      dom.webcamVideo.srcObject = stream;
      dom.webcamDrawer.hidden = false;
      dom.webcamBtn.classList.add("is-active");
      dom.webcamBtn.setAttribute("aria-expanded", "true");
      setStatus("Webcam active. Align subject inside dashed crop box and click Capture 32×32 Frame.");
    } catch (err) {
      setStatus(`Webcam access denied or unavailable: ${err && err.message ? err.message : "no camera"}`);
    }
  }

  function closeWebcam() {
    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach((track) => track.stop());
      state.webcamStream = null;
    }
    dom.webcamVideo.srcObject = null;
    dom.webcamDrawer.hidden = true;
    dom.webcamBtn.classList.remove("is-active");
    dom.webcamBtn.setAttribute("aria-expanded", "false");
  }

  function captureWebcamSnapshot() {
    const video = dom.webcamVideo;
    if (!video || !video.videoWidth || !video.videoHeight) {
      setStatus("Waiting for webcam video frame...");
      return;
    }
    const rgb = centerCropSourceToRgb32(video, video.videoWidth, video.videoHeight);
    state.customImage = {
      name: `Webcam ${new Date().toLocaleTimeString("en-US", { hour12: false })}`,
      origW: video.videoWidth,
      origH: video.videoHeight,
      rgb,
    };
    stopAutoPlay();
    updateSampleSelectionUI();
    if (state.mockMode) {
      runMockInferenceForCurrentInput();
    } else if (state.serial.connected) {
      sendCurrentFrameToFpga();
    } else {
      const processed = getProcessedRgb();
      state.lastRgb = processed;
      drawRgbToCanvas(inputCtx, processed, 256);
      updateInt8Readout(processed);
      setStatus("Captured webcam snapshot (32×32 INT8 ready). Connect FPGA to transmit.");
    }
  }

  let serialTxChain = Promise.resolve();

  async function writeSerialBytes(bytes) {
    if (!state.serial.connected || !state.serial.port || !state.serial.port.writable) {
      return false;
    }
    const runWrite = async () => {
      if (!state.serial.connected || !state.serial.port || !state.serial.port.writable) {
        return false;
      }
      let writer = null;
      try {
        writer = state.serial.port.writable.getWriter();
        await writer.write(bytes);
        return true;
      } finally {
        if (writer) writer.releaseLock();
      }
    };
    const next = serialTxChain.then(runWrite, runWrite);
    serialTxChain = next.catch(() => {});
    return next;
  }

  async function sendThresholdToFpga(thr, triggerResend) {
    const cmd = buildThresholdCommand(thr);
    dom.thrCmdBadge.textContent = `TX ${formatHexBytes(cmd)}`;
    if (!state.serial.connected) return;

    try {
      await writeSerialBytes(cmd);
      setStatus(`Updated FPGA Early-Exit threshold to ${thr} (${formatHexBytes(cmd)}).`);
      if (triggerResend && !state.mockMode) {
        await sendCurrentFrameToFpga();
      }
    } catch (err) {
      setStatus(`Threshold UART TX failed: ${err && err.message ? err.message : "write error"}`);
    }
  }

  async function connectSerial() {
    if (!("serial" in navigator)) {
      setStatus("WebSerial API is not supported in this browser. Use Chrome or Edge.");
      return;
    }

    if (state.serial.connected) {
      await disconnectSerial();
      return;
    }

    try {
      const baudRate = Number(dom.baudSelect.value) || HW_CONFIG.baudRates[0];
      const port = await navigator.serial.requestPort();
      await port.open({ baudRate });

      state.serial.port = port;
      state.serial.baudRate = baudRate;
      state.serial.connected = true;
      state.serial.reading = true;
      parser.reset();

      if (state.mockMode) {
        state.mockMode = false;
        dom.mockToggle.checked = false;
      }

      updateConnectionUI();
      setStatus(`Connected to FPGA over WebSerial at ${baudRate} baud. Syncing control flags & threshold...`);
      readSerialLoop();
      await writeSerialBytes(buildFlagsCommand());
      await sendThresholdToFpga(state.activeThreshold, false);
    } catch (err) {
      if (err && err.name === "NotFoundError") {
        setStatus("Serial port selection cancelled.");
      } else {
        setStatus(`Serial connection failed: ${err && err.message ? err.message : "unknown error"}`);
      }
      updateConnectionUI();
    }
  }

  async function readSerialLoop() {
    const port = state.serial.port;
    if (!port || !port.readable) return;

    try {
      while (port.readable && state.serial.reading) {
        const reader = port.readable.getReader();
        state.serial.reader = reader;
        try {
          while (state.serial.reading) {
            const { value, done } = await reader.read();
            if (done) break;
            if (value) {
              parser.push(value);
            }
          }
        } finally {
          reader.releaseLock();
          state.serial.reader = null;
        }
      }
    } catch (err) {
      if (state.serial.reading) {
        setStatus(`Serial read error: ${err && err.message ? err.message : "link lost"}`);
        await disconnectSerial();
      }
    }
  }

  async function disconnectSerial() {
    state.serial.reading = false;
    try {
      if (state.serial.reader) await state.serial.reader.cancel();
    } catch (_) {
      // Port teardown cancellation.
    }
    try {
      if (state.serial.port) await state.serial.port.close();
    } catch (_) {
      // Device already unplugged.
    }

    state.serial.port = null;
    state.serial.reader = null;
    state.serial.connected = false;
    updateConnectionUI();
    setStatus("FPGA WebSerial disconnected.");
  }

  async function sendCurrentFrameToFpga() {
    if (!state.serial.connected) {
      setStatus("Connect an FPGA over WebSerial before sending a frame.");
      return;
    }

    const processedRgb = getProcessedRgb();
    if (!processedRgb) return;

    const { bytes } = rgbToInt8Bytes(processedRgb);
    const txPacket = new Uint8Array(2 + HW_CONFIG.imgBytes);
    txPacket[0] = HW_CONFIG.txImgHeader[0];
    txPacket[1] = HW_CONFIG.txImgHeader[1];
    txPacket.set(bytes, 2);

    try {
      await writeSerialBytes(txPacket);
      state.lastRgb = processedRgb;
      drawRgbToCanvas(inputCtx, processedRgb, 256);
      updateInt8Readout(processedRgb);
      const label = state.customImage
        ? state.customImage.name
        : `frame #${state.dataset.samples[state.selectedSampleIdx].id}`;
      const stressNote = isStressActive() ? " [stressed]" : "";
      setStatus(
        `Sent ${label}${stressNote}: ${formatHexBytes(HW_CONFIG.txImgHeader)} + 3,072 INT8 bytes. Waiting for ${getPacketLen().toLocaleString("en-US")}-byte reply.`
      );
    } catch (err) {
      setStatus(`UART TX failed: ${err && err.message ? err.message : "write error"}`);
    }
  }

  function updateStressUI() {
    dom.stressNoiseBtn.classList.toggle("is-active", state.stress.noise);
    dom.stressNoiseBtn.setAttribute("aria-pressed", String(state.stress.noise));
    dom.stressBlurBtn.classList.toggle("is-active", state.stress.blur);
    dom.stressBlurBtn.setAttribute("aria-pressed", String(state.stress.blur));
    dom.stressOccludeBtn.classList.toggle("is-active", state.stress.occlude);
    dom.stressOccludeBtn.setAttribute("aria-pressed", String(state.stress.occlude));

    const active = [];
    if (state.stress.noise) active.push("Noise");
    if (state.stress.blur) active.push("Blur");
    if (state.stress.occlude) active.push("Occlusion");

    if (active.length === 0) {
      dom.stressSummary.textContent = "Clean Input (Bit-Exact)";
    } else {
      dom.stressSummary.textContent = `${active.join(" + ")} · ${state.stress.strength.toUpperCase()}`;
    }

    const processed = getProcessedRgb();
    if (processed) {
      state.lastRgb = processed;
      drawRgbToCanvas(inputCtx, processed, 256);
      updateInt8Readout(processed);
    }

    if (state.mockMode) {
      runMockInferenceForCurrentInput();
    } else if (state.serial.connected) {
      sendCurrentFrameToFpga();
    }
  }

  function setThresholdValue(newThr, fromUser) {
    const sliderMax = Number(dom.thresholdSlider.max) || HW_CONFIG.sliderMax;
    const clamped = clampInt(Math.round(newThr), 0, HW_CONFIG.alwaysDeepThreshold);
    state.activeThreshold = clamped;
    dom.thresholdSlider.value = String(Math.min(clamped, sliderMax));
    dom.thresholdSliderVal.textContent = clamped >= HW_CONFIG.alwaysDeepThreshold ? "MAX" : String(clamped);
    dom.thrCmdBadge.textContent = `TX ${formatHexBytes(buildThresholdCommand(clamped))}`;

    updateSampleSelectionUI();
    updateParetoReadout();

    if (!fromUser) return;

    if (state.mockMode) {
      runMockInferenceForCurrentInput();
    } else if (state.serial.connected) {
      if (state.thrDebounceTimer) window.clearTimeout(state.thrDebounceTimer);
      state.thrDebounceTimer = window.setTimeout(() => {
        sendThresholdToFpga(clamped, true);
      }, 160);
    }
  }

  function toggleAutoPlay() {
    if (state.autoPlayTimer !== null) {
      stopAutoPlay();
      return;
    }

    state.customImage = null;
    dom.autoPlayBtn.classList.add("is-active");
    dom.autoPlayBtn.textContent = "Stop Auto-Play";
    dom.autoPlayBtn.setAttribute("aria-pressed", "true");

    const stepStream = () => {
      const count = state.dataset.samples.length;
      const nextIdx = (state.selectedSampleIdx + 1) % count;
      if (state.mockMode) {
        selectSample(nextIdx, true);
      } else if (state.serial.connected) {
        selectSample(nextIdx, false);
        sendCurrentFrameToFpga();
      } else {
        stopAutoPlay();
        setStatus("Enable Offline Mock Data or connect FPGA to stream frames.");
      }
    };

    stepStream();
    state.autoPlayTimer = window.setInterval(stepStream, HW_CONFIG.autoPlayMs);
  }

  function stopAutoPlay() {
    if (state.autoPlayTimer !== null) {
      window.clearInterval(state.autoPlayTimer);
      state.autoPlayTimer = null;
    }
    dom.autoPlayBtn.classList.remove("is-active");
    dom.autoPlayBtn.textContent = "Start Auto-Play";
    dom.autoPlayBtn.setAttribute("aria-pressed", "false");
  }

  function resetStatistics() {
    state.stats.packetsOk = 0;
    state.stats.checksumErrors = 0;
    state.stats.totalFrames = 0;
    state.stats.fastFrames = 0;
    state.stats.totalCycles = 0;
    state.stats.deepBaseline =
      (state.dataset && state.dataset.deep_cycles) || HW_CONFIG.defaultDeepCycles;

    dom.avgSpeedupVal.textContent = "1.00×";
    dom.streamCountLabel.textContent = "0 frames";
    dom.exitRatioText.textContent = "0.0% (0 / 0)";
    dom.exitRatioFill.style.width = "0%";
    updateConnectionUI();
    setStatus("Running speedup and Fast-Exit counters cleared.");
  }

  function applyDatasetMetadata(parsed) {
    if (Array.isArray(parsed.fc_ee_weights) && parsed.fc_ee_weights[0]) {
      HW_CONFIG.fmChannels = parsed.fc_ee_weights[0].length;
    }
    if (Number.isFinite(parsed.fast_cycles) && parsed.fast_cycles > 0) {
      HW_CONFIG.defaultFastCycles = parsed.fast_cycles;
      state.stats.fastBaseline = parsed.fast_cycles;
    }
    if (Number.isFinite(parsed.deep_cycles) && parsed.deep_cycles > 0) {
      HW_CONFIG.defaultDeepCycles = parsed.deep_cycles;
      state.stats.deepBaseline = parsed.deep_cycles;
    } else if (Array.isArray(parsed.samples)) {
      const deepSamples = parsed.samples.filter((s) => s.exit_flag === 0 && Number.isFinite(s.cycles));
      if (deepSamples.length > 0) {
        const inferredDeep = Math.max(...deepSamples.map((s) => s.cycles));
        HW_CONFIG.defaultDeepCycles = inferredDeep;
        state.stats.deepBaseline = inferredDeep;
      }
      const fastSamples = parsed.samples.filter((s) => s.exit_flag === 1 && Number.isFinite(s.cycles));
      if (fastSamples.length > 0) {
        const inferredFast = Math.min(...fastSamples.map((s) => s.cycles));
        HW_CONFIG.defaultFastCycles = inferredFast;
        state.stats.fastBaseline = inferredFast;
      }
    }
    if (Number.isFinite(parsed.tta_cycles) && parsed.tta_cycles > 0) {
      HW_CONFIG.defaultTtaCycles = parsed.tta_cycles;
    }
    if (Number.isFinite(parsed.ee_threshold)) {
      HW_CONFIG.defaultThreshold = parsed.ee_threshold;
    }
    if (Number.isFinite(parsed.tta_threshold)) {
      HW_CONFIG.defaultTtaThreshold = parsed.tta_threshold;
    }
    if (Number.isFinite(parsed.cam_shift)) {
      HW_CONFIG.camShift = parsed.cam_shift;
    }
    if (Number.isFinite(parsed.clock_hz) && parsed.clock_hz > 0) {
      HW_CONFIG.clockHz = parsed.clock_hz;
    }

    let maxMargin = HW_CONFIG.sliderMax;
    if (Array.isArray(parsed.samples)) {
      parsed.samples.forEach((s) => {
        const m = Number.isFinite(s.ee_margin) ? s.ee_margin : s.margin;
        if (Number.isFinite(m)) maxMargin = Math.max(maxMargin, Math.ceil(m * 1.25));
      });
    }
    dom.thresholdSlider.max = String(Math.max(64, Math.min(200, maxMargin)));
    dom.thrDefaultPresetBtn.textContent = `Default (${HW_CONFIG.defaultThreshold})`;
  }

  async function loadDataset() {
    const fallback = buildFallbackDataset();
    try {
      const response = await fetch("./mock_data.json", { cache: "no-store" });
      if (response.ok) {
        const parsed = await response.json();
        if (
          parsed &&
          Array.isArray(parsed.samples) &&
          parsed.samples.length > 0 &&
          Array.isArray(parsed.fc_ee_weights) &&
          Array.isArray(parsed.fc_deep_weights)
        ) {
          state.dataset = parsed;
          state.dataSource = "json";
          applyDatasetMetadata(parsed);
          return;
        }
      }
    } catch (_) {
      // Offline fallback when mock_data.json is unreachable.
    }

    state.dataset = fallback;
    state.dataSource = "fallback";
    applyDatasetMetadata(fallback);
  }

  function bindEvents() {
    dom.connectBtn.addEventListener("click", connectSerial);
    dom.sendFrameBtn.addEventListener("click", sendCurrentFrameToFpga);
    dom.autoPlayBtn.addEventListener("click", toggleAutoPlay);
    dom.resetStatsBtn.addEventListener("click", resetStatistics);

    dom.uploadPhotoBtn.addEventListener("click", () => dom.photoFileInput.click());
    dom.photoFileInput.addEventListener("change", (evt) => {
      const file = evt.target.files && evt.target.files[0];
      if (file) loadCustomImageFile(file);
      dom.photoFileInput.value = "";
    });

    dom.webcamBtn.addEventListener("click", openWebcam);
    dom.captureSnapBtn.addEventListener("click", captureWebcamSnapshot);
    dom.closeWebcamBtn.addEventListener("click", closeWebcam);
    dom.clearCustomBtn.addEventListener("click", () => {
      state.customImage = null;
      selectSample(state.selectedSampleIdx, true);
    });

    const dropCard = dom.inputDropCard;
    dropCard.addEventListener("click", () => dom.photoFileInput.click());
    dropCard.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter" || evt.key === " ") {
        evt.preventDefault();
        dom.photoFileInput.click();
      }
    });
    ["dragenter", "dragover"].forEach((evName) => {
      dropCard.addEventListener(evName, (evt) => {
        evt.preventDefault();
        dropCard.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evName) => {
      dropCard.addEventListener(evName, (evt) => {
        evt.preventDefault();
        dropCard.classList.remove("is-dragover");
      });
    });
    dropCard.addEventListener("drop", (evt) => {
      const file = evt.dataTransfer && evt.dataTransfer.files && evt.dataTransfer.files[0];
      if (file) loadCustomImageFile(file);
    });

    const syncFlagsCmd = async () => {
      state.zeroSkipEn = dom.zeroSkipToggle ? dom.zeroSkipToggle.checked : true;
      state.ttaEn = dom.ttaToggle ? dom.ttaToggle.checked : true;
      state.compactMode = dom.compactToggle ? dom.compactToggle.checked : false;
      syncHardwareLabels();
      const cmd = buildFlagsCommand();
      if (state.serial.connected) {
        try {
          await writeSerialBytes(cmd);
          setStatus(`Synced FPGA control flags (${formatHexBytes(cmd)}).`);
        } catch (err) {
          setStatus(`Control flags UART TX failed: ${err && err.message ? err.message : "write error"}`);
        }
      } else {
        setStatus(
          `Flags updated · ZSkip=${state.zeroSkipEn ? 1 : 0} TTA=${state.ttaEn ? 1 : 0} Compact89B=${state.compactMode ? 1 : 0} · TX ${formatHexBytes(cmd)}`
        );
        updateSampleSelectionUI();
        if (state.mockMode) runMockInferenceForCurrentInput();
      }
    };

    if (dom.zeroSkipToggle) dom.zeroSkipToggle.addEventListener("change", syncFlagsCmd);
    if (dom.ttaToggle) dom.ttaToggle.addEventListener("change", syncFlagsCmd);
    if (dom.compactToggle) dom.compactToggle.addEventListener("change", syncFlagsCmd);
    if (dom.bboxToggle) {
      dom.bboxToggle.addEventListener("change", () => {
        state.showBbox = dom.bboxToggle.checked;
        renderCamOverlay();
      });
    }

    dom.mockToggle.addEventListener("change", () => {
      state.mockMode = dom.mockToggle.checked;
      updateConnectionUI();
      if (state.mockMode) {
        runMockInferenceForCurrentInput();
      } else {
        stopAutoPlay();
        updatePreviewBadges();
        setStatus(
          state.serial.connected
            ? "Live FPGA mode active. Click \"Send Frame to FPGA\" to run hardware inference."
            : "Offline Mock Data disabled. Connect an FPGA via WebSerial to stream live frames."
        );
      }
    });

    dom.opacitySlider.addEventListener("input", () => {
      const pct = Number(dom.opacitySlider.value);
      state.opacity = pct / 100;
      dom.opacityValue.textContent = `${pct}%`;
      renderCamOverlay();
    });

    dom.classInspector.addEventListener("click", (evt) => {
      const btn = evt.target.closest(".seg-btn");
      if (!btn) return;
      state.inspectClass = btn.dataset.cls;
      dom.classInspector.querySelectorAll(".seg-btn").forEach((el) => {
        el.classList.toggle("is-active", el === btn);
      });
      renderCamOverlay();
    });

    dom.rawGridToggle.addEventListener("change", () => {
      state.rawGrid = dom.rawGridToggle.checked;
      renderCamOverlay();
    });

    dom.stressNoiseBtn.addEventListener("click", () => {
      state.stress.noise = !state.stress.noise;
      updateStressUI();
    });
    dom.stressBlurBtn.addEventListener("click", () => {
      state.stress.blur = !state.stress.blur;
      updateStressUI();
    });
    dom.stressOccludeBtn.addEventListener("click", () => {
      state.stress.occlude = !state.stress.occlude;
      updateStressUI();
    });
    dom.stressStrengthGroup.addEventListener("click", (evt) => {
      const btn = evt.target.closest(".seg-btn");
      if (!btn) return;
      state.stress.strength = btn.dataset.strength;
      dom.stressStrengthGroup.querySelectorAll(".seg-btn").forEach((el) => {
        el.classList.toggle("is-active", el === btn);
      });
      if (isStressActive()) updateStressUI();
    });
    dom.stressRerollBtn.addEventListener("click", () => {
      state.stress.seed = (state.stress.seed * 1664525 + 1013904223) >>> 0;
      if (!state.stress.noise) state.stress.noise = true;
      updateStressUI();
    });
    dom.stressResetBtn.addEventListener("click", () => {
      state.stress.noise = false;
      state.stress.blur = false;
      state.stress.occlude = false;
      updateStressUI();
    });

    dom.thresholdSlider.addEventListener("input", () => {
      setThresholdValue(Number(dom.thresholdSlider.value), true);
    });
    dom.thrFastPresetBtn.addEventListener("click", () => setThresholdValue(0, true));
    dom.thrDefaultPresetBtn.addEventListener("click", () =>
      setThresholdValue(HW_CONFIG.defaultThreshold, true)
    );
    dom.thrDeepPresetBtn.addEventListener("click", () =>
      setThresholdValue(HW_CONFIG.alwaysDeepThreshold, true)
    );

    if (dom.clockRateSelect) {
      dom.clockRateSelect.addEventListener("change", () => {
        HW_CONFIG.clockHz = Number(dom.clockRateSelect.value) || 140_000_000;
        syncHardwareLabels();
        if (state.lastPacket) {
          const latencyMs = (state.lastPacket.cycleCount / HW_CONFIG.clockHz) * 1000;
          dom.latencyMsVal.textContent = latencyMs.toFixed(3);
        }
      });
    }

    window.addEventListener("beforeunload", closeWebcam);
  }

  async function init() {
    syncBaudOptions();
    renderPipelineNodes();
    renderIsaGrid(true);
    bindEvents();
    await loadDataset();
    setThresholdValue(HW_CONFIG.defaultThreshold, false);
    syncHardwareLabels();
    renderSamplePicker();
    updateConnectionUI();
    selectSample(0, true);
  }

  init();
})();
