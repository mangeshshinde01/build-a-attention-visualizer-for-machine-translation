import type { ColorScaleId } from '../types';

type RGB = [number, number, number];

const SCALES: Record<ColorScaleId, RGB[]> = {
  cobalt: [
    [248, 250, 252], // #F8FAFC
    [219, 234, 254], // #DBEAFE
    [147, 197, 253], // #93C5FD
    [59, 130, 246],  // #3B82F6
    [30, 64, 175],   // #1E40AF
    [15, 23, 42],    // #0F172A
  ],
  viridis: [
    [253, 231, 37],  // light yellow at 0? Wait: Viridis usually goes dark->bright, for light paper bg invert or use classic light->deep!
    [144, 215, 67],
    [53, 183, 121],
    [33, 145, 140],
    [49, 104, 142],
    [68, 1, 84],
  ],
  thermal: [
    [248, 250, 252],
    [254, 243, 199],
    [252, 211, 77],
    [245, 158, 11],
    [220, 38, 38],
    [127, 29, 29],
  ],
};

// Classic Viridis-reversed (bright cream/mint at 0 -> deep indigo/violet at 1) reads naturally on clinical white paper
const VIRIDIS_PAPER: RGB[] = [
  [248, 250, 252],
  [209, 235, 189],
  [116, 208, 165],
  [44, 162, 160],
  [49, 104, 142],
  [68, 1, 84],
];

SCALES.viridis = VIRIDIS_PAPER;

export function interpolateAttentionColor(value: number, scaleId: ColorScaleId): {
  bg: string;
  isDark: boolean;
} {
  const clamped = Math.max(0, Math.min(1, value));
  const stops = SCALES[scaleId];
  const scaled = clamped * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;

  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  const r = Math.round(c0[0] + (c1[0] - c0[0]) * frac);
  const g = Math.round(c0[1] + (c1[1] - c0[1]) * frac);
  const b = Math.round(c0[2] + (c1[2] - c0[2]) * frac);

  // Relative luminance for accessible text contrast inside cells
  const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  return {
    bg: `rgb(${r}, ${g}, ${b})`,
    isDark: lum < 0.54,
  };
}

export function computeAttentionEntropy(weights: number[]): number {
  let h = 0;
  for (const w of weights) {
    if (w > 1e-8) {
      h -= w * Math.log2(w);
    }
  }
  return h;
}

export function averageAttentionHeads(headMatrices: number[][][]): number[][] {
  if (headMatrices.length === 0) return [];
  const nHeads = headMatrices.length;
  const rows = headMatrices[0].length;
  const cols = rows > 0 ? headMatrices[0][0].length : 0;

  const avg: number[][] = [];
  for (let r = 0; r < rows; r++) {
    const row = new Array<number>(cols).fill(0);
    for (let h = 0; h < nHeads; h++) {
      for (let c = 0; c < cols; c++) {
        row[c] += headMatrices[h][r][c] / nHeads;
      }
    }
    avg.push(row);
  }
  return avg;
}
