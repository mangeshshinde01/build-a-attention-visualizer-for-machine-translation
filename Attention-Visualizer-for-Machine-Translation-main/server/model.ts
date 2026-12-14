import fs from 'node:fs';

export const SPECIAL_TOKENS = {
  PAD: '<pad>',
  BOS: '<bos>',
  EOS: '<eos>',
  UNK: '<unk>',
} as const;

export interface ModelConfig {
  dModel: number; // 48
  nHeads: number; // 4
  dHead: number; // 12
  nLayers: number; // 2
  maxLen: number; // 24
}

export const DEFAULT_CONFIG: ModelConfig = {
  dModel: 32,
  nHeads: 4,
  dHead: 8,
  nLayers: 2,
  maxLen: 24,
};

export interface Vocab {
  tokenToId: Record<string, number>;
  idToToken: string[];
}

export function buildVocab(sentences: string[]): Vocab {
  const counts = new Map<string, number>();
  for (const s of sentences) {
    for (const tok of tokenizeSentence(s)) {
      counts.set(tok, (counts.get(tok) ?? 0) + 1);
    }
  }
  const idToToken: string[] = [
    SPECIAL_TOKENS.PAD,
    SPECIAL_TOKENS.BOS,
    SPECIAL_TOKENS.EOS,
    SPECIAL_TOKENS.UNK,
  ];
  const sorted = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  for (const [tok] of sorted) {
    if (!idToToken.includes(tok)) {
      idToToken.push(tok);
    }
  }
  const tokenToId: Record<string, number> = {};
  idToToken.forEach((tok, idx) => {
    tokenToId[tok] = idx;
  });
  return { tokenToId, idToToken };
}

export function tokenizeSentence(text: string): string[] {
  const cleaned = text
    .toLowerCase()
    .replace(/([?.!,;:])/g, ' $1 ')
    .replace(/([a-zàâäéèêëîïôöùûüç])'([a-zàâäéèêëîïôöùûüç])/gi, "$1' $2")
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return [];
  return cleaned.split(' ');
}

export function encodeTokens(tokens: string[], vocab: Vocab, addBos = false, addEos = true): number[] {
  const unkId = vocab.tokenToId[SPECIAL_TOKENS.UNK];
  const ids: number[] = [];
  if (addBos) ids.push(vocab.tokenToId[SPECIAL_TOKENS.BOS]);
  for (const tok of tokens) {
    ids.push(vocab.tokenToId[tok] ?? unkId);
  }
  if (addEos) ids.push(vocab.tokenToId[SPECIAL_TOKENS.EOS]);
  return ids;
}

// Weight tensor wrapper (2D matrix stored row-major in Float32Array)
export interface Matrix {
  rows: number;
  cols: number;
  data: Float32Array;
}

export function createMatrix(rows: number, cols: number, scale = 0.08, seedObj = { s: 1337 }): Matrix {
  const data = new Float32Array(rows * cols);
  for (let i = 0; i < data.length; i++) {
    // Box-Muller deterministic pseudo-normal
    seedObj.s = (seedObj.s * 1664525 + 1013904223) >>> 0;
    const u1 = Math.max(1e-7, seedObj.s / 4294967296);
    seedObj.s = (seedObj.s * 1664525 + 1013904223) >>> 0;
    const u2 = seedObj.s / 4294967296;
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    data[i] = z * scale;
  }
  return { rows, cols, data };
}

export function createVector(len: number, val = 0): Float32Array {
  const v = new Float32Array(len);
  if (val !== 0) v.fill(val);
  return v;
}

export interface GRUParams {
  inputSize: number;
  hiddenSize: number;
  Wz: Matrix; // [hidden, input]
  Uz: Matrix; // [hidden, hidden]
  bz: Float32Array;
  Wr: Matrix;
  Ur: Matrix;
  br: Float32Array;
  Wh: Matrix;
  Uh: Matrix;
  bh: Float32Array;
}

export function createGRU(inputSize: number, hiddenSize: number, seedObj: { s: number }): GRUParams {
  const scaleIn = Math.sqrt(2 / (inputSize + hiddenSize));
  const scaleHid = Math.sqrt(2 / (hiddenSize + hiddenSize));
  return {
    inputSize,
    hiddenSize,
    Wz: createMatrix(hiddenSize, inputSize, scaleIn, seedObj),
    Uz: createMatrix(hiddenSize, hiddenSize, scaleHid, seedObj),
    bz: createVector(hiddenSize, 0),
    Wr: createMatrix(hiddenSize, inputSize, scaleIn, seedObj),
    Ur: createMatrix(hiddenSize, hiddenSize, scaleHid, seedObj),
    br: createVector(hiddenSize, 0),
    Wh: createMatrix(hiddenSize, inputSize, scaleIn, seedObj),
    Uh: createMatrix(hiddenSize, hiddenSize, scaleHid, seedObj),
    bh: createVector(hiddenSize, 0),
  };
}

export interface MultiHeadAttnParams {
  dModel: number;
  nHeads: number;
  dHead: number;
  Wq: Matrix; // [dModel, dModel]
  Wk: Matrix; // [dModel, dModel]
  Wv: Matrix; // [dModel, dModel]
  Wo: Matrix; // [dModel, dModel]
}

export function createMultiHeadAttn(dModel: number, nHeads: number, seedObj: { s: number }): MultiHeadAttnParams {
  const scale = Math.sqrt(2 / (dModel + dModel));
  return {
    dModel,
    nHeads,
    dHead: dModel / nHeads,
    Wq: createMatrix(dModel, dModel, scale, seedObj),
    Wk: createMatrix(dModel, dModel, scale, seedObj),
    Wv: createMatrix(dModel, dModel, scale, seedObj),
    Wo: createMatrix(dModel, dModel, scale, seedObj),
  };
}

export interface Seq2SeqWeights {
  srcEmb: Matrix; // [V_src, dModel]
  tgtEmb: Matrix; // [V_tgt, dModel]
  encFwd1: GRUParams; // input dModel -> hidden dModel/2
  encBwd1: GRUParams; // input dModel -> hidden dModel/2
  enc2: GRUParams; // input dModel -> hidden dModel
  init1W: Matrix; // [dModel, dModel]
  init1b: Float32Array;
  init2W: Matrix; // [dModel, dModel]
  init2b: Float32Array;
  dec1: GRUParams; // input 2*dModel -> hidden dModel
  attn1: MultiHeadAttnParams;
  dec2: GRUParams; // input 2*dModel -> hidden dModel
  attn2: MultiHeadAttnParams;
  outCtxW: Matrix; // [dModel, 2*dModel]
  outCtxb: Float32Array;
  outProjW: Matrix; // [V_tgt, dModel]
  outProjb: Float32Array;
}

export interface TrainingMetrics {
  corpusSize: number;
  srcVocabSize: number;
  tgtVocabSize: number;
  totalParameters: number;
  epochsCompleted: number;
  trainingTimeSec: number;
  history: Array<{
    epoch: number;
    trainLoss: number;
    valLoss: number;
    tokenAccuracy: number;
    perplexity: number;
  }>;
}

export interface SerializedModel {
  config: ModelConfig;
  srcVocab: Vocab;
  tgtVocab: Vocab;
  metrics: TrainingMetrics;
  weights: Record<string, number[]>;
}

export function createSeq2SeqWeights(
  srcVocabSize: number,
  tgtVocabSize: number,
  config: ModelConfig = DEFAULT_CONFIG
): Seq2SeqWeights {
  const seedObj = { s: 20261214 };
  const D = config.dModel;
  const H1 = D / 2;
  return {
    srcEmb: createMatrix(srcVocabSize, D, 0.1, seedObj),
    tgtEmb: createMatrix(tgtVocabSize, D, 0.1, seedObj),
    encFwd1: createGRU(D, H1, seedObj),
    encBwd1: createGRU(D, H1, seedObj),
    enc2: createGRU(D, D, seedObj),
    init1W: createMatrix(D, D, Math.sqrt(1 / D), seedObj),
    init1b: createVector(D, 0),
    init2W: createMatrix(D, D, Math.sqrt(1 / D), seedObj),
    init2b: createVector(D, 0),
    dec1: createGRU(2 * D, D, seedObj),
    attn1: createMultiHeadAttn(D, config.nHeads, seedObj),
    dec2: createGRU(2 * D, D, seedObj),
    attn2: createMultiHeadAttn(D, config.nHeads, seedObj),
    outCtxW: createMatrix(D, 2 * D, Math.sqrt(2 / (3 * D)), seedObj),
    outCtxb: createVector(D, 0),
    outProjW: createMatrix(tgtVocabSize, D, Math.sqrt(1 / D), seedObj),
    outProjb: createVector(tgtVocabSize, 0),
  };
}

// Linear algebra helpers
export function matVecMul(W: Matrix, x: Float32Array, out: Float32Array, addBias?: Float32Array) {
  const { rows, cols, data } = W;
  for (let r = 0; r < rows; r++) {
    let sum = addBias ? addBias[r] : 0;
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      sum += data[offset + c] * x[c];
    }
    out[r] = sum;
  }
}

export function matVecAdd(W: Matrix, x: Float32Array, out: Float32Array) {
  const { rows, cols, data } = W;
  for (let r = 0; r < rows; r++) {
    let sum = out[r];
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      sum += data[offset + c] * x[c];
    }
    out[r] = sum;
  }
}

export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function softmaxInPlace(arr: Float32Array, len = arr.length) {
  let max = -Infinity;
  for (let i = 0; i < len; i++) {
    if (arr[i] > max) max = arr[i];
  }
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(arr[i] - max);
    arr[i] = e;
    sum += e;
  }
  const inv = 1 / (sum + 1e-12);
  for (let i = 0; i < len; i++) {
    arr[i] *= inv;
  }
}

export interface GRUStepCache {
  x: Float32Array;
  hPrev: Float32Array;
  z: Float32Array;
  r: Float32Array;
  rH: Float32Array;
  hCand: Float32Array;
  hNext: Float32Array;
}

export function gruStepForward(
  gru: GRUParams,
  x: Float32Array,
  hPrev: Float32Array
): GRUStepCache {
  const H = gru.hiddenSize;
  const z = new Float32Array(H);
  const r = new Float32Array(H);
  const rH = new Float32Array(H);
  const hCand = new Float32Array(H);
  const hNext = new Float32Array(H);

  matVecMul(gru.Wz, x, z, gru.bz);
  matVecAdd(gru.Uz, hPrev, z);
  for (let i = 0; i < H; i++) z[i] = sigmoid(z[i]);

  matVecMul(gru.Wr, x, r, gru.br);
  matVecAdd(gru.Ur, hPrev, r);
  for (let i = 0; i < H; i++) {
    r[i] = sigmoid(r[i]);
    rH[i] = r[i] * hPrev[i];
  }

  matVecMul(gru.Wh, x, hCand, gru.bh);
  matVecAdd(gru.Uh, rH, hCand);
  for (let i = 0; i < H; i++) {
    const hc = Math.tanh(hCand[i]);
    hCand[i] = hc;
    hNext[i] = (1 - z[i]) * hPrev[i] + z[i] * hc;
  }

  return { x, hPrev, z, r, rH, hCand, hNext };
}

export interface AttnStepResult {
  context: Float32Array; // [dModel]
  weights: number[][]; // [nHeads][srcLen]
  // Cached for backprop
  q: Float32Array;
  kList: Float32Array[];
  vList: Float32Array[];
  concatHeads: Float32Array;
}

export function multiHeadAttnForward(
  attn: MultiHeadAttnParams,
  queryVec: Float32Array, // [dModel]
  encStates: Float32Array[], // [srcLen][dModel]
  precomputedK?: Float32Array[],
  precomputedV?: Float32Array[]
): AttnStepResult {
  const { dModel, nHeads, dHead } = attn;
  const srcLen = encStates.length;
  const q = new Float32Array(dModel);
  matVecMul(attn.Wq, queryVec, q);

  const kList =
    precomputedK ??
    encStates.map((h) => {
      const k = new Float32Array(dModel);
      matVecMul(attn.Wk, h, k);
      return k;
    });
  const vList =
    precomputedV ??
    encStates.map((h) => {
      const v = new Float32Array(dModel);
      matVecMul(attn.Wv, h, v);
      return v;
    });

  const scale = 1 / Math.sqrt(dHead);
  const weights: number[][] = [];
  const concatHeads = new Float32Array(dModel);

  for (let head = 0; head < nHeads; head++) {
    const offset = head * dHead;
    const scores = new Float32Array(srcLen);
    for (let i = 0; i < srcLen; i++) {
      let dot = 0;
      const k = kList[i];
      for (let d = 0; d < dHead; d++) {
        dot += q[offset + d] * k[offset + d];
      }
      scores[i] = dot * scale;
    }
    softmaxInPlace(scores, srcLen);
    weights.push(Array.from(scores));

    for (let i = 0; i < srcLen; i++) {
      const w = scores[i];
      const v = vList[i];
      for (let d = 0; d < dHead; d++) {
        concatHeads[offset + d] += w * v[offset + d];
      }
    }
  }

  const context = new Float32Array(dModel);
  matVecMul(attn.Wo, concatHeads, context);

  return { context, weights, q, kList, vList, concatHeads };
}

export interface TranslationStepDetail {
  step: number;
  token: string;
  tokenId: number;
  probability: number;
  topCandidates: Array<{ token: string; probability: number }>;
  // [layer][head][srcIdx]
  attention: number[][][];
}

export interface TranslationResult {
  sourceText: string;
  sourceTokens: string[];
  targetTokens: string[];
  translation: string;
  unknownTokens: string[];
  steps: TranslationStepDetail[];
  // attentionMatrices[layer][head][tgtIdx][srcIdx]
  attentionMatrices: number[][][][];
  architecture: {
    encoder: string;
    decoder: string;
    nLayers: number;
    nHeads: number;
    dModel: number;
  };
}

export function encodeSource(
  weights: Seq2SeqWeights,
  config: ModelConfig,
  srcIds: number[]
): {
  enc1: Float32Array[];
  enc2: Float32Array[];
  fwd1Caches: GRUStepCache[];
  bwd1Caches: GRUStepCache[];
  enc2Caches: GRUStepCache[];
  enc1Last: Float32Array;
  enc2Last: Float32Array;
} {
  const D = config.dModel;
  const H1 = D / 2;
  const T = srcIds.length;

  const embs: Float32Array[] = srcIds.map((id) => {
    const start = id * D;
    return weights.srcEmb.data.slice(start, start + D);
  });

  // Layer 1 Bidirectional GRU
  let hFwd: Float32Array = new Float32Array(H1);
  const fwd1Caches: GRUStepCache[] = new Array(T);
  for (let t = 0; t < T; t++) {
    const cache = gruStepForward(weights.encFwd1, embs[t], hFwd);
    fwd1Caches[t] = cache;
    hFwd = cache.hNext;
  }

  let hBwd: Float32Array = new Float32Array(H1);
  const bwd1Caches: GRUStepCache[] = new Array(T);
  for (let t = T - 1; t >= 0; t--) {
    const cache = gruStepForward(weights.encBwd1, embs[t], hBwd);
    bwd1Caches[t] = cache;
    hBwd = cache.hNext;
  }

  const enc1: Float32Array[] = new Array(T);
  for (let t = 0; t < T; t++) {
    const combined = new Float32Array(D);
    combined.set(fwd1Caches[t].hNext, 0);
    combined.set(bwd1Caches[t].hNext, H1);
    enc1[t] = combined;
  }

  // Layer 2 Forward GRU with residual
  let h2: Float32Array = new Float32Array(D);
  const enc2: Float32Array[] = new Array(T);
  const enc2Caches: GRUStepCache[] = new Array(T);
  for (let t = 0; t < T; t++) {
    const cache = gruStepForward(weights.enc2, enc1[t], h2);
    enc2Caches[t] = cache;
    h2 = cache.hNext;
    const res = new Float32Array(D);
    for (let d = 0; d < D; d++) {
      res[d] = cache.hNext[d] + 0.5 * enc1[t][d];
    }
    enc2[t] = res;
  }

  // Combine final directional states for decoder initialization
  const enc1Last = new Float32Array(D);
  enc1Last.set(fwd1Caches[T - 1].hNext, 0);
  enc1Last.set(bwd1Caches[0].hNext, H1);
  const enc2Last = enc2[T - 1];

  return { enc1, enc2, fwd1Caches, bwd1Caches, enc2Caches, enc1Last, enc2Last };
}

export function initDecoderStates(
  weights: Seq2SeqWeights,
  config: ModelConfig,
  enc1Last: Float32Array,
  enc2Last: Float32Array
): { s1: Float32Array; s2: Float32Array } {
  const D = config.dModel;
  const s1 = new Float32Array(D);
  const s2 = new Float32Array(D);
  matVecMul(weights.init1W, enc1Last, s1, weights.init1b);
  matVecMul(weights.init2W, enc2Last, s2, weights.init2b);
  for (let i = 0; i < D; i++) {
    s1[i] = Math.tanh(s1[i]);
    s2[i] = Math.tanh(s2[i]);
  }
  return { s1, s2 };
}

export function translateSentence(
  sourceText: string,
  weights: Seq2SeqWeights,
  config: ModelConfig,
  srcVocab: Vocab,
  tgtVocab: Vocab
): TranslationResult {
  const rawTokens = tokenizeSentence(sourceText);
  const tokens = rawTokens.length > 0 ? rawTokens : ['.'];
  const unkId = srcVocab.tokenToId[SPECIAL_TOKENS.UNK];
  const unknownTokens = tokens.filter((t) => srcVocab.tokenToId[t] === undefined);

  const srcIds = encodeTokens(tokens, srcVocab, false, true);
  const srcTokenLabels = [...tokens, SPECIAL_TOKENS.EOS];

  const { enc1, enc2, enc1Last, enc2Last } = encodeSource(weights, config, srcIds);
  let { s1, s2 } = initDecoderStates(weights, config, enc1Last, enc2Last);

  const D = config.dModel;
  let prevCtx2: Float32Array = new Float32Array(D);
  let curTgtId = tgtVocab.tokenToId[SPECIAL_TOKENS.BOS];
  const eosId = tgtVocab.tokenToId[SPECIAL_TOKENS.EOS];

  // Precompute K, V for both layers
  const k1List = enc1.map((h) => {
    const k = new Float32Array(D);
    matVecMul(weights.attn1.Wk, h, k);
    return k;
  });
  const v1List = enc1.map((h) => {
    const v = new Float32Array(D);
    matVecMul(weights.attn1.Wv, h, v);
    return v;
  });
  const k2List = enc2.map((h) => {
    const k = new Float32Array(D);
    matVecMul(weights.attn2.Wk, h, k);
    return k;
  });
  const v2List = enc2.map((h) => {
    const v = new Float32Array(D);
    matVecMul(weights.attn2.Wv, h, v);
    return v;
  });

  const targetTokens: string[] = [];
  const steps: TranslationStepDetail[] = [];

  // attentionMatrices[layer][head][tgtIdx][srcIdx]
  const attentionMatrices: number[][][][] = Array.from({ length: config.nLayers }, () =>
    Array.from({ length: config.nHeads }, () => [])
  );

  const Vtgt = tgtVocab.idToToken.length;
  const dec1In = new Float32Array(2 * D);
  const dec2In = new Float32Array(2 * D);
  const ctxCat = new Float32Array(2 * D);
  const attHidden = new Float32Array(D);
  const logits = new Float32Array(Vtgt);

  for (let step = 0; step < config.maxLen; step++) {
    const embStart = curTgtId * D;
    dec1In.set(weights.tgtEmb.data.subarray(embStart, embStart + D), 0);
    dec1In.set(prevCtx2, D);

    const d1Cache = gruStepForward(weights.dec1, dec1In, s1);
    s1 = d1Cache.hNext;

    const a1 = multiHeadAttnForward(weights.attn1, s1, enc1, k1List, v1List);

    dec2In.set(s1, 0);
    dec2In.set(a1.context, D);
    const d2Cache = gruStepForward(weights.dec2, dec2In, s2);
    s2 = d2Cache.hNext;

    const a2 = multiHeadAttnForward(weights.attn2, s2, enc2, k2List, v2List);
    prevCtx2 = a2.context;

    ctxCat.set(s2, 0);
    ctxCat.set(a2.context, D);
    matVecMul(weights.outCtxW, ctxCat, attHidden, weights.outCtxb);
    for (let i = 0; i < D; i++) attHidden[i] = Math.tanh(attHidden[i]);

    matVecMul(weights.outProjW, attHidden, logits, weights.outProjb);
    softmaxInPlace(logits, Vtgt);

    // Greedy argmax + top 5 candidates
    let bestId = 0;
    let bestProb = -1;
    const candidatePairs: Array<{ id: number; prob: number }> = [];
    for (let v = 0; v < Vtgt; v++) {
      const p = logits[v];
      if (p > bestProb) {
        bestProb = p;
        bestId = v;
      }
      if (v >= 2) {
        candidatePairs.push({ id: v, prob: p });
      }
    }
    candidatePairs.sort((a, b) => b.prob - a.prob);
    const topCandidates = candidatePairs.slice(0, 5).map((c) => ({
      token: tgtVocab.idToToken[c.id],
      probability: Number(c.prob.toFixed(4)),
    }));

    const outTok = tgtVocab.idToToken[bestId];
    targetTokens.push(outTok);

    for (let h = 0; h < config.nHeads; h++) {
      attentionMatrices[0][h].push(a1.weights[h]);
      attentionMatrices[1][h].push(a2.weights[h]);
    }

    steps.push({
      step,
      token: outTok,
      tokenId: bestId,
      probability: Number(bestProb.toFixed(4)),
      topCandidates,
      attention: [a1.weights, a2.weights],
    });

    if (bestId === eosId) break;
    curTgtId = bestId;
    if (unkId < 0) break;
  }

  // Human-readable formatted translation (without <eos>)
  const displayTokens = targetTokens.filter((t) => t !== SPECIAL_TOKENS.EOS);
  const translation = formatFrenchDetokenized(displayTokens);

  return {
    sourceText,
    sourceTokens: srcTokenLabels,
    targetTokens,
    translation,
    unknownTokens,
    steps,
    attentionMatrices,
    architecture: {
      encoder: '2-Layer Bi-GRU + Residual GRU',
      decoder: '2-Layer Input-Feeding GRU',
      nLayers: config.nLayers,
      nHeads: config.nHeads,
      dModel: config.dModel,
    },
  };
}

function formatFrenchDetokenized(tokens: string[]): string {
  let out = '';
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (i === 0) {
      out += t;
    } else if (/^[.,!?;:]$/.test(t)) {
      out += t === '?' || t === '!' ? ` ${t}` : t;
    } else if (tokens[i - 1].endsWith("'")) {
      out += t;
    } else {
      out += ` ${t}`;
    }
  }
  return out;
}

export function serializeModel(
  config: ModelConfig,
  srcVocab: Vocab,
  tgtVocab: Vocab,
  metrics: TrainingMetrics,
  weights: Seq2SeqWeights,
  filePath: string
) {
  const flat: Record<string, number[]> = {
    srcEmb: Array.from(weights.srcEmb.data),
    tgtEmb: Array.from(weights.tgtEmb.data),
    init1W: Array.from(weights.init1W.data),
    init1b: Array.from(weights.init1b),
    init2W: Array.from(weights.init2W.data),
    init2b: Array.from(weights.init2b),
    outCtxW: Array.from(weights.outCtxW.data),
    outCtxb: Array.from(weights.outCtxb),
    outProjW: Array.from(weights.outProjW.data),
    outProjb: Array.from(weights.outProjb),
  };

  const packGRU = (prefix: string, g: GRUParams) => {
    flat[`${prefix}.Wz`] = Array.from(g.Wz.data);
    flat[`${prefix}.Uz`] = Array.from(g.Uz.data);
    flat[`${prefix}.bz`] = Array.from(g.bz);
    flat[`${prefix}.Wr`] = Array.from(g.Wr.data);
    flat[`${prefix}.Ur`] = Array.from(g.Ur.data);
    flat[`${prefix}.br`] = Array.from(g.br);
    flat[`${prefix}.Wh`] = Array.from(g.Wh.data);
    flat[`${prefix}.Uh`] = Array.from(g.Uh.data);
    flat[`${prefix}.bh`] = Array.from(g.bh);
  };

  const packAttn = (prefix: string, a: MultiHeadAttnParams) => {
    flat[`${prefix}.Wq`] = Array.from(a.Wq.data);
    flat[`${prefix}.Wk`] = Array.from(a.Wk.data);
    flat[`${prefix}.Wv`] = Array.from(a.Wv.data);
    flat[`${prefix}.Wo`] = Array.from(a.Wo.data);
  };

  packGRU('encFwd1', weights.encFwd1);
  packGRU('encBwd1', weights.encBwd1);
  packGRU('enc2', weights.enc2);
  packGRU('dec1', weights.dec1);
  packGRU('dec2', weights.dec2);
  packAttn('attn1', weights.attn1);
  packAttn('attn2', weights.attn2);

  const payload: SerializedModel = {
    config,
    srcVocab,
    tgtVocab,
    metrics,
    weights: flat,
  };
  fs.writeFileSync(filePath, JSON.stringify(payload));
}

export function loadSerializedModel(filePath: string): {
  config: ModelConfig;
  srcVocab: Vocab;
  tgtVocab: Vocab;
  metrics: TrainingMetrics;
  weights: Seq2SeqWeights;
} {
  const raw = JSON.parse(fs.readFileSync(filePath, 'utf-8')) as SerializedModel;
  const weights = createSeq2SeqWeights(
    raw.srcVocab.idToToken.length,
    raw.tgtVocab.idToToken.length,
    raw.config
  );
  const f = raw.weights;
  const copy = (target: Float32Array, src: number[]) => {
    target.set(src);
  };
  copy(weights.srcEmb.data, f.srcEmb);
  copy(weights.tgtEmb.data, f.tgtEmb);
  copy(weights.init1W.data, f.init1W);
  copy(weights.init1b, f.init1b);
  copy(weights.init2W.data, f.init2W);
  copy(weights.init2b, f.init2b);
  copy(weights.outCtxW.data, f.outCtxW);
  copy(weights.outCtxb, f.outCtxb);
  copy(weights.outProjW.data, f.outProjW);
  copy(weights.outProjb, f.outProjb);

  const unpackGRU = (prefix: string, g: GRUParams) => {
    copy(g.Wz.data, f[`${prefix}.Wz`]);
    copy(g.Uz.data, f[`${prefix}.Uz`]);
    copy(g.bz, f[`${prefix}.bz`]);
    copy(g.Wr.data, f[`${prefix}.Wr`]);
    copy(g.Ur.data, f[`${prefix}.Ur`]);
    copy(g.br, f[`${prefix}.br`]);
    copy(g.Wh.data, f[`${prefix}.Wh`]);
    copy(g.Uh.data, f[`${prefix}.Uh`]);
    copy(g.bh, f[`${prefix}.bh`]);
  };
  const unpackAttn = (prefix: string, a: MultiHeadAttnParams) => {
    copy(a.Wq.data, f[`${prefix}.Wq`]);
    copy(a.Wk.data, f[`${prefix}.Wk`]);
    copy(a.Wv.data, f[`${prefix}.Wv`]);
    copy(a.Wo.data, f[`${prefix}.Wo`]);
  };

  unpackGRU('encFwd1', weights.encFwd1);
  unpackGRU('encBwd1', weights.encBwd1);
  unpackGRU('enc2', weights.enc2);
  unpackGRU('dec1', weights.dec1);
  unpackGRU('dec2', weights.dec2);
  unpackAttn('attn1', weights.attn1);
  unpackAttn('attn2', weights.attn2);

  return {
    config: raw.config,
    srcVocab: raw.srcVocab,
    tgtVocab: raw.tgtVocab,
    metrics: raw.metrics,
    weights,
  };
}

export function countParameters(weights: Seq2SeqWeights): number {
  let total = 0;
  const addM = (m: Matrix) => {
    total += m.data.length;
  };
  const addV = (v: Float32Array) => {
    total += v.length;
  };
  const addGRU = (g: GRUParams) => {
    addM(g.Wz);
    addM(g.Uz);
    addV(g.bz);
    addM(g.Wr);
    addM(g.Ur);
    addV(g.br);
    addM(g.Wh);
    addM(g.Uh);
    addV(g.bh);
  };
  const addAttn = (a: MultiHeadAttnParams) => {
    addM(a.Wq);
    addM(a.Wk);
    addM(a.Wv);
    addM(a.Wo);
  };
  addM(weights.srcEmb);
  addM(weights.tgtEmb);
  addGRU(weights.encFwd1);
  addGRU(weights.encBwd1);
  addGRU(weights.enc2);
  addM(weights.init1W);
  addV(weights.init1b);
  addM(weights.init2W);
  addV(weights.init2b);
  addGRU(weights.dec1);
  addAttn(weights.attn1);
  addGRU(weights.dec2);
  addAttn(weights.attn2);
  addM(weights.outCtxW);
  addV(weights.outCtxb);
  addM(weights.outProjW);
  addV(weights.outProjb);
  return total;
}
