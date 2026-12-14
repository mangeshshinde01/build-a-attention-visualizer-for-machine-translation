import path from 'node:path';
import { ensureCorpusFile } from './corpus.ts';
import {
  buildVocab,
  countParameters,
  createGRU,
  createMatrix,
  createMultiHeadAttn,
  createSeq2SeqWeights,
  createVector,
  DEFAULT_CONFIG,
  encodeTokens,
  encodeSource,
  gruStepForward,
  initDecoderStates,
  matVecMul,
  multiHeadAttnForward,
  serializeModel,
  softmaxInPlace,
  SPECIAL_TOKENS,
  tokenizeSentence,
  translateSentence,
  type AttnStepResult,
  type GRUParams,
  type GRUStepCache,
  type Matrix,
  type ModelConfig,
  type MultiHeadAttnParams,
  type Seq2SeqWeights,
  type TrainingMetrics,
} from './model.ts';

function createZeroGrads(weights: Seq2SeqWeights, config: ModelConfig): Seq2SeqWeights {
  const D = config.dModel;
  const H1 = D / 2;
  const zeroM = (m: Matrix): Matrix => ({ rows: m.rows, cols: m.cols, data: new Float32Array(m.data.length) });
  const zeroV = (v: Float32Array) => new Float32Array(v.length);
  const zeroGRU = (g: GRUParams): GRUParams => ({
    inputSize: g.inputSize,
    hiddenSize: g.hiddenSize,
    Wz: zeroM(g.Wz),
    Uz: zeroM(g.Uz),
    bz: zeroV(g.bz),
    Wr: zeroM(g.Wr),
    Ur: zeroM(g.Ur),
    br: zeroV(g.br),
    Wh: zeroM(g.Wh),
    Uh: zeroM(g.Uh),
    bh: zeroV(g.bh),
  });
  const zeroAttn = (a: MultiHeadAttnParams): MultiHeadAttnParams => ({
    dModel: a.dModel,
    nHeads: a.nHeads,
    dHead: a.dHead,
    Wq: zeroM(a.Wq),
    Wk: zeroM(a.Wk),
    Wv: zeroM(a.Wv),
    Wo: zeroM(a.Wo),
  });
  // Ensure helper references compile cleanly even if unused
  void createGRU;
  void createMatrix;
  void createMultiHeadAttn;
  void createVector;
  void H1;

  return {
    srcEmb: zeroM(weights.srcEmb),
    tgtEmb: zeroM(weights.tgtEmb),
    encFwd1: zeroGRU(weights.encFwd1),
    encBwd1: zeroGRU(weights.encBwd1),
    enc2: zeroGRU(weights.enc2),
    init1W: zeroM(weights.init1W),
    init1b: zeroV(weights.init1b),
    init2W: zeroM(weights.init2W),
    init2b: zeroV(weights.init2b),
    dec1: zeroGRU(weights.dec1),
    attn1: zeroAttn(weights.attn1),
    dec2: zeroGRU(weights.dec2),
    attn2: zeroAttn(weights.attn2),
    outCtxW: zeroM(weights.outCtxW),
    outCtxb: zeroV(weights.outCtxb),
    outProjW: zeroM(weights.outProjW),
    outProjb: zeroV(weights.outProjb),
  };
}

function zeroAll(obj: Seq2SeqWeights) {
  const zM = (m: Matrix) => m.data.fill(0);
  const zG = (g: GRUParams) => {
    zM(g.Wz);
    zM(g.Uz);
    g.bz.fill(0);
    zM(g.Wr);
    zM(g.Ur);
    g.br.fill(0);
    zM(g.Wh);
    zM(g.Uh);
    g.bh.fill(0);
  };
  const zA = (a: MultiHeadAttnParams) => {
    zM(a.Wq);
    zM(a.Wk);
    zM(a.Wv);
    zM(a.Wo);
  };
  zM(obj.srcEmb);
  zM(obj.tgtEmb);
  zG(obj.encFwd1);
  zG(obj.encBwd1);
  zG(obj.enc2);
  zM(obj.init1W);
  obj.init1b.fill(0);
  zM(obj.init2W);
  obj.init2b.fill(0);
  zG(obj.dec1);
  zA(obj.attn1);
  zG(obj.dec2);
  zA(obj.attn2);
  zM(obj.outCtxW);
  obj.outCtxb.fill(0);
  zM(obj.outProjW);
  obj.outProjb.fill(0);
}

// Accumulates dW += dOut * x^T, and returns dx += W^T * dOut
function linearBackward(
  W: Matrix,
  dW: Matrix,
  x: Float32Array,
  dOut: Float32Array,
  dx: Float32Array,
  db?: Float32Array
) {
  const { rows, cols, data } = W;
  const gData = dW.data;
  for (let r = 0; r < rows; r++) {
    const grad = dOut[r];
    if (db) db[r] += grad;
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      gData[offset + c] += grad * x[c];
      dx[c] += data[offset + c] * grad;
    }
  }
}

function gruStepBackward(
  gru: GRUParams,
  gGru: GRUParams,
  cache: GRUStepCache,
  dhNext: Float32Array,
  dxOut: Float32Array,
  dhPrevOut: Float32Array
) {
  const H = gru.hiddenSize;
  const { x, hPrev, z, r, rH, hCand } = cache;

  // hNext = (1 - z) * hPrev + z * hCand
  const dhCandRaw = new Float32Array(H);
  const dzRaw = new Float32Array(H);
  const drH = new Float32Array(H);

  for (let i = 0; i < H; i++) {
    const dhn = dhNext[i];
    dhPrevOut[i] += dhn * (1 - z[i]);
    const dhc = dhn * z[i];
    dhCandRaw[i] = dhc * (1 - hCand[i] * hCand[i]);
    const dz = dhn * (hCand[i] - hPrev[i]);
    dzRaw[i] = dz * z[i] * (1 - z[i]);
  }

  linearBackward(gru.Wh, gGru.Wh, x, dhCandRaw, dxOut, gGru.bh);
  linearBackward(gru.Uh, gGru.Uh, rH, dhCandRaw, drH);

  const drRaw = new Float32Array(H);
  for (let i = 0; i < H; i++) {
    dhPrevOut[i] += drH[i] * r[i];
    const dr = drH[i] * hPrev[i];
    drRaw[i] = dr * r[i] * (1 - r[i]);
  }

  linearBackward(gru.Wr, gGru.Wr, x, drRaw, dxOut, gGru.br);
  linearBackward(gru.Ur, gGru.Ur, hPrev, drRaw, dhPrevOut);

  linearBackward(gru.Wz, gGru.Wz, x, dzRaw, dxOut, gGru.bz);
  linearBackward(gru.Uz, gGru.Uz, hPrev, dzRaw, dhPrevOut);
}

function multiHeadAttnBackward(
  attn: MultiHeadAttnParams,
  gAttn: MultiHeadAttnParams,
  queryVec: Float32Array,
  encStates: Float32Array[],
  res: AttnStepResult,
  dContext: Float32Array,
  dQueryOut: Float32Array,
  dEncStatesOut: Float32Array[]
) {
  const { dModel, nHeads, dHead } = attn;
  const srcLen = encStates.length;
  const scale = 1 / Math.sqrt(dHead);

  const dConcat = new Float32Array(dModel);
  linearBackward(attn.Wo, gAttn.Wo, res.concatHeads, dContext, dConcat);

  const dQ = new Float32Array(dModel);
  const dKList = Array.from({ length: srcLen }, () => new Float32Array(dModel));
  const dVList = Array.from({ length: srcLen }, () => new Float32Array(dModel));

  for (let head = 0; head < nHeads; head++) {
    const offset = head * dHead;
    const weights = res.weights[head];
    const dWeights = new Float32Array(srcLen);

    for (let i = 0; i < srcLen; i++) {
      const w = weights[i];
      const v = res.vList[i];
      const dv = dVList[i];
      let dw = 0;
      for (let d = 0; d < dHead; d++) {
        const dc = dConcat[offset + d];
        dw += dc * v[offset + d];
        dv[offset + d] += dc * w;
      }
      dWeights[i] = dw;
    }

    // Softmax backward: dScore_i = w_i * (dWeight_i - sum_j(w_j * dWeight_j))
    let dotWD = 0;
    for (let i = 0; i < srcLen; i++) {
      dotWD += weights[i] * dWeights[i];
    }

    for (let i = 0; i < srcLen; i++) {
      const dScore = weights[i] * (dWeights[i] - dotWD) * scale;
      const k = res.kList[i];
      const dk = dKList[i];
      for (let d = 0; d < dHead; d++) {
        dQ[offset + d] += dScore * k[offset + d];
        dk[offset + d] += dScore * res.q[offset + d];
      }
    }
  }

  linearBackward(attn.Wq, gAttn.Wq, queryVec, dQ, dQueryOut);
  for (let i = 0; i < srcLen; i++) {
    linearBackward(attn.Wk, gAttn.Wk, encStates[i], dKList[i], dEncStatesOut[i]);
    linearBackward(attn.Wv, gAttn.Wv, encStates[i], dVList[i], dEncStatesOut[i]);
  }
}

interface ForwardBackwardResult {
  loss: number;
  correctTokens: number;
  totalTokens: number;
}

function forwardBackwardPair(
  weights: Seq2SeqWeights,
  grads: Seq2SeqWeights,
  config: ModelConfig,
  srcIds: number[],
  tgtIds: number[], // starts with BOS, ends with EOS
  Vtgt: number
): ForwardBackwardResult {
  const D = config.dModel;
  const H1 = D / 2;
  const srcLen = srcIds.length;
  const decSteps = tgtIds.length - 1;

  // 1. Encode
  const enc = encodeSource(weights, config, srcIds);
  const { s1: initS1, s2: initS2 } = initDecoderStates(weights, config, enc.enc1Last, enc.enc2Last);

  const k1List = enc.enc1.map((h) => {
    const k = new Float32Array(D);
    matVecMul(weights.attn1.Wk, h, k);
    return k;
  });
  const v1List = enc.enc1.map((h) => {
    const v = new Float32Array(D);
    matVecMul(weights.attn1.Wv, h, v);
    return v;
  });
  const k2List = enc.enc2.map((h) => {
    const k = new Float32Array(D);
    matVecMul(weights.attn2.Wk, h, k);
    return k;
  });
  const v2List = enc.enc2.map((h) => {
    const v = new Float32Array(D);
    matVecMul(weights.attn2.Wv, h, v);
    return v;
  });

  // 2. Decode forward (teacher forcing)
  const d1Caches: GRUStepCache[] = new Array(decSteps);
  const d2Caches: GRUStepCache[] = new Array(decSteps);
  const a1Caches: AttnStepResult[] = new Array(decSteps);
  const a2Caches: AttnStepResult[] = new Array(decSteps);
  const ctxCatCaches: Float32Array[] = new Array(decSteps);
  const attHiddenCaches: Float32Array[] = new Array(decSteps);
  const probsCaches: Float32Array[] = new Array(decSteps);

  let s1 = initS1;
  let s2 = initS2;
  let prevCtx2: Float32Array = new Float32Array(D);

  let loss = 0;
  let correctTokens = 0;

  for (let t = 0; t < decSteps; t++) {
    const inId = tgtIds[t];
    const targetId = tgtIds[t + 1];

    const dec1In = new Float32Array(2 * D);
    const embStart = inId * D;
    dec1In.set(weights.tgtEmb.data.subarray(embStart, embStart + D), 0);
    dec1In.set(prevCtx2, D);

    const d1 = gruStepForward(weights.dec1, dec1In, s1);
    s1 = d1.hNext;
    d1Caches[t] = d1;

    const a1 = multiHeadAttnForward(weights.attn1, s1, enc.enc1, k1List, v1List);
    a1Caches[t] = a1;

    const dec2In = new Float32Array(2 * D);
    dec2In.set(s1, 0);
    dec2In.set(a1.context, D);
    const d2 = gruStepForward(weights.dec2, dec2In, s2);
    s2 = d2.hNext;
    d2Caches[t] = d2;

    const a2 = multiHeadAttnForward(weights.attn2, s2, enc.enc2, k2List, v2List);
    a2Caches[t] = a2;
    prevCtx2 = a2.context;

    const ctxCat = new Float32Array(2 * D);
    ctxCat.set(s2, 0);
    ctxCat.set(a2.context, D);
    ctxCatCaches[t] = ctxCat;

    const attHidden = new Float32Array(D);
    matVecMul(weights.outCtxW, ctxCat, attHidden, weights.outCtxb);
    for (let i = 0; i < D; i++) attHidden[i] = Math.tanh(attHidden[i]);
    attHiddenCaches[t] = attHidden;

    const logits = new Float32Array(Vtgt);
    matVecMul(weights.outProjW, attHidden, logits, weights.outProjb);
    softmaxInPlace(logits, Vtgt);
    probsCaches[t] = logits;

    loss += -Math.log(Math.max(logits[targetId], 1e-12));

    let bestId = 0;
    let bestP = -1;
    for (let v = 0; v < Vtgt; v++) {
      if (logits[v] > bestP) {
        bestP = logits[v];
        bestId = v;
      }
    }
    if (bestId === targetId) correctTokens++;
  }

  // 3. Backward through decoder
  const dEnc1 = Array.from({ length: srcLen }, () => new Float32Array(D));
  const dEnc2 = Array.from({ length: srcLen }, () => new Float32Array(D));
  let ds1Next = new Float32Array(D);
  let ds2Next = new Float32Array(D);
  let dPrevCtx2 = new Float32Array(D);

  for (let t = decSteps - 1; t >= 0; t--) {
    const inId = tgtIds[t];
    const targetId = tgtIds[t + 1];

    const dLogits = probsCaches[t].slice();
    dLogits[targetId] -= 1;

    const dAttHidden = new Float32Array(D);
    linearBackward(weights.outProjW, grads.outProjW, attHiddenCaches[t], dLogits, dAttHidden, grads.outProjb);

    const ah = attHiddenCaches[t];
    for (let i = 0; i < D; i++) {
      dAttHidden[i] *= 1 - ah[i] * ah[i];
    }

    const dCtxCat = new Float32Array(2 * D);
    linearBackward(weights.outCtxW, grads.outCtxW, ctxCatCaches[t], dAttHidden, dCtxCat, grads.outCtxb);

    const ds2 = new Float32Array(D);
    const dCtx2 = new Float32Array(D);
    for (let i = 0; i < D; i++) {
      ds2[i] = dCtxCat[i] + ds2Next[i];
      dCtx2[i] = dCtxCat[D + i] + dPrevCtx2[i];
    }

    multiHeadAttnBackward(
      weights.attn2,
      grads.attn2,
      d2Caches[t].hNext,
      enc.enc2,
      a2Caches[t],
      dCtx2,
      ds2,
      dEnc2
    );

    const dDec2In = new Float32Array(2 * D);
    const ds2Prev = new Float32Array(D);
    gruStepBackward(weights.dec2, grads.dec2, d2Caches[t], ds2, dDec2In, ds2Prev);
    ds2Next = ds2Prev;

    const ds1 = new Float32Array(D);
    const dCtx1 = new Float32Array(D);
    for (let i = 0; i < D; i++) {
      ds1[i] = dDec2In[i] + ds1Next[i];
      dCtx1[i] = dDec2In[D + i];
    }

    multiHeadAttnBackward(
      weights.attn1,
      grads.attn1,
      d1Caches[t].hNext,
      enc.enc1,
      a1Caches[t],
      dCtx1,
      ds1,
      dEnc1
    );

    const dDec1In = new Float32Array(2 * D);
    const ds1Prev = new Float32Array(D);
    gruStepBackward(weights.dec1, grads.dec1, d1Caches[t], ds1, dDec1In, ds1Prev);
    ds1Next = ds1Prev;

    const embStart = inId * D;
    for (let i = 0; i < D; i++) {
      grads.tgtEmb.data[embStart + i] += dDec1In[i];
    }
    dPrevCtx2 = dDec1In.slice(D, 2 * D);
  }

  // Backward through decoder initial states
  const dEnc1Last = new Float32Array(D);
  const dEnc2Last = new Float32Array(D);
  const dInit1Raw = new Float32Array(D);
  const dInit2Raw = new Float32Array(D);
  for (let i = 0; i < D; i++) {
    dInit1Raw[i] = ds1Next[i] * (1 - initS1[i] * initS1[i]);
    dInit2Raw[i] = ds2Next[i] * (1 - initS2[i] * initS2[i]);
  }
  linearBackward(weights.init1W, grads.init1W, enc.enc1Last, dInit1Raw, dEnc1Last, grads.init1b);
  linearBackward(weights.init2W, grads.init2W, enc.enc2Last, dInit2Raw, dEnc2Last, grads.init2b);

  for (let i = 0; i < D; i++) {
    dEnc2[srcLen - 1][i] += dEnc2Last[i];
  }

  // 4. Backward through Encoder Layer 2 (with residual 0.5 * enc1[t])
  let dh2Next = new Float32Array(D);
  for (let t = srcLen - 1; t >= 0; t--) {
    const dh2Total = new Float32Array(D);
    for (let i = 0; i < D; i++) {
      dh2Total[i] = dEnc2[t][i] + dh2Next[i];
      dEnc1[t][i] += 0.5 * dEnc2[t][i];
    }
    const dEnc1From2 = new Float32Array(D);
    const dh2Prev = new Float32Array(D);
    gruStepBackward(weights.enc2, grads.enc2, enc.enc2Caches[t], dh2Total, dEnc1From2, dh2Prev);
    for (let i = 0; i < D; i++) {
      dEnc1[t][i] += dEnc1From2[i];
    }
    dh2Next = dh2Prev;
  }

  // Add gradients from enc1Last to fwd1[srcLen-1] and bwd1[0]
  const dFwdTotal = new Float32Array(H1);
  const dBwdTotal = new Float32Array(H1);

  // Forward pass of Bi-GRU backward
  let dhFwdNext = dEnc1Last.slice(0, H1);
  const dSrcEmbs = Array.from({ length: srcLen }, () => new Float32Array(D));
  for (let t = srcLen - 1; t >= 0; t--) {
    for (let i = 0; i < H1; i++) {
      dFwdTotal[i] = dEnc1[t][i] + dhFwdNext[i];
    }
    const dhFwdPrev = new Float32Array(H1);
    gruStepBackward(weights.encFwd1, grads.encFwd1, enc.fwd1Caches[t], dFwdTotal, dSrcEmbs[t], dhFwdPrev);
    dhFwdNext = dhFwdPrev;
  }

  // Backward pass of Bi-GRU backward (ran from srcLen-1 down to 0)
  let dhBwdNext = dEnc1Last.slice(H1, D);
  for (let t = 0; t < srcLen; t++) {
    for (let i = 0; i < H1; i++) {
      dBwdTotal[i] = dEnc1[t][H1 + i] + dhBwdNext[i];
    }
    const dhBwdPrev = new Float32Array(H1);
    gruStepBackward(weights.encBwd1, grads.encBwd1, enc.bwd1Caches[t], dBwdTotal, dSrcEmbs[t], dhBwdPrev);
    dhBwdNext = dhBwdPrev;
  }

  for (let t = 0; t < srcLen; t++) {
    const start = srcIds[t] * D;
    for (let i = 0; i < D; i++) {
      grads.srcEmb.data[start + i] += dSrcEmbs[t][i];
    }
  }

  return { loss, correctTokens, totalTokens: decSteps };
}

class AdamOptimizer {
  private m: Float32Array[] = [];
  private v: Float32Array[] = [];
  private step = 0;
  private tensors: Float32Array[] = [];
  private gradTensors: Float32Array[] = [];

  constructor(weights: Seq2SeqWeights, grads: Seq2SeqWeights) {
    const register = (w: Float32Array, g: Float32Array) => {
      this.tensors.push(w);
      this.gradTensors.push(g);
      this.m.push(new Float32Array(w.length));
      this.v.push(new Float32Array(w.length));
    };
    const regGRU = (wG: GRUParams, gG: GRUParams) => {
      register(wG.Wz.data, gG.Wz.data);
      register(wG.Uz.data, gG.Uz.data);
      register(wG.bz, gG.bz);
      register(wG.Wr.data, gG.Wr.data);
      register(wG.Ur.data, gG.Ur.data);
      register(wG.br, gG.br);
      register(wG.Wh.data, gG.Wh.data);
      register(wG.Uh.data, gG.Uh.data);
      register(wG.bh, gG.bh);
    };
    const regAttn = (wA: MultiHeadAttnParams, gA: MultiHeadAttnParams) => {
      register(wA.Wq.data, gA.Wq.data);
      register(wA.Wk.data, gA.Wk.data);
      register(wA.Wv.data, gA.Wv.data);
      register(wA.Wo.data, gA.Wo.data);
    };

    register(weights.srcEmb.data, grads.srcEmb.data);
    register(weights.tgtEmb.data, grads.tgtEmb.data);
    regGRU(weights.encFwd1, grads.encFwd1);
    regGRU(weights.encBwd1, grads.encBwd1);
    regGRU(weights.enc2, grads.enc2);
    register(weights.init1W.data, grads.init1W.data);
    register(weights.init1b, grads.init1b);
    register(weights.init2W.data, grads.init2W.data);
    register(weights.init2b, grads.init2b);
    regGRU(weights.dec1, grads.dec1);
    regAttn(weights.attn1, grads.attn1);
    regGRU(weights.dec2, grads.dec2);
    regAttn(weights.attn2, grads.attn2);
    register(weights.outCtxW.data, grads.outCtxW.data);
    register(weights.outCtxb, grads.outCtxb);
    register(weights.outProjW.data, grads.outProjW.data);
    register(weights.outProjb, grads.outProjb);
  }

  update(lr: number, batchScale: number, clipNorm = 3.0) {
    this.step++;
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;

    let normSq = 0;
    for (let t = 0; t < this.gradTensors.length; t++) {
      const g = this.gradTensors[t];
      for (let i = 0; i < g.length; i++) {
        const val = g[i] * batchScale;
        normSq += val * val;
      }
    }
    const norm = Math.sqrt(normSq);
    const clipScale = norm > clipNorm ? clipNorm / (norm + 1e-8) : 1.0;
    const effectiveScale = batchScale * clipScale;

    const bc1 = 1 - Math.pow(b1, this.step);
    const bc2 = 1 - Math.pow(b2, this.step);

    for (let t = 0; t < this.tensors.length; t++) {
      const w = this.tensors[t];
      const g = this.gradTensors[t];
      const m = this.m[t];
      const v = this.v[t];
      for (let i = 0; i < w.length; i++) {
        const gi = g[i] * effectiveScale;
        if (gi === 0 && m[i] === 0) continue;
        const mi = b1 * m[i] + (1 - b1) * gi;
        const vi = b2 * v[i] + (1 - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const mHat = mi / bc1;
        const vHat = vi / bc2;
        w[i] -= lr * (mHat / (Math.sqrt(vHat) + eps));
      }
    }
  }
}

function runGradientCheck(
  weights: Seq2SeqWeights,
  config: ModelConfig,
  srcIds: number[],
  tgtIds: number[],
  Vtgt: number
) {
  const grads = createZeroGrads(weights, config);
  forwardBackwardPair(weights, grads, config, srcIds, tgtIds, Vtgt);

  const eps = 1e-3;
  const checks: Array<{ name: string; w: Float32Array; g: Float32Array; idx: number }> = [
    { name: 'outProjW', w: weights.outProjW.data, g: grads.outProjW.data, idx: 7 },
    { name: 'attn2.Wq', w: weights.attn2.Wq.data, g: grads.attn2.Wq.data, idx: 11 },
    { name: 'attn1.Wk', w: weights.attn1.Wk.data, g: grads.attn1.Wk.data, idx: 5 },
    { name: 'dec1.Wz', w: weights.dec1.Wz.data, g: grads.dec1.Wz.data, idx: 13 },
    { name: 'enc2.Wh', w: weights.enc2.Wh.data, g: grads.enc2.Wh.data, idx: 3 },
    { name: 'encFwd1.Ur', w: weights.encFwd1.Ur.data, g: grads.encFwd1.Ur.data, idx: 2 },
    { name: 'encBwd1.Wz', w: weights.encBwd1.Wz.data, g: grads.encBwd1.Wz.data, idx: 9 },
  ];

  for (const c of checks) {
    const orig = c.w[c.idx];
    c.w[c.idx] = orig + eps;
    const dummy = createZeroGrads(weights, config);
    const lPlus = forwardBackwardPair(weights, dummy, config, srcIds, tgtIds, Vtgt).loss;
    c.w[c.idx] = orig - eps;
    const lMinus = forwardBackwardPair(weights, dummy, config, srcIds, tgtIds, Vtgt).loss;
    c.w[c.idx] = orig;

    const numGrad = (lPlus - lMinus) / (2 * eps);
    const anaGrad = c.g[c.idx];
    const relErr = Math.abs(numGrad - anaGrad) / Math.max(1e-5, Math.abs(numGrad) + Math.abs(anaGrad));
    console.log(
      `GradCheck ${c.name.padEnd(12)}: analytical=${anaGrad.toFixed(6)}, numerical=${numGrad.toFixed(6)}, relErr=${relErr.toExponential(2)}`
    );
  }
}

export async function trainAndSaveModel() {
  const startMs = Date.now();
  const corpusPath = path.resolve(process.cwd(), 'data/corpus.json');
  const modelPath = path.resolve(process.cwd(), 'data/nmt_model.json');

  const pairs = ensureCorpusFile(corpusPath);
  console.log(`Loaded ${pairs.length} sentence pairs.`);

  const srcVocab = buildVocab(pairs.map((p) => p.en));
  const tgtVocab = buildVocab(pairs.map((p) => p.fr));
  console.log(`Vocab sizes — EN: ${srcVocab.idToToken.length}, FR: ${tgtVocab.idToToken.length}`);

  const config = DEFAULT_CONFIG;
  const weights = createSeq2SeqWeights(srcVocab.idToToken.length, tgtVocab.idToToken.length, config);
  const grads = createZeroGrads(weights, config);
  const totalParameters = countParameters(weights);
  console.log(`Total trainable parameters: ${totalParameters.toLocaleString()}`);

  const encoded = pairs.map((p) => ({
    src: encodeTokens(tokenizeSentence(p.en), srcVocab, false, true),
    tgt: encodeTokens(tokenizeSentence(p.fr), tgtVocab, true, true),
  }));

  // Deterministic shuffle & 95/5 train/val split
  let seed = 987654;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const indices = encoded.map((_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  const valCount = 500;
  const valData = indices.slice(0, valCount).map((i) => encoded[i]);
  const trainData = indices.slice(valCount).map((i) => encoded[i]);

  const optimizer = new AdamOptimizer(weights, grads);
  const epochs = 4;
  const batchSize = 48;
  const Vtgt = tgtVocab.idToToken.length;
  const history: TrainingMetrics['history'] = [];

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const epStart = Date.now();
    // Shuffle train indices each epoch
    for (let i = trainData.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [trainData[i], trainData[j]] = [trainData[j], trainData[i]];
    }

    const lr = epoch === 1 ? 0.007 : epoch === 2 ? 0.005 : epoch === 3 ? 0.003 : 0.0015;
    let totalLoss = 0;
    let totalTokens = 0;
    let totalCorrect = 0;

    for (let start = 0; start < trainData.length; start += batchSize) {
      const end = Math.min(trainData.length, start + batchSize);
      zeroAll(grads);
      let batchTokens = 0;
      for (let i = start; i < end; i++) {
        const ex = trainData[i];
        const res = forwardBackwardPair(weights, grads, config, ex.src, ex.tgt, Vtgt);
        totalLoss += res.loss;
        totalCorrect += res.correctTokens;
        totalTokens += res.totalTokens;
        batchTokens += res.totalTokens;
      }
      optimizer.update(lr, 1 / Math.max(1, batchTokens), 3.0);
    }

    // Evaluate validation set (no gradient updates)
    let valLoss = 0;
    let valTokens = 0;
    let valCorrect = 0;
    const dummyGrads = createZeroGrads(weights, config);
    for (const ex of valData) {
      const res = forwardBackwardPair(weights, dummyGrads, config, ex.src, ex.tgt, Vtgt);
      valLoss += res.loss;
      valTokens += res.totalTokens;
      valCorrect += res.correctTokens;
    }

    const avgTrainLoss = totalLoss / totalTokens;
    const avgValLoss = valLoss / valTokens;
    const valAcc = valCorrect / valTokens;
    const perplexity = Math.exp(avgValLoss);
    const epSec = ((Date.now() - epStart) / 1000).toFixed(1);

    history.push({
      epoch,
      trainLoss: Number(avgTrainLoss.toFixed(4)),
      valLoss: Number(avgValLoss.toFixed(4)),
      tokenAccuracy: Number(valAcc.toFixed(4)),
      perplexity: Number(perplexity.toFixed(2)),
    });

    console.log(
      `Epoch ${epoch}/${epochs} (${epSec}s) | TrainLoss: ${avgTrainLoss.toFixed(4)} | ValLoss: ${avgValLoss.toFixed(4)} | ValAcc: ${(valAcc * 100).toFixed(2)}% | PPL: ${perplexity.toFixed(2)}`
    );

    const checkpointMetrics: TrainingMetrics = {
      corpusSize: pairs.length,
      srcVocabSize: srcVocab.idToToken.length,
      tgtVocabSize: tgtVocab.idToToken.length,
      totalParameters,
      epochsCompleted: epoch,
      trainingTimeSec: Number(((Date.now() - startMs) / 1000).toFixed(1)),
      history: [...history],
    };
    serializeModel(config, srcVocab, tgtVocab, checkpointMetrics, weights, modelPath);
  }

  const trainingTimeSec = Number(((Date.now() - startMs) / 1000).toFixed(1));
  console.log(`Saved trained Seq2Seq model to ${modelPath} in ${trainingTimeSec}s.`);

  // Quick sanity translation probes
  const probes = [
    'the black cat sleeps on the table .',
    'she does not speak french .',
    'my friend reads an interesting book .',
    'do you like the blue house ?',
    'they have visited the old museum .',
    'i want a hot coffee today .',
  ];
  for (const p of probes) {
    const res = translateSentence(p, weights, config, srcVocab, tgtVocab);
    console.log(`PROBE "${p}" => "${res.translation}"`);
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  trainAndSaveModel().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
