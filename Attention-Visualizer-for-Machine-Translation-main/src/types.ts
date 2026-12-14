export interface TranslationCandidate {
  token: string;
  probability: number;
}

export interface TranslationStepDetail {
  step: number;
  token: string;
  tokenId: number;
  probability: number;
  topCandidates: TranslationCandidate[];
  attention: number[][][];
}

export interface TranslationResponse {
  sourceText: string;
  sourceTokens: string[];
  targetTokens: string[];
  translation: string;
  unknownTokens: string[];
  steps: TranslationStepDetail[];
  attentionMatrices: number[][][][]; // [layer][head][tgtIdx][srcIdx]
  inferenceMs: number;
  architecture: {
    encoder: string;
    decoder: string;
    nLayers: number;
    nHeads: number;
    dModel: number;
  };
}

export interface TrainingEpochMetric {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  tokenAccuracy: number;
  perplexity: number;
}

export interface ModelInfoResponse {
  architecture: {
    type: string;
    encoder: string;
    decoder: string;
    attention: string;
    dModel: number;
    nLayers: number;
    nHeads: number;
    dHead: number;
    maxLen: number;
  };
  metrics: {
    corpusSize: number;
    srcVocabSize: number;
    tgtVocabSize: number;
    totalParameters: number;
    epochsCompleted: number;
    trainingTimeSec: number;
    history: TrainingEpochMetric[];
  };
  categories: Record<string, number>;
  benchmarks: Array<{
    label: string;
    en: string;
    note: string;
  }>;
  sourceVocabulary: string[];
}

export interface CorpusSample {
  id: number;
  en: string;
  fr: string;
  category: string;
}

export interface CorpusSamplesResponse {
  totalCorpusSize: number;
  totalMatches: number;
  samples: CorpusSample[];
}

export type ColorScaleId = 'cobalt' | 'viridis' | 'thermal';
