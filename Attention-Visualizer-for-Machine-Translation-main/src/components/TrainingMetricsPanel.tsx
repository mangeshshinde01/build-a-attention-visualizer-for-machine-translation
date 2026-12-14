import React, { useState } from 'react';
import type { ModelInfoResponse } from '../types';

interface TrainingMetricsPanelProps {
  modelInfo: ModelInfoResponse;
}

export const TrainingMetricsPanel: React.FC<TrainingMetricsPanelProps> = ({ modelInfo }) => {
  const { architecture, metrics } = modelInfo;
  const history = metrics.history;
  const [hoveredEpoch, setHoveredEpoch] = useState<number | null>(null);

  const width = 460;
  const height = 210;
  const padL = 44;
  const padR = 18;
  const padT = 16;
  const padB = 30;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxLoss = Math.max(
    ...history.map((h) => Math.max(h.trainLoss, h.valLoss)),
    1.5
  );

  const getX = (idx: number) =>
    history.length <= 1 ? padL + plotW / 2 : padL + (idx / (history.length - 1)) * plotW;

  const getLossY = (val: number) => padT + (1 - val / (maxLoss * 1.1)) * plotH;
  const getAccY = (acc: number) => padT + (1 - acc) * plotH;

  const trainLossPath = history
    .map((h, i) => `${i === 0 ? 'M' : 'L'} ${getX(i)} ${getLossY(h.trainLoss)}`)
    .join(' ');
  const valLossPath = history
    .map((h, i) => `${i === 0 ? 'M' : 'L'} ${getX(i)} ${getLossY(h.valLoss)}`)
    .join(' ');
  const accPath = history
    .map((h, i) => `${i === 0 ? 'M' : 'L'} ${getX(i)} ${getAccY(h.tokenAccuracy)}`)
    .join(' ');

  const latest = history[history.length - 1];
  const activePoint = hoveredEpoch !== null ? history[hoveredEpoch] : latest;

  return (
    <div className="space-y-6">
      {/* KPI Summary Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Parallel Corpus Size</div>
          <div className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-slate-900">
            {metrics.corpusSize.toLocaleString()}
            <span className="text-xs font-normal text-slate-400 ml-1.5">pairs</span>
          </div>
          <div className="mt-1 text-xs text-slate-500">
            EN {metrics.srcVocabSize} · FR {metrics.tgtVocabSize} tokens
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Validation Token Accuracy</div>
          <div className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-slate-900">
            {((latest?.tokenAccuracy ?? 0) * 100).toFixed(2)}
            <span className="text-xs font-normal text-slate-400 ml-1">%</span>
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-emerald-700">
            Perplexity {latest?.perplexity.toFixed(2)}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Model Architecture</div>
          <div className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-slate-900">
            {architecture.nLayers}L · {architecture.nHeads}H
            <span className="text-xs font-normal text-slate-400 ml-1.5">
              d={architecture.dModel}
            </span>
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {metrics.totalParameters.toLocaleString()} parameters
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Training Convergence</div>
          <div className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-slate-900">
            {latest?.valLoss.toFixed(4)}
            <span className="text-xs font-normal text-slate-400 ml-1.5">val loss</span>
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            {metrics.epochsCompleted} epochs · {metrics.trainingTimeSec}s
          </div>
        </div>
      </div>

      {/* Dual Charts + Architecture Spec */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Loss Curve */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">Cross-Entropy Loss</h3>
            <div className="flex items-center gap-3 text-xs text-slate-500">
              <span className="flex items-center gap-1.5">
                <span className="inline-block w-3 h-0.5 bg-blue-600" />
                Train
              </span>
              <span className="flex items-center gap-1.5">
                <span className="inline-block w-3 h-0.5 bg-slate-900 border-b border-dashed border-slate-900" />
                Val
              </span>
            </div>
          </div>
          <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
            {[0, 0.5, 1.0, 1.5, 2.0].map((tick) => {
              if (tick > maxLoss * 1.1) return null;
              const y = getLossY(tick);
              return (
                <g key={tick}>
                  <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E8F0" strokeWidth={1} />
                  <text x={padL - 8} y={y + 4} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                    {tick.toFixed(1)}
                  </text>
                </g>
              );
            })}
            <path d={trainLossPath} fill="none" stroke="#2563EB" strokeWidth={2.2} />
            <path d={valLossPath} fill="none" stroke="#0F172A" strokeWidth={2} strokeDasharray="5 3" />
            {history.map((h, i) => (
              <g key={h.epoch} onMouseEnter={() => setHoveredEpoch(i)} className="cursor-pointer">
                <circle cx={getX(i)} cy={getLossY(h.trainLoss)} r={4} fill="#2563EB" />
                <circle cx={getX(i)} cy={getLossY(h.valLoss)} r={4} fill="#0F172A" />
                <text x={getX(i)} y={height - 8} textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
                  Ep {h.epoch}
                </text>
              </g>
            ))}
          </svg>
          {activePoint && (
            <div className="mt-2 pt-2 border-t border-slate-100 flex items-center justify-between text-xs font-mono tabular-nums text-slate-600">
              <span>Epoch {activePoint.epoch}</span>
              <span>
                Train {activePoint.trainLoss.toFixed(4)} · Val {activePoint.valLoss.toFixed(4)}
              </span>
            </div>
          )}
        </div>

        {/* Accuracy Curve */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">Validation Token Accuracy</h3>
            <span className="text-xs font-mono tabular-nums text-emerald-700">
              500 held-out pairs
            </span>
          </div>
          <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
            {[0.25, 0.5, 0.75, 1.0].map((tick) => {
              const y = getAccY(tick);
              return (
                <g key={tick}>
                  <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E8F0" strokeWidth={1} />
                  <text x={padL - 8} y={y + 4} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                    {Math.round(tick * 100)}%
                  </text>
                </g>
              );
            })}
            <path d={accPath} fill="none" stroke="#059669" strokeWidth={2.2} />
            {history.map((h, i) => (
              <g key={h.epoch} onMouseEnter={() => setHoveredEpoch(i)} className="cursor-pointer">
                <circle cx={getX(i)} cy={getAccY(h.tokenAccuracy)} r={4.5} fill="#059669" />
                <text x={getX(i)} y={height - 8} textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
                  Ep {h.epoch}
                </text>
              </g>
            ))}
          </svg>
          {activePoint && (
            <div className="mt-2 pt-2 border-t border-slate-100 flex items-center justify-between text-xs font-mono tabular-nums text-slate-600">
              <span>Epoch {activePoint.epoch}</span>
              <span>
                Acc {(activePoint.tokenAccuracy * 100).toFixed(2)}% · PPL {activePoint.perplexity.toFixed(2)}
              </span>
            </div>
          )}
        </div>

        {/* Architecture Specification */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">
            Sequence-to-Sequence Specification
          </h3>
          <dl className="divide-y divide-slate-100 text-xs">
            <div className="py-2.5 flex justify-between gap-4">
              <dt className="text-slate-500">Encoder Stack</dt>
              <dd className="font-mono text-right text-slate-900">{architecture.encoder}</dd>
            </div>
            <div className="py-2.5 flex justify-between gap-4">
              <dt className="text-slate-500">Decoder Stack</dt>
              <dd className="font-mono text-right text-slate-900">{architecture.decoder}</dd>
            </div>
            <div className="py-2.5 flex justify-between gap-4">
              <dt className="text-slate-500">Attention Mechanism</dt>
              <dd className="font-mono text-right text-slate-900">
                Scaled Dot-Product ({architecture.nHeads} heads / layer)
              </dd>
            </div>
            <div className="py-2.5 flex justify-between gap-4">
              <dt className="text-slate-500">Hidden / Head Dim</dt>
              <dd className="font-mono tabular-nums text-right text-slate-900">
                d_model = {architecture.dModel} · d_k = {architecture.dHead}
              </dd>
            </div>
            <div className="py-2.5 flex justify-between gap-4">
              <dt className="text-slate-500">Optimizer</dt>
              <dd className="font-mono text-right text-slate-900">
                Adam + BPTT (grad clip 3.0)
              </dd>
            </div>
          </dl>
        </div>
      </div>
    </div>
  );
};
