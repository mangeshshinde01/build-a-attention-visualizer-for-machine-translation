import React, { useEffect, useState } from 'react';
import { ArrowUpRight, Search } from 'lucide-react';
import type { CorpusSample, CorpusSamplesResponse } from '../types';

interface CorpusExplorerProps {
  categories: Record<string, number>;
  onInspectSentence: (en: string) => void;
}

export const CorpusExplorer: React.FC<CorpusExplorerProps> = ({
  categories,
  onInspectSentence,
}) => {
  const [selectedCategory, setSelectedCategory] = useState<string>('all');
  const [query, setQuery] = useState<string>('');
  const [samples, setSamples] = useState<CorpusSample[]>([]);
  const [totalMatches, setTotalMatches] = useState<number>(0);
  const [totalCorpusSize, setTotalCorpusSize] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const params = new URLSearchParams({
          category: selectedCategory,
          q: query.trim(),
          limit: '15',
        });
        const res = await fetch(`/api/corpus/samples?${params.toString()}`, {
          signal: controller.signal,
        });
        if (!res.ok) return;
        const data = (await res.json()) as CorpusSamplesResponse;
        setSamples(data.samples);
        setTotalMatches(data.totalMatches);
        setTotalCorpusSize(data.totalCorpusSize);
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          console.error('Failed to load corpus samples:', err);
        }
      } finally {
        setLoading(false);
      }
    }, 150);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [selectedCategory, query]);

  const categoryEntries = Object.entries(categories).sort((a, b) => b[1] - a[1]);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Parallel Training Corpus Explorer
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Browse the {totalCorpusSize.toLocaleString()} English–French sentence pairs used to train the model · Showing {samples.length} of {totalMatches.toLocaleString()} matching pairs
          </p>
        </div>

        <div className="relative w-full sm:w-64">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter English or French..."
            aria-label="Filter parallel corpus sentences"
            className="w-full pl-9 pr-3 py-1.5 text-sm border border-slate-200 rounded-md bg-slate-50 text-slate-900 placeholder:text-slate-400 focus:outline-none focus:bg-white focus:border-blue-600"
          />
        </div>
      </div>

      {/* Category Filter Tabs */}
      <div className="mt-4 flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          onClick={() => setSelectedCategory('all')}
          className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
            selectedCategory === 'all'
              ? 'bg-slate-900 text-white'
              : 'bg-slate-100 text-slate-600 hover:text-slate-900'
          }`}
        >
          All ({totalCorpusSize.toLocaleString()})
        </button>
        {categoryEntries.map(([cat, count]) => (
          <button
            key={cat}
            type="button"
            onClick={() => setSelectedCategory(cat)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              selectedCategory === cat
                ? 'bg-slate-900 text-white'
                : 'bg-slate-100 text-slate-600 hover:text-slate-900'
            }`}
          >
            {cat.replace('_', ' ')} ({count.toLocaleString()})
          </button>
        ))}
      </div>

      {/* Sample Table */}
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
              <th className="py-2.5 pr-4 w-16">ID</th>
              <th className="py-2.5 pr-4">English Source</th>
              <th className="py-2.5 pr-4">French Reference</th>
              <th className="py-2.5 pr-4 w-28">Pattern</th>
              <th className="py-2.5 text-right w-32">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 text-sm">
            {loading && samples.length === 0 ? (
              <tr>
                <td colSpan={5} className="py-8 text-center text-slate-400">
                  Loading parallel corpus pairs...
                </td>
              </tr>
            ) : samples.length === 0 ? (
              <tr>
                <td colSpan={5} className="py-8 text-center text-slate-400">
                  No sentence pairs matched your filter.
                </td>
              </tr>
            ) : (
              samples.map((pair) => (
                <tr key={pair.id} className="hover:bg-slate-50/70 transition-colors">
                  <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-slate-400">
                    #{pair.id}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-xs text-slate-800">
                    {pair.en}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-xs text-slate-700">
                    {pair.fr}
                  </td>
                  <td className="py-2.5 pr-4 text-xs text-slate-500">
                    {pair.category.replace('_', ' ')}
                  </td>
                  <td className="py-2.5 text-right">
                    <button
                      type="button"
                      onClick={() => onInspectSentence(pair.en)}
                      className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 hover:text-blue-800 whitespace-nowrap"
                    >
                      Inspect
                      <ArrowUpRight className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};
