import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ensureCorpusFile, type SentencePair } from './server/corpus.ts';
import {
  loadSerializedModel,
  SPECIAL_TOKENS,
  translateSentence,
} from './server/model.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const MODEL_PATH = path.resolve(__dirname, 'data/nmt_model.json');
const CORPUS_PATH = path.resolve(__dirname, 'data/corpus.json');

if (!fs.existsSync(MODEL_PATH)) {
  throw new Error(
    `Trained model weights not found at ${MODEL_PATH}. Run "npm run train" first.`
  );
}

const model = loadSerializedModel(MODEL_PATH);
const corpus: SentencePair[] = ensureCorpusFile(CORPUS_PATH);

const CATEGORY_COUNTS = corpus.reduce<Record<string, number>>((acc, item) => {
  acc[item.category] = (acc[item.category] ?? 0) + 1;
  return acc;
}, {});

const CURATED_BENCHMARKS = [
  {
    label: 'Adjective Reordering',
    en: 'my friend reads an interesting book .',
    note: 'Demonstrates cross-alignment between English pre-nominal and French post-nominal adjectives.',
  },
  {
    label: 'Negation Circumfix',
    en: 'the girl does not want the cold coffee .',
    note: 'Reveals split attention from French "ne ... pas" back to English "does not".',
  },
  {
    label: 'Yes/No Question',
    en: 'do you like the blue house ?',
    note: 'Maps auxiliary "do" to French interrogative marker "est-ce que" plus noun-adjective swap.',
  },
  {
    label: 'Compound Past',
    en: 'they have visited the old museum .',
    note: 'Tracks auxiliary "ont" and past participle "visité" across encoder states.',
  },
  {
    label: 'Modal + Infinitive',
    en: 'the student can study a new language .',
    note: 'Inspects modal projection ("peut") and pre-nominal adjective ("nouvelle") alignment.',
  },
  {
    label: 'Prepositional Context',
    en: 'the small cat finds the black key in the quiet garden .',
    note: 'Longer 12-token sequence testing multi-clause attention stability.',
  },
];

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '32kb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      corpusSize: corpus.length,
      totalParameters: model.metrics.totalParameters,
      nLayers: model.config.nLayers,
      nHeads: model.config.nHeads,
    });
  });

  app.get('/api/model/info', (_req, res) => {
    const specialSet = new Set<string>(Object.values(SPECIAL_TOKENS));
    const sourceVocabulary = model.srcVocab.idToToken.filter((t) => !specialSet.has(t));
    res.json({
      architecture: {
        type: 'Recurrent Seq2Seq with Multi-Head Attention',
        encoder: '2-Layer Bidirectional GRU + Residual Stacked GRU',
        decoder: '2-Layer Input-Feeding GRU',
        attention: 'Scaled Multiplicative Multi-Head Attention (per decoder layer)',
        dModel: model.config.dModel,
        nLayers: model.config.nLayers,
        nHeads: model.config.nHeads,
        dHead: model.config.dHead,
        maxLen: model.config.maxLen,
      },
      metrics: model.metrics,
      categories: CATEGORY_COUNTS,
      benchmarks: CURATED_BENCHMARKS,
      sourceVocabulary,
    });
  });

  app.get('/api/corpus/samples', (req, res) => {
    const rawCategory = typeof req.query.category === 'string' ? req.query.category.trim() : 'all';
    const rawQuery = typeof req.query.q === 'string' ? req.query.q.trim().toLowerCase() : '';
    const rawLimit = typeof req.query.limit === 'string' ? Number.parseInt(req.query.limit, 10) : 12;
    const limit = Number.isFinite(rawLimit) ? Math.min(Math.max(rawLimit, 1), 50) : 12;

    let filtered = corpus;
    if (rawCategory && rawCategory !== 'all') {
      filtered = filtered.filter((p) => p.category === rawCategory);
    }
    if (rawQuery) {
      filtered = filtered.filter(
        (p) => p.en.includes(rawQuery) || p.fr.includes(rawQuery)
      );
    }

    // Evenly stride across filtered set so samples represent the full corpus
    const totalMatches = filtered.length;
    const samples: SentencePair[] = [];
    if (totalMatches > 0) {
      const step = Math.max(1, Math.floor(totalMatches / limit));
      for (let i = 0; i < totalMatches && samples.length < limit; i += step) {
        samples.push(filtered[i]);
      }
    }

    res.json({
      totalCorpusSize: corpus.length,
      totalMatches,
      samples,
    });
  });

  app.post('/api/translate', (req, res) => {
    const body = req.body as { text?: unknown } | undefined;
    if (!body || typeof body.text !== 'string') {
      res.status(400).json({ error: 'Request body must include a string "text" field.' });
      return;
    }

    const trimmed = body.text.trim();
    if (trimmed.length === 0) {
      res.status(400).json({ error: 'Input sentence cannot be empty.' });
      return;
    }
    if (trimmed.length > 280) {
      res.status(400).json({ error: 'Input sentence exceeds the 280-character limit.' });
      return;
    }

    const start = performance.now();
    const result = translateSentence(
      trimmed,
      model.weights,
      model.config,
      model.srcVocab,
      model.tgtVocab
    );
    const inferenceMs = Number((performance.now() - start).toFixed(2));

    res.json({
      ...result,
      inferenceMs,
    });
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(
      `LexiScope NMT server listening on http://0.0.0.0:${port} (${model.metrics.corpusSize} pairs, ${model.metrics.totalParameters} params)`
    );
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
