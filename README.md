# Tonal Preservation Rate (TPR) Benchmark

An evaluation framework for measuring whether speech AI systems preserve the tonal information that carries lexical meaning in tonal languages.

Initial release: Yoruba.

## Why this exists

Word Error Rate, the dominant metric in ASR evaluation, normalizes away diacritics. In tonal languages this collapses semantically distinct words into the same string. `bàbá` (father), `babá` (priest), and `bábá` (event) all score as `baba`. The model can fail at the layer that matters most for meaning and the benchmark won't flag it.

TPR measures the gap WER hides.

## Definition

Tonal Preservation Rate is the percentage of utterances where the system's transcription preserves all tone-bearing distinctions necessary to recover the speaker's intended meaning.

Reported alongside:
- High-tone recall: fraction of acute-marked vowels preserved
- Low-tone recall: fraction of grave-marked vowels preserved

## Current results (v0.1)

| System | TPR | High-tone recall | Low-tone recall |
|---|---|---|---|
| Whisper-large-v3 | 0.0% | 0.0% | 0.0% |
| SeamlessM4T v2 | 11.1% | 6.6% | 4.7% |
| Nasari Yoruba STT | 77.8% | 87.9% | 84.7% |

Test set: 18 Yoruba sentences containing tonal minimal pairs, audio sourced from FLEURS (`google/fleurs`, config `yo_ng`).

For context: Microsoft Azure Speech-to-Text does not include Yoruba in its supported language catalog.

## Reproducing

```
git clone https://github.com/nasari-lab/tonal_preservation_benchmark
cd tonal-preservation-benchmark
pip install -r requirements.txt
python scripts/run.py
```

Requires Python 3.10+. The HypaAI Yoruba model is gated on HuggingFace; you need a token with access.

## Repository layout

```
data/
  fleurs_selected.json   Test set with trap-word annotations
  audio/                 18 source WAVs
scoring/
  tpr_calculator.py      The metric
outputs/                 Per-model transcriptions
results/                 Tables and charts
notebook.ipynb           End-to-end pipeline
scripts/
  build_charts.py        Visualization
```

## Roadmap

v0.2 (Q3 2026): scale to 100+ sentences, add Mandarin, Vietnamese, Twi.

v0.3 (Q4 2026): bidirectional (TTS direction) scoring, accent variance subset, code-switching subset.

v1.0: peer-reviewed publication with full benchmark and reference implementations.

## License

MIT.

## Citation

```
@misc{nasari2026tpr,
  author = {Abdulai, Mohammed},
  title  = {Tonal Preservation Rate: A Benchmark for Speech AI in Tonal Languages},
  year   = {2026},
  url    = {https://github.com/nasari-lab/tonal_preservation_benchmark},
}
```

## Contact

research@nasari.co
