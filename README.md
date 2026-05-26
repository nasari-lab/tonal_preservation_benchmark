![Nasari Research](hero.png)

# Tonal Preservation Rate

A benchmark for measuring whether speech AI preserves the tonal information that carries meaning in tonal languages. Initial release: Yoruba.

Full write-up: [nasari.co/research/tonal-preservation-rate](https://nasari.co/research/tonal-preservation-rate)


## Results (v0.1)

| System | TPR |
|---|---|
| Whisper-large-v3 | 0.0% |
| SeamlessM4T v2 | 11.1% |
| Nasari Yoruba STT | 77.8% |

Test set: 18 Yoruba sentences with tonal minimal pairs, audio from FLEURS (`yo_ng`).


## Repo

```
data/        FLEURS audio + annotated sentences
outputs/     Per-model transcriptions
scoring/     The TPR metric
results/     Charts and final comparison
notebook.ipynb
```


## License

MIT (code). Audio: FLEURS, CC-BY-SA-4.0.


## Contact

research@nasari.co
