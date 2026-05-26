"""
Publication-quality charts for the TPR benchmark.

Styled after the visualization aesthetic of Anthropic / OpenAI research blog posts:
  - Sans-serif typography (system default; will use Inter or Helvetica if available)
  - Muted color palette, semantic (red for failure, amber for partial, green for success)
  - Minimal gridlines, white background
  - Direct labels on bars (no separate legend for the main chart)
  - Nasari logo embedded in lower right corner

Outputs:
  results/01_tpr_comparison.png        — headline TPR chart (3 models)
  results/02_tone_recall.png           — high-tone vs low-tone recall, per model
  results/03_per_sentence_heatmap.png  — sentence × model preservation matrix
"""

import json
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.image import imread
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import numpy as np
from pathlib import Path

REPO = Path(__file__).parent.parent
RESULTS = REPO / 'results'
RESULTS.mkdir(parents=True, exist_ok=True)

LOGO_PATH = REPO.parent.parent / 'investment_&_strategy' / 'orb-favicon-512-removebg-preview.png'

# ── Styling ──────────────────────────────────────────────────────────

def setup_style():
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Inter', 'Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size': 11,
        'axes.titlesize': 15,
        'axes.titleweight': 'bold',
        'axes.titlepad': 18,
        'axes.labelsize': 11,
        'axes.labelweight': 'normal',
        'axes.labelpad': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': False,
        'axes.spines.bottom': True,
        'axes.edgecolor': '#cccccc',
        'axes.linewidth': 0.8,
        'axes.grid': True,
        'axes.axisbelow': True,
        'grid.color': '#eeeeee',
        'grid.linewidth': 0.8,
        'grid.linestyle': '-',
        'xtick.major.size': 0,
        'ytick.major.size': 0,
        'xtick.major.pad': 8,
        'ytick.major.pad': 8,
        'xtick.color': '#333333',
        'ytick.color': '#888888',
        'legend.frameon': False,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.bbox': 'tight',
        'savefig.dpi': 220,
    })

# Semantic palette: red → amber → green for the failure → partial → success story
PALETTE = {
    'fail':    '#D8513A',   # warm red, not aggressive
    'partial': '#E2A93B',   # amber
    'success': '#3B8E5F',   # forest green
}

PALETTE_NEUTRAL_PAIR = ('#5B8AC4', '#8E6FB8')  # blue + purple for high/low tone

def add_logo(fig, x=0.06, y=0.06):
    """Replace image logo with bold typeset wordmark."""
    fig.text(
        x, y, 'Nasari Research.',
        fontsize=10, fontweight='bold', color='#111111',
        transform=fig.transFigure,
    )

# ── Load data ────────────────────────────────────────────────────────

with open(RESULTS / 'comparison.json') as f:
    data = json.load(f)

# Reorder for storytelling (worst → best)
DESIRED_ORDER = [
    ('Whisper-large-v3', 'OpenAI · open multilingual', 'fail'),
    ('SeamlessM4T v2 (Meta)', 'Meta · multimodal foundation', 'partial'),
    ('Nasari Yoruba STT (HypaAI)', 'Nasari · Yoruba-specialized', 'success'),  # internal key stays
]

setup_style()

# ════════════════════════════════════════════════════════════════════
# CHART 1: Headline TPR comparison
# ════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(9.5, 5.8))

name_keys = [n for (n, _, _) in DESIRED_ORDER]
# Display labels: strip the "(HypaAI)" qualifier for public-facing charts
LABEL_MAP = {
    'Whisper-large-v3': 'Whisper-large-v3',
    'SeamlessM4T v2 (Meta)': 'SeamlessM4T v2',
    'Nasari Yoruba STT (HypaAI)': 'Nasari Yoruba STT',
}
names = [LABEL_MAP[n] for n in name_keys]
subtitles = [s for (_, s, _) in DESIRED_ORDER]
colors = [PALETTE[k] for (_, _, k) in DESIRED_ORDER]
tprs = [data["models"][k]['tpr_percent'] for k in name_keys]

x = np.arange(len(names))
bars = ax.bar(x, tprs, color=colors, edgecolor='none', width=0.55)

# Number labels above bars
for bar, tpr in zip(bars, tprs):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 2.5,
        f'{tpr:.1f}%',
        ha='center', va='bottom',
        fontsize=13, fontweight='bold',
        color='#222222',
    )

# Two-line x-axis labels: bold model name + lighter subtitle
ax.set_xticks(x)
ax.set_xticklabels([''] * len(names))
for i, (name, sub) in enumerate(zip(names, subtitles)):
    ax.text(i, -5, name, ha='center', va='top', fontsize=11, fontweight='600', color='#222222')
    ax.text(i, -10, sub, ha='center', va='top', fontsize=9, color='#888888', style='italic')

ax.set_ylim(0, 100)
ax.set_ylabel('Tonal Preservation Rate (%)', fontsize=11, color='#555555')
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels(['0', '25', '50', '75', '100'])

# Title hierarchy
fig.text(0.06, 0.94, 'Tonal preservation in real-time Yoruba transcription',
         fontsize=17, fontweight='bold', color='#111111')
fig.text(0.06, 0.895,
         'Three systems tested on 18 sentences from FLEURS Yoruba containing tonal minimal pairs.',
         fontsize=10, color='#666666')

add_logo(fig)
fig.text(0.985, 0.06, 'Nasari · github.com/nasari-lab/tonal_preservation_benchmark',
         ha='right', fontsize=8, color='#aaaaaa', transform=fig.transFigure)

plt.subplots_adjust(top=0.82, bottom=0.20, left=0.10, right=0.96)
plt.savefig(RESULTS / '01_tpr_comparison.png')
print(f'✓ {RESULTS / "01_tpr_comparison.png"}')

# ════════════════════════════════════════════════════════════════════
# CHART 2: High vs Low tone recall by model
# ════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(9.5, 5.8))

high_recalls = [data["models"][k]['high_tone_recall'] for k in name_keys]
low_recalls = [data["models"][k]['low_tone_recall'] for k in name_keys]

width = 0.36
x = np.arange(len(names))
b1 = ax.bar(x - width/2, high_recalls, width, label='High-tone marks (e.g. á é í)',
            color=PALETTE_NEUTRAL_PAIR[0], edgecolor='none')
b2 = ax.bar(x + width/2, low_recalls, width, label='Low-tone marks (e.g. à è ì)',
            color=PALETTE_NEUTRAL_PAIR[1], edgecolor='none')

for bars in [b1, b2]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 2, f'{h:.0f}%',
                ha='center', va='bottom', fontsize=10, color='#222222', fontweight='600')

ax.set_xticks(x)
ax.set_xticklabels([''] * len(names))
for i, (name, sub) in enumerate(zip(names, subtitles)):
    ax.text(i, -5, name, ha='center', va='top', fontsize=11, fontweight='600', color='#222222')
    ax.text(i, -10, sub, ha='center', va='top', fontsize=9, color='#888888', style='italic')

ax.set_ylim(0, 100)
ax.set_ylabel('Tone-mark recall (%)', fontsize=11, color='#555555')
ax.set_yticks([0, 25, 50, 75, 100])
ax.legend(loc='upper left', frameon=False, fontsize=10)

fig.text(0.06, 0.94, 'High-tone vs low-tone recall',
         fontsize=17, fontweight='bold', color='#111111')
fig.text(0.06, 0.895,
         'Fraction of original tone-bearing diacritics that survive transcription, by mark type.',
         fontsize=10, color='#666666')

add_logo(fig)
fig.text(0.985, 0.06, 'Nasari · github.com/nasari-lab/tonal_preservation_benchmark',
         ha='right', fontsize=8, color='#aaaaaa', transform=fig.transFigure)

plt.subplots_adjust(top=0.82, bottom=0.20, left=0.10, right=0.96)
plt.savefig(RESULTS / '02_tone_recall.png')
print(f'✓ {RESULTS / "02_tone_recall.png"}')

# ════════════════════════════════════════════════════════════════════
# CHART 3: Per-sentence preservation heatmap
# ════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(11, 5.8))

# Build matrix: rows = models, columns = sentences
sentence_ids = [s['id'] for s in data['per_sentence_detail']['Whisper-large-v3']]
matrix = np.zeros((len(name_keys), len(sentence_ids)))
for mi, key in enumerate(name_keys):
    for si, sentence_id in enumerate(sentence_ids):
        for entry in data['per_sentence_detail'][key]:
            if entry['id'] == sentence_id:
                matrix[mi, si] = 1.0 if entry['preserved'] else 0.0
                break

# Custom colormap: muted red for fail (0), forest green for pass (1)
from matplotlib.colors import ListedColormap
cmap = ListedColormap([PALETTE['fail'], PALETTE['success']])

im = ax.imshow(matrix, aspect='auto', cmap=cmap, vmin=0, vmax=1)

ax.set_xticks(np.arange(len(sentence_ids)))
ax.set_xticklabels([f'S{i+1}' for i in range(len(sentence_ids))], fontsize=9, color='#666666')
ax.set_yticks(np.arange(len(names)))
ax.set_yticklabels(names, fontsize=11, color='#222222')

# Add markers in each cell for clarity (using glyphs that exist in default fonts)
for mi in range(len(names)):
    for si in range(len(sentence_ids)):
        symbol = '●' if matrix[mi, si] else '○'
        ax.text(si, mi, symbol, ha='center', va='center',
                color='white', fontsize=11, fontweight='bold')

ax.set_xlabel('Test sentence', fontsize=10, color='#555555', labelpad=12)

# Title
fig.text(0.06, 0.93, 'Per-sentence preservation matrix',
         fontsize=17, fontweight='bold', color='#111111')
fig.text(0.06, 0.88,
         '18 Yoruba sentences × 3 models. Green = meaning preserved, red = meaning collapsed.',
         fontsize=10, color='#666666')

# Spines off
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)

add_logo(fig)
fig.text(0.985, 0.04, 'Nasari · github.com/nasari-lab/tonal_preservation_benchmark',
         ha='right', fontsize=8, color='#aaaaaa', transform=fig.transFigure)

plt.subplots_adjust(top=0.78, bottom=0.16, left=0.21, right=0.97)
plt.savefig(RESULTS / '03_per_sentence_heatmap.png')
print(f'✓ {RESULTS / "03_per_sentence_heatmap.png"}')

print('\nAll three charts generated.')
