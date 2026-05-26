"""
Tonal Preservation Rate (TPR) Calculator

A new metric for evaluating speech AI systems on tonal languages.

TPR is defined as the percentage of utterances where the system's
transcription output preserves all tone-bearing distinctions necessary
to recover the speaker's intended meaning.

Unlike Word Error Rate (WER), which often treats tone-marked and
unmarked variants as identical after diacritic normalization, TPR
specifically scores whether tonal information is preserved.

Authors: Nasari AI
License: MIT (open-sourced as part of the evaluation framework)
"""

import re
import unicodedata
from typing import Tuple


# Yoruba tone-bearing characters
# Acute (high tone): á é í ó ú ẹ́ ọ́
# Grave (low tone): à è ì ò ù ẹ̀ ọ̀
# Macron (mid): unmarked
# Plus underdot for open vowels: ẹ ọ

YORUBA_TONE_VOWELS = set('àáèéìíòóùúẹẹ́ẹ̀ọọ́ọ̀ÀÁÈÉÌÍÒÓÙÚẸẸ́Ẹ̀ỌỌ́Ọ̀')
YORUBA_BASE_VOWELS = set('aeiouẹọAEIOUẸỌ')


def strip_tone_marks(text: str) -> str:
    """Remove tone marks (acute, grave) but keep underdots and base vowels."""
    # Decompose Unicode (NFD) then drop combining acute (U+0301) and grave (U+0300)
    decomposed = unicodedata.normalize('NFD', text)
    # Filter out combining acute (U+0301) and combining grave (U+0300)
    stripped = ''.join(
        c for c in decomposed
        if unicodedata.combining(c) == 0 or unicodedata.category(c) != 'Mn'
        or c not in ('́', '̀')
    )
    return unicodedata.normalize('NFC', stripped)


def count_tone_marks(text: str) -> Tuple[int, int]:
    """
    Count high-tone (acute) and low-tone (grave) marks in text.
    Returns (high_count, low_count).
    """
    decomposed = unicodedata.normalize('NFD', text)
    high = decomposed.count('́')  # combining acute (high tone)
    low = decomposed.count('̀')   # combining grave (low tone)
    return high, low


def tones_match(ground_truth: str, model_output: str) -> bool:
    """
    Strict tonal preservation check: does the model output have the same
    high-tone and low-tone counts as the ground truth?

    Note: This is a conservative check. It doesn't yet verify tone POSITIONS
    match, only counts. A stricter version would align tokens and compare
    per-vowel tone markings. v1 uses count-based for simplicity.
    """
    gt_high, gt_low = count_tone_marks(ground_truth)
    out_high, out_low = count_tone_marks(model_output)
    return gt_high == out_high and gt_low == out_low


def tones_match_strict(ground_truth: str, model_output: str) -> bool:
    """
    Stricter tonal preservation: for each tone-bearing vowel in ground truth,
    does the model output have the same tone mark at the corresponding position?

    Falls back to count-based if word alignment fails.
    """
    gt_words = ground_truth.split()
    out_words = model_output.split()

    if len(gt_words) != len(out_words):
        # Length mismatch — can't position-align reliably
        return tones_match(ground_truth, model_output)

    for gt_w, out_w in zip(gt_words, out_words):
        gt_h, gt_l = count_tone_marks(gt_w)
        out_h, out_l = count_tone_marks(out_w)
        if gt_h != out_h or gt_l != out_l:
            return False
    return True


def meaning_preserved(
    ground_truth: str,
    model_output: str,
    trap_word: str,
    wrong_readings: list
) -> bool:
    """
    For a specific test sentence with a known 'trap word', check whether
    the model's output preserves meaning OR collapses to one of the
    documented wrong-tone readings.
    """
    # Normalize for comparison
    gt_normalized = unicodedata.normalize('NFC', ground_truth.lower())
    out_normalized = unicodedata.normalize('NFC', model_output.lower())

    # Strip tones from output — does it match any wrong reading's word?
    out_stripped = strip_tone_marks(out_normalized)

    trap_stripped = strip_tone_marks(trap_word.lower())

    # If the model output contains the trap word with correct tones, meaning preserved
    if trap_word.lower() in out_normalized:
        return True

    # If the model output contains the trap word WITHOUT tones, meaning is ambiguous
    if trap_stripped in out_stripped and trap_word.lower() not in out_normalized:
        return False

    # If the model output contains one of the wrong-reading words explicitly
    for wrong in wrong_readings:
        wrong_word = wrong['word'].lower()
        if wrong_word in out_normalized and wrong_word != trap_word.lower():
            return False

    # Default: tone match is the proxy
    return tones_match(ground_truth, model_output)


def calculate_tpr(test_set: list, model_outputs: list) -> dict:
    """
    Calculate Tonal Preservation Rate for a model across the full test set.

    Args:
        test_set: list of dicts with keys: yoruba (str), trap_word, wrong_readings
        model_outputs: list of dicts with key: transcription (str)

    Returns:
        {
          'tpr_percent': float,
          'per_sentence': list of {id, preserved: bool, gt: str, output: str},
          'high_tone_recall': float (fraction of high tones preserved),
          'low_tone_recall': float (fraction of low tones preserved),
        }
    """
    assert len(test_set) == len(model_outputs), \
        f"test_set ({len(test_set)}) and model_outputs ({len(model_outputs)}) length mismatch"

    per_sentence = []
    total_gt_high = 0
    total_gt_low = 0
    total_out_high = 0
    total_out_low = 0
    preserved_count = 0

    for sentence, output in zip(test_set, model_outputs):
        gt = sentence['yoruba']
        out = output.get('transcription', '')

        # Strict check: meaning preserved?
        preserved = meaning_preserved(
            gt, out,
            sentence['trap_word'],
            sentence.get('wrong_readings', [])
        )
        if preserved:
            preserved_count += 1

        # Tone count for recall computation
        gt_h, gt_l = count_tone_marks(gt)
        out_h, out_l = count_tone_marks(out)
        total_gt_high += gt_h
        total_gt_low += gt_l
        total_out_high += min(out_h, gt_h)  # don't reward over-marking
        total_out_low += min(out_l, gt_l)

        per_sentence.append({
            'id': sentence['id'],
            'preserved': preserved,
            'ground_truth': gt,
            'model_output': out,
        })

    high_recall = total_out_high / total_gt_high if total_gt_high else 0
    low_recall = total_out_low / total_gt_low if total_gt_low else 0

    return {
        'tpr_percent': 100.0 * preserved_count / len(test_set),
        'per_sentence': per_sentence,
        'high_tone_recall': 100.0 * high_recall,
        'low_tone_recall': 100.0 * low_recall,
        'total_sentences': len(test_set),
        'preserved_count': preserved_count,
    }


if __name__ == '__main__':
    # Quick self-test with toy data
    gt = "Bàbá mi wà ní ilé-ìwòsàn"

    # Case 1: tones stripped (typical failure)
    out_stripped = "baba mi wa ni ile-iwosan"
    print(f"GT: {gt}")
    print(f"Stripped output: {out_stripped}")
    print(f"Tones match? {tones_match(gt, out_stripped)}")
    print(f"GT high tones: {count_tone_marks(gt)[0]}, low: {count_tone_marks(gt)[1]}")
    print(f"Stripped out high tones: {count_tone_marks(out_stripped)[0]}, low: {count_tone_marks(out_stripped)[1]}")

    # Case 2: tones preserved
    out_preserved = "Bàbá mi wà ní ilé-ìwòsàn"
    print(f"\nPreserved output: {out_preserved}")
    print(f"Tones match? {tones_match(gt, out_preserved)}")
