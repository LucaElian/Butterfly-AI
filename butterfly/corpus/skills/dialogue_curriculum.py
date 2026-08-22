from __future__ import annotations

from ...dialogue_curriculum import dialogue_corpus_rows


def build(seed: int):
    del seed
    return dialogue_corpus_rows(examples_per_skill=24, valid_every=5)
