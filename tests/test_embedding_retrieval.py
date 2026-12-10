import pytest
from butterfly.learning.embedding_retrieval import (
    normalized_vector, cosine, calibrate_threshold, choose_ids, embed,
)


def test_threshold_separates_calibration_negatives():
    assert calibrate_threshold([0.8, 0.9, 0.4], [0.2, 0.6]) == pytest.approx(0.7)


def test_threshold_abstains_when_insufficient_separation():
    assert calibrate_threshold([0.5, 0.6, 0.9], [0.7]) is None


def test_select_abstains_on_irrelevance_and_disabled_examples():
    vectors = {"a": (1.0, 0.0), "b": (0.0, 1.0)}
    calibration = {"a": {"threshold": 0.7}, "b": {"threshold": None}}
    assert choose_ids((0.0, 1.0), vectors, calibration) == []
    assert choose_ids((1.0, 0.0), vectors, calibration) == ["a"]


@pytest.mark.parametrize("bad", [[], [0, 0], [float("nan")], [True], ["1"]])
def test_invalid_vectors_rejected(bad):
    with pytest.raises(ValueError):
        normalized_vector(bad)


def test_embed_batch_has_no_truncation():
    class Candidate:
        model = "encoder:latest"
        def _request(self, endpoint, body):
            assert endpoint == "/api/embed"
            assert body["truncate"] is False
            assert body["input"] == ["uno", "dos"]
            return {"model": self.model, "embeddings": [[3, 4], [0, 1]]}
    vectors = embed(Candidate(), ["uno", "dos"])
    assert cosine(vectors[0], vectors[1]) == pytest.approx(0.8)
