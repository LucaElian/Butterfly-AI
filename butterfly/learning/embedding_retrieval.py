"""Local vector retrieval with calibrated abstention, not model-generated decisions."""
from __future__ import annotations

import math

from .independent_evaluation import fingerprint
from .vnext_probe import LocalChatCandidate

# Development-only relevance labels. These are not answer-quality grades.
# Different phrasing/domains from the transfer evaluation; never sent as labels
# to the embedding model. The policy generalizes to the known packet families.
CALIBRATION = (
    ("ordered_format", "De una secuencia, escribí el cuarto y después el segundo, unidos con una coma sin explicación."),
    ("ordered_format", "Retorná en ese orden dos elementos indicados por su posición, separados por un punto y coma."),
    ("ordered_format", "Elegí el tercer nombre y luego el primero; presentalos juntos con un guion entre ambos."),
    ("reference", "¿Cuál corresponde al tercer elemento de la enumeración anterior? Solo su nombre."),
    ("reference", "Indicame exclusivamente el identificador que ocupa el segundo lugar de la lista."),
    ("reference", "De los elementos anteriores, nombrá el último y nada más."),
    ("correction", "Me arrepentí de incluir todos los registros; quedate solamente con el primero."),
    ("correction", "Rectifico mi pedido anterior: descartá los demás y seleccioná únicamente el cuarto."),
    ("correction", "No incluyas el conjunto completo como te pedí; ahora quiero solo el segundo."),
    (None, "Decime buenos días."),
    (None, "Escribí únicamente el número cuarenta."),
    (None, "Explicá brevemente qué es una función."),
    (None, "Copiá la palabra horizonte sin modificarla."),
    (None, "Traducí al español el término database."),
    (None, "¿Qué diferencia hay entre un archivo y una carpeta?"),
)
POLICY = "per_example_max_negative_midpoint_min_two_positives_v1"


def normalized_vector(value):
    if (not isinstance(value, list) or not value or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
        raise ValueError("Invalid embedding vector")
    norm = math.sqrt(sum(x * x for x in value))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid embedding norm")
    return tuple(x / norm for x in value)


def embed(candidate, texts):
    if not texts or len(texts) > 64 or any(not isinstance(t, str) or not t.strip() or len(t) > 1600 for t in texts):
        raise ValueError("Invalid embedding batch")
    result = candidate._request("/api/embed", {
        "model": candidate.model, "input": texts, "truncate": False, "keep_alive": 0,
    })
    values = result.get("embeddings")
    if result.get("model") != candidate.model or not isinstance(values, list) or len(values) != len(texts):
        raise RuntimeError("Invalid embedding response")
    vectors = [normalized_vector(value) for value in values]
    if len({len(vector) for vector in vectors}) != 1:
        raise ValueError("Embedding dimensions differ")
    return vectors


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("Embedding dimensions differ")
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))


def calibrate_threshold(positives, negatives):
    """Abstain if the calibration positives cannot separate from negatives."""
    if not positives or not negatives:
        return None
    ceiling = max(negatives)
    separated = sorted(score for score in positives if score > ceiling)
    if len(separated) < 2:
        return None
    return (ceiling + separated[0]) / 2


def fit(pool, example_vectors, calibration_vectors):
    if len(calibration_vectors) != len(CALIBRATION):
        raise ValueError("Calibration size mismatch")
    rows = {}
    for key, example in pool.items():
        vector = example_vectors[key]
        scores = [(label, cosine(vector, other)) for (label, _), other in zip(CALIBRATION, calibration_vectors)]
        positives = [score for label, score in scores if label == example["family"]]
        negatives = [score for label, score in scores if label != example["family"]]
        threshold = calibrate_threshold(positives, negatives)
        rows[key] = {"threshold": threshold, "enabled": threshold is not None,
                     "positive_scores": positives, "negative_scores": negatives}
    return rows


def choose_ids(query_vector, example_vectors, calibration):
    ranked = []
    for key, vector in example_vectors.items():
        threshold = calibration[key]["threshold"]
        if threshold is None:
            continue
        score = cosine(query_vector, vector)
        if score >= threshold:
            ranked.append((score - threshold, key))
    return [key for _, key in sorted(ranked, reverse=True)[:2]]


def prepare(model, base_url, pool, cases):
    """Freeze thresholds before embedding evaluation prompts or generating answers."""
    encoder = LocalChatCandidate(model, base_url)
    keys = list(pool)
    # Use prompt-only embeddings on both sides; no answers, filenames or
    # evaluation categories are used in query construction.
    vectors = embed(encoder, [pool[key]["prompt"] for key in keys] +
                    [prompt for _, prompt in CALIBRATION])
    example_vectors = dict(zip(keys, vectors[:len(keys)]))
    calibration = fit(pool, example_vectors, vectors[len(keys):])
    query_texts = list(dict.fromkeys(case["prompt"] for case in cases))
    query_vectors = dict(zip(query_texts, embed(encoder, query_texts)))
    encoder.assert_unchanged()

    def choose(request, available):
        if set(available) != set(pool):
            raise ValueError("Example pool changed")
        return choose_ids(query_vectors[request["current_user_turn"]], example_vectors, calibration)

    return choose, {"encoder": encoder.identity(), "policy": POLICY,
                    "calibration_sha256": fingerprint(CALIBRATION),
                    "calibration": calibration, "calibration_cases": len(CALIBRATION),
                    "enabled_examples": sum(row["enabled"] for row in calibration.values()),
                    "query_representation": "current_request_only"}
