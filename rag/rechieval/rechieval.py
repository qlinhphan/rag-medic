import faiss
import numpy as np


def rechieval_data(question_vector, index_file, top_k, mycol, min_score=0.6, max_contexts=10):
    question = np.array([question_vector], dtype=np.float32)
    faiss.normalize_L2(question)

    distances, indices = index_file.search(question, top_k)
    scores = distances[0]
    matched_indices = indices[0]

    knowledge = []
    data_in_db = list(mycol.find())

    for idx, score in zip(matched_indices, scores):
        if idx < 0 or idx >= len(data_in_db):
            continue
        if score < min_score:
            continue

        knowledge.append(
            {
                "text": data_in_db[idx]["text"],
                "score": float(score),
            }
        )

        if len(knowledge) >= max_contexts:
            break

    return {
        "matches": knowledge,
        "best_score": float(scores[0]) if len(scores) > 0 else 0.0,
        "enough_context": len(knowledge) > 0,
    }
