from sentence_transformers import SentenceTransformer

_model = None

def get_bgem3_model():
    global _model

    if _model is None:
        print("Loading BGE-M3 Model...")
        _model = SentenceTransformer(
            "BAAI/bge-m3"
        )

    return _model


def encode_query(text):
    model = get_bgem3_model()

    embedding = model.encode(
        text,
        normalize_embeddings=True
    )

    return embedding