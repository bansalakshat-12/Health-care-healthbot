from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# ✅ Lazy loading model
model = None

def get_model():
    global model
    if model is None:
        model = SentenceTransformer('all-MiniLM-L6-v2')
    return model


# Load data
with open("medical_data.txt", "r", encoding="utf-8") as f:
    text = f.read()

chunks = text.split("\n\n")

# Create embeddings ONCE
temp_model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = temp_model.encode(chunks)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))


# Retrieve
def retrieve(query):
    model = get_model()
    query_embedding = model.encode([query])
    distances, indices = index.search(query_embedding, k=2)
    return [chunks[i] for i in indices[0]]


# Generate response
def generate_response(query):
    context = retrieve(query)

    if not context:
        return "No medical info found."

    main_context = context[0]

    response = "🧠 Medical Explanation:\n\n"
    response += main_context

    return response