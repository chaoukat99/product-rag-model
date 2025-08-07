from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# === Paramètres ===
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
INDEX_FILE = "index/faiss_index.bin"
METADATA_FILE = "index/metadata.json"
TOP_K = 50
GEMINI_MODEL = "gemini-1.5-flash"
GEMINI_API_KEY = "AIzaSyBrEgJHy1mgz8JhrDcNPxY8obHExb8WzpY"

# === Initialisation FastAPI ===
app = FastAPI()

# === Modèle d'entrée (requête JSON) ===
class QuestionRequest(BaseModel):
    query: str

# === Initialisation Gemini ===
genai.configure(api_key=GEMINI_API_KEY)
gemini = genai.GenerativeModel(GEMINI_MODEL)

# === Chargement FAISS et Métadonnées ===
print("🔍 Chargement de l'index FAISS...")
index = faiss.read_index(INDEX_FILE)

print("📖 Chargement des métadonnées...")
with open(METADATA_FILE, "r", encoding="utf-8") as f:
    metadata = json.load(f)

# === Chargement du modèle d'embedding ===
print("🧠 Chargement du modèle d'embedding...")
model = SentenceTransformer(EMBEDDING_MODEL)

# === Endpoint POST ===
@app.post("/ask")
def ask_question(data: QuestionRequest):
    query = data.query

    if not query:
        raise HTTPException(status_code=400, detail="Le champ 'query' est requis.")

    # Générer l'embedding de la question
    query_vector = model.encode([query])
    D, I = index.search(np.array(query_vector), TOP_K)

    # Récupérer les produits pertinents
    retrieved = [metadata[i] for i in I[0]]

    # Construire le contexte pour Gemini
    context = "\n\n".join(
        f"🔹 Marque: {item.get('Marque', '')}\n"
        f"📦 Catégorie: {item.get('Catégorie', '')}\n"
        f"📱 Modèle: {item.get('Modèle', '')}\n"
        f"📝 Description: {item.get('Description', '')}\n"
        f"💰 Prix : {item.get('Prix (DH)', '')} Dh\n"
        f"📦 Quantité : {item.get('Quantité', '')}"
        for item in retrieved
    )

    # Construire le prompt
    final_prompt = f"""Voici des produits similaires extraits de notre base :\n\n{context}\n\nEn te basant uniquement sur les produits ci-dessus, réponds à la question suivante :\n\n{query}"""

    # Génération avec Gemini
    response = gemini.generate_content(final_prompt)

    return {"response": response.text.strip()}
