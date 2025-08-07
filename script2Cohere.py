import faiss
import json
import numpy as np
import cohere
from sentence_transformers import SentenceTransformer

# === Paramètres ===
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
INDEX_FILE = "index/faiss_index.bin"
METADATA_FILE = "index/metadata.json"
TOP_K = 50
COHERE_API_KEY = "GHyEqWCVfMqzYsCx8R2ET1RfAEHGScMaBMtUbVjW"  # 🔐 Remplace ici
COHERE_MODEL = "command-r-plus"

# === Initialisation Cohere ===
co = cohere.Client(COHERE_API_KEY)

# === Chargement de FAISS ===
print("🔍 Chargement de l'index FAISS...")
index = faiss.read_index(INDEX_FILE)

print("📖 Chargement des métadonnées...")
with open(METADATA_FILE, "r", encoding="utf-8") as f:
    metadata = json.load(f)

# === Chargement du modèle d'embedding ===
print("🧠 Chargement du modèle d'embedding...")
model = SentenceTransformer(EMBEDDING_MODEL)

# === Saisie utilisateur ===
query = input("\n🔎 Pose ta question : ")

# === Générer l'embedding de la question ===
query_vector = model.encode([query])
D, I = index.search(np.array(query_vector), TOP_K)

# === Récupérer les documents pertinents ===
retrieved = [metadata[i] for i in I[0]]

# === Construire le contexte pour le prompt ===
context = "\n\n".join(
    f"🔹 Marque: {item.get('Marque', '')}\n"
    f"📦 Catégorie: {item.get('Catégorie', '')}\n"
    f"📱 Modèle: {item.get('Modèle', '')}\n"
    f"📝 Description: {item.get('Description', '')}\n"
    f"💰 Prix : {item.get('Prix (DH)', '')} Dh\n"
    f"📦 Quantité : {item.get('Quantité', '')}"
    for item in retrieved
)

# === Construire le prompt final ===
final_prompt = f"""Voici des produits similaires extraits de notre base :\n\n{context}

En te basant uniquement sur les produits ci-dessus, réponds à la question suivante :

{query}
"""

# === Appel au modèle Cohere ===
print("\n📡 Envoi du prompt à Cohere...\n")
response = co.chat(
    message=final_prompt,
    model=COHERE_MODEL,
    temperature=0.5,
)

# === Affichage réponse ===
print("🤖 Réponse de Cohere :\n")
print(response.text.strip())
