from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from fastapi.middleware.cors import CORSMiddleware
import re
import uvicorn

# === Paramètres ===
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
INDEX_FILE = "index/faiss_index.bin"
METADATA_FILE = "index/metadata.json"
TOP_K = 50
GEMINI_MODEL = "gemini-1.5-flash"
GEMINI_API_KEY = "AIzaSyBrEgJHy1mgz8JhrDcNPxY8obHExb8WzpY"


# Convert and cleaning function 
def clean_json_response(text: str):
    # Remove ```json, ``` or ```<anything> and extra newlines
    cleaned = re.sub(r"```[a-zA-Z]*\n?", "", text)  
    cleaned = cleaned.replace("```", "").strip()
    try:
        return json.loads(cleaned)  # Convert to Python object
    except json.JSONDecodeError as e:
        print("Invalid JSON:", e)
        return None



# === Initialisation FastAPI ===



app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # React app URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Modèle d'entrée (requête JSON) ===
class QuestionRequest(BaseModel):
    query: str

class Theme(BaseModel):
    theme:str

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
    final_prompt = f"""
Tu es un assistant intelligent spécialisé dans les équipements et matériels industriels.  

À partir de la liste de produits ci-dessous, propose un ensemble de produits pertinents pour le projet de l'utilisateur.  
L'utilisateur souhaite démarrer un projet  lié à : {query}

Liste des produits disponibles (contexte) :
{context}

Pour chaque produit, fournis les informations suivantes :
- Marque
- Modèle
- Catégorie
- Description détaillée et technique, incluant :
    * Fonctionnalités principales
    * Spécifications importantes
    * Avantages techniques
    * Analyse de son utilité pour le projet scolaire ou le domaine spécifique de l'acheteur
- Prix approximatif

Ensuite, ajoute un **objet supplémentaire "Justification"** dans le tableau JSON pour expliquer pourquoi les produits sélectionnés sont essentiels pour le projet, en détaillant :
* La complémentarité des produits
* Leur impact pédagogique ou industriel
* L'analyse technique et l'adaptation au domaine de l'utilisateur

**Contraintes :**
- Réponds strictement sous la forme d'un tableau JSON valide
- Aucun texte supplémentaire hors du JSON
- Le champ "Description" doit être technique et très détaillé
- Le champ "Justification" doit être analytique et lié au domaine choisi

Réponse json  attendue : 

[
  (
    "Marque": "...",
    "Modèle": "...",
    "Catégorie": "...",
    "Description": "...",
    "Prix": "..."
  ),
  ...
  (
    "Justification": "Paragraphe détaillant pourquoi ces produits sont essentiels pour le projet, leur complémentarité et leur pertinence technique pour le domaine choisi.",
    "budgetTotal":...
  )
]
"""

    # Génération avec Gemini
    response = gemini.generate_content(final_prompt)

    return {"response": response.text.strip()}




if __name__ == "__main__":
    uvicorn.run("Server:app", host="127.0.0.1", port=8000, reload=True)