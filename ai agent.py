
import os
import re
from collections import Counter
import numpy as np
import faiss
import spacy
from groq import Groq
from sentence_transformers import SentenceTransformer

DOSSIER = r"C:\Users\abdou\OneDrive\Bureau\corpus_txt"

PRESIDENTS = {
    "macron":   ["president emmanuel macron", "macron"],
    "De gaulle": ["charles de gaulle", "de gaulle"],
    "sarkozy":  ["nicolas sarkozy", "sarkozy"],
}

nlp = spacy.load("fr_core_news_sm")
print("Modele spaCy charge")

def analyser(texte):
    doc = nlp(texte[:10000])
    tokens = [t.text for t in doc if not t.is_punct]
    lemmas = [t.lemma_.lower() for t in doc if not t.is_stop and not t.is_punct and t.is_alpha]
    entites = [(ent.text, ent.label_) for ent in doc.ents]
    print(f"\nResultats de l'analyse :")
    print(f"   Nombre de tokens : {len(tokens)}")
    print(f"   Nombre de lemmes : {len(lemmas)}")
    print(f"   Entites trouvees : {entites[:10]}")

texte_test = "La France entend organiser la vie africaine. De Gaulle a prononce ce discours a Brazzaville en 1944."
analyser(texte_test)

def detecter_president(nom_fichier):
    nom = nom_fichier.lower().replace("_", " ").replace("-", " ")
    for president, variantes in PRESIDENTS.items():
        for variante in variantes:
            if variante in nom:
                return president
    return "inconnu"

def charger_corpus(dossier):
    corpus = {"macron": [], "sarkozy": [], "De gaulle": [], "inconnu": []}
    fichiers = [f for f in os.listdir(dossier) if f.endswith(".txt")]
    print(f"\n{len(fichiers)} fichiers trouves\n")
    for fichier in sorted(fichiers):
        chemin = os.path.join(dossier, fichier)
        president = detecter_president(fichier)
        with open(chemin, "r", encoding="utf-8", errors="ignore") as f:
            texte = f.read().strip()
        corpus[president].append({
            "fichier": fichier,
            "texte": texte,
            "nb_chars": len(texte)
        })
        print(f"  {'OK' if president != 'inconnu' else 'NON'} {fichier} -> {president}")
    print("\nResume du corpus :")
    for president, docs in corpus.items():
        if docs:
            total = sum(d["nb_chars"] for d in docs)
            print(f"   {president:10} : {len(docs):3} fichiers - {total:,} caracteres")
    return corpus

corpus = charger_corpus(DOSSIER)

if corpus["inconnu"]:
    print(f"\n{len(corpus['inconnu'])} fichiers non attribues :")
    for doc in corpus["inconnu"]:
        print(f"   -> {doc['fichier']}")

def chunker_corpus(corpus, taille=1000, chevauchement=200):
    tous_les_chunks = []
    for president, documents in corpus.items():
        for doc in documents:
            mots = doc["texte"].split()
            total_mots = len(mots)
            debut = 0
            while debut < total_mots:
                fin = min(debut + taille, total_mots)
                chunk_texte = " ".join(mots[debut:fin])
                tous_les_chunks.append({
                    "president": president,
                    "fichier": doc["fichier"],
                    "chunk_id": len(tous_les_chunks),
                    "texte": chunk_texte
                })
                if fin == total_mots:
                    break
                debut += max(1, taille - chevauchement)
        print(f"OK {president} decoupe")
    return tous_les_chunks

chunks = chunker_corpus(corpus)
compteur = Counter(c["president"] for c in chunks)
print(f"\nTotal chunks : {len(chunks)}")
for president, nb in compteur.items():
    print(f"   {president:10} : {nb} chunks")

print("\nChargement du modele d'embeddings...")
modele = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
print("Modele charge")

textes = [c["texte"] for c in chunks]
print("\nGeneration des embeddings...")
vecteurs = modele.encode(textes, show_progress_bar=True)
print(f"{len(vecteurs)} vecteurs generes - dimension : {vecteurs.shape[1]}")

dimension = vecteurs.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(vecteurs, dtype="float32"))
print(f"Index FAISS construit - {index.ntotal} vecteurs indexes")

faiss.write_index(index, "index_corpus.faiss")
print("Index sauvegarde -> index_corpus.faiss")

def rechercher_passages(question, president, top_k=5):
    chunks_president = [
        (i, c) for i, c in enumerate(chunks)
        if c["president"] == president
    ]
    if not chunks_president:
        return []
    vecteur_question = modele.encode([question])
    indices_globaux = [i for i, _ in chunks_president]
    vecteurs_president = np.array(
        [vecteurs[i] for i in indices_globaux], dtype="float32"
    )
    index_local = faiss.IndexFlatL2(vecteurs_president.shape[1])
    index_local.add(vecteurs_president)
    distances, indices_locaux = index_local.search(
        np.array(vecteur_question, dtype="float32"),
        min(top_k, len(chunks_president))
    )
    passages = []
    for idx in indices_locaux[0]:
        passages.append(chunks_president[idx][1])
    return passages


def repondre(question, president):
    print(f"\nRecherche dans le corpus de {president}...")
    passages = rechercher_passages(question, president)
    if not passages:
        print("Aucun passage trouve.")
        return
    contexte = "\n\n---\n\n".join([
        f"[{p['fichier']}]\n{p['texte'][:800]}"
        for p in passages
    ])
    print(f"{len(passages)} passages trouves")
    print("\nGeneration de la reponse...")
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    prompt = f"""Tu es un expert en analyse du discours politique francais sur l'Afrique.
Reponds a la question en te basant UNIQUEMENT sur les extraits fournis.
Cite les fichiers sources quand tu utilises un passage precis.

President analyse : {president.upper()}

Extraits du corpus :
{contexte}

Question : {question}

Reponds de facon academique et structuree en francais."""
    message = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    print("\nReponse de l'agent :")
    print("-" * 60)
    print(message.choices[0].message.content)
    print("-" * 60)


print("\nAgent RAG - Discours presidentiels francais sur l'Afrique")
print("Presidents disponibles : macron | sarkozy | degaulle")
print("Tapez 'quitter' pour arreter\n")

while True:
    president = input("President : ").strip().lower()
    if president == "quitter":
        break
    if president not in ["macron", "sarkozy", "degaulle"]:
        print("Choisis parmi : macron | sarkozy | degaulle")
        continue
    question = input("Question : ").strip()
    if question == "quitter":
        break
    repondre(question, president)