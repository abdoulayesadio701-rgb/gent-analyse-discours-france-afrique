 Agent RAG — Discours présidentiels français sur l'Afrique

Agent d'analyse automatique des discours de De Gaulle, Sarkozy et Macron sur l'Afrique, basé sur une architecture RAG (Retrieval-Augmented Generation).
Description

Ce projet combine NLP et IA générative pour analyser un corpus de 162 discours présidentiels français sur l'Afrique (1944–2026). L'agent recherche les passages pertinents et génère des réponses académiques structurées.

 Technologies utilisées

- **spaCy** — analyse linguistique (tokenisation, lemmatisation, NER)
- **sentence-transformers** — embeddings multilingues
- **FAISS** — indexation et recherche sémantique vectorielle
- **Groq / LLaMA 3.3 70B** — génération de réponses
- **Python 3.13**

Corpus

| Président | Fichiers | Période |
|-----------|----------|---------|
| Emmanuel Macron | 50 | 2017–2026 |
| Nicolas Sarkozy | 93 | 2007–2012 |
| Charles de Gaulle | 19 | 1944–1968 |

Installation

```bash
pip install spacy sentence-transformers faiss-cpu groq
python -m spacy download fr_core_news_sm
```

## Configuration

Créez un fichier `.env` avec votre clé API :
