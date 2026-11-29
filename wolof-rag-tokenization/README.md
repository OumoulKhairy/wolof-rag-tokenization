# Wolof RAG & Tokenization

Pipeline expérimental pour interroger des documents sur la grammaire wolof avec des LLM **locaux** (Ollama) :
LLM seul → RAG (ChromaDB + embeddings multilingues) → agent ReAct avec outils de tokenisation.
Projet réalisé dans le cadre d'un TP (M2 GLSI, ESP/UCAD).

> **Statut : code complet et testé (tests unitaires), résultats expérimentaux à produire.**
> Aucun chiffre n'est publié ici tant que le pipeline n'a pas été exécuté sur un vrai corpus.

## Limites connues (à lire avant d'interpréter un résultat)

- Le jeu d'évaluation (`dataset_eval.py`) ne contient que **5 questions**, dont les références ne sont **pas vérifiées** (`verified: False`) : les scores sont indicatifs, pas statistiques.
- Le modèle d'embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) n'est pas entraîné sur le wolof : la récupération sur du texte wolof est moins fiable que sur du français.
- Un LLM juge (RAGAS) qui ne comprend pas le wolof peut mal noter : d'où les métriques indépendantes du juge (`keyword_recall`, `ref_similarity`).
- Les documents sources (PDF) ne sont pas versionnés (droits d'auteur) : voir `knowledge_base/README.md`.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
# Ollama : https://ollama.com puis, par exemple :
ollama pull mistral
```

Les versions sont épinglées (`ragas==0.2.15`, `langchain 0.3.x`) : les versions récentes (langchain 1.x, ragas 0.4) ont des API incompatibles.
Machine limitée en disque/RAM : utilisez 1–2 modèles légers (`OLLAMA_MODELS=mistral`) ou Colab/Kaggle.

## Utilisation

```bash
# 1. Ajouter vos PDF/TXT dans knowledge_base/ puis indexer
python ingest.py

# 2. Poser une question (RAG)
python rag_query.py "Comment se forme le pluriel en wolof ?"

# 3. Agent avec outils
python agent_rag.py "Segmente « xale yi » et explique"

# 4. Évaluer (résultats écrits dans results/)
python evaluate_llms.py llm --models mistral
python evaluate_llms.py rag --model mistral
python evaluate_llms.py agent --model mistral
python evaluate_llms.py rag --ragas      # métriques RAGAS, juge Ollama local

# 5. Générer le tableau à partir des vrais résultats
python make_tables.py
```

## Structure

| Fichier | Rôle |
|---|---|
| `config.py` | chemins, modèles, paramètres de chunking |
| `common.py` | appel Ollama, embeddings, ChromaDB |
| `ingest.py` | indexation de `knowledge_base/` |
| `rag_query.py` | RAG (MMR) avec contextes réellement récupérés |
| `agent_rag.py` | agent ReAct (boucle maison) : recherche, tokenisation, analyse |
| `dataset_eval.py` | questions/références (à vérifier et à étendre) |
| `metrics.py` | métriques déterministes (testées) |
| `evaluate_llms.py` | évaluation LLM seul / RAG / agent |
| `make_tables.py` | tableau Markdown depuis `results/*.json` |
| `tests/` | tests unitaires (`pytest`, sans Ollama ni embeddings) |

## Évaluation : ce qui est mesuré

Les contextes passés à RAGAS sont ceux **réellement récupérés** par le retriever (et non la réponse de référence, erreur d'une version précédente qui gonflait les scores).

## Résultats

_À compléter avec la sortie de `make_tables.py` après exécution._

## Sources

_Lister ici les grammaires / documents utilisés dans `knowledge_base/` (auteur, titre, année)._

## Tests

```bash
pytest -q
```
