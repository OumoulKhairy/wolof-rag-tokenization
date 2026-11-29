# Wolof RAG & Tokenization

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Tests](https://img.shields.io/badge/tests-pytest-green) ![LLM](https://img.shields.io/badge/LLM-local%20(Ollama)-orange)

Pipeline expérimental pour **interroger des documents de grammaire wolof avec des LLM locaux** et **mesurer honnêtement** ce que chaque brique apporte :

1. **LLM seul** (aucun contexte) ;
2. **RAG** (ChromaDB + embeddings multilingues + génération contrainte au contexte) ;
3. **Agent ReAct** avec outils de recherche, de tokenisation et d'analyse de phrase.

Le wolof est une langue **peu dotée** (*low-resource*) : les LLM généralistes y sont faibles, et les tokenizers découpent ses mots en nombreux sous-mots. Ce projet sert à explorer ces deux problèmes, avec une évaluation qui ne dépend pas uniquement d'un LLM « juge ».

> Projet réalisé dans le cadre d'un TP du M2 GLSI (ESP/UCAD, Dakar). Tout tourne **en local**, sans clé API.

---

## Sommaire

- [Architecture](#architecture)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Méthodologie d'évaluation](#méthodologie-dévaluation)
- [Choix de conception](#choix-de-conception)
- [Limites connues](#limites-connues)
- [Reproduire les résultats](#reproduire-les-résultats)
- [Structure du dépôt](#structure-du-dépôt)
- [Tests](#tests)
- [Pistes d'amélioration](#pistes-damélioration)
- [Sources et crédits](#sources-et-crédits)

---

## Architecture

```
 knowledge_base/ (PDF, TXT)         question
        │                              │
   ingest.py                           ▼
 chunking 500/100            ┌──────────────────┐
        │                    │  evaluate_llms   │── mode llm   : LLM seul
        ▼                    │                  │── mode rag   : rag_query.py
 embeddings multilingues     │                  │── mode agent : agent_rag.py
        │                    └──────────────────┘
        ▼                              │
   ChromaDB  ◄── retrieval MMR ────────┘
 (chroma_db/)                          ▼
                              results/<mode>_<modèle>.json
                                       │
                                 make_tables.py ──► results/tableau.md
```

**Agent ReAct** (`agent_rag.py`) : boucle `Thought → Action → Observation` écrite à la main, avec trois outils :

| Outil | Rôle |
|---|---|
| `SearchWolofKnowledgeBase` | recherche MMR dans la base vectorielle |
| `TokenizeWolofWord` | montre comment le tokenizer du modèle d'embeddings découpe un mot en sous-mots |
| `AnalyzeWolofSentence` | découpage heuristique en mots et repérage des déterminants (`bi`, `yi`, `ñi`…) |

## Installation

Prérequis : Python 3.10+, [Ollama](https://ollama.com) installé et lancé.

```bash
git clone https://github.com/OumoulKhairy/wolof-rag-tokenization.git
cd wolof-rag-tokenization
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt

ollama pull mistral                # au minimum un modèle
cp .env.example .env               # optionnel : changer les modèles
```

Les versions sont **épinglées** (`ragas==0.2.15`, `langchain 0.3.x`) : les versions récentes (langchain 1.x, ragas 0.4.x) ont supprimé ou déplacé les API utilisées (`AgentExecutor`, imports de métriques…).

Machine limitée en disque ou en RAM ? Utilisez un seul modèle léger (`OLLAMA_MODELS=mistral`) ou exécutez le projet sur Google Colab / Kaggle.

### Configuration (variables d'environnement)

| Variable | Défaut | Rôle |
|---|---|---|
| `OLLAMA_MODELS` | `qwen2.5,llama3.1,mistral,gemma2` | modèles comparés en mode `llm` |
| `BEST_MODEL` | `mistral` | modèle utilisé pour RAG et agent |
| `JUDGE_MODEL` | = `BEST_MODEL` | juge local pour RAGAS |
| `OLLAMA_HOST` | `http://localhost:11434` | adresse du serveur Ollama |

## Utilisation

```bash
# 1. Déposer ses sources (PDF/TXT) dans knowledge_base/, puis indexer
python ingest.py

# 2. Poser une question au RAG
python rag_query.py "Comment se forme le pluriel en wolof ?" --model mistral --k 3

# 3. Interroger l'agent (affiche chaque étape Thought/Action/Observation)
python agent_rag.py "Segmente « xale yi » et explique"

# 4. Évaluer (écrit dans results/)
python evaluate_llms.py llm --models mistral qwen2.5
python evaluate_llms.py rag --model mistral
python evaluate_llms.py agent --model mistral
python evaluate_llms.py rag --model mistral --ragas   # + métriques RAGAS

# 5. Générer le tableau récapitulatif
python make_tables.py
```

Les documents sources ne sont **pas versionnés** (droits d'auteur) : voir [`knowledge_base/README.md`](knowledge_base/README.md).

## Méthodologie d'évaluation

Chaque question de `dataset_eval.py` contient une **référence**, des **mots-clés** attendus, une **source** et un indicateur `verified`.

**Métriques indépendantes d'un juge** (toujours calculées, testées unitairement) :

| Métrique | Définition |
|---|---|
| `keyword_recall` | part des mots-clés attendus présents (mots entiers, insensible aux accents) dans la réponse |
| `ref_similarity` | similarité cosinus entre les embeddings de la réponse et de la référence |

**Métriques RAGAS** (option `--ragas`, juge Ollama local) : `faithfulness`, `answer_relevancy`, `context_precision`. Elles sont calculées avec les **contextes réellement récupérés** par le retriever, jamais avec la réponse de référence (une version antérieure du TP passait la référence comme contexte, ce qui gonflait artificiellement les scores). Les lignes sans contexte (mode `llm`) sont exclues du calcul RAGAS.

Chaque exécution enregistre aussi la **latence** et le **nombre d'erreurs** (un modèle absent n'interrompt pas le run). Le nombre de références non vérifiées est inscrit dans chaque résumé.

## Choix de conception

- **Boucle ReAct maison** plutôt que `AgentExecutor` : disparu de langchain 1.x, et la boucle enregistre les contextes réellement consultés (nécessaire pour une évaluation correcte).
- **Retrieval MMR** (`fetch_k = max(10, 2k)`) pour diversifier les passages sur un petit corpus.
- **Chunking 500 / 100** (`RecursiveCharacterTextSplitter`) : compromis simple, paramétrable dans `config.py`.
- **Embeddings** `paraphrase-multilingual-MiniLM-L12-v2` : léger et multilingue, mais **non entraîné sur le wolof** (voir limites).
- **Tout en local** (Ollama) : reproductible sans clé API ni coût.
- **Prompt RAG restrictif** : répondre uniquement avec le contexte, avouer l'ignorance sinon.
- **Pas de document généré automatiquement** : la base ne contient que des sources citées, pour éviter d'indexer du wolof non vérifié.

## Limites connues

À lire avant d'interpréter un résultat :

- **Jeu d'évaluation minuscule** : 5 questions seulement, aucune conclusion statistique possible. Les références sont marquées `verified: False` tant qu'elles n'ont pas été contrôlées dans une grammaire ou par un locuteur.
- **Embeddings non entraînés sur le wolof** : la récupération sur du texte wolof est moins fiable que sur du français ; les questions du jeu sont en français et les documents peuvent mêler les deux langues.
- **Juge LLM** : un juge qui ne comprend pas le wolof peut mal noter. D'où les métriques sans juge, à privilégier pour comparer.
- **`AnalyzeWolofSentence`** est une heuristique (liste de déterminants), pas un analyseur morphologique.
- **Hardware** : les modèles 7–9B demandent plusieurs Go de disque et de RAM.

## Reproduire les résultats

Aucun score n'est publié dans ce dépôt : les chiffres doivent venir d'une exécution réelle sur un corpus cité. Procédure :

1. Placer des sources dans `knowledge_base/` et les lister dans [Sources](#sources-et-crédits).
2. Vérifier les références de `dataset_eval.py` et passer `verified` à `True`.
3. Lancer les trois modes (voir [Utilisation](#utilisation)), puis `python make_tables.py`.
4. Le tableau est écrit dans `results/tableau.md` ; les réponses et contextes détaillés sont dans `results/*.json` pour inspecter les erreurs une par une.

Colonnes du tableau : `mode`, `model`, `n`, `n_errors`, `keyword_recall`, `ref_similarity`, `faithfulness`, `answer_relevancy`, `context_precision`, `latency_s` (« — » = non calculé).

## Structure du dépôt

```
wolof-rag-tokenization/
├── config.py            # chemins, modèles, chunking, prompt système
├── common.py            # appel Ollama, embeddings, ChromaDB, retrieval
├── ingest.py            # indexation de knowledge_base/
├── rag_query.py         # RAG (MMR) avec contextes récupérés
├── agent_rag.py         # agent ReAct + outils
├── dataset_eval.py      # questions / références (à vérifier et étendre)
├── metrics.py           # métriques déterministes
├── evaluate_llms.py     # évaluation llm / rag / agent
├── make_tables.py       # tableau Markdown depuis results/*.json
├── tests/               # tests unitaires
├── knowledge_base/      # vos sources (non versionnées)
├── results/             # sorties d'évaluation (non versionnées)
├── requirements.txt     # versions épinglées
└── .env.example
```

## Tests

```bash
pytest -q
```

Les tests couvrent les métriques, la validation du jeu de données, le parsing ReAct et la boucle de l'agent (LLM et retriever simulés) : ils ne nécessitent ni Ollama ni téléchargement de modèle.

## Pistes d'amélioration

- Étendre le jeu d'évaluation à 30 questions ou plus, avec source et page, relues par un locuteur.
- Comparer plusieurs modèles d'embeddings (dont des modèles africains comme AfroXLMR ou LaBSE) sur la récupération.
- Quantifier la fragmentation des mots wolof par différents tokenizers (nombre de sous-mots par mot).
- Évaluer la récupération seule (hit-rate@k) avec des passages annotés.
- Ajouter un reranker et comparer à MMR.

## Sources et crédits

Les documents indexés ne sont pas redistribués. Après avoir ajouté vos sources dans `knowledge_base/`, listez-les ici (auteur, titre, année) pour que les résultats soient vérifiables.

Outils : [Ollama](https://ollama.com), [ChromaDB](https://www.trychroma.com), [LangChain](https://python.langchain.com), [RAGAS](https://docs.ragas.io), [sentence-transformers](https://www.sbert.net).

Auteure : Oumoul Khairy — M2 GLSI, ESP/UCAD (Dakar).
