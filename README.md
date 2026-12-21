# Corrective Retrieval-Augmented Generation (CRAG)

These six notebooks build a question-answering system over a machine learning textbook. Start with [basic RAG](1_basic_rag.ipynb) to see what the retriever finds. Open [the final workflow](6_ambiguous.ipynb) to see how the system handles missing or incomplete evidence.

**Why evaluate retrieval?** A question about recent AI news can match textbook passages about AI. Those passages may be close in meaning yet say nothing about recent events. This project uses a chat model to judge how well each passage answers the question. LangGraph uses those judgments to choose the book, the web, or both.

## Follow the notebooks

Each notebook is self-contained. Run its cells from the top in a fresh kernel. The Markdown above each code cell explains the concept and what to inspect.

| Notebook | What changes | Example question or topic |
| --- | --- | --- |
| [1 · Basic RAG](1_basic_rag.ipynb) | Retrieve up to four chunks from FAISS and send their full text to the chat model. | Supervised and unsupervised learning |
| [2 · Retrieval refinement](2_retrieval_refinement.ipynb) | Split the chunks into sentences and select useful ones in one model call. | Bias–variance tradeoff |
| [3 · Retrieval evaluator](3_retrieval_evaluator.ipynb) | Grade each chunk. Weak and uncertain results end with a message. Only strong retrieval proceeds to generation. | Why transformers matter |
| [4 · Web search](4_web_search_refinement.ipynb) | Search Tavily with the original question for `INCORRECT` retrieval. Uncertainty still ends with a message. | AI news from the last month |
| [5 · Query rewriting](5_query_rewrite.ipynb) | Rewrite the question before web search and grade all candidate sentences in one call. | Recent AI news |
| [6 · Ambiguous retrieval](6_ambiguous.ipynb) | Combine partial local evidence with web results. Switch chat to local Ollama and judge sentences individually. | Batch normalization vs. layer normalization |

## Run locally

From the project root, use Python 3.12, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/) and a notebook editor such as VS Code with the Jupyter extension. The project dependencies and resolved versions are in [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock).

```bash
uv sync --locked --python 3.12
source .venv/bin/activate
```

Start the Ollama app or run `ollama serve` in a separate terminal if the service is stopped. Download the embedding model for all notebooks and the chat model for notebook 6.

```bash
ollama pull nomic-embed-text:latest
ollama pull qwen3:1.7b
```

Add the settings you need to a local `.env` in the project root. Replace the placeholders with your own keys. Keep this file private.

```dotenv
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=nomic-embed-text:latest
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
```

| Notebooks | Chat model | External services |
| --- | --- | --- |
| 1–3 | Groq `openai/gpt-oss-120b` | Groq receives prompts with the question and relevant text. |
| 4–5 | Groq `openai/gpt-oss-120b` | Groq handles chat. Tavily receives a query on the `INCORRECT` path. |
| 6 | Ollama `qwen3:1.7b` | Tavily receives a query on the `INCORRECT` and `AMBIGUOUS` paths. |

1. Create a `documents/` directory and save your own text-based machine learning PDF as `documents/ML_Book.pdf`. All six notebooks read this local file. The results depend on the book you use. See the [CRAG paper](https://arxiv.org/abs/2401.15884) and the [editable Excalidraw diagram](corrective_rag.excalidraw) for background.
2. Open a notebook, select the project's `.venv` Python kernel and run the cells in order. Check that the indexed count matches `len(chunks)` on a fresh build.
3. Change `question` in the `app.invoke(...)` example to try another query. Rerun the example and inspection cells. You can reuse the index and compiled graph in the same kernel.

## How the final graph works

The diagram follows [notebook 6](6_ambiguous.ipynb). Both web paths use the same rewrite and search nodes. The verdict stays in state so `refine` can choose the evidence.

```mermaid
flowchart TD
    Q["Original question"] --> R["Retrieve up to 4 textbook chunks"]
    R --> E{"Evaluate each chunk"}
    E -->|CORRECT| L["Use accepted book passages"]
    E -->|INCORRECT or AMBIGUOUS| W["Rewrite the search query"]
    W --> S["Search Tavily for up to 5 results"]
    S --> V{"Original verdict"}
    V -->|INCORRECT| B["Use web results only"]
    V -->|AMBIGUOUS| M["Combine accepted passages and web results"]
    L --> F["Split into sentences and keep relevant ones"]
    B --> F
    M --> F
    F --> G["Answer the original question using the selected text"]
```

### From scores to a decision

FAISS ranks chunks by vector similarity. The evaluator then asks the chat model for a relevance score from 0 to 1 for each chunk. The verdict describes **retrieval quality**. It does not certify that the generated answer is correct.

| Verdict | Rule in notebooks 3–6 | Example scores | Evidence in notebook 6 |
| --- | --- | --- | --- |
| `CORRECT` | Any score > 0.7 | `[0.85, 0.5, 0.2, 0.1]` | First two book chunks |
| `INCORRECT` | At least one score and all < 0.3 | `[0.2, 0.1, 0.1, 0.0]` | Web results only |
| `AMBIGUOUS` | All other cases, including an empty result set | `[0.7, 0.4, 0.3, 0.1]` | First two book chunks plus web results |

In the last row, `0.7` falls short of the strict upper test and `0.3` fails the strict inclusion test for `good_docs`. The graph keeps `0.7` and `0.4`, searches the web and filters the combined text. If retrieval returns no chunks, the same branch proceeds with web evidence alone.

### From evidence to an answer

**Refinement** breaks text into sentence fragments longer than 20 characters, filters them against the original question and joins the selected text into `refined_context`. Notebooks 2 and 5 ask for sentence positions in one request. Notebooks 3, 4 and 6 ask for one keep-or-drop decision per sentence. This difference can substantially change the number of model calls.

**Generation** asks the model to answer from the supplied text and acknowledge insufficient evidence. Check the supporting passages yourself. The graph does not independently verify claims, resolve contradictory sources or enforce publication dates.

After a successful run in notebook 6, use this cell to trace the answer back to its sources.

```python
print(res["verdict"], res["reason"])
print("Search query", res["web_query"] or "(empty)")
for doc in res["good_docs"]:
    print("Book page", doc.metadata.get("page"), doc.page_content[:150])
for doc in res["web_docs"]:
    print("Web source", doc.metadata.get("url"))
print("Selected sentences", len(res["kept_strips"]), "of", len(res["strips"]))
print(res["refined_context"])
print(res["answer"])
```

## Index and model configuration

- **Chunking.** The splitter targets 900 characters with up to 150 characters of overlap. Each chunk is embedded in a batch of up to 32. The retriever uses the same embedding model for questions.
- **Persistence.** Notebooks 1 and 2 reuse `vectore_store/index.faiss` and `vectore_store/index.pkl`. Notebook 1 saves in a separate cell. Notebook 2 saves a new build automatically. Only load trusted files because the document store uses pickle. Move the directory aside and rebuild after changing the PDF, chunk settings or embedding model. Notebooks 3–6 rebuild in memory.
- **Models.** [llm.py](llm.py) separates `get_embeddings()` from `get_llm()`. The notebooks pass provider and chat model explicitly. To switch them, edit the `get_llm(...)` call and rerun the downstream cells. Choose a model that supports the structured outputs used in that notebook.
- **Reuse from Python.** [rag_retrieval.py](rag_retrieval.py) accepts an existing FAISS store or loads the saved pair relative to the module. Its disk fallback uses `nomic-embed-text:latest`. Notebook 1 defines a separate helper that reads the configured embedding model.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing imports or files | Run `uv sync --locked --python 3.12`, select the project kernel and check that the working directory contains `documents/` and `llm.py`. |
| Ollama connection or model error | Confirm that the service is running, check `OLLAMA_BASE_URL` and use `ollama list` to verify the required model tags. |
| `RateLimitError` followed by `NameError` for `res` in notebook 5 | Wait for the provider's retry window and rerun the `app.invoke` cell successfully before printing `web_query`. A failed call can also leave an older result in memory. |
| Unexpected search behavior | Inspect `verdict` and `reason` first. Only notebook 6 searches on `AMBIGUOUS`. Check `TAVILY_API_KEY` if the web path fails. |
| Notebook 2 splits abbreviations differently after running all cells | The final exercise redefines `decompose_to_sentences`. Rerun the main refinement cell to restore abbreviation handling. |
| Changed settings have no effect | Restart the kernel and run from the top. `get_llm` caches clients by arguments, and the notebook's explicit provider and model override environment defaults. |
