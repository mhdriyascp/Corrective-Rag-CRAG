"""Create the chat and embedding clients used by the CRAG notebooks.

The notebooks load .env before calling these helpers. Embeddings put questions
and passages in the same vector space. Chat models judge relevance, rewrite
search queries and generate answers.
"""

import os
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

# The first entry is the provider's default. Explicit model IDs need not appear
# in this catalogue, so a notebook can select a different model directly.
MODELS = {
    "groq": (
        "openai/gpt-oss-120b",
        "allam-2-7b",
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-safeguard-20b",
        "qwen/qwen3.8-27b",
    ),
    "gemini": (
        "gemini-3.8-flash",
        "gemini-3.8-pro",
        "gemini-3.6-flash",
    ),
    "openrouter": (
        "openrouter/free",
        "google/gemini-2.5-flash",
        "google/gemma-4-26b-a4b-it:free",
        "google/gemma-4-31b-it:free",
        "liquid/lfm-3-1.7b:free",
        "meta/muse-ember-1.1:free",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "nvidia/nemotron-3.5-lightning:free",
        "nvidia/nemotron-3.5-super-vl:free",
        "particle-ai/particle-1:free",
        "recursive/flint-v1.1:free",
        "scaledown/toolcall:free",
        "~recursive/flint-latest:free",
    ),
    "ollama": ("qwen3:1.7b",),
}


# Keep the embedding model consistent when building and querying a FAISS index.
# Switching the chat model alone does not require re-embedding the book.
EMBEDDING_MODELS = {
    "ollama": ("nomic-embed-text:latest",),
}


def get_embeddings(model: str | None = None) -> Embeddings:
    """Use an explicit model, OLLAMA_EMBED_MODEL or the local embedding default.

    The returned client embeds both document batches and individual queries.
    Creating the client does not build the index or download the model.
    """
    from langchain_ollama import OllamaEmbeddings

    if model is None:
        model = os.getenv("OLLAMA_EMBED_MODEL", EMBEDDING_MODELS["ollama"][0])
    model = model.strip()
    if not model:
        raise ValueError("Set a nonempty Ollama embedding model ID.")
    return OllamaEmbeddings(
        model=model, base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )


# Cache clients by call arguments. Environment changes are invisible on a
# cache hit, so call get_llm.cache_clear() or restart the notebook kernel.
@lru_cache(maxsize=8)
def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | str | None = 0.0,
) -> BaseChatModel:
    """Resolve the provider and model, then return a LangChain chat client.

    Explicit arguments win. Otherwise LLM_PROVIDER selects the backend and
    LLM_MODEL takes priority over a provider-specific setting such as GROQ_MODEL.
    """
    # A low temperature favors consistent grading. Treat blank input like the
    # default and convert numeric strings before handing them to the provider.
    if temperature is None or (isinstance(temperature, str) and not temperature.strip()):
        temperature = 0.0
    else:
        temperature = float(temperature)

    # Normalize the provider name before looking up its catalogue and settings.
    provider = (
        (provider if provider is not None else os.getenv("LLM_PROVIDER", "ollama"))
        .strip()
        .lower()
    )
    if provider not in MODELS:
        raise ValueError(
            f"Unknown provider {provider!r}. Choose from {', '.join(MODELS)}."
        )

    # Preserve the model ID's case because it is sent directly to the backend.
    if model is None:
        model = (
            os.getenv("LLM_MODEL")
            or os.getenv(f"{provider.upper()}_MODEL")
            or MODELS[provider][0]
        )
    model = model.strip()
    if not model:
        raise ValueError("Set a nonempty chat model ID.")

    # Import only the chosen integration. Ollama serves both types of model,
    # so guard against accidentally sending chat prompts to the embedder.
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        if model.split(":")[0] == "nomic-embed-text" or model == os.getenv(
            "OLLAMA_EMBED_MODEL"
        ):
            raise ValueError(
                f"{model!r} is an embedding model. Set an Ollama chat model."
            )
        return ChatOllama(
            model=model,
            temperature=temperature,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    # The Groq and Gemini integrations read their credentials from the
    # environment and expose the same chat interface to the graph.
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temperature)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=temperature)

    # OpenRouter accepts the OpenAI chat interface at its own URL with its
    # own API key. Provider validation above leaves only this case.
    from langchain_openai import ChatOpenAI

    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY to use OpenRouter.")
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        base_url="https://openrouter.ai/api/v1",
        api_key=key,
    )
