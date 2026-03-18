from llama_cpp import Llama
from huggingface_hub import hf_hub_download
from config import MODEL_REPO, MODEL_FILE, N_CTX, N_THREADS, MAX_TOKENS

llm: Llama | None = None


def init_llm():
    global llm

    print(f"Téléchargement du modèle : {MODEL_REPO}/{MODEL_FILE}")
    model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)

    print("Chargement du modèle GGUF Qwen2.5-1.5B (Q4_K_M, ~1 Go RAM)…")
    llm = Llama(
        model_path=model_path,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        verbose=False,
    )
    print("✓ Modèle chargé")


def generate_stream(full_prompt: str):
    """Génère des tokens en streaming. Yielde chaque token (str) ou None à la fin."""
    if llm is None:
        return

    for output in llm(
        full_prompt,
        max_tokens=MAX_TOKENS,
        temperature=0.7,
        top_p=0.9,
        repeat_penalty=1.1,
        stream=True,
        stop=["<|im_end|>", "<|im_start|>"],
    ):
        text = output["choices"][0]["text"]
        if text:
            yield text


def is_loaded() -> bool:
    return llm is not None
