from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from threading import Thread
from queue import Queue
import asyncio
import json

from schemas import ThemeRequest
from llm_service import init_llm, generate_stream, is_loaded
from rag_service import init_rag, retrieve_context, build_search_query
from prompt_service import build_full_prompt

app = FastAPI(title="Asrar LLM — Interprétation Géomantique (RAG)")


@app.on_event("startup")
async def startup():
    init_llm()
    init_rag()


@app.get("/health")
async def health():
    from rag_service import collection
    return {
        "status": "ok",
        "model_loaded": is_loaded(),
        "rag_indexed": collection is not None and collection.count() > 0 if collection else False,
        "rag_documents": collection.count() if collection else 0,
    }


@app.post("/interpret")
async def interpret(data: ThemeRequest):
    print(f"[INTERPRET] Requête reçue — question: {data.question[:80] if data.question else 'aucune'}")

    if not is_loaded():
        print("[INTERPRET] ERREUR: modèle non chargé")
        return StreamingResponse(
            iter(['data: {"error": "Modèle non chargé"}\n\n']),
            media_type="text/event-stream",
        )

    # RAG
    search_query = build_search_query(data)
    rag_context = retrieve_context(search_query)

    # Prompt
    full_prompt = build_full_prompt(data, rag_context)
    print(f"[INTERPRET] Prompt construit — {len(full_prompt)} caractères, RAG: {'oui' if rag_context else 'non'}")

    async def event_stream():
        queue: Queue = Queue()

        yield 'data: {"text": ""}\n\n'

        def generate():
            try:
                print("[INTERPRET] Début de la génération…")
                token_count = 0
                for text in generate_stream(full_prompt):
                    token_count += 1
                    queue.put(text)
                print(f"[INTERPRET] Génération terminée — {token_count} tokens")
            except Exception as e:
                print(f"[INTERPRET] ERREUR génération: {e}")
                queue.put(None)
            finally:
                queue.put(None)

        thread = Thread(target=generate)
        thread.start()

        heartbeat_interval = 0
        while True:
            while queue.empty():
                await asyncio.sleep(0.1)
                heartbeat_interval += 1
                if heartbeat_interval >= 50:
                    yield ": keepalive\n\n"
                    heartbeat_interval = 0
            text = queue.get()
            if text is None:
                break
            heartbeat_interval = 0
            yield f"data: {json.dumps({'text': text}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
