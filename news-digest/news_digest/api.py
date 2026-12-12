"""Minimal publishing API. No auth (out of scope), so run it on localhost only.

Run: uvicorn news_digest.api:app
"""
from __future__ import annotations

import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from news_digest.day3 import GenerationError, generate
from news_digest.llm import LLMConfigError
from news_digest.store import EditionStore


def create_app(store: EditionStore | None = None, generator=generate) -> FastAPI:
    """A factory so tests can pass a temporary database and a fake generator."""
    app = FastAPI(title="News Digest")
    store = store or EditionStore()
    lock = threading.Lock()  # one run at a time: runs cost tokens and take minutes

    @app.post("/editions/generate")
    def generate_edition():  # plain "def": FastAPI runs it in a worker thread
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "a generation is already running")
        try:
            return generator(store=store)
        except (GenerationError, LLMConfigError) as exc:
            raise HTTPException(502, str(exc))
        finally:
            lock.release()

    @app.get("/editions/latest")
    def latest(format: str = "json"):
        row = store.latest()
        if not row:
            raise HTTPException(404, "no edition yet; POST /editions/generate first")
        _, edition, markdown = row
        if format == "md":
            return PlainTextResponse(markdown, media_type="text/markdown; charset=utf-8")
        return edition

    return app


app = create_app()
