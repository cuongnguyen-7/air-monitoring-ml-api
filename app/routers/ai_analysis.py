# app/routers/ai_analysis.py
from __future__ import annotations

import asyncio
import os

from fastapi import APIRouter, Query, Request
from openai import OpenAI

from app.llm.air_quality_analysis_tool import (
    analyze_air_quality_history_cached,
    clear_air_quality_analysis_cache,
    get_cached_air_quality_analysis,
)

router = APIRouter(prefix="/ai", tags=["AI Analytics"])


@router.get("/air-quality-analysis")
async def get_air_quality_analysis(
    request: Request,
    refresh: bool = Query(False, description="true = call OpenAI again"),
):
    root = request.app.state.root

    if not refresh:
        cached = get_cached_air_quality_analysis()

        if cached.get("status") != "empty":
            return cached

    client = getattr(request.app.state, "openai_client", None)

    if client is None:
        client = OpenAI()
        request.app.state.openai_client = client

    model = getattr(
        request.app.state,
        "openai_model",
        os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )

    return await asyncio.to_thread(
        analyze_air_quality_history_cached,
        client,
        model,
        root,
        refresh,
    )


@router.post("/air-quality-analysis/refresh")
async def refresh_air_quality_analysis(request: Request):
    root = request.app.state.root

    client = getattr(request.app.state, "openai_client", None)

    if client is None:
        client = OpenAI()
        request.app.state.openai_client = client

    model = getattr(
        request.app.state,
        "openai_model",
        os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )

    return await asyncio.to_thread(
        analyze_air_quality_history_cached,
        client,
        model,
        root,
        True,
    )


@router.delete("/air-quality-analysis/cache")
async def delete_air_quality_analysis_cache():
    return clear_air_quality_analysis_cache()