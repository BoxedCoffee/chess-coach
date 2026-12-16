from contextlib import asynccontextmanager
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import coach_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    coach_engine.shutdown_engines()


app = FastAPI(title="Local Chess Coach API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    fen_before: str
    move_uci: str
    depth: int = coach_engine.COACH_DEPTH


class BotMoveRequest(BaseModel):
    fen: str
    elo: int = 700


class VisionRequest(BaseModel):
    fen: str
    include_hint: bool = False


class AskRequest(BaseModel):
    fen: str
    question: str
    last_report: dict[str, Any] | None = None


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/analyze-move")
def analyze_move(req: AnalyzeRequest):
    try:
        report = coach_engine.analyze_user_move(req.fen_before, req.move_uci, depth=req.depth)
        llm_res = coach_engine.explain_for_beginner(report)
        return {
            "report": report,
            "explanation": llm_res["explanation"],
            "thinking_trace": llm_res["thinking_trace"],
            "verification": llm_res["verification"],
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/bot-move")
def bot_move(req: BotMoveRequest):
    try:
        return coach_engine.get_bot_move(req.fen, elo=req.elo)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/vision")
def vision(req: VisionRequest):
    try:
        return coach_engine.get_position_vision(req.fen, include_hint=req.include_hint)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/ask")
def ask(req: AskRequest):
    try:
        return coach_engine.answer_followup(req.fen, req.question, req.last_report)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
