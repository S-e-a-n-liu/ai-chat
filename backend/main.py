import os
import uuid
from typing import Dict, List, Generator

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel
from openai import OpenAI

# Load .env in this folder
load_dotenv(dotenv_path=".env")

app = FastAPI()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not set. Put it in backend/.env")

client = OpenAI(api_key=api_key)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


MEMORY: Dict[str, List[Dict[str, str]]] = {}
MAX_TURNS = 12  # last 12 turns (24 messages)


def ensure_session(request: Request) -> str:
    sid = request.cookies.get("session_id")
    if not sid:
        sid = str(uuid.uuid4())
    if sid not in MEMORY:
        MEMORY[sid] = []
    return sid


def trim_history(history: List[Dict[str, str]]) -> None:
    max_messages = MAX_TURNS * 2
    if len(history) > max_messages:
        del history[:-max_messages]


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return FileResponse("../frontend/index.html")


@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    sid = ensure_session(request)
    history = MEMORY[sid]

    # store user message
    history.append({"role": "user", "content": req.message})
    trim_history(history)

    def token_stream() -> Generator[bytes, None, None]:
        bot_parts: List[str] = []
        try:
            stream = client.responses.create(
                model="gpt-4o-mini",
                input=history,
                stream=True,
            )

            # stream tokens to frontend
            for event in stream:
                if event.type == "response.output_text.delta":
                    bot_parts.append(event.delta)
                    yield event.delta.encode("utf-8")

            # save assistant reply to memory
            bot_text = "".join(bot_parts).strip()
            history.append({"role": "assistant", "content": bot_text})
            trim_history(history)

            # if nothing was produced, show a useful hint
            if not bot_text:
                yield b"\n[No text returned. Check your uvicorn terminal logs for an error or model/quota issue.]\n"

        except Exception as e:
            # show error in the UI (instead of blank)
            msg = f"\n[Backend error] {type(e).__name__}: {e}\n"
            yield msg.encode("utf-8")

    resp = StreamingResponse(token_stream(), media_type="text/plain; charset=utf-8")
    resp.set_cookie("session_id", sid, httponly=True, samesite="lax")
    return resp


@app.post("/memory/reset")
def reset_memory(request: Request):
    sid = ensure_session(request)
    MEMORY[sid] = []
    return JSONResponse({"ok": True, "session_id": sid})


@app.get("/memory")
def view_memory(request: Request):
    sid = ensure_session(request)
    return JSONResponse({"session_id": sid, "messages": MEMORY.get(sid, [])})
