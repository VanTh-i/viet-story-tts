"""FastAPI server and WebSocket hub for Viet Story TTS."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.audio_player import (
    PlaybackConfig,
    StoryAudioPlayer,
    encode_wav_bytes,
    export_chunks_to_wav,
)
from app.config import DEFAULT_HOST, DEFAULT_PORT, EXPORTS_DIR, ensure_data_dirs
from app.engines import EngineRegistry
from app.history_store import HistoryStore
from app.text_processor import split_into_chunks

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChunkRequest(BaseModel):
    text: str
    expand_numbers: bool = True
    max_chunk_chars: int = Field(default=220, ge=60, le=500)


class SynthesizeRequest(BaseModel):
    text: str
    engine: str = "edge"
    voice: str = ""
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch: int = Field(default=0, ge=-50, le=50)
    expand_numbers: bool = False


class PlayRequest(BaseModel):
    text: str
    engine: str = "edge"
    voice: str = ""
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch: int = Field(default=0, ge=-50, le=50)
    pause_between_sentences: float = Field(default=0.25, ge=0.0, le=2.0)
    expand_numbers: bool = True
    max_chunk_chars: int = Field(default=220, ge=60, le=500)
    start_index: int = Field(default=0, ge=0)
    story_id: str | None = None


class ExportRequest(BaseModel):
    title: str = "truyen-audio"
    text: str
    engine: str = "edge"
    voice: str = ""
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch: int = Field(default=0, ge=-50, le=50)
    pause_between_sentences: float = Field(default=0.25, ge=0.0, le=2.0)
    expand_numbers: bool = True
    max_chunk_chars: int = Field(default=220, ge=60, le=500)


class SaveStoryRequest(BaseModel):
    story_id: str | None = None
    title: str = ""
    content: str
    last_chunk_index: int = 0
    total_chunks: int = 0
    engine: str = "edge"
    voice: str = ""


class WebSocketHub:
    """Broadcasts playback snapshots from background threads to connected browsers."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def _broadcast_async(self, payload: str) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def broadcast_threadsafe(self, snapshot: dict[str, Any]) -> None:
        if self._loop and self._loop.is_running() and self._clients:
            payload = json.dumps(snapshot, ensure_ascii=False)
            asyncio.run_coroutine_threadsafe(self._broadcast_async(payload), self._loop)


def create_app(
    registry: EngineRegistry | None = None,
    history: HistoryStore | None = None,
) -> FastAPI:
    ensure_data_dirs()
    engines = registry or EngineRegistry()
    store = history or HistoryStore()
    hub = WebSocketHub()
    player = StoryAudioPlayer(
        get_engine=engines.get,
        on_state_change=hub.broadcast_threadsafe,
        on_progress=lambda sid, idx, total: store.update_progress(sid, idx, total),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        hub.bind_loop(asyncio.get_running_loop())
        yield
        player.stop()

    app = FastAPI(title="Việt Story TTS", lifespan=lifespan)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        engine_statuses = [asdict(e.status()) for e in engines.all()]
        voices = {e.engine_id: [asdict(v) for v in e.list_voices()] for e in engines.all()}
        return {
            "engines": engine_statuses,
            "voices": voices,
            "settings": store.get_settings(),
            "playback": player.snapshot(),
        }

    @app.post("/api/settings")
    async def save_settings(payload: dict[str, Any]) -> dict[str, Any]:
        return store.save_settings(payload)

    @app.post("/api/chunks")
    async def preview_chunks(req: ChunkRequest) -> dict[str, Any]:
        chunks = split_into_chunks(
            req.text,
            max_chars=req.max_chunk_chars,
            expand_numbers=req.expand_numbers,
        )
        return {"chunks": [asdict(c) for c in chunks]}

    @app.post("/api/synthesize")
    async def synthesize_once(req: SynthesizeRequest) -> Response:
        try:
            engine = engines.get(req.engine)
            text = req.text
            if req.expand_numbers:
                from app.text_processor import normalize_vietnamese_text

                text = normalize_vietnamese_text(text, expand_numbers=True)
            res = await asyncio.to_thread(
                engine.synthesize,
                text,
                req.voice,
                req.speed,
                req.pitch,
            )
            wav_bytes = encode_wav_bytes(res.samples, res.sample_rate)
            return Response(content=wav_bytes, media_type="audio/wav")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/play")
    async def start_playback(req: PlayRequest) -> dict[str, Any]:
        chunks = split_into_chunks(
            req.text,
            max_chars=req.max_chunk_chars,
            expand_numbers=req.expand_numbers,
        )
        if not chunks:
            raise HTTPException(status_code=400, detail="Không có nội dung để đọc.")
        try:
            engines.get(req.engine)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        cfg = PlaybackConfig(
            engine_id=req.engine,
            voice=req.voice,
            speed=req.speed,
            pitch=req.pitch,
            pause_between_sentences=req.pause_between_sentences,
            story_id=req.story_id,
        )
        return player.start(chunks=chunks, config=cfg, start_index=req.start_index)

    @app.post("/api/player/pause")
    async def pause_playback() -> dict[str, Any]:
        return player.pause()

    @app.post("/api/player/resume")
    async def resume_playback() -> dict[str, Any]:
        return player.resume()

    @app.post("/api/player/stop")
    async def stop_playback() -> dict[str, Any]:
        return player.stop()

    @app.post("/api/player/jump/{index}")
    async def jump_playback(index: int) -> dict[str, Any]:
        return player.jump_to(index)

    @app.post("/api/warmup/{engine_id}")
    async def warmup_engine(engine_id: str) -> dict[str, str]:
        try:
            engine = engines.get(engine_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        try:
            if engine_id == "piper":
                await asyncio.to_thread(engine.ensure_default_model)  # type: ignore[attr-defined]
                return {"message": "Đã tải xong model Piper tiếng Việt offline."}
            if engine_id == "vieneu":
                await asyncio.to_thread(engine.ensure_loaded)  # type: ignore[attr-defined]
                return {"message": "Đã khởi tạo xong VieNeu-TTS v3 Turbo."}
            return {"message": "Engine này không cần tải trước."}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/voices/clone")
    async def clone_voice(
        name: str = Form(...),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        try:
            vieneu = engines.get("vieneu")
            audio_bytes = await file.read()
            if not audio_bytes:
                raise HTTPException(status_code=400, detail="File audio trống.")
            info = await asyncio.to_thread(
                vieneu.add_cloned_voice,  # type: ignore[attr-defined]
                name,
                audio_bytes,
                file.filename or "ref.wav",
            )
            return asdict(info)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/export")
    async def export_audiobook(req: ExportRequest) -> FileResponse:
        chunks = split_into_chunks(
            req.text,
            max_chars=req.max_chunk_chars,
            expand_numbers=req.expand_numbers,
        )
        if not chunks:
            raise HTTPException(status_code=400, detail="Không có nội dung để xuất.")
        try:
            engine = engines.get(req.engine)
            safe_title = re.sub(r"[^\w\-. ]+", "_", req.title.strip()) or "truyen-audio"
            out_path = EXPORTS_DIR / f"{safe_title}.wav"
            await asyncio.to_thread(
                export_chunks_to_wav,
                chunks,
                engine,
                out_path,
                req.voice,
                req.speed,
                req.pitch,
                req.pause_between_sentences,
            )
            return FileResponse(
                path=str(out_path),
                media_type="audio/wav",
                filename=f"{safe_title}.wav",
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/history")
    async def list_history() -> list[dict[str, Any]]:
        return store.list_stories()

    @app.post("/api/history")
    async def save_history(req: SaveStoryRequest) -> dict[str, Any]:
        return store.save_story(
            title=req.title,
            content=req.content,
            story_id=req.story_id,
            last_chunk_index=req.last_chunk_index,
            total_chunks=req.total_chunks,
            engine=req.engine,
            voice=req.voice,
        )

    @app.delete("/api/history/{story_id}")
    async def delete_history(story_id: str) -> dict[str, bool]:
        return {"deleted": store.delete_story(story_id)}

    @app.websocket("/ws/player")
    async def ws_player(ws: WebSocket) -> None:
        await hub.connect(ws)
        try:
            await ws.send_text(json.dumps(player.snapshot(), ensure_ascii=False))
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            hub.disconnect(ws)
        except Exception:
            hub.disconnect(ws)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host=DEFAULT_HOST, port=DEFAULT_PORT, reload=False)
