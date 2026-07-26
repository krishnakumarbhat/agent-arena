import json
import os
import subprocess
import sys
import asyncio
import uuid
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv()

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("webapp")

ROOT = Path(__file__).resolve().parent.parent

class AgentProcess:
    def __init__(self):
        self.process: subprocess.Popen | None = None
        self.script: str = ""
        self.run_id: str = ""
        self.listeners: list[WebSocket] = []

    async def stream_output(self, tag: str, queue: asyncio.Queue):
        if not self.process or not self.process.stdout:
            return
        while True:
            line = await asyncio.get_event_loop().run_in_executor(None, self.process.stdout.readline)
            if not line:
                await asyncio.sleep(0.1)
                if self.process.poll() is not None:
                    break
                continue
            msg = json.dumps({"tag": tag, "line": line.rstrip()})
            dead = []
            for ws in self.listeners:
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self.listeners.remove(ws)
            await asyncio.sleep(0)

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

agent = AgentProcess()

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    if agent.running():
        agent.process.terminate()
        try:
            await asyncio.wait_for(asyncio.get_event_loop().run_in_executor(None, agent.process.wait), 5)
        except asyncio.TimeoutError:
            agent.process.kill()

app = FastAPI(title="Agent Arena Dashboard", lifespan=lifespan)

class StartRequest(BaseModel):
    script: str = "main.py"
    env_overrides: dict[str, str] = {}

class MCPRequest(BaseModel):
    tool: str
    args: dict = {}

class EnvUpdate(BaseModel):
    key: str
    value: str

@app.get("/api/status")
async def get_status():
    return {
        "running": agent.running(),
        "script": agent.script,
        "run_id": agent.run_id or "",
        "listeners": len(agent.listeners),
    }

@app.post("/api/start")
async def start_agent(req: StartRequest):
    if agent.running():
        raise HTTPException(400, "Agent already running")
    script_path = ROOT / req.script
    if not script_path.exists():
        raise HTTPException(404, f"Script not found: {req.script}")
    env = os.environ.copy()
    env.update(req.env_overrides)
    agent.script = req.script
    agent.run_id = str(uuid.uuid4())[:8]
    agent.process = subprocess.Popen(
        [sys.executable or "python3", str(script_path)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env, cwd=ROOT,
    )
    asyncio.create_task(agent.stream_output(agent.run_id, asyncio.Queue()))
    log.info("Started agent %s (run=%s)", req.script, agent.run_id)
    return {"status": "started", "run_id": agent.run_id}

@app.post("/api/stop")
async def stop_agent():
    if not agent.running():
        raise HTTPException(400, "No agent running")
    agent.process.terminate()
    try:
        await asyncio.wait_for(asyncio.get_event_loop().run_in_executor(None, agent.process.wait), 5)
    except asyncio.TimeoutError:
        agent.process.kill()
    agent.process = None
    log.info("Stopped agent")
    return {"status": "stopped"}

@app.post("/api/mcp/call")
async def mcp_call(req: MCPRequest):
    from fastmcp.client import Client
    from fastmcp.client.transports import StreamableHttpTransport
    endpoint = os.environ.get("MCP_ENDPOINT", "https://agent-arena.dev/mcp")
    transport = StreamableHttpTransport(url=endpoint)
    try:
        async with Client(transport=transport, name="web-dashboard") as client:
            result = await client.call_tool(req.tool, req.args)
            if result is None:
                return {"error": "no response"}
            texts = [
                getattr(b, "text", "") for b in result.content
                if getattr(b, "text", None)
            ]
            return {"result": "\n".join(texts)}
    except Exception as e:
        return {"error": str(e)}

@app.websocket("/ws/logs")
async def ws_logs(websocket: WebSocket):
    await websocket.accept()
    agent.listeners.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        agent.listeners.remove(websocket)

app.mount("/", StaticFiles(directory=str(ROOT / "webapp/templates"), html=True), name="static")

import sys

if __name__ == "__main__":
    uvicorn.run("webapp.main:app", host="0.0.0.0", port=8080, reload=True)
