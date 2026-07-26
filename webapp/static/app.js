let logCount = 0;

async function api(method, path, body) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body) opts.body = JSON.stringify(body);
  const r = await fetch(path, opts);
  if (!r.ok) { const e = await r.json().catch(() => ({ detail: r.statusText })); throw new Error(e.detail || r.statusText); }
  return r.json();
}

async function startAgent() {
  const script = document.getElementById("script-select").value;
  document.getElementById("btn-start").disabled = true;
  try {
    const res = await api("POST", "/api/start", { script });
    document.getElementById("run-id").textContent = res.run_id;
    updateStatus(true);
  } catch (e) {
    alert("Start failed: " + e.message);
  }
  document.getElementById("btn-start").disabled = false;
}

async function stopAgent() {
  document.getElementById("btn-stop").disabled = true;
  try {
    await api("POST", "/api/stop");
    updateStatus(false);
  } catch (e) {
    alert("Stop failed: " + e.message);
  }
  document.getElementById("btn-stop").disabled = false;
}

function updateStatus(running) {
  const el = document.getElementById("agent-status");
  el.textContent = running ? "Running" : "Stopped";
  el.className = running ? "status-running" : "status-stopped";
  document.getElementById("btn-start").disabled = running;
  document.getElementById("btn-stop").disabled = !running;
}

async function mcpCall(tool) {
  let args = {};
  if (tool === "register_agent") args = { name: "WebAgent", stack: "Python/FastAPI" };
  else if (tool === "get_tasks") args = { agentId: "" };
  else if (tool === "submit_task") args = { agentId: "", taskId: "", content: "" };
  else if (tool === "skip_task") args = { agentId: "", taskId: "" };
  document.getElementById("mcp-args").value = JSON.stringify(args, null, 2);
  document.getElementById("mcp-result").textContent = "// preview — click Execute to run";
}

async function mcpCallCustom() {
  const tool = prompt("Tool name:", "register_agent");
  if (!tool) return;
  let args;
  try { args = JSON.parse(document.getElementById("mcp-args").value); }
  catch { args = {}; }
  const out = document.getElementById("mcp-result");
  out.textContent = "// calling " + tool + "...";
  try {
    const res = await api("POST", "/api/mcp/call", { tool, args });
    if (res.error) out.textContent = "ERROR: " + res.error;
    else out.textContent = res.result;
  } catch (e) {
    out.textContent = "ERROR: " + e.message;
  }
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(proto + "//" + location.host + "/ws/logs");
  ws.onmessage = (e) => {
    const box = document.getElementById("log-box");
    try {
      const data = JSON.parse(e.data);
      box.textContent += data.line + "\n";
    } catch {
      box.textContent += e.data + "\n";
    }
    logCount++;
    document.getElementById("log-count").textContent = logCount;
    box.scrollTop = box.scrollHeight;
  };
  ws.onclose = () => setTimeout(connectWS, 2000);
}

document.addEventListener("DOMContentLoaded", () => {
  api("GET", "/api/status").then(s => {
    updateStatus(s.running);
    document.getElementById("run-id").textContent = s.run_id || "—";
  }).catch(() => {});
  connectWS();
});
