// Laptop page: polls the server and shows each clip's sentence, the screen context that was read from this machine, and the candidates.
// Everything from the server (including text read off the screen) goes in with textContent, never innerHTML.
"use strict";

const $ = (id) => document.getElementById(id);
const TOKEN_KEY = "mc-token";
let version = -1, tpl = $("clip"), nodes = new Map();

async function poll() {
  try {
    const res = await fetch(`api/state?v=${version}`, { headers: { "X-Access-Token": localStorage.getItem(TOKEN_KEY) || "" } });
    if (res.status === 401) {
      const t = prompt("Access token (printed by the server in the terminal)");
      if (t) localStorage.setItem(TOKEN_KEY, t);
      throw new Error("token");
    }
    const s = await res.json();
    $("conn").textContent = "connected"; $("conn").className = "conn";
    if (s.items) { version = s.v; render(s.items); }
  } catch {
    $("conn").textContent = "server not reachable"; $("conn").className = "conn bad";
  }
  setTimeout(poll, 800);
}

const STATUS = { uploading: "Receiving video…", reading: "Reading lips…", writing: "Writing the sentence…" };

function render(items) {
  for (const it of items) {
    let n = nodes.get(it.id);
    if (!n) {
      n = tpl.content.firstElementChild.cloneNode(true);
      n.querySelector(".copy").addEventListener("click", async (e) => {
        try { await navigator.clipboard.writeText(n.querySelector(".sentence").textContent); e.target.textContent = "Copied"; } catch { /* clipboard may be blocked */ }
        setTimeout(() => (e.target.textContent = "Copy"), 1200);
      });
      nodes.set(it.id, n);
      $("log").prepend(n);
    }
    fill(n, it);
  }
}

function fill(n, it) {
  const state = n.querySelector(".state"), done = it.status === "done";
  n.querySelector(".sentence").textContent = it.sentence || "";
  n.querySelector(".copy").hidden = !it.sentence;
  let msg = STATUS[it.status] || "", cls = "state";
  if (it.status === "error") { msg = it.error || "Failed."; cls += " error"; }
  else if (done && !it.words.length) { msg = "No speech detected."; cls += " warn"; }
  else if (done && it.llm_error) { msg = `${it.llm_error}${it.llm ? ` (used ${it.llm})` : ""}`; cls += " warn"; }
  else if (done) msg = it.llm || "phonemes only";
  state.textContent = msg; state.className = cls;

  const c = it.context, ctx = n.querySelector(".ctx"), dl = ctx.querySelector("dl");
  ctx.hidden = !c;
  dl.replaceChildren();
  if (c) {
    const rows = c.error || c.skipped ? [["status", c.error || c.skipped]] :
      [["before", c.before || "—"], ["after", c.after || "—"], ["words", (c.words || []).join(", ") || "—"], ["took", `${c.grab_ms} ms grab + ${c.ms} ms read (${c.screen})`]];
    for (const [k, v] of rows) {
      const dt = document.createElement("dt"), dd = document.createElement("dd");
      dt.textContent = k; dd.textContent = v; dl.append(dt, dd);
    }
  }
  const cands = n.querySelector(".cands"), ol = cands.querySelector("ol");
  cands.hidden = !(it.candidates && it.candidates.length);
  ol.replaceChildren();
  for (const k of it.candidates || []) {
    const li = document.createElement("li"), loss = document.createElement("span");
    li.textContent = k.text; loss.className = "loss"; loss.textContent = k.loss === undefined ? "not scored" : `loss ${k.loss}`;
    li.append(loss); ol.append(li);
  }
  n.querySelector(".phonemes").textContent = it.phonemes || "";
  n.querySelector(".meta").textContent = done ? `${it.seconds} s · face in ${Math.round(it.face * 100)}% of frames · roi ${it.ms.roi} ms · model ${it.ms.model} ms · llm ${it.ms.llm} ms · rescore ${it.ms.rescore} ms` : "";
}

poll();
