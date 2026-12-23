let currentMode = "hybrid";
let currentRunId = null;

const $ = (id) => document.getElementById(id);

function setBanner(text, show = true) {
  const el = $("status-banner");
  el.textContent = text;
  el.classList.toggle("hidden", !show);
}

function severityBadge(sev, criticStatus) {
  const colors = {
    CRITICAL: "bg-rose-500/20 text-rose-300 border-rose-500/40",
    WATCH: "bg-amber-500/20 text-amber-300 border-amber-500/40",
    INFO: "bg-cyan-500/15 text-cyan-300 border-cyan-500/30",
  };
  const cls = colors[sev] || colors.INFO;
  const criticTag = criticStatus && criticStatus !== "SKIPPED"
    ? `<span class="ml-1.5 px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">${criticStatus}</span>`
    : "";
  return `<span class="px-2 py-0.5 rounded text-[11px] font-semibold border ${cls}">${sev}</span>${criticTag}`;
}

function renderRunResult(result) {
  const m = result.metrics;
  currentRunId = m.run_id;

  $("patrol-summary").textContent = result.summary || "No summary generated.";
  $("run-meta-id").textContent = `Run: ${m.run_id}`;
  $("run-meta-mode").textContent = `Mode: ${m.pipeline_mode} (${m.provider_used})`;

  const chips = Object.entries(result.entity_counts || {});
  const visits = result.entity_visits || {};
  $("entity-chips").innerHTML = chips.length
    ? chips.map(([name, cnt]) => {
        const v = visits[name];
        const statusTag = v ? ` · ${v.status} (${(v.events || []).join("→")})` : "";
        return `<span class="px-2 py-0.5 rounded-full bg-slate-800 border border-slate-700 text-xs text-slate-200">${name} <strong class="text-cyan-300">${cnt}x</strong><span class="text-slate-400 text-[10px]">${statusTag}</span></span>`;
      }).join("")
    : `<span class="text-xs text-slate-500">No entities tracked</span>`;

  const gatedPct = m.total_frames ? Math.round((m.frames_gated_out / m.total_frames) * 100) : 0;
  $("kpi-frames").textContent = `${m.frames_analyzed} / ${m.total_frames}`;
  $("kpi-gated").textContent = `${m.frames_gated_out} (${gatedPct}%)`;
  $("kpi-calls").textContent = `${m.vlm_calls} / ${m.critic_calls}`;
  $("kpi-alerts").textContent = `${m.alerts_confirmed}`;
  $("kpi-suppressed").textContent = `${m.alerts_suppressed_by_critic}`;
  $("kpi-tokens").textContent = `${m.total_tokens} / ${m.total_run_ms}ms`;

  // Alerts
  const alertsEl = $("alerts-list");
  if (!result.alerts || !result.alerts.length) {
    alertsEl.innerHTML = `<div class="text-xs text-slate-500">No alerts raised in this patrol.</div>`;
  } else {
    alertsEl.innerHTML = result.alerts.map((a) => `
      <div class="p-3 rounded-lg bg-slate-950 border ${a.critic_status === "SUPPRESSED" ? "border-slate-800 opacity-70" : "border-slate-700"} space-y-1.5">
        <div class="flex items-center justify-between gap-2">
          <div class="flex items-center gap-1.5">${severityBadge(a.severity, a.critic_status)}
            <span class="px-1.5 py-0.5 rounded text-[10px] ${a.alert_source === "TELEMETRY_SAFETY" ? "bg-rose-950 text-rose-300 border border-rose-700/50" : "bg-slate-900 text-slate-400 border border-slate-800"}">${a.alert_source === "TELEMETRY_SAFETY" ? "SAFETY BYPASS" : "VISUAL"}</span>
          </div>
          <span class="text-[11px] mono text-slate-400">${a.clock_time} · ${a.zone} · ${a.alert_latency_ms || 0}ms</span>
        </div>
        <div class="text-slate-100 font-medium text-xs">${a.message}</div>
        <div class="text-[11px] text-cyan-300">Recommendation: ${a.recommendation}</div>
        ${a.critic_rationale ? `<div class="text-[11px] text-slate-400">Critic: ${a.critic_rationale}</div>` : ""}
        ${a.annotated_image_b64 ? `
          <div class="pt-1">
            <img src="data:image/jpeg;base64,${a.annotated_image_b64}" alt="Alerted frame ${a.frame_index}"
                 data-caption="Alert F${a.frame_index} · ${a.clock_time} · ${a.message.replace(/"/g, "&quot;")}"
                 class="zoomable-frame w-full max-h-44 object-cover rounded border border-rose-500/50 cursor-pointer hover:opacity-90" />
          </div>` : ""}
      </div>
    `).join("");
  }

  // Visual Evidence Gallery (Alerted & Analyzed Video Frames with Bounding Boxes)
  const evSec = $("visual-evidence-section");
  const evGrid = $("visual-evidence-grid");
  const framesWithImg = (result.logs || []).filter((l) => Boolean(l.annotated_image_b64));
  if (!framesWithImg.length) {
    evSec.classList.add("hidden");
    evGrid.innerHTML = "";
  } else {
    evSec.classList.remove("hidden");
    const alertedIdx = new Set((result.alerts || []).filter((a) => a.critic_status !== "SUPPRESSED").map((a) => a.frame_index));
    $("evidence-count").textContent = `${framesWithImg.length} annotated frame(s) · ${alertedIdx.size} alerted`;
    evGrid.innerHTML = framesWithImg.map((l) => {
      const isAlert = alertedIdx.has(l.frame_index) || l.severity === "CRITICAL" || l.severity === "WATCH";
      const objs = (l.entities || []).join(", ") || "routine scan";
      return `
        <div class="rounded-lg bg-slate-950 border ${isAlert ? "border-rose-500/70" : "border-slate-800"} overflow-hidden">
          <img src="data:image/jpeg;base64,${l.annotated_image_b64}" alt="Frame ${l.frame_index}"
               data-caption="Frame ${l.frame_index} · ${l.clock_time} · ${l.zone} · ${objs.replace(/"/g, "&quot;")}"
               class="zoomable-frame w-full h-36 object-cover cursor-pointer hover:opacity-90" />
          <div class="p-2 space-y-1 text-[11px]">
            <div class="flex items-center justify-between mono text-slate-400">
              <span>F${l.frame_index} · ${l.clock_time}</span>
              ${isAlert ? `<span class="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/40 text-[10px] font-semibold">ALERTED</span>` : `<span class="text-slate-500">INDEXED</span>`}
            </div>
            <div class="text-slate-200 truncate" title="${objs}">${objs}</div>
          </div>
        </div>
      `;
    }).join("");
  }

  document.querySelectorAll(".zoomable-frame").forEach((img) => {
    img.addEventListener("click", () => {
      $("img-modal-src").src = img.src;
      $("img-modal-caption").textContent = img.dataset.caption || "Annotated Frame";
      $("img-modal").classList.remove("hidden");
    });
  });

  // Logs
  const logsEl = $("logs-list");
  logsEl.innerHTML = (result.logs || []).map((l) => `
    <div class="p-2.5 rounded-lg bg-slate-950 border border-slate-800/90 flex items-start justify-between gap-3 ${l.gated_out ? "opacity-60" : ""}">
      <div class="space-y-0.5">
        <div class="text-slate-200">${l.log_line}</div>
        <div class="text-[11px] text-slate-500 mono">Frame ${l.frame_index} · ${l.clock_time} (${l.timestamp_sec}s) · ${l.zone} · alt ${l.altitude_m}m</div>
      </div>
      <div class="shrink-0 text-right">${severityBadge(l.severity, l.gated_out ? "GATED" : l.critic_status)}</div>
    </div>
  `).join("");
}

async function loadHealthAndInitial() {
  const [hRes, sRes] = await Promise.all([fetch("/health"), fetch("/api/scenarios")]);
  const health = await hRes.json();
  $("badge-provider").textContent = `LLM: ${health.llm_provider}`;
  $("badge-qdrant").textContent = `Qdrant: ${health.storage_mode || health.qdrant_mode}`;
  $("badge-langsmith").textContent = health.langsmith_enabled ? `LangSmith: ${health.langsmith_project}` : "LangSmith: local";

  const scenariosData = await sRes.json();
  $("scenario-select").innerHTML = scenariosData.scenarios.map((s) =>
    `<option value="${s.id}">${s.title} (${s.frame_count} frames)</option>`
  ).join("");

  await refreshRunsAndComparison();
  await runSearch();
}

async function refreshRunsAndComparison() {
  const [runsRes, cmpRes] = await Promise.all([fetch("/api/runs"), fetch("/api/comparison")]);
  const runsData = await runsRes.json();
  const runs = runsData.runs || [];

  $("run-select").innerHTML = runs.map((r) =>
    `<option value="${r.run_id}">${r.pipeline_mode} · ${r.scenario_name} (${r.run_id})</option>`
  ).join("");

  if (runs.length && !currentRunId) {
    currentRunId = runs[0].run_id;
  }
  if (currentRunId) {
    $("run-select").value = currentRunId;
    const detail = await fetch(`/api/runs/${currentRunId}`);
    if (detail.ok) renderRunResult(await detail.json());
  }

  const cmpData = await cmpRes.json();
  renderComparisonTable(cmpData.comparisons || []);
}

function renderComparisonTable(rows) {
  const tbody = $("comparison-body");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="py-3 text-center text-slate-500">Run "Compare All 3 Modes" to populate trade-off metrics.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map((m) => {
    const gatedPct = m.total_frames ? Math.round((m.frames_gated_out / m.total_frames) * 100) : 0;
    const isHybrid = m.pipeline_mode === "hybrid";
    return `
      <tr class="${isHybrid ? "bg-emerald-500/5 text-emerald-200" : "text-slate-300"}">
        <td class="py-2 pr-3 font-sans">${m.scenario_name}</td>
        <td class="py-2 px-3 font-semibold">${m.pipeline_mode}</td>
        <td class="py-2 px-3">${m.frames_gated_out}/${m.total_frames} (${gatedPct}%)</td>
        <td class="py-2 px-3">${m.vlm_calls}</td>
        <td class="py-2 px-3">${m.critic_calls}</td>
        <td class="py-2 px-3">${m.alerts_confirmed}</td>
        <td class="py-2 px-3">${m.alerts_suppressed_by_critic}</td>
        <td class="py-2 px-3">${m.total_tokens}</td>
        <td class="py-2 pl-3">${m.total_run_ms}</td>
      </tr>
    `;
  }).join("");
}

async function runStreamPatrol() {
  const scenarioId = $("scenario-select").value;
  setBanner(`Streaming LangGraph patrol in '${currentMode}' mode...`);
  $("logs-list").innerHTML = "";
  $("alerts-list").innerHTML = "";

  const resp = await fetch("/api/patrol/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario_id: scenarioId, pipeline_mode: currentMode }),
  });

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";

    for (const chunk of parts) {
      if (!chunk.startsWith("data: ")) continue;
      const evt = JSON.parse(chunk.slice(6));
      if (evt.type === "frame_indexed" || evt.type === "frame_gated") {
        const l = evt.data;
        $("logs-list").insertAdjacentHTML("beforeend", `
          <div class="p-2 rounded bg-slate-950 border border-slate-800 text-xs">${l.log_line}</div>
        `);
      } else if (evt.type === "run_result") {
        renderRunResult(evt.data);
      }
    }
  }
  setBanner(`Patrol completed in '${currentMode}' mode.`);
  await refreshRunsAndComparison();
  await runSearch();
}

async function compareAllModes() {
  const scenarioId = $("scenario-select").value;
  setBanner(`Running ${scenarioId} across arch2, arch3, and hybrid...`);
  for (const mode of ["arch2", "arch3", "hybrid"]) {
    const res = await fetch("/api/patrol/scenario", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario_id: scenarioId, pipeline_mode: mode }),
    });
    const data = await res.json();
    if (mode === "hybrid") renderRunResult(data);
  }
  setBanner("3-mode comparison complete. Inspect the Trade-Off Metrics table below.");
  await refreshRunsAndComparison();
  await runSearch();
}

async function runEvalAndSweep() {
  setBanner("Running 6-scenario labeled evaluation suite & Reflex Gate threshold sweep...");
  const [evalRes, sweepRes] = await Promise.all([
    fetch("/api/evaluate", { method: "POST" }),
    fetch("/api/sweep-thresholds", { method: "POST" }),
  ]);
  const evalData = await evalRes.json();
  const sweepData = await sweepRes.json();

  $("eval-section").classList.remove("hidden");
  $("eval-body").innerHTML = ["arch2", "arch3", "hybrid"].map((m) => {
    const d = evalData.modes[m];
    return `
      <tr class="${m === "hybrid" ? "bg-emerald-500/5 text-emerald-200" : "text-slate-300"}">
        <td class="py-1.5 pr-2 font-semibold">${m}</td>
        <td class="py-1.5 px-2">${d.precision}</td>
        <td class="py-1.5 px-2">${d.recall}</td>
        <td class="py-1.5 px-2">${d.false_positive_rate}</td>
        <td class="py-1.5 px-2">${d.recall_at_5}</td>
        <td class="py-1.5 px-2">${d.avg_alert_latency_ms}</td>
        <td class="py-1.5 pl-2">${d.total_tokens}</td>
      </tr>
    `;
  }).join("");

  $("sweep-body").innerHTML = (sweepData.rows || []).map((r) => `
    <tr class="${r.motion_delta_threshold === 0.045 ? "bg-cyan-500/5 text-cyan-200" : "text-slate-300"}">
      <td class="py-1.5 pr-2">${r.motion_delta_threshold}</td>
      <td class="py-1.5 px-2">${r.tracked_zone_sample_sec}s</td>
      <td class="py-1.5 px-2">${r.frame_heartbeat_sec}s</td>
      <td class="py-1.5 px-2">${r.frames_gated_out_pct}%</td>
      <td class="py-1.5 pl-2">${r.alerts_missed_pct}%</td>
    </tr>
  `).join("");
  setBanner("6-scenario evaluation and threshold sweep complete.");
}

async function runVideo(useDefaultScene) {
  const fd = new FormData();
  fd.append("pipeline_mode", currentMode);
  fd.append("zone", $("video-zone").value || "plaza_intersection");
  fd.append("start_clock", $("video-clock").value || "12:00");
  fd.append("sample_interval_sec", $("video-interval").value || "1.1");
  fd.append("use_default_scene", useDefaultScene ? "true" : "false");
  const fileInput = $("video-file");
  if (!useDefaultScene && fileInput.files.length) {
    fd.append("file", fileInput.files[0]);
  }
  setBanner(useDefaultScene ? "Analyzing Mixkit overhead drone clip (public/scene.mp4)..." : "Extracting keyframes & analyzing uploaded video...");
  const resp = await fetch("/api/patrol/video", { method: "POST", body: fd });
  if (!resp.ok) {
    setBanner(`Video error: ${await resp.text()}`);
    return;
  }
  renderRunResult(await resp.json());
  setBanner("Video patrol analysis complete and indexed in Qdrant.");
  await refreshRunsAndComparison();
  await runSearch();
}

async function runCustomStream() {
  try {
    const frames = JSON.parse($("custom-json").value);
    setBanner(`Running custom stream in '${currentMode}' mode...`);
    const resp = await fetch("/api/patrol/scenario", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pipeline_mode: currentMode,
        scenario_name: "custom_telemetry_stream",
        custom_frames: frames,
      }),
    });
    renderRunResult(await resp.json());
    setBanner("Custom stream indexed.");
    await refreshRunsAndComparison();
    await runSearch();
  } catch (err) {
    setBanner(`Invalid JSON: ${err.message}`);
  }
}

async function runSearch() {
  const startRaw = $("search-start").value;
  const endRaw = $("search-end").value;
  const resp = await fetch("/api/frames/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: $("search-query").value,
      run_id: currentRunId,
      zone: $("search-zone").value || null,
      object_label: $("search-object").value || null,
      start_sec: startRaw !== "" ? Number(startRaw) : null,
      end_sec: endRaw !== "" ? Number(endRaw) : null,
      limit: 15,
    }),
  });
  const data = await resp.json();
  const el = $("search-results");
  if (!data.frames.length) {
    el.innerHTML = `<div class="text-slate-500">No indexed frames match those filters.</div>`;
    return;
  }
  el.innerHTML = data.frames.map((f) => `
    <div class="p-2.5 rounded-lg bg-slate-950 border border-slate-800 space-y-1">
      <div class="flex items-center justify-between text-[11px] mono text-slate-400">
        <span>Frame ${f.frame_index} · ${f.clock_time} (${f.timestamp_sec}s) · ${f.zone}</span>
        <span>${f.score !== undefined ? `sim ${f.score}` : ""}</span>
      </div>
      <div class="text-slate-200">${f.caption}</div>
      <div class="text-[11px] text-cyan-400">Objects: ${(f.entities || f.object_labels || []).join(", ") || "none"}</div>
    </div>
  `).join("");
}

async function askQA(questionText) {
  const q = (questionText || $("qa-input").value).trim();
  if (!q) return;
  $("qa-input").value = q;
  $("qa-output").innerHTML = `<span class="text-cyan-300">Querying Qdrant &amp; SQLite tools via LangGraph...</span>`;

  const resp = await fetch("/api/qa", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: q, run_id: currentRunId }),
  });
  const data = await resp.json();
  const toolsHtml = (data.tools_used || []).map((t) =>
    `<span class="px-1.5 py-0.5 rounded bg-slate-800 border border-slate-700 text-[10px] mono text-emerald-300">${t}</span>`
  ).join(" ");
  const citedHtml = (data.cited_frames || []).slice(0, 4).map((f) =>
    `<span class="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-700 text-[10px] mono text-slate-300">F${f.frame_index} @ ${f.clock_time}</span>`
  ).join(" ");

  $("qa-output").innerHTML = `
    <div class="text-slate-100 leading-relaxed">${data.answer}</div>
    <div class="flex flex-wrap items-center gap-1.5 pt-1 border-t border-slate-800">
      <span class="text-[10px] text-slate-500">Tools:</span> ${toolsHtml || "-"}
      ${citedHtml ? `<span class="text-[10px] text-slate-500 ml-2">Cited:</span> ${citedHtml}` : ""}
    </div>
  `;
}

// Event bindings
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.className = "tab-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200";
    });
    btn.className = "tab-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-cyan-500/20 text-cyan-300 border border-cyan-500/40";
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.add("hidden"));
    $(`tab-${btn.dataset.tab}`).classList.remove("hidden");
  });
});

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    currentMode = btn.dataset.mode;
    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.className = "mode-btn px-3 py-1 rounded-md font-medium text-slate-400 hover:text-slate-200";
    });
    btn.className = "mode-btn px-3 py-1 rounded-md font-medium bg-emerald-500/20 text-emerald-300 border border-emerald-500/40";
  });
});

$("run-select").addEventListener("change", async (e) => {
  currentRunId = e.target.value;
  const res = await fetch(`/api/runs/${currentRunId}`);
  if (res.ok) renderRunResult(await res.json());
  await runSearch();
});

$("btn-run-stream").addEventListener("click", runStreamPatrol);
$("btn-compare-all").addEventListener("click", compareAllModes);
$("btn-run-eval").addEventListener("click", runEvalAndSweep);
$("btn-run-video").addEventListener("click", () => runVideo(false));
$("btn-run-synthetic").addEventListener("click", () => runVideo(true));
$("btn-run-mixkit-night").addEventListener("click", () => {
  $("video-clock").value = "00:01";
  $("video-zone").value = "main_gate";
  $("video-interval").value = "1.5";
  runVideo(true);
});
$("img-modal-close").addEventListener("click", () => $("img-modal").classList.add("hidden"));
$("img-modal").addEventListener("click", (e) => {
  if (e.target === $("img-modal")) $("img-modal").classList.add("hidden");
});
$("btn-run-custom").addEventListener("click", runCustomStream);
$("btn-search").addEventListener("click", runSearch);
$("btn-search-trucks").addEventListener("click", () => {
  $("search-query").value = "";
  $("search-object").value = "truck";
  runSearch();
});
$("btn-qa").addEventListener("click", () => askQA());
$("qa-input").addEventListener("keydown", (e) => { if (e.key === "Enter") askQA(); });
document.querySelectorAll(".qa-chip").forEach((c) => {
  c.addEventListener("click", () => askQA(c.textContent));
});
$("btn-refresh-cmp").addEventListener("click", refreshRunsAndComparison);

loadHealthAndInitial();
