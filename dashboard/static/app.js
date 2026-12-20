/* Curve Guard — Minimal 3-Column Dashboard + 2D Top-Down Hairpin Renderer */

const ICONS = {
  off: `<svg viewBox="0 0 64 64" width="60" height="60">
    <circle cx="32" cy="32" r="24" fill="none" stroke="#1e293b" stroke-width="3.5"/>
    <line x1="32" y1="16" x2="32" y2="32" stroke="#1e293b" stroke-width="3.5" stroke-linecap="round"/>
  </svg>`,
  clear: `<svg viewBox="0 0 64 64" width="62" height="62">
    <circle cx="32" cy="32" r="26" fill="rgba(34,197,94,0.14)" stroke="#22c55e" stroke-width="4"/>
    <path d="M20 33 L28 41 L45 23" fill="none" stroke="#4ade80" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>`,
  overspeed: `<svg viewBox="0 0 64 64" width="64" height="64">
    <circle cx="32" cy="32" r="27" fill="rgba(239,68,68,0.18)" stroke="#ef4444" stroke-width="5"/>
    <text x="32" y="39" text-anchor="middle" fill="#ffffff" font-size="22" font-weight="900" font-family="sans-serif">40</text>
    <line x1="15" y1="49" x2="49" y2="15" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="4 3"/>
  </svg>`,
  proceed_uphill: `<svg viewBox="0 0 64 64" width="64" height="64">
    <circle cx="32" cy="32" r="26" fill="rgba(34,197,94,0.16)" stroke="#22c55e" stroke-width="4.5"/>
    <path d="M32 46 V18 M20 29 L32 17 L44 29" fill="none" stroke="#4ade80" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>`,
  yield_uphill: `<svg viewBox="0 0 64 64" width="64" height="64">
    <polygon points="32,58 6,12 58,12" fill="rgba(239,68,68,0.22)" stroke="#ef4444" stroke-width="4.5" stroke-linejoin="round"/>
    <text x="32" y="33" text-anchor="middle" fill="#fde047" font-size="12" font-weight="900" font-family="sans-serif">YIELD</text>
  </svg>`,
  oncoming_truck: `<svg viewBox="0 0 64 64" width="64" height="64">
    <polygon points="32,6 60,54 4,54" fill="rgba(245,158,11,0.20)" stroke="#f59e0b" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="19" y="30" width="17" height="12" rx="2" fill="#facc15"/>
    <rect x="36" y="33" width="8" height="9" rx="1.5" fill="#fb923c"/>
    <circle cx="24" cy="44" r="2.5" fill="#fff"/>
    <circle cx="40" cy="44" r="2.5" fill="#fff"/>
  </svg>`,
  oncoming_car: `<svg viewBox="0 0 64 64" width="64" height="64">
    <polygon points="32,6 60,54 4,54" fill="rgba(245,158,11,0.18)" stroke="#f59e0b" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="21" y="34" width="22" height="10" rx="3" fill="#ef4444"/>
    <path d="M25 34 L28 27 H36 L39 34 Z" fill="#fca5a5"/>
    <circle cx="26" cy="45" r="2.6" fill="#fff"/>
    <circle cx="38" cy="45" r="2.6" fill="#fff"/>
  </svg>`,
  accident: `<svg viewBox="0 0 64 64" width="66" height="66">
    <polygon points="32,5 61,55 3,55" fill="rgba(239,68,68,0.28)" stroke="#ef4444" stroke-width="4.5" stroke-linejoin="round"/>
    <line x1="32" y1="20" x2="32" y2="38" stroke="#fde047" stroke-width="5.5" stroke-linecap="round"/>
    <circle cx="32" cy="46" r="3.6" fill="#fde047"/>
  </svg>`,
};

let voiceEnabled = true;
let activeScenarioId = 0;
let currentFogMode = false;
let lastSpokenKey = "";
let lastSpokenTs = 0;

function speakWarning(decision) {
  if (!voiceEnabled || !("speechSynthesis" in window)) return;
  if (!decision || (!decision.voice_en && !decision.voice_hi)) return;

  const key = `${decision.state}`;
  const now = Date.now();
  if (key === lastSpokenKey && now - lastSpokenTs < 5500) return;
  lastSpokenKey = key;
  lastSpokenTs = now;

  window.speechSynthesis.cancel();
  if (decision.voice_en) {
    const uEn = new SpeechSynthesisUtterance(decision.voice_en);
    uEn.lang = "en-IN";
    uEn.rate = 1.05;
    window.speechSynthesis.speak(uEn);
  }
  if (decision.voice_hi) {
    const uHi = new SpeechSynthesisUtterance(decision.voice_hi);
    uHi.lang = "hi-IN";
    uHi.rate = 1.0;
    window.speechSynthesis.speak(uHi);
  }
}

/**
 * Compute exact (x, y, angleDeg, nx, ny) on the 540x500 Hairpin SVG for u in [0, 1].
 *   u in [0.00, 0.24]: Approach A straight leg going UP from (152, 468) -> (152, 175)
 *   u in [0.24, 0.76]: 180-deg clockwise semicircle center (270, 175), R = 118
 *   u in [0.76, 1.00]: Approach B straight leg going DOWN from (388, 175) -> (388, 468)
 */
function sampleHairpin(u) {
  const cx = 270;
  const cy = 175;
  const R = 118;
  const yBottom = 468;
  const straightLen = yBottom - cy; // 293

  if (u <= 0.24) {
    const t = Math.max(0, u / 0.24);
    const x = cx - R; // 152
    const y = yBottom - t * straightLen;
    // Moving UP: tangent = (0, -1), left-hand normal = (-1, 0)
    return { x, y, angleDeg: -90, nx: -1, ny: 0 };
  }
  if (u >= 0.76) {
    const t = Math.min(1, (u - 0.76) / 0.24);
    const x = cx + R; // 388
    const y = cy + t * straightLen;
    // Moving DOWN: tangent = (0, 1), left-hand normal = (1, 0)
    return { x, y, angleDeg: 90, nx: 1, ny: 0 };
  }

  // Semicircle from theta=PI (left) clockwise over top (3*PI/2) to 2*PI (right)
  const frac = (u - 0.24) / 0.52;
  const theta = Math.PI + frac * Math.PI;
  const x = cx + R * Math.cos(theta);
  const y = cy + R * Math.sin(theta);
  // Tangent along increasing theta: (-sin(theta), cos(theta))
  const tx = -Math.sin(theta);
  const ty = Math.cos(theta);
  const angleDeg = (Math.atan2(ty, tx) * 180) / Math.PI;
  // Outward normal (left side of travel A->B): (cos(theta), sin(theta))
  return { x, y, angleDeg, nx: Math.cos(theta), ny: Math.sin(theta) };
}

function renderVehicleSvg(v, isCollisionScenario) {
  if (!v || !v.active || v.phase === "INACTIVE" || v.phase === "WAITING" || v.phase === "CLEARED") {
    return "";
  }
  const pt = sampleHairpin(v.u);
  // Vehicle A drives u: 0->1 (outer/left lane -10px); Vehicle B drives u: 1->0 (inner/left lane +10px)
  // During collision scenarios, converge smoothly toward centerline at apex
  let laneOffset = v.side === "a" ? -10 : 10;
  if (isCollisionScenario && v.u > 0.34 && v.u < 0.66) {
    laneOffset = 0;
  }
  const vx = pt.x + pt.nx * laneOffset;
  const vy = pt.y + pt.ny * laneOffset;
  const rot = v.side === "a" ? pt.angleDeg : pt.angleDeg + 180;

  const isTruck = v.vehicle_class === "truck" || v.vehicle_class === "bus";
  const bodySvg = isTruck
    ? `<g transform="translate(${vx.toFixed(1)}, ${vy.toFixed(1)}) rotate(${rot.toFixed(1)})">
         <rect x="-15" y="-8" width="21" height="16" rx="2.5" fill="#2563eb" stroke="#93c5fd" stroke-width="1.2"/>
         <rect x="6" y="-7.5" width="9" height="15" rx="2" fill="#facc15" stroke="#fef08a" stroke-width="1.2"/>
         <rect x="11" y="-5.5" width="2.8" height="11" rx="1" fill="#0f172a"/>
       </g>`
    : `<g transform="translate(${vx.toFixed(1)}, ${vy.toFixed(1)}) rotate(${rot.toFixed(1)})">
         <rect x="-11" y="-6.5" width="22" height="13" rx="4.5" fill="#ef4444" stroke="#fecaca" stroke-width="1.2"/>
         <rect x="1" y="-4.5" width="5.5" height="9" rx="1.5" fill="#0f172a" opacity="0.85"/>
         <rect x="-7" y="-4.5" width="4" height="9" rx="1" fill="#0f172a" opacity="0.7"/>
       </g>`;

  // Live Speed Pill positioned cleanly beside the vehicle
  const spd = Math.round(Number(v.speed_kmh || 0));
  let pillText = `${spd} km/h`;
  let pillFill = "#0b1322";
  let pillStroke = "#38bdf8";
  let txtFill = "#f8fafc";

  if (v.phase === "YIELDING") {
    pillText = `0 km/h • YIELD`;
    pillStroke = "#f59e0b";
    txtFill = "#fde047";
  } else if (v.phase === "STOPPED") {
    pillText = `0 km/h • STOPPED`;
    pillStroke = "#22c55e";
    txtFill = "#86efac";
  } else if (v.phase === "CRASHED") {
    pillText = `0 km/h • CRASH`;
    pillFill = "#450a0a";
    pillStroke = "#ef4444";
    txtFill = "#fecaca";
  } else if (spd > 40) {
    pillFill = "#450a0a";
    pillStroke = "#ef4444";
    txtFill = "#fca5a5";
  } else if (v.status_label === "SLOWING DOWN") {
    pillStroke = "#22c55e";
    txtFill = "#86efac";
  }

  const pillW = Math.max(64, pillText.length * 6.5 + 14);
  const px = vx + (v.side === "a" ? -42 : 42);
  const clampedPx = Math.max(pillW / 2 + 6, Math.min(540 - pillW / 2 - 6, px));
  const py = Math.max(20, vy - 22);

  return `
    ${bodySvg}
    <g transform="translate(${clampedPx.toFixed(1)}, ${py.toFixed(1)})">
      <rect x="${(-pillW / 2).toFixed(1)}" y="-10" width="${pillW.toFixed(1)}" height="19" rx="5"
            fill="${pillFill}" stroke="${pillStroke}" stroke-width="1.4" opacity="0.94"/>
      <text x="0" y="3" text-anchor="middle" fill="${txtFill}" font-size="9.5" font-weight="800" font-family="monospace">${pillText}</text>
    </g>
  `;
}

function renderCrashMarker(marker) {
  if (!marker) return "";
  const pt = sampleHairpin(marker.u);
  return `
    <g transform="translate(${pt.x.toFixed(1)}, ${pt.y.toFixed(1)})">
      <circle cx="0" cy="0" r="24" fill="rgba(239,68,68,0.22)" stroke="#ef4444" stroke-width="2.5" class="crash-ring"/>
      <polygon points="0,-16 15,12 -15,12" fill="#dc2626" stroke="#fef08a" stroke-width="2" stroke-linejoin="round"/>
      <line x1="0" y1="-6" x2="0" y2="3" stroke="#fef08a" stroke-width="2.6" stroke-linecap="round"/>
      <circle cx="0" cy="7.5" r="1.8" fill="#fef08a"/>
      <rect x="-38" y="16" width="76" height="16" rx="4" fill="#7f1d1d" stroke="#ef4444" stroke-width="1.2"/>
      <text x="0" y="27" text-anchor="middle" fill="#ffffff" font-size="9" font-weight="900" font-family="monospace">${marker.label || "INCIDENT"}</text>
    </g>
  `;
}

function ledStrokeForSeverity(sev) {
  if (sev === "off") return "#1e293b";
  if (sev === "critical" || sev === "danger") return "#ef4444";
  if (sev === "warning" || sev === "caution") return "#f59e0b";
  return "#22c55e";
}

function updateUnitColumn(suffix, nodeWrap) {
  const dot = document.getElementById(`dot-${suffix}`);
  const sensor = document.getElementById(`sensor-${suffix}`);
  const spdEl = document.getElementById(`speed-${suffix}`);
  const board = document.getElementById(`led-${suffix}`);
  const icon = document.getElementById(`icon-${suffix}`);
  const head = document.getElementById(`headline-${suffix}`);
  const sub = document.getElementById(`subline-${suffix}`);
  const mapLedBox = document.getElementById(`map-led-${suffix}-box`);

  const online = Boolean(nodeWrap && nodeWrap.online);
  dot.classList.toggle("online", online);

  const data = nodeWrap ? nodeWrap.data : null;
  if (!data) {
    icon.innerHTML = ICONS.clear;
    return null;
  }

  sensor.textContent = data.fog_mode ? "24 GHz RADAR ACTIVE (Emulated)" : "OPTICAL AI";
  sensor.classList.toggle("radar", Boolean(data.fog_mode));

  const activeSpd = data.active_speed_kmh;
  const activeCls = data.active_vehicle_class;
  if (activeSpd != null) {
    spdEl.textContent = `${Number(activeSpd).toFixed(0)} KM/H • ${String(activeCls || "").toUpperCase()}`;
    spdEl.classList.remove("monitoring");
  } else {
    spdEl.textContent = "MONITORING";
    spdEl.classList.add("monitoring");
  }

  const d = data.decision || {};
  const sev = d.severity || "idle";
  board.className = `led-board severity-${sev}` + (d.strobe ? " strobe-active" : "");
  icon.innerHTML = ICONS[d.icon] || ICONS.clear;
  head.textContent = d.headline || "CURVE CLEAR — MAX 40 KM/H";
  sub.textContent = d.subline || "MONITORING";

  if (mapLedBox) {
    mapLedBox.setAttribute("stroke", ledStrokeForSeverity(sev));
    mapLedBox.setAttribute("fill", sev === "off" ? "#05070c" : "#0f172a");
  }
  return d;
}

function updateGradeBadge(side, role) {
  const grp = document.getElementById(`grade-badge-${side}`);
  const rect = document.getElementById(`grade-rect-${side}`);
  const txt = document.getElementById(`grade-text-${side}`);
  if (role === "uphill") {
    grp.classList.remove("hidden");
    rect.setAttribute("stroke", "#22c55e");
    txt.setAttribute("fill", "#4ade80");
    txt.textContent = "UPHILL ▲";
  } else if (role === "downhill") {
    grp.classList.remove("hidden");
    rect.setAttribute("stroke", "#f59e0b");
    txt.setAttribute("fill", "#fbbf24");
    txt.textContent = "DOWNHILL ▼";
  } else {
    grp.classList.add("hidden");
  }
}

function updateMapAndControls(world) {
  if (!world) return;
  activeScenarioId = Number(world.scenario_id || 0);
  currentFogMode = Boolean(world.fog_mode);

  document.querySelectorAll(".sc-btn").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.id) === activeScenarioId);
  });

  const fogBtn = document.getElementById("btn-fog");
  fogBtn.classList.toggle("fog-on", currentFogMode);
  fogBtn.textContent = currentFogMode ? "🌫 Radar: ON" : "🌫 Fog / Radar";

  document.getElementById("map-scenario-title").textContent =
    world.scenario_name ? world.scenario_name.toUpperCase() : "SHARP HAIRPIN CURVE — TOP-DOWN VIEW";

  const badge = document.getElementById("completion-badge");
  if (world.completed && world.completion_badge) {
    badge.classList.remove("hidden");
    badge.textContent = world.completion_badge;
    const isDanger = activeScenarioId === 1 || activeScenarioId === 5;
    badge.classList.toggle("danger", isDanger);
  } else {
    badge.classList.add("hidden");
  }

  updateGradeBadge("a", world.grade_a);
  updateGradeBadge("b", world.grade_b);

  const isCollision = activeScenarioId === 1 || (activeScenarioId === 5 && world.vehicles?.a?.phase === "CRASHED" && world.vehicles?.b?.phase === "CRASHED");
  const vehLayer = document.getElementById("veh-layer");
  vehLayer.innerHTML =
    renderVehicleSvg(world.vehicles?.a, isCollision) +
    renderVehicleSvg(world.vehicles?.b, isCollision);

  document.getElementById("crash-layer").innerHTML = renderCrashMarker(world.crash_marker);
}

function updateBottomStrip(state) {
  const score = Number(state.risk_score || 0);
  const numEl = document.getElementById("risk-num");
  const fillEl = document.getElementById("risk-fill");
  numEl.textContent = String(score);
  fillEl.style.width = `${Math.min(100, Math.max(0, score))}%`;

  const col = score >= 70 ? "#ef4444" : score >= 35 ? "#f59e0b" : "#22c55e";
  numEl.style.color = col;
  fillEl.style.background = col;

  const st = state.stats || {};
  const compEl = document.getElementById("compliance-val");
  if (st.compliance_events > 0) {
    const pct = Math.round((100 * st.compliance_passed) / st.compliance_events);
    compEl.textContent = `${pct}% COMPLIED (${st.compliance_passed}/${st.compliance_events}) • ${st.overspeed_count || 0} OVER-SPEED`;
  } else {
    compEl.textContent = `${st.vehicles_measured || 0} TRACKED • ${st.overspeed_count || 0} OVER-SPEED`;
  }

  const alertBox = document.getElementById("authority-alert-box");
  const alertTxt = document.getElementById("authority-alert-text");
  const alert = state.authority_alert;
  const systemPower = state.world ? state.world.system_power !== false : true;

  if (!systemPower) {
    alertBox.classList.remove("emergency");
    alertBox.classList.add("offline");
    alertTxt.textContent = "OFFLINE — NO MONITORING";
  } else if (alert) {
    alertBox.classList.remove("offline");
    alertBox.classList.add("emergency");
    alertTxt.textContent = `🚨 ${alert.curve_id} • GPS ${alert.gps_lat}, ${alert.gps_lon} • ${alert.message}`;
  } else {
    alertBox.classList.remove("emergency", "offline");
    const site = state.site || { curve_id: "SAP-GHAT-04", gps: { lat: 20.5796, lon: 73.7481 } };
    alertTxt.textContent = `STANDBY • ${site.curve_id} (${site.gps.lat}, ${site.gps.lon})`;
  }
}

async function pollState() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    if (!res.ok) return;
    const state = await res.json();

    const decA = updateUnitColumn("a", state.nodes?.unit_a);
    const decB = updateUnitColumn("b", state.nodes?.unit_b);
    updateMapAndControls(state.world);
    updateBottomStrip(state);

    const vocal = [decA, decB].filter((d) => d && (d.voice_en || d.voice_hi));
    if (vocal.length) {
      vocal.sort((x, y) => (y.risk_score || 0) - (x.risk_score || 0));
      speakWarning(vocal[0]);
    }
  } catch (err) {
    console.error("Poll error:", err);
  }
}

async function triggerScenario(id) {
  lastSpokenKey = "";
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  await fetch("/api/scenario", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario_id: id }),
  });
  await pollState();
}

async function toggleFog() {
  await fetch("/api/fog", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fog_mode: !currentFogMode }),
  });
  await pollState();
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".sc-btn").forEach((btn) => {
    btn.addEventListener("click", () => triggerScenario(Number(btn.dataset.id)));
  });

  document.getElementById("btn-replay").addEventListener("click", () => {
    triggerScenario(activeScenarioId >= 1 && activeScenarioId <= 5 ? activeScenarioId : 2);
  });

  document.getElementById("btn-fog").addEventListener("click", toggleFog);

  const voiceBtn = document.getElementById("btn-voice");
  voiceBtn.addEventListener("click", () => {
    voiceEnabled = !voiceEnabled;
    voiceBtn.classList.toggle("active", voiceEnabled);
    voiceBtn.textContent = voiceEnabled ? "🔊 Voice" : "🔇 Muted";
    if (!voiceEnabled && "speechSynthesis" in window) window.speechSynthesis.cancel();
  });

  const csvBtn = document.getElementById("btn-export-csv");
  const csvToast = document.getElementById("csv-toast");
  let toastTimer = null;
  csvBtn.addEventListener("click", () => {
    csvToast.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      csvToast.classList.add("hidden");
    }, 2500);
  });

  pollState();
  setInterval(pollState, 120);
});
