// Demostrador de análisis nutricional en la placa.
// Habla con server.py (/api/info, /api/dishes, /api/board, /api/scan, /api/analyse, /api/dish/<id>).
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const TARGETS = [
    ["mass", "Masa", "g"], ["calories", "Energía", "kcal"], ["fat", "Grasa", "g"], ["carb", "Carbohidratos", "g"],
    ["protein", "Proteína", "g"],
  ];
  const number = (value, digits = 1) =>
    Number(value).toLocaleString("es-ES", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const whole = (value) => String(Math.round(value)).replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  const ms = (value) => (value >= 1000 ? `${number(value / 1000, 2)} s` : `${number(value, value < 10 ? 1 : 0)} ms`);
  const esc = (text) => String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const dash = (value, format = (v) => v) => (value === null || value === undefined || Number.isNaN(value) ? "—" : format(value));
  const span = (seconds) => {
    if (seconds < 90) return `${Math.round(seconds)} s`;
    if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
    if (seconds < 172800) return `${Math.floor(seconds / 3600)} h ${Math.round((seconds % 3600) / 60)} min`;
    return `${Math.floor(seconds / 86400)} d ${Math.round((seconds % 86400) / 3600)} h`;
  };
  const narrow = () => window.matchMedia("(max-width: 900px)").matches;

  // Training data of each model (models.json "data"): the short tag shown next to its name.
  const N5K = "Nutrition5k";
  const DATA_TAG = { "Nutrition5k + OmniFood8K": "+ OmniFood8K", "Nutrition5k + OmniFood8K + NV-Real": "+ Omni + NV-Real" };
  const tagOf = (m) => (m.data && m.data !== N5K ? DATA_TAG[m.data] || m.data : "");
  const label = (m) => (tagOf(m) ? `${m.name} ${tagOf(m)}` : m.name);
  const FAMILIES = ["CNN móvil", "Híbrido móvil", "CNN moderna", "Transformer jerárquico", "Transformer de visión"];
  const POLL_MS = 4000;  // how often the page asks the machine for its readings

  const state = {
    info: null, dishes: [], selected: new Set(), source: null, photo: null, box: null, last: null, busy: false,
    occTarget: "calories", occDish: null, group: N5K, board: null, history: [],
  };

  const icon = (id) => `<svg aria-hidden="true"><use href="#${id}"/></svg>`;

  function navigate() {
    const hash = location.hash.slice(1);
    const page = ["limites", "por-dentro"].includes(hash) ? "metodo"
      : ["placa", "metodo", "modelos"].includes(hash) ? hash : "analisis";
    document.querySelectorAll("main > section").forEach((section) => { section.hidden = section.id !== page; });
    document.querySelectorAll("nav a").forEach((a) => {
      if (a.hash === "#" + page) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    if (hash === "limites") {
      $("limites").open = true;
      $("limites").scrollIntoView();
    } else window.scrollTo(0, 0);
    if (page === "analisis") placeFrame();
    if (page === "placa") drawBoard();
  }

  function connectControls() {
    window.addEventListener("hashchange", navigate);
    document.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.hasAttribute("data-close")) button.closest("dialog").close();
      if (button.dataset.file) {
        button.closest("dialog")?.close();
        $(button.dataset.file).click();
      }
      if (button.dataset.open) {
        if (button.dataset.open === "gallery") {
          showGroup(state.photo?.dish?.source || (state.photo?.dish ? N5K : state.group));
        }
        if (button.id === "see-times") $("timing-panel").open = true;
        $(button.dataset.open).showModal();
      }
    });
    $("expand-photo").onclick = () => {
      $("large-photo").src = $("still").src;
      $("photo-panel").showModal();
    };
    $("photo-panel").onclose = () => $("large-photo").removeAttribute("src");
    $("scan").addEventListener("click", primary);
    $("file").addEventListener("change", onFile);
    $("shot").addEventListener("change", onFile);
    window.addEventListener("resize", () => placeFrame());
  }

  async function init() {
    setTheme(recall("tema") || "papel");
    $("theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "papel" ? "fosforo" : "papel"));
    const [info, dishes] = await Promise.all(["info", "dishes"].map(async (path) => {
      const response = await fetch("/api/" + path);
      if (!response.ok) throw new Error(response.statusText);
      return response.json();
    }));
    state.info = info;
    state.dishes = dishes;
    $("device-label").textContent = info.device.label;
    $("board-hint").textContent = info.device.label;
    (info.default_models || []).forEach((key) => state.selected.add(key));
    if (!state.selected.size && info.models.length) state.selected.add(info.models[0].key);
    connectControls();
    renderSources();
    renderPresets();
    renderModelList();
    renderOcclusion();
    renderExamples();
    renderIdentity();
    renderBench();
    navigate();
    if (info.camera) useSource("board");
    else previewExample();
    pollBoard();
    setInterval(pollBoard, POLL_MS);
    document.addEventListener("visibilitychange", () => { if (!document.hidden) pollBoard(); });
  }

  // ------------------------------------------------------------------ theme (kept in this browser, if it lets us)
  function recall(key) { try { return localStorage.getItem(key); } catch (error) { return null; } }
  function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    $("theme").setAttribute("aria-pressed", String(theme === "fosforo"));
    $("theme").innerHTML = icon(theme === "fosforo" ? "sun" : "moon");
    try { localStorage.setItem("tema", theme); } catch (error) { /* private window: the choice lasts this visit */ }
  }

  // sources and scanner frame
  function canUseDeviceCamera() { return Boolean(navigator.mediaDevices && window.isSecureContext); }

  function renderSources() {
    const options = [
      ["board", "Cámara de la placa", state.info.camera],
      ["device", "Cámara de este dispositivo", canUseDeviceCamera()],  // browsers open it only over HTTPS or on localhost
    ];
    // A camera that is not there is left out; why it is missing goes to the hint of the section.
    const usable = options.filter(([, , ok]) => ok);
    $("source").hidden = !usable.length;
    $("source").innerHTML = usable.map(([key, text]) => `<button type="button" data-source="${key}" aria-pressed="false">${text}</button>`).join("");
    $("source").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { $("cameras").close(); useSource(b.dataset.source); }));
    $("photo-hint").textContent = state.info.camera ? "Centra el plato y toma la foto desde arriba." : "La placa no tiene cámara disponible. Puedes usar la de tu dispositivo.";
  }

  async function useSource(source) {
    if (state.busy) return;
    state.source = source;
    state.box = null;
    state.photo = source ? { kind: source } : null;
    resetReading();
    $("origin").hidden = !source;
    $("origin").textContent = source === "board" ? "Cámara de la placa" : "Cámara del dispositivo";
    $("expand-photo").hidden = true;
    $("frame").hidden = true;
    $("source").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.source === source)));
    markThumb(null);
    $("zoom-row").hidden = true;
    const stream = $("stream"), video = $("video");
    stream.hidden = source !== "board";
    video.hidden = source !== "device";
    $("still").hidden = true;
    $("viewer-empty").hidden = Boolean(source);
    if (source === "board") {
      stream.onload = () => placeFrame();
      stream.src = "/api/stream";
    } else stream.removeAttribute("src");
    if (video.srcObject) {
      video.srcObject.getTracks().forEach((track) => track.stop());
      video.srcObject = null;
    }
    if (source === "device") {
      try {
        syncPrimary();
        const media = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: 1280 } });
        if (state.source !== "device") return media.getTracks().forEach((track) => track.stop());
        video.srcObject = media;
        await video.play();
        placeFrame();
      } catch (error) {
        if (state.source !== "device") return;
        video.hidden = true;
        $("viewer-empty").hidden = false;
        $("viewer-empty").textContent = "No se ha podido abrir la cámara de este dispositivo.";
        state.photo = null;
      }
    }
    syncPrimary();
    setTimeout(placeFrame, 300);
  }

  function visibleMedia() {
    for (const id of ["still", "stream", "video"]) {
      const el = $(id);
      if (el.hidden) continue;
      const w = el.naturalWidth || el.videoWidth, h = el.naturalHeight || el.videoHeight;
      if (w && h) return { el, w, h };
    }
    return null;
  }

  // The crop of server.py (pipeline.square_box), drawn over the media as the scanner.
  function squareBox(w, h, crop) {
    if (w === h) return [0, 0, w];
    const side = Math.round(Math.min(w, h) * (crop.size ?? 1));
    const x0 = Math.min(Math.max(Math.round(w * (crop.x ?? 0.5) - side / 2), 0), w - side);
    const y0 = Math.min(Math.max(Math.round(h * (crop.y ?? 0.5) - side / 2), 0), h - side);
    return [x0, y0, side];
  }

  // ``box`` is [x0, y0, side] in the pixels of the photo; without it, the last one given for this photo, else the
  // server's default crop.
  function placeFrame(box) {
    const media = visibleMedia(), frame = $("frame-box");
    $("frame").hidden = !media;
    if (!media) return;
    if (Array.isArray(box)) state.box = box;
    else box = state.box;
    const view = $("viewer").getBoundingClientRect();
    const scale = Math.min(view.width / media.w, view.height / media.h);
    const left = (view.width - media.w * scale) / 2, top = (view.height - media.h * scale) / 2;
    const [x0, y0, side] = Array.isArray(box) ? box : squareBox(media.w, media.h, state.info.crop || {});
    Object.assign(frame.style, { left: `${left + x0 * scale}px`, top: `${top + y0 * scale}px`, width: `${side * scale}px`, height: `${side * scale}px` });
    // Only the board's camera is at the calibrated height, so only there the square has a size in centimetres.
    const cm = state.photo && state.photo.kind === "board" ? state.info.crop_cm : null;
    $("frame-tag").textContent = cm ? `${cm} × ${cm} cm` : "";
    $("ruler").hidden = !cm;
    if (cm) $("ruler").style.setProperty("--cm", cm);
  }

  // Where an example's model square lies in the photo the scanner shows (``box`` of export_models.py: the crop of its
  // dataset). "Closer" keeps the central square of that fraction of it, as server.py does.
  function dishBox(dish, zoom = 1) {
    const [x0, y0, side] = dish.box;
    const s = Math.round(side * zoom);
    return [x0 + Math.floor((side - s) / 2), y0 + Math.floor((side - s) / 2), s];
  }

  function setBusy(busy) {
    state.busy = busy;
    document.querySelectorAll(".actions button, #shortcuts button, .gallery-head button, #zoom-row, .model-row, #presets button").forEach((button) => { button.disabled = busy; });
    if (!busy) $("running").hidden = true;
    const count = Object.keys(state.last?.models || {}).length;
    $("status").textContent = busy ? "Analizando la foto" : count ? `Análisis terminado. Resultados disponibles para ${count} de ${state.selected.size} modelos.` : "";
    window.__demoBusy = busy;
    $("viewer").classList.toggle("busy", busy);
    syncPrimary();
    const vit = [...state.selected].some((k) => model(k)?.kind === "vit");
    const n = vit ? 16 : 7;
    const grid = $("scan-grid");
    grid.style.gridTemplateColumns = `repeat(${n}, 1fr)`;
    grid.innerHTML = busy ? Array.from({ length: n * n }, (_, i) => `<span style="animation-delay:${((i * 37) % 97) / 80}s"></span>`).join("") : "";
    drawVitals();
  }

  function showStill(url, box) {
    const still = $("still");
    state.box = null;
    still.onload = () => placeFrame(box);
    if (still.src.startsWith("blob:")) URL.revokeObjectURL(still.src);
    $("expand-photo").hidden = false;
    $("frame").hidden = true;
    still.src = url;
    still.hidden = false;
    $("stream").hidden = true;
    $("video").hidden = true;
    $("viewer-empty").hidden = true;
  }

  // The one action of the page: analyse the photo that is in the viewer with the models that are switched on.
  function syncPrimary() {
    const photo = state.photo, button = $("scan");
    const camera = photo?.kind === "board" || photo?.kind === "device";
    button.disabled = state.busy || !photo || (photo.kind === "device" && !$("video").videoWidth);
    button.querySelector("span").textContent = state.busy ? "Analizando…" : !photo ? "Elige una foto"
      : camera ? "Capturar y analizar" : state.last ? "Volver a analizar" : "Analizar plato";
  }

  function primary() {
    const photo = state.photo;
    if (state.busy || !photo) return;
    if (photo.kind === "dish") analyseDish(photo.dish, photo.zoom);
    else if (photo.kind === "file") analyseFile(photo.file, photo.origin);
    else scan();
  }

  // ------------------------------------------------------------------ analysing
  async function scan() {
    if (state.source === "board") {
      setBusy(true);
      await request("/api/scan", formData());
    } else if (state.source === "device") {
      const video = $("video"), canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d").drawImage(video, 0, 0);
      setBusy(true);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
      setBusy(false);
      if (!blob) {
        $("error").hidden = false;
        $("error").textContent = "No se ha podido capturar la foto.";
        return;
      }
      await analyseFile(new File([blob], "camara.jpg", { type: blob.type }), "Foto de la cámara");
    }
  }

  function onFile(event) {
    const file = event.target.files[0];
    event.target.value = "";
    if (!file || state.busy) return;
    analyseFile(file);
  }

  async function analyseFile(file, origin = "Foto subida") {
    if (state.busy) return;
    if (state.source) await useSource(null);
    state.photo = { kind: "file", file, origin };
    markThumb(null);
    $("zoom-row").hidden = true;
    $("origin").hidden = false;
    $("origin").textContent = origin;
    showStill(URL.createObjectURL(file));
    setBusy(true);
    const data = formData();
    data.append("photo", file);
    await request("/api/analyse", data);
  }

  // An example dish can be analysed again as if the camera were closer (server.py crops its centre).
  const ZOOMS = [[1, "Original"], [0.8, "1,25×"], [0.65, "1,54×"], [0.5, "2×"]];
  function showDish(dish, zoom) {
    state.photo = { kind: "dish", dish, zoom };
    markThumb(dish);
    showStill(`/${dish.full || dish.image}`, dishBox(dish, zoom));
    $("origin").hidden = false;
    $("origin").textContent = dish.source === "difíciles" ? "Nutrition5k · Difícil" : dish.source || N5K;
    $("zoom-row").hidden = false;
    $("factor").textContent = zoom === 1 ? "1×" : ZOOMS.find(([z]) => z === zoom)[1];
    $("zoom").innerHTML = ZOOMS.map(([value, text]) => `<button type="button" data-zoom="${value}" aria-pressed="${value === zoom}">${text}</button>`).join("");
    $("zoom").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { $("zoom-panel").close(); analyseDish(state.photo.dish, Number(b.dataset.zoom)); }));
  }

  async function analyseDish(dish, zoom = 1) {
    if (state.busy) return;
    if (state.source) await useSource(null);
    showDish(dish, zoom);
    setBusy(true);
    const data = formData();
    data.append("zoom", String(zoom));
    await request(`/api/dish/${dish.id}`, data);
  }

  // With no camera the viewer starts with an example in place, so the first press already gives a reading.
  function previewExample() {
    const dish = state.dishes[$("shortcuts").firstElementChild?.dataset.dish] || state.dishes[0];
    if (dish) showDish(dish, 1);
    resetReading();
    syncPrimary();
  }

  function formData() {
    const data = new FormData();
    data.append("models", [...state.selected].join(","));
    return data;
  }

  // server.py answers one JSON line per event: the photo, then loading / running / done for each model, then the end.
  async function request(url, data) {
    resetReading();
    if (narrow()) $("lectura").scrollIntoView({ block: "center" });
    try {
      const response = await fetch(url, { method: "POST", body: data });
      if (!response.ok) throw new Error((await response.json()).detail || response.statusText);
      let result = null;
      for await (const event of jsonLines(response)) {
        if (event.stage === "error") throw new Error(event.detail);
        if (event.stage === "photo") {
          result = { ...event, models: {} };
          state.last = result;
          if (state.source === "board" && url === "/api/scan") {
            showStill(result.steps.photo, result.box);
          } else placeFrame(result.box);
          startTimes(event.keys);
        } else if (event.stage === "end") {
          times.loaded = event.loaded;
        } else {
          updateTimes(event);
          if (event.stage === "done") {
            const { key, stage, ...entry } = event;
            result.models[key] = entry;
            renderResults(result, $("reading-model")?.value);
            renderSteps(result);
          }
        }
      }
    } catch (error) {
      $("comparison").close();
      $("error").hidden = false;
      $("error").textContent = "No se ha podido completar el análisis. " + error.message;
    } finally {
      stopTimes();
      setBusy(false);
      pollBoard();
    }
  }

  async function* jsonLines(response) {
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) if (line) yield JSON.parse(line);
    }
  }

  // ------------------------------------------------------------------ live times: load and inference of each model
  const times = { rows: [], start: 0, end: null, timer: 0, loaded: null };

  function startTimes(keys) {
    Object.assign(times, { start: performance.now(), end: null, loaded: null,
      rows: keys.map((key) => ({ key, stage: "waiting", since: 0, load: null, run: null, unloaded: [] })) });
    clearInterval(times.timer);
    times.timer = setInterval(drawTimes, 100);
    drawTimes();
  }

  function updateTimes(event) {
    const row = times.rows.find((r) => r.key === event.key);
    if (!row) return;
    const now = performance.now();
    if (event.stage === "loading") Object.assign(row, { stage: "loading", since: now, unloaded: event.unloaded });
    else if (event.stage === "running") Object.assign(row, { stage: "running", since: now, load: event.load_ms });
    else Object.assign(row, { stage: "done", load: event.load_ms, run: event.ms });
    drawTimes();
  }

  function stopTimes() {
    clearInterval(times.timer);
    times.end = performance.now();
    drawTimes();
  }

  function drawTimes() {
    if (!times.rows.length) return;
    const now = times.end ?? performance.now();
    const current = times.rows.find((row) => ["running", "loading"].includes(row.stage));
    if (current && !times.end) {
      $("running").hidden = false;
      $("progress").textContent = `${current.stage === "loading" ? "Cargando" : "Ejecutando"} ${label(model(current.key))} · ${ms(now - times.start)}`;
    }
    const spans = times.rows.map((r) => ({
      load: r.stage === "loading" ? now - r.since : r.load || 0,
      run: r.stage === "running" ? now - r.since : r.run || 0,
    }));
    const top = Math.max(...spans.map((s) => s.load + s.run), 1);
    const bar = (kind, value) => (value > 0 ? `<i class="${kind}" style="width:${(value / top) * 100}%"></i>` : "");
    const rows = times.rows.map((r, i) => {
      const s = spans[i], loadText = r.load != null ? `carga ${ms(r.load)}` : "ya en memoria";
      const text = {
        waiting: times.end ? "sin empezar" : "en espera",
        loading: `cargando… ${ms(s.load)}`,
        running: `${loadText} · inferencia… ${ms(s.run)}`,
        done: `${loadText} · inferencia ${ms(r.run)}`,
      }[r.stage] + (times.end && r.stage !== "done" && r.stage !== "waiting" ? " · sin terminar" : "");
      const names = r.unloaded.map((k) => esc(label(model(k)))).join(", ");
      return `<div class="lap"><div class="lap-head"><span>${esc(label(model(r.key)))}</span><span class="t num">${text}</span></div>
        <div class="lap-bar">${bar("load", s.load)}${bar("run", s.run)}</div>
        ${names ? `<span class="gone">descargados para hacer sitio: ${names}</span>` : ""}</div>`;
    }).join("");
    const loaded = times.loaded ? `<span class="kept">En memoria al acabar: ${times.loaded.map((k) => esc(label(model(k)))).join(", ")}.</span>` : "";
    $("times").hidden = false;
    $("times").innerHTML = `<div class="times-head"><span class="label">Tiempos en ${esc(state.info.device.label)}</span>
        <span class="clock num">${ms(now - times.start)}</span></div>
      <div class="times-key"><span><i class="load"></i>carga del modelo</span><span><i class="run"></i>inferencia</span></div>
      ${rows}${loaded}
      <p class="note">Foto de ${state.last.photo_size.join(" × ")} px · Preparación en ${ms(state.last.preprocess_ms)}</p>`;
  }

  // the reading
  function model(key) { return state.info.models.find((m) => m.key === key); }

  function describePhoto(result) {
    const photo = state.photo || {};
    if (photo.kind === "dish") {
      const group = GROUPS.find((g) => g[0] === (photo.dish.source || N5K));
      const closer = result.zoom && result.zoom < 1 ? ` Cámara acercada: solo el ${Math.round(result.zoom * 100)} % central.` : "";
      return `<b>${group ? group[3] : "Plato de ejemplo"}.</b> Se conoce su valor real.${closer}`;
    }
    return `<b>${photo.origin || "Foto de la cámara"}.</b> No hay valor real con el que comparar.`;
  }

  // Keep the five values together. The ring compares grams, not energy or total dish mass.
  function renderResults(result, key = null) {
    const keys = Object.keys(result?.models || {});
    const truth = result?.truth || state.photo?.dish?.truth;
    const active = key ?? keys[0];
    const entry = result?.models[active];
    const values = entry?.values || truth;
    const title = entry ? "Estimación nutricional" : truth ? "Valores de referencia" : "Resumen nutricional";
    const compare = keys.length > 1 || truth;
    const choices = keys.map((k) => [k, label(model(k))]);
    if (truth) choices.push(["reference", "Referencia"]);
    const menu = choices.length > 1 ? `<select id="reading-model" aria-label="Valores que se muestran">
      ${choices.map(([k, text]) => `<option value="${k}" ${k === active ? "selected" : ""}>${esc(text)}</option>`).join("")}</select>` : "";
    const macros = [["carb", "Carbohidratos"], ["protein", "Proteína"], ["fat", "Grasa"]];
    const total = macros.reduce((sum, [k]) => sum + Math.max(0, values?.[k] || 0), 0);
    let offset = 0;
    const arcs = total ? macros.map(([k]) => {
      const length = Math.max(0, values[k]) * 100 / total;
      const gap = length === 100 ? 0 : Math.min(length / 3, 0.8);
      const arc = `<circle class="${k}" cx="100" cy="100" r="90" pathLength="100" stroke-dasharray="${length - gap} 100" stroke-dashoffset="${-offset}"/>`;
      offset += length;
      return arc;
    }).join("") : '<circle cx="100" cy="100" r="90" stroke="var(--line)"/>';
    const value = (k) => values ? number(values[k]) : "—";
    $("results-body").innerHTML = `
      <div class="row"><h2>${title}</h2><button class="link" data-open="explanation" aria-label="Cómo leer los valores">${icon("info-icon")}</button></div>
      <div class="nutrition">
        <div class="ring">
          <svg class="donut" viewBox="0 0 200 200" aria-hidden="true">${arcs}</svg>
          ${icon("fire")}<strong>${values ? whole(values.calories) : "—"}</strong><span>kcal</span>
        </div>
        <dl class="nutrients">
          ${macros.map(([k, name]) => `<div><dt><i class="${k}"></i>${name}</dt><dd>${value(k)} <small>g</small></dd></div>`).join("")}
          <div class="mass"><dt>${icon("scale")}Masa total</dt><dd>${value("mass")} <small>g</small></dd></div>
        </dl>
      </div>
      ${keys.length ? `<div class="row result-actions">${menu || `<b>${esc(choices[0][1])}</b>`}
        <button data-open="comparison" class="link">${icon("layers")}${compare ? "Comparar" : "Detalles"}</button></div>` : ""}
      ${!values ? '<p class="note">Analiza la foto para ver las estimaciones.</p>' : ""}`;
    $("reading-model")?.addEventListener("change", (event) => {
      renderResults(result, event.target.value);
      $("reading-model").focus();
    });
    if (keys.length) {
      $("compare-title").textContent = compare ? "Comparar resultados" : "Detalles del análisis";
      renderComparison(result);
    }
  }

  function renderComparison(result) {
    const truth = result.truth;
    const columns = Object.entries(result.models);
    const rows = TARGETS.map(([t, name, unit]) => {
      const predictions = columns.map(([key, r]) => {
        const typical = model(key).results.test_mae[t];
        const diff = truth ? r.values[t] - truth[t] : typical;
        const sign = !truth || diff === 0 ? "" : diff > 0 ? "+" : "−";
        return `<td>${number(r.values[t])}<small class="${truth && Math.abs(diff) > typical ? "far" : ""}">${sign}${number(Math.abs(diff))}</small></td>`;
      }).join("");
      const heading = t === "carb" ? 'Carbo<span class="long">hidratos</span><span class="short">h.</span>' : name;
      return `<tr><th scope="row">${heading} <small>${unit}</small></th>${truth ? `<td>${number(truth[t])}</td>` : ""}${predictions}</tr>`;
    }).join("");
    $("comparison-body").innerHTML = `
      <p class="note">${describePhoto(result)}</p>
      <div class="table-wrap" tabindex="0"><table><thead><tr><th>Valor</th>${truth ? "<th>Ref<span class=long>erencia</span><span class=short>.</span></th>" : ""}
        ${columns.map(([key]) => `<th>${esc(label(model(key)))}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>
      <p class="note">${truth ? "Debajo de cada estimación se indica la diferencia respecto a la referencia. El naranja señala diferencias mayores que el error medio de ese modelo en el test de Nutrition5k." : "Debajo de cada estimación aparece el error absoluto medio del modelo en el test de Nutrition5k. No mide el error de esta foto."}</p>`;
  }

  function resetReading() {
    state.last = null;
    times.rows = [];
    $("times").hidden = true;
    $("error").hidden = true;
    $("comparison-body").replaceChildren();
    $("timing-panel").open = false;
    $("compare-title").textContent = "Análisis en curso";
    $("progress").textContent = "";
    renderResults(null);
    renderSteps(null);
  }

  // steps of the photo
  function renderSteps(result) {
    if (!result) {
      $("steps").innerHTML = `<li class="step full"><p>Analiza una foto para ver aquí cada paso con ella.</p></li>`;
      return;
    }
    const s = result.steps, side = result.box[2];
    const cm = state.photo && state.photo.kind === "board" ? state.info.crop_cm : null;
    const group = state.photo && state.photo.kind === "dish" ? GROUPS.find((g) => g[0] === (state.photo.dish.source || N5K)) : null;
    const keys = Object.keys(result.models);
    const grids = keys.map((k) => {
      const m = model(k);
      return `<div class="grid-img"><figure><img src="${s.input}" alt="">${gridSvg(m.grid)}</figure>
        <span class="cap">${esc(label(m))}: ${m.grid} × ${m.grid} de ${m.cell_px} px</span></div>`;
    }).join("");
    const maps = keys.map((k) => `<div class="maps"><figure><img src="${result.models[k].map_image}" alt=""></figure>
        <span class="cap">${esc(label(model(k)))}: ${esc(model(k).map)}</span></div>`).join("");
    const first = keys[0], m0 = model(first), v0 = result.models[first].values;
    const output = TARGETS.map(([t, name, unit], i) =>
      `${name.toLowerCase()}: ${number(v0[t] / m0.scale[i], 3)} × ${number(m0.scale[i], 1)} = <b>${number(v0[t])} ${unit}</b>`).join("<br>");
    $("steps").innerHTML = `
      <li class="step"><h3>La foto</h3><figure><img src="${s.photo}" alt=""></figure>
        <p>${group ? group[4] : `Se queda el cuadrado del centro${cm ? `, unos ${cm} × ${cm} cm de mesa` : ""}: el encuadre de las fotos de Nutrition5k.`}</p></li>
      <li class="step"><h3>El recorte</h3><figure><img src="${s.crop}" alt=""></figure>
        <p>${side} × ${side} píxeles ${group && group[0] === "NutritionVerse-Real" ? "con la foto entera y sus bandas" : "de la foto original"}, sin deformar.</p></li>
      <li class="step"><h3>224 × 224</h3><figure><img src="${s.input}" alt=""></figure>
        <p>Se reduce con interpolación bicúbica: 50.176 píxeles, el tamaño con el que se entrenó.</p></li>
      <li class="step"><h3>Tres canales</h3><figure><div class="channels">${s.channels.map((c) => `<img src="${c}" alt="">`).join("")}
        <span>rojo</span><span>verde</span><span>azul</span></div></figure>
        <p>(valor − media) / desviación de ImageNet. La red recibe 3 × 224 × 224 = 150.528 números.</p></li>
      <li class="step wide"><h3>Cómo la trocea</h3><div class="pair">${grids}</div>
        <p>La CNN resume zonas de 32 píxeles; el transformer, parches de 14 o 16.</p></li>
      <li class="step wide"><h3>Dónde mira</h3><div class="pair">${maps}</div>
        <p>Iluminado: lo que más pesa en su última capa. Orienta, pero no es una explicación causal.</p></li>
      <li class="step full"><h3>Cinco números</h3><div class="output">${output}</div>
        <p>${esc(label(m0))}: cada salida se multiplica por la media de entrenamiento de su objetivo.</p></li>`;
  }

  function gridSvg(n) {
    const lines = [];
    for (let i = 1; i < n; i++) {
      const p = (i / n) * 100;
      lines.push(`<line x1="${p}" y1="0" x2="${p}" y2="100"/><line x1="0" y1="${p}" x2="100" y2="${p}"/>`);
    }
    return `<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><g stroke="rgba(255,248,236,0.75)" stroke-width="0.35" vector-effect="non-scaling-stroke">${lines.join("")}</g></svg>`;
  }

  // models: presets, list, cards
  const PRESETS = [
    ["De serie", () => state.info.default_models || [], "Los que el servidor carga al arrancar"],
    ["Los tres niveles", () => ["mobilenetv2", "dinov2_s", "dinov2_l"], "Ligero, equilibrado y preciso: MobileNetV2, DINOv2-S y DINOv2-L"],
    ["Otras cámaras", () => ["dinov2_s", "dinov2_s_omni", "dinov2_s_nvreal"], "El mismo DINOv2-S entrenado con Nutrition5k, con OmniFood8K y con las fotos de móvil de NV-Real"],
  ];

  function renderPresets() {
    const usable = PRESETS.map(([name, keys, why]) => [name, keys().filter((k) => model(k)), why]).filter(([, keys]) => keys.length);
    $("presets").innerHTML = usable.map(([name, keys, why]) =>
      `<button type="button" data-keys="${keys.join(",")}" title="${esc(why)}">${name}</button>`).join("");
    $("presets").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      state.selected = new Set(b.dataset.keys.split(","));
      syncModels();
    }));
  }

  function renderModelList() {
    const models = state.info.models, device = state.info.device.label;
    const families = [...FAMILIES.filter((f) => models.some((m) => m.family === f)),
      ...new Set(models.map((m) => m.family).filter((f) => !FAMILIES.includes(f)))];
    const rows = families.map((family) => {
      const group = models.filter((m) => m.family === family)
        .sort((a, b) => a.parameters_M - b.parameters_M || Number(Boolean(tagOf(a))) - Number(Boolean(tagOf(b))));
      return `<div class="family">${esc(family)}</div>` + group.map((m) => {
        const r = m.results, bench = m.bench;
        return `<button type="button" class="model-row" data-key="${m.key}" aria-pressed="false" title="${esc(m.how[0] || "")}">
          <span class="box"></span>
          <span class="name"><span>${esc(m.name)}</span>${tagOf(m) ? `<span class="tag">${esc(tagOf(m))}</span>` : ""}<i class="ram" hidden title="En memoria ahora"></i></span>
          <span class="n">${number(r.test_mean, 1)}</span>
          <span class="n ${r.nvreal_val == null ? "dim" : ""}">${r.nvreal_val != null ? number(r.nvreal_val, 1) : "—"}</span>
          <span class="n ${bench ? "" : "dim"}">${bench ? ms(bench.latency_ms.median) : "—"}</span>
          <span class="n">${whole(m.onnx_MB)}</span></button>`;
      }).join("");
    }).join("");
    const measured = models.some((m) => m.bench);
    $("model-list").innerHTML = `<div class="model-head"><span></span><span>Modelo</span><span>N5k&nbsp;%</span><span>NV-Real&nbsp;%</span><span>Por foto</span><span>MB</span></div>
      ${rows}
      <div class="model-foot">N5k % y NV-Real %: error medio en el test de Nutrition5k y en la validación de NV-Real (fotos de móvil).
        Por foto: ${measured ? `mediana medida en ${esc(device)}` : "sin medir en este equipo"}. <i class="ram"></i>en memoria ahora.</div>`;
    $("model-list").querySelectorAll(".model-row").forEach((row) => row.addEventListener("click", () => toggleModel(row.dataset.key)));
    $("models-hint").textContent = `${models.length} exportados · se cargan al usarlos`;
    syncModels();
  }

  function toggleModel(key) {
    if (state.busy) return;
    if (state.selected.has(key) && state.selected.size > 1) state.selected.delete(key);
    else state.selected.add(key);
    syncModels();
  }

  function syncModels() {
    $("model-list").querySelectorAll(".model-row").forEach((b) => b.setAttribute("aria-pressed", String(state.selected.has(b.dataset.key))));
    $("presets").querySelectorAll("button").forEach((b) => {
      const keys = b.dataset.keys.split(",");
      b.setAttribute("aria-pressed", String(keys.length === state.selected.size && keys.every((k) => state.selected.has(k))));
    });
    const top = state.info.identity && state.info.identity.max_models_MB;
    const heavy = state.info.models.filter((m) => state.selected.has(m.key) && top && m.onnx_MB > 0.8 * top);
    $("model-note").innerHTML = heavy.map((m) => {
      const bench = m.bench ? ` Aquí tarda ${ms(m.bench.latency_ms.median)} por foto, más ${number(m.bench.load_s, 1)} s de carga.` : "";
      return `${esc(label(m))} ocupa ${whole(m.onnx_MB)} MB de los ${whole(top)} que el servidor deja en memoria: descarga los demás mientras se ejecuta.${bench}`;
    }).join("<br>");
    const selected = [...state.selected];
    $("selection").innerHTML = selected.slice(0, 3).map((key) => `<span>${icon("layers")}${esc(label(model(key)))}</span>`).join("")
      + (selected.length > 3 ? `<span>+${selected.length - 3}</span>` : "");
    $("chosen-count").textContent = `${selected.length} modelo${selected.length === 1 ? "" : "s"}`;
    if (state.last && !state.busy && (state.last.keys.length !== selected.length || selected.some((k) => !state.last.keys.includes(k)))) resetReading();
    syncPrimary();
    renderModelCards();
    renderLimits();
    drawOcclusion();
    markBench();
  }

  function renderModelCards() {
    const chosen = state.info.models.filter((m) => state.selected.has(m.key));
    $("model-cards").innerHTML = chosen.map((m) => {
      const r = m.results, bench = m.bench;
      const typical = TARGETS.map(([t, name, unit]) => `<tr><td>${name}</td><td>${number(r.test_mae[t])} ${unit}</td><td>${number(r.test_median[t])} ${unit}</td></tr>`).join("");
      return `<article class="model-card">
        <h3>${esc(m.name)} <span>${esc(m.family)}</span></h3>
        ${m.data !== N5K ? `<p><span class="tag">entrenado con ${esc(m.data)}</span></p>` : ""}
        <div class="facts">
          <div class="fact"><b class="num">${number(m.parameters_M, 1)}</b><span>millones de pesos</span></div>
          <div class="fact"><b class="num">${whole(m.onnx_MB)}</b><span>MB en disco</span></div>
          <div class="fact"><b class="num">${bench ? ms(bench.latency_ms.median) : "—"}</b><span>${bench ? `por foto en ${esc(state.info.device.label)}` : "sin medir en este equipo"}</span></div>
        </div>
        <ul class="how">${m.how.map((line) => `<li>${esc(line)}</li>`).join("")}</ul>
        <p class="small"><b>${number(r.test_mean, 1)} %</b> de error medio en test de Nutrition5k (${r.seeds} semilla${r.seeds > 1 ? "s" : ""}) · ${number(r.val_mean, 1)} % en validación${r.nvreal_val != null ? ` · ${number(r.nvreal_val, 1)} % en la validación de NV-Real (fotos de móvil)` : ""}.</p>
        <table class="typical"><tr><th>Error por plato (test)</th><th>medio</th><th>mediana</th></tr>${typical}</table>
      </article>`;
    }).join("");
  }

  // occlusion maps
  function renderOcclusion() {
    const targets = [["calories", "Energía"], ["mass", "Masa"]];
    $("occlusion-panel").addEventListener("toggle", drawOcclusion);
    $("occlusion-target").innerHTML = targets.map(([t, text]) => `<button type="button" data-t="${t}">${text}</button>`).join("");
    $("occlusion-target").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { state.occTarget = b.dataset.t; drawOcclusion(); }));
    const dishes = state.dishes.filter((d) => d.occlusion && Object.keys(d.occlusion).length);
    state.occDish = dishes[Math.floor(dishes.length / 2)] || null;
    $("occlusion-dishes").innerHTML = dishes.map((d) => `<button type="button" data-id="${d.id}" title="${number(d.truth.calories, 0)} kcal"><img src="/${d.image}" alt="" loading="lazy"></button>`).join("");
    $("occlusion-dishes").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      state.occDish = state.dishes.find((d) => d.id === b.dataset.id);
      drawOcclusion();
    }));
    drawOcclusion();
  }

  function drawOcclusion() {
    const dish = state.occDish;
    if (!dish || !$("occlusion-panel").open) return;
    $("occlusion-target").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.t === state.occTarget)));
    $("occlusion-dishes").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === dish.id)));
    const unit = state.occTarget === "mass" ? "g" : "kcal";
    const keys = state.info.models.map((m) => m.key).filter((k) => state.selected.has(k) && dish.occlusion[k]);
    $("occlusion-maps").innerHTML = keys.map((k) => `<figure><canvas data-key="${k}" width="448" height="448"></canvas>
      <figcaption><span>${esc(label(model(k)))}</span><span class="num">${number(dish.laptop[k][state.occTarget], 0)} ${unit} · real ${number(dish.truth[state.occTarget], 0)}</span></figcaption></figure>`).join("");
    if (!keys.length) {
      $("occlusion-maps").textContent = "No hay mapas disponibles para los modelos seleccionados.";
      return;
    }
    const image = new Image();
    const canvases = $("occlusion-maps").querySelectorAll("canvas");
    const target = state.occTarget;
    image.onload = () => canvases.forEach((canvas) => paintOcclusion(canvas, image, dish.occlusion[canvas.dataset.key][target], unit));
    image.src = `/${dish.image}`;
  }

  // 13 × 13 positions of a 32 px square with stride 16 on the 224 input: each value is drawn on the 16 px centre.
  function paintOcclusion(canvas, image, grid, unit) {
    const ctx = canvas.getContext("2d"), n = grid.length, px = canvas.width / 224;
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "rgba(20, 17, 13, 0.45)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const top = Math.max(...grid.flat(), 1e-6);
    grid.forEach((row, i) => row.forEach((value, j) => {
      const alpha = Math.max(0, value) / top;
      if (alpha <= 0.02) return;
      ctx.fillStyle = `rgba(255, 107, 61, ${0.85 * alpha})`;
      ctx.fillRect((j * 16 + 8) * px, (i * 16 + 8) * px, 16 * px - 1, 16 * px - 1);
    }));
    canvas.onmousemove = (event) => {
      const rect = canvas.getBoundingClientRect();
      const x = ((event.clientX - rect.left) / rect.width) * 224, y = ((event.clientY - rect.top) / rect.height) * 224;
      const j = Math.floor((x - 8) / 16), i = Math.floor((y - 8) / 16);
      if (i < 0 || j < 0 || i >= n || j >= n) return hideTip();
      const change = -grid[i][j];
      showTip(event, `al tapar aquí: ${change >= 0 ? "+" : "−"}${number(Math.abs(change))} ${unit}`);
    };
    canvas.onmouseleave = hideTip;
  }

  function showTip(event, text) {
    const tip = $("tooltip");
    tip.textContent = text;
    tip.hidden = false;
    tip.style.left = `${event.clientX + 14}px`;
    tip.style.top = `${event.clientY + 14}px`;
  }
  function hideTip() { $("tooltip").hidden = true; }

  // example dishes, by camera
  // [source in dishes.json, tab, what the group shows, how the reading names one of its photos, how its photos are
  //  framed (step «La foto»)]
  const N5K_FRAME = "Se queda el cuadrado de 448 × 448 donde cae el plato en todas las fotos cenitales de Nutrition5k: el mismo recorte que al entrenar.";
  const GROUPS = [
    [N5K, "Nutrition5k", "Doce platos del conjunto de test, que ningún modelo vio al entrenar, ordenados por calorías.",
      "Plato de test de Nutrition5k", N5K_FRAME],
    ["difíciles", "Difíciles", "Seis platos de Nutrition5k en los que los siete modelos comparados subestiman la energía. Parte de la comida queda oculta.",
      "Plato de test de Nutrition5k, de los que fallan todos los modelos", N5K_FRAME],
    ["OmniFood8K", "Otra cámara", "Fotos cenitales de OmniFood8K, con otra escala. Prueba la selección «Otras cámaras» para ver cómo cambia la estimación.",
      "Foto de OmniFood8K, de otra cámara", "Se queda el cuadrado de 480 × 480 con el que se entrenó y evaluó OmniFood8K: la comida cabe entera en el 99,7 % de 300 escenas medidas."],
    ["NutritionVerse-Real", "De móvil", "Fotos de móvil de NutritionVerse-Real tomadas en ángulo. Prueba la selección «Otras cámaras» para comparar los modelos.",
      "Foto de móvil de NutritionVerse-Real", "No se recorta: al preparar NutritionVerse-Real, cada foto del móvil se completó con bandas negras hasta hacerla cuadrada y se redujo a 448 × 448."],
  ];

  function renderExamples() {
    const count = (source) => state.dishes.filter((d) => (d.source || N5K) === source).length;
    const groups = GROUPS.filter(([source]) => count(source));
    $("example-tabs").innerHTML = groups.map(([source, tab]) =>
      `<button type="button" data-source="${esc(source)}" aria-pressed="false">${tab}<i>${count(source)}</i></button>`).join("");
    $("example-tabs").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => showGroup(b.dataset.source)));
    const highlights = [1562774206, 1562009934, 1565894910, 1558375886, 1559846688, 1566587143]
      .map((id) => state.dishes.findIndex((dish) => dish.id === "dish_" + id)).filter((i) => i >= 0);
    $("shortcuts").innerHTML = highlights.map((i) => `<button data-dish="${i}" aria-label="Analizar ejemplo de ${number(state.dishes[i].truth.calories, 0)} kcal"><img src="/${state.dishes[i].image}" alt=""></button>`).join("");
    $("shortcuts").querySelectorAll("button").forEach((button) => button.onclick = () => analyseDish(state.dishes[button.dataset.dish]));
    if (!groups.some(([source]) => source === state.group)) state.group = groups[0]?.[0];
  }

  function showGroup(source) {
    state.group = source;
    const group = GROUPS.find((g) => g[0] === source);
    $("example-tabs").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.source === source)));
    $("example-text").textContent = group ? group[2] : "";
    $("examples").scrollTop = 0;
    $("examples").innerHTML = state.dishes.map((d, i) => ((d.source || N5K) === source ? `<button class="thumb" type="button" data-dish="${i}" aria-pressed="false" title="Analizar este plato">
        <img src="/${d.image}" alt="Plato de ejemplo" loading="lazy">
        <span class="num">${number(d.truth.calories, 0)} kcal</span><span class="num">${number(d.truth.mass, 0)} g</span></button>` : "")).join("");
    $("examples").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { $("gallery").close(); analyseDish(state.dishes[Number(b.dataset.dish)]); }));
    markThumb(state.photo && state.photo.kind === "dish" ? state.photo.dish : null);
  }

  function markThumb(dish) {
    const index = dish ? state.dishes.indexOf(dish) : -1;
    document.querySelectorAll("[data-dish]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.dish) === index)));
  }

  // the board: what it is
  function renderIdentity() {
    const id = state.info.identity || {}, v = id.versions || {}, net = id.network || {};
    const part = id.cpu_part;
    const cpu = id.cpu_name || (part ? `${part.core ? `${part.core} · ` : ""}implementador ${part.implementer}, parte ${part.part}` : null);
    const simdNames = { asimd: "NEON (asimd)", asimddp: "producto escalar de enteros (asimddp)", sve: "SVE", avx2: "AVX2", avx512f: "AVX-512", avx_vnni: "AVX-VNNI" };
    const simd = id.simd ? Object.entries(id.simd).map(([flag, has]) => `${simdNames[flag] || flag}: <b>${has ? "sí" : "no"}</b>`).join(" · ") : null;
    const port = net.port && net.port !== 80 ? `:${net.port}` : "";
    const urls = (net.addresses || []).map((a) => `http://${a.ip}${port}`).join(" · ");
    const wifi = net.access_point ? `WiFi propia «${esc(net.access_point.name)}» <small>· punto de acceso, sin internet</small>` : null;
    const rows = [
      ["Equipo", `<b>${esc(id.label || "—")}</b>${id.board ? ` <small>· se identifica como «${esc(id.board)}»</small>` : ""}`],
      ["Chip", id.compatible ? esc(id.compatible.join(" · ")) : null],
      ["Ficha", id.sheet ? esc(id.sheet) : null],
      ["CPU", cpu ? `${esc(cpu)} <small>· ${id.cores} núcleos</small>` : `${dash(id.cores)} núcleos`],
      ["Frecuencia", id.freq_MHz ? `${whole(id.freq_MHz[0])}–${whole(id.freq_MHz[1])} MHz${id.governor ? ` <small>· ${esc(id.governor)}</small>` : ""}` : null],
      ["Instrucciones", simd],
      ["Memoria", id.ram_MB ? `${whole(id.ram_MB)} MB${id.swap_MB ? ` <small>· ${whole(id.swap_MB)} MB de intercambio</small>` : ""}` : null],
      ["Disco", id.disk_GB ? `${number(id.disk_GB[1], 1)} GB libres de ${number(id.disk_GB[0], 1)}` : null],
      ["Sistema", id.os ? `${esc(id.os)} <small>· Linux ${esc(id.kernel || "")} · ${esc(id.machine || "")}</small>` : null],
      ["Ejecución", `ONNX Runtime ${esc(dash(v.onnxruntime))} en la CPU, ${dash(id.threads)} hilos, coma flotante de 32 bits`],
      ["Python", `${esc(dash(v.python))} <small>· NumPy ${esc(dash(v.numpy))} · Pillow ${esc(dash(v.pillow))} · FastAPI ${esc(dash(v.fastapi))}</small>`],
      ["Red", [wifi, urls ? esc(urls) : null].filter(Boolean).join("<br>") || null],
    ].filter(([name, value]) => value || name !== "Ficha");
    $("identity").innerHTML = `<h3><span>Qué máquina es</span><span>${esc(id.hostname || "")}</span></h3>
      <dl>${rows.map(([name, value]) => `<dt>${name}</dt><dd>${value || "—"}</dd>`).join("")}</dl>`;
  }

  // the board: what it is doing now
  async function pollBoard() {
    if (document.hidden) return;
    try {
      const response = await fetch("/api/board");
      if (!response.ok) throw new Error(response.statusText);
      state.board = await response.json();
      state.history.push({ at: Date.now(), cpu: state.board.cpu_percent, temp: (state.board.temperature || {}).cpu_C ?? (state.board.temperature || {}).max_C });
      if (state.history.length > 60) state.history.shift();
    } catch (error) {
      state.board = null;
    }
    drawVitals();
    if (!$("placa").hidden) drawBoard();
    markLoaded();
  }

  function drawVitals() {
    const b = state.board, led = $("led");
    const busy = state.busy || (b && b.server.busy);
    led.className = `led ${!b ? "off" : busy ? "busy" : "on"}`;
    $("vital-state").textContent = !b ? "sin conexión" : busy ? "analizando" : "en reposo";
    $("vitals").title = $("vital-state").textContent;
  }

  function trace(values, low, high, kind) {
    const points = values.map((v, i) => (v == null ? null : `${(values.length > 1 ? i / (values.length - 1) : 1) * 100},${40 - ((Math.min(Math.max(v, low), high) - low) / (high - low)) * 40}`)).filter(Boolean);
    return points.length > 1 ? `<polyline class="${kind}" points="${points.join(" ")}"/>` : "";
  }

  function drawBoard() {
    const b = state.board;
    if (!b) {
      $("server-state").textContent = "Sin datos en directo.";
      $("live").innerHTML = `<div class="live-title"><b>Ahora</b><span>sin respuesta del servidor</span></div>`;
      return;
    }
    const temp = b.temperature || {}, mem = b.memory_MB || {}, server = b.server || {};
    const t = temp.cpu_C ?? temp.max_C;
    const cell = (name, unit, value, under) => `<div class="cell"><span class="k">${name}<i>${unit}</i></span><span class="v">${value}</span><span class="r num">${under}</span></div>`;
    const cores = (b.cores || []).map((c, i) => `<div class="core"><span>n${i}</span><div class="bar"><i style="width:${c.percent ?? 0}%"></i></div>
        <span class="num">${dash(c.MHz, (v) => `${whole(v)} MHz`)}</span></div>`).join("");
    const used = mem.total != null && mem.available != null ? mem.total - mem.available : null;
    const mine = mem.process ?? 0, rest = used != null ? Math.max(used - mine, 0) : 0;
    const elapsed = span((Date.now() - state.history[0].at) / 1000);
    $("live").innerHTML = `
      <div class="live-title"><b>Ahora</b><span>se actualiza cada ${POLL_MS / 1000} s</span></div>
      <div class="cells">
        ${cell("Temperatura", "°C", dash(t, (v) => number(v, 1)), `<span>${temp.cpu_C != null ? "CPU, la zona más caliente" : "la zona más caliente"}</span>`)}
        ${cell("Uso de CPU", "%", dash(b.cpu_percent, (v) => number(v, 0)), `<span>carga 1 min</span><b>${dash(b.load, (v) => number(v[0], 2))}</b>`)}
        ${cell("Memoria libre", "MB", dash(mem.available, whole), `<span>de ${dash(mem.total, whole)}</span><b>${mem.total ? `${number((100 * mem.available) / mem.total, 0)} %` : "—"}</b>`)}
        ${cell("Servidor", "MB", dash(mem.process, whole), `<span>pico</span><b>${dash(mem.process_peak, whole)}</b>`)}
      </div>
      <div class="trace"><div class="live-title"><span>CPU 0–100 % (línea) · temperatura 20–90 °C (trazos)</span><span>${elapsed}</span></div>
        <svg viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true">${trace(state.history.map((h) => h.cpu), 0, 100, "cpu")}${trace(state.history.map((h) => h.temp), 20, 90, "temp")}</svg></div>
      <div class="cores">${cores}</div>
      <div><div class="membar"><i class="mine" style="width:${mem.total ? (100 * mine) / mem.total : 0}%"></i><i class="rest" style="width:${mem.total ? (100 * rest) / mem.total : 0}%"></i></div></div>
      <div class="memkey"><span><i style="background:var(--hot)"></i>este servidor <b>${dash(mem.process, whole)} MB</b></span>
        <span><i style="background:var(--muted)"></i>resto en uso <b>${used != null ? whole(rest) : "—"} MB</b></span>
        <span><i style="background:var(--line)"></i>libre <b>${dash(mem.available, whole)} MB</b></span></div>`;

    const names = (keys) => keys.map((k) => (model(k) ? esc(label(model(k))) : esc(k))).join(", ");
    const now = server.now && model(server.now.key) ? `analizando con ${esc(label(model(server.now.key)))} <small>· ${server.now.stage === "loading" ? "cargando el modelo" : "inferencia"}</small>` : server.busy ? "analizando" : "en reposo";
    const last = server.last && model(server.last.key)
      ? `${esc(label(model(server.last.key)))} · <b>${ms(server.last.ms)}</b><small>${server.last.load_ms != null ? ` · carga ${ms(server.last.load_ms)}` : ""} · hace ${span(Math.max(0, b.clock - server.last.at))}</small>` : "ninguna todavía";
    const top = state.info.identity && state.info.identity.max_models_MB;
    const zones = (temp.zones || []).map((z) => `${esc(z.name)} ${number(z.C, 1)}`).join(" · ");
    const rows = [
      ["Estado", now],
      ["En memoria", server.loaded && server.loaded.length ? `${names(server.loaded)} <small>· ${whole(server.loaded_MB)} MB de ONNX${top ? `, tope ${whole(top)}` : ""}</small>` : "ningún modelo"],
      ["Última inferencia", last],
      ["Análisis hechos", `${dash(server.analyses)} <small>· desde que arrancó el servidor, hace ${dash(server.uptime_s, span)}</small>`],
      ["Carga media", b.load ? `${b.load.map((v) => number(v, 2)).join(" · ")} <small>· 1, 5 y 15 min</small>` : null],
      ["Intercambio", mem.swap_used != null ? `${whole(mem.swap_used)} MB en uso` : null],
      ["Encendida", b.uptime_s != null ? `desde hace ${span(b.uptime_s)}` : null],
      ["Temperaturas", zones ? `${zones} <small>°C</small>` : null],
    ];
    $("server-state").innerHTML = `<h3><span>Qué está haciendo</span><span>${server.busy ? "ocupada" : "libre"}</span></h3>
      <dl>${rows.map(([name, value]) => `<dt>${name}</dt><dd>${value || "—"}</dd>`).join("")}</dl>`;
  }

  function markLoaded() {
    const server = state.board?.server || {};
    $("model-list").querySelectorAll(".model-row").forEach((row) => { row.querySelector(".ram").hidden = !(server.loaded || []).includes(row.dataset.key); });
  }

  // the board: what bench.py measured on it
  function renderBench() {
    const measured = state.info.models.filter((m) => m.bench).sort((a, b) => a.bench.latency_ms.median - b.bench.latency_ms.median);
    const device = esc(state.info.device.label);
    if (!measured.length) {
      $("bench").innerHTML = `<h3 class="sub">Banco de pruebas</h3>
        <p class="note wide-note">Este equipo no tiene medidas de <code>bench.py</code>. Las de la placa se ven en la página que sirve ella.</p>`;
      return;
    }
    const runs = measured[0].bench.latency_ms.runs, threads = measured[0].bench.threads;
    const rows = measured.map((m) => {
      const b = m.bench;
      return `<tr data-key="${m.key}"><td>${esc(label(m))}</td><td>${ms(b.latency_ms.median)}</td><td class="dim">${ms(b.latency_ms.p90)}</td>
        <td>${number(b.load_s, 1)} s</td><td>${whole(b.memory_MB.model)}</td><td class="dim">${whole(b.memory_MB.peak_process)}</td>
        <td>${number(b.test_pmae.mean, 2)}</td><td class="dim">${number(b.max_difference_vs_laptop_pct_of_mean, 4)}</td></tr>`;
    }).join("");
    const missing = state.info.models.filter((m) => !m.bench).map((m) => esc(label(m)));
    $("bench").innerHTML = `<h3 class="sub">Lo medido en ${device} con el banco de pruebas</h3>
      <p class="note wide-note">Se midieron el error en los 507 platos de test de Nutrition5k, la carga, la memoria y el tiempo por foto (mediana y percentil 90 de ${runs} repeticiones con ${threads} hilos). La última columna indica la mayor diferencia frente al portátil como porcentaje de la media.${missing.length ? ` Sin medir aquí: ${missing.length > 4 ? `${missing.length} modelos` : missing.join(", ")}.` : ""}</p>
      <div class="bench-grid">
        <div class="plot" id="plot"></div>
        <div class="table-wrap"><table class="data"><tr><th>Modelo</th><th>Por foto</th><th>p90</th><th>Carga</th><th>RAM modelo (MB)</th><th>Pico (MB)</th><th>Error test (%)</th><th>Dif. máx. (%)</th></tr>${rows}</table></div>
      </div>`;
    $("bench").querySelectorAll("tr[data-key]").forEach((row) => row.addEventListener("click", () => toggleModel(row.dataset.key)));
    drawPlot(measured);
    markBench();
  }

  // Error against time, both measured on this machine: the trade-off of the whole project in one picture.
  function drawPlot(measured) {
    const W = 520, H = 300, left = 44, right = 14, topPad = 22, bottom = 40;
    const xs = measured.map((m) => Math.log10(m.bench.latency_ms.median)), ys = measured.map((m) => m.bench.test_pmae.mean);
    const x0 = Math.floor(Math.min(...xs) * 2) / 2 - 0.1, x1 = Math.ceil(Math.max(...xs) * 2) / 2 + 0.1;
    const y0 = Math.floor(Math.min(...ys) - 0.5), y1 = Math.ceil(Math.max(...ys) + 0.5);
    const px = (v) => left + ((v - x0) / (x1 - x0)) * (W - left - right), py = (v) => topPad + ((y1 - v) / (y1 - y0)) * (H - topPad - bottom);
    const ticksX = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000].filter((v) => Math.log10(v) >= x0 && Math.log10(v) <= x1);
    const ticksY = [];
    for (let v = y0; v <= y1; v += y1 - y0 > 8 ? 2 : 1) ticksY.push(v);
    const gridX = ticksX.map((v) => `<line class="grid" x1="${px(Math.log10(v))}" y1="${topPad}" x2="${px(Math.log10(v))}" y2="${H - bottom}"/>
      <text x="${px(Math.log10(v))}" y="${H - bottom + 14}" text-anchor="middle">${v >= 1000 ? `${v / 1000} s` : `${v} ms`}</text>`).join("");
    const gridY = ticksY.map((v) => `<line class="grid" x1="${left}" y1="${py(v)}" x2="${W - right}" y2="${py(v)}"/>
      <text x="${left - 6}" y="${py(v) + 3}" text-anchor="end">${v}</text>`).join("");
    const dots = measured.map((m, i) => {
      const x = px(xs[i]), y = py(ys[i]), flip = x > W - 150;
      return `<g data-key="${m.key}"><circle cx="${x}" cy="${y}" r="5"><title>${esc(label(m))}: ${ms(m.bench.latency_ms.median)}, ${number(ys[i], 2)} %</title></circle>
        <text class="name" x="${flip ? x - 9 : x + 9}" y="${y + 3}" text-anchor="${flip ? "end" : "start"}" hidden>${esc(label(m))}</text></g>`;
    }).join("");
    $("plot").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Error en test frente a tiempo por foto de cada modelo en esta máquina">
      <text x="${left}" y="12">Error en test (%) frente a tiempo por foto en esta máquina</text>
      ${gridX}${gridY}
      <line class="axis" x1="${left}" y1="${H - bottom}" x2="${W - right}" y2="${H - bottom}"/><line class="axis" x1="${left}" y1="${topPad}" x2="${left}" y2="${H - bottom}"/>
      <text x="${(left + W - right) / 2}" y="${H - 8}" text-anchor="middle">tiempo por foto, mediana (escala logarítmica)</text>
      ${dots}</svg>`;
    $("plot").querySelectorAll("g[data-key]").forEach((g) => g.addEventListener("click", () => toggleModel(g.dataset.key)));
  }

  function markBench() {
    $("bench").querySelectorAll("tr[data-key]").forEach((row) => row.classList.toggle("on", state.selected.has(row.dataset.key)));
    $("bench").querySelectorAll("g[data-key]").forEach((g) => {
      const on = state.selected.has(g.dataset.key);
      g.querySelector("circle").classList.toggle("on", on);
      const name = g.querySelector("text");
      name.classList.toggle("on", on);
      if (on) { name.removeAttribute("hidden"); g.parentNode.appendChild(g); } else name.setAttribute("hidden", "");
    });
  }

  // limits (measured in the project)
  function renderLimits() {
    const chosen = state.info.models.filter((m) => state.selected.has(m.key));
    const best = chosen[0] || state.info.models[0];
    const others = chosen.slice(1, 4).map((m) => `${esc(label(m))}, ± ${number(m.results.test_mae.calories, 0)} kcal y ± ${number(m.results.test_mae.mass, 0)} g`).join("; ");
    const cm = state.info.crop_cm || 35;
    const items = [
      ["No clínico", "Es un prototipo de un trabajo de fin de grado y lo que da son estimaciones experimentales. No está validado clínicamente, no es un consejo dietético y no sirve para pautar dietas, en especial a personas con trastornos de la conducta alimentaria."],
      [`± ${number(best.results.test_mae.calories, 0)} kcal`, `Error típico del modelo elegido: el error absoluto medio por plato de ${esc(label(best))} en el test de Nutrition5k es de ± ${number(best.results.test_mae.calories, 0)} kcal y ± ${number(best.results.test_mae.mass, 0)} g; la mitad de los platos falla menos de ${number(best.results.test_median.calories, 0)} kcal y ${number(best.results.test_median.mass, 0)} g. Unos pocos platos concentran los errores grandes.${others ? ` Los otros elegidos: ${others}.` : ""}`],
      [`${cm} × ${cm} cm`, "Cámara fija y cenital, a la altura en que ese cuadrado llena el recorte. Una sola foto no lleva escala: el modelo estima la masa por el tamaño aparente del plato. Medido en Nutrition5k: cuando el plato se ve un 25 % más grande, DINOv2-S y MobileNetV2 predicen 1,5 veces la masa. Pruébalo con la lupa en un plato de ejemplo."],
      ["× 4", "Con fotos de móvil inclinadas y de otra cocina (NutritionVerse-Real), los modelos predicen de media una cuarta parte de la masa real. El error medio sube al 76–86 %, y no es solo la escala: también se pierde el orden de los platos."],
      ["80–85 %", "De lo que varía el error de un plato a otro depende del plato, y menos del 1 % del modelo. Los platos difíciles lo son para todos los modelos: suelen esconder parte de la comida."],
      ["12–18 %", "Con fotos cenitales de otro comedor (OmniFood8K), el error pasa de ~60 % a 12–18 % al añadirlas al entrenamiento: el modelo aprende la escala cuando la ve."],
    ];
    $("limits").innerHTML = items.map(([big, text]) => `<div class="limit"><b>${big}</b><p>${text}</p></div>`).join("");
  }
  init().catch((error) => {
    console.error(error);
    $("startup-error").hidden = false;
    $("device-label").textContent = "Sin conexión";
  });
})();
