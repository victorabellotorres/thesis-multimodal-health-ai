// Demostrador: escáner, pasos de la foto, modelos, platos de prueba y límites. Habla con server.py (/api/...).
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const TARGETS = [
    ["mass", "Masa", "g"], ["calories", "Energía", "kcal"], ["fat", "Grasa", "g"], ["carb", "Carbohidratos", "g"],
    ["protein", "Proteína", "g"],
  ];
  const number = (value, digits = 1) =>
    Number(value).toLocaleString("es-ES", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const ms = (value) => (value >= 1000 ? `${number(value / 1000, 2)} s` : `${number(value, value < 10 ? 1 : 0)} ms`);
  const esc = (text) => String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  // Training data of each model (models.json "data"): the short label shown next to its name.
  const N5K = "Nutrition5k";
  const DATA_TAG = { "Nutrition5k + OmniFood8K": "+ OmniFood8K", "Nutrition5k + OmniFood8K + NV-Real": "+ Omni + NV-Real" };
  const label = (m) => (m.data && m.data !== N5K ? `${m.name} ${DATA_TAG[m.data] || m.data}` : m.name);

  const state = { info: null, dishes: [], selected: new Set(), source: null, last: null, busy: false, occTarget: "calories", occDish: null };

  init();

  async function init() {
    const [info, dishes] = await Promise.all([fetch("/api/info").then((r) => r.json()), fetch("/api/dishes").then((r) => r.json())]);
    state.info = info;
    state.dishes = dishes;
    $("device-label").textContent = `demostrador · ${info.device.label}`;
    (info.default_models || []).forEach((key) => state.selected.add(key));
    if (!state.selected.size && info.models.length) state.selected.add(info.models[0].key);
    renderSources();
    renderModelToggle();
    renderModelCards();
    renderOcclusion();
    renderDishes();
    renderLimits();
    renderSteps(null);
    $("scan").addEventListener("click", scan);
    $("file").addEventListener("change", upload);
    window.addEventListener("resize", placeFrame);
    if (info.camera) useSource("board");
    else if (canUseDeviceCamera()) useSource("device");
    else useSource(null);
  }

  // ------------------------------------------------------------------ sources and scanner frame
  function canUseDeviceCamera() { return Boolean(navigator.mediaDevices && window.isSecureContext); }

  function renderSources() {
    const options = [
      ["board", "Cámara de la placa", state.info.camera],
      ["device", "Cámara de este dispositivo", canUseDeviceCamera()],
    ];
    $("source").innerHTML = options.map(([key, label, ok]) =>
      `<button type="button" data-source="${key}" ${ok ? "" : "disabled title=\"No disponible aquí\""}>${label}</button>`).join("");
    $("source").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => useSource(b.dataset.source)));
  }

  async function useSource(source) {
    state.source = source;
    $("source").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.source === source)));
    const stream = $("stream"), video = $("video");
    stream.hidden = source !== "board";
    video.hidden = source !== "device";
    $("still").hidden = true;
    $("viewer-empty").hidden = Boolean(source);
    $("viewer").classList.remove("frozen", "still");
    if (source === "board") {
      stream.onload = placeFrame;
      stream.src = "/api/stream";
    } else stream.removeAttribute("src");
    if (source === "device") {
      try {
        video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: 1280 } });
        await video.play();
        video.onloadedmetadata = placeFrame;
      } catch (error) {
        $("viewer-empty").hidden = false;
        $("viewer-empty").textContent = "No se ha podido abrir la cámara de este dispositivo.";
      }
    } else if (video.srcObject) {
      video.srcObject.getTracks().forEach((t) => t.stop());
      video.srcObject = null;
    }
    $("scan").disabled = !source;
    $("scan").textContent = source ? "Escanear" : "Sube una foto";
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

  function placeFrame(box) {
    const media = visibleMedia(), frame = $("frame-box");
    $("frame").hidden = !media;
    if (!media) return;
    const view = $("viewer").getBoundingClientRect();
    const scale = Math.min(view.width / media.w, view.height / media.h);
    const left = (view.width - media.w * scale) / 2, top = (view.height - media.h * scale) / 2;
    const [x0, y0, side] = Array.isArray(box) ? box : squareBox(media.w, media.h, state.info.crop || {});
    Object.assign(frame.style, { left: `${left + x0 * scale}px`, top: `${top + y0 * scale}px`, width: `${side * scale}px`, height: `${side * scale}px` });
    const cm = state.info.crop_cm;
    $("frame-tag").textContent = cm ? `lo que ve el modelo · ${cm} × ${cm} cm` : "lo que ve el modelo";
  }

  function setBusy(busy) {
    state.busy = busy;
    $("viewer").classList.toggle("busy", busy);
    $("scan").disabled = busy || (!state.source && !busy);
    $("scan").textContent = busy ? "Analizando…" : state.source ? "Escanear" : "Sube una foto";
    const vit = [...state.selected].some((k) => model(k)?.kind === "vit");
    const n = vit ? 16 : 7;
    const grid = $("scan-grid");
    grid.style.gridTemplateColumns = `repeat(${n}, 1fr)`;
    grid.innerHTML = busy ? Array.from({ length: n * n }, (_, i) => `<span style="animation-delay:${((i * 37) % 97) / 80}s"></span>`).join("") : "";
  }

  function showStill(url, box) {
    const still = $("still");
    still.onload = () => placeFrame(box);
    still.src = url;
    still.hidden = false;
    $("viewer").classList.add("still");
    $("viewer").classList.remove("frozen");
    $("stream").hidden = true;
    $("video").hidden = true;
    $("viewer-empty").hidden = true;
  }

  // ------------------------------------------------------------------ scanning
  async function scan() {
    $("zoom-row").hidden = true;
    if (state.busy) return;
    if (state.source === "board") {
      setBusy(true);
      await request("/api/scan", formData());
    } else if (state.source === "device") {
      const video = $("video"), canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d").drawImage(video, 0, 0);
      showStill(canvas.toDataURL("image/jpeg", 0.9));
      setBusy(true);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
      const data = formData();
      data.append("photo", blob, "camara.jpg");
      await request("/api/analyse", data);
    }
  }

  async function upload(event) {
    $("zoom-row").hidden = true;
    const file = event.target.files[0];
    if (!file || state.busy) return;
    showStill(URL.createObjectURL(file));
    setBusy(true);
    const data = formData();
    data.append("photo", file);
    await request("/api/analyse", data);
    event.target.value = "";
  }

  // An example dish can be analysed again as if the camera were closer (server.py crops its centre).
  const ZOOMS = [[1, "como está"], [0.8, "un 25 % más cerca"], [0.65, "un 50 % más cerca"], [0.5, "el doble de cerca"]];
  async function analyseDish(dish, zoom = 1) {
    if (state.busy) return;
    state.lastDish = dish;
    document.getElementById("escaner").scrollIntoView();
    showStill(`/${dish.image}`, null);
    $("zoom-row").hidden = false;
    $("zoom").innerHTML = ZOOMS.map(([value, text]) => `<button type="button" data-zoom="${value}" aria-pressed="${value === zoom}">${text}</button>`).join("");
    $("zoom").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => analyseDish(state.lastDish, Number(b.dataset.zoom))));
    setBusy(true);
    const data = formData();
    data.append("zoom", String(zoom));
    await request(`/api/dish/${dish.id}`, data);
  }

  function formData() {
    const data = new FormData();
    data.append("models", [...state.selected].join(","));
    return data;
  }

  // server.py answers one JSON line per event: the photo, then loading / running / done for each model, then the end.
  async function request(url, data) {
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
            $("viewer").classList.add("frozen");
          } else placeFrame(result.box);
          $("results-body").innerHTML = "";
          startTimes(event.keys);
        } else if (event.stage === "end") {
          times.loaded = event.loaded;
        } else {
          updateTimes(event);
          if (event.stage === "done") {
            const { key, stage, ...entry } = event;
            result.models[key] = entry;
            renderResults(result);
            renderSteps(result);
          }
        }
      }
    } catch (error) {
      $("results-body").insertAdjacentHTML("beforeend", `<p class="small" style="color:var(--bad)">No se ha podido analizar: ${esc(error.message)}</p>`);
    } finally {
      stopTimes();
      setBusy(false);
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
    $("results-empty").hidden = true;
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
      return `<div class="lap"><div class="lap-head"><span>${esc(label(model(r.key)))}</span><span class="small muted num">${text}</span></div>
        <div class="lap-bar">${bar("load", s.load)}${bar("run", s.run)}</div>
        ${names ? `<span class="small muted">descargados para hacer sitio: ${names}</span>` : ""}</div>`;
    }).join("");
    const loaded = times.loaded ? `<p class="small muted">En memoria: ${times.loaded.map((k) => esc(label(model(k)))).join(", ")}.</p>` : "";
    $("times").hidden = false;
    $("times").innerHTML = `<div class="times-head"><span class="eyebrow">Tiempos en ${esc(state.info.device.label)}</span>
        <span class="small num">${ms(now - times.start)}</span></div>
      <div class="times-key small muted"><span><i class="load"></i>carga del modelo</span><span><i class="run"></i>inferencia</span></div>
      ${rows}${loaded}`;
  }

  // ------------------------------------------------------------------ results
  function model(key) { return state.info.models.find((m) => m.key === key); }

  function renderResults(result) {
    $("results-empty").hidden = true;
    const truth = result.truth;
    const blocks = Object.entries(result.models).map(([key, r]) => {
      const m = model(key);
      const rows = TARGETS.map(([t, label, unit]) => {
        const typical = m.results.test_mae[t];
        const error = truth ? r.values[t] - truth[t] : null;
        return `<tr class="${t === "mass" || t === "calories" ? "big" : ""}"><td>${label}</td>
          <td class="v num">${number(r.values[t])} <span class="small muted">${unit}</span></td>
          ${truth ? `<td class="t num">${number(truth[t])}</td><td class="e num">${error >= 0 ? "+" : "−"}${number(Math.abs(error))}</td>`
                  : `<td class="e">± ${number(typical)} ${unit}</td>`}</tr>`;
      }).join("");
      const head = truth ? `<tr><td></td><td class="e">modelo</td><td class="e">real</td><td class="e">error</td></tr>` : "";
      return `<div class="result-model">
        <div class="result-head"><b>${esc(label(m))}</b><span class="chip blue">${ms(r.ms)} en ${esc(state.info.device.label)}</span></div>
        <table class="values">${head}${rows}</table>
        ${truth ? "" : `<p class="small muted">± es el error medio de este modelo en los 507 platos de test de Nutrition5k.</p>`}
      </div>`;
    }).join("");
    $("results-body").innerHTML = blocks +
      `<div class="timing"><span class="chip">recorte y redimensión: ${ms(result.preprocess_ms)}</span>
        <span class="chip">foto ${result.photo_size[0]} × ${result.photo_size[1]} px</span></div>`;
  }

  // ------------------------------------------------------------------ steps of the photo
  function renderSteps(result) {
    if (!result) {
      $("steps").innerHTML = `<li class="step"><p>Escanea un plato o pulsa uno de los platos de prueba para ver aquí cada paso con tu foto.</p></li>`;
      return;
    }
    const s = result.steps, side = result.box[2], cm = state.info.crop_cm;
    const keys = Object.keys(result.models);
    const grids = keys.map((k) => {
      const m = model(k);
      return `<div class="grid-img"><figure><img src="${s.input}" alt="">${gridSvg(m.grid)}</figure>
        <span class="cap">${esc(label(m))}: ${m.grid} × ${m.grid} de ${m.cell_px} px</span></div>`;
    }).join("");
    const maps = keys.map((k) => `<div class="maps"><figure><img src="${result.models[k].map_image}" alt=""></figure>
        <span class="cap">${esc(label(model(k)))}: ${esc(model(k).map)}</span></div>`).join("");
    const first = keys[0], m0 = model(first), v0 = result.models[first].values;
    const output = TARGETS.map(([t, label, unit], i) =>
      `${label.toLowerCase()}: ${number(v0[t] / m0.scale[i], 3)} × ${number(m0.scale[i], 1)} = <b>${number(v0[t])} ${unit}</b>`).join("<br>");
    $("steps").innerHTML = `
      <li class="step"><h3>La foto</h3><figure><img src="${s.photo}" alt=""></figure>
        <p>Se queda el cuadrado del centro${cm ? `, unos ${cm} × ${cm} cm de mesa` : ""}: el encuadre de las fotos de Nutrition5k.</p></li>
      <li class="step"><h3>El recorte</h3><figure><img src="${s.crop}" alt=""></figure>
        <p>${side} × ${side} píxeles de la foto original, sin deformar.</p></li>
      <li class="step"><h3>224 × 224</h3><figure><img src="${s.input}" alt=""></figure>
        <p>Se reduce con interpolación bicúbica: 50.176 píxeles, el tamaño con el que se entrenó.</p></li>
      <li class="step"><h3>Tres canales</h3><figure><div class="channels">${s.channels.map((c) => `<img src="${c}" alt="">`).join("")}
        <span>rojo</span><span>verde</span><span>azul</span></div></figure>
        <p>(valor − media) / desviación de ImageNet. La red recibe 3 × 224 × 224 = 150.528 números.</p></li>
      <li class="step wide"><h3>Cómo la trocea</h3><div class="pair">${grids}</div>
        <p>La CNN resume zonas de 32 píxeles; el transformer, parches de 14.</p></li>
      <li class="step wide"><h3>Dónde mira</h3><div class="pair">${maps}</div>
        <p>Iluminado: lo que más pesa en su última capa. Orienta, pero no es una explicación causal.</p></li>
      <li class="step full"><h3>Cinco números</h3><div class="output">${output}</div>
        <p>${esc(m0.name)}: cada salida se multiplica por la media de entrenamiento de su objetivo.</p></li>`;
  }

  function gridSvg(n) {
    const lines = [];
    for (let i = 1; i < n; i++) {
      const p = (i / n) * 100;
      lines.push(`<line x1="${p}" y1="0" x2="${p}" y2="100"/><line x1="0" y1="${p}" x2="100" y2="${p}"/>`);
    }
    return `<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><g stroke="rgba(255,253,249,0.75)" stroke-width="0.35" vector-effect="non-scaling-stroke">${lines.join("")}</g></svg>`;
  }

  // ------------------------------------------------------------------ model cards
  function renderModelCards() {
    const chosen = state.info.models.filter((m) => state.selected.has(m.key));
    $("model-cards").innerHTML = chosen.map((m) => {
      const r = m.results, bench = m.bench;
      const typical = TARGETS.map(([t, name, unit]) => `<tr><td>${name}</td><td>${number(r.test_mae[t])} ${unit}</td><td>${number(r.test_median[t])} ${unit}</td></tr>`).join("");
      return `<article class="card model-card">
        <h3>${esc(m.name)} <span class="chip">${esc(m.family)}</span></h3>
        ${m.data !== N5K ? `<span class="chip blue">entrenado con ${esc(m.data)}</span>` : ""}
        <div class="facts">
          <div class="fact"><b class="num">${number(m.parameters_M, 1)}</b><span>millones de pesos</span></div>
          <div class="fact"><b class="num">${number(m.onnx_MB, 0)}</b><span>MB en disco</span></div>
          <div class="fact"><b class="num">${bench ? ms(bench.latency_ms.median) : "—"}</b><span>${bench ? `por foto en ${esc(state.info.device.label)}` : "sin medir en este equipo"}</span></div>
        </div>
        <ul class="how">${m.how.map((line) => `<li>${esc(line)}</li>`).join("")}</ul>
        <p class="small"><b>${number(r.test_mean, 1)} %</b> de error medio en test de Nutrition5k (${r.seeds} semilla${r.seeds > 1 ? "s" : ""}) · ${number(r.val_mean, 1)} % en validación${r.nvreal_val != null ? ` · ${number(r.nvreal_val, 1)} % en la validación de NV-Real (fotos de móvil)` : ""}.</p>
        <table class="typical"><tr><th>Error por plato (test)</th><th>medio</th><th>mediana</th></tr>${typical}</table>
      </article>`;
    }).join("");
    const rows = state.info.models.map((m) => {
      const r = m.results, bench = m.bench;
      return `<tr class="${state.selected.has(m.key) ? "on" : ""}" data-key="${m.key}"><td>${esc(m.name)}</td><td>${esc(m.family)}</td>
        <td>${esc(m.data === N5K ? "Nutrition5k" : DATA_TAG[m.data] || m.data)}</td><td class="n">${number(m.parameters_M, 1)}</td>
        <td class="n">${number(m.onnx_MB, 0)}</td><td class="n">${bench ? ms(bench.latency_ms.median) : "—"}</td>
        <td class="n">${number(r.test_mean, 1)}</td><td class="n">${r.nvreal_val != null ? number(r.nvreal_val, 1) : "—"}</td></tr>`;
    }).join("");
    $("model-table").innerHTML = `<table class="all-models"><tr><th>Modelo</th><th>Tipo</th><th>Datos</th><th class="n">Pesos (M)</th>
      <th class="n">MB</th><th class="n">Por foto</th><th class="n">Error test N5k (%)</th><th class="n">Error NV-Real val (%)</th></tr>${rows}</table>`;
    $("model-table").querySelectorAll("tr[data-key]").forEach((row) => row.addEventListener("click", () => toggleModel(row.dataset.key)));
  }

  // ------------------------------------------------------------------ occlusion maps
  function renderOcclusion() {
    const targets = [["calories", "Energía"], ["mass", "Masa"]];
    $("occlusion-target").innerHTML = targets.map(([t, label]) => `<button type="button" data-t="${t}">${label}</button>`).join("");
    $("occlusion-target").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { state.occTarget = b.dataset.t; drawOcclusion(); }));
    const dishes = state.dishes.filter((d) => d.occlusion && Object.keys(d.occlusion).length);
    state.occDish = dishes[Math.floor(dishes.length / 2)] || null;
    $("occlusion-dishes").innerHTML = dishes.map((d) => `<button type="button" data-id="${d.id}" title="${number(d.truth.calories, 0)} kcal"><img src="/${d.image}" alt=""></button>`).join("");
    $("occlusion-dishes").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      state.occDish = state.dishes.find((d) => d.id === b.dataset.id);
      drawOcclusion();
    }));
    drawOcclusion();
  }

  function drawOcclusion() {
    const dish = state.occDish;
    if (!dish) return;
    $("occlusion-target").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.t === state.occTarget)));
    $("occlusion-dishes").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === dish.id)));
    const unit = state.occTarget === "mass" ? "g" : "kcal";
    const keys = state.info.models.map((m) => m.key).filter((k) => state.selected.has(k) && dish.occlusion[k]);
    $("occlusion-maps").innerHTML = keys.map((k) => `<figure><canvas data-key="${k}" width="448" height="448"></canvas>
      <figcaption><span>${esc(label(model(k)))}</span><span class="muted num">${number(dish.laptop[k][state.occTarget], 0)} ${unit} · real ${number(dish.truth[state.occTarget], 0)}</span></figcaption></figure>`).join("");
    const image = new Image();
    image.onload = () => $("occlusion-maps").querySelectorAll("canvas").forEach((canvas) => paintOcclusion(canvas, image, dish.occlusion[canvas.dataset.key][state.occTarget], unit));
    image.src = `/${dish.image}`;
  }

  // 13 × 13 positions of a 32 px square with stride 16 on the 224 input: each value is drawn on the 16 px centre.
  function paintOcclusion(canvas, image, grid, unit) {
    const ctx = canvas.getContext("2d"), n = grid.length, px = canvas.width / 224;
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "rgba(15, 35, 64, 0.35)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const top = Math.max(...grid.flat(), 1e-6);
    grid.forEach((row, i) => row.forEach((value, j) => {
      const alpha = Math.max(0, value) / top;
      if (alpha <= 0.02) return;
      ctx.fillStyle = `rgba(31, 63, 114, ${0.85 * alpha})`;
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

  // ------------------------------------------------------------------ example dishes
  // Examples beyond the 12 test dishes (export_models.py --other-examples), each group with what it shows.
  const DISH_GROUPS = [
    ["difíciles", "dificiles", "Los que fallan <em>todos los modelos</em>",
      "Platos de test que están entre los peores de los siete modelos comparados. En todos se quedan cortos: lo que más calorías aporta, carne o pizza, queda tapado por las hojas o no se distingue. Un modelo más grande no lo arregla, porque la foto no lo enseña."],
    ["OmniFood8K", "otras-camaras", "Otra cámara: <em>OmniFood8K</em>",
      "Platos de otra cocina y otra cámara, con el plato más pequeño dentro del encuadre. Las raciones pesan lo mismo que en Nutrition5k, pero los modelos entrenados solo con Nutrition5k predicen la mitad de la masa. Compara con un modelo «+ OmniFood8K»."],
    ["NutritionVerse-Real", "fotos-movil", "Fotos de móvil: <em>NutritionVerse-Real</em>",
      "Fotos inclinadas hechas con un móvil. Los modelos de Nutrition5k fallan aquí más que predecir siempre lo mismo. Los entrenados también con estas fotos («+ Omni + NV-Real») aciertan."],
  ];
  const dishCard = (d, i) => `<button class="card dish" type="button" data-i="${i}">
      <img src="/${d.image}" alt="Plato de ejemplo ${i + 1}" loading="lazy">
      <span class="row"><span>energía</span><b>${number(d.truth.calories, 0)} kcal</b></span>
      <span class="row"><span>masa</span><b>${number(d.truth.mass, 0)} g</b></span></button>`;
  function renderDishes() {
    const cards = (source) => state.dishes.map((d, i) => ((d.source || N5K) === source ? dishCard(d, i) : "")).join("");
    $("dishes").innerHTML = cards(N5K);
    $("dish-groups").innerHTML = DISH_GROUPS.map(([source, id, title, text]) => (cards(source) ? `<div class="dish-group" id="${id}">
      <h3>${title}</h3><p class="small muted">${text}</p><div class="dishes">${cards(source)}</div></div>` : "")).join("");
    document.querySelectorAll("#dishes button, #dish-groups button").forEach((b) => b.addEventListener("click", () => analyseDish(state.dishes[Number(b.dataset.i)])));
  }

  function renderModelToggle() {
    const groups = [...new Set(state.info.models.map((m) => m.data || N5K))];
    $("model-toggle").innerHTML = groups.map((group) => `<div class="toggle-group"><span class="eyebrow">${esc(group === N5K ? "Nutrition5k" : DATA_TAG[group] || group)}</span>
      <div class="toggle-row">${state.info.models.filter((m) => (m.data || N5K) === group).map((m) =>
        `<button type="button" data-key="${m.key}" title="${esc(m.family)}${m.bench ? ` · ${ms(m.bench.latency_ms.median)}` : ""}">${esc(m.name)}</button>`).join("")}</div></div>`).join("");
    $("model-toggle").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => toggleModel(b.dataset.key)));
    syncToggle();
  }

  function toggleModel(key) {
    if (state.selected.has(key) && state.selected.size > 1) state.selected.delete(key);
    else state.selected.add(key);
    syncToggle();
    renderModelCards();
    drawOcclusion();
  }

  function syncToggle() {
    $("model-toggle").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(state.selected.has(b.dataset.key))));
  }

  // ------------------------------------------------------------------ limits (measured in the project)
  function renderLimits() {
    const best = state.info.models.find((m) => m.key === "dinov2_s") || state.info.models[0];
    const cm = state.info.crop_cm || 35;
    const items = [
      [`${cm} × ${cm} cm`, "Cámara fija y cenital, a la altura en que ese cuadrado llena el recorte. Una sola foto no lleva escala: el modelo estima la masa por el tamaño aparente del plato. Medido en Nutrition5k: con la cámara un 25 % más cerca predice 1,5 veces la masa. Pruébalo con «Acercar la cámara» en un plato de prueba."],
      ["× 4", "Con fotos de móvil inclinadas y de otra cocina (NutritionVerse-Real), los modelos predicen de media una cuarta parte de la masa real. El error medio sube al 76–86 %, y no es solo la escala: también se pierde el orden de los platos."],
      ["80–85 %", "De lo que varía el error de un plato a otro depende del plato, y menos del 1 % del modelo. Los platos difíciles lo son para todos los modelos: suelen esconder parte de la comida."],
      ["12–18 %", "Con fotos cenitales de otro comedor (OmniFood8K), el error pasa de ~60 % a 12–18 % al añadirlas al entrenamiento: el modelo aprende la escala cuando la ve."],
      ["No clínico", "Es un prototipo de un trabajo de fin de grado: no está validado clínicamente y no sirve para pautar dietas, en especial a personas con trastornos de la conducta alimentaria."],
      [`± ${number(best.results.test_mae.calories, 0)} kcal`, `Error medio por plato de ${best.name} en test; la mitad de los platos falla menos de ${number(best.results.test_median.calories, 0)} kcal y ${number(best.results.test_median.mass, 0)} g. Unos pocos platos concentran los errores grandes.`],
    ];
    $("limits").innerHTML = items.map(([big, text]) => `<div class="card limit"><b>${big}</b><p>${text}</p></div>`).join("");
  }
})();
