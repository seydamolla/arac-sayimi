"use strict";

const get = (id) => document.getElementById(id);
const player = get("scene-video");
const dialog = get("upload-dialog");
const form = get("upload-form");
const number = new Intl.NumberFormat("tr-TR", {maximumFractionDigits: 2});
const labels = new Map([
  ["otomobil", ["Otomobil", "car"]],
  ["kamyon", ["Kamyon", "truck"]],
  ["bisiklet", ["Bisiklet", "bike"]],
  ["e-scooter", ["E-scooter", "scooter"]],
]);
let currentScene = null;
let activeCount = -1;
let classCounts = new Map();
let eventRows = [];
let emptyEvents;
let online = false;
let busy = false;
let previewUrl = "";
let lineEdited = false;

function element(tag, name, content) {
  const child = document.createElement(tag);
  if (name) child.className = name;
  if (content !== undefined) child.textContent = content;
  return child;
}

function updatePlaybackCount(second, started = true) {
  if (!currentScene) return;
  const events = currentScene.events;
  let count = 0;
  if (started) {
    while (count < events.length && events[count].second <= second + 0.0005) count++;
  }
  if (count === activeCount) return;
  activeCount = count;
  const counts = new Map();
  for (const event of events.slice(0, count)) {
    counts.set(event.category, (counts.get(event.category) ?? 0) + 1);
  }
  get("actual").textContent = count;
  for (const [key, value] of classCounts) value.textContent = counts.get(key) ?? 0;
  eventRows.forEach((row, index) => { row.hidden = index >= count; });
  emptyEvents.hidden = count > 0;
}

function showScene(scene) {
  currentScene = {...scene, events: [...scene.events].sort((a, b) => a.second - b.second)};
  activeCount = -1;
  get("traffic-preview").pause();
  get("no-video").hidden = true;
  get("result-section").hidden = false;
  get("scene-title").textContent = scene.title;
  get("scene-type").textContent = scene.kind;
  get("scene-model").textContent = scene.model;
  get("scene-line").hidden = scene.visible === true;
  if (scene.line) {
    const horizontal = scene.line[1] === scene.line[3];
    const position = scene.line[horizontal ? 1 : 0];
    get("scene-line-label").textContent =
      (scene.automaticLine ? "Otomatik çizgi" : "Sayım çizgisi")
      + " · " + (horizontal ? "Yatay" : "Dikey") + " %" + Math.round(position * 100);
  } else {
    get("scene-line-label").textContent = "Sayım çizgisi";
  }
  get("results-heading").textContent = scene.visible ? "Araç sayımı" : "Geçiş özeti";
  get("event-heading").textContent = scene.visible ? "Sayılan araçlar" : "Çizgi geçişleri";
  const status = get("result-status");
  status.textContent = scene.actual === 0 && !scene.experimental
    ? (scene.visible ? "Model bu videoda sayılacak bir araç tespit edemedi." : "Sayım çizgisinde geçiş kaydedilmedi. Çizginin yönünü ve konumunu kontrol et.")
    : (scene.experimental ? "Karma sayım deneysel." : "");
  status.hidden = !status.textContent;
  if (scene.poster) player.poster = scene.poster;
  else player.removeAttribute("poster");
  player.src = scene.video;
  player.load();
  const classes = get("classes");
  const counts = {...scene.counts};
  classes.replaceChildren();
  classCounts = new Map();
  for (const [key, [label, icon]] of labels) {
    const row = element("div", "class-row");
    const name = element("dt");
    name.append(element("i", "class-icon " + icon), document.createTextNode(label));
    const value = element("dd", "", key in counts ? 0 : "—");
    if (!(key in counts)) value.title = "Bu sınıf seçili sayım modunda kapalı";
    if (key in counts) classCounts.set(key, value);
    row.append(name, value);
    classes.append(row);
    delete counts[key];
  }
  for (const [key, count] of Object.entries(counts)) {
    if (count) {
      const row = element("div");
      const value = element("dd", "", 0);
      classCounts.set(key, value);
      row.append(element("dt", "", key.charAt(0).toLocaleUpperCase("tr-TR") + key.slice(1)), value);
      classes.append(row);
    }
  }
  const events = get("events");
  events.replaceChildren();
  eventRows = [];
  for (const event of currentScene.events) {
    const button = element("button", "event");
    button.type = "button";
    button.append(
      element("time", "", number.format(event.second) + " sn"),
      element("span", "", labels.get(event.category)?.[0] || event.category),
      element("small", "", "ID " + event.id),
    );
    button.addEventListener("click", () => {
      if (!Number.isFinite(player.duration)) return;
      player.currentTime = Math.max(0, event.second - 0.32);
      player.play().catch(() => {});
    });
    events.append(button);
    eventRows.push(button);
  }
  emptyEvents = element("p", "empty", currentScene.events.length
    ? "Kayıtlar video oynadıkça burada görünecek."
    : "Analizde sayım kaydı oluşmadı.");
  events.append(emptyEvents);
  updatePlaybackCount(0, false);
  get("downloads").hidden = !scene.csv;
  if (scene.csv) {
    get("csv-link").href = scene.csv;
    get("video-link").href = scene.video;
  }
  get("raw-link").hidden = !scene.raw;
  if (scene.raw) get("raw-link").href = scene.raw;
  const source = get("source");
  source.replaceChildren();
  if (scene.source) {
    const link = element("a", "", scene.source.name);
    link.href = scene.source.url;
    link.target = "_blank";
    link.rel = "noreferrer";
    source.append(link);
  } else {
    source.textContent = "Bu bilgisayarda işlenen video";
  }
}

for (const event of ["play", "seeked", "ended"]) {
  player.addEventListener(event, () => {
    updatePlaybackCount(player.currentTime, event !== "seeked" || player.currentTime > 0);
  });
}
if (typeof player.requestVideoFrameCallback === "function") {
  const onFrame = (_now, frame) => {
    updatePlaybackCount(frame.mediaTime, !player.paused || player.currentTime > 0);
    player.requestVideoFrameCallback(onFrame);
  };
  player.requestVideoFrameCallback(onFrame);
} else {
  player.addEventListener("timeupdate", () => {
    updatePlaybackCount(player.currentTime, !player.paused || player.currentTime > 0);
  });
}

function updateLine() {
  const hasLine = get("method").value === "line";
  get("line-placement-field").hidden = !hasLine;
  get("line-controls").hidden = !hasLine || get("line-placement").value !== "manual";
  const value = get("position").value;
  const horizontal = get("orientation").value === "horizontal";
  get("position-value").textContent = "%" + value;
  const line = get("preview-line");
  line.hidden = !hasLine;
  line.style.top = horizontal ? value + "%" : "6%";
  line.style.left = horizontal ? "8%" : value + "%";
  line.style.width = horizontal ? "84%" : "2px";
  line.style.height = horizontal ? "2px" : "84%";
}

for (const [id, event] of [["orientation", "change"], ["position", "input"]]) {
  get(id).addEventListener(event, () => {
    lineEdited = true;
    updateLine();
  });
}
get("method").addEventListener("change", updateLine);
get("line-placement").addEventListener("change", () => {
  if (get("line-placement").value === "auto") {
    lineEdited = false;
    setDefaultLine();
  } else {
    updateLine();
  }
});
updateLine();
const uploadPreview = get("preview-video");
function setDefaultLine() {
  const traffic = ["traffic", "mixed"].includes(get("mode").value);
  const portrait = previewUrl && uploadPreview.videoHeight > uploadPreview.videoWidth;
  const horizontal = traffic && !portrait;
  get("orientation").value = horizontal ? "horizontal" : "vertical";
  get("position").value = horizontal ? "58" : "50";
  updateLine();
}
get("mode").addEventListener("change", () => {
  lineEdited = false;
  setDefaultLine();
});
uploadPreview.addEventListener("loadedmetadata", () => {
  if (!lineEdited) setDefaultLine();
});
get("file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = file ? URL.createObjectURL(file) : "";
  lineEdited = false;
  get("upload-preview").hidden = !file;
  if (file) uploadPreview.src = previewUrl;
  else uploadPreview.removeAttribute("src");
  setDefaultLine();
});
function openUpload() {
  player.pause();
  showConnection();
  dialog.showModal();
  void checkConnection();
}
get("open-upload").addEventListener("click", openUpload);
get("hero-upload").addEventListener("click", openUpload);
const trafficPreview = get("traffic-preview");
trafficPreview.defaultPlaybackRate = 0.25;
trafficPreview.playbackRate = trafficPreview.defaultPlaybackRate;
const previewToggle = get("toggle-traffic-preview");
function syncPreviewButton() {
  previewToggle.setAttribute("aria-label", trafficPreview.paused
    ? "Örnek videoyu oynat" : "Örnek videoyu duraklat");
  previewToggle.firstElementChild.textContent = trafficPreview.paused ? "▶" : "Ⅱ";
}
for (const event of ["play", "pause"]) {
  trafficPreview.addEventListener(event, syncPreviewButton);
}
syncPreviewButton();
previewToggle.addEventListener("click", () => {
  if (trafficPreview.paused) {
    trafficPreview.play().catch(() => {});
  } else {
    trafficPreview.pause();
  }
});
get("close-upload").addEventListener("click", () => dialog.close());
get("retry-connection").addEventListener("click", () => void checkConnection());

function message(text, failed = false) {
  const output = get("job-status");
  output.textContent = text;
  output.classList.toggle("error", failed);
}

function showProgress(frame, total) {
  const bar = get("job-progress");
  if (Number.isInteger(frame) && Number.isInteger(total) && total > 0) {
    bar.max = total;
    bar.value = Math.min(frame, total);
    bar.hidden = false;
  } else {
    bar.hidden = true;
  }
}

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    setConnection(false);
    throw new Error("Yerel sayım servisine ulaşılamadı. Siteyi Başlat dosyasını yeniden aç.");
  }
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(result.error || "Yerel analiz başlatılamadı.");
  return result;
}

function showConnection() {
  const service = get("service");
  service.classList.toggle("online", online);
  service.lastChild.textContent = online ? "Yerel analiz hazır" : "Yerel analiz kapalı";
  get("offline-note").hidden = online;
  get("upload-controls").hidden = location.protocol === "file:";
  get("submit-upload").disabled = busy || !online;
}

function setConnection(ready) {
  online = ready;
  showConnection();
}

async function checkConnection() {
  if (location.protocol === "file:") return false;
  try {
    const { ready } = await request("api/health", {cache: "no-store", signal: AbortSignal.timeout(4000)});
    setConnection(ready === true);
  } catch {
    setConnection(false);
  }
  return online;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || !online) return;
  const file = get("file").files[0];
  if (!file) return;
  if (file.size > 125 * 1024 * 1024) {
    message("125 MB veya daha küçük bir video seç.", true);
    return;
  }
  busy = true;
  showConnection();
  showProgress();
  message("Video hazırlanıyor…");
  try {
    if (!await checkConnection()) {
      throw new Error("Önce yerel sayım servisini aç. Seçtiğin video burada kalır.");
    }
    const { id } = await request("api/jobs", {method: "POST", body: new FormData(form)});
    for (;;) {
      const job = await request("api/jobs/" + id);
      if (job.state === "error") throw new Error(job.error);
      if (job.state === "complete") {
        showScene(job.scene);
        if (dialog.open) dialog.close();
        message("Sonuç panelde açıldı.");
        break;
      }
      message(job.status);
      showProgress(job.frame, job.total_frames);
      await new Promise((resolve) => setTimeout(resolve, 1200));
    }
  } catch (error) {
    message(error.message || "Analiz sırasında hata oluştu.", true);
  } finally {
    busy = false;
    showProgress();
    showConnection();
  }
});

showConnection();
void checkConnection();
if (location.protocol !== "file:") setInterval(() => void checkConnection(), 10000);
updateLine();
