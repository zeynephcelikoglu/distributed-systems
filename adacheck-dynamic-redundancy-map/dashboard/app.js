const $ = (selector) => document.querySelector(selector);
const form = $("#experiment");
const history = $("#history");
const policies = { static: "Sabit", static_verified: "Sabit + doğrulama", periodic: "Periyodik", adaptive: "Tetiklemeli", full: "Tam kayıt" };
const scenarios = { stable: "Sabit yerleşim", announced: "Bildirilen değişim", unannounced: "Bildirimsiz değişim" };
const number = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 2 });
const kib = (bytes) => number.format(bytes / 1024) + " KiB";
const keyOf = (row) => row.policy + "/" + row.step;
let live = null;
let saved = null;
let shownScenario = null;
let selected = null;
let lastLivePayload = null;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "İşlem tamamlanamadı.");
  return result;
}

function setNotice(message) {
  const notice = $("#notice");
  notice.hidden = !message;
  notice.textContent = message;
}

function render() {
  const run = saved || live;
  const results = run?.results || [];
  const available = [...new Set(results.map((trial) => trial.scenario))];
  if (!available.includes(shownScenario)) {
    shownScenario = available.find((scenario) => scenario !== "stable") || available[0];
  }
  const filtered = results.filter((trial) => trial.scenario === shownScenario);
  const rows = filtered.flatMap((trial) => trial.checkpoints.map((row) => ({ ...row, policy: trial.policy })));
  rows.sort((a, b) => a.step - b.step);

  const status = $("#status");
  status.textContent = { running: "Deney çalışıyor", complete: "Deney tamamlandı", failed: "Deney durdu" }[live?.status]
    || (saved ? "Kayıt görüntüleniyor" : "Yerel panel hazır");
  status.classList.toggle("failed", live?.status === "failed");
  $("#start").disabled = live?.status === "running";
  $("#run-caption").textContent = run?.id || (run ? "Canlı deney" : "Dört yerel PyTorch işçisi");
  const config = run?.config;
  if (config) {
    $("#run-caption").append(" · " + config.steps + " adım · " + config.checkpoint_every + " adımda bir kayıt");
    if (shownScenario && shownScenario !== "stable") {
      $("#run-caption").append(" · Yerleşim değişimi " + (config.change_steps || [config.change_at]).join(", ") + ". adım");
    }
  }

  const tabs = $("#scenario-tabs");
  tabs.replaceChildren();
  for (const scenario of available) {
    const button = element("button", scenarios[scenario]);
    button.type = "button";
    button.setAttribute("aria-pressed", String(scenario === shownScenario));
    button.onclick = () => {
      shownScenario = scenario;
      selected = null;
      render();
      [...tabs.children].find((tab) => tab.textContent === scenarios[scenario])?.focus();
    };
    tabs.append(button);
  }

  const failed = rows.filter((row) => row.mismatched_ranks.length > 0).length;
  $("#count").textContent = rows.length || "—";
  $("#bad").textContent = rows.length ? failed : "—";
  $("#bad").classList.toggle("error", failed > 0);
  $("#disk").textContent = rows.length ? kib(rows.reduce((sum, row) => sum + row.bytes_on_disk, 0)) : "—";
  if (!rows.some((row) => keyOf(row) === selected)) {
    const change = config?.change_steps?.[0] || config?.change_at || filtered.find((trial) => trial.layout_step)?.layout_step;
    const comparison = rows.find((row) => row.stale_map)
      || rows.find((row) => change && row.step >= change) || rows[0];
    selected = comparison ? keyOf(comparison) : null;
  }
  renderChart(rows);
  renderTable(rows);
  renderMap(rows.find((row) => keyOf(row) === selected));
  $("#profiles").textContent = filtered.length
    ? "Profilleme adımları · " + filtered.map((trial) =>
      policies[trial.policy] + " " + (trial.profiling_steps.join(", ") || "—")
      + (trial.hash_scan_steps ? " (" + trial.hash_scan_steps.length + " hash taraması)" : "")).join(" · ")
    : "";
}

function choose(row, source) {
  selected = keyOf(row);
  render();
  const controls = document.querySelectorAll(source === "chart" ? ".bar" : "td button");
  [...controls].find((button) => button.dataset.key === selected)?.focus({ preventScroll: true });
}

function renderChart(rows) {
  const chart = $("#chart");
  const legend = $("#legend");
  chart.replaceChildren();
  legend.replaceChildren();
  if (!rows.length) {
    chart.append(element("p", "Checkpoint oluştuğunda boyut karşılaştırması burada görünür.", "muted"));
    return;
  }
  const maximum = Math.max(...rows.map((row) => row.bytes_on_disk));
  const groups = Map.groupBy
    ? Map.groupBy(rows, (row) => row.step)
    : rows.reduce((index, row) => {
      if (!index.has(row.step)) index.set(row.step, []);
      index.get(row.step).push(row);
      return index;
    }, new Map());

  const grid = element("div", undefined, "chart-grid");
  for (const [step, entries] of groups) {
    const group = element("div", undefined, "bar-group");
    const bars = element("div", undefined, "bars");
    for (const row of entries) {
      const bad = row.mismatched_ranks.length > 0;
      const bar = element("button", undefined, "bar " + row.policy + (bad ? " is-error" : ""));
      bar.type = "button";
      bar.style.setProperty("--size", (row.bytes_on_disk / maximum * 100) + "%");
      bar.dataset.key = keyOf(row);
      bar.title = policies[row.policy] + " · " + step + ". adım · " + kib(row.bytes_on_disk)
        + (bad ? " · Geri yükleme hatası" : "");
      bar.setAttribute("aria-label", bar.title);
      bar.setAttribute("aria-pressed", String(keyOf(row) === selected));
      bar.onclick = () => choose(row, "chart");
      bars.append(bar);
    }
    group.append(bars, element("span", step + ". adım"));
    grid.append(group);
  }
  chart.append(grid);
  for (const policy of [...new Set(rows.map((row) => row.policy))]) {
    legend.append(element("span", policies[policy], policy));
  }
}

function renderTable(rows) {
  const body = $("#rows");
  body.replaceChildren();
  for (const row of rows) {
    const tr = element("tr", undefined, keyOf(row) === selected ? "selected" : "");
    const control = element("button", row.step);
    control.type = "button";
    control.dataset.key = keyOf(row);
    control.setAttribute("aria-label", policies[row.policy] + " " + row.step + ". adımın haritasını göster");
    control.onclick = () => choose(row, "table");
    const step = element("td");
    step.append(control);
    const mismatch = row.mismatched_ranks;
    const outcome = mismatch.length ? "Uyuşmayan işçiler " + mismatch.join(", ")
      : row.stale_map ? "Grup ayrıldı · doğru" : "Eşleşti";
    tr.append(step, element("td", policies[row.policy]), element("td", "v" + row.map_version),
      element("td", row.copies), element("td", kib(row.bytes_on_disk)),
      element("td", number.format(row.write_ms) + " ms"),
      element("td", row.validation_ms == null || ["static", "full"].includes(row.policy)
        ? "—" : number.format(row.validation_ms) + " ms"),
      element("td", row.restore_read_ms == null ? "—" : number.format(row.restore_read_ms) + " ms"),
      element("td", outcome, mismatch.length ? "error" : row.stale_map ? "fallback" : ""));
    body.append(tr);
  }
}

function renderMap(row) {
  const map = $("#replica-map");
  const caption = $("#selection-caption");
  map.replaceChildren();
  if (!row) {
    caption.textContent = "Bir checkpoint seçerek her işçinin durumunu nereden geri yüklediğini gör.";
    return;
  }
  caption.textContent = policies[row.policy] + " · " + row.step + ". adım · harita v" + row.map_version;
  if (row.stale_map) caption.append(" · Eski kopya grupları bu kayıt için ayrıldı.");
  if (row.mismatched_ranks.length) caption.append(" · Uyuşmayan işçiler: " + row.mismatched_ranks.join(", "));
  const reps = row.representatives;
  if (!reps) {
    map.append(element("p", "Bu kaydın manifesti bulunamadı.", "muted"));
    return;
  }
  const grid = element("div", undefined, "replica-grid");
  grid.setAttribute("aria-label", "Sütunlar işçileri, hücreler kayıt dosyasının sahibini gösterir");
  grid.append(element("span", "Durum", "header"));
  for (let rank = 0; rank < 4; rank++) grid.append(element("span", "İşçi " + rank, "header"));
  for (const [key, label] of [["shared", "Ortak"], ["branch", "Grup"]]) {
    grid.append(element("span", label, "header"));
    reps[key].forEach((owner, rank) => {
      const classes = owner === rank ? "owner" : key === "branch" && row.mismatched_ranks.includes(rank) ? "error-cell" : "";
      grid.append(element("span", owner === rank ? "Kendi kaydı" : "İşçi " + owner, classes));
    });
  }
  map.append(grid);
}

function updateBounds() {
  const steps = Number(form.elements.steps.value);
  const fixed = form.elements.scenario.value === "stable";
  form.elements.steps.min = fixed ? 2 : 3;
  form.elements.checkpoint_every.max = steps;
  form.elements.change_at.disabled = fixed;
}

async function refreshHistory(initial = false) {
  const choices = await api("/api/history");
  const prior = history.value;
  history.replaceChildren(new Option("Canlı deney", ""));
  for (const name of choices) history.add(new Option(name, name));
  history.value = choices.includes(prior) ? prior : "";
  if (initial && !live && choices.length) {
    history.value = choices[0];
    saved = await api("/api/trials/" + choices[0]);
  }
}

async function poll() {
  try {
    const data = await api("/api/live");
    const serial = JSON.stringify(data);
    if (serial === lastLivePayload) return;
    lastLivePayload = serial;
    const completed = live?.status !== "complete" && data.job?.status === "complete";
    live = data.job;
    const terminal = $("#console");
    terminal.textContent = data.logs.join("\n") || "Deney başlatıldığında terminal çıktısı burada görünür.";
    terminal.scrollTop = terminal.scrollHeight;
    if (completed) await refreshHistory();
    render();
  } catch {
    lastLivePayload = null;
    $("#status").textContent = "Yerel bağlantı kesildi";
  } finally {
    setTimeout(poll, live?.status === "running" ? 450 : 1100);
  }
}

form.addEventListener("input", updateBounds);
form.onsubmit = async (event) => {
  event.preventDefault();
  $("#start").disabled = true;
  setNotice("");
  const fields = new FormData(form);
  const config = {
    mode: fields.get("mode"), scenario: fields.get("scenario"),
    steps: Number(fields.get("steps")), checkpoint_every: Number(fields.get("checkpoint_every")),
    change_steps: fields.get("change_at")?.split(",").map(Number) || [],
  };
  try {
    await api("/api/run", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(config),
    });
    history.value = "";
    saved = null;
    selected = null;
    shownScenario = config.scenario === "both" ? "announced" : config.scenario;
    live = { config, status: "running", results: [] };
    render();
  } catch (error) {
    setNotice(error.message);
    $("#start").disabled = live?.status === "running";
  }
};

history.onchange = async () => {
  try {
    saved = history.value ? await api("/api/trials/" + history.value) : null;
    shownScenario = null;
    selected = null;
    setNotice("");
    render();
  } catch (error) {
    setNotice(error.message);
  }
};

api("/api/recovery").then((report) => {
  $("#recovery").textContent = report
    ? (report.fault ? ({ after: "Kayıttan sonra çıkış", during: "Yazım sırasında çıkış", corrupt: "Bozuk dosya", missing: "Eksik dosya" }[report.fault] + ". ") : "")
      + "İşçi " + report.failed_rank + ", " + report.failure_step + ". adımda durdu. "
      + "Grup " + report.restored_checkpoint_step + ". adımdaki kayıttan başladı. "
      + report.replayed_steps.join(" ve ") + ". adımlar yeniden işlendi. "
      + report.compared_at_step + ". adımda " + (report.mismatched_ranks.length
        ? "uyuşmayan işçiler " + report.mismatched_ranks.join(", ") + "."
        : "dört işçinin durumu kesintisiz eğitimle eşleşti.")
    : "Kurtarma raporu henüz yok. Çalıştırma komutu README dosyasında.";
}).catch((error) => { $("#recovery").textContent = error.message; });

updateBounds();
refreshHistory(true).then(render).catch((error) => setNotice(error.message));
poll();
