const $ = (id) => document.getElementById(id);
const KEY = location.hash.slice(1);
const RATE = 24000;
const LANGUAGES = {
  en: "English (US)", "en-GB": "English (UK)", fr: "French", de: "German", es: "Spanish",
  pt: "Portuguese", it: "Italian", ko: "Korean", zh: "Chinese", ja: "Japanese",
};
const FEMALE = new Set("amelia lena lucia carmen camille chloe giulia haruka minji beatriz mei".split(" "));
// What to read aloud for a clone: about 6 seconds each
const LINES = {
  en: "The morning train was late again, so I bought a coffee and watched the rain fall on the platform.",
  fr: "Le train du matin était encore en retard, alors j'ai pris un café en regardant tomber la pluie.",
  de: "Der Zug hatte heute Morgen wieder Verspätung, also trank ich einen Kaffee und sah dem Regen zu.",
  es: "El tren de la mañana llegó tarde otra vez, así que pedí un café y me quedé mirando la lluvia.",
  pt: "O trem da manhã atrasou de novo, então comprei um café e fiquei olhando a chuva cair.",
  it: "Il treno del mattino era di nuovo in ritardo, così ho preso un caffè e ho guardato la pioggia.",
};
const base = (language) => language.split("-")[0];

// Settings, kept in this window only
const saved = (() => { try { return JSON.parse(localStorage.studio || "{}"); } catch { return {}; } })();
function remember(changes) {
  Object.assign(saved, changes);
  try { localStorage.studio = JSON.stringify(saved); } catch { /* it works without */ }
}

async function ask(name, body, signal) {
  const answer = await fetch(`/api/${name}`, {
    method: body ? "POST" : "GET", headers: { "X-Key": KEY }, body: body && JSON.stringify(body), signal,
  });
  if (!answer.ok) {
    const { error } = await answer.json().catch(() => ({}));
    throw new Error(error || "This window has lost the app. Close it and start NeuTTS Studio again.");
  }
  return answer;
}

let messageTimer;
function say(text, bad = false) {
  $("message").textContent = text;
  $("message").classList.toggle("bad", bad);
  $("message").hidden = false;
  clearTimeout(messageTimer);
  messageTimer = setTimeout(() => ($("message").hidden = true), bad ? 9000 : 5000);
}

/* The player: audio is scheduled piece by piece as it comes, and kept, to jump back into. */
class Player {
  constructor() { this.reset(); }
  reset() {
    this.sources?.forEach((s) => { s.onended = null; s.stop(); });
    this.sources = new Set();
    this.pieces = [];     // Int16Array or Float32Array, one after another
    this.played = [];     // when each piece plays: {at: context time, from, to: seconds of the take}
    this.length = 0;      // seconds
    this.words = [];
    this.peaks = [];
    this.complete = false;
    this.stopped = false;
    this.nextAt = 0;
  }
  open() {
    this.context ??= new AudioContext({ sampleRate: RATE });
    if (this.context.state === "suspended") this.context.resume();
  }
  add(samples) {
    this.pieces.push(samples);
    const step = RATE / 50, whole = samples instanceof Int16Array ? 32768 : 1;
    for (let i = 0; i < samples.length; i += step) {
      let top = 0;
      for (let j = i; j < Math.min(i + step, samples.length); j += 4) top = Math.max(top, Math.abs(samples[j]));
      this.peaks.push([this.length + i / RATE, top / whole]);
    }
    this.schedule(samples, this.length);
    this.length += samples.length / RATE;
  }
  schedule(samples, from) {
    if (!samples.length) return;
    const buffer = this.context.createBuffer(1, samples.length, RATE);
    const channel = buffer.getChannelData(0);
    if (samples instanceof Int16Array) for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;
    else channel.set(samples);
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    const now = this.context.currentTime;
    if (this.nextAt < now + 0.005) this.nextAt = now + 0.04;
    source.start(this.nextAt);
    source.onended = () => this.sources.delete(source);
    this.sources.add(source);
    this.played.push({ at: this.nextAt, from, to: from + buffer.duration });
    this.nextAt += buffer.duration;
  }
  jump(seconds) {
    this.sources.forEach((s) => { s.onended = null; s.stop(); });
    this.sources.clear();
    this.played = [];
    this.nextAt = 0;
    this.stopped = false;
    this.open();
    const all = new Float32Array(this.pieces.reduce((n, p) => n + p.length, 0));
    let n = 0;
    for (const p of this.pieces) {
      if (p instanceof Int16Array) for (let i = 0; i < p.length; i++) all[n + i] = p[i] / 32768;
      else all.set(p, n);
      n += p.length;
    }
    this.pieces = [all];
    this.schedule(all.subarray(Math.floor(seconds * RATE)), seconds);
  }
  get time() {
    if (!this.played.length) return 0;
    const now = this.context.currentTime - (this.context.outputLatency || 0);
    let last = this.played[0];
    for (let i = this.played.length - 1; i >= 0; i--) if (this.played[i].at <= now) { last = this.played[i]; break; }
    return Math.min(Math.max(last.from, last.from + now - last.at), last.to);
  }
  get finished() { return this.complete && (!this.played.length || this.time >= this.length - 0.01); }
}

const player = new Player();
let voices = [], ready = false, running = null, playing = false, japanese = false, cloning = false;

/* Marks behind the text: the word that is spoken now, and what was said before it. */
let markedText = "", lastMark = "";
function mark() {
  const text = $("script").value;
  let html = "", id = "";
  if (playing && player.words.length && text === markedText) {
    const t = player.time;
    let now = null;
    for (const w of player.words) { if (w.start <= t) now = w; else break; }
    if (now) {
      const first = player.words[0].from, on = t < now.end + 0.15;
      id = `${first} ${now.from} ${now.to} ${on}`;
      if (id === lastMark) return;
      html = escape(text.slice(0, first)) + `<span class="said">${escape(text.slice(first, now.from))}</span>` +
        `<span class="${on ? "now" : "said"}">${escape(text.slice(now.from, now.to))}</span>` + escape(text.slice(now.to));
    }
  }
  if (id === lastMark) return;
  lastMark = id;
  $("marks").innerHTML = html + "\n";
  follow();
}
const escape = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
function follow() {
  const now = $("marks").querySelector(".now"), box = $("script");
  if (now && !$("live").checked) {
    const y = now.offsetTop - box.scrollTop;
    if (y < 20 || y > box.clientHeight - 110) box.scrollTop = now.offsetTop - box.clientHeight / 3;
  }
  $("marks").scrollTop = box.scrollTop;
}

function draw() {
  const canvas = $("wave"), scale = devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * scale)) { canvas.width = Math.round(w * scale); canvas.height = Math.round(h * scale); }
  const g = canvas.getContext("2d");
  g.setTransform(scale, 0, 0, scale, 0, 0);
  g.clearRect(0, 0, w, h);
  const bars = Math.floor(w / 5), t = player.time;
  const span = Math.max(player.length, player.complete ? 0.1 : 8);
  const tops = new Float32Array(bars);
  for (const [at, top] of player.peaks) { const i = Math.min(bars - 1, Math.floor((at / span) * bars)); tops[i] = Math.max(tops[i], top); }
  for (let i = 0; i < bars; i++) {
    const at = (i / bars) * span, height = Math.max(2, Math.sqrt(tops[i]) * h * 0.95);
    g.fillStyle = at < player.length ? (at <= t && t > 0 ? "#ffc83d" : "#8f95d6") : "#3e4181";
    g.fillRect(i * 5, (h - height) / 2, 3, height);
  }
}
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function frame() {
  if (playing && player.finished) { playing = false; buttons(); }
  mark();
  draw();
  $("time").textContent = player.length ? `${clock(player.time)} / ${clock(player.length)}` : "0:00";
  requestAnimationFrame(frame);
}

function selection() {
  const box = $("script");
  const { selectionStart: a, selectionEnd: b, value } = box;
  return /[\p{L}\p{N}]/u.test(value.slice(a, b)) ? [a, b] : null;
}
function buttons() {
  const busy = playing || running;
  $("speak").textContent = busy ? "Stop" : selection() ? "Speak selection" : "Speak";
  $("speak").classList.toggle("stop", !!busy);
  $("speak").disabled = !ready || (!busy && !$("script").value.trim());
  $("hold").disabled = !player.length;
  const held = !playing || player.context?.state === "suspended";
  $("hold").classList.toggle("held", held);
  $("hold").setAttribute("aria-label", held ? "Play" : "Pause");
  const n = $("script").value.trim().split(/\s+/).filter(Boolean).length;
  $("count").textContent = n ? `${n} word${n === 1 ? "" : "s"}` : "";
}

/* Speech */
function voice() { return voices.find((v) => v.id === saved.voices?.[base($("language").value)]) || shown()[0]; }

async function generate(text, offset, { keep, append = false }) {
  const abort = new AbortController();
  const asked = performance.now();
  if (!append || player.finished || !player.length) { player.reset(); $("first").textContent = ""; }
  player.complete = false;
  player.open();
  markedText = $("script").value;
  running = abort;
  playing = true;
  buttons();
  const start = player.length;
  try {
    const answer = await ask("speak", {
      text, speaker: voice().id, language: $("language").value, pause: Number($("pause").value), keep,
    }, abort.signal);
    for await (const [kind, bytes] of frames(answer.body.getReader())) {
      if (abort.signal.aborted) break;
      if (kind === 0) {
        const samples = new Int16Array(bytes.buffer);
        if (samples.length && player.length === start) {
          $("first").textContent = `First sound ${((performance.now() - asked) / 1000).toFixed(2)} s`;
        }
        player.add(samples);
        if ($("hold").disabled) buttons();
        continue;
      }
      const { kind: what, value } = JSON.parse(new TextDecoder().decode(bytes));
      if (what === "words") {
        for (const w of value) player.words.push({ start: w.start + start, end: w.end + start, from: w.from + offset, to: w.to + offset });
      } else if (what === "error") throw new Error(value);
      else if (value.take) { takes.unshift(value.take); listTakes(); }
    }
  } catch (error) {
    if (!abort.signal.aborted) say(error.message, true);
  } finally {
    if (running === abort) {
      running = null;
      player.complete = true;
      if (!player.length) playing = false;
      buttons();
    }
  }
}
async function* frames(reader) {
  let have = new Uint8Array(0);
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    const joined = new Uint8Array(have.length + value.length);
    joined.set(have); joined.set(value, have.length);
    have = joined;
    while (have.length >= 5) {
      const size = new DataView(have.buffer, have.byteOffset).getUint32(1, true);
      if (have.length < 5 + size) break;
      yield [have[0], have.slice(5, 5 + size)];
      have = have.slice(5 + size);
    }
  }
}
function stop() {
  running?.abort();
  running = null;
  queue.length = 0;
  player.reset();
  player.complete = true;
  playing = false;
  buttons();
}
function speak() {
  if (playing || running) return stop();
  if ($("speak").disabled) return;
  const [a, b] = selection() || [0, $("script").value.length];
  generate($("script").value.slice(a, b), a, { keep: true });
}

/* Speak while I type: each finished sentence goes to a queue. These aren't saved. */
const queue = [];
let spokenTo = 0, before = "";
async function live() {
  const text = $("script").value;
  let same = 0;
  while (same < before.length && same < text.length && before[same] === text[same]) same++;
  if (same < spokenTo) spokenTo = same;  // edited what was said already: go on from there
  before = text;
  const end = $("script").selectionEnd;
  const sentences = text.slice(spokenTo, end).matchAll(/[^\n]*?(?:[.!?…]+["'”’)]*(?=\s)|[。！？]+|(?=\n))/g);
  let to = 0;
  for (const m of sentences) {
    if (/[\p{L}\p{N}]/u.test(m[0])) queue.push([m[0], spokenTo + m.index]);
    to = Math.max(to, m.index + m[0].length);
  }
  spokenTo += to;
  if (running || !queue.length) return;
  while (queue.length) {
    const [sentence, offset] = queue.shift();
    await generate(sentence, offset, { keep: false, append: true });
  }
}

/* Bringing in a file */
async function bringIn(file) {
  if (!file) return;
  if (!/\.(md|markdown|txt)$/i.test(file.name)) return say("Choose a Markdown (.md) or text (.txt) file.", true);
  if ($("script").value.trim() && !confirm(`Replace the script on the page with "${file.name}"?`)) return;
  try {
    const { text } = await (await ask("import", { name: file.name, text: await file.text() })).json();
    if (playing || running) stop();
    $("script").value = before = text;
    spokenTo = text.length;
    $("script").setSelectionRange(0, 0);
    $("script").scrollTop = 0;
    remember({ script: text });
    buttons();
    say(`Imported ${file.name}.`);
  } catch (error) { say(error.message, true); }
}

/* Voices */
function shown() { return voices.filter((v) => base(v.language) === base($("language").value) || v.mine); }
function button(label, className, onclick) {
  const b = document.createElement("button");
  b.type = "button"; b.className = className; b.textContent = label; b.onclick = onclick;
  return b;
}
function listVoices() {
  const chosen = voice();
  $("voices").replaceChildren(...shown().map((v) => {
    const row = document.createElement("div");
    row.className = `voice${v === chosen ? " on" : ""}`;
    const pick = button(v.name, "", () => {
      remember({ voices: { ...saved.voices, [base($("language").value)]: v.id } });
      listVoices();
    });
    pick.setAttribute("role", "radio");
    pick.setAttribute("aria-checked", v === chosen);
    const note = document.createElement("span");
    note.className = "quiet";
    note.textContent = v.mine ? "Cloned" : FEMALE.has(v.id) ? "Female" : "Male";
    pick.append(note);
    row.append(pick);
    if (v.mine) row.append(button("Delete", "icon", async () => {
      if (!confirm(`Delete the voice "${v.name}"? This can't be undone.`)) return;
      try { await ask("forget", { id: v.id }); await refresh(); } catch (error) { say(error.message, true); }
    }));
    return row;
  }));
}
function listLanguages() {
  const now = $("language").value || saved.language || "en";
  for (const id of ["language", "clone-language"]) {
    const was = $(id).value;
    $(id).replaceChildren(...Object.entries(LANGUAGES).map(([code, name]) =>
      new Option(code === "ja" && !japanese ? `${name} (download first)` : name, code)));
    $(id).value = was || now;
  }
}

/* Recordings */
let takes = [];
function listTakes() {
  $("no-takes").hidden = takes.length > 0;
  $("takes").replaceChildren(...takes.map((take) => {
    const li = document.createElement("li");
    const play = button("", "take", () => replay(take));
    const title = document.createElement("b"), note = document.createElement("span");
    title.textContent = take.text.trim().slice(0, 90);
    note.className = "quiet";
    note.textContent = `${take.voice}, ${clock(Math.max(1, take.seconds))}`;
    play.append(title, note);
    play.title = "Play";
    const tools = document.createElement("div");
    tools.className = "take-tools";
    const act = (name, done) => async () => {
      try { const answer = await ask(name, { id: take.id }); done?.(await answer.json()); } catch (error) { say(error.message, true); }
    };
    tools.append(
      button("Show file", "icon", act("show")),
      button("Save captions", "icon", act("captions", ({ file }) => say(`Saved ${file} next to the recording.`))),
      button("Delete", "icon", () => {
        if (confirm("Delete this recording and its captions? This can't be undone.")) {
          act("delete", () => { takes = takes.filter((t) => t !== take); listTakes(); })();
        }
      }));
    li.append(play, tools);
    return li;
  }));
}
async function replay(take) {
  if (playing || running) stop();
  try {
    player.reset();
    player.open();
    const [details, wav] = await Promise.all([
      ask("take", { id: take.id }).then((a) => a.json()), ask("audio", { id: take.id }).then((a) => a.arrayBuffer()),
    ]);
    const audio = await player.context.decodeAudioData(wav);
    const at = $("script").value.indexOf(details.text);
    if (at >= 0) {
      markedText = $("script").value;
      player.words = details.words.map((w) => ({ ...w, from: w.from + at, to: w.to + at }));
    }
    player.add(audio.getChannelData(0).slice());
    player.complete = true;
    playing = true;
    $("first").textContent = "";
    buttons();
  } catch (error) { say(error.message, true); }
}

/* Cloning */
let sample = null, recorder = null;
function cloneButtons() {
  $("clone-make").disabled = !(sample && $("clone-name").value.trim() && $("clone-text").value.trim() && $("consent").checked);
}
function fillLine() {
  const lines = Object.values(LINES);
  if (!$("clone-text").value.trim() || lines.includes($("clone-text").value)) $("clone-text").value = LINES[base($("clone-language").value)] || "";
  cloneButtons();
}
async function useSample(blob) {
  $("clone-error").hidden = true;
  try {
    const context = new OfflineAudioContext(1, 1, 44100);
    const audio = await context.decodeAudioData(await blob.arrayBuffer());
    if (audio.duration > 60) throw new Error("That is longer than a minute. Cut out 5 to 8 seconds of speech first.");
    const mono = new Float32Array(audio.length);
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const channel = audio.getChannelData(c);
      for (let i = 0; i < mono.length; i++) mono[i] += channel[i] / audio.numberOfChannels;
    }
    sample = wavFile(mono, 44100);
    URL.revokeObjectURL($("clone-play").src);
    $("clone-play").src = URL.createObjectURL(sample);
    $("clone-play").hidden = false;
    const s = audio.duration;
    $("clone-info").textContent = `${s.toFixed(1)} s${s < 3 ? ", a little short" : s > 20 ? ", too long: 20 s at most" : ""}`;
  } catch (error) {
    sample = null;
    $("clone-play").hidden = true;
    $("clone-info").textContent = "";
    cloneError(error.name === "EncodingError" ? "This file has no sound that can be read. Try a WAV or MP3." : error.message);
  }
  cloneButtons();
}
function wavFile(samples, rate) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const word = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  word(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); word(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  word(36, "data"); view.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 32767, true));
  return new Blob([view], { type: "audio/wav" });
}
function cloneError(text) { $("clone-error").textContent = text; $("clone-error").hidden = !text; }
async function record() {
  if (recorder) return recorder.stop();
  if (playing || running) stop();
  cloneError("");
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  } catch {
    return cloneError("The microphone isn't available. Plug one in, and allow it for this window in Windows Settings > Privacy > Microphone.");
  }
  const parts = [], context = new AudioContext(), analyser = context.createAnalyser(), began = performance.now();
  context.createMediaStreamSource(stream).connect(analyser);
  const wave = new Uint8Array(analyser.fftSize), canvas = $("level"), g = canvas.getContext("2d");
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => parts.push(e.data);
  recorder.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    context.close();
    const type = recorder.mimeType;
    recorder = null;
    canvas.hidden = true;
    $("record").textContent = "Record again";
    if ($("clone").open) useSample(new Blob(parts, { type }));
  };
  recorder.start();
  $("record").textContent = "Stop recording";
  $("clone-play").hidden = true;
  canvas.hidden = false;
  (function meter() {
    if (!recorder) return;
    analyser.getByteTimeDomainData(wave);
    const seconds = (performance.now() - began) / 1000;
    $("clone-info").textContent = `${seconds.toFixed(1)} s`;
    g.drawImage(canvas, -3, 0);
    g.clearRect(canvas.width - 3, 0, 3, 32);
    const top = Math.max(2, (Math.max(...wave) - 128) / 128 * 32);
    g.fillStyle = "#c42b4f";
    g.fillRect(canvas.width - 3, (32 - top) / 2, 2, top);
    if (seconds >= 20) return recorder.stop();
    requestAnimationFrame(meter);
  })();
}
async function makeVoice() {
  cloneError("");
  $("clone-make").disabled = true;
  $("clone-make").textContent = "Making voice…";
  try {
    const wav = await new Promise((done) => {
      const reader = new FileReader();
      reader.onload = () => done(reader.result.split(",")[1]);
      reader.readAsDataURL(sample);
    });
    const language = $("clone-language").value, name = $("clone-name").value;
    const answer = await ask("clone", { name, transcript: $("clone-text").value, language, wav });
    const { id, advice } = await answer.json();
    remember({ voices: { ...saved.voices, [base($("language").value)]: id } });
    await refresh();
    $("clone").close();
    say(advice.length ? `Made "${name}". ${advice.join(" ")}` : `Made "${name}". It is selected now.`);
  } catch (error) { cloneError(error.message); }
  $("clone-make").textContent = "Make voice";
  cloneButtons();
}

/* Getting the model, and starting */
async function refresh() {
  const state = await (await ask("state")).json();
  ({ voices, japanese, cloning } = state);
  ready = state.stage === "ready";
  listLanguages();
  listVoices();
  $("clone-open").disabled = !ready || !cloning;
  buttons();
  return state;
}
async function wait() {
  for (;;) {
    let state;
    try { state = await refresh(); } catch (error) { say(error.message, true); return; }
    const { stage, message, progress } = state, busy = stage === "downloading";
    if ((stage === "setup" || busy) && !$("setup").open) $("setup").showModal();
    $("progress").hidden = !busy;
    $("progress").firstElementChild.style.setProperty("--p", `${progress * 100}%`);
    $("progress").lastElementChild.textContent = `Downloading, ${Math.round(progress * 100)}%`;
    for (const id of ["download", "token", "japanese"]) $(id).disabled = busy;
    $("setup-error").textContent = message;
    $("setup-error").hidden = stage !== "setup" || !message;
    if (stage === "loading") $("speak").textContent = "Loading voice…";
    if (stage === "failed") { say(`The model didn't open: ${message}`, true); return; }
    if (stage === "setup") return;
    if (stage === "ready") { if ($("setup").open) $("setup").close(); return; }
    await new Promise((r) => setTimeout(r, 400));
  }
}
$("download").onclick = async () => {
  try {
    await ask("setup", { token: $("token").value, japanese: $("japanese").checked });
    $("token").value = "";
    wait();
  } catch (error) { $("setup-error").textContent = error.message; $("setup-error").hidden = false; }
};
$("setup").addEventListener("cancel", (e) => { if (!ready) e.preventDefault(); });
$("setup-close").onclick = () => $("setup").close();
document.querySelectorAll("[data-page]").forEach((b) => (b.onclick = () => ask("open", { page: b.dataset.page })));

$("language").onchange = () => {
  if ($("language").value === "ja" && !japanese) {
    $("language").value = saved.language || "en";
    $("japanese").checked = true;
    $("setup-close").hidden = false;
    $("setup").showModal();
    return;
  }
  remember({ language: $("language").value });
  listVoices();
};
const pauseLabel = () => ($("pause-value").textContent = `${Number($("pause").value).toFixed(2)} s`);
$("pause").value = saved.pause ?? 0.25;
$("pause").oninput = () => { pauseLabel(); remember({ pause: $("pause").value }); };
pauseLabel();

$("script").value = saved.script ?? "";
$("script").addEventListener("input", () => { remember({ script: $("script").value }); buttons(); if ($("live").checked && ready) { markedText = $("script").value; live(); } });
$("script").addEventListener("scroll", () => ($("marks").scrollTop = $("script").scrollTop));
document.addEventListener("selectionchange", () => { if (!playing && !running) buttons(); });
$("import").onclick = () => $("import-file").click();
$("import-file").onchange = (e) => { bringIn(e.target.files[0]); e.target.value = ""; };
const desk = document.querySelector(".desk");
addEventListener("dragover", (e) => { e.preventDefault(); desk.classList.toggle("drop", e.dataTransfer.types.includes("Files")); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) desk.classList.remove("drop"); });
addEventListener("drop", (e) => {
  desk.classList.remove("drop");
  if (e.dataTransfer.files.length) { e.preventDefault(); if (!document.querySelector("dialog[open]")) bringIn(e.dataTransfer.files[0]); }
});
$("live").onchange = () => { before = $("script").value; spokenTo = before.length; $("script").focus(); };
$("speak").onmousedown = (e) => e.preventDefault();  // keeps the selection
$("speak").onclick = speak;
$("hold").onclick = async () => {
  if (!playing) { player.jump(0); playing = true; }
  else if (player.context.state === "suspended") await player.context.resume();
  else await player.context.suspend();
  buttons();
};
$("wave").onclick = (e) => {
  if (!player.complete || !player.length) return;
  player.jump((e.offsetX / $("wave").clientWidth) * player.length);
  playing = true;
  buttons();
};
document.addEventListener("keydown", (e) => {
  if (document.querySelector("dialog[open]")) return;
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); speak(); }
  if (e.key === "Escape" && (playing || running)) stop();
});

$("clone-open").onclick = () => { $("clone-language").value = $("language").value; fillLine(); $("clone").showModal(); };
$("clone-close").onclick = () => $("clone").close();
$("clone").addEventListener("close", () => { recorder?.stop(); $("clone-play").pause(); });
$("clone-language").onchange = fillLine;
$("record").onclick = record;
$("choose").onclick = () => $("clone-file").click();
$("clone-file").onchange = (e) => { if (e.target.files[0]) useSample(e.target.files[0]); e.target.value = ""; };
for (const id of ["clone-name", "clone-text", "consent"]) $(id).addEventListener("input", cloneButtons);
$("clone-make").onclick = makeVoice;

// Tells the app that this window is open: it ends when the window closes
ask("alive").then(async (a) => { const r = a.body.getReader(); while (!(await r.read()).done); }).catch(() => {});
wait().then(async () => { takes = await (await ask("takes")).json(); listTakes(); }).catch(() => {});
requestAnimationFrame(frame);
