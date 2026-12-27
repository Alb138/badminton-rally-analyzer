// The rally view: the clip, what the analysis saw drawn over it, and a court, numbers and timeline that follow it.
const COLOURS = { near: "#ffa24d", far: "#8fd3ff" }, SHUTTLE = "#fff27a", LABEL_S = 0.9, TRAIL = 12;
const LINES = [[0, 0, 6.1, 0], [0, 13.4, 6.1, 13.4], [0, 0, 0, 13.4], [6.1, 0, 6.1, 13.4], [0.46, 0, 0.46, 13.4], [5.64, 0, 5.64, 13.4],
  [0, 0.76, 6.1, 0.76], [0, 12.64, 6.1, 12.64], [0, 4.72, 6.1, 4.72], [0, 8.68, 6.1, 8.68], [3.05, 0, 3.05, 4.72], [3.05, 8.68, 3.05, 13.4]];
const say = (name) => name[0].toUpperCase() + name.slice(1);

function svg(tag, attributes, parent) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) el.setAttribute(k, v);
  return parent.appendChild(el);
}

function mount(root, rallies) {
  const $ = (q) => root.querySelector(q), video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
  const play = $(".play"), slider = $(".track input"), court = $(".court"), url = (f) => new URL(f, document.baseURI).href;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let rally = null, frame = 0, alive = true, asked = 0;

  svg("rect", { x: -0.9, y: -2.3, width: 7.9, height: 17.4, fill: "#124c3b" }, court);
  svg("rect", { x: 0, y: 0, width: 6.1, height: 13.4, fill: "#1d6b54" }, court);
  for (const [x1, y1, x2, y2] of LINES) svg("line", { x1, y1, x2, y2, stroke: "#eef6f2", "stroke-width": 0.05 }, court);
  svg("line", { x1: -0.35, y1: 6.7, x2: 6.45, y2: 6.7, stroke: "#eef6f2", "stroke-width": 0.16 }, court);
  const hits = svg("g", {}, court), paths = {}, dots = {};
  for (const p of ["far", "near"]) {
    paths[p] = svg("polyline", { fill: "none", stroke: COLOURS[p], "stroke-width": 0.1, "stroke-opacity": 0.55, "stroke-linejoin": "round" }, court);
    dots[p] = svg("circle", { r: 0.36, fill: COLOURS[p], stroke: "#12332a", "stroke-width": 0.08 }, court);
  }

  function drawOver() {
    const w = canvas.clientWidth, ratio = devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * ratio)) { canvas.width = Math.round(w * ratio); canvas.height = Math.round(canvas.clientHeight * ratio); }
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!$(".drawing").checked) return;
    const s = canvas.width / rally.width, unit = Math.max(1, w / 760) / (w / rally.width); // drawn equally thick at any size
    ctx.setTransform(s, 0, 0, s, 0, 0); ctx.lineCap = ctx.lineJoin = "round";
    for (const p of ["far", "near"]) {
      const joints = rally.players[p].joints[frame];
      if (!joints) continue;
      for (const [width, colour] of [[4.5, "rgba(10,30,24,.55)"], [2.2, COLOURS[p]]]) {
        ctx.lineWidth = width * unit; ctx.strokeStyle = colour; ctx.beginPath();
        for (const [a, b] of rally.bones) if (joints[a] && joints[b]) { ctx.moveTo(...joints[a]); ctx.lineTo(...joints[b]); }
        ctx.stroke();
      }
    }
    for (let i = Math.max(1, frame - TRAIL + 1); i <= frame; i++) {
      const a = rally.shuttle[i - 1], b = rally.shuttle[i];
      if (!a || !b) continue;
      ctx.globalAlpha = 1 - (frame - i) / TRAIL; ctx.lineWidth = 3 * unit; ctx.strokeStyle = SHUTTLE;
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const at = rally.shuttle[frame];
    if (at) { ctx.lineWidth = 2 * unit; ctx.strokeStyle = SHUTTLE; ctx.beginPath(); ctx.arc(...at, 8 * unit, 0, 7); ctx.stroke(); }
    for (const shot of rally.shots) {
      const head = rally.players[shot.player].head[frame];
      if (!head || frame < shot.frame || frame >= shot.frame + LABEL_S * rally.fps) continue;
      ctx.font = `700 ${19 * unit}px ${getComputedStyle($(".last b")).fontFamily}`;
      const width = ctx.measureText(say(shot.name)).width + 14 * unit, h = 26 * unit, x = head[0] - width / 2, y = Math.max(4, head[1] - h - 8 * unit);
      ctx.fillStyle = COLOURS[shot.player]; ctx.beginPath(); ctx.roundRect(x, y, width, h, 4 * unit); ctx.fill();
      ctx.fillStyle = "#12332a"; ctx.textBaseline = "middle"; ctx.fillText(say(shot.name), x + 7 * unit, y + h / 2 + unit);
    }
  }

  function show(f) {
    if (!rally) return;
    frame = Math.min(Math.max(f, 0), rally.frames - 1); slider.value = frame;
    const past = rally.shots.filter((s) => s.frame <= frame), last = past.at(-1);
    for (const p of ["far", "near"]) {
      const track = rally.players[p], box = $(`.end.${p}`), mine = past.filter((s) => s.player === p), counts = {};
      for (const s of mine) counts[s.name] = (counts[s.name] || 0) + 1;
      box.querySelector(".metres b").textContent = Math.round(track.distance[frame]);
      box.querySelector(".found").textContent = mine.length
        ? `${mine.length} ${mine.length === 1 ? "shot" : "shots"} found: ${Object.entries(counts).map(([n, c]) => (c > 1 ? `${c} ${n}` : n)).join(", ")}` : "No shots found yet";
      paths[p].setAttribute("points", track.court.slice(0, frame + 1).filter(Boolean).map((c) => c.join(",")).join(" "));
      const c = track.court[frame]; dots[p].style.display = c ? "" : "none";
      if (c) { dots[p].setAttribute("cx", c[0]); dots[p].setAttribute("cy", c[1]); }
    }
    $(".last span").textContent = last ? `Last shot, ${last.player} player` : ""; $(".last b").textContent = last ? say(last.name) : "";
    $(".last b").style.color = last ? COLOURS[last.player] : "";
    [...hits.children].forEach((el, i) => (el.style.display = rally.shots[i].frame <= frame ? "" : "none"));
    root.querySelectorAll(".lane button").forEach((b) => { const s = rally.shots[b.dataset.shot]; b.classList.toggle("past", s.frame <= frame); b.classList.toggle("now", s === last); });
    drawOver();
  }

  const label = () => (play.textContent = !video.paused && !video.ended ? "Pause" : video.ended ? "Replay" : "Play");
  const toggle = () => (video.paused || video.ended ? video.play().catch(() => {}) : video.pause());
  const seek = (f) => { video.currentTime = (f + 0.5) / rally.fps; show(f); };

  // The picture on screen, not the clock, says which frame to draw.
  function follow(_, info) {
    if (!alive) return;
    if (rally) show(Math.floor((info ? info.mediaTime : video.currentTime) * rally.fps + 0.01));
    video.requestVideoFrameCallback ? video.requestVideoFrameCallback(follow) : requestAnimationFrame(() => follow());
  }

  async function open(id) {
    const turn = ++asked; rally = null; video.pause();
    root.querySelectorAll(".rallies button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === id));
    video.poster = url(`app/static/rallies/${id}.jpg`); video.src = url(`app/static/rallies/${id}.mp4`); ctx.clearRect(0, 0, canvas.width, canvas.height);
    const data = await (await fetch(url(`app/static/rallies/${id}.json`))).json();
    if (turn !== asked || !alive) return;
    rally = data; slider.max = rally.frames - 1; hits.replaceChildren(); root.querySelectorAll(".lane div").forEach((d) => d.replaceChildren());
    rally.shots.forEach((s, i) => {
      const [x, y] = s.court || [-9, -9]; svg("circle", { cx: x, cy: y, r: 0.2, fill: "none", stroke: "#fff", "stroke-width": 0.08 }, hits);
      const b = document.createElement("button"); b.type = "button"; b.dataset.shot = i; b.textContent = s.name; b.style.left = `${(100 * s.frame) / (rally.frames - 1)}%`;
      b.setAttribute("aria-label", `${say(s.name)}, ${s.player} player, at ${(s.frame / rally.fps).toFixed(1)} seconds`);
      b.onclick = () => seek(s.frame); $(`.lane.${s.player} div`).appendChild(b);
    });
    video.playbackRate = $(".slow").checked ? 0.4 : 1; show(0);
    if (!still) video.play().catch(() => {}); // muted, so browsers allow it
  }

  for (const r of rallies) {
    const b = document.createElement("button"); b.type = "button"; b.dataset.id = r.id; b.textContent = r.title; b.onclick = () => open(r.id); $(".rallies").appendChild(b);
  }
  play.onclick = $(".screen").onclick = toggle; video.onplay = video.onpause = video.onended = label;
  slider.oninput = () => { video.pause(); seek(+slider.value); };
  $(".slow").onchange = (e) => (video.playbackRate = e.target.checked ? 0.4 : 1); $(".drawing").onchange = () => rally && drawOver();
  const watch = new ResizeObserver(() => rally && drawOver()); watch.observe(canvas);
  follow(); open(rallies[0].id);
  return () => { alive = false; watch.disconnect(); video.pause(); video.removeAttribute("src"); };
}

const mounted = new WeakMap();
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".view");
  if (!mounted.has(root)) mounted.set(root, mount(root, data.rallies)); // Streamlit calls this again on every change of the page
  return () => { mounted.get(root)?.(); mounted.delete(root); };
}
