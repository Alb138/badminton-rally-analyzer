// The match view: every rally as a bar, and the chosen one replayed on a drawn court with both players' numbers beside it.
const COLOURS = ["#8fd3ff", "#ffa24d"], SHUTTLE = "#fff27a", CM = 100, LABEL_S = 0.9, TRAIL_S = 3, W = 6.1, L = 13.4;
// The camera's end of the court is on the right.
const LINES = [[0, 0, 0, W], [L, 0, L, W], [0, 0, L, 0], [0, W, L, W], [0, 0.46, L, 0.46], [0, 5.64, L, 5.64], [0.76, 0, 0.76, W], [12.64, 0, 12.64, W],
  [4.72, 0, 4.72, W], [8.68, 0, 8.68, W], [0, 3.05, 4.72, 3.05], [8.68, 3.05, L, 3.05]];
const say = (name) => name[0].toUpperCase() + name.slice(1), many = (n, one) => `${n} ${one}${n === 1 ? "" : "s"}`;

function svg(tag, attributes, parent) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) el.setAttribute(k, v);
  return parent.appendChild(el);
}
function make(tag, className, parent, text) {
  const el = document.createElement(tag); el.className = className || ""; if (text !== undefined) el.textContent = text;
  return parent.appendChild(el);
}

function mount(root) {
  const $ = (q) => root.querySelector(q), court = $(".court"), play = $(".play"), slider = $(".deck input[type=range]"), strip = $(".strip"), about = $(".about");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches, sides = [$(".side.a"), $(".side.b")];
  let match = null, names = [], at = 0, time = 0, playing = false, alive = true, asked = 0, wanted = null, clock = null, rest = 0, walked = [[], []];

  svg("rect", { x: -2.2, y: -0.9, width: 17.8, height: 7.9, fill: "#124c3b" }, court);
  svg("rect", { x: 0, y: 0, width: L, height: W, fill: "#1d6b54" }, court);
  for (const [x1, y1, x2, y2] of LINES) svg("line", { x1, y1, x2, y2, stroke: "#eef6f2", "stroke-width": 0.05 }, court);
  svg("line", { x1: 6.7, y1: -0.35, x2: 6.7, y2: W + 0.35, stroke: "#eef6f2", "stroke-width": 0.16 }, court);
  const trails = COLOURS.map((c) => svg("polyline", { fill: "none", stroke: c, "stroke-width": 0.1, "stroke-opacity": 0.55, "stroke-linejoin": "round" }, court));
  const flight = svg("line", { stroke: SHUTTLE, "stroke-width": 0.06, "stroke-opacity": 0.6 }, court);
  const dots = COLOURS.map((c) => svg("circle", { r: 0.32, fill: c, stroke: "#12332a", "stroke-width": 0.08 }, court));
  const shuttle = svg("circle", { r: 0.14, fill: SHUTTLE, stroke: "#12332a", "stroke-width": 0.05 }, court);
  const label = svg("text", { "text-anchor": "middle" }, court);

  const place = (p) => p && [p[1] / CM, W - p[0] / CM]; // from court metres to the drawing
  const rally = () => match.rallies[at];
  function where(who, t) {
    const path = rally().paths[who], i = Math.min(t / match.step, path.length - 1), a = path[Math.floor(i)], b = path[Math.ceil(i)], f = i % 1;
    return a && b ? place([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]) : null;
  }
  const spot = (s) => place(s.court) || where(s.by, s.at);

  function sentence(i) {
    const r = match.rallies[i];
    return `Game ${r.game}, ${r.score.join("–")} after this rally: ${many(r.shots.length, "shot")} found in ${Math.round(r.seconds)} seconds${r.won ? `, won by ${names["ab".indexOf(r.won)]}` : ""}.`;
  }

  function show() {
    if (!match) return;
    const r = rally(), over = time >= r.seconds - 0.05, past = r.shots.filter((s) => s.at <= time), last = past.at(-1), next = r.shots[past.length];
    slider.value = time;
    for (const who of [0, 1]) {
      const here = where(who, time), mine = past.filter((s) => s.by === who), counts = {}, won = r.won === "ab"[who];
      for (const s of mine) counts[s.name] = (counts[s.name] || 0) + 1;
      const el = sides[who], points = el.querySelector(".points");
      points.textContent = r.score[who] - (won && !over ? 1 : 0); points.classList.toggle("up", won && over);
      el.querySelector(".metres b").textContent = Math.round(walked[who][Math.min(Math.round(time / match.step), walked[who].length - 1)] || 0);
      el.querySelector(".found").textContent = mine.length ? `${many(mine.length, "shot")}: ${Object.entries(counts).map(([n, c]) => (c > 1 ? `${c} ${n}` : n)).join(", ")}` : "No shots yet";
      dots[who].style.display = here ? "" : "none";
      if (here) { dots[who].setAttribute("cx", here[0]); dots[who].setAttribute("cy", here[1]); }
      const to = Math.round(time / match.step), from = Math.max(0, to - TRAIL_S / match.step);
      trails[who].setAttribute("points", r.paths[who].slice(from, to + 1).filter(Boolean).map((p) => place(p).join(",")).join(" "));
    }
    const a = last && spot(last), b = next && last && next.by !== last.by && where(next.by, next.at), flying = a && b;
    shuttle.style.display = flight.style.display = flying ? "" : "none";
    if (flying) {
      const f = (time - last.at) / Math.max(next.at - last.at, 0.01), x = a[0] + (b[0] - a[0]) * f, y = a[1] + (b[1] - a[1]) * f;
      shuttle.setAttribute("cx", x); shuttle.setAttribute("cy", y);
      for (const [k, v] of Object.entries({ x1: a[0], y1: a[1], x2: x, y2: y })) flight.setAttribute(k, v);
    }
    const named = last && time - last.at < LABEL_S && a;
    label.style.display = named ? "" : "none";
    if (named) {
      const up = a[1] > 0.6;
      label.textContent = say(last.name); label.setAttribute("fill", COLOURS[last.by]);
      label.setAttribute("x", Math.min(Math.max(a[0], -1), L + 1)); label.setAttribute("y", up ? a[1] - 0.55 : a[1] + 0.95);
    }
  }

  function setPlaying(on) { playing = on; clock = null; play.textContent = on ? "Pause" : time >= rally().seconds ? "Replay" : "Play"; }

  function open(i, start) {
    at = i; time = 0; rest = 0;
    const r = rally();
    slider.max = r.seconds;
    // Metres so far: steps of 0.2 s along the path, fitted to the rally's measured total.
    walked = r.paths.map((path, who) => {
      const sum = [0]; for (let k = 1; k < path.length; k++) { const a = path[k - 2], b = path[k]; sum.push(sum[k - 1] + (a && b ? Math.hypot(b[0] - a[0], b[1] - a[1]) / 2 / CM : 0)); }
      return sum.map((m) => (sum.at(-1) ? (m * r.metres[who]) / sum.at(-1) : 0));
    });
    strip.querySelectorAll("button").forEach((b, k) => { b.setAttribute("aria-pressed", k === i); b.tabIndex = k === i ? 0 : -1; });
    about.textContent = sentence(i);
    root.querySelectorAll(".step").forEach((b) => (b.disabled = !match.rallies[i + +b.dataset.step]));
    setPlaying(start); show();
  }

  function tick(now) {
    if (!alive) return;
    if (match && playing) {
      const passed = clock === null ? 0 : Math.min((now - clock) / 1000, 0.1) * ($(".fast").checked ? 2 : 1), end = rally().seconds;
      clock = now;
      if (time < end) { time = Math.min(time + passed, end); show(); }
      else if ($(".on").checked && match.rallies[at + 1]) { rest += passed; if (rest > 1.2) open(at + 1, true); }
      else setPlaying(false);
    }
    requestAnimationFrame(tick);
  }

  function drawStrip(games) {
    const key = $(".key"); key.replaceChildren("Each bar is a rally. It points up if "); make("b", "a", key, names[0]); key.append(" won it and down if "); make("b", "b", key, names[1]);
    key.append(" did. Taller bars had more shots.");
    strip.replaceChildren();
    const most = Math.max(...match.rallies.map((r) => r.shots.length), 1), boxes = {};
    match.rallies.forEach((r, i) => {
      if (!boxes[r.game]) {
        const g = make("div", "game", strip); g.style.flex = `${match.rallies.filter((q) => q.game === r.game).length} 1 0`;
        make("span", "", g, `Game ${r.game}, ${games[r.game - 1].replace("*", "").replace("-", "–")}`); boxes[r.game] = make("div", "bars", g);
      }
      const b = make("button", r.won || "", boxes[r.game]); b.type = "button"; b.style.setProperty("--tall", `${Math.max(5, (48 * r.shots.length) / most)}%`);
      b.setAttribute("aria-label", sentence(i));
      b.onclick = () => open(i, true); b.onpointerenter = () => (about.textContent = sentence(i)); b.onpointerleave = () => (about.textContent = sentence(at));
      b.onkeydown = (e) => { const to = { ArrowRight: i + 1, ArrowLeft: i - 1 }[e.key]; if (match.rallies[to]) { e.preventDefault(); open(to, true); strip.querySelectorAll("button")[to].focus(); } };
    });
  }

  async function load(data) {
    if (wanted === data.id) return;
    wanted = data.id; const turn = ++asked; match = null; playing = false;
    const got = await (await fetch(new URL(`app/static/matches/${data.id}.json`, document.baseURI).href)).json();
    if (turn !== asked || !alive) return;
    match = got; names = data.names; sides.forEach((el, who) => (el.querySelector(".who span").textContent = names[who]));
    drawStrip(data.games);
    const lengths = match.rallies.map((r) => r.shots.length); open(lengths.indexOf(Math.max(...lengths)), !still); // it opens on the longest rally
  }

  play.onclick = () => { if (!match) return; if (!playing && time >= rally().seconds) { time = 0; rest = 0; } setPlaying(!playing); show(); };
  slider.oninput = () => { if (!match) return; time = +slider.value; rest = 0; setPlaying(false); show(); };
  root.querySelectorAll(".step").forEach((b) => (b.onclick = () => match && open(at + +b.dataset.step, true)));
  requestAnimationFrame(tick);
  return { load, stop: () => { alive = false; } };
}

const mounted = new WeakMap();
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".match");
  if (!mounted.has(root)) mounted.set(root, mount(root));
  mounted.get(root).load(data); // Streamlit calls this again when another match is picked
  return () => { mounted.get(root)?.stop(); mounted.delete(root); };
}
