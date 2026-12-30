// The match view: every rally as a bar, and the chosen one as YouTube's video with a drawn court and both players' numbers beside it.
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

let api = null;
const youtube = () => (api ??= new Promise((done, fail) => {
  if (window.YT?.Player) return done(window.YT);
  const script = document.createElement("script"), before = window.onYouTubeIframeAPIReady;
  window.onYouTubeIframeAPIReady = () => { before?.(); done(window.YT); };
  script.src = "https://www.youtube.com/iframe_api"; script.onerror = () => { api = null; fail(); };
  document.head.append(script);
}));

// YouTube's own player, moved to the rallies. `changed` hears when a visitor starts or stops it there, `failed` that it can't play.
function film(box, changed, failed) {
  let player = null, ready = false, video = null, wish = null, aim = null, rate = 1, loud = false, alive = true;
  const state = () => (ready ? player.getPlayerState() : -1);
  const settle = () => { loud ? player.unMute() : player.mute(); if (player.getPlaybackRate() !== rate) player.setPlaybackRate(rate); };
  function go(id, seconds, start) {
    wish = { id, seconds, start }; aim = seconds;
    if (!ready) return;
    const shown = id === video && [1, 2, 3].includes(state()); video = id;
    if (!shown) player[start ? "loadVideoById" : "cueVideoById"]({ videoId: id, startSeconds: seconds });
    else { if (!start) player.pauseVideo(); player.seekTo(seconds, true); if (start) player.playVideo(); }
  }
  youtube().then((YT) => {
    if (!alive) return;
    video = wish.id; const first = wish;
    player = new YT.Player(box.appendChild(document.createElement("div")), {
      width: "100%", height: "100%", videoId: video, playerVars: { start: Math.floor(first.seconds), autoplay: first.start ? 1 : 0, mute: 1, controls: 0, disablekb: 1, playsinline: 1, rel: 0 },
      events: {
        onReady: () => { ready = true; settle(); if (wish !== first) go(wish.id, wish.seconds, wish.start); else if (wish.start) player.playVideo(); },
        onStateChange: ({ data }) => { if (data === 1) { settle(); changed(true); } else if (data === 0 || (data === 2 && aim === null)) changed(false); },
        onError: () => alive && failed() } });
  }).catch(() => alive && failed());
  return {
    go,
    // The video's second, or null while it loads or hasn't reached the place it was sent to.
    time() {
      if (state() !== 1) return null;
      const now = player.getCurrentTime();
      if (aim !== null && Math.abs(now - aim) > 1.5) return null;
      aim = null; return now;
    },
    play() { wish = { ...wish, start: true }; if (ready) player.playVideo(); },
    pause() { wish = { ...wish, start: false }; if (ready) player.pauseVideo(); },
    set(speed, sound) { rate = speed; loud = sound; if (ready) settle(); },
    stop() { alive = false; try { player?.destroy(); } catch { /* already gone */ } box.replaceChildren(); },
  };
}

function mount(root) {
  const $ = (q) => root.querySelector(q), court = $(".court"), play = $(".play"), slider = $(".deck input[type=range]"), strip = $(".strip"), about = $(".about");
  const stage = $(".stage"), note = $(".source span"), link = $(".source a"), showVideo = $(".video");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches, sides = [$(".side.a"), $(".side.b")];
  let match = null, names = [], at = 0, time = 0, playing = false, alive = true, asked = 0, wanted = null, clock = null, rest = 0, walked = [[], []];
  let tv = null, broken = false, waited = 0; // without tv the drawn replay runs by itself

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

  function setPlaying(on, byVideo) {
    playing = on; clock = null; waited = 0; play.textContent = on ? "Pause" : time >= rally().seconds ? "Replay" : "Play";
    if (tv && !byVideo) on ? tv.play() : tv.pause();
  }

  const moveVideo = (start) => { waited = 0; note.textContent = tv ? "Video: BWF TV, played by YouTube." : ""; tv?.go(match.video, rally().from + time, start); };
  function useVideo(on, why = "") {
    if (on && !tv) {
      tv = film($(".screen"), (runs) => match && runs !== playing && setPlaying(runs, true), () => { broken = true; useVideo(false, "The video doesn't play here, so this is the replay without it."); });
      tv.set($(".fast").checked ? 2 : 1, $(".sound").checked);
    } else if (!on && tv) { tv.stop(); tv = null; }
    showVideo.checked = on; stage.classList.toggle("drawn", !on);
    if (match) moveVideo(playing);
    if (why) note.textContent = why;
  }
  function slow() {
    const b = document.createElement("button"); b.type = "button"; b.textContent = "Replay without it"; b.onclick = () => useVideo(false);
    note.replaceChildren("The video is slow to start. ", b);
  }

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
    link.href = `https://www.youtube.com/watch?v=${match.video}&t=${Math.floor(r.from)}s`;
    playing = start; moveVideo(start); setPlaying(start, true); show();
  }

  function tick(now) {
    if (!alive) return;
    if (match && playing) {
      const real = clock === null ? 0 : Math.min((now - clock) / 1000, 0.1), end = rally().seconds, atVideo = tv?.time();
      let passed = real * ($(".fast").checked ? 2 : 1), off = 0;
      clock = now;
      if (atVideo === null) { passed = 0; const before = waited; waited += real; if (before <= 8 && waited > 8) slow(); }
      else if (tv) {
        if (waited > 8) note.textContent = "Video: BWF TV, played by YouTube.";
        waited = 0; off = atVideo - rally().from - time - passed; off *= Math.abs(off) > 0.7 ? 1 : 0.03; // follow the video, without jitter
      }
      if (time < end) { time = Math.min(Math.max(time + passed + off, 0), end); show(); }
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
    wanted = data.id; const turn = ++asked; tv?.pause(); match = null; playing = false;
    const got = await (await fetch(new URL(`app/static/matches/${data.id}.json`, document.baseURI).href)).json();
    if (turn !== asked || !alive) return;
    match = got; names = data.names; sides.forEach((el, who) => (el.querySelector(".who span").textContent = names[who]));
    drawStrip(data.games);
    if (broken) { broken = false; showVideo.checked = true; } // another match's video may play
    const lengths = match.rallies.map((r) => r.shots.length); const longest = lengths.indexOf(Math.max(...lengths)); // it opens on the longest rally
    at = longest; time = 0; useVideo(showVideo.checked); open(longest, !still);
  }

  play.onclick = () => { if (!match) return; if (!playing && time >= rally().seconds) { time = 0; rest = 0; moveVideo(true); } setPlaying(!playing); show(); };
  slider.oninput = () => { if (!match) return; time = +slider.value; rest = 0; setPlaying(false); moveVideo(false); show(); };
  showVideo.onchange = () => { broken = false; useVideo(showVideo.checked); };
  $(".fast").onchange = $(".sound").onchange = () => tv?.set($(".fast").checked ? 2 : 1, $(".sound").checked);
  root.querySelectorAll(".step").forEach((b) => (b.onclick = () => match && open(at + +b.dataset.step, true)));
  requestAnimationFrame(tick);
  return { load, stop: () => { alive = false; tv?.stop(); } };
}

const mounted = new WeakMap();
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".match");
  if (!mounted.has(root)) mounted.set(root, mount(root));
  mounted.get(root).load(data); // Streamlit calls this again when another match is picked
  return () => { mounted.get(root)?.stop(); mounted.delete(root); };
}
