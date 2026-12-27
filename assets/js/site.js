// 2026-12-17: click-to-enter opening, section tiles, sections that open on click.
(function () {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const body = document.body;

  // ---------- opening screen (once per visit; skipped when a link points into the page)
  const seen = sessionStorage.getItem("ce_entered");
  if (!seen && !location.hash) {
    const d = document.createElement("div");
    d.id = "intro";
    d.setAttribute("role", "button");
    d.setAttribute("tabindex", "0");
    d.setAttribute("aria-label", "Enter the site");
    d.innerHTML = `<div class="half top"></div><div class="half bot"></div>
      <div class="in"><div class="pic"><img src="assets/img/clement-face.jpg" alt="Clement Etienam"></div><div class="k">Senior DevTech Engineer · NVIDIA</div>
      <h1>Clement <em>Etienam</em></h1>
      <p class="sub">GPU reservoir simulation, physics-informed neural operators and Bayesian inverse problems, from research to field decisions.</p>
      <div class="go">Enter</div></div>
      <div class="skip">click anywhere or press Enter</div>`;
    body.prepend(d);
    body.classList.add("locked", "entering");
    const enter = () => {
      if (d.classList.contains("open")) return;
      d.classList.add("open");
      sessionStorage.setItem("ce_entered", "1");
      setTimeout(() => { body.classList.remove("locked", "entering"); body.classList.add("entered"); }, 550);
      setTimeout(() => d.remove(), 1600);
    };
    d.addEventListener("click", enter);
    document.addEventListener("keydown", e => { if (["Enter", " ", "Escape"].includes(e.key)) enter(); }, { once: true });
    d.focus();
  }

  // ---------- sections that open on click
  const FOLD = ["about", "experience", "education", "publications", "proceedings", "code", "connect"];
  const range = (sel, sec) => { const y = $$(sel, sec).map(e => parseInt(e.textContent)).filter(n => n > 1900); return y.length ? `${Math.min(...y)}–${Math.max(...y)}` : ""; };
  const SUM = {
    about: () => "who I am and what I work on",
    experience: s => `${$$(".edu-item", s).length} roles`,
    education: s => `${$$(".edu-item", s).length} stages · ${range(".edu-dates", s)}`,
    publications: s => `${$$(".pub-item", s).length} journal and preprint papers · ${range(".pub-year", s)}`,
    proceedings: s => `${$$(".proc-item", s).length} conference papers · ${range(".proc-year", s)}`,
    code: s => `${$$(".repo-card", s).length} open-source repositories`,
    connect: () => "email, LinkedIn, Scholar, GitHub",
  };
  const open = (sec, on = true) => { if (sec && sec.classList.contains("fold")) { sec.classList.toggle("open", on); const h = $(".section-header", sec); h && h.setAttribute("aria-expanded", on); } };
  FOLD.forEach(id => {
    const sec = document.getElementById(id); if (!sec) return;
    const box = $(".container", sec), head = $(".section-header", box), rule = $(".section-rule", box);
    if (!head) return;
    const fb = document.createElement("div"); fb.className = "fold-body";
    const fi = document.createElement("div"); fi.className = "fold-in"; fb.appendChild(fi);
    let n = (rule || head).nextSibling;
    while (n) { const nx = n.nextSibling; fi.appendChild(n); n = nx; }
    box.appendChild(fb);
    sec.classList.add("fold");
    head.insertAdjacentHTML("beforeend", `<span class="sum">${SUM[id](sec)}</span><span class="hint">click to open</span><span class="chev" aria-hidden="true">&#8964;</span>`);
    head.setAttribute("role", "button"); head.setAttribute("tabindex", "0"); head.setAttribute("aria-expanded", "false");
    const tog = () => open(sec, !sec.classList.contains("open"));
    head.addEventListener("click", tog);
    head.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); tog(); } });
  });
  open(document.getElementById("about"));

  // About: first paragraph and the numbers, the rest of the story on request
  const at = $("#about .about-text");
  if (at) {
    const kids = [...at.children], first = kids.findIndex(k => k.tagName === "P");
    const rest = kids.slice(first + 1);
    if (rest.length > 3) {   // a short About is shown whole
      const m = document.createElement("div"); m.className = "about-more"; const mi = document.createElement("div"); m.appendChild(mi);
      rest.forEach(k => mi.appendChild(k)); at.appendChild(m);
      const b = document.createElement("button"); b.className = "readmore"; b.textContent = "Read the full story ↓";
      at.insertBefore(b, m);
      b.onclick = () => { const o = m.classList.toggle("open"); b.textContent = o ? "Show less ↑" : "Read the full story ↓"; };
    }
  }

  // Long lists: the newest few, the rest on request
  [["#publications .pub-list", ".pub-item", 7], ["#proceedings .proc-list", ".proc-item", 5]].forEach(([ls, is, k]) => {
    const list = $(ls); if (!list) return;
    const items = $$(is, list); if (items.length <= k) return;
    const more = document.createElement("div"); more.className = "more-items";
    items.slice(k).forEach(i => more.appendChild(i)); list.appendChild(more);
    const b = document.createElement("button"); b.className = "readmore showall"; b.textContent = `Show all ${items.length} ↓`;
    list.after(b);
    b.onclick = () => { const o = more.classList.toggle("open"); b.textContent = o ? "Show fewer ↑" : `Show all ${items.length} ↓`; };
  });

  // ---------- tiles after the hero
  const hero = document.getElementById("hero");
  if (hero) {
    const T = [
      ["work", "01", "Featured work", "ResOpt, PINO on Norne, the GPU simulator, PhysicsNeMo-Sym"],
      ["about", "02", "About", "What I do and why"],
      ["experience", "03", "Experience", "NVIDIA, Active Building Centre, Oak Ridge"],
      ["education", "04", "Education", "Manchester, Robert Gordon and Lagos"],
      ["publications", "05", "Research", "Journal papers and preprints"],
      ["proceedings", "06", "Conference papers", "EAGE, SPE, IPTC, SEG and ECMI"],
      ["code", "07", "Code", "Open-source repositories"],
      ["connect", "08", "Connect", "Get in touch"],
    ].filter(t => document.getElementById(t[0]));
    const ex = document.createElement("section"); ex.id = "explore";
    ex.innerHTML = `<div class="container"><h3>Choose where to start</h3><div class="tiles">${T.map(t =>
      `<button class="tile" data-go="${t[0]}"><span class="n">${t[1]}</span><span class="ar">→</span><b>${t[2]}</b><span class="d">${t[3]}</span></button>`).join("")}</div></div>`;
    hero.after(ex);
  }
  const go = id => { const s = document.getElementById(id); if (!s) return; open(s); [60, 700].forEach(t => setTimeout(() => s.scrollIntoView({ behavior: "smooth", block: "start" }), t)); };   // again once unfolded
  document.addEventListener("click", e => {
    const t = e.target.closest("[data-go]"); if (t) { go(t.dataset.go); return; }
    const a = e.target.closest('a[href^="#"]'); if (a && a.getAttribute("href").length > 1) { const s = document.getElementById(a.getAttribute("href").slice(1)); if (s && s.classList.contains("fold")) { e.preventDefault(); history.replaceState(null, "", a.getAttribute("href")); go(s.id); } }
  });
  if (location.hash) open(document.getElementById(location.hash.slice(1)));

  // Back to the opening screen: a button at the top (in the menu bar) and one at the foot of the page
  const toIntro = () => { sessionStorage.removeItem("ce_entered"); location.href = location.pathname; };
  const navEl = document.querySelector("nav");
  if (navEl) {
    const bt = document.createElement("button"); bt.className = "backbtn"; bt.type = "button";
    bt.innerHTML = "&#8592; Back"; bt.title = "Back to the opening screen"; bt.onclick = toIntro;
    navEl.prepend(bt);
  }
  const foot = document.createElement("div"); foot.className = "backfoot";
  foot.innerHTML = `<button type="button" class="backbtn big">&#8592; Back to the start</button>`;
  foot.querySelector("button").onclick = toIntro;
  (document.querySelector("footer") || body).before ? (document.querySelector("footer") ? document.querySelector("footer").before(foot) : body.appendChild(foot)) : body.appendChild(foot);

  // back to top
  const tt = document.createElement("button"); tt.id = "totop"; tt.setAttribute("aria-label", "Back to top"); tt.textContent = "↑"; body.appendChild(tt);
  tt.onclick = () => window.scrollTo({ top: 0, behavior: "smooth" });
  addEventListener("scroll", () => tt.classList.toggle("on", scrollY > 900), { passive: true });
})();
