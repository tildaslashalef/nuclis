// engine.nuclis.dev: the agent replay, the engine strip, the drafter, and the charts.
// Every measured figure comes from docs/benchmarks.md and the recorded
// runs; the engine strip and the drafter are illustrations and say so on the page.
(() => {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const nap = (ms) => new Promise((ok) => setTimeout(ok, ms));

  // Illustrations only run while on screen: `pace` sleeps, then waits for view.
  const gate = (el) => {
    const g = { on: false, waiters: [] };
    new IntersectionObserver(([e]) => {
      g.on = e.isIntersecting;
      if (g.on) g.waiters.splice(0).forEach((f) => f());
    }, { threshold: 0.2 }).observe(el);
    g.pace = async (ms) => { await nap(ms); if (!g.on) await new Promise((ok) => g.waiters.push(ok)); };
    return g;
  };

  // ---------- header rule once the page scrolls ----------
  const top = $(".top");
  const onScroll = () => top.classList.toggle("scrolled", scrollY > 8);
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // ---------- the latest release, when GitHub answers; the HTML holds a fallback ----------
  fetch("https://api.github.com/repos/tildaslashalef/nuclis/releases/latest")
    .then((r) => (r.ok ? r.json() : null))
    .then((rel) => {
      if (!rel) return;
      const asset = rel.assets.find((a) => /aarch64-macos\.tar\.gz$/.test(a.name));
      const linux = rel.assets.find((a) => /x86_64-linux\.tar\.gz$/.test(a.name));
      $$("[data-release-tag]").forEach((n) => (n.textContent = rel.tag_name));
      $$("[data-release-page]").forEach((n) => (n.href = rel.html_url));
      if (linux) $$("[data-release-linux]").forEach((n) => (n.href = linux.browser_download_url));
      if (!asset) return;
      $$("[data-release-asset]").forEach((n) => (n.href = asset.browser_download_url));
      $$("[data-release-name]").forEach((n) => (n.textContent = asset.name.replace(/\.tar\.gz$/, "")));
    })
    .catch(() => {});

  // ---------- install tabs and copy ----------
  const tabs = $$("[role=tab]");
  tabs.forEach((t) => t.addEventListener("click", () => {
    tabs.forEach((x) => {
      const on = x === t;
      x.setAttribute("aria-selected", String(on));
      $("#" + x.getAttribute("aria-controls")).hidden = !on;
      $$(`[data-for="${x.getAttribute("aria-controls")}"]`).forEach((n) => (n.hidden = !on));
    });
  }));
  $$("[data-copy]").forEach((b) => {
    const label = b.querySelector("span");
    b.addEventListener("click", async () => {
      const pane = $$(".cmd pre").find((p) => !p.hidden);
      try {
        await navigator.clipboard.writeText(pane.innerText.trim());
        label.textContent = "Copied";
      } catch { label.textContent = "Select and copy"; }
      setTimeout(() => (label.textContent = "Copy"), 1600);
    });
  });

  // ---------- the agent replay ----------
  // Transcribed from docs/media/agent.gif and its session file: Qwen4 35B-A3B,
  // speculative decoding on, web tools on. Each step's thinking and writing run
  // at the recorded times with pauses over 1.5 s shortened; the bar carries the
  // context and rates it showed.
  const mark = [
    ".__   __.  __    __    ______  __       __       _______.",
    "|  \\ |  | |  |  |  |  /      ||  |     |  |     /       |",
    "|   \\|  | |  |  |  | |  ,----'|  |     |  |    |   (----`",
    "|  . `  | |  |  |  | |  |     |  |     |  |     \\   \\",
    "|  |\\   | |  `--'  | |  `----.|  `----.|  | .----)   |",
    "|__| \\__|  \\______/   \\______||_______||__| |_______/",
  ];
  const head = [
    { text: "nuclis agent 1.3.0", cls: "t-greenb" },
    { text: "qwen4-35b-a3b · Qwen4-35B-A3B · metal · kv fp8_e4m3 · qwen4 profile", cls: "t-dim" },
    { text: "ctx 262144 · think low · /private/tmp/tally", cls: "t-dim" },
  ];
  const W = Math.max(...mark.map((l) => l.length), ...head.map((h) => h.text.length));
  const boxed = (text, cls = "") =>
    `<span class="t-green">│</span>  <span class="${cls}">${esc(text)}</span>${" ".repeat(W + 2 - text.length)}<span class="t-green">│</span>`;
  const warmed = [
    `<span class="t-dim">  — warmed up in 0.0s · 2800 tokens, restored from disk</span>`,
    `<span class="t-dim">  — context 262144 is past the supported 65536: unmeasured by the gates</span>`,
  ];
  const banner = [
    `<span class="t-green">┌${"─".repeat(W + 4)}┐</span>`,
    ...mark.map((l) => boxed(l, "t-green")),
    boxed(""),
    ...head.map((h) => boxed(h.text, h.cls)),
    `<span class="t-green">└${"─".repeat(W + 4)}┘</span>`,
    "",
    ...warmed,
  ];
  // The TUI drops the boxed mark for plain lines when the terminal is narrow.
  const bannerNarrow = [...head.map((h) => ` <span class="${h.cls}">${esc(h.text)}</span>`), "", ...warmed];
  const narrowTerm = matchMedia("(max-width: 760px)");
  const bannerRows = () => (narrowTerm.matches ? bannerNarrow : banner);

  const half = (ln, mk, body, cls) =>
    `<span class="half ${cls}"><span class="t-ln">${ln}</span> <span class="m">${mk}</span>${body}</span>`;
  const ctxHalf = (ln, s) => half(ln, " ", ` ${esc(s)}`, "t-dim");
  // A narrow screen shows one column: a context row's left copy, and both
  // halves of a changed row, stacked; an added row's empty left half hides.
  const sep = `<span class="t-sep"> │ </span>`;
  const pair = (l, r) => l + sep + r;
  const same = (n, s, m = n) => pair(ctxHalf(n, s), ctxHalf(m, s).replace('class="half', 'class="half ctx-r'));
  const added = (n, s) => pair(half("", " ", "", "t-dim ctx-r"), half(n, "+", ` ${esc(s)}`, "t-add"));
  const wrote = [
    `<span class="t-dhead">▾ main.go  +169 −0</span>`,
    added("26", "var languages = []language{"),
    added("27", `{"Go", []string{".go"}, [3]int{0, 173, 216}`),
    added("28", `{"Python", []string{".py"}, [3]int{53, 114,`),
    added("33", `{"Objective-C", []string{".m", ".mm"}, [3]i`),
    added("35", `{"Zig", []string{".zig"}, [3]int{236, 145, `),
    added("36", `{"Metal", []string{".metal"}, [3]int{143, 2`),
    added("37", "}"),
    `<span class="t-dim">… 162 more lines</span>`,
    `└ Wrote 169 lines to main.go`,
  ];
  const diffTop = [
    `<span class="t-dhead">▾ main.go  +11 −3</span>`,
    pair(half("103", "−", ` func renderChart(counts map[string]int) st`, "t-rm"), half("103", "+", ` func renderChart(counts map[string]int, to`, "t-add")),
    added("131", "if top > 0 && top < len(rows) {"),
    added("132", "rows = rows[:top]"),
    same("152", "func main() {", "155"),
    added("156", `top := flag.Int("top", 0, "show only the N`),
    pair(half("167", "−", ` fmt.Print(renderChart(tally(root)))`, "t-rm"), half("175", "+", ` fmt.Print(renderChart(tally(root), *top))`, "t-add")),
    `└ Edited main.go: +11 −3 lines`,
  ];
  const wroteTest = [
    `<span class="t-dhead">▾ main_test.go  +107 −0</span>`,
    added("10", "func writeFile(t *testing.T, dir, name, con"),
    added("11", "t.Helper()"),
    `<span class="t-dim">… 105 more lines</span>`,
    `└ Wrote 107 lines to main_test.go`,
  ];

  const call = (s, cls = "t-bul") => `<span class="${cls}">●</span> <span class="t-call">${esc(s)}</span>`;
  const res = (s) => `└ ${esc(s)}`;
  const dim = (s) => `<span class="t-dim">${esc(s)}</span>`;
  // Markdown's code spans and bold, as the TUI renders them.
  const md = (s) => esc(s).replace(/`([^`]+)`/g, '<span class="t-green">$1</span>').replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  const steer = "also add a -top N flag that shows only the N largest";
  const user = (s) => `<span class="t-user">${esc(s)}</span>`;
  const linguist = "https://raw.githubusercontent.com/github-linguist/linguist/main/lib/linguist/languages.yml";

  // Each step as recorded: its thinking seconds, its narration, the rows it
  // adds, the tokens it wrote, the rates the bar showed, and the context after
  // it. `steer` is typed while the step writes and reaches the model after it.
  const steps = [
    { think: 16.3, lines: [call("Search(github-linguist languages.yml Metal shader color hex Rust Zig)"), dim("└ 8 results"), call("Bash(go version && ls)"), dim("└ exit 0 · 1 line"), dim("Ran 1 shell command, searched the web 1 time")], gen: 939, tg: 54, pp: null, ctx: 3853 },
    { think: 2.8, say: "Metal is #8f14e9. Let me confirm the rest from linguist's languages.yml.", lines: [call("Fetch(https://raw.githubusercontent.com/github-linguist/linguist/main/lib/ling…)"), res(linguist), dim("└ the parts that answer, 7941 characters"), dim("Fetched 1 page")], gen: 267, tg: 60, pp: 334, ctx: 5274 },
    { think: 2.2, say: "Colors confirmed (C/C++/Obj-C are the well-known #555555/#f34b7d/#438eff). Writing main.go now.", steer, lines: [call("Write(main.go)", "t-bul-edit"), ...wrote, user(steer), dim("Wrote 1 file")], gen: 1724, tg: 66, pp: 462, ctx: 10359, tool: "Write" },
    { think: 1.3, lines: [call("Edit(main.go)", "t-bul-edit"), ...diffTop, dim("Wrote 1 file")], gen: 474, tg: 69, pp: 462, ctx: 10910, tool: "Edit" },
    { say: "Now main_test.go, then build and run.", lines: [call("Write(main_test.go)", "t-bul-edit"), ...wroteTest], gen: 1115, tg: 68, pp: 462, ctx: 12377, tool: "Write" },
    { lines: [call("Bash(go mod init tally 2>/dev/null; gofmt -l . && go vet ./... && go test ./.…)"), dim("└ exit 0 · 6 lines · 1.1s"), dim("Ran 1 shell command, wrote 1 file")], gen: 84, tg: 68, pp: 462, ctx: 12514, tool: "Bash" },
    { think: 1.2, say: "gofmt flagged main.go (table alignment) — fixing and re-running with a mixed-language demo folder:", lines: [call("Bash(gofmt -w main.go && go build -o tally . && go test ./... && mkdir -p /tm…)"), dim("└ exit 0 · 10 lines"), dim("Ran 1 shell command")], gen: 265, tg: 63, pp: 462, ctx: 12917, tool: "Bash" },
  ];
  const answer = [
    "Done. `tally` is built and working: `main.go` + `main_test.go`, stdlib only.",
    "",
    "• Ten languages (Go, Python, JavaScript, TypeScript, C, C++, Objective-C, Rust, Zig, Metal) keyed by extension, each drawn in its GitHub linguist color as 24-bit ANSI (`\\x1b[38;2;r;g;bm`) — colors verified against linguist's languages.yml.",
    "• Files read concurrently: one goroutine per file, capped at `runtime.NumCPU()` by a semaphore, results merged under a mutex.",
    "• New `-top N` flag: `./tally -top 3 <folder>` shows only the three largest; negative values exit with a message.",
    "• Blank lines don't count; unknown extensions and unreadable files are skipped.",
    "• `go vet`, `go test` (4 tests: line counting, tally over a mixed folder, `-top` truncation, language coverage), `gofmt` clean, and a demo run on a mixed folder sorted largest-first as expected.",
    "",
    "One oddity outside the request: `.m` is Objective-C here, so C headers with `.m`-adjacent naming (e.g. some modules) would count as Obj-C too.",
  ];
  const last = { gen: 296, tg: 63, pp: 413, ctx: 13495 };
  const summary = dim("  — 8 steps · 1m 38s · 2 files changed: main.go, main_test.go");
  const prompt = "Build tally, a small Go command run as `./tally [flags] <folder>`: count lines of code per language, reading files concurrently, and print a bar chart, largest first. Ten common languages are enough, Zig, Metal, and Objective-C among them; search the web for GitHub's colors and draw each bar in its own, as a 24-bit ANSI color (decimal r;g;b). Standard library only, main.go and main_test.go. Build ./tally and try it.";
  // Back in the shell: the finished command on nuclis's own sources, its bars
  // at half length where the terminal is narrow.
  const bar = (name, cls, n, count) => `${name.padEnd(13)}<span class="${cls}">${"█".repeat(narrowTerm.matches ? Math.ceil(n / 2) : n)}</span> ${count}`;
  const shell = () => [
    { cmd: "ls && go test ./...", rows: ["go.mod  main.go  main_test.go  tally", "ok      tally   0.202s"] },
    { cmd: "./tally -top 4 /tmp/nuclis", rows: [bar("Zig", "l-zig", 40, 187724), bar("Python", "l-python", 2, 11590), bar("Metal", "l-metal", 2, 10121), bar("Objective-C", "l-objc", 1, 1029)] },
  ];

  const out = $("#term-out");
  const st = { act: $("#st-act"), step: $("#st-step"), gauge: $("#st-gauge"), pct: $("#st-pct"), rate: $("#st-rate") };
  const WINDOW = 262144, BUDGET = 64;
  const term = $("#term");
  let run = 0;

  const sleep = (ms, id) => new Promise((ok, no) => setTimeout(() => (id === run ? ok() : no()), ms));
  const add = (html) => { const d = document.createElement("div"); d.innerHTML = html; out.append(d); trim(); return d; };
  // Keep the transcript bounded like a terminal's scrollback.
  const trim = () => { while (out.children.length > 80) out.firstChild.remove(); };
  const typed = $("#term-typed");
  const placeholder = $("#term-ph");
  const setInput = (s) => { typed.textContent = s; placeholder.hidden = s.length > 0; };
  const busyHint = "type to steer the turn · Esc cancels · Ctrl-S drafting · /help";
  const idleHint = "Ask anything · Shift-Enter newline · @ attaches a file · /help for keys";

  // The bar's three zones, as `src/tui/status.zig` paints them.
  const activity = (dot, words, after = "") =>
    (st.act.innerHTML = `<span class="${dot}">${dot === "t-dim" ? "○" : "●"}</span> ${esc(words)}${after ? ` <span class="t-dim">${esc(after)}</span>` : ""}`);
  const setStep = (n, steering) => (st.step.innerHTML = n ? `step ${n}<span class="t-dim">/${BUDGET}</span>${steering ? "   steering ×1" : ""}` : "");
  const setCtx = (used) => {
    const filled = Math.floor((used * 10) / WINDOW);
    st.gauge.innerHTML = `<span class="t-green">${"▰".repeat(filled)}</span><span class="t-dim">${"▱".repeat(10 - filled)}</span>`;
    st.pct.textContent = `${Math.floor((used * 100) / WINDOW)}%`;
  };
  const setRate = (pp, tg, lastTurn) =>
    (st.rate.innerHTML = tg == null ? "" : `${lastTurn ? '<span class="t-dim">last turn</span> ' : ""}<span class="t-dim">↓</span>${pp == null ? "—" : Math.round(pp)} <span class="t-dim">↑</span>${Math.round(tg)} <span class="t-dim">tok/s</span>`);

  const answerRows = () => answer.map((l) => (l ? md(l) : "")).map((h) => (h.startsWith("•") ? h.replace("•", '<span class="t-bullet">•</span>') : h));

  const finalState = () => {
    out.innerHTML = "";
    bannerRows().forEach(add);
    add(user(prompt));
    add("");
    steps.forEach((s) => {
      if (s.think) add(`<span class="t-think">▸ Thought for ${s.think.toFixed(1)}s (Tab to unfold)</span>`);
      if (s.say) add(md(s.say));
      s.lines.forEach(add);
    });
    answerRows().forEach(add);
    add(summary);
    activity("t-dim", "ready"); setStep(0); setCtx(last.ctx); setRate(last.pp, last.tg, true);
    setInput("");
    shell().forEach(({ cmd, rows }) => [`$ ${esc(cmd)}`, ...rows].forEach(add));
    term.classList.add("in-shell");
  };

  async function play() {
    const id = ++run;
    term.classList.remove("in-shell");
    out.innerHTML = ""; placeholder.textContent = idleHint; setInput("");
    activity("t-dim", "ready"); setStep(0); setCtx(2800); setRate(null, null);
    if (reduced) return finalState();

    bannerRows().forEach(add);
    await sleep(700, id);
    for (let i = 1; i <= prompt.length; i++) { setInput(prompt.slice(0, i)); if (i % 3 === 0) await sleep(24, id); }
    await sleep(350, id);
    setInput(""); placeholder.textContent = busyHint;
    add(user(prompt));
    add("");

    const thinking = async (secs) => {
      const row = add("");
      const shown = Math.min(secs, 1.5) * 1000, start = performance.now();
      while (performance.now() - start < shown) {
        const s = ((performance.now() - start) / 1000).toFixed(0);
        row.innerHTML = `<span class="t-think">⠿ thinking… ${s}s (Tab to unfold)</span>`;
        activity("t-purple", "thinking", `${s}s`);
        await sleep(90, id);
      }
      row.innerHTML = `<span class="t-think">▸ Thought for ${secs.toFixed(1)}s (Tab to unfold)</span>`;
    };
    // The tokens a step writes, at its recorded rate, the pauses over 1.5 s shortened.
    const writing = (s) => { activity(s.tool ? "t-blue" : "t-yellow", s.tool ? `composing ${s.tool}` : "answering"); return sleep(Math.min(s.gen / s.tg, 1.5) * 1000, id); };

    try {
      for (const [i, s] of steps.entries()) {
        setStep(i + 1);
        activity("t-aqua", "reading");
        await sleep(240, id);
        if (s.think) await thinking(s.think);
        if (s.say) add(md(s.say));
        if (s.steer) {
          activity("t-blue", `composing ${s.tool}`);
          for (let k = 1; k <= s.steer.length; k++) { setInput(s.steer.slice(0, k)); await sleep(24, id); }
          await sleep(300, id);
          setInput(""); setStep(i + 1, true);
        }
        await writing(s);
        setRate(s.pp, s.tg);
        for (const l of s.lines) { add(l); await sleep(l.includes('class="half') ? 60 : 200, id); }
        setCtx(s.ctx);
        await sleep(220, id);
      }
      setStep(steps.length + 1);
      activity("t-aqua", "reading");
      await sleep(240, id);
      activity("t-yellow", "answering");
      // Stream the answer in ~4-character tokens at the recorded rate.
      for (const [n, html] of answerRows().entries()) {
        const row = add("");
        const text = answer[n];
        for (let k = 4; k < text.length + 4; k += 4) { row.textContent = text.slice(0, k); await sleep(1000 / last.tg, id); }
        row.innerHTML = html;
      }
      add(summary);
      setCtx(last.ctx); setRate(last.pp, last.tg, true);
      activity("t-dim", "ready"); setStep(0);
      placeholder.textContent = idleHint;
      await sleep(2500, id);
      term.classList.add("in-shell");
      add("");
      for (const { cmd, rows } of shell()) {
        const line = add("$ ");
        for (let k = 1; k <= cmd.length; k++) { line.textContent = `$ ${cmd.slice(0, k)}`; await sleep(24, id); }
        await sleep(400, id);
        for (const row of rows) { add(row); await sleep(120, id); }
        await sleep(600, id);
      }
    } catch { /* a newer play() took over */ }
  }

  $("#replay-again").addEventListener("click", play);
  const io = new IntersectionObserver((es) => {
    if (es.some((e) => e.isIntersecting)) { io.disconnect(); play(); }
  }, { threshold: 0.3 });
  io.observe(term);

  // ---------- charts ----------
  const tip = $("#tip");
  const showTip = (e, html) => {
    tip.innerHTML = html; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let x = e.clientX + 14, y = e.clientY + 14;
    if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
    if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 14;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  };
  const hideTip = () => (tip.hidden = true);

  // Measured figures live in index.html's #bench block; `site-check.py` holds
  // `today` equal to docs/benchmarks.md.
  const bench = JSON.parse($("#bench").textContent);
  // nuclis today: per phase, each model's rate at every prompt length.
  const CTX = ["512", "4096", "16384", "32639", "65407"];
  const CTX_OPACITY = [0.22, 0.4, 0.6, 0.8, 1];
  const todayNames = bench.today.map((r) => r.model);
  const byCtx = (rows, pick, keys) => Object.fromEntries(keys.map((c) => [c, rows.map((r) => pick(r)[c])]));
  // [off, on] decode tokens/s, and each entry's draft length
  const specNames = bench.speculative.map((r) => r.model);
  const specDraft = bench.speculative.map((r) => r.draft);
  const SPEC_CTX = ["512", "32639"];
  const spec = byCtx(bench.speculative, (r) => r, SPEC_CTX);
  const specRatio = byCtx(bench.speculative, (r) => r.ratio, SPEC_CTX);

  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    parent?.append(n);
    return n;
  };
  const niceMax = (v) => {
    const step = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 2, 2.5, 5, 10]) if (m * step >= v) return m * step;
  };

  // A dumbbell chart drawn at the host's pixel width; its marks persist across
  // filter changes so they can move, and it rebuilds when the width changes.
  function dumbbell(host, { rows, ratioHead, kinds }) {
    let marks, grid, Wd, L, H, last;
    // The right margin holds the ratio column; a long heading needs more of it.
    const R = ratioHead.length > 12 ? 132 : 92, top = 34;
    const move = (n, x, y) => { n.style.transform = `translate(${x}px, ${y}px)`; };

    function build() {
      host.replaceChildren();
      Wd = Math.max(host.clientWidth, 280);
      // Narrow hosts put each row's label above its marks instead of beside them.
      const narrow = Wd < 480;
      const rowH = narrow ? 66 : 56;
      L = narrow ? 8 : Math.min(180, Math.round(Wd * 0.3));
      H = top + rows.length * rowH + 4;
      const svg = el("svg", { viewBox: `0 0 ${Wd} ${H}`, width: Wd, height: H, role: "img", "aria-label": ratioHead }, host);
      grid = el("g", {}, svg);
      el("text", { x: Wd, y: 14, "text-anchor": "end", class: "axis" }, svg).textContent = ratioHead;
      marks = rows.map((name, i) => {
        const y = top + i * rowH + rowH / 2 + (narrow ? 10 : 0);
        el("text", { x: 0, y: narrow ? y - 16 : y + 5, class: "row-label" }, svg).textContent = name;
        const link = el("rect", { x: 0, y: y - 1, width: 1, height: 2, class: "link" }, svg);
        const dots = kinds.map((k) => {
          const g = el("g", {}, svg);
          el("circle", { r: 7, cx: 0, cy: 0, fill: k.fill, "fill-opacity": k.op ?? 1, stroke: k.stroke ?? "var(--surface)", "stroke-width": k.sw ?? 2 }, g);
          return g;
        });
        const ratio = el("text", { x: Wd, y: y + 5, "text-anchor": "end", class: "ratio" }, svg);
        const hit = el("rect", { x: 0, y: top + i * rowH, width: Wd, height: rowH, class: "hit" }, svg);
        return { y, link, dots, ratio, hit };
      });
    }

    function update(data, fmtTip, fmtRatio) {
      last = [data, fmtTip, fmtRatio];
      // A row with a length that was not measured (null) draws no marks.
      const max = niceMax(Math.max(...data.flat().filter((v) => v != null)));
      const x = (v) => L + (v / max) * (Wd - L - R - 16);
      grid.replaceChildren();
      for (let t = 0; t <= 4; t++) {
        const v = (max / 4) * t, gx = x(v);
        el("line", { x1: gx, x2: gx, y1: top - 6, y2: H, class: "grid" }, grid);
        el("text", { x: gx, y: 14, "text-anchor": "middle", class: "axis" }, grid).textContent = +v.toFixed(1);
      }
      data.forEach((vals, i) => {
        const m = marks[i];
        const present = vals.filter((v) => v != null);
        if (!present.length) {
          m.link.style.opacity = 0;
          m.dots.forEach((d) => { d.style.opacity = 0; });
          m.ratio.textContent = "not measured";
          m.ratio.classList.remove("lose");
          m.hit.onmousemove = null;
          return;
        }
        vals.forEach((v, j) => {
          if (v == null) {
            m.dots[j].style.opacity = 0;
          } else {
            m.dots[j].style.opacity = "";
            move(m.dots[j], x(v), m.y);
          }
        });
        if (present.length >= 2) {
          const a = x(Math.min(...present)), b = x(Math.max(...present));
          m.link.style.opacity = "";
          m.link.style.transform = `translateX(${a}px) scaleX(${Math.max(b - a, 1)})`;
        } else {
          m.link.style.opacity = 0;
        }
        const [txt, win] = fmtRatio(vals, i);
        m.ratio.textContent = txt;
        m.ratio.classList.toggle("lose", !win);
        m.hit.onmousemove = (e) => showTip(e, fmtTip(vals, i));
        m.hit.onmouseleave = hideTip;
      });
    }

    build();
    let w = host.clientWidth;
    const ro = new ResizeObserver(() => {
      if (Math.abs(host.clientWidth - w) < 8) return;
      w = host.clientWidth;
      build(); update(...last); styleMoves(host);
    });
    ro.observe(host);
    update.destroy = () => ro.disconnect();
    return update;
  }

  const anim = reduced ? "" : "transform .45s cubic-bezier(.3,.7,.2,1)";
  const styleMoves = (host) => host.querySelectorAll("g, .link").forEach((n) => (n.style.transition = anim));

  // nuclis today: one dot per prompt length, the shortest faintest; the ratio
  // is how much of the 512-token rate is left at 65,407.
  const todayHost = $("#chart-today");
  const todayUpdate = dumbbell(todayHost, {
    rows: todayNames, ratioHead: "65,407 ÷ 512",
    kinds: CTX_OPACITY.map((op) => ({ fill: "var(--chart-n)", op })),
  });
  let phase = "decode";
  const drawToday = () => todayUpdate(bench.today.map((r) => CTX.map((c) => r[phase][c])),
    (vals, i) => `<b>${todayNames[i]}</b>, ${phase}<br>${CTX.map((c, k) => `${(+c).toLocaleString("en")}: ${vals[k].toFixed(2)} tok/s`).join("<br>")}`,
    (vals) => [`${(vals[4] / vals[0]).toFixed(2)}×`, true]);
  drawToday(); styleMoves(todayHost);
  document.querySelectorAll("[data-phase]").forEach((b) => b.addEventListener("click", () => {
    b.parentElement.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    phase = b.dataset.phase; drawToday();
  }));

  // speculation off -> on
  const specHost = $("#chart-spec");
  const specUpdate = dumbbell(specHost, {
    rows: specNames, ratioHead: "on ÷ off",
    kinds: [{ fill: "var(--surface)", stroke: "var(--slate)", sw: 2 }, { fill: "var(--chart-n)" }],
  });
  let sctx = "512";
  const drawSpec = () => specUpdate(spec[sctx],
    ([off, on], i) => `<b>${specNames[i]}</b>, draft ${specDraft[i]}<br>${(+sctx).toLocaleString()} tokens<br>off ${off.toFixed(1)} tok/s<br>on ${on.toFixed(1)} tok/s`,
    // recorded ratio, from unrounded rates
    ([off, on], i) => [`${specRatio[sctx][i]}×`, on >= off]);
  drawSpec(); styleMoves(specHost);
  document.querySelectorAll("[data-sctx]").forEach((b) => b.addEventListener("click", () => {
    b.parentElement.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    sctx = b.dataset.sctx; drawSpec();
  }));

  // long context (64K-512K) on 48 GB
  const longHost = $("#chart-long");
  const longLegend = $("#long-legend");
  if (longHost && bench.longContext) {
    const lc = bench.longContext;
    let lcModel = "qwen4";
    let lcMetric = "memory";
    let longUpdate = null;

    const dotRing = (stroke, sw = 2) => ({ fill: "var(--surface)", stroke, sw });
    const dotSolid = { fill: "var(--chart-n)" };

    const drawLong = () => {
      longUpdate?.destroy();
      const rows = lc[lcModel];
      if (lcModel === "qwen4" && lcMetric === "memory") {
        longLegend.innerHTML =
          `<span><i class="dot dot-fp8"></i>fp8_e4m3 RAM</span>` +
          `<span><i class="dot dot-n"></i>fp8_e4m3 + ssd</span>`;
        longUpdate = dumbbell(longHost, {
          rows: rows.map((r) => r.ctx),
          ratioHead: "ssd session",
          kinds: [dotRing("var(--chart-n)", 2.5), dotSolid],
        });
        longUpdate(
          rows.map((r) => [r.fp8_ram_gib, r.ssd_ram_gib]),
          (_, i) => {
            const r = rows[i];
            return `<b>Qwen4 35B-A3B, ${r.ctx}</b> (${r.ssd_prompt} prompt tok)<br>` +
              `fp8_e4m3 RAM: ${r.fp8_ram_gib.toFixed(2)} GiB<br>` +
              `fp8_e4m3 + ssd (${r.ssd_pool_mib} MiB): ${r.ssd_ram_gib.toFixed(2)} GiB` +
              ` (${r.ssd_peak_rss_gib.toFixed(2)} GiB peak RSS)<br>` +
              `needle: ${r.needle}`;
          },
          (_, i) => [`${rows[i].ssd_ram_gib.toFixed(2)} GiB`, true],
        );
      } else if (lcModel === "qwen4" && lcMetric === "decode") {
        longLegend.innerHTML =
          `<span><i class="dot dot-fp8"></i>fp8_e4m3 RAM</span>` +
          `<span><i class="dot dot-n"></i>fp8_e4m3 + ssd (512K cold)</span>`;
        longUpdate = dumbbell(longHost, {
          rows: rows.map((r) => r.ctx),
          ratioHead: "ssd hit",
          kinds: [dotRing("var(--chart-n)", 2.5), dotSolid],
        });
        longUpdate(
          rows.map((r) => [r.fp8_decode, r.ssd_decode]),
          (_, i) => {
            const r = rows[i];
            return `<b>Qwen4 35B-A3B, ${r.ctx}</b> (${r.ssd_prompt} prompt tok)<br>` +
              `fp8_e4m3 RAM: ${r.fp8_decode.toFixed(2)} tok/s decode<br>` +
              `fp8_e4m3 + ssd (${r.ssd_pool_mib} MiB): ${r.ssd_decode.toFixed(2)} tok/s` +
              `${r.ssd_decode_note ? ` (${r.ssd_decode_note})` : ""}, ${r.ssd_pp.toFixed(1)} tok/s pp, ${r.ssd_hit_pct.toFixed(1)}% hit` +
              `${r.bench_decode != null ? `<br>bench: ${r.bench_decode.toFixed(2)} tok/s (${r.bench_ratio}× vs off, ${r.bench_hit_pct.toFixed(1)}% hit)` : ""}<br>` +
              `needle: ${r.needle}`;
          },
          (_, i) => [`${rows[i].ssd_hit_pct.toFixed(1)}%`, true],
        );
      } else if (lcModel === "inkling2" && lcMetric === "memory") {
        longLegend.innerHTML =
          `<span><i class="dot dot-n"></i>fp8_e4m3 + ssd session</span>` +
          `<span><i class="dot dot-off"></i>peak RSS</span>`;
        longUpdate = dumbbell(longHost, {
          rows: rows.map((r) => r.ctx),
          ratioHead: "ssd session",
          kinds: [dotSolid, dotRing("var(--slate)", 2)],
        });
        longUpdate(
          rows.map((r) => [r.ssd_ram_gib, r.ssd_peak_rss_gib]),
          (_, i) => {
            const r = rows[i];
            return `<b>Inkling 2 Mini, ${r.ctx}</b> (${r.ssd_prompt} prompt tok${r.note ? `, ${r.note}` : ""})<br>` +
              `pool: ${r.ssd_pool_mib} MiB<br>` +
              `session: ${r.ssd_ram_gib.toFixed(2)} GiB<br>` +
              `peak RSS: ${r.ssd_peak_rss_gib.toFixed(2)} GiB<br>` +
              `needle: ${r.needle}`;
          },
          (_, i) => [`${rows[i].ssd_ram_gib.toFixed(2)} GiB`, true],
        );
      } else {
        longLegend.innerHTML = `<span><i class="dot dot-n"></i>fp8_e4m3 + ssd</span>`;
        longUpdate = dumbbell(longHost, {
          rows: rows.map((r) => r.ctx),
          ratioHead: "ssd hit",
          kinds: [dotSolid],
        });
        longUpdate(
          rows.map((r) => [r.ssd_decode]),
          (_, i) => {
            const r = rows[i];
            return `<b>Inkling 2 Mini, ${r.ctx}</b> (${r.ssd_prompt} prompt tok${r.note ? `, ${r.note}` : ""})<br>` +
              `decode: ${r.ssd_decode.toFixed(2)} tok/s<br>` +
              `prefill: ${r.ssd_pp.toFixed(1)} tok/s<br>` +
              `hit: ${r.ssd_hit_pct.toFixed(1)}% · needle: ${r.needle}`;
          },
          (_, i) => [`${rows[i].ssd_hit_pct.toFixed(1)}%`, true],
        );
      }
      styleMoves(longHost);
    };

    drawLong();
    document.querySelectorAll("[data-lc-model]").forEach((b) => b.addEventListener("click", () => {
      b.parentElement.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      lcModel = b.dataset.lcModel;
      drawLong();
    }));
    document.querySelectorAll("[data-lc-metric]").forEach((b) => b.addEventListener("click", () => {
      b.parentElement.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      lcMetric = b.dataset.lcMetric;
      drawLong();
    }));

    const renderTbl = (caption, head, rows) =>
      `<table><caption>${caption}</caption><thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${
        rows.map((r) => `<tr>${r.map((c, i) => (i ? `<td>${c}</td>` : `<th scope="row">${c}</th>`)).join("")}</tr>`).join("")}</tbody></table>`;
    const qHead = ["Context", "Prompt tok", "fp8 RAM", "fp8 dec", "ssd pool", "ssd RAM", "Peak RSS", "ssd pp", "ssd dec", "Hit", "Needle"];
    const qRows = lc.qwen4.map((r) => [
      r.ctx,
      r.ssd_prompt,
      `${r.fp8_ram_gib.toFixed(2)} GiB`,
      r.fp8_decode.toFixed(2),
      `${r.ssd_pool_mib} MiB`,
      `${r.ssd_ram_gib.toFixed(2)} GiB`,
      `${r.ssd_peak_rss_gib.toFixed(2)} GiB`,
      r.ssd_pp.toFixed(1),
      `${r.ssd_decode.toFixed(2)}${r.ssd_decode_note ? ` (${r.ssd_decode_note})` : ""}`,
      `${r.ssd_hit_pct.toFixed(1)}%`,
      r.needle,
    ]);
    const iHead = ["Context", "Prompt tok", "Pool", "Session", "Peak RSS", "Prefill", "Decode", "Hit", "Needle"];
    const iRows = lc.inkling2.map((r) => [
      r.note ? `${r.ctx} (${r.note})` : r.ctx,
      r.ssd_prompt,
      `${r.ssd_pool_mib} MiB`,
      `${r.ssd_ram_gib.toFixed(2)} GiB`,
      `${r.ssd_peak_rss_gib.toFixed(2)} GiB`,
      r.ssd_pp.toFixed(1),
      r.ssd_decode.toFixed(2),
      `${r.ssd_hit_pct.toFixed(1)}%`,
      r.needle,
    ]);
    const details = document.createElement("details");
    details.className = "chart-table";
    details.innerHTML = `<summary>Show the numbers: Qwen4 35B-A3B and Inkling 2 Mini up to 512K</summary><div class="table-scroll">${
      renderTbl("Qwen4 35B-A3B (UD-Q4_K_XL, MTP drafter on)", qHead, qRows) +
      renderTbl("Inkling 2 Mini (UD-Q4_K_XL, --kv fp8_e4m3 --kv-paging ssd, 8,192-tok Quest budget)", iHead, iRows)
    }</div>`;
    longHost.after(details);
  }

  // A table view of both charts for screen readers and anyone who wants the digits.
  const table = (host, caption, head, rows) => {
    const d = document.createElement("details");
    d.className = "chart-table";
    d.innerHTML = `<summary>${caption}</summary><div class="table-scroll"><table><thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${
      rows.map((r) => `<tr>${r.map((c, i) => (i ? `<td>${c}</td>` : `<th scope="row">${c}</th>`)).join("")}</tr>`).join("")}</tbody></table></div>`;
    host.after(d);
  };
  table(todayHost, "Show the numbers: tokens per second", ["Model", ...CTX.map((c) => (+c).toLocaleString("en"))],
    ["decode", "prefill"].flatMap((p) => bench.today.map((r) => [`${r.model}, ${p}`, ...CTX.map((c) => r[p][c].toFixed(2))])));
  table(specHost, "Show the numbers: off → on, tokens per second", ["Model", "Draft", "512", "32,639"],
    specNames.map((n, i) => [n, specDraft[i], ...["512", "32639"].map((c) => (spec[c][i] ? `${spec[c][i][0].toFixed(1)} → ${spec[c][i][1].toFixed(1)}` : "—"))]));

  // ---------- the engine strip: Qwen4 35B-A3B runs sparse attention where layer % 4 == 3 ----------
  const engine = $("#engine");
  const eg = gate(engine);
  const phaseEl = $("#eng-phase"), probeEl = $("#eng-probe"), streamEl = $("#eng-stream"), kernel = $("#kernel");
  const cols = [];
  let cached = 0;
  for (let i = 0; i < 40; i++) {
    const attn = i % 4 === 3;
    const el = document.createElement("div");
    el.className = "L " + (attn ? "attn" : "delta");
    el.innerHTML = `<i class="bar"></i><span class="mem">${attn ? "" : "<i></i>"}</span>`;
    el.addEventListener("mousemove", (e) => showTip(e, attn
      ? `<b>Layer ${i + 1}</b>, sparse attention<br>Its cache keeps one entry per token: ${cached} so far.`
      : `<b>Layer ${i + 1}</b>, Gated DeltaNet<br>Its state is the same size at any context length.`));
    el.addEventListener("mouseleave", hideTip);
    $("#layers").append(el);
    cols.push({ el, attn, mem: el.querySelector(".mem") });
  }
  const promptT = ["Why", " do", " the", " tests", " fail", "?"];
  const outT = ["It", " returns", " half", " the", " perimeter", ":", " width", " +", " height", "."];
  const chip = (t, cls) => { const s = document.createElement("span"); s.className = "tk " + cls; s.textContent = t; streamEl.append(s); return s; };

  const resetEngine = () => {
    cached = 0;
    cols.forEach((c) => { if (c.attn) c.mem.replaceChildren(); c.el.classList.remove("hot"); });
    streamEl.replaceChildren();
  };
  // One forward pass: a highlight crosses the layers; attention caches take `add`
  // entries, DeltaNet states update in place.
  const sweep = async (add, dur) => {
    const per = dur / 40;
    for (const [i, c] of cols.entries()) {
      c.el.classList.add("hot");
      if (i > 1) cols[i - 2].el.classList.remove("hot");
      if (c.attn) {
        for (let k = 0; k < add; k++) {
          const cell = document.createElement("i");
          cell.className = "new";
          c.mem.append(cell);
          setTimeout(() => cell.classList.remove("new"), 450);
        }
      } else {
        const st = c.mem.firstChild;
        st.classList.add("new");
        setTimeout(() => st.classList.remove("new"), 260);
      }
      if (i % 2 === 0 || i === 39)
        probeEl.innerHTML = `Layer ${String(i + 1).padStart(2, "0")} of 40, ${c.attn ? "sparse attention" : "DeltaNet"}: <span class="ok">✓ matches the reference</span>`;
      await nap(per);
    }
    cols.slice(-2).forEach((c) => c.el.classList.remove("hot"));
    cached += add;
  };
  const emit = async (t) => {
    kernel.classList.add("fire");
    const c = chip(t, "out fresh");
    await nap(260);
    kernel.classList.remove("fire");
    setTimeout(() => c.classList.remove("fresh"), 500);
  };
  const engineFinal = () => {
    resetEngine();
    cols.forEach((c) => { if (c.attn) for (let k = 0; k < promptT.length + outT.length - 1; k++) c.mem.append(document.createElement("i")); });
    cached = promptT.length + outT.length - 1;
    promptT.forEach((t) => chip(t, "in"));
    streamEl.append(Object.assign(document.createElement("span"), { className: "sep" }));
    outT.forEach((t) => chip(t, "out"));
    phaseEl.textContent = `${cached} entries in every attention cache. The DeltaNet states never grew.`;
    probeEl.innerHTML = `<span class="ok">✓ every layer matches the reference</span>`;
  };

  async function runEngine() {
    for (;;) {
      resetEngine();
      phaseEl.textContent = `Prefill: ${promptT.length} prompt tokens in one pass`;
      probeEl.innerHTML = "&nbsp;";
      await eg.pace(600);
      promptT.forEach((t) => chip(t, "in"));
      await eg.pace(500);
      await sweep(promptT.length, 1500);
      streamEl.append(Object.assign(document.createElement("span"), { className: "sep" }));
      await emit(outT[0]);
      phaseEl.textContent = "Decode: one token per pass, each one fed back in";
      for (const t of outT.slice(1)) {
        await eg.pace(240);
        await sweep(1, 620);
        await emit(t);
      }
      phaseEl.textContent = `${cached} entries in every attention cache. The DeltaNet states never grew.`;
      probeEl.innerHTML = `<span class="ok">✓ every layer matches the reference</span>`;
      await eg.pace(4500);
    }
  }
  if (reduced) engineFinal(); else runEngine();

  // ---------- the drafter: guesses in outline, kept in teal, the model's own token in amber ----------
  const draftEl = $("#draft"), dLine = $("#draft-line"), dTally = $("#draft-tally");
  const dg = gate(draftEl);
  const rounds = [
    { draft: ["def", " rect", "_per", "imeter", "(", "width", ","], keep: 7, model: " height" },
    { draft: ["):", " return", " width", " +", " height", " #", " ok"], keep: 2, model: " 2" },
    { draft: [" *", " (", "width", " +", " height", ")"], keep: 6, model: "end" },
  ];
  const total = rounds.reduce((n, r) => n + r.keep + 1, 0);
  const dchip = (t, cls) => {
    const s = document.createElement("span");
    s.className = "tk " + cls;
    s.textContent = t;
    dLine.append(s);
    return s;
  };
  const finalTally = `${total} tokens in ${rounds.length} passes of the big model. One at a time, it would take ${total}.`;
  async function runDraft() {
    for (;;) {
      dLine.replaceChildren();
      dTally.innerHTML = "&nbsp;";
      await dg.pace(900);
      for (const [r, round] of rounds.entries()) {
        dTally.textContent = `Pass ${r + 1}: the drafter guesses ${round.draft.length} tokens`;
        const guesses = [];
        for (const t of round.draft) { guesses.push(dchip(t, "guess")); await nap(80); }
        await dg.pace(650);
        for (const [j, g] of guesses.entries()) {
          if (j < round.keep) g.className = "tk kept";
          else if (j === round.keep) g.className = "tk no";
          else g.className = "tk gone";
          await nap(j < round.keep ? 110 : 40);
        }
        const m = dchip(round.model === "end" ? "end" : round.model, round.model === "end" ? "model end" : "model");
        dTally.textContent = `Pass ${r + 1}: kept ${round.keep} of ${round.draft.length}, and the model adds its own`;
        await dg.pace(900);
        guesses.forEach((g) => { if (g.classList.contains("no") || g.classList.contains("gone")) g.remove(); else g.className = "tk ok"; });
        m.classList.remove("model");
        if (round.model !== "end") m.classList.add("ok");
        await dg.pace(500);
      }
      dTally.textContent = finalTally;
      await dg.pace(4200);
    }
  }
  if (reduced) {
    rounds.forEach((r) => { r.draft.slice(0, r.keep).forEach((t) => dchip(t, "ok")); dchip(r.model, r.model === "end" ? "end" : "ok"); });
    dTally.textContent = finalTally;
  } else runDraft();

  // ---------- Decision Dungeons: one room at a time ----------
  // Questions paraphrase each dungeon's own description; the answers are the kinds, not results.
  const rooms = [
    ["Night Tower", "Clear the arrival on final to land?", "yes or no"],
    ["Autopilot driving", "Which maneuver at the merge?", "one option of several"],
    ["Inbox", "Is this message phishing?", "yes or no"],
    ["Ticket triage", "How urgent is this ticket?", "a level on a scale"],
    ["Logs", "Should this page on-call now?", "yes or no"],
    ["The Oracle", "Will the morning ferry sail?", "a probability"],
    ["Undercroft", "Which way, reading the map alone?", "one option of several"],
    ["Evensong", "Which chord goes under this note?", "one option of several"],
  ];
  const roomsEl = $("#dg-rooms");
  const room = document.createElement("span");
  room.className = "room";
  roomsEl.append(room);
  const showRoom = ([name, q, a]) => {
    room.innerHTML = `<span class="room-name">${name}</span><span class="room-q">${q}</span><span class="room-a"><i></i>answers with ${a}</span>`;
  };
  showRoom(rooms[0]);
  if (!reduced) {
    const rg = gate(roomsEl);
    (async () => {
      for (let i = 1; ; i = (i + 1) % rooms.length) {
        await rg.pace(2600);
        room.classList.add("fade");
        await nap(350);
        showRoom(rooms[i]);
        room.classList.remove("fade");
      }
    })();
  }
})();
