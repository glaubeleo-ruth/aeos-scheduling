/* 보고서 HTML 판의 웹 기능. PDF (인쇄)에는 보이지 않는다 (.web-only는 인쇄 때 숨김).
   목차와 현재 위치, 읽은 정도, 바로 가기 버튼, 그림·참고문헌 링크와 미리 보기, 그림 크게 보기,
   애니메이션 재생 버튼, 그림 모아 보기, 표 정렬. 외부 라이브러리 없이 동작한다. */
(function () {
  "use strict";
  const $ = (sel, el = document) => el.querySelector(sel);
  const $$ = (sel, el = document) => Array.from(el.querySelectorAll(sel));
  const make = (tag, cls, html) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html !== undefined) e.innerHTML = html;
    return e;
  };

  /* ---------- 그림: 이미지와 캡션을 figure로 묶는다 ---------- */
  const figures = [];
  $$("p.caption").forEach((cap) => {
    const label = $(".label", cap);
    const m = label && label.textContent.match(/그림\s*(\d+)/);
    if (!m) return;
    const n = +m[1];
    let prev = cap.previousElementSibling;
    if (!prev || !prev.querySelector("img")) return;
    const fig = make("figure", "fig");
    fig.id = "fig-" + n;
    cap.parentNode.insertBefore(fig, prev);
    fig.appendChild(prev);
    fig.appendChild(cap);
    const screenImg = $("img.screen-only", fig) || $("img", fig);
    const stillImg = $("img.print-only", fig);
    const title = cap.textContent.replace(/^그림\s*\d+\.\s*/, "").split(/(?<=[.다])\s/)[0];
    figures.push({ n, fig, img: screenImg, still: stillImg, title, caption: cap.textContent });
  });
  figures.sort((a, b) => a.n - b.n);
  const figByN = Object.fromEntries(figures.map((f) => [f.n, f]));

  /* ---------- 참고문헌: 번호에 id를 붙이고 돌아가기 링크 ---------- */
  const refHead = $$("h2").find((h) => h.textContent.trim().startsWith("참고문헌"));
  const refs = {};
  if (refHead) {
    let ol = refHead.nextElementSibling;
    while (ol && ol.tagName !== "OL") ol = ol.nextElementSibling;
    if (ol) {
      $$("li", ol).forEach((li, i) => {
        li.id = "ref-" + (i + 1);
        refs[i + 1] = li.textContent.trim();
        // 주소를 누를 수 있게
        li.innerHTML = li.innerHTML.replace(/(https?:\/\/[^\s<]+)/g, '<a href="$1" target="_blank" rel="noopener">$1</a>');
        const back = make("a", "ref-back web-only", "↩ 본문으로");
        back.href = "#";
        back.addEventListener("click", (e) => {
          e.preventDefault();
          if (back.dataset.from) document.getElementById(back.dataset.from)?.scrollIntoView({ behavior: "smooth", block: "center" });
          else window.scrollTo({ top: 0, behavior: "smooth" });
        });
        li.appendChild(back);
      });
    }
  }

  /* ---------- 본문의 "그림 N"과 [n]을 링크로 ---------- */
  let citeId = 0;
  const skip = (node) => node.parentElement.closest("code, pre, a, .label, h1, h2, h3, nav, ol li[id^='ref-'], .web-only, table thead");
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const texts = [];
  while (walker.nextNode()) {
    const t = walker.currentNode;
    if (!skip(t) && (/그림\s*\d+/.test(t.nodeValue) || /\[\d+(?:\s*,\s*\d+)*\]/.test(t.nodeValue))) texts.push(t);
  }
  texts.forEach((t) => {
    const html = t.nodeValue
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/그림 (\d+)/g, (all, n) => (figByN[n] ? `<a class="figref" href="#fig-${n}" data-fig="${n}">${all}</a>` : all))
      .replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (all, list) => {
        const parts = list.split(/\s*,\s*/).map((n) => (refs[n] ? `<a class="cite" href="#ref-${n}" data-ref="${n}" id="cite-${++citeId}">${n}</a>` : n));
        return "[" + parts.join(", ") + "]";
      });
    const span = make("span", null, html);
    t.parentNode.replaceChild(span, t);
    span.replaceWith(...span.childNodes);
  });
  // 참고문헌으로 갈 때 어디서 왔는지 기억 (↩ 본문으로)
  $$("a.cite").forEach((a) =>
    a.addEventListener("click", () => {
      const back = $(`#ref-${a.dataset.ref} .ref-back`);
      if (back) back.dataset.from = a.id;
    })
  );

  /* ---------- 미리 보기 (그림 썸네일, 참고문헌 내용) ---------- */
  const tip = make("div", "tip web-only");
  document.body.appendChild(tip);
  const showTip = (el, html) => {
    tip.innerHTML = html;
    tip.style.display = "block";
    const r = el.getBoundingClientRect();
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let x = Math.min(window.innerWidth - w - 12, Math.max(12, r.left + r.width / 2 - w / 2));
    let y = r.top - h - 10;
    if (y < 8) y = r.bottom + 10;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  };
  const hideTip = () => (tip.style.display = "none");
  $$("a.figref").forEach((a) => {
    a.addEventListener("mouseenter", () => {
      const f = figByN[a.dataset.fig];
      showTip(a, `<img src="${(f.still || f.img).src}" alt=""><div><b>그림 ${f.n}.</b> ${f.title}</div>`);
    });
    a.addEventListener("mouseleave", hideTip);
  });
  $$("a.cite").forEach((a) => {
    a.addEventListener("mouseenter", () => showTip(a, `<div><b>[${a.dataset.ref}]</b> ${refs[a.dataset.ref]}</div>`));
    a.addEventListener("mouseleave", hideTip);
  });

  /* ---------- 애니메이션 재생 버튼 ---------- */
  figures.forEach((f) => {
    if (!f.img || !/^data:image\/gif/.test(f.img.src) || !f.still) return;
    const gif = f.img.src;
    const bar = make("div", "anim-bar web-only");
    const restart = make("button", null, "⟲ 처음부터 재생");
    const toggle = make("button", null, "❚❚ 멈춤");
    let playing = true;
    restart.addEventListener("click", () => {
      f.img.src = "";
      f.img.src = gif;
      playing = true;
      toggle.textContent = "❚❚ 멈춤";
    });
    toggle.addEventListener("click", () => {
      if (playing) {
        f.img.src = f.still.src; // 마지막 장면
        toggle.textContent = "▶ 재생";
      } else {
        f.img.src = "";
        f.img.src = gif;
        toggle.textContent = "❚❚ 멈춤";
      }
      playing = !playing;
    });
    bar.append(restart, toggle, make("span", "hint", "그림을 누르면 크게 볼 수 있다"));
    f.img.insertAdjacentElement("afterend", bar);
  });

  /* ---------- 그림 크게 보기 (←, → 로 넘기기, Esc로 닫기) ---------- */
  const box = make("div", "lightbox web-only",
    '<button class="lb-close" aria-label="닫기">✕</button><button class="lb-prev" aria-label="이전 그림">‹</button>' +
    '<div class="lb-body"><img alt=""><div class="lb-cap"></div></div><button class="lb-next" aria-label="다음 그림">›</button>');
  document.body.appendChild(box);
  let cur = -1;
  const open = (i) => {
    cur = (i + figures.length) % figures.length;
    const f = figures[cur];
    $("img", box).src = f.img.src;
    $(".lb-cap", box).innerHTML = `<b>그림 ${f.n}.</b> ${f.caption.replace(/^그림\s*\d+\.\s*/, "")}`;
    box.classList.add("open");
    hideTip();
  };
  const close = () => box.classList.remove("open");
  figures.forEach((f, i) => {
    $$("img", f.fig).forEach((im) => {
      im.style.cursor = "zoom-in";
      im.addEventListener("click", () => open(i));
    });
  });
  $(".lb-close", box).addEventListener("click", close);
  $(".lb-prev", box).addEventListener("click", () => open(cur - 1));
  $(".lb-next", box).addEventListener("click", () => open(cur + 1));
  box.addEventListener("click", (e) => { if (e.target === box) close(); });
  document.addEventListener("keydown", (e) => {
    if (box.classList.contains("open")) {
      if (e.key === "Escape") close();
      if (e.key === "ArrowLeft") open(cur - 1);
      if (e.key === "ArrowRight") open(cur + 1);
    } else if (gallery.classList.contains("open") && e.key === "Escape") gallery.classList.remove("open");
  });

  /* ---------- 그림 모아 보기 ---------- */
  const gallery = make("div", "gallery web-only", '<div class="gal-inner"><div class="gal-head"><b>그림 모아 보기</b>' +
    '<button class="gal-close" aria-label="닫기">✕</button></div><div class="gal-grid"></div></div>');
  document.body.appendChild(gallery);
  figures.forEach((f) => {
    const card = make("a", "gal-card", `<img src="${(f.still || f.img).src}" alt=""><span><b>그림 ${f.n}.</b> ${f.title}</span>`);
    card.href = "#fig-" + f.n;
    card.addEventListener("click", () => gallery.classList.remove("open"));
    $(".gal-grid", gallery).appendChild(card);
  });
  $(".gal-close", gallery).addEventListener("click", () => gallery.classList.remove("open"));
  gallery.addEventListener("click", (e) => { if (e.target === gallery) gallery.classList.remove("open"); });

  /* ---------- 목차 (왼쪽 고정, 지금 읽는 절 표시) ---------- */
  const heads = $$("h2, h3").filter((h) => h.id);
  const nav = make("nav", "toc web-only", '<div class="toc-title">목차</div>');
  const links = new Map();
  heads.forEach((h) => {
    const a = make("a", h.tagName === "H2" ? "toc-h2" : "toc-h3", h.textContent);
    a.href = "#" + h.id;
    a.addEventListener("click", () => document.body.classList.remove("toc-open"));
    nav.appendChild(a);
    links.set(h, a);
  });
  document.body.appendChild(nav);
  const tocBtn = make("button", "toc-btn web-only", "☰ 목차");
  tocBtn.addEventListener("click", () => document.body.classList.toggle("toc-open"));
  document.body.appendChild(tocBtn);
  const spy = () => {
    let active = heads[0];
    for (const h of heads) if (h.getBoundingClientRect().top < 120) active = h;
    links.forEach((a) => a.classList.remove("active"));
    const a = links.get(active);
    if (a) {
      a.classList.add("active");
      const r = a.getBoundingClientRect(), nr = nav.getBoundingClientRect();
      if (r.top < nr.top + 40 || r.bottom > nr.bottom - 20) a.scrollIntoView({ block: "nearest" });
    }
  };

  /* ---------- 읽은 정도와 맨 위로 ---------- */
  const bar = make("div", "progress web-only");
  document.body.appendChild(bar);
  const top = make("button", "to-top web-only", "↑ 맨 위로");
  top.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));
  document.body.appendChild(top);
  const onScroll = () => {
    const h = document.documentElement;
    bar.style.width = (100 * h.scrollTop) / Math.max(1, h.scrollHeight - h.clientHeight) + "%";
    top.classList.toggle("show", h.scrollTop > 900);
    spy();
  };
  window.addEventListener("scroll", onScroll, { passive: true });

  /* ---------- 제목 아래 바로 가기 ---------- */
  const h1 = $("h1");
  if (h1) {
    const sec = (l) => $$("h2").find((h) => h.textContent.trim().startsWith(l + "."));
    const secA = sec("A"), secB = sec("B"), secC = sec("C"), secD = sec("D");
    const hero = make("div", "hero web-only");
    const btn = (label, sub, fn) => {
      const b = make("button", "hero-btn", `<b>${label}</b><span>${sub}</span>`);
      b.addEventListener("click", fn);
      hero.appendChild(b);
    };
    const go = (el) => () => el && el.scrollIntoView({ behavior: "smooth" });
    btn("A. 문제 정의", "왜 지금, 어떤 문제인가", go(secA));
    btn("B. 휴리스틱의 필요성", "정확해법의 한계", go(secB));
    if (secC) btn("C. 알고리즘 설계", "LR-DP의 연산자와 파라미터", go(secC));
    if (secD) btn("D. 결과 분석", "탐색 과정, 최적해 비교, 시나리오", go(secD));
    btn(`그림 ${figures.length}개 모아 보기`, "눌러서 그림으로 바로 가기", () => gallery.classList.add("open"));
    btn("참고문헌", `${Object.keys(refs).length}건`, go(refHead));
    const anchor = h1.closest(".cover") || h1.nextElementSibling; // 표지 뒤 (표지가 없으면 부제목 문단 뒤)
    anchor.insertAdjacentElement("afterend", hero);
  }

  /* ---------- 표 정렬 (머리를 누르면 그 열로 정렬) ---------- */
  $$("table").forEach((tbl) => {
    const body = tbl.tBodies[0];
    if (!body || body.rows.length < 5 || !tbl.tHead) return;
    tbl.classList.add("sortable");
    $$("th", tbl.tHead).forEach((th, col) => {
      th.title = "눌러서 정렬";
      let asc = true;
      th.addEventListener("click", () => {
        const rows = Array.from(body.rows);
        const key = (r) => {
          const s = r.cells[col].textContent.trim();
          const v = parseFloat(s.replace(/[,%]/g, "").replace(/^[^\d-]*/, ""));
          return isNaN(v) ? s : v;
        };
        rows.sort((a, b) => {
          const x = key(a), y = key(b);
          const c = typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y), "ko");
          return asc ? c : -c;
        });
        rows.forEach((r) => body.appendChild(r));
        $$("th", tbl.tHead).forEach((t) => t.classList.remove("asc", "desc"));
        th.classList.add(asc ? "asc" : "desc");
        asc = !asc;
      });
    });
  });

  onScroll();
})();

(function () {
  const lab = document.querySelector("#city-lab");
  if (!lab) return;
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const original = lab.cloneNode(true);
  let printCopy;
  window.addEventListener("beforeprint", () => {
    if (!lab.isConnected || printCopy) return;
    printCopy = original.cloneNode(true);
    lab.replaceWith(printCopy);
  });
  window.addEventListener("afterprint", () => {
    if (printCopy) printCopy.replaceWith(lab);
    printCopy = null;
  });
  const all = selector => [...lab.querySelectorAll(selector)];
  const tracks = all(".pass-track");
  const lengths = tracks.map(track => track.getTotalLength());
  const sats = all(".pass-satellite"), beams = all(".pass-beams path");
  const halos = all(".view-halo"), rows = all(".pass-row");
  const cards = all(".city-demo > div"), caption = lab.querySelector(".pass-caption");
  const shots = [3.9, 10.2, 7.9];
  const windows = [[1.9,5.8],[8.4,12],[5.7,10]];
  const cities = [[250,109],[381,287]];
  const body = sats[0].querySelector(".pointing-body");
  const note = lab.querySelector(".attitude-note");
  const bearing = (pos, city) => Math.atan2(city[1] - pos.y, city[0] - pos.x) * 180 / Math.PI;
  const atTime = seconds => tracks[0].getPointAtLength(lengths[0] * seconds / 12);
  const startAngle = bearing(atTime(4.9), cities[0]);
  const endAngle = bearing(atTime(11.9), cities[1]);
  const turnAngle = (endAngle - startAngle + 540) % 360 - 180;
  function pointCamera(pos, t, revised) {
    let angle = bearing(pos, cities[revised ? 1 : 0]);
    let message = "서울을 향한다.";
    if (revised) {
      message = "부산을 먼저 겨냥해 10.2초에 촬영하는 계획이다.";
    } else if (t >= 11.9) {
      const progress = Math.min(1, (t - 11.9) / 3);
      angle = bearing(pos, cities[1]) + 17 * (1 - progress) ** 2 * Math.cos(progress * Math.PI * 5);
      message = t >= 14.9 ? "14.9초 · 자세 안정 완료. 부산 시간창보다 2.9초 늦었다." :
        t >= 12 ? "12초에 부산 시간창이 닫혔다. 카메라는 아직 안정되는 중이다." :
        "부산 쪽으로 돌았다. 촬영 전 흔들림을 가라앉힌다.";
    } else if (t >= 4.9) {
      const progress = (t - 4.9) / 7;
      angle = startAngle + (turnAngle + 17) * progress * progress * (3 - 2 * progress);
      message = "서울 촬영을 마치고 부산 쪽으로 몸체를 돌리는 중이다.";
    } else if (t >= 3.9) {
      message = "서울 촬영 중 · 1초 동안 방향을 유지한다.";
    }
    body.setAttribute("transform", "rotate(" + angle + ")");
    note.hidden = false;
    note.textContent = "위성 1 카메라(노란 화살표) · " + message;
  }
  const firstMark = rows[1].querySelector(".pass-shot").cloneNode(true);
  firstMark.style.left = (shots[0] / 15 * 100) + "%";
  rows[0].querySelector(".pass-lane").append(firstMark);
  const firstLabel = document.createElement("small");
  firstLabel.textContent = "촬영 3.9초";
  rows[0].firstElementChild.append(firstLabel);
  let elapsed = 0, last = null, frame = 0, visible = false, phase = -1;
  function draw() {
    // 두 통과가 끝날 때마다 같은 시간 동안 점수와 촬영 표식을 유지한다.
    const passMs = 15000, holdMs = 4000, priceMs = 3000;
    const secondStart = passMs + holdMs + priceMs;
    const cycle = elapsed % (secondStart + passMs + holdMs);
    const stage = cycle < passMs + holdMs ? 0 : cycle < secondStart ? 1 : 2;
    const t = stage === 1 ? 15 : Math.min(15, (stage === 0 ? cycle : cycle - secondStart) / 1000);
    const choices = [stage === 2 ? 1 : 0, 2];
    if (phase !== stage) {
      phase = stage;
      cards.forEach((card,i) => card.classList.toggle("current-step", i === stage));
      rows.slice(0,3).forEach((row,i) => {
        const selected = choices.includes(i);
        row.querySelector(".pass-shot").hidden = !selected;
        row.querySelector("small").hidden = !selected;
      });
      caption.textContent = [
        "① 서울 가격 0점 · 두 위성이 서울을 선택한다. 같은 요청은 한 번만 세므로 계획 점수는 8점이다.",
        "② 서울 가격을 3점으로 올린다. 서울의 선택 점수는 8 − 3 = 5점으로 부산의 6점보다 낮아진다.",
        "③ 같은 통과 구간을 다시 본다. 위성 1은 부산, 위성 2는 서울을 선택해 계획 점수는 14점이다."
      ][stage];
      lab.querySelector("#city-map-desc").textContent = caption.textContent;
    }
    lab.style.setProperty("--pass-now", (t / 15 * 100) + "%");
    const inView = windows.map(([start,end]) => t >= start && t <= end);
    halos[0].style.opacity = Number(inView[0] || inView[2]);
    halos[1].style.opacity = Number(inView[1]);
    tracks.forEach((track,i) => {
      const pos = track.getPointAtLength(lengths[i] * Math.min(t, 12) / 12);
      sats[i].setAttribute("transform", "translate(" + pos.x + " " + pos.y + ")");
      if (i === 0) pointCamera(pos, t, stage === 2);
      const row = choices[i], city = cities[row === 1 ? 1 : 0];
      beams[i].setAttribute("d", inView[row] && !(i === 0 && stage !== 2 && t >= 4.9) ? "M" + pos.x + " " + pos.y + "L" + city.join(" ") : "");
    });
  }
  function finish() {
    cancelAnimationFrame(frame);
    observer.disconnect();
    lab.replaceWith(original);
  }
  function tick(now) {
    if (last !== null) elapsed += now - last;
    last = now;
    draw();
    frame = requestAnimationFrame(tick);
  }
  function update() {
    cancelAnimationFrame(frame);
    last = null;
    if (visible && !document.hidden && lab.isConnected) {
      lab.classList.add("pass-running");
      frame = requestAnimationFrame(tick);
    }
  }
  const observer = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; update(); });
  if (motion.matches) { finish(); return; }
  draw();
  observer.observe(lab.querySelector(".city-map"));
  document.addEventListener("visibilitychange", update);
  motion.addEventListener("change", () => { if (motion.matches) finish(); });
})();

const ottawaCase = document.querySelector(".ottawa-case");
if (ottawaCase && "IntersectionObserver" in window) {
  const observer = new IntersectionObserver(([entry]) => {
    ottawaCase.style.setProperty("--case-play", entry.isIntersecting ? "running" : "paused");
  }, {threshold: 0.35});
  observer.observe(ottawaCase);
}
