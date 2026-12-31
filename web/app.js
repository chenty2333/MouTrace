'use strict';
const $ = (id) => document.getElementById(id);
const list = (q, el = document) => [...el.querySelectorAll(q)];
const ic = (name) => '<svg class="ic" aria-hidden="true"><use href="#' + name + '"/></svg>';
const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
const hex = ['#2eaf9b', '#eb8555', '#548bea', '#aa79d5', '#c89c30'];
const bright = ['#69dac0', '#ffa578', '#8eb4ff', '#d2a6f3', '#f5d064'];
const tags = ['#007d6a', '#be5227', '#3866c9', '#8353af', '#996910'];
function hslHex(h, s, l) {
  s /= 100;
  l /= 100;
  const k = (n) => (n + h / 30) % 12;
  const a = s * Math.min(l, 1 - l);
  const f = (n) => Math.round(255 * (l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1))));
  return '#' + [f(0), f(8), f(4)].map((v) => v.toString(16).padStart(2, '0')).join('');
}
function ensurePalette(n) {
  for (let i = hex.length; i < n; i++) {
    const h = (i * 137.508 + 22) % 360;
    hex.push(hslHex(h, 64, 52));
    bright.push(hslHex(h, 78, 70));
    tags.push(hslHex(h, 68, 38));
  }
}
function otherMember(e, i, ids) {
  return ids[e.members.find((j) => j !== i)];
}
const visible = (d, t, i) => d.groups[t][i] > 0;
const unitScale = (d) => (d.cm_per_px > 0 ? d.cm_per_px : 1);
const metric = (v, d) => (Number.isFinite(v) ? (v * unitScale(d)).toFixed(1) : '—');
const selectedIds = (d, i) => (i < 0 ? d.indices : [i]);
const text = {
  explore: '上下探看|Scanning',
  groom: '自我理毛|Grooming',
  sniff_face: '面部嗅探|Face sniff',
  chase: '追逐|Chasing',
  approach: '接近|Approach',
  sniff: '一般嗅探|Sniffing',
  follow: '跟随|Following',
  path: '轨迹|Tracks',
  clean: '画面|Video',
  pose: '姿态|Pose',
  heat: '热图|Heatmap',
  busy: '分析繁忙，请稍后重试。|Busy. Try again shortly.',
  size: '视频须小于 10 MB。|Video must be under 10 MB.',
  duration: '最长 10 秒，最高 120 fps。|Maximum 10 s, 120 fps.',
  crop: '选区最短边须至少 48 像素。|Minimum arena side is 48 px.',
  area: '选区过大或分辨率过高。|Arena or resolution too large.',
  timeout: '分析超时，请缩短片段或缩小选区。|Analysis timed out. Try a shorter clip or tighter arena.',
  decode:
    '无法读取此视频，请确认格式正确（支持 MP4/MOV/AVI/MKV/WebM/WMV/MPG 等）。|Unreadable video format (supports MP4/MOV/AVI/MKV/WebM/WMV/MPG, etc.).',
  track: '追踪失败，请检查选区、数量和毛色。|Tracking failed. Check the arena, count and coat.',
  local: '本地分析服务未启动。|Local service unavailable.',
  network: '分析服务暂不可用。|Analysis service unavailable.',
};
let lang = 'zh',
  ready = false;
try {
  if (localStorage.getItem('moutrace.language') === 'en') lang = 'en';
} catch {}
const L = (s) => {
  let a = (text[s] || s).split('|');
  return lang === 'zh' ? a[0] : a[1] || a[0];
};
const isZh = () => lang === 'zh';
const press = (el, on) => el.setAttribute('aria-pressed', String(on));
const label = (el, s) => {
  el.setAttribute('aria-label', s);
};
const dotTag = (col) => '<i class="key" style="--id:' + col + '"></i>';
const secs = (t, d) => (t / d.fps).toFixed(d.fps > 100 ? 3 : 2);

function put(id, html) {
  $(id).innerHTML = html;
}
function segment(id, items, value, onClick) {
  const el = $(id);
  el.replaceChildren();
  for (const [key, name] of items) {
    const b = document.createElement('button');
    b.textContent = L(name);
    press(b, key === value);
    b.onclick = () => {
      for (const child of el.children) press(child, child === b);
      onClick(key);
    };
    el.append(b);
  }
}
function fillRange(input) {
  const v = (+input.value - +input.min) / Math.max(1, +input.max - +input.min);
  input.style.setProperty('--pc', v * 100 + '%');
}
function localize() {
  document.documentElement.lang = isZh() ? 'zh-CN' : 'en';
  document.title = 'MouTrace';
  list('[data-t]').forEach((el) => (el.textContent = L(el.dataset.t)));
  list('[data-a]').forEach((el) => label(el, L(el.dataset.a)));
  for (const id of ['zh', 'en']) press($(id), lang === id);
  if (!ready) return;
  makeStudio();
  if ($('downloads').open) makeDownloads();
  if ($('upload').open && !$('error').hidden) $('error').textContent = L($('error').dataset.code);
}
function setLanguage(next) {
  lang = next;
  try {
    localStorage.setItem('moutrace.language', next);
  } catch {}
  localize();
}
$('zh').onclick = () => setLanguage('zh');
$('en').onclick = () => setLanguage('en');
localize();

function prepare(d) {
  d.n = d.ids.length;
  d.indices = Array.from(d.ids, (_, i) => i);
  ensurePalette(d.n);
  d.N = d.photos.length;
  d.firstSpeed = d.indices.map((i) => d.speed.findIndex((row) => row[i] != null));
  d.images = d.photos.map((data) => {
    const im = new Image();
    im.src = 'data:image/jpeg;base64,' + data;
    return im;
  });
  d.near = d.events.filter((e) => e.kind === 'near');
  return Promise.all(d.images.map((im) => im.decode())).then(() => d);
}
let study = { data: demo, t: 39, mouse: -1, rate: 1, layer: 'path' };
let playing = false,
  timer = 0,
  first = 0,
  since = 0,
  limit = 0;
function clockButtons() {
  const container = $('controls');
  const toggle = container.querySelector('button.play');
  if (!toggle) return;
  toggle.innerHTML = ic(playing ? 'pause' : 'play');
  label(toggle, L(playing ? '暂停|Pause' : '播放|Play'));
}
function pause() {
  cancelAnimationFrame(timer);
  playing = false;
  clockButtons();
}
function play(stop = 0) {
  pause();
  if (study.t >= study.data.N - 1 && !stop) render(0);
  limit = stop;
  first = study.t;
  since = performance.now();
  playing = true;
  clockButtons();
  function tick(time) {
    if (!playing) return;
    const next = first + Math.floor((Math.max(0, time - since) * study.rate * study.data.fps) / 1000);
    if (limit && next >= limit) {
      pause();
      render(limit - 1);
      return;
    }
    const f = next % study.data.N;
    if (study.t !== f) render(f);
    timer = requestAnimationFrame(tick);
  }
  timer = requestAnimationFrame(tick);
}
function seek(t) {
  pause();
  render(t);
}
function controls(id) {
  const { N } = study.data;
  const root = $(id);
  root.innerHTML =
    '<button class="play"></button>' +
    '<button class="prev">' +
    ic('previous') +
    '</button><button class="next">' +
    ic('next') +
    '</button>' +
    '<span class="clock"><b></b> <span>/ ' +
    secs(N, study.data) +
    ' s</span></span><input type="range" min="0" max="' +
    (N - 1) +
    '" step="1"><select></select>';
  const btn = (q) => root.querySelector(q);
  btn('.play').onclick = () => (playing ? pause() : play());
  label(btn('.prev'), L('上一帧|Previous frame'));
  label(btn('.next'), L('下一帧|Next frame'));
  btn('.prev').onclick = () => seek(study.t - 1);
  btn('.next').onclick = () => seek(study.t + 1);
  const input = btn('input');
  label(input, L('播放进度|Playback position'));
  input.oninput = () => seek(+input.value);
  const rate = btn('select');
  label(rate, L('播放速度|Playback speed'));
  for (const k of [0.25, 0.5, 0.75, 1, 1.5, 2]) {
    rate.add(new Option(k + '×', String(k)));
  }
  rate.value = study.rate;
  rate.onchange = () => {
    study.rate = +rate.value;
    if (playing) play(limit);
  };
  clockButtons();
}
function render(t) {
  const d = study.data;
  study.t = clamp(Math.round(t), 0, d.N - 1);
  const root = $('controls');
  const input = root.querySelector('input');
  input.value = study.t;
  fillRange(input);
  root.querySelector('.clock b').textContent = secs(study.t, d);
  studioFrame();
}

function showRecording(data) {
  pause();
  study = { data, t: 0, mouse: -1, layer: 'path', rate: 1 };
  timeline = 'moving';
  clipType = 'behavior';
  makeStudio();
  $('analysis').scrollIntoView({
    block: 'start',
    behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
  });
}

function mouseChoice(i) {
  study.mouse = i === study.mouse ? -1 : i;
  makeStudio();
}

function enableSeek(canvas) {
  const go = (e) => {
    const r = canvas.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width;
    const n = study.data.N;
    seek(canvas.id === 'velocity' ? ((x * 900 - 10) * (n - 1)) / 878 : Math.floor(x * n));
  };
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    go(e);
  };
  canvas.onpointermove = (e) => {
    if (canvas.hasPointerCapture(e.pointerId)) go(e);
  };
  canvas.style.touchAction = 'none';
}
