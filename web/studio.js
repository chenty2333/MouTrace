const stateNames = ['低速|Low', '移动|Moving', '快移|Fast', '未判定|Unknown'];
const stateColors = ['#dce2de', '#79b8a6', '#006b5a', '#f0ebe5'];
const actionColors = ['#347cbd', '#a3578a', '#b57939', '#b03b38', '#317b62', '#117d83', '#584d9a'];
const motifs = [
  '微动|Minimal',
  '投影伸缩|Extension',
  '直行|Travel',
  '大幅转向|Major turn',
  '小幅转向|Adjustment',
];
const motifColors = ['#9caaa5', '#a47baa', '#408f81', '#c68437', '#5484b4'];
const zonePct = (summary) => (summary.center_pct == null ? '—' : Number(summary.center_pct.toFixed(1)) + '%');
const percent = (m, n) => Math.round((100 * m) / n) + '%';
let timeline = 'moving',
  clipType = 'behavior';
function makeStudio() {
  const d = study.data,
    i = study.mouse,
    hasCm = Boolean(d.cm_per_px && d.cm_per_px > 0),
    vUnit = hasCm ? 'cm/s' : 'px/s',
    dUnit = hasCm ? 'cm' : 'px';
  const titles = { 3: '三鼠同场追踪|Three mice in motion', 5: '五鼠同场追踪|Five mice in motion' };
  $('fileName').textContent = d === demo ? L(titles[d.n] || '小鼠追踪|Mouse tracking') : d.name;
  const metaParts = [secs(d.N, d) + ' s', Number(d.fps.toFixed(2)) + ' fps'];
  if (d.arena_cm) metaParts.push(d.arena_cm + ' cm');
  if (d.meta?.stabilized) metaParts.push(L('已稳像|Stabilized'));
  $('fileMeta').textContent = metaParts.join('　·　');
  $('speedUnit').textContent = vUnit;
  segment(
    'layers',
    [
      ['path', 'path'],
      ['chart', '全程|Map'],
      ['pose', 'pose'],
      ['heat', 'heat'],
      ['clean', 'clean'],
    ],
    study.layer,
    (k) => {
      study.layer = k;
      $('map').hidden = k !== 'path';
      render(study.t);
    },
  );
  $('map').hidden = study.layer !== 'path';
  const top = $('individuals').scrollTop;
  $('individuals').replaceChildren();
  for (let j = -1; j < d.n; j++) {
    const b = document.createElement('button');
    b.className = 'itempill';
    press(b, j === i);
    b.innerHTML = j < 0 ? L('全部|All') : dotTag(hex[j]) + d.ids[j];
    b.onclick = () => mouseChoice(j);
    $('individuals').appendChild(b);
  }
  $('individuals').scrollTop = top;
  if (i < 0) {
    const hasZone = Array.isArray(d.summary) && d.summary.length === d.n;
    const cols = [
      '个体|ID',
      `速度 ${vUnit}|Speed ${vUnit}`,
      `路程 ${dUnit}|Path ${dUnit}`,
      ...(hasZone ? ['中心区|Center'] : []),
      '状态|State',
    ];
    put(
      'metrics',
      '<table class="mtable"><thead><tr>' +
        cols.map((k) => '<th>' + L(k) + '</th>').join('') +
        '</tr></thead><tbody>' +
        Array.from(
          d.ids,
          (id, j) =>
            '<tr data-i="' +
            j +
            '"><td>' +
            dotTag(hex[j]) +
            id +
            '</td><td></td><td></td>' +
            (hasZone ? '<td>' + zonePct(d.summary[j]) + '</td>' : '') +
            '<td></td></tr>',
        ).join('') +
        '</tbody></table>',
    );
    list('.mtable tr[data-i]').forEach((el) => (el.onclick = () => mouseChoice(+el.dataset.i)));
  } else {
    put(
      'metrics',
      '<div class="metricGrid">' +
        ['当前速度|Current speed', '累计路程|Distance so far', '身体朝向|Heading', '运动状态|Motion']
          .map((k) => '<div><div class="small">' + L(k) + '</div><b></b></div>')
          .join('') +
        '</div>',
    );
  }
  controls('controls');
  enableSeek($('velocity'));
  segment(
    'timelineTypes',
    [
      ['moving', '运动|Movement'],
      ['actions', '行为|Behavior'],
      ['posture', '姿态|Posture'],
    ],
    timeline,
    (k) => {
      timeline = k;
      makeTimeline();
      timelineFrame();
    },
  );
  segment(
    'clipTypes',
    [
      ['behavior', '行为候选|Behavior'],
      ['turn', '转身|Turns'],
      ['near', '邻近|Proximity'],
      ['review', '待核对|Review'],
    ],
    clipType,
    (k) => {
      clipType = k;
      makeClips();
    },
  );
  makeTimeline();
  makeClips();
  render(study.t);
}
function studioFrame() {
  const { data: d, t, mouse: i, layer } = study;
  drawScene($('video'), d, t, i, layer);
  if (layer === 'path') drawScene($('map'), d, t, i, 'chart');
  $('frameNo').textContent = L('帧 |Frame ') + String(t).padStart(3, '0') + ' / ' + (d.N - 1);
  const group = selectedIds(d, i),
    dUnit = d.cm_per_px > 0 ? 'cm' : 'px',
    distance = (j) => (d.firstSpeed[j] < 0 || t < d.firstSpeed[j] ? null : d.path[t][j]);
  if (i < 0) {
    list('.mtable tbody tr').forEach((tr, j) => {
      const f = tr.cells;
      f[1].textContent = metric(d.speed[t][j], d);
      f[2].textContent = metric(distance(j), d);
      f[f.length - 1].textContent = L(stateNames[d.states[t][j]]);
    });
  } else {
    const cells = list('.metricGrid b');
    const measure = (v, unit) => (v == null ? '—' : metric(v, d) + ' <small>' + unit + '</small>');
    cells[0].innerHTML = measure(d.speed[t][i], dUnit + '/s');
    cells[1].innerHTML = measure(distance(i), dUnit);
    const angle = d.pose.heading[t][i];
    cells[2].textContent = visible(d, t, i) && angle != null ? (Math.round(angle + 360) % 360) + '°' : '—';
    cells[3].textContent = L(stateNames[d.states[t][i]]);
  }
  list('#individuals button').forEach((button, k) => {
    button.classList.toggle('flagged', k > 0 && d.review[t][k - 1]);
  });
  const live = $('liveState');
  live.hidden = i < 0;
  if (i >= 0) {
    const quality = ['仅见中心|Center only', '仅见体轴|Axis only', '头尾可辨|Oriented'];
    const seen = visible(d, t, i);
    const motif = seen ? d.pose.motif[t][i] : -1;
    const neighbors = d.near
      .filter((e) => e.start <= t && e.stop > t && e.members.includes(i))
      .map((e) => otherMember(e, i, d.ids));
    const flags = d.eth.actions.filter((_, j) => seen && d.eth.states[t][i][j] === 1);
    const sum = d.summary?.[i];
    const zoneTag =
      sum?.center_pct != null
        ? isZh()
          ? `中心区 ${zonePct(sum)} (${sum.center_entries} 次)`
          : `Center ${zonePct(sum)} (${sum.center_entries} ${sum.center_entries === 1 ? 'entry' : 'entries'})`
        : null;
    live.textContent = [
      L(seen ? quality[d.pose.quality[t][i]] : '位置缺测|Position unavailable'),
      motif >= 0 ? L(motifs[motif]) : null,
      zoneTag,
      neighbors.length ? L('邻近 |Near ') + neighbors.join(', ') : null,
      flags.length ? L('候选 |Candidate ') + flags.map(L).join(' / ') : null,
      d.review[t][i] ? L('待核对|Review') : null,
    ]
      .filter(Boolean)
      .join(' · ');
  }
  speedPlot(group);
  timelineFrame();
}
function speedPlot(group) {
  const { data: d, t, mouse } = study,
    c = $('velocity').getContext('2d'),
    scale = unitScale(d);
  const W = 900,
    H = 230;
  const X = (k) => 10 + (k * (W - 22)) / Math.max(1, d.N - 1);
  if (d.plot?.mouse !== mouse) {
    const canvas = document.createElement('canvas');
    canvas.width = W;
    canvas.height = H;
    const bg = canvas.getContext('2d');
    let top = 0;
    for (const j of group) for (const row of d.speed) if (row[j] != null) top = Math.max(top, row[j] * scale);
    const unit = 10 ** Math.floor(Math.log10(top || 1)) / 5;
    const cap = Math.ceil(top / unit) * unit || 1;
    const Y = (v) => H - 47 - ((H - 72) * v) / cap;
    for (let k = 0; k <= 3; k++) {
      const y = Y((k * cap) / 3);
      path(
        bg,
        [
          [10, y],
          [887, y],
        ],
        '#3a4d49',
        1.4,
        k ? [5, 7] : [],
      );
    }
    for (const j of group) {
      const pts = d.speed.map((row, k) => (row[j] == null ? null : [X(k), Y(row[j] * scale)]));
      path(bg, pts, bright[j], group.length === 1 ? 4.6 : 3.2);
    }
    const ticks = Math.min(4, d.N - 1);
    for (let i = 0; i <= ticks; i++) {
      const index = ((d.N - 1) * i) / ticks;
      txt(
        bg,
        Number(secs(index, d)) + 's',
        X(index),
        H - 15,
        '#aebfbb',
        27,
        i === 0 ? 'left' : i === ticks ? 'right' : 'center',
        'monospace',
      );
    }
    txt(bg, String(+cap.toPrecision(3)), 9, 14, '#aebfbb', 25);
    d.plot = { mouse, canvas, Y };
  }
  c.clearRect(0, 0, W, H);
  c.drawImage(d.plot.canvas, 0, 0);
  path(
    c,
    [
      [X(t), 10],
      [X(t), H - 45],
    ],
    '#d8e5e3a0',
    2.3,
  );
  for (const j of group)
    if (d.speed[t][j] != null) circ(c, [X(t), d.plot.Y(d.speed[t][j] * scale)], 7.5, bright[j], '#12201e', 3);
}
function makeTimeline() {
  const { data: d, mouse: i } = study;
  const lines = [];
  const people = selectedIds(d, i);
  const legend = (col, name) => '<span class="tag"><i style="--id:' + col + '"></i>' + name + '</span>';
  if (timeline === 'actions') {
    d.eth.actions.forEach((name, k) => {
      const vals = d.eth.states.map((row, t) =>
        Math.max(...people.map((j) => (visible(d, t, j) ? row[j][k] : -1))),
      );
      lines.push([L(name), vals.map((v) => (v === 1 ? actionColors[k] : v === 0 ? '#dde2de' : '#f1f2ef'))]);
    });
    put(
      'timeLegend',
      legend('#117d83', L(people.length > 1 ? '任一个体触发|Any candidate' : '候选|Candidate')) +
        legend('#dde2de', L('未触发|Not detected')) +
        legend('#f1f2ef', L('缺测|Unavailable')),
    );
  } else {
    const post = timeline === 'posture',
      palette = post ? motifColors : stateColors,
      names = post ? motifs : stateNames;
    for (const j of people) {
      const data = post ? d.pose.motif : d.states;
      const values = data.map((row, t) =>
        post && !visible(d, t, j) ? '#eceeea' : palette[row[j]] || '#eceeea',
      );
      lines.push([dotTag(hex[j]) + '　' + d.ids[j], values]);
    }
    put(
      'timeLegend',
      names.map((key, k) => legend(palette[k], L(key))).join('') +
        (post ? legend('#eceeea', L('缺测|Unavailable')) : ''),
    );
  }
  put(
    'strips',
    lines
      .map(
        ([name]) =>
          '<div class="strip"><span>' +
          name +
          '</span><div class="track"><canvas width="1940" height="40"></canvas></div></div>',
      )
      .join('') +
      '<div class="strip"><span></span><div class="tickmarks">' +
      Array.from(
        { length: Math.min(5, d.N) + 1 },
        (_, j) => '<div>' + Number(secs((j * d.N) / Math.min(5, d.N), d)) + 's</div>',
      ).join('') +
      '</div></div>',
  );
  list('#strips canvas').forEach((el, j) => {
    enableSeek(el);
    const c = el.getContext('2d'),
      step = el.width / d.N;
    const colors = lines[j][1];
    for (let start = 0; start < colors.length;) {
      let end = start + 1;
      while (end < colors.length && colors[end] === colors[start]) end++;
      c.fillStyle = colors[start];
      c.fillRect(Math.round(start * step), 0, Math.round(end * step) - Math.round(start * step), el.height);
      start = end;
    }
  });
}
function timelineFrame() {
  $('strips').style.setProperty('--cursor', (100 * (study.t + 0.5)) / study.data.N + '%');
}
function makeClips() {
  const { data: d, mouse: i } = study;
  let items = [];
  if (clipType === 'behavior') {
    items = d.eth.bouts.map((e) => ({
      ...e,
      members: e.other >= 0 ? [e.mouse, e.other] : [e.mouse],
      ids: d.ids[e.mouse] + (e.other >= 0 ? ' → ' + d.ids[e.other] : ''),
      name: L(e.kind),
      color: actionColors[d.eth.actions.indexOf(e.kind)],
      layer: 'pose',
    }));
  } else if (clipType === 'turn') {
    items = d.pose.rotations.map((e) => ({
      ...e,
      members: [e.mouse],
      ids: d.ids[e.mouse],
      name: (e.turn > 0 ? '+' : '') + e.turn + '°',
      layer: 'pose',
    }));
  } else if (clipType === 'near') {
    const hasCm = Boolean(d.cm_per_px && d.cm_per_px > 0);
    items = d.near.map((e) => ({
      ...e,
      name: L('最近 |Min ') + metric(e.value, d) + (hasCm ? ' cm' : ' px'),
      layer: 'path',
      mouse: -1,
    }));
  } else {
    for (let j = 0; j < d.n; j++)
      for (let t = 0; t < d.N; t++) {
        if (!d.review[t][j]) continue;
        const start = t;
        while (t + 1 < d.N && d.review[t + 1][j]) t++;
        items.push({
          ids: d.ids[j],
          members: [j],
          start,
          stop: t + 1,
          mouse: j,
          name: L('待复核|Review'),
          layer: 'clean',
        });
      }
  }
  items = items.filter((e) => i < 0 || e.members.includes(i)).sort((a, b) => a.start - b.start);
  put(
    'clips',
    items.length
      ? items
          .map(
            (e, k) =>
              '<button class="clip" data-k="' +
              k +
              '">' +
              ic('circleplay') +
              '<span class="tag">' +
              dotTag(e.color || hex[e.mouse] || '#6e8377') +
              e.ids +
              '</span><span>' +
              e.name +
              '</span><span class="mono">' +
              secs(e.start, d) +
              '–' +
              secs(e.stop, d) +
              ' s</span></button>',
          )
          .join('')
      : '<p class="caption">' + L('暂无片段|No clips') + '</p>',
  );
  list('#clips button').forEach(
    (btn) =>
      (btn.onclick = () => {
        const e = items[+btn.dataset.k],
          pad = Math.max(1, Math.round(0.25 * d.fps));
        pause();
        study.layer = e.layer;
        study.rate = 0.5;
        study.mouse = e.mouse;
        study.t = Math.max(0, e.start - pad);
        makeStudio();
        $('player').scrollIntoView({
          block: 'center',
          behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
        });
        play(Math.min(d.N, e.stop + pad));
      }),
  );
}
$('expand').onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await $('player').requestFullscreen();
  } catch {
    $('player').classList.toggle('theater');
  }
};
addEventListener('keydown', (e) => {
  if (!ready || document.querySelector('dialog[open]') || e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.key === 'Escape') $('player').classList.remove('theater');
  if (e.target.matches('input,select,summary')) return;
  if (e.code === 'Space' && !e.target.matches('button')) {
    e.preventDefault();
    playing ? pause() : play();
  }
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    seek(study.t + (e.key === 'ArrowLeft' ? -1 : 1));
  }
});
