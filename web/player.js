function path(ctx, points, color, width = 2, dash = []) {
  if (!points.length) return;
  ctx.beginPath();
  let started = false;
  for (const point of points) {
    if (point) {
      if (started) ctx.lineTo(...point);
      else ctx.moveTo(...point);
    }
    started = !!point;
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.setLineDash(dash);
  ctx.stroke();
  ctx.setLineDash([]);
}
function circ(ctx, [x, y], r, fill, stroke = null, w = 2) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = w;
    ctx.stroke();
  }
}
function txt(c, s, x, y, col, size, align = 'left', font = 'Arial, sans-serif') {
  c.font = '500 ' + size + 'px ' + font;
  c.textAlign = align;
  c.textBaseline = 'middle';
  c.fillStyle = col;
  c.fillText(s, x, y);
}
function transform(d, chart) {
  const [left, top, w, h] = chart ? d.roi : [...d.origin, ...d.view];
  const scale = (chart ? 506 : 600) / Math.max(w, h);
  const map = ([x, y]) => [300 + (x + 0.5 - left - w / 2) * scale, 300 + (y + 0.5 - top - h / 2) * scale];
  return { map, scale };
}
function drawChartField(ctx) {
  ctx.fillStyle = '#121b1b';
  ctx.fillRect(0, 0, 600, 600);
  for (let j = 0; j <= 22; j++)
    for (let k = 0; k <= 22; k++) {
      circ(ctx, [36 + 24 * j, 36 + 24 * k], 1.38, '#374947');
    }
  for (let x of [25, 575])
    for (let y of [25, 575]) {
      path(
        ctx,
        [
          [x + (x === 25 ? 18 : -18), y],
          [x, y],
          [x, y + (y === 25 ? 18 : -18)],
        ],
        '#73867f',
        1.7,
      );
    }
}
function heatLayer(d, sel) {
  if (d.heat?.mouse === sel) return d.heat.image;
  const canvas = document.createElement('canvas');
  const size = 400,
    radius = 36;
  canvas.width = canvas.height = size;
  const c = canvas.getContext('2d'),
    { map } = transform(d, false),
    counts = new Float32Array(size * size),
    people = selectedIds(d, sel);
  // Bin observed centers once, then apply the same Gaussian along each axis.
  for (let t = 0; t < d.N; t++)
    for (const i of people) {
      if (!visible(d, t, i)) continue;
      const [x, y] = map(d.smooth[t][i]).map((u) => Math.floor((u * size) / 600));
      if (x >= 0 && x < size && y >= 0 && y < size) counts[y * size + x]++;
    }
  const kernel = Float32Array.from({ length: radius + 1 }, (_, j) => Math.exp(-(j * j) / 275));
  function blur(src, dst, stride) {
    for (let k = 0; k < src.length; k++) {
      if (!src[k]) continue;
      const u = stride === 1 ? k % size : Math.floor(k / size);
      const lo = Math.max(-radius, -u),
        hi = Math.min(radius, size - 1 - u);
      for (let j = lo; j <= hi; j++) dst[k + j * stride] += src[k] * kernel[Math.abs(j)];
    }
  }
  const rows = new Float32Array(counts.length);
  blur(counts, rows, 1);
  counts.fill(0);
  blur(rows, counts, size);
  let max = 0;
  for (const v of counts) max = Math.max(max, v);
  const out = c.createImageData(size, size),
    palette = [
      [20, 78, 133],
      [14, 164, 180],
      [101, 207, 166],
      [255, 222, 103],
      [241, 102, 65],
    ];
  const peak = Math.log1p(max);
  for (let j = 0; j < counts.length; j++) {
    if (counts[j] < 0.003) continue;
    const v = (4 * Math.log1p(counts[j])) / peak;
    const idx = Math.min(3, Math.floor(v));
    for (let k = 0; k < 3; k++)
      out.data[j * 4 + k] = palette[idx][k] + (v - idx) * (palette[idx + 1][k] - palette[idx][k]);
    out.data[j * 4 + 3] = Math.min(224, v * 117);
  }
  c.putImageData(out, 0, 0);
  d.heat = { mouse: sel, image: canvas };
  return canvas;
}
const markerOptions = Array.from({ length: 16 }, (_, k) => {
  const a = (k * Math.PI) / 8;
  return [55 * Math.cos(a), 55 * Math.sin(a), Math.sin(a) * 3 + Math.abs(Math.cos(a) - 0.7)];
});
function markerSpot(pts, i, occupied) {
  const [x, y] = pts[i];
  let best = Infinity,
    out = null;
  for (const [dx, dy, bias] of markerOptions) {
    const px = x + dx,
      py = y + dy;
    let cost = bias;
    if (px < 23 || py < 23 || px > 577 || py > 577) cost += 1e5;
    for (const q of pts) {
      if (!q) continue;
      const d2 = (px - q[0]) ** 2 + (py - q[1]) ** 2;
      if (d2 < 53 ** 2) cost += (53 - Math.sqrt(d2)) ** 2;
    }
    for (const q of occupied) {
      const d2 = (px - q[0]) ** 2 + (py - q[1]) ** 2;
      if (d2 < 61 ** 2) cost += (61 - Math.sqrt(d2)) ** 2;
    }
    if (cost < best) {
      out = [px, py];
      best = cost;
    }
  }
  return out;
}
function chartLayer(d, sel, t, map) {
  const chosen = selectedIds(d, sel);
  // Keep the grid and accumulated paths offscreen. Sequential playback only
  // needs the new line segments. A backward seek rebuilds the earlier part.
  if (d.chart?.mouse !== sel || t < d.chart.t) {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 1040;
    const ctx = canvas.getContext('2d');
    ctx.scale(canvas.width / 600, canvas.height / 600);
    drawChartField(ctx);
    if (Array.isArray(d.zone_rect) && d.zone_rect.length === 4) {
      const [x0, y0, x1, y1] = d.zone_rect;
      path(
        ctx,
        [
          [x0, y0],
          [x1, y0],
          [x1, y1],
          [x0, y1],
          [x0, y0],
        ].map(map),
        '#4b746d',
        1.6,
        [7, 6],
      );
    }
    const trails = [];
    for (const i of chosen) {
      const pts = d.smooth.map((row, k) => (visible(d, k, i) ? map(row[i]) : null));
      trails[i] = pts;
      const first = pts.find(Boolean);
      if (!first) continue;
      path(ctx, pts, bright[i] + '65', 3.4);
      circ(ctx, first, 5.5, '#121b1b', bright[i], 2);
      for (let j = 0; j < pts.length; j += Math.max(1, Math.round(d.fps / 2)))
        if (pts[j]) circ(ctx, pts[j], 2.6, bright[i]);
    }
    d.chart = { mouse: sel, t: 0, canvas, ctx, trails };
  }
  const cache = d.chart;
  if (t > cache.t) {
    for (const i of chosen) path(cache.ctx, cache.trails[i].slice(cache.t, t + 1), bright[i], 4);
    cache.t = t;
  }
  return cache.canvas;
}
function drawScene(canvas, d, t, sel, layer) {
  const ctx = canvas.getContext('2d'),
    chart = layer === 'chart';
  const { map, scale } = transform(d, chart);
  ctx.save();
  ctx.scale(canvas.width / 600, canvas.height / 600);
  if (chart) {
    ctx.drawImage(chartLayer(d, sel, t, map), 0, 0, 600, 600);
  } else {
    ctx.fillStyle = '#121b1b';
    ctx.fillRect(0, 0, 600, 600);
    ctx.imageSmoothingQuality = 'high';
    const w = d.view[0] * scale,
      h = d.view[1] * scale;
    ctx.drawImage(d.images[t], 300 - w / 2, 300 - h / 2, w, h);
    if (layer === 'heat') {
      ctx.save();
      ctx.beginPath();
      ctx.rect(300 - w / 2, 300 - h / 2, w, h);
      ctx.clip();
      ctx.drawImage(heatLayer(d, sel), 0, 0, 600, 600);
      ctx.restore();
    }
  }
  const pts = d.xy[t].map((point, i) => (visible(d, t, i) ? map(point) : null));
  canvas._pts = chart && sel >= 0 ? pts.map((p, i) => (i === sel ? p : null)) : pts;
  canvas._labels = [];
  if (layer === 'clean') {
    ctx.restore();
    return;
  }
  const chosen = selectedIds(d, sel);
  if (layer === 'path') {
    const start = Math.max(0, t - Math.round(1.7 * d.fps));
    const step = Math.max(1, Math.ceil((t - start) / 16));
    for (const i of chosen) {
      const points = [];
      for (let j = start; j <= t; j++) {
        const current = visible(d, j, i) ? map(d.smooth[j][i]) : null;
        points.push(current);
        if (j > start && (j === t || (j - start) % step === 0)) {
          ctx.globalAlpha = 0.12 + (0.85 * (j - start)) / (t - start);
          path(ctx, points, tags[i], 4.7);
          points.length = 0;
          points.push(current);
        }
      }
    }
    ctx.globalAlpha = 1;
  }
  const occupied = [];
  for (const i of chosen) {
    if (!pts[i]) continue;
    const size = d.ids[i].length > 2 ? 14 : 20;
    const p = pts[i],
      col = chart ? bright[i] : tags[i];
    const q = markerSpot(pts, i, occupied);
    occupied.push(q);
    canvas._labels[i] = q;
    if (!chart) path(ctx, [p, q], '#ffffffe6', 3.2);
    path(ctx, [p, q], col, 1.8);
    if (layer === 'pose' && d.pose.quality[t][i] > 0) {
      const line = d.pose.line[t][i].map(map),
        directed = d.pose.quality[t][i] === 2;
      path(ctx, line, '#07120d', 6);
      path(ctx, line, directed ? bright[i] : '#eee', 3.8, directed ? [] : [6, 5]);
      if (directed) {
        circ(ctx, line[0], 7, 'white', '#07120d', 2.3);
        circ(ctx, line[2], 6, '#142626', 'white', 2.3);
        circ(ctx, line[1], 4, bright[i]);
      }
    } else {
      if (d.review[t][i] && !chart) {
        ctx.setLineDash([4, 4]);
        circ(ctx, p, 14, null, '#fff6cd', 2.1);
        ctx.setLineDash([]);
      }
      circ(ctx, p, chart ? 9 : 6, col, chart ? '#121b1b' : '#fff', 2.4);
    }
    if (chart) {
      circ(ctx, q, 17, '#121b1b', col, 2);
      txt(ctx, d.ids[i], q[0], q[1] + 0.5, col, size, 'center');
    } else {
      circ(ctx, q, 17, col, '#ffffffeb', 2.4);
      txt(ctx, d.ids[i], q[0], q[1] + 0.6, 'white', size, 'center');
    }
  }
  ctx.restore();
}
function canvasClick(e) {
  const canvas = e.currentTarget,
    rect = canvas.getBoundingClientRect();
  const x = ((e.clientX - rect.left) * 600) / rect.width,
    y = ((e.clientY - rect.top) * 600) / rect.height;
  const dist = (q) => (q ? Math.hypot(q[0] - x, q[1] - y) : Infinity);
  if (!canvas._pts) return;
  const choices = canvas._pts.map((p, i) => Math.min(dist(p), dist(canvas._labels[i])));
  const close = Math.min(...choices);
  mouseChoice(close < 49 ? choices.indexOf(close) : -1);
}
$('video').onclick = canvasClick;
$('map').onclick = canvasClick;
