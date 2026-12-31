function save(blob, file) {
  const u = URL.createObjectURL(blob),
    a = document.createElement('a');
  a.href = u;
  a.download = file;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(u), 30000);
}
async function loadDemo() {
  try {
    if (!demo) {
      const response = await fetch('/demo.json');
      if (!response.ok) throw Error('demo');
      demo = await response.json();
    }
    if (ready) return;
    await prepare(demo);
    if (ready) return;
    ready = true;
    study.data = demo;
    $('export').disabled = false;
    $('player').setAttribute('aria-busy', 'false');
    makeStudio();
    if (!upload.open && !matchMedia('(prefers-reduced-motion: reduce)').matches) play();
  } catch {
    if (ready && study.data !== demo) return;
    const loader = $('player').querySelector('.loader');
    loader.className = 'load-failed';
    loader.textContent = L('示例加载失败|Demo unavailable');
    const retry = document.createElement('button');
    retry.textContent = L('重试|Retry');
    retry.onclick = () => location.reload();
    loader.append(' · ', retry);
  }
}
loadDemo();

let chosen = null,
  url = '',
  rect = null,
  cropSource = null,
  autoHint = null,
  request = null,
  previewTimer = 0,
  stamp = 0;
const upload = $('upload'),
  crop = $('crop'),
  raw = $('raw'),
  fileInput = $('input');
let restore = false;
function uploadError(key = '') {
  $('error').hidden = !key;
  $('error').dataset.code = key;
  $('error').textContent = key ? L(key) : '';
}
function uploadStep(name, message = '') {
  for (const id of ['choose', 'configure', 'progress']) $(id).hidden = name !== id;
  $('progressLabel').textContent = L(message);
}
function stopPreview() {
  clearTimeout(previewTimer);
  raw.onloadedmetadata = raw.onloadeddata = raw.onerror = null;
}
function clearUpload() {
  ++stamp;
  request?.abort();
  request = null;
  stopPreview();
  if (url) URL.revokeObjectURL(url);
  url = '';
  chosen = null;
  cropSource = null;
  crop.width = crop.height = 0;
  rect = null;
  autoHint = null;
  fileInput.value = '';
  raw.removeAttribute('src');
  raw.load();
  uploadError();
  uploadStep('choose');
}
for (const b of list('[data-upload]'))
  b.onclick = () => {
    restore = playing;
    pause();
    clearUpload();
    upload.showModal();
  };
list('[data-close]').forEach((b) => (b.onclick = () => b.closest('dialog').close()));
list('dialog').forEach(
  (d) =>
    (d.onclick = (e) => {
      if (e.target === d) {
        const box = d.getBoundingClientRect();
        if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom)
          d.close();
      }
    }),
);
upload.onclose = () => {
  clearUpload();
  if (restore) play(limit);
  restore = false;
};
$('change').onclick = clearUpload;

function drawCrop() {
  if (!cropSource) return;
  const c = crop.getContext('2d');
  c.drawImage(cropSource, 0, 0, crop.width, crop.height);
  const area = rect || autoHint?.roi;
  if (!area) return;
  const [x, y, w, h] = area,
    s = crop.width / Math.max(1, crop.clientWidth);
  c.save();
  c.beginPath();
  c.rect(0, 0, crop.width, crop.height);
  c.rect(...area);
  c.fillStyle = '#0c181c88';
  c.fill('evenodd');
  c.strokeStyle = '#0f7663';
  c.lineWidth = s * 2;
  c.strokeRect(...area);
  c.fillStyle = '#fcfffc';
  for (const X of [x, x + w]) for (const Y of [y, y + h]) c.fillRect(X - 3 * s, Y - 3 * s, 6 * s, 6 * s);
  c.restore();
}
function updateCrop() {
  crop.hidden = !cropSource;
  $('resetCrop').hidden = !cropSource;
  $('autoArea').hidden = !rect;
  $('autoCrop').hidden = !!autoHint;
  const info = rect ? null : autoHint;
  let status = L('实验区域 · 自动|Arena · Auto');
  if (rect) status = rect[2] + ' × ' + rect[3] + ' px';
  else if (!cropSource) status = L('本地预览不可用|Local preview unavailable');
  else if (info) {
    const coat = L({ mixed: '混色|Mixed', light: '浅色|Light', dark: '深色|Dark' }[info.coat]);
    const count = isZh()
      ? '约 ' + info.count + ' 只'
      : '~' + info.count + (info.count === 1 ? ' mouse' : ' mice');
    status = [count, coat, '~' + Math.round(info.length) + ' px'].join(' · ');
  }
  $('autoStatus').textContent = status;
  $('count').placeholder = L('自动|Auto') + (info ? ' (~' + info.count + ')' : '');
  $('length').placeholder = L('自动|Auto') + (info ? ' (~' + Math.round(info.length) + ' px)' : '');
  drawCrop();
}
function configure() {
  uploadStep('configure');
  updateCrop();
}
function resetFormDefaults(file) {
  $('upName').textContent = file.name;
  for (const key of ['count', 'threshold', 'length', 'arenaCm']) $(key).value = '';
  $('coat').value = 'auto';
  $('threshold').placeholder = L('自适应|Adaptive');
  $('arenaCm').placeholder = L('可选|Optional');
  $('configure').querySelector('details').open = false;
}
const VIDEO_EXT = /\.(mp4|m4v|mov|avi|mkv|webm|wmv|flv|mpg|mpeg|ts|m2ts|3gp|ogv|ogg|asf|vob|h264|hevc)$/i;
function chooseFile(f) {
  if (!f || !upload.open) return;
  clearUpload();
  if (f.size >= 10000000 || f.size === 0) return uploadError('size');
  if (!VIDEO_EXT.test(f.name) && !f.type?.startsWith('video/')) return uploadError('decode');

  // File selection stays local. Unsupported codecs can go straight to analysis
  // or the user can explicitly request a server-decoded preview.
  const id = stamp;
  chosen = f;
  resetFormDefaults(f);
  uploadStep('progress', '读取视频…|Reading video…');
  function preview() {
    if (stamp !== id || !upload.open) return;
    stopPreview();
    if (raw.readyState >= 2 && raw.videoWidth && raw.videoHeight) {
      cropSource = raw;
      crop.width = raw.videoWidth;
      crop.height = raw.videoHeight;
      configure();
    } else {
      submitVideo(true);
    }
  }
  raw.onloadedmetadata = () => {
    if (stamp !== id || !upload.open) return;
    if (Number.isFinite(raw.duration) && raw.duration > 10.001) {
      clearUpload();
      return uploadError('duration');
    }
    if (raw.videoWidth * raw.videoHeight > 4096 * 2160) {
      clearUpload();
      return uploadError('area');
    }
    if (Number.isFinite(raw.duration))
      $('upName').textContent = f.name + '　·　' + raw.duration.toFixed(2) + ' s';
  };
  raw.onloadeddata = raw.onerror = preview;
  previewTimer = setTimeout(preview, 5000);
  url = URL.createObjectURL(f);
  raw.src = url;
  raw.load();
}
fileInput.onchange = () => chooseFile(fileInput.files[0]);
const zone = $('drop');
zone.tabIndex = 0;
zone.setAttribute('role', 'button');
zone.onkeydown = (e) => {
  if (e.key === 'Enter' || e.code === 'Space') {
    e.preventDefault();
    fileInput.click();
  }
};
zone.ondragover = (e) => {
  e.preventDefault();
  zone.classList.add('over');
};
zone.ondragleave = () => zone.classList.remove('over');
zone.ondrop = (e) => {
  e.preventDefault();
  zone.classList.remove('over');
  chooseFile(e.dataTransfer.files[0]);
};
let startPoint;
function rawPosition(e) {
  const q = crop.getBoundingClientRect();
  return [
    Math.round(clamp((e.clientX - q.left) / q.width, 0, 1) * crop.width),
    Math.round(clamp((e.clientY - q.top) / q.height, 0, 1) * crop.height),
  ];
}
crop.onpointerdown = (e) => {
  if (!e.isPrimary || e.button !== 0) return;
  crop.setPointerCapture(e.pointerId);
  startPoint = rawPosition(e);
  uploadError();
};
crop.onpointermove = (e) => {
  if (!crop.hasPointerCapture(e.pointerId) || !startPoint) return;
  const [x, y] = rawPosition(e),
    [a, b] = startPoint;
  rect = [Math.min(a, x), Math.min(b, y), Math.abs(x - a), Math.abs(y - b)];
  updateCrop();
};
$('autoArea').onclick = () => {
  rect = null;
  uploadError();
  updateCrop();
};
$('resetCrop').onclick = () => {
  rect = [0, 0, crop.width, crop.height];
  uploadError();
  updateCrop();
};
async function submitVideo(preview) {
  if (!chosen || request || !upload.open) return;
  let route = '/inspect';
  if (!preview) {
    if (rect && Math.min(rect[2], rect[3]) < 48) return uploadError('crop');
    for (const key of ['count', 'threshold', 'length', 'arenaCm'])
      if (!$(key).checkValidity()) {
        if (key !== 'count') $('configure').querySelector('details').open = true;
        $(key).reportValidity();
        return;
      }
    route =
      '/analyze?' +
      new URLSearchParams({
        box: (rect || autoHint?.roi)?.join(',') || 'auto',
        count: $('count').value || 'auto',
        coat: $('coat').value || 'auto',
        threshold: $('threshold').value || 'auto',
        length: $('length').value || 'auto',
        arena_cm: $('arenaCm').value || 'auto',
      });
  }
  const token = stamp,
    current = () => stamp === token && upload.open;
  request = new AbortController();
  uploadError();
  uploadStep('progress', preview ? '识别实验区域…|Detecting arena…' : '分析中…|Analyzing…');
  try {
    const response = await fetch(endpoint + route, {
      method: 'POST',
      credentials: 'omit',
      body: chosen,
      headers: { 'Content-Type': 'application/octet-stream', 'X-MouTrace': 'clip' },
      signal: request.signal,
    });
    if (!current()) return;
    if (!response.ok) {
      const err = await response.text();
      if (!current()) return;
      configure();
      uploadError(Object.hasOwn(text, err) ? err : 'network');
      return;
    }
    const data = await response.json();
    if (!current()) return;
    if (preview) {
      const im = new Image();
      im.src = 'data:image/jpeg;base64,' + data.preview;
      await im.decode();
      if (!current()) return;
      cropSource = im;
      [crop.width, crop.height] = data.size;
      rect = null;
      autoHint = data;
      $('upName').textContent = chosen.name + '　·　' + data.duration.toFixed(2) + ' s';
      configure();
      return;
    }
    const result = await prepare(data);
    if (!current()) return;
    result.name = chosen.name;
    restore = false;
    upload.close();
    ready = true;
    $('export').disabled = false;
    $('player').setAttribute('aria-busy', 'false');
    showRecording(result);
  } catch (e) {
    if (e.name === 'AbortError' || !current()) return;
    configure();
    uploadError(e.name === 'TypeError' ? (endpoint ? 'local' : 'network') : 'decode');
  } finally {
    if (stamp === token) request = null;
  }
}
$('autoCrop').onclick = () => submitVideo(true);
$('analyze').onclick = () => submitVideo(false);
function makeDownloads() {
  const d = study.data;
  const box = $('exportList');
  box.replaceChildren();
  const types = {
    summary: '实验统计汇总 (含中心区)|Lab summary (with zones)',
    tracks: '逐帧轨迹|Tracks',
    pose: '身体姿态|Pose',
    ethogram: '逐帧行为|Behavior per frame',
    candidates: '行为候选|Behavior bouts',
    events: '运动与邻近|Motion and proximity',
    patterns: '姿态模式|Posture patterns',
  };
  const option = (name, tag, action) => {
    const el = document.createElement('button');
    el.innerHTML = '<span>' + L(name) + '</span><small>' + tag + '</small>' + ic('down');
    el.onclick = () => action(el);
    box.append(el);
  };
  option('当前画面|Current frame', 'PNG', () => {
    const frame = study.t;
    $('video').toBlob((blob) => {
      if (blob) save(blob, 'MouTrace-' + frame + '.png');
      else $('exportTip').textContent = L('图像导出失败。|Image export failed.');
    });
  });
  if (window.VideoEncoder && window.VideoFrame)
    option('当前图层视频|Video with current view', 'MP4', renderMovie);
  for (const [key, name] of Object.entries(types))
    if (d.tables && Object.hasOwn(d.tables, key))
      option(name, key + '.csv', () =>
        save(new Blob([d.tables[key]], { type: 'text/csv;charset=utf-8' }), key + '.csv'),
      );
  $('exportTip').textContent = '';
}
const downloadDialog = $('downloads');
$('export').onclick = () => {
  pause();
  makeDownloads();
  downloadDialog.showModal();
};
let cancelExport = null;
downloadDialog.onclose = () => cancelExport?.();
async function renderMovie(el) {
  if (cancelExport) return;
  const { data: d, mouse, layer } = study,
    canvas = document.createElement('canvas'),
    title = el.firstElementChild,
    old = title.textContent,
    time = (t) => Math.round((t * 1e6) / d.fps);
  canvas.width = canvas.height = 960;
  const config = {
    codec: d.fps <= 30 ? 'avc1.42001F' : d.fps <= 60 ? 'avc1.420028' : 'avc1.42002A',
    avc: { format: 'avc' },
    width: canvas.width,
    height: canvas.height,
    framerate: d.fps,
    bitrate: 4500000,
    latencyMode: 'quality',
  };
  let frames = 0,
    stopped = false,
    failure,
    encoder;
  const cancel = () => {
    stopped = true;
    if (encoder && encoder.state !== 'closed') encoder.close();
  };
  cancelExport = cancel;
  try {
    el.disabled = true;
    $('exportTip').textContent = '';
    const { supported } = await VideoEncoder.isConfigSupported(config);
    if (stopped) return;
    if (!supported) throw Error('H.264 unavailable');
    const file = new Mp4Muxer.ArrayBufferTarget();
    const muxer = new Mp4Muxer.Muxer({
      target: file,
      video: { codec: 'avc', width: canvas.width, height: canvas.height },
      fastStart: 'in-memory',
    });
    encoder = new VideoEncoder({
      output: (chunk, meta) => {
        if (stopped || failure) return;
        try {
          // AVC baseline has no B-frames. Some encoders omit chunk.duration.
          const timestamp = time(frames);
          if (Math.round((chunk.timestamp * d.fps) / 1e6) !== frames)
            throw Error('Unexpected frame timestamp');
          const data = new Uint8Array(chunk.byteLength);
          chunk.copyTo(data);
          muxer.addVideoChunkRaw(data, chunk.type, timestamp, time(frames + 1) - timestamp, meta);
          frames++;
        } catch (error) {
          failure = error;
        }
      },
      error: (error) => {
        failure = error;
      },
    });
    encoder.configure(config);
    for (let t = 0; t < d.N; t++) {
      if (stopped) return;
      if (failure) throw failure;
      drawScene(canvas, d, t, mouse, layer);
      const frame = new VideoFrame(canvas, { timestamp: time(t), duration: time(t + 1) - time(t) });
      try {
        encoder.encode(frame, { keyFrame: t % Math.max(1, Math.round(d.fps * 2)) === 0 });
      } finally {
        frame.close();
      }
      if (t % 8 === 0) {
        title.textContent = L('正在生成视频 |Rendering video ') + percent(t, d.N);
        do {
          await new Promise((resolve) => setTimeout(resolve, 10));
        } while (!stopped && !failure && encoder.encodeQueueSize > 12);
      }
    }
    await encoder.flush();
    if (stopped) return;
    if (failure || frames !== d.N) throw Error('Incomplete stream');
    muxer.finalize();
    save(new Blob([file.buffer], { type: 'video/mp4' }), 'MouTrace-' + layer + '.mp4');
  } catch {
    if (!stopped)
      $('exportTip').textContent = L(
        '视频导出失败，需要支持 H.264 编码的浏览器。|Video export failed. H.264 encoding is required.',
      );
  } finally {
    if (encoder && encoder.state !== 'closed') encoder.close();
    title.textContent = old;
    el.disabled = false;
    if (cancelExport === cancel) cancelExport = null;
  }
}
