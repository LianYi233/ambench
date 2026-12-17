// Copyright (c) 2026, The AM-Bench Contributors.
// SPDX-License-Identifier: Apache-2.0
'use strict';

const $ = (id) => document.getElementById(id);
const replay = window.__REPLAY__;
const blue = '#285ef5',
  teal = '#0aab92';
const icons = {
  prev: 'm15 6-6 6 6 6',
  next: 'm9 6 6 6-6 6',
  down: 'm6 9 6 6 6-6',
  info: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M12 11v6M12 7h.01',
  full: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  expand: 'M14 4h6v6m0-6-6 6M4 14v6h6m-6 0 6-6',
  swap: 'M3 7h17l-4-4M21 17H4l4 4',
  close: 'M6 6l12 12M18 6 6 18',
  camera: 'M4 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2Zm12 5 6-3v10l-6-3',
  layers: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  play: 'M7 4.5v15L20 12z',
  pause: 'M6 5h4v14H6zM14 5h4v14h-4z',
  back: 'M5 5v14m14-13L9 12l10 6z',
  forward: 'M19 5v14M5 6l10 6-10 6z',
  wave: 'M2 12h5l3-9 4 18 3-9h5',
  battery: 'M4 6h13q2 0 2 2v8q0 2-2 2H4q-2 0-2-2V8q0-2 2-2zM22 10v4M11 9l-3 3h5l-3 3',
  drone:
    'M8 8l8 8M8 16l8-8M9 6a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0M22 6a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0M9 18a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0M22 18a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0',
  history: 'M3 11a9 9 0 1 1 2 7M3 5v6h6M12 7v5l3 2',
  radio:
    'M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0M7 7a7 7 0 0 0 0 10M17 7a7 7 0 0 1 0 10M4 4a11 11 0 0 0 0 16M20 4a11 11 0 0 1 0 16',
};
function icon(key) {
  const fill = ['play', 'pause', 'back', 'forward'].includes(key) ? 'currentColor' : 'none';
  return `<svg class="ico" aria-hidden="true" viewBox="0 0 24 24" fill="${fill}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[key]}"/></svg>`;
}
document.querySelectorAll('[data-i]').forEach((el) => {
  el.innerHTML = icon(el.dataset.i);
  if (el.title) el.setAttribute('aria-label', el.title);
});

const statuses = {
  success: '任务成功',
  battery_depleted: '电量耗尽',
  timeout: '超时',
  running: '进行中',
  aborted: '中断',
  interrupted: '中断',
  failure: '未成功',
  unknown: '未记录',
  completed: '已结束',
};
const events = {
  ...statuses,
  contact: '首次接触',
  bilateral: '双指接触',
  grasped: '抓持并摘下',
  in_bin: '果实入盒',
  released: '夹爪分离',
  ...replay?.eventLabels,
};
const cameras = {
  scene_camera: '第三人称',
  ee_camera: '腕部相机',
  branch_camera: '枝头相机',
  base_camera: '机身相机',
};
const fixed = (n, k = 2) =>
  Number.isFinite(n) ? (Math.round((n + Number.EPSILON) * 10 ** k) / 10 ** k).toFixed(k) : '—';
const limit = (n, max) => Math.min(Math.max(n, 0), max);
const pad = (n) => String(n).padStart(2, '0');
function clock(time) {
  const ticks = Math.round(10 * time);
  return pad(Math.floor(ticks / 600)) + ':' + pad(Math.floor(ticks / 10) % 60) + '.' + (ticks % 10);
}
function node(tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
}
function tag(id, text, style = '') {
  $(id).hidden = !text;
  $(id).textContent = text || '';
  $(id).className = (id === 'mode' ? 'pill ' : 'tag push ') + style;
}
let toastTimer;
function toast(message) {
  $('toast').textContent = message;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($('toast').hidden = true), 4500);
}
async function api(path) {
  const response = await fetch('/api/' + path, { cache: 'no-store' });
  if (response.status === 204) return null;
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || '无法读取评测记录');
  return data;
}

let overview,
  episode,
  generation = 0,
  position = 0,
  playing = false,
  live = false,
  switching = false;
let mainCamera,
  subCamera,
  master,
  lastFrame,
  lastUpdate,
  liveStamp,
  lastSnap,
  media = {};
const samples = () => episode?.samples || [];
const duration = () => episode?.duration || 0;
function sampleAt(t) {
  const rows = samples();
  let lo = 0,
    hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (rows[mid].t <= t + 0.00001) lo = mid + 1;
    else hi = mid;
  }
  const row = rows[lo - 1] || rows[0];
  return row && Math.abs(t - row.t) < 0.45 ? row : {};
}
function describe() {
  const o = overview;
  if (!o) return;
  const facts = {
    数据来源: o.name,
    模型: o.model || '未记录',
    已完成: o.completed + (o.requested ? ' / ' + o.requested : '') + ' 回合',
    成功回合: o.successes,
    能耗评分: o.score == null ? '未记录' : fixed(o.score) + ' / 100',
    电池容量: Number.isFinite(o.capacity_wh) ? fixed(o.capacity_wh, 1) + ' Wh' : '未记录',
  };
  $('facts').replaceChildren();
  for (const [key, value] of Object.entries(facts)) $('facts').append(node('dt', key), node('dd', value));
  $('explain').replaceChildren(
    ...[
      ...(replay?.notes || [
        '面板只读。能耗来自仿真电池模型，按仿真时间累计。回合结果和评分以评测器写入的记录为准。',
        replay
          ? '表中统计覆盖导出时的全部评测回合，下拉框只列出选中的录像。'
          : '实时预览会跳帧，回合结束后可回放完整录像。',
      ]),
      '每条关键事件标记首次出现的时间。任一手指接触力超过 ' +
        (episode?.contact_threshold_n ?? 0.05) +
        ' N 时，面板显示接触。接触本身不能证明采摘成功。',
      '飞行高度取机体位置的 Z 分量。末端误差为实际位置与跟踪目标的距离。开度和指力条的显示上限分别为 90 mm 和 5 N，数值保留原始量程。缺失读数显示为 —。',
    ]
      .filter(Boolean)
      .map((s) => node('p', s)),
  );
  $('details').showModal();
}
function updatePicker() {
  const rows = overview.episodes;
  const id = episode?.id;
  const index = rows.findIndex((e) => e.id === id);
  const names = rows.map((e) => e.id).join(',');
  if ($('episodes').dataset.list !== names) {
    $('episodes').dataset.list = names;
    $('episodes').replaceChildren(...rows.map((e) => new Option('回合 ' + pad(e.id), e.id)));
  }
  $('episodes').value = id ?? '';
  $('prev').disabled = index <= 0;
  $('next').disabled = index < 0 || index >= rows.length - 1;
  $('follow').hidden = live || !rows.some((e) => e.status === 'running');
  $('model').textContent = overview.model || overview.name;
  $('sourceNote').textContent =
    replay?.sourceNote ||
    '完成 ' +
      overview.completed +
      (overview.requested ? ' / ' + overview.requested : '') +
      ' 回合　成功 ' +
      overview.successes +
      (overview.score == null ? '' : '　平均能耗评分 ' + fixed(overview.score) + ' / 100');
}
function showEvents() {
  $('events').replaceChildren();
  $('ticks').replaceChildren();
  for (const event of episode.events) {
    const button = node('button', events[event.type] || event.type);
    button.append(node('time', fixed(event.t) + ' s'));
    button.disabled = live;
    if (!live) {
      button.insertAdjacentHTML('beforeend', icon('next'));
      button.onclick = () => {
        pause();
        seek(event.t);
      };
    }
    $('events').append(button);
    if (!live && duration() && event.t < duration() - 0.1) {
      const tick = node('i', '');
      tick.style.left = (100 * event.t) / duration() + '%';
      $('ticks').append(tick);
    }
  }
  if (!episode.events.length) $('events').textContent = live ? '等待首次接触' : '本回合未记录事件';
  const status = episode.status;
  tag(
    'outcome',
    statuses[status] || status,
    status === 'success' ? 'good' : status === 'running' ? '' : 'neutral',
  );
}
function render(t, row = sampleAt(t)) {
  position = t;
  $('now').textContent = clock(t);
  $('timeline').value = t;
  $('timeline').style.setProperty('--pc', (duration() ? (t / duration()) * 100 : 0) + '%');
  for (const key of ['soc', 'wh', 'height', 'power', 'tilt', 'error', 'width', 'left', 'right']) {
    $(key).textContent = fixed(row[key], key === 'power' ? 0 : key === 'width' ? 1 : 2);
  }
  $('remaining').textContent = row.remaining_wh == null ? '' : '剩余 ' + fixed(row.remaining_wh) + ' Wh';
  $('level').style.width = limit(row.soc || 0, 100) + '%';
  document.documentElement.style.setProperty(
    '--charge',
    row.soc == null ? '#7c8ca2' : row.soc < 10 ? '#e64f38' : row.soc < 25 ? '#eb9613' : 'var(--green)',
  );
  for (const key of ['width', 'left', 'right'])
    $(key + 'Bar').style.width = limit(((row[key] || 0) / (key === 'width' ? 90 : 5)) * 100, 100) + '%';
  const threshold = episode.contact_threshold_n ?? 0.05;
  const contact = Number(row.left > threshold) + Number(row.right > threshold);
  const touched = row.left != null && row.right != null;
  tag(
    'touch',
    row.confirmed
      ? '入盒已确认'
      : row.in_bin
        ? '果实在盒内'
        : !touched
          ? ''
          : ['未接触', '单指接触', '双指接触'][contact],
    row.confirmed || contact === 2 ? 'good' : contact ? 'warn' : 'neutral',
  );
  const buttons = $('events').children;
  episode.events.forEach((ev, i) => {
    buttons[i]?.classList.toggle('past', ev.t <= t);
    buttons[i]?.classList.toggle('current', ev.t <= t && !(episode.events[i + 1]?.t <= t));
  });
  cursor(t, row);
}

// Render the trace once per dataset or metric. Only move the cursor during playback.
let metric = 'power',
  scale;
const units = { power: 'W', soc: '%', width: 'mm', left: 'N' };
function values(row) {
  return metric === 'left'
    ? ['左 ' + fixed(row.left) + ' N', '右 ' + fixed(row.right) + ' N']
    : [fixed(row[metric], metric === 'power' ? 0 : metric === 'width' ? 1 : 2) + ' ' + units[metric]];
}
const trends = ['height', 'tilt', 'error'];
function miniCharts() {
  for (const key of trends) {
    const svg = $(key + 'Spark');
    const rows = samples().filter((s) => Number.isFinite(s[key]));
    if (rows.length < 2) {
      svg.replaceChildren();
      continue;
    }
    const min = Math.min(...rows.map((s) => s[key])),
      max = Math.max(...rows.map((s) => s[key]));
    const range = Math.max(max - min, 0.001);
    const x = (t) => (100 * t) / (duration() || 1);
    let path = '';
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      const start = !i || row.t - rows[i - 1].t > 0.5;
      path += (start ? 'M' : 'L') + x(row.t).toFixed(2) + ' ' + (30 - (27 * (row[key] - min)) / range).toFixed(2);
    }
    svg.setAttribute('viewBox', '0 0 100 34');
    svg.setAttribute('preserveAspectRatio', 'none');
    svg.innerHTML =
      '<path d="' +
      path +
      '" fill="none" stroke="#6590f9" stroke-width="1.4" stroke-linejoin="round"/>' +
      '<path id="' +
      key +
      'Mark" d="M0 0V34" stroke="#224dc6" stroke-width="1.4" opacity=".6"/>';
  }
}
function draw() {
  miniCharts();
  const svg = $('plot'),
    w = svg.clientWidth,
    h = svg.clientHeight;
  if (!w || !h) return;
  const l = 45,
    r = w - 15,
    top = 14,
    b = h - 25,
    end = duration() || 1;
  const keys = metric === 'left' ? ['left', 'right'] : [metric];
  const rows = samples();
  let min = Infinity,
    max = -Infinity;
  for (const row of rows)
    for (const key of keys) {
      if (Number.isFinite(row[key])) {
        min = Math.min(min, row[key]);
        max = Math.max(max, row[key]);
      }
    }
  scale = null;
  if (max === -Infinity || rows.filter((row) => Number.isFinite(row[metric])).length < 2) {
    svg.innerHTML = '<text x="50%" y="54%" text-anchor="middle" fill="#73839b">暂无连续记录</text>';
    $('legend').replaceChildren();
    return;
  }
  if (metric === 'width' || metric === 'left') min = 0;
  const rawStep = Math.max((max - min) / 3, metric === 'power' ? 20 : 0.1);
  const size = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const step = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((x) => x * size >= rawStep) * size;
  const base = Math.floor(min / step) * step,
    grids = Math.max(2, Math.ceil((max - base) / step - 1e-8));
  const x = (t) => l + (r - l) * limit(t / end, 1);
  const y = (n) => b - (b - top) * limit((n - base) / (grids * step), 1);
  scale = { l, r, end, x, y, keys };
  let src = `<defs><linearGradient id="fog" x1="0" y1="0" x2="0" y2="1">
    <stop stop-color="${blue}" stop-opacity=".22"/><stop offset="1" stop-color="${blue}" stop-opacity=".015"/>
    </linearGradient></defs><g font-size="11.5" fill="#7888a0">`;
  for (let i = 0; i <= grids; i++) {
    const val = base + i * step,
      lineY = y(val);
    src += `<line x1="${l}" x2="${r}" y1="${lineY}" y2="${lineY}" stroke="#e3eaf3" stroke-dasharray="${i ? '4 4' : '0'}"/>
      <text x="${l - 10}" y="${lineY + 4}" text-anchor="end">${+val.toFixed(2)}</text>`;
  }
  const divisions = w < 500 ? 4 : 6;
  for (let i = 0; i <= divisions; i++) {
    const seconds = (i * end) / divisions;
    src += `<text x="${x(seconds)}" y="${h - 4}" text-anchor="middle">${+seconds.toFixed(1)}s</text>`;
  }
  src += '</g>';
  keys.forEach((key, i) => {
    let part = '',
      first,
      last;
    function finish() {
      if (!part) return;
      if (keys.length === 1) src += `<path d="${part} L${x(last)} ${b} H${x(first)}Z" fill="url(#fog)"/>`;
      src += `<path d="${part}" fill="none" stroke="${i ? teal : blue}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`;
      part = '';
    }
    for (const row of rows) {
      if (!Number.isFinite(row[key])) {
        finish();
        continue;
      }
      if (!part) first = row.t;
      last = row.t;
      part += (part ? 'L' : 'M') + x(row.t).toFixed(2) + ' ' + y(row[key]).toFixed(2);
    }
    finish();
  });
  src += `<path id="cursor" d="M0 ${top - 4}V${b}" stroke="${blue}" stroke-dasharray="4 3" stroke-width="1.2"/>`;
  keys.forEach(
    (key, i) => (src += `<circle id="dot${i}" r="5" fill="${i ? teal : blue}" stroke="white" stroke-width="2"/>`),
  );
  svg.innerHTML = src;
  const legend = values({});
  $('legend').replaceChildren(
    ...legend.map((s, i) => {
      const el = node('span', s);
      el.style.color = i ? teal : blue;
      return el;
    }),
  );
  cursor(position, sampleAt(position));
}
function cursor(t, row) {
  for (const key of trends) {
    $(key + 'Mark')?.setAttribute('transform', 'translate(' + limit((t / (duration() || 1)) * 100, 100) + ')');
  }
  if (!scale) return;
  const { x, y, keys } = scale;
  $('cursor').setAttribute('transform', 'translate(' + x(t) + ')');
  const vals = values(row);
  keys.forEach((key, i) => {
    const dot = $('dot' + i);
    dot.style.display = Number.isFinite(row[key]) ? '' : 'none';
    dot.setAttribute('cx', x(t));
    dot.setAttribute('cy', y(row[key] || 0));
    $('legend').children[i].textContent = vals[i];
  });
}
function point(e) {
  const { left } = $('plot').getBoundingClientRect();
  return limit((e.clientX - left - scale.l) / (scale.r - scale.l), 1) * scale.end;
}
$('chart').onpointermove = (e) => {
  if (!scale) return;
  const t = point(e),
    tip = $('tooltip');
  tip.textContent = fixed(t) + ' s　' + values(sampleAt(t)).join(' / ');
  tip.hidden = false;
  tip.style.top = '4px';
  tip.style.left = limit(scale.x(t) + 10, Math.max(0, scale.r - tip.offsetWidth)) + 'px';
};
$('chart').onpointerleave = () => ($('tooltip').hidden = true);
$('chart').onclick = (e) => {
  if (!live && scale) seek(point(e));
};
$('charts').onclick = (e) => {
  const key = e.target.dataset.key;
  if (!key) return;
  metric = key;
  for (const button of $('charts').children) button.classList.toggle('active', button.dataset.key === key);
  draw();
};
new ResizeObserver(draw).observe($('chart'));

// The first playable track owns the clock even after swapping the camera panels.
function videos() {
  return Object.values(media).filter((el) => el.tagName === 'VIDEO' && !el.error);
}
function layout() {
  const keys = Object.keys(media).filter((k) => !media[k].error);
  if (!keys.includes(mainCamera)) mainCamera = keys[0];
  if (!keys.includes(subCamera) || subCamera === mainCamera) subCamera = keys.find((k) => k !== mainCamera);
  for (const [key, el] of Object.entries(media)) {
    el.hidden = key !== mainCamera && key !== subCamera;
    el.classList.toggle('small', key === subCamera);
    el.classList.toggle('wide', key === 'scene_camera');
  }
  $('view').textContent = cameras[mainCamera] || '仿真画面';
  $('pip').hidden = $('swap').hidden = !subCamera;
  $('pip').classList.toggle('wide', subCamera === 'scene_camera');
  $('subview').textContent = cameras[subCamera] || '';
  $('angles').hidden = keys.length < 3;
  $('cameraList').replaceChildren(...keys.map((key) => new Option(cameras[key], key)));
  $('cameraList').value = mainCamera || '';
  $('empty').hidden = !!mainCamera;
  if (!mainCamera)
    $('empty').textContent = live
      ? '仿真数据采集中\n未启用实时画面时，录像将在回合结束后可用'
      : '本回合没有可播放的录像\n可在时间轴上查看遥测记录';
}
function swap() {
  if (subCamera) {
    [mainCamera, subCamera] = [subCamera, mainCamera];
    layout();
  }
}
function clearMedia() {
  for (const el of Object.values(media)) {
    if (el.tagName === 'VIDEO') {
      el.onloadedmetadata = el.onerror = el.onended = null;
      el.pause();
      if (el.src.startsWith('blob:')) URL.revokeObjectURL(el.src);
      el.removeAttribute('src');
      el.load();
    }
  }
  $('media').replaceChildren();
  media = {};
  mainCamera = subCamera = master = undefined;
}
function replayMedia() {
  for (const key of episode.cameras) {
    const el = document.createElement('video');
    media[key] = el;
    el.playsInline = true;
    el.muted = true;
    el.preload = 'auto';
    el.playbackRate = Number($('speed').value);
    el.onloadedmetadata = () => {
      el.currentTime = Math.min(position, el.duration);
      if (el.videoWidth === 0 && el.duration === 0) toast('录像没有可用画面');
    };
    el.onended = () => {
      if (master === el && playing) {
        pause();
        seek(duration());
      }
    };
    el.onerror = () => {
      if (master === el) master = videos()[0];
      layout();
      toast('无法播放' + cameras[key] + '，请检查 MP4 文件和浏览器的 H.264 支持');
    };
    if (replay) {
      const raw = atob(replay.video[episode.id][key]);
      const bytes = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
      el.src = URL.createObjectURL(new Blob([bytes], { type: 'video/mp4' }));
    } else el.src = '/api/video/' + episode.id + '/' + key;
    $('media').append(el);
  }
  master = videos()[0];
  layout();
}
function showImages(snap) {
  if (!snap.images || snap.episode_id !== episode.id) return;
  let changed = false;
  for (const [key, src] of Object.entries(snap.images)) {
    if (!(key in cameras) || !src.startsWith('data:image/jpeg;base64,')) continue;
    if (!media[key]) {
      media[key] = document.createElement('img');
      media[key].alt = cameras[key];
      $('media').append(media[key]);
      changed = true;
    }
    media[key].src = src;
  }
  if (changed) layout();
  $('frameTime').hidden = !snap.terminal || snap.image_time_s == null;
  $('frameTime').textContent = '末帧 ' + fixed(snap.image_time_s) + ' s';
}
function seek(t) {
  if (live || !episode) return;
  const target = limit(t, duration());
  for (const el of videos()) if (el.readyState >= 1) el.currentTime = Math.min(target, el.duration);
  render(target);
  lastFrame = performance.now();
}
function pause() {
  playing = false;
  for (const el of videos()) el.pause();
  $('play').innerHTML = icon('play');
  cancelAnimationFrame(frameId);
}
let frameId;
function tick(now) {
  if (!playing) return;
  const t = master ? master.currentTime : position + ((now - lastFrame) / 1000) * Number($('speed').value);
  lastFrame = now;
  if (t >= duration()) {
    pause();
    seek(duration());
    return;
  }
  for (const el of videos()) {
    if (el !== master && !el.seeking && Math.abs(el.currentTime - t) > 0.09 && el.readyState >= 2)
      el.currentTime = t;
  }
  render(t);
  frameId = requestAnimationFrame(tick);
}
function play() {
  if (live || !episode || !duration() || switching) return;
  if (playing) return pause();
  if (position >= duration() - 0.025) seek(0);
  playing = true;
  $('play').innerHTML = icon('pause');
  const token = generation;
  for (const el of videos())
    el.play().catch((err) => {
      if (token !== generation || !playing || err.name === 'AbortError') return;
      pause();
      toast('未能播放视频，请检查浏览器解码支持');
    });
  lastFrame = performance.now();
  frameId = requestAnimationFrame(tick);
}
async function full() {
  if (document.fullscreenElement) return document.exitFullscreen();
  if ($('player').requestFullscreen && document.fullscreenEnabled) {
    try {
      await $('player').requestFullscreen();
      return;
    } catch {}
  }
  $('player').classList.toggle('expanded');
}
function liveSample(snapshot) {
  const t = snapshot.time_s,
    d = snapshot.task_diagnostics || {},
    b = snapshot.battery || {},
    f = snapshot.flight || {};
  const row = { ...sampleAt(t), t };
  const assign = (key, val, factor = 1) => {
    if (Number.isFinite(val)) row[key] = val * factor;
  };
  assign('soc', b.soc, 100);
  assign('power', b.power_w);
  assign('wh', b.energy_used_wh);
  assign('remaining_wh', b.remaining_wh);
  assign('height', f.base_pos?.[2]);
  assign('width', d.gripper_width_m, 1000);
  assign('left', d.gripper_contact_force_n?.[0]);
  assign('right', d.gripper_contact_force_n?.[1]);
  if (d.lemon_in_bin != null) row.in_bin = d.lemon_in_bin;
  if (d.delivery_confirmed != null) row.confirmed = d.delivery_confirmed;
  if (f.base_quat?.length === 4) {
    const [, x, y] = f.base_quat;
    row.tilt = (Math.acos(Math.max(-1, Math.min(1, 1 - 2 * (x * x + y * y)))) * 180) / Math.PI;
  }
  return row;
}
function setControls() {
  for (const id of ['play', 'back', 'forward', 'total', 'rate']) $(id).hidden = live;
  $('player').classList.toggle('live', live);
  $('liveNote').hidden = !live;
  $('liveNote').textContent = '仿真时间';
  $('timeline').parentElement.hidden = live;
  $('timeline').disabled = live;
  $('timeline').max = duration() || 1;
  $('total').textContent = '/ ' + clock(duration());
  $('frameTime').hidden = true;
  tag('mode', live ? '实时监测' : replay ? '历史回放' : '仿真回放', live ? 'good' : '');
  tag('energyType', episode.energy_estimated ? '估算值' : '仿真值', episode.energy_estimated ? 'warn' : 'good');
}
async function selectEpisode(id, follow = false) {
  if (!Number.isInteger(id)) return;
  const token = ++generation;
  pause();
  switching = true;
  try {
    const data = replay ? replay.episodes[id] : await api('episode/' + id);
    if (generation !== token) return;
    clearMedia();
    episode = data;
    live = follow && data.status === 'running';
    lastSnap = liveStamp = undefined;
    lastUpdate = Date.now();
    position = live ? duration() : (replay?.startAt?.[id] ?? 0);
    setControls();
    updatePicker();
    if (!live) replayMedia();
    else layout();
    if (
      !samples().some((s) => s.power != null && s.t < duration() - 0.05) &&
      metric === 'power' &&
      samples().some((s) => s.left != null)
    )
      $('charts').querySelector('[data-key=left]').click();
    showEvents();
    draw();
    render(position);
  } catch (e) {
    toast(e.message);
    if (!episode) $('empty').textContent = e.message;
  } finally {
    if (token === generation) switching = false;
  }
}

// Live monitoring follows the writer, never the inference server or wall time.
function followLatest() {
  const running = overview.episodes.find((e) => e.status === 'running');
  if (running) return selectEpisode(running.id, true);
}
let nextCheck = 0,
  lastFailure = '';
async function poll() {
  if (switching) return;
  const token = generation;
  if (Date.now() >= nextCheck) {
    const fresh = await api('overview');
    if (generation !== token) return;
    overview = fresh;
    const rows = fresh.episodes;
    const running = rows.find((e) => e.status === 'running');
    nextCheck = Date.now() + (live || !episode ? 700 : 2500);
    if (!rows.length) {
      $('empty').textContent = '等待评测器写入第一条记录…';
      tag('mode', '等待读数', 'neutral');
      return;
    }
    if (!episode) return selectEpisode((running || rows.find((e) => e.cameras.length) || rows[0]).id, !!running);
    updatePicker();
    if (live) {
      if (running && running.id !== episode.id) return followLatest();
      const info = rows.find((e) => e.id === episode.id);
      if (info?.status !== 'running' && (fresh.status !== 'running' || !info)) {
        await selectEpisode(episode.id);
        if (episode && !live) seek(duration());
        return;
      }
      const tail = samples().at(-1)?.t ?? -1;
      const more = await api('episode/' + episode.id + '?since=' + tail);
      if (generation !== token) return;
      if (more.samples.length) lastUpdate = Date.now();
      episode = { ...more, samples: samples().concat(more.samples) };
      showEvents();
      draw();
      if (!lastSnap || Date.now() - lastSnap.updated_at * 1000 > 6000) render(duration());
    }
  }
  if (!live) return;
  const snapshot = await api('live' + (liveStamp ? '?after=' + encodeURIComponent(liveStamp) : ''));
  if (generation !== token) return;
  if (snapshot && snapshot.episode_id === episode.id && Number.isFinite(snapshot.time_s)) {
    lastSnap = snapshot;
    liveStamp = snapshot.updated_at;
    lastUpdate = liveStamp * 1000;
    showImages(snapshot);
  }
  const delayed = Date.now() - lastUpdate > 6000;
  const waiting = lastSnap?.terminal;
  tag('mode', waiting ? '回合结束' : delayed ? '等待更新' : '实时监测', waiting || delayed ? 'neutral' : 'good');
  if (lastSnap && !delayed) render(lastSnap.time_s, liveSample(lastSnap));
  if (lastSnap && delayed && !waiting && duration() - lastSnap.time_s > 0.5) {
    $('frameTime').hidden = false;
    $('frameTime').textContent = '画面 ' + fixed(lastSnap.time_s) + ' s';
  }
  $('liveNote').textContent = waiting
    ? '正在保存回放'
    : delayed
      ? '最近一次记录'
      : lastSnap
        ? '画面和数据同步更新'
        : '仿真时间';
}
async function watch() {
  try {
    await poll();
    lastFailure = '';
  } catch (e) {
    if (!episode) $('empty').textContent = '等待服务恢复\n' + e.message;
    if (lastFailure !== e.message) toast(e.message);
    if (live) tag('mode', '连接中断', 'warn');
    lastFailure = e.message;
  }
  if (
    !overview ||
    !episode ||
    live ||
    ['waiting', 'running'].includes(overview.status) ||
    overview.episodes.some((e) => e.status === 'running')
  ) {
    setTimeout(watch, lastFailure ? 2500 : live ? 200 : 1100);
  }
}

$('info').onclick = $('energyType').onclick = describe;
$('close').onclick = () => $('details').close();
$('episodes').onchange = (e) => selectEpisode(Number(e.target.value), true);
$('follow').onclick = followLatest;
for (const [key, direction] of [
  ['prev', -1],
  ['next', 1],
]) {
  $(key).onclick = () => {
    const rows = overview.episodes;
    selectEpisode(rows[rows.findIndex((e) => e.id === episode.id) + direction]?.id, true);
  };
}
$('cameraList').onchange = (e) => {
  subCamera = mainCamera;
  mainCamera = e.target.value;
  layout();
};
$('pip').onclick = $('swap').onclick = swap;
$('play').onclick = $('media').onclick = play;
$('full').onclick = full;
$('back').onclick = () => seek(position - 1);
$('forward').onclick = () => seek(position + 1);
$('speed').onchange = () => videos().forEach((el) => (el.playbackRate = Number($('speed').value)));
$('timeline').oninput = (e) => seek(Number(e.target.value));
document.addEventListener('keydown', (e) => {
  if ($('details').open || e.ctrlKey || e.metaKey || e.altKey || e.target.tagName === 'SELECT') return;
  if (e.code === 'Space') {
    e.preventDefault();
    if (!e.repeat) play();
  }
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    e.preventDefault();
    seek(position + (e.key === 'ArrowRight' ? 1 : -1));
  }
  if (e.code === 'KeyV') swap();
  if (e.code === 'KeyF') full();
  if (e.key === 'Escape') $('player').classList.remove('expanded');
});
if (replay) {
  overview = replay.overview;
  selectEpisode(overview.episodes[0].id);
} else watch();
