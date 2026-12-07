// BanglaLPR V5 front end (no framework). Talks only to the local server.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const norm = s => String(s || '').normalize('NFC').replace(/[0-9]/g, d => '০১২৩৪৫৬৭৮৯'[d]).replace(/[\s\-–—.:,_]/g, '');
const icon = (n, cls = '') => `<svg class="${cls}"><use href="#i-${n}"/></svg>`;
const STATUS = { verified: 'Verified', likely: 'Likely', review: 'Check manually', corrected: 'Corrected by user' };
const STATUS_TIP = {
  verified: 'The readers agree and the plate has a valid BRTA layout',
  likely: 'Valid layout, but the readers did not fully agree',
  review: 'The text may be wrong: look at the plate picture',
  corrected: 'A person typed the right text; the model reading is kept in the CSV (Model reading)',
};
let INFO = null;
// V4 options (1 Dec 2026), kept in this browser: correct review plates, auto zoom, skip blurry frames
const pref = (k, d) => { try { return localStorage.getItem(k) || d; } catch { return d; } };
const savePref = (k, v) => { try { localStorage.setItem(k, v); } catch { /* ignore */ } };
let correctPref = pref('lpr-correct', 'on'), zoomPref = pref('lpr-zoom', 'on'), blurPref = pref('lpr-blur', 'on');

// ---------------------------------------------------------------- small helpers
function toast(msg, err = false) {
  const t = $('#toast');
  t.textContent = msg; t.className = 'show' + (err ? ' err' : '');
  clearTimeout(t._h); t._h = setTimeout(() => (t.className = ''), err ? 7000 : 3200);
}
async function api(url, opt = {}) {
  const r = await fetch(url, opt);
  const j = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}
const media = rel => '/records/' + String(rel).split('/').map(encodeURIComponent).join('/');
const chip = st => `<span class="chip ${esc(st)}" title="${esc(STATUS_TIP[st] || '')}">${esc(STATUS[st] || st || '—')}</span>`;
const when = ts => {
  const d = new Date(ts * 1000), today = new Date();
  const t = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  return d.toDateString() === today.toDateString() ? `Today ${t}` : `${d.toLocaleDateString()} ${t}`;
};
async function copy(text) {
  try { await navigator.clipboard.writeText(text); toast('Copied: ' + text); }
  catch { toast('Copy is not allowed here', true); }
}
function lightbox(src, caption = '') {
  const lb = $('#lightbox'); $('img', lb).src = src; $('p', lb).textContent = caption; lb.classList.remove('hidden');
}
$('#lightbox').addEventListener('click', () => $('#lightbox').classList.add('hidden'));
document.addEventListener('keydown', e => { if (e.key === 'Escape') $('#lightbox').classList.add('hidden'); });
document.addEventListener('click', e => {
  const z = e.target.closest('[data-zoom]'); if (z) { lightbox(z.dataset.zoom, z.dataset.cap || ''); return; }
  const c = e.target.closest('[data-copy]'); if (c) copy(c.dataset.copy);
});

// ---------------------------------------------------------------- theme
(function theme() {
  let t = null;
  try { t = localStorage.getItem('lpr-theme'); } catch { /* storage blocked */ }
  if (t) document.documentElement.dataset.theme = t;
  $('#theme').addEventListener('click', () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    document.documentElement.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('lpr-theme', document.documentElement.dataset.theme); } catch { /* ignore */ }
  });
})();

// ---------------------------------------------------------------- night mode
// Auto = on from 18:00 to 06:00 by this device's clock. The photo itself cannot tell reliably: night photos lit by a
// flash or headlights are often not dark (results/NIGHT_MODE_RESULTS.md), so the page only SUGGESTS night mode for a
// dark photo and never switches by itself.
let nightPref = 'auto';
try { nightPref = localStorage.getItem('lpr-night') || 'auto'; } catch { /* storage blocked */ }
const clockNight = () => { const h = new Date().getHours(); return h >= 18 || h < 6; };
const nightOn = () => nightPref === 'on' || (nightPref === 'auto' && clockNight());
const nq = (url, force) => url + (url.includes('?') ? '&' : '?') + 'night=' + ((force ?? nightOn()) ? 1 : 0);
function showNight() {
  $$('#night-seg button').forEach(b => b.classList.toggle('on', b.dataset.n === nightPref));
  const s = $('#night-state'), on = nightOn();
  s.textContent = nightPref === 'auto' ? (on ? 'on now (evening)' : 'off now (daytime)') : (on ? 'on' : 'off');
  s.className = 'night-state' + (on ? ' on' : '');
  $('#cam-torch')?.classList.toggle('hidden', !(on && camTorchOK));
}
$('#night-seg').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  nightPref = b.dataset.n;
  try { localStorage.setItem('lpr-night', nightPref); } catch { /* ignore */ }
  showNight();
  toast(nightOn() ? 'Night mode on: plates are read with the night settings' : 'Night mode off');
});
setInterval(showNight, 60000);

// ---------------------------------------------------------------- tabs
function showTab(t) {
  $$('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === t));
  $$('.tab').forEach(s => s.classList.toggle('on', s.id === 'tab-' + t));
  if (t === 'records') loadRecords();
  if (t === 'watch') loadWatch();
  if (t === 'about') renderAbout();
  try { history.replaceState(null, '', '#' + t); } catch { /* ignore */ }
}
$('#tabs').addEventListener('click', e => { const b = e.target.closest('button'); if (b) showTab(b.dataset.tab); });

// ---------------------------------------------------------------- engine status
async function pollEngine() {
  try {
    INFO = await api('/api/info');
    const el = $('#engine');
    el.className = 'engine ' + (INFO.engine === 'ready' ? 'ready' : 'loading');
    $('span', el).textContent = INFO.engine === 'ready' ? 'Model ready' : 'Loading model…';
    el.title = INFO.engine === 'ready' ? `Model loaded in ${INFO.load_s} s` : 'The model loads once (about 10-20 s)';
    if (INFO.engine !== 'ready') setTimeout(pollEngine, 1500);
    return INFO;
  } catch (e) {
    const el = $('#engine'); el.className = 'engine error'; $('span', el).textContent = 'Server offline';
    setTimeout(pollEngine, 4000);
  }
}

// ---------------------------------------------------------------- plate cards
function plateCard(p, i, opts = {}) {
  const readers = Object.entries(p.readers || {}).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="bn">${esc(v) || '—'}</td></tr>`).join('');
  const reads = p.all_reads ? p.all_reads.map((t, k) => `<tr><td>read ${k + 1}</td><td class="bn">${esc(t) || '—'}</td></tr>`).join('') : '';
  const img = p.crop ? `<img class="crop" src="${media(p.crop)}" alt="plate picture" data-zoom="${media(p.crop)}" data-cap="${esc(p.text)}">` : '';
  const vimg = p.vehicle_crop ? `<img class="veh" src="${media(p.vehicle_crop)}" alt="vehicle picture" data-zoom="${media(p.vehicle_crop)}" data-cap="${esc(vehWord(p.vehicle))} · ${esc(p.text)}">` : '';
  const extra = (opts.chips || []).map(c => `<span class="chip">${esc(c)}</span>`).join('');
  return `<div class="pcard ${p.watch_hit ? 'hit' : ''}">
    ${vimg ? `<div class="vrow">${vimg}${img}</div>` : img}
    <div class="plate-text"><div>
        <div class="ptext">${esc(p.text) || '<span class="muted">(could not read)</span>'}</div>
        <div class="pen">${esc(p.text_en)}</div></div>
      ${p.text ? `<button class="btn small" data-copy="${esc(p.text)}" title="Copy the Bangla text">${icon('copy')}Copy</button>` : ''}</div>
    <div class="chips">${chip(p.status)}${p.watch_hit ? `<span class="chip hit">${icon('bell')}Watchlist match</span>` : ''}
      ${p.valid ? `<span class="chip">${icon('check')}BRTA layout</span>` : '<span class="chip review">layout not valid</span>'}
      ${p.det_conf != null ? `<span class="chip" title="How sure the detector is that this is a plate">plate found ${(100 * p.det_conf).toFixed(0)} %</span>` : ''}
      ${p.upscaled ? '<span class="chip" title="Small plate, enlarged x2 before reading">small plate</span>' : ''}${vehChip(p.vehicle && p.vehicle.type)}${extra}</div>
    ${fixAsk(p)}
    ${p.id ? `<div class="saved">${icon('check')}<span>Saved as record #${p.id}${p.crop ? `<small>${esc(p.crop.split('/').pop())}</small>` : ''}</span></div>` : ''}
    ${readers ? `<details class="more"><summary>What each reader saw</summary><table class="rtable">${readers}</table></details>` : ''}
    ${reads ? `<details class="more"><summary>All readings of this vehicle (${p.all_reads.length})</summary><table class="rtable">${reads}</table></details>` : ''}
  </div>`;
}
// ---------------------------------------------------------------- V4: correct "Check manually" plates
const canFix = p => correctPref === 'on' && p.id && (p.status === 'review' || p.status === 'corrected');
const fixBtn = (p, label = 'Correct it') => canFix(p) ? `<button class="btn small fix" data-fix="${p.id}" data-text="${esc(p.text || '')}"
  data-model="${esc(p.model_text || p.text || '')}" data-img="${p.crop ? media(p.crop) : ''}">${label}</button>` : '';
const fixAsk = p => !canFix(p) ? '' : `<div class="fix-ask">${p.status === 'corrected'
  ? `<span>Corrected by you (the model read <b class="bn">${esc(p.model_text || '')}</b>).</span>${fixBtn(p, 'Edit')}`
  : `<span>The readers do not agree. Is this text right? If not, type the right one: it is saved for training.</span>${fixBtn(p)}`}</div>`;
let fixTarget = null;
const BN_DIGITS = '০১২৩৪৫৬৭৮৯';
$('#fix-keys').innerHTML = [...BN_DIGITS, '-', 'মেট্রো', 'ঢাকা', 'গ', 'খ', 'ক', 'ঘ', 'চ', 'ভ', 'হ', 'ল', 'ম', 'ন', 'ব', 'ঠ', 'ড', 'ট', 'য', 'অ']
  .map(k => `<button type="button" class="key bn" data-k="${k}">${k}</button>`).join('');
$('#fix-keys').addEventListener('click', e => {
  const b = e.target.closest('[data-k]'); if (!b) return;
  const inp = $('#fix-text'), s = inp.selectionStart ?? inp.value.length, en = inp.selectionEnd ?? s;
  inp.value = inp.value.slice(0, s) + b.dataset.k + inp.value.slice(en);
  inp.focus(); inp.setSelectionRange(s + b.dataset.k.length, s + b.dataset.k.length);
});
document.addEventListener('click', e => {
  const b = e.target.closest('[data-fix]'); if (!b) return;
  e.stopPropagation();
  fixTarget = b;
  $('#fix-no').textContent = '#' + b.dataset.fix;
  $('#fix-model').textContent = b.dataset.model || '(nothing)';
  $('#fix-text').value = b.dataset.text || '';
  $('#fix-img').src = b.dataset.img || ''; $('#fix-img').classList.toggle('hidden', !b.dataset.img);
  $('#fix-en').textContent = '';
  $('#fix-dlg').showModal();
  $('#fix-text').focus();
});
$('#fix-dlg').addEventListener('close', async () => {
  if ($('#fix-dlg').returnValue !== 'save' || !fixTarget) return;
  const id = fixTarget.dataset.fix, text = $('#fix-text').value.trim();
  if (!text) { toast('Type the plate text first', true); return; }
  try {
    const r = await api('/api/correct', { method: 'POST', body: JSON.stringify({ id, text }) });
    toast(`Record #${id} corrected: ${r.record.text_en}` + (r.record.valid ? '' : ' (not a valid BRTA layout: check it)'), !r.record.valid);
    const card = fixTarget.closest('.pcard');
    if (card) {
      $('.ptext', card).textContent = r.record.text; $('.pen', card).textContent = r.record.text_en;
      const st = $('.chips .chip', card); if (st) st.outerHTML = chip('corrected');
      const ask = $('.fix-ask', card); if (ask) ask.outerHTML = fixAsk(r.record);
    }
    if ($('#tab-records')?.classList.contains('on')) loadRecords();
    refreshCount?.();
  } catch (err) { toast(err.message, true); }
});
$('#opt-correct').checked = correctPref === 'on';
$('#opt-correct').addEventListener('change', e => {
  correctPref = e.target.checked ? 'on' : 'off'; savePref('lpr-correct', correctPref);
  toast(correctPref === 'on' ? 'Check manually plates now show a Correct button' : 'Correct buttons hidden');
  if ($('#tab-records')?.classList.contains('on')) loadRecords();
});

const nightChip = on => on ? `<span class="chip night" title="Read with the night settings">${icon('night')}Night mode</span>` : '';
// vehicle of the plate (COCO detector, 27 Nov 2026): no CNG / rickshaw class, so those may show as car, truck or "not found"
const vehWord = v => !v || !v.type ? '' : v.type === 'not found' ? 'vehicle not found (area around the plate)' : v.type;
const vehChip = t => !t ? '' : `<span class="chip" title="${t === 'not found' ? 'No vehicle box held this plate: the saved picture is the area around the plate' : 'Vehicle type from a COCO detector (no CNG / rickshaw class)'}">${esc(t === 'not found' ? 'vehicle: not found' : t)}</span>`;
const REREAD = {};
function darkHint(r, key) {
  if (r.night_mode || !r.looks_dark || !key) return '';
  return `<div class="dark-hint">${icon('night')}<span>This photo looks dark. Night mode may read it better.</span>
    <button class="btn small" data-reread="${key}">Read again in night mode</button></div>`;
}
document.addEventListener('click', e => {
  const b = e.target.closest('[data-reread]'); if (!b) return;
  const job = REREAD[b.dataset.reread]; if (job) job();
});
function resultBlock(r, title, truth, key) {
  const best = r.plates.find(p => p.valid) || r.plates[0];
  let tr = '';
  if (truth) {
    const ok = best && norm(best.text) === norm(truth);
    tr = `<div class="truth">True plate: <b>${esc(truth)}</b> → ${ok ? '<span class="ok">read correctly ✓</span>' : '<span class="bad">not exact</span>'}</div>`;
  }
  const tot = r.ms?.total;
  const photo = r.annotated ? media(r.annotated) : null;
  return `<div class="result">
    <div class="result-head"><span class="fname">${esc(title)}</span>
      <span class="chip">${r.plates.length} plate${r.plates.length === 1 ? '' : 's'}</span>
      ${r.retry_used ? '<span class="chip likely" title="The first detector found nothing; a second try found the plate">second try</span>' : ''}
      ${nightChip(r.night_mode)}
      ${tot ? `<span class="timing">${tot} ms</span>` : ''}</div>
    ${darkHint(r, key)}
    <div class="result-body">
      <div class="photo" ${photo ? `data-zoom="${photo}"` : ''}>${photo ? `<img src="${photo}" alt="photo with plate boxes">` : ''}</div>
      <div class="plates">${tr}${r.plates.length ? r.plates.map((p, i) => plateCard(p, i)).join('')
        : `<div class="noplate"><b>No plate found</b>${r.scene_light != null && r.scene_light < DARK_LUX
          ? `This photo is dark (scene light ${r.scene_light.toFixed(0)} of 255). Take it again with the flash on, 2 to 4 m from the plate, or use the Live camera: it switches the phone light on by itself.`
          : 'Try a photo where the plate is larger and in focus.'}</div>`}</div>
    </div></div>`;
}
function placeholder(text) {
  const out = $('#photo-out');
  const h = document.createElement('div');
  h.innerHTML = `<div class="result loading-card"><div class="spinner"></div><div>${esc(text)}${INFO?.engine !== 'ready' ? '<br><small>The model is still loading the first time (about 10-20 s).</small>' : ''}</div></div>`;
  out.prepend(h);
  $('#drop').classList.add('compact');
  return h;
}
function updateCount(n) { $('#rec-count').textContent = n ? String(n) : ''; }
async function refreshCount() { try { updateCount((await api('/api/stats')).plates); } catch { /* ignore */ } }

// ---------------------------------------------------------------- photo tab
async function sendPhoto(file, name, night) {
  name = name || file.name || 'pasted photo';
  const h = placeholder(`Reading ${name}…${(night ?? nightOn()) ? ' (night mode)' : ''}`);
  try {
    const r = await api(nq('/api/recognize', night), { method: 'POST', body: file, headers: { 'X-Filename': encodeURIComponent(name) } });
    const key = 'p' + Math.random().toString(36).slice(2);
    REREAD[key] = () => sendPhoto(file, name, true);
    h.innerHTML = resultBlock(r, name, null, key);
    if (r.plates.length) toast(`${r.plates.length} plate${r.plates.length > 1 ? 's' : ''} saved to records`);
    refreshCount();
  } catch (e) { h.innerHTML = `<div class="result error-card">Could not read ${esc(name)}: ${esc(e.message)}</div>`; toast(e.message, true); }
}
async function sendSample(s, night) {
  const h = placeholder(`Reading test photo ${s.file}…${(night ?? nightOn()) ? ' (night mode)' : ''}`);
  try {
    const r = await api(nq(`/api/sample?file=${encodeURIComponent(s.file)}`, night), { method: 'POST' });
    const key = 's' + Math.random().toString(36).slice(2);
    REREAD[key] = () => sendSample(s, true);
    h.innerHTML = resultBlock(r, `Test photo ${s.file}`, r.truth, key);
    refreshCount();
  } catch (e) { h.innerHTML = `<div class="result error-card">${esc(e.message)}</div>`; toast(e.message, true); }
}
['#file-photo', '#file-snap'].forEach(id => $(id).addEventListener('change', e => {
  [...e.target.files].forEach(f => sendPhoto(f)); e.target.value = '';
}));
const drop = $('#drop');
['dragenter', 'dragover'].forEach(ev => document.addEventListener(ev, e => {
  if (!$('#tab-photo').classList.contains('on')) return;
  e.preventDefault(); drop.classList.add('over');
}));
['dragleave', 'drop'].forEach(ev => document.addEventListener(ev, e => {
  if (ev === 'dragleave' && e.relatedTarget) return;
  e.preventDefault(); drop.classList.remove('over');
}));
document.addEventListener('drop', e => {
  if (!$('#tab-photo').classList.contains('on')) return;
  const files = [...(e.dataTransfer?.files || [])].filter(f => f.type.startsWith('image/'));
  if (!files.length) return toast('Drop a photo file (JPG, PNG or WebP)', true);
  files.forEach(f => sendPhoto(f));
});
document.addEventListener('paste', e => {
  const items = [...(e.clipboardData?.items || [])].filter(i => i.type.startsWith('image/'));
  if (!items.length) return;
  showTab('photo');
  items.forEach((it, k) => sendPhoto(it.getAsFile(), `pasted photo ${new Date().toLocaleTimeString()}${k ? ' ' + (k + 1) : ''}`));
});

// ---------------------------------------------------------------- video tab
$('#file-video').addEventListener('change', e => {
  const f = e.target.files[0]; e.target.value = '';
  if (f) runVideoJob(() => api(nq('/api/video'), { method: 'POST', body: f, headers: { 'X-Filename': encodeURIComponent(f.name) } }), f.name);
});
$('#demo-video').addEventListener('click', () =>
  runVideoJob(() => api(nq('/api/video_demo'), { method: 'POST' }), 'Demo clip (made from test photos)'));
async function runVideoJob(start, name) {
  const prog = $('#video-prog'), out = $('#video-out');
  prog.classList.remove('hidden'); $('i', prog).style.width = '0%'; $('span', prog).textContent = 'Uploading…';
  out.innerHTML = '';
  try {
    const { job } = await start();
    for (;;) {
      await new Promise(r => setTimeout(r, 800));
      const j = await api('/api/job/' + job);
      const pct = j.total ? Math.min(100, 100 * j.frame / j.total) : 0;
      $('i', prog).style.width = pct + '%';
      $('span', prog).textContent = j.total ? `Frame ${j.frame} of ${j.total} (${pct.toFixed(0)} %)` : 'Loading the model…';
      if (j.state === 'error') throw new Error(j.error);
      if (j.state === 'done') { showVideo(j.result, name); break; }
    }
    refreshCount();
  } catch (err) { toast(err.message, true); out.innerHTML = `<div class="result error-card">${esc(err.message)}</div>`; }
  prog.classList.add('hidden');
}
function showVideo(r, name) {
  const ev = r.events.map((p, i) => plateCard(p, i, { chips: [`vehicle #${p.track_id}`, `${p.agree}/${p.reads} reads agree`, `${p.first_s}–${p.last_s} s`] })).join('');
  $('#video-out').innerHTML = `<div class="result"><div class="result-head"><span class="fname">${esc(name)}</span>
     <span class="chip">${r.events.length} vehicle${r.events.length === 1 ? '' : 's'} saved</span>${nightChip(r.night_mode)}
     <span class="timing">${r.frames} frames · ${r.processing_fps} FPS</span></div>
     <div class="vgrid"><div><video src="${media(r.video)}" controls></video>
       <p class="empty-s">If the video does not play here, <a href="${media(r.video)}" download>download it</a> and open it in VLC.</p></div>
     <div class="events">${ev || '<div class="noplate"><b>No plates read</b></div>'}</div></div></div>`;
}

// ---------------------------------------------------------------- camera tab (V4: low-light assist)
// V4 (30 Nov 2026): the page measures how bright each camera frame is. In a dark scene it switches the phone light on
// by itself (Light: Auto), raises the camera exposure where the browser allows it, shows a brightened view so the user
// can aim (Bright view: the picture on screen only; brightening did not help the model find plates on val photos, see
// results/LOWLIGHT_RESULTS.md), meters exposure and focus on a found plate, and gives one plain tip at a time.
let camTimer = null, camBusy = false, camTorchOK = false, camTorch = false, camCaps = {};
let lightPref = pref('lpr-light', 'auto'), brightPref = pref('lpr-bright', 'auto');
const DARK_LUX = 60;                 // mean grey < 60 = dark: the dataset's night rule, the same as the engine's step
let lux = null, darkTicks = 0, brightTicks = 0, autoLit = false, expBoost = false, emptyTicks = 0, lastMeter = 0;
let smallTicks = 0, lastZoom = 0, shooting = false;
const luxCanvas = Object.assign(document.createElement('canvas'), { width: 64, height: 36 });
function sceneLight(v) {
  const g = luxCanvas.getContext('2d', { willReadFrequently: true });
  g.drawImage(v, 0, 0, 64, 36);
  const d = g.getImageData(0, 0, 64, 36).data;
  let s = 0;
  for (let i = 0; i < d.length; i += 4) s += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  return s / (d.length / 4);
}
function showAssist() {
  $$('#light-seg button').forEach(b => b.classList.toggle('on', b.dataset.l === lightPref));
  $$('#bright-seg button').forEach(b => b.classList.toggle('on', b.dataset.b === brightPref));
  $$('#zoom-seg button').forEach(b => b.classList.toggle('on', b.dataset.z === zoomPref));
  $$('#blur-seg button').forEach(b => b.classList.toggle('on', b.dataset.s === blurPref));
  $('#cam-nightshot').disabled = !camTimer || shooting;
  const bar = $('#lux-bar');
  bar.style.width = lux == null ? '0' : Math.min(100, lux / 2.55) + '%';
  bar.classList.toggle('dark', lux != null && lux < DARK_LUX);
  $('#lux-val').textContent = lux == null ? '–' : `${lux.toFixed(0)}${lux < DARK_LUX ? ' dark' : ''}`;
  const view = $('.cam-view'), on = brightPref === 'on' || (brightPref === 'auto' && lux != null && lux < DARK_LUX);
  view.classList.toggle('bright', !!(on && camTimer));
  if (on && lux != null) view.style.setProperty('--bright', `brightness(${Math.max(1.3, Math.min(3, 110 / Math.max(lux, 10))).toFixed(2)})`);
}
function camTip(msg, good) {
  const t = $('#cam-tip');
  t.classList.toggle('hidden', !msg); t.classList.toggle('good', !!good); t.textContent = msg || '';
}
$('#light-seg').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  lightPref = b.dataset.l; savePref('lpr-light', lightPref); showAssist();
  if (camTimer && camTorchOK) setTorch(lightPref === 'on' || (lightPref === 'auto' && autoLit));
  toast({ auto: 'Light: on by itself in a dark scene', on: 'Light: always on while the camera runs', off: 'Light: off' }[lightPref]);
});
$('#bright-seg').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  brightPref = b.dataset.b; savePref('lpr-bright', brightPref); showAssist();
});
$('#zoom-seg').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  zoomPref = b.dataset.z; savePref('lpr-zoom', zoomPref); showAssist();
  if (zoomPref === 'off') setZoom(camCaps.zoom?.min ?? 1);
  toast(zoomPref === 'on' ? (camCaps.zoom || !camTimer ? 'Auto zoom on: zooms in on far plates' : 'Auto zoom on, but this camera has no zoom the browser can set') : 'Auto zoom off');
});
$('#blur-seg').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  blurPref = b.dataset.s; savePref('lpr-blur', blurPref); showAssist();
  toast(blurPref === 'on' ? 'Blurry plates are shown but not saved' : 'Every readable plate is saved, blurry or not');
});
// auto zoom (V4): camera zoom where the browser offers it (Chrome on Android); more real pixels on a far plate
const curZoom = () => $('#cam').srcObject?.getVideoTracks()[0]?.getSettings?.().zoom ?? camCaps.zoom?.min ?? 1;
async function setZoom(z) {
  const t = $('#cam').srcObject?.getVideoTracks()[0], c = camCaps.zoom;
  if (!t || !c) return false;
  try { await t.applyConstraints({ advanced: [{ zoom: Math.max(c.min, Math.min(c.max, z)) }] }); return true; }
  catch { return false; }
}
// Night shot (V4): a phone's night mode keeps the shutter open longer and stacks frames; a browser cannot set the
// shutter, so the page averages 8 frames (~1 s, hold still): less noise, then reads it as a photo.
$('#cam-nightshot').addEventListener('click', async () => {
  const v = $('#cam'); if (!v.videoWidth || shooting) return;
  shooting = true; showAssist(); camTip('Night shot: hold still for one second...', true);
  try {
    const w = v.videoWidth, h = v.videoHeight, c = document.createElement('canvas'); c.width = w; c.height = h;
    const g = c.getContext('2d', { willReadFrequently: true }), acc = new Float32Array(w * h * 4), N = 8;
    for (let k = 0; k < N; k++) {
      g.drawImage(v, 0, 0);
      const d = g.getImageData(0, 0, w, h).data;
      for (let i = 0; i < d.length; i++) acc[i] += d[i];
      await new Promise(r => setTimeout(r, 120));
    }
    const out = g.createImageData(w, h);
    for (let i = 0; i < acc.length; i++) out.data[i] = acc[i] / N;
    g.putImageData(out, 0, 0);
    const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.92));
    const r = await api(nq('/api/recognize?kind=night_shot'), { method: 'POST', body: blob, headers: { 'X-Filename': 'night shot (8 frames)' } });
    const log = $('#cam-events'); if ($('.empty-s', log)) log.innerHTML = '';
    log.insertAdjacentHTML('afterbegin', `<div class="shot"><div class="muted small">Night shot · 8 frames averaged · ${new Date().toLocaleTimeString()}</div>
      ${r.plates.length ? r.plates.map((p, i) => plateCard(p, i)).join('') : '<div class="noplate"><b>No plate found</b>Move closer and keep the light on the plate.</div>'}</div>`);
    toast(r.plates.length ? `Night shot: ${r.plates.length} plate(s) read and saved` : 'Night shot: no plate found', !r.plates.length);
    refreshCount();
  } catch (e) { toast('Night shot: ' + e.message, true); }
  shooting = false; camTip(''); showAssist();
});
async function setTorch(on) {
  const t = $('#cam').srcObject?.getVideoTracks()[0];
  if (!t) return;
  try { await t.applyConstraints({ advanced: [{ torch: on }] }); camTorch = on; $('#cam-torch').classList.toggle('on', on); }
  catch (e) { toast('This camera has no light the browser can switch', true); }
}
async function setExposure(boost) {                    // exposure compensation: Android Chrome exposes it on most phones
  const t = $('#cam').srcObject?.getVideoTracks()[0], c = camCaps.exposureCompensation;
  if (!t || !c || expBoost === boost) return;
  try { await t.applyConstraints({ advanced: [{ exposureCompensation: boost ? c.max : Math.max(c.min, Math.min(c.max, 0)) }] }); expBoost = boost; }
  catch { /* not supported */ }
}
async function meterOn(x, y) {                         // focus + exposure on a point (0-1); Android Chrome only
  const t = $('#cam').srcObject?.getVideoTracks()[0];
  if (!t || !navigator.mediaDevices.getSupportedConstraints?.().pointsOfInterest) return false;
  try {
    const c = { pointsOfInterest: [{ x, y }] };
    if ((camCaps.focusMode || []).includes('continuous')) c.focusMode = 'continuous';
    if ((camCaps.exposureMode || []).includes('continuous')) c.exposureMode = 'continuous';
    await t.applyConstraints({ advanced: [c] });
    return true;
  } catch { return false; }
}
$('#cam-torch').addEventListener('click', () => setTorch(!camTorch));
$('#cam-overlay').addEventListener('click', async e => {          // tap to focus on a plate
  if (!camTimer) return;
  const r = e.currentTarget.getBoundingClientRect();
  const ok = await meterOn((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
  toast(ok ? 'Focus and exposure set on that spot' : 'This browser cannot focus on a spot (the Android app can)');
});
$('#cam-start').addEventListener('click', async () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    toast('The live camera needs https on a phone. Start the server with --phone and open the https address it prints.', true);
    return;
  }
  if (scrTimer) stopScreen();                                      // V5: one live picture source at a time
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: { ideal: 'environment' } } });
    const v = $('#cam'); v.srcObject = stream; await v.play();
    $('#cam-start').disabled = true; $('#cam-stop').disabled = false; $('#cam-off').classList.add('hidden');
    const tr = stream.getVideoTracks()[0];
    camCaps = (tr?.getCapabilities && tr.getCapabilities()) || {};
    camTorchOK = !!camCaps.torch;                                    // Android Chrome: phone torch
    darkTicks = brightTicks = emptyTicks = smallTicks = 0; autoLit = expBoost = false; lux = null;
    showNight();
    if (camTorchOK && (lightPref === 'on' || (lightPref === 'auto' && nightOn()))) { setTorch(true); autoLit = lightPref === 'auto'; }
    camTimer = setInterval(camTick, 350);
    showAssist();
  } catch (e) { toast('Camera: ' + e.message, true); }
});
$('#cam-stop').addEventListener('click', stopCam);
function stopCam() {
  clearInterval(camTimer); camTimer = null;
  const v = $('#cam'); (v.srcObject?.getTracks() || []).forEach(t => t.stop()); v.srcObject = null;
  camTorchOK = camTorch = false; $('#cam-torch').classList.remove('on'); showNight();
  $('#cam-start').disabled = false; $('#cam-stop').disabled = true; $('#cam-stat').textContent = '';
  $('#cam-off').classList.remove('hidden');
  lux = null; camTip(''); showAssist();
  const c = $('#cam-overlay'); c.getContext('2d').clearRect(0, 0, c.width, c.height);
}
// light / exposure / tips, from this frame's brightness and what the model found
function assist(r, w, h) {
  if (!camTimer) { camTip(''); showAssist(); return; }               // a frame that came back after Stop
  const dark = lux < DARK_LUX;
  darkTicks = dark ? darkTicks + 1 : 0;
  brightTicks = dark ? 0 : brightTicks + 1;
  emptyTicks = r && r.plates.length ? 0 : emptyTicks + 1;
  if (lightPref === 'auto' && camTorchOK && !camTorch && darkTicks >= 3) {      // ~1 s of dark frames
    setTorch(true); autoLit = true; toast('Dark scene: phone light switched on');
  }
  if (darkTicks >= 3) setExposure(true);
  else if (brightTicks >= 15 && !camTorch) setExposure(false);
  showAssist();
  if (!r) return;
  const small = r.plates.find(p => (p.box[2] - p.box[0]) < 0.06 * w);
  // auto zoom: a small plate for ~1 s -> zoom in so it is about 12 % of the width (at most x2 per step, x4 in all);
  // no plate for ~4 s -> zoom back out
  smallTicks = small ? smallTicks + 1 : 0;
  if (zoomPref === 'on' && camCaps.zoom && Date.now() - lastZoom > 1500) {
    const z = curZoom(), zmax = Math.min(camCaps.zoom.max, 4 * camCaps.zoom.min);
    if (smallTicks >= 3 && z < zmax) {
      const f = (small.box[2] - small.box[0]) / w;
      setZoom(Math.min(zmax, z * Math.max(1.25, Math.min(2, 0.12 / Math.max(f, 0.01))))); lastZoom = Date.now(); smallTicks = 0;
    } else if (emptyTicks >= 12 && z > camCaps.zoom.min) { setZoom(camCaps.zoom.min); lastZoom = Date.now(); }
  }
  if (dark && !camTorchOK && emptyTicks >= 6) camTip('Dark scene and this browser cannot switch the phone light: use the Android app, a street light, or move closer.');
  else if (dark && emptyTicks >= 9) camTip('Still too dark to find a plate: move closer (2 to 4 m) and keep the light on the plate.');
  else if (small) camTip(zoomPref === 'on' && camCaps.zoom ? 'The plate is far away: zooming in. Hold still.' : 'The plate is far away (small in the picture): move closer or zoom in, then hold still.');
  else if (r.plates.some(p => p.blurry)) camTip('The picture is blurry: hold the phone still (the plate is not saved until it is sharp).');
  else if (r.plates.some(p => p.status === 'review')) camTip('Hold still for a moment: the readers do not agree yet.');
  else if (r.plates.length) camTip('Plate found. Hold still.', true);
  else camTip('');
  const best = r.plates[0];
  if (best && Date.now() - lastMeter > 2000) {                       // meter focus + exposure on the plate
    lastMeter = Date.now();
    meterOn(((best.box[0] + best.box[2]) / 2) / w, ((best.box[1] + best.box[3]) / 2) / h);
  }
}
// ---------------------------------------------------------------- one live frame: shared by the Live camera and
// the V5 YouTube / screen video mode (the same /api/frame engine, rules and records; only the picture source differs)
const BOX_COL = { verified: '#2fbf71', likely: '#ffb020', review: '#ff4d5e' };
async function frameJpeg(v, maxSide = 0) {          // the video's current picture as a JPEG; maxSide > 0 caps the long side
  const s = maxSide && Math.max(v.videoWidth, v.videoHeight) > maxSide ? maxSide / Math.max(v.videoWidth, v.videoHeight) : 1;
  const w = Math.round(v.videoWidth * s), h = Math.round(v.videoHeight * s);
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  c.getContext('2d').drawImage(v, 0, 0, w, h);
  return { blob: await new Promise(r => c.toBlob(r, 'image/jpeg', 0.85)), w, h };
}
// boxes over the picture, in the sent frame's pixels. labels 'en' = the camera's English line; 'bn' = the Bangla reading
// on a coloured tag with the English under it (screen mode: the video is shown big, often full screen)
function drawBoxes(ov, w, h, plates, labels = 'en') {
  ov.width = w; ov.height = h;
  const g = ov.getContext('2d'), fs = Math.max(18, w / 45);
  g.lineWidth = Math.max(3, w / 300); g.font = `600 ${fs}px Inter, sans-serif`;
  plates.forEach(p => {
    const [x1, y1, x2, y2] = p.box; g.strokeStyle = g.fillStyle = BOX_COL[p.status] || '#fff';
    g.setLineDash(p.blurry ? [10, 8] : []);
    g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (labels === 'en') { g.fillText((p.text_en || '?') + (p.blurry ? '  (blurry)' : ''), x1, Math.max(20, y1 - 8)); return; }
    const bn = (p.text || '?') + (p.blurry ? '  (blurry)' : ''), en = p.text_en || '', bs = fs * 1.05, es = fs * 0.6;
    g.font = `700 ${bs}px "Hind Siliguri", "Nirmala UI", "Vrinda", sans-serif`; const bw = g.measureText(bn).width;
    g.font = `600 ${es}px Inter, sans-serif`; const ew = en ? g.measureText(en).width : 0;
    const th = bs * 1.3 + (en ? es * 1.35 : 0) + 6, tw = Math.max(bw, ew) + 18;
    let ty = y1 - th - 4; if (ty < 0) ty = Math.min(h - th, y2 + 4);      // under the box when there is no room above
    const tx = Math.max(0, Math.min(x1, w - tw));
    g.globalAlpha = 0.9; g.fillRect(tx, ty, tw, th); g.globalAlpha = 1;
    g.fillStyle = p.status === 'likely' ? '#1d1400' : '#fff';
    g.textBaseline = 'top';
    g.font = `700 ${bs}px "Hind Siliguri", "Nirmala UI", "Vrinda", sans-serif`; g.fillText(bn, tx + 9, ty + 3);
    if (en) { g.font = `600 ${es}px Inter, sans-serif`; g.fillText(en, tx + 9, ty + 3 + bs * 1.3); }
    g.textBaseline = 'alphabetic';
  });
}
function logSaved(log, stored) {                      // the "Saved from ..." list next to the live view
  if (!stored.length) return;
  if ($('.empty-s', log)) log.innerHTML = '';
  stored.forEach(p => log.insertAdjacentHTML('afterbegin', `<div class="ev">${p.vehicle_crop ? `<img src="${media(p.vehicle_crop)}" alt="">` : ''}${p.crop ? `<img src="${media(p.crop)}" alt="">` : ''}
    <div><div class="bn">${esc(p.text)}</div><div class="pen">${esc(p.text_en)}</div>
    <div class="chips">${chip(p.status)}${p.watch_hit ? '<span class="chip hit">Watchlist</span>' : ''}<small class="muted">${new Date().toLocaleTimeString()}</small></div></div></div>`));
  if (stored.some(p => p.watch_hit)) toast('Watchlist match: ' + stored.find(p => p.watch_hit).text, true);
  refreshCount();
}
async function camTick() {
  if (camBusy || shooting) return;
  const v = $('#cam'); if (!v.videoWidth) return;
  camBusy = true;
  lux = sceneLight(v);
  const f = await frameJpeg(v);
  let res = null;
  try {
    const t0 = performance.now();
    const r = await api(nq('/api/frame') + (blurPref === 'on' ? '&skip_blurry=1' : ''), { method: 'POST', body: f.blob });
    res = r;
    drawBoxes($('#cam-overlay'), f.w, f.h, r.plates);
    $('#cam-stat').textContent = `${r.ms.total} ms model · ${(performance.now() - t0).toFixed(0)} ms round trip · ${r.plates.length} plate(s)`
      + (r.dark_zoom_used ? ' · dark zoom' : '') + (camTorch ? ' · light on' : '')
      + (camCaps.zoom && curZoom() > camCaps.zoom.min + 0.01 ? ` · zoom ${curZoom().toFixed(1)}x` : '')
      + (r.night_mode ? ' · night mode' : r.looks_dark ? ' · looks dark: turn night mode on' : '');
    logSaved($('#cam-events'), r.stored);
  } catch (e) { $('#cam-stat').textContent = 'error: ' + e.message; }
  try { assist(res, v.videoWidth, v.videoHeight); } catch { /* never stop the camera loop */ }
  camBusy = false;
}
showAssist();

// ---------------------------------------------------------------- YouTube / screen video (V5, 7 Dec 2026)
// A YouTube player is a cross-origin frame: a page cannot read its pixels. So the user plays the video as usual and
// shares that tab (or window) with getDisplayMedia; each shared frame goes through the same loop as the live camera
// (camTick above: /api/frame, same night mode, skip blurry, 10 s de-duplication and records, Source "screen").
// Nothing is downloaded: only the shared picture is read. Chrome / Edge on a PC (phones cannot share a tab).
const SCR_MAX = 1920;              // long side of the frames sent (a 4K screen is scaled down; 1080p is sent as it is)
let scrTimer = null, scrBusy = false, scrSurface = '', scrCtl = null, scrEmpty = 0, scrSaved = 0;
const scrLast = [];
const isUrl = s => /^https?:\/\/\S+$/i.test(s);
function scrName() {
  const t = $('#scr-link').value.trim().slice(0, 200);
  return t || ({ browser: 'shared tab', window: 'shared window', monitor: 'shared screen' }[scrSurface] || 'screen video');
}
function scrTip(msg, good) {
  const t = $('#scr-tip');
  t.classList.toggle('hidden', !msg); t.classList.toggle('good', !!good); t.textContent = msg || '';
}
function scrButtons() {
  const on = !!scrTimer;
  $('#scr-start').disabled = on; $('#scr-stop').disabled = !on; $('#scr-full').disabled = !on;
  $('#scr-off').classList.toggle('hidden', on);
  $$('#scr-blur-seg button').forEach(b => b.classList.toggle('on', b.dataset.s === blurPref));
}
$('#scr-blur-seg').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  blurPref = b.dataset.s; savePref('lpr-blur', blurPref); showAssist(); scrButtons();
  toast(blurPref === 'on' ? 'Blurry plates are shown but not saved' : 'Every readable plate is saved, blurry or not');
});
$('#scr-open').addEventListener('click', () => {
  const t = $('#scr-link').value.trim();
  if (t && !isUrl(t)) return toast('That is not a link (it is kept as the video name for the records)', true);
  window.open(t || 'https://www.youtube.com/', '_blank', 'noopener');
  toast('Press play there, then come back and press "Share a tab or window"');
});
$('#scr-start').addEventListener('click', startScreen);
$('#scr-stop').addEventListener('click', () => stopScreen());
$('#scr-stop2').addEventListener('click', () => stopScreen());
async function startScreen() {
  if (!navigator.mediaDevices?.getDisplayMedia) {
    scrTip('This browser cannot share a tab or a screen. Use Chrome or Edge on a PC (on a phone, use the BanglaLPR V5 Android app: Screen tab).');
    return toast('Sharing a tab needs Chrome or Edge on a PC', true);
  }
  if (camTimer) stopCam();                                         // one live picture source at a time
  const opts = {
    video: { displaySurface: 'browser', frameRate: { ideal: 10, max: 15 }, width: { ideal: 1920 }, height: { ideal: 1080 } },
    audio: false, preferCurrentTab: false, selfBrowserSurface: 'exclude', surfaceSwitching: 'include',
  };
  scrCtl = window.CaptureController ? new CaptureController() : null;
  if (scrCtl) opts.controller = scrCtl;
  let stream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia(opts);
    // keep THIS page in front (Chrome would jump to the shared tab); must be called right when sharing starts
    try { scrCtl?.setFocusBehavior?.('focus-capturing-application'); } catch { /* a whole screen, or not supported */ }
  } catch (e) {
    const msg = e.name === 'NotAllowedError' ? 'Sharing was cancelled or is not allowed in this browser. Press "Share a tab or window" again and pick the tab with the video.'
      : 'Could not share: ' + e.message;
    scrTip(msg); return toast(msg, true);
  }
  const v = $('#scr'); v.srcObject = stream;
  try { await v.play(); } catch { /* muted video: play() should not fail */ }
  const tr = stream.getVideoTracks()[0];
  scrSurface = tr?.getSettings?.().displaySurface || '';
  tr?.addEventListener('ended', () => stopScreen('Sharing stopped'));
  scrEmpty = 0; scrSaved = 0; scrLast.length = 0; renderScrLast();
  scrTimer = setInterval(scrTick, 300);
  scrButtons();
  if (scrSurface === 'monitor') scrTip('You shared the whole screen. If this page is on that screen, it reads its own boxes again: share the YouTube tab (or its window) instead.');
  else scrTip('Sharing. Press Full screen (or F) to watch the video here with the boxes.', true);
  toast(`Reading the shared ${scrSurface === 'browser' ? 'tab' : scrSurface === 'window' ? 'window' : 'picture'}`);
}
function stopScreen(why) {
  if (!scrTimer && !$('#scr').srcObject) return;
  clearInterval(scrTimer); scrTimer = null;
  const v = $('#scr'); (v.srcObject?.getTracks() || []).forEach(t => t.stop()); v.srcObject = null;
  if (document.fullscreenElement === $('#scr-view')) document.exitFullscreen().catch(() => {});
  const c = $('#scr-overlay'); c.getContext('2d').clearRect(0, 0, c.width, c.height);
  $('#scr-stat').textContent = ''; scrTip(''); scrButtons();
  toast((why || 'Stopped') + (scrSaved ? ` · ${scrSaved} plate(s) saved` : ''));
}
function renderScrLast() {                    // the last saved plates, on top of the video (seen in full screen too)
  $('#scr-last').innerHTML = scrLast.map(p => `<div class="ll ${p.watch_hit ? 'hit' : ''}"><span class="bn">${esc(p.text)}</span>
    <small>${esc(p.text_en)} · ${esc(STATUS[p.status] || p.status)}${p.watch_hit ? ' · WATCHLIST' : ''}</small></div>`).join('');
}
async function scrTick() {
  if (scrBusy) return;
  const v = $('#scr'); if (!v.videoWidth) return;
  scrBusy = true;
  try {
    const t0 = performance.now();
    const f = await frameJpeg(v, SCR_MAX);
    const r = await api(nq('/api/frame?kind=screen') + (blurPref === 'on' ? '&skip_blurry=1' : ''),
      { method: 'POST', body: f.blob, headers: { 'X-Filename': encodeURIComponent(scrName()) } });
    if (!scrTimer) return;                                       // stopped while this frame was read
    drawBoxes($('#scr-overlay'), f.w, f.h, r.plates, 'bn');
    $('#scr-stat').textContent = `${r.ms.total} ms model · ${(performance.now() - t0).toFixed(0)} ms round trip · ${f.w}×${f.h} · ${r.plates.length} plate(s)`
      + (r.dark_zoom_used ? ' · dark zoom' : '') + (r.night_mode ? ' · night mode' : r.looks_dark ? ' · looks dark: turn night mode on' : '');
    logSaved($('#scr-events'), r.stored);
    if (r.stored.length) { scrSaved += r.stored.length; scrLast.unshift(...r.stored); scrLast.length = Math.min(scrLast.length, 3); renderScrLast(); }
    scrEmpty = r.plates.length ? 0 : scrEmpty + 1;
    if (scrSurface === 'monitor') return;                        // keep the whole-screen warning up
    const small = r.plates.find(p => (p.box[2] - p.box[0]) < 0.04 * f.w);
    if (r.plates.some(p => p.blurry)) scrTip('This frame is blurry (motion): pause the video on a clear frame to save the plate.');
    else if (small) scrTip('The plate is small in the shared picture: make the video bigger in its tab (YouTube full screen or theatre mode) and pick 1080p.');
    else if (r.plates.some(p => p.status === 'review')) scrTip('The readers do not agree on this plate yet.');
    else if (r.plates.length) scrTip(r.stored.length ? `Saved: ${r.stored.map(p => p.text_en).join(', ')}` : 'Plate found.', true);
    else if (!r.night_mode && r.looks_dark && scrEmpty >= 6) scrTip('This video looks dark: turn Night mode on (top right).');
    else if (scrEmpty >= 30) scrTip('No plate found yet. Plates need to be large and sharp: a dashcam or roadside video in 1080p works best.');
    else if (scrEmpty >= 3) scrTip('');
  } catch (e) { $('#scr-stat').textContent = 'error: ' + e.message; }
  finally { scrBusy = false; }
}
// full screen: the video, the boxes, the last saved plates and a Stop button (Esc or "Exit full screen" to leave)
function toggleFull() {
  const el = $('#scr-view');
  if (document.fullscreenElement) return document.exitFullscreen().catch(() => {});
  if (!scrTimer) return toast('Share a tab first', true);
  el.requestFullscreen?.().catch(fullFailed);
}
// some browsers only fire 'fullscreenerror' (the promise is never rejected), so listen to both
function fullFailed() { toast('Full screen is not allowed in this browser: use Chrome or Edge (or press F11 and make the window large)', true); }
document.addEventListener('fullscreenerror', fullFailed);
$('#scr-full').addEventListener('click', toggleFull);
$('#scr-exit').addEventListener('click', toggleFull);
$('#scr-view').addEventListener('dblclick', toggleFull);
document.addEventListener('fullscreenchange', () => {
  const on = document.fullscreenElement === $('#scr-view');
  $('#scr-full').lastChild.textContent = on ? 'Exit full screen' : 'Full screen';
});
document.addEventListener('keydown', e => {
  if ((e.key === 'f' || e.key === 'F') && !e.ctrlKey && !e.metaKey && !e.altKey && $('#tab-screen').classList.contains('on')
      && !/^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || '')) { e.preventDefault(); toggleFull(); }
});
$('#scr').addEventListener('resize', () => {                // the view takes the shared picture's shape
  const v = $('#scr'); if (v.videoWidth) $('#scr-view').style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`;
});
scrButtons();

// ---------------------------------------------------------------- records tab
let recView = 'cards', recLimit = 120;
$('#r-view').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  $$('#r-view button').forEach(x => x.classList.toggle('on', x === b));
  recView = b.dataset.v;
  try { localStorage.setItem('lpr-view', recView); } catch { /* ignore */ }
  loadRecords();
});
try {
  const v = localStorage.getItem('lpr-view');
  if (v) { recView = v; $$('#r-view button').forEach(x => x.classList.toggle('on', x.dataset.v === v)); }
} catch { /* ignore */ }
function sinceValue() {
  const v = $('#r-since').value;
  if (!v) return null;
  if (v === 'today') { const d = new Date(); d.setHours(0, 0, 0, 0); return d.getTime() / 1000; }
  return Date.now() / 1000 - Number(v) * 86400;
}
function filters() { return { q: $('#r-q').value.trim(), status: $('#r-status').value, since: sinceValue() }; }
async function loadRecords() {
  try {
    const s = await api('/api/stats');
    updateCount(s.plates);
    const bs = s.by_status || {};
    $('#stats').innerHTML = [
      [s.plates, 'plates saved', ''], [s.today, 'saved today', ''], [bs.verified || 0, 'verified', 'good'],
      [(bs.review || 0), 'need a manual check', (bs.review ? 'warn' : '')],
      [s.watch_hits, 'watchlist matches', s.watch_hits ? 'bad' : ''],
      [(s.folder_bytes / 1048576).toFixed(1) + ' MB', 'records folder size', ''],
    ].map(([b, t, c]) => `<div class="stat ${c}"><b>${esc(b)}</b><span>${t}</span></div>`).join('');
    $('#csv-path').textContent = s.csv;
    $('#img-path').textContent = s.folder + (s.folder.includes('\\') ? '\\' : '/') + 'plate_images';
    const f = filters();
    const q = new URLSearchParams({ q: f.q, status: f.status, limit: recLimit });
    if (f.since) q.set('since', f.since);
    const rows = await api('/api/history?' + q);
    renderRecords(rows, s.plates);
  } catch (e) { toast(e.message, true); }
}
function renderRecords(rows, total) {
  const el = $('#r-list');
  if (!rows.length) {
    const filtered = $('#r-q').value || $('#r-status').value || $('#r-since').value;
    el.innerHTML = `<div class="empty"><b>${filtered ? 'No records match these filters' : 'No records yet'}</b>
      ${filtered ? 'Clear the search or pick another status or date.' : 'Read a photo, a video or use the live camera: every plate found is saved here.'}</div>`;
    return;
  }
  const src = r => `${esc(r.kind || '')}${r.track_id != null ? ' · vehicle #' + r.track_id : ''}`;
  if (recView === 'table') {
    el.innerHTML = `<div class="table-wrap"><table><thead><tr><th>No</th><th>Vehicle</th><th>Plate picture</th><th>Plate (Bangla)</th><th>English</th>
      <th>Status</th><th>Saved</th><th>Source</th><th></th></tr></thead><tbody>${rows.map(r => `<tr class="${r.watch_hit ? 'hit' : ''}">
      <td class="mono">${r.id}</td>
      <td>${r.vehicle_crop ? `<img class="vthumb" src="${media(r.vehicle_crop)}" alt="" loading="lazy" data-zoom="${media(r.vehicle_crop)}" data-cap="${esc(r.vehicle_type || '')} · ${esc(r.text)}">` : '<small>—</small>'}<br><small>${esc(r.vehicle_type || '')}</small></td>
      <td>${r.crop ? `<img src="${media(r.crop)}" alt="" loading="lazy" data-zoom="${media(r.crop)}" data-cap="${esc(r.text)}">` : '<small>no picture</small>'}</td>
      <td class="bn">${esc(r.text) || '—'}</td><td class="mono">${esc(r.text_en)}</td>
      <td>${chip(r.status)}${r.watch_hit ? ' <span class="chip hit">Watchlist</span>' : ''}${r.night ? ' ' + nightChip(1) : ''}</td>
      <td>${when(r.created)}</td><td>${src(r)}<br><small>${esc(r.filename || '')}</small></td>
      <td>${fixBtn(r, r.status === 'corrected' ? 'Edit' : 'Correct')}<button class="no-btn" data-del="${r.id}" title="Delete this record">${icon('trash')}</button></td></tr>`).join('')}</tbody></table></div>`;
  } else {
    el.innerHTML = `<div class="rgrid">${rows.map(r => `<div class="rcard ${r.watch_hit ? 'hit' : ''}">
      ${r.vehicle_crop ? `<div class="img veh" data-zoom="${media(r.vehicle_crop)}" data-cap="${esc(r.vehicle_type || '')} · ${esc(r.text)}"><img src="${media(r.vehicle_crop)}" alt="" loading="lazy"></div>` : ''}
      <div class="img" ${r.crop ? `data-zoom="${media(r.crop)}" data-cap="${esc(r.text)}"` : ''}>${r.crop ? `<img src="${media(r.crop)}" alt="" loading="lazy">` : '<span class="none">no picture</span>'}</div>
      <div class="body"><div class="bn">${esc(r.text) || '—'}</div><div class="pen">${esc(r.text_en)}</div>
        <div class="chips">${chip(r.status)}${r.watch_hit ? '<span class="chip hit">Watchlist</span>' : ''}${nightChip(r.night)}${vehChip(r.vehicle_type)}</div>
        ${r.corrected ? `<div class="pen">model read: <span class="bn">${esc(r.model_text || '')}</span></div>` : ''}${fixBtn(r, r.status === 'corrected' ? 'Edit' : 'Correct')}
        <div class="meta"><span>#${r.id} · ${when(r.created)} · ${src(r)}</span>
          <button class="no-btn del" data-del="${r.id}" title="Delete this record">${icon('trash')}</button></div></div></div>`).join('')}</div>`;
  }
  if (rows.length >= recLimit && total > rows.length) {
    el.insertAdjacentHTML('beforeend', `<div class="more-btn"><button class="btn" id="r-more">Show more</button></div>`);
    $('#r-more').addEventListener('click', () => { recLimit += 120; loadRecords(); });
  }
}
$('#r-list').addEventListener('click', async e => {
  const b = e.target.closest('[data-del]'); if (!b) return;
  e.stopPropagation();
  if (!confirm(`Delete record #${b.dataset.del} and its plate picture?`)) return;
  try { await api('/api/plate/' + b.dataset.del, { method: 'DELETE' }); toast('Record deleted'); loadRecords(); }
  catch (err) { toast(err.message, true); }
});
$('#r-refresh').addEventListener('click', loadRecords);
$('#r-q').addEventListener('input', () => { clearTimeout(loadRecords._t); loadRecords._t = setTimeout(loadRecords, 250); });
$('#r-status').addEventListener('change', loadRecords);
$('#r-since').addEventListener('change', loadRecords);
$('#r-export').addEventListener('click', async () => {
  const b = $('#r-export'); b.disabled = true;
  const old = b.innerHTML; b.innerHTML = '<span class="spinner" style="width:16px;height:16px;border-width:2px"></span>Exporting…';
  try {
    const r = await api('/api/export', { method: 'POST', body: JSON.stringify(filters()) });
    const box = $('#export-done');
    box.innerHTML = `${icon('check')}<span class="grow"><b>${r.plates} plates exported</b> with ${r.images} pictures to <code>${esc(r.folder)}</code></span>
      <a class="btn small primary" href="${r.download}">${icon('download')}Download .zip</a>
      ${INFO?.local ? `<button class="btn small" id="open-export" data-name="${esc(r.name)}">${icon('folder')}Open folder</button>` : ''}`;
    box.classList.remove('hidden');
    $('#open-export')?.addEventListener('click', ev => openFolder('export', ev.currentTarget.dataset.name));
    toast('Export ready');
  } catch (e) { toast(e.message, true); }
  b.disabled = false; b.innerHTML = old;
});
async function openFolder(what, name) {
  try { await api('/api/open', { method: 'POST', body: JSON.stringify({ what, name }) }); toast('Opened in File Explorer'); }
  catch (e) { toast(e.message, true); }
}
$('#r-open').addEventListener('click', () => openFolder('records'));
$('#r-clear').addEventListener('click', async () => {
  if (!confirm('Delete ALL saved records, plate pictures and photos from this PC? Exports already made are kept.')) return;
  try { await api('/api/clear', { method: 'POST' }); toast('All records deleted'); loadRecords(); } catch (e) { toast(e.message, true); }
});
$('#r-ret').addEventListener('click', async () => {
  const d = prompt('Delete records older than how many days?', '30');
  if (d === null) return;
  if (!(Number(d) >= 0)) return toast('Type a number of days', true);
  try {
    const j = await api('/api/retention', { method: 'POST', body: JSON.stringify({ days: Number(d) }) });
    toast(`${j.deleted_plates} records older than ${d} days deleted`); loadRecords();
  } catch (e) { toast(e.message, true); }
});

// ---------------------------------------------------------------- watchlist
async function loadWatch() {
  try {
    const w = await api('/api/watchlist');
    $('#w-list').innerHTML = w.map(x => `<div class="witem">${icon('bell')}<span class="bn">${esc(x.text)}</span>
      <span class="grow">${esc(x.note) || 'no note'} · added ${new Date(x.created * 1000).toLocaleDateString()}</span>
      <button class="btn small danger" data-id="${x.id}">Remove</button></div>`).join('')
      || '<div class="empty"><b>The watchlist is empty</b>Add a plate above to be alerted when it is read.</div>';
  } catch (e) { toast(e.message, true); }
}
$('#w-list').addEventListener('click', async e => {
  const b = e.target.closest('[data-id]'); if (!b) return;
  await api('/api/watchlist/' + b.dataset.id, { method: 'DELETE' }); loadWatch();
});
async function addWatch() {
  try {
    await api('/api/watchlist', { method: 'POST', body: JSON.stringify({ text: $('#w-text').value, note: $('#w-note').value }) });
    $('#w-text').value = $('#w-note').value = ''; loadWatch(); toast('Added to the watchlist');
  } catch (e) { toast(e.message, true); }
}
$('#w-add').addEventListener('click', addWatch);
['#w-text', '#w-note'].forEach(id => $(id).addEventListener('keydown', e => { if (e.key === 'Enter') addWatch(); }));

// ---------------------------------------------------------------- about
const pc = x => (x == null ? '—' : (+x).toFixed(2) + ' %');
async function renderAbout() {
  if (!INFO) await pollEngine();
  const m = INFO?.model || {};
  const e = m.e2e || {}, c = m.crops || {}, cpu = m.cpu || {};
  $('#model-card').innerHTML = `<h2>${esc(m.name || 'BanglaLPR V5')}</h2>
    <p class="muted">${esc(m.changes || '')}</p>
    ${m.measured_on ? `<div class="kpi">
      <div><b>${pc(e['plate_exact_%'])}</b><span>whole plate exactly right (${e.plates ?? '—'} test photos)</span></div>
      <div><b>${pc(e['char_acc_%'])}</b><span>characters right (same photos)</span></div>
      <div><b>${pc(c['plate_exact_%'])}</b><span>plate exactly right (${c.plates ?? '—'} test plate crops)</span></div>
      <div><b>${e.fps_mean ?? '—'} / ${cpu.fps_mean ?? '—'}</b><span>photos per second, GPU / CPU only</span></div>
    </div>
    <p class="note">These numbers were measured on ${esc(m.measured_on)} with the ${esc((m.measured_version || '').toUpperCase())} engine.</p>` : ''}
    <p class="note">V5 is V4 with new character readers, trained again with night plates (Dec 2026), and on dark photos
      a night-trained plate detector as a second look. The settings were chosen on validation
      (<code>results/V5_VAL_RESULTS.md</code>). Night test run, 7 Dec 2026 (labels made by Claude (AI), one blind labeller;
      <code>V5_Night_Work/7_Proof_run/RESULTS.md</code>):</p>
      <ul class="muted">
        <li>Plates found in 150 night 4K video frames: V2 13.8 % → V5 night mode 20.9 % (+16 / −0, p &lt; 0.001). V4 finds
          about the same (21.8 %): the gain comes from the dark zoom that V4 added.</li>
        <li>Night crops read exactly: V2 82.1 % → V5 night mode 84.5 % (not significant).</li>
        <li>NightLPD-BD test, end to end: V2 88.4 %, V5 86.0 % (not significant).</li>
      </ul>`;
}

// ---------------------------------------------------------------- start
(async function init() {
  showNight();
  const info = await pollEngine();
  if (info?.samples?.length) {
    $('#samples').innerHTML = info.samples.map((s, i) => `<button class="sample" data-i="${i}">
      <img src="/sample/${encodeURIComponent(s.file)}" loading="lazy" alt=""><span>${esc(s.text)}</span></button>`).join('');
    $('#samples').addEventListener('click', e => {
      const el = e.target.closest('.sample'); if (el) sendSample(info.samples[+el.dataset.i]);
    });
  } else $('#samples-box').classList.add('hidden');
  if (info && !info.local) $$('.local-only').forEach(x => x.classList.add('hidden'));
  if (info && !info.demo_clip) $('#demo-video').classList.add('hidden');
  refreshCount();
  const t = location.hash.slice(1);
  if (t && $('#tab-' + t)) showTab(t);
})();
