(function () {
  'use strict';

  // 数据块只有 id、能力和 A/B 对应的运行与模型名；盲评时不显示，揭晓时才写进页面。
  var data = JSON.parse(document.getElementById('abpage-data').textContent);
  var KEY = 'abpage:' + data.build_id;
  var FORMAT = 'd3eval-abpage-results';
  var VERSION = 1;

  var itemById = {};
  data.items.forEach(function (it) { itemById[it.id] = it; });

  var cards = {};
  document.querySelectorAll('article[data-item]').forEach(function (el) {
    cards[el.getAttribute('data-item')] = el;
  });

  // 状态：{ 条目 id: { pick, rated_at, updated_at, note, changed_after_reveal } }。pick 是位置：'A'、'B' 或 'same'。
  function readStored() {
    try {
      var raw = window.localStorage.getItem(KEY);
      var parsed = raw ? JSON.parse(raw) : {};
      return (parsed && typeof parsed === 'object') ? parsed : {};
    } catch (e) {
      return {};
    }
  }

  // 按条目合并：同一条两边都有的，取 updated_at 较晚的那个。
  // 存储写不进去的时候（配额满、被禁用），内存里还没存下的评分不能被存储里的旧状态盖掉。
  function mergeStates(mine, stored) {
    var merged = {};
    Object.keys(stored).forEach(function (id) { merged[id] = stored[id]; });
    Object.keys(mine).forEach(function (id) {
      var other = merged[id];
      if (!other || String(mine[id].updated_at || '') >= String(other.updated_at || '')) {
        merged[id] = mine[id];
      }
    });
    return merged;
  }

  var state = readStored();

  function setSaved(text, warn) {
    var el = document.getElementById('saved');
    el.textContent = text;
    el.classList.toggle('warn', !!warn);
  }

  function persist() {
    try {
      window.localStorage.setItem(KEY, JSON.stringify(state));
      setSaved('已自动保存在本浏览器', false);
    } catch (e) {
      setSaved('没能保存到本浏览器（' + e.name + '）。结束前请点「导出结果」备份。', true);
    }
  }

  function nowIso() { return new Date().toISOString(); }

  function chosenLabel(it, pick) {
    if (pick === 'same') return '差不多';
    return pick === 'A' ? it.a_model : it.b_model;
  }

  function render(id) {
    var el = cards[id];
    var it = itemById[id];
    var st = state[id] || {};
    el.querySelectorAll('[data-pick]').forEach(function (btn) {
      btn.setAttribute('aria-pressed', String(btn.getAttribute('data-pick') === st.pick));
    });
    var note = el.querySelector('[data-note]');
    // 正在输入的那个框不动，免得把打到一半的字冲掉
    if (document.activeElement !== note && note.value !== (st.note || '')) { note.value = st.note || ''; }
    var stateEl = el.querySelector('[data-state]');
    var reveal = el.querySelector('[data-reveal]');
    var rated = !!st.pick;
    el.classList.toggle('rated', rated);
    if (rated) {
      stateEl.textContent = st.changed_after_reveal ? '已评（揭晓后改过）' : '已评';
      reveal.textContent = 'A 是 ' + it.a_model + '，B 是 ' + it.b_model + '。你选的：' + chosenLabel(it, st.pick);
      reveal.hidden = false;
    } else {
      stateEl.textContent = '未评';
      reveal.textContent = '';
      reveal.hidden = true;
    }
  }

  function updateProgress() {
    var total = data.items.length;
    var done = data.items.filter(function (it) { return !!(state[it.id] && state[it.id].pick); }).length;
    document.getElementById('done').textContent = String(done);
    document.getElementById('left').textContent = String(total - done);
    document.getElementById('bar').style.width = (total ? (100 * done / total) : 0) + '%';
  }

  function renderAll() {
    Object.keys(cards).forEach(render);
    updateProgress();
  }

  // 改动前、刷新前：把存储里的状态合进来（别的标签页可能刚写过）
  function sync() {
    state = mergeStates(state, readStored());
  }

  function onPick(id, pick) {
    sync();
    var st = state[id] || {};
    var now = nowIso();
    if (!st.pick) {
      st.pick = pick;  // 第一次选择：揭晓
      st.rated_at = now;
    } else if (st.pick !== pick) {
      st.pick = pick;  // 揭晓后改选择（包括在别的标签页里揭晓的）：记下来
      st.changed_after_reveal = true;
    } else {
      renderAll();  // 没有变化，也把界面和存储对齐
      return;
    }
    st.updated_at = now;
    state[id] = st;
    persist();
    renderAll();
  }

  function onNote(id, text) {
    sync();
    var st = state[id] || {};
    st.note = text;
    st.updated_at = nowIso();
    state[id] = st;
    persist();
  }

  // 导出：每条都列出（没评的 choice 为 null）。揭晓信息（a_run、a_model 等）只给评过的条目。
  // chosen_run 是所选的运行目录（差不多和没评的为 null）：汇总靠它判断哪一边，不靠显示名。
  function exportDoc() {
    var rows = data.items.map(function (it) {
      var st = state[it.id] || {};
      var rated = !!st.pick;
      var chosenRun = (rated && st.pick !== 'same') ? (st.pick === 'A' ? it.a_run : it.b_run) : null;
      return {
        id: it.id,
        ability: it.ability,
        a_run: rated ? it.a_run : null,
        b_run: rated ? it.b_run : null,
        a_model: rated ? it.a_model : null,
        b_model: rated ? it.b_model : null,
        choice: rated ? (st.pick === 'same' ? 'same' : chosenLabel(it, st.pick)) : null,
        chosen_run: chosenRun,
        note: st.note || '',
        rated_at: rated ? (st.rated_at || null) : null,
        updated_at: st.updated_at || null,
        changed_after_reveal: !!st.changed_after_reveal
      };
    });
    return {
      format: FORMAT,
      version: VERSION,
      build_id: data.build_id,
      exported_at: nowIso(),
      runs: data.runs,
      items: rows
    };
  }

  function onExport() {
    sync();
    renderAll();
    var doc = exportDoc();
    var blob = new Blob([JSON.stringify(doc, null, 2)], { type: 'application/json' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'abpage-' + data.build_id + '-' + doc.exported_at.replace(/[:.]/g, '-') + '.json';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
  }

  Object.keys(cards).forEach(function (id) {
    var el = cards[id];
    el.querySelectorAll('[data-pick]').forEach(function (btn) {
      btn.addEventListener('click', function () { onPick(id, btn.getAttribute('data-pick')); });
    });
    var note = el.querySelector('[data-note]');
    note.addEventListener('input', function () { onNote(id, note.value); });
  });
  document.getElementById('export').addEventListener('click', onExport);
  // 同一个页面开在别的标签页里写了存储：这边跟着刷新（只有别的标签页写入时才会触发）
  window.addEventListener('storage', function (e) {
    if (e.key === KEY || e.key === null) {  // null：存储被整体清空
      sync();
      renderAll();
    }
  });
  renderAll();
})();
