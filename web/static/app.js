(() => {
  const NO_DATA = '暂无数据';
  let currentView = 'raw';
  let currentTarget = 'B';
  let currentTakeoffMode = 'position';
  let missionTriggerPending = false;
  let logSeq = 0;
  let logFilter = 'all';
  let allLogs = [];
  let toastTimer = null;

  const $ = (id) => document.getElementById(id);

  function showToast(msg, type = 'info') {
    const el = $('toast');
    el.textContent = msg;
    el.className = 'toast ' + (type === 'err' ? 'err' : type === 'ok' ? 'ok' : '');
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add('hidden'), 4200);
  }

  function setVal(id, text, cls = '') {
    const el = $(id);
    if (!el) return;
    el.textContent = (text === null || text === undefined || text === '') ? NO_DATA : String(text);
    el.className = 'm-val' + (cls ? ' ' + cls : '');
  }

  function updateNodePill(nodeKey, label, state) {
    const el = $('ns-' + nodeKey);
    if (!el) return;
    const textMap = { managed: '运行中', external: '外部运行', stopped: '未启动' };
    el.textContent = `${label}: ${textMap[state] || '未知'}`;
    el.className = 'pill ' + (state === 'managed' ? 'managed' : state === 'external' ? 'external' : '');
  }

  async function apiPost(url, payload) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload || {}),
    });
    const data = await res.json().catch(() => ({ ok: false, message: '响应解析失败' }));
    return { status: res.status, data };
  }

  // 1. 切换摄像头视图
  $('view-tabs').addEventListener('click', (e) => {
    const btn = e.target.closest('.tab');
    if (!btn) return;
    const view = btn.dataset.view;
    if (!view || view === currentView) return;
    currentView = view;
    document.querySelectorAll('#view-tabs .tab').forEach((b) => b.classList.toggle('active', b === btn));
    $('video-feed').src = `/api/stream?view=${encodeURIComponent(view)}&ts=${Date.now()}`;
  });

  // 2. 选择目标字母
  $('letter-grid').addEventListener('click', async (e) => {
    const btn = e.target.closest('.letter-btn');
    if (!btn) return;
    const letter = btn.dataset.letter;
    const { data } = await apiPost('/api/target', { letter });
    if (data.ok) {
      currentTarget = data.target_letter;
      document.querySelectorAll('.letter-btn').forEach((b) => b.classList.toggle('active', b.dataset.letter === currentTarget));
      $('badge-target').textContent = `目标: ${currentTarget}`;
      showToast(data.message, 'ok');
    } else {
      showToast(data.message || '设置目标字母失败', 'err');
    }
  });

  function renderTakeoffMode(mode) {
    currentTakeoffMode = mode === 'hybrid' ? 'hybrid' : 'position';
    document.querySelectorAll('#takeoff-mode-grid .mode-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.mode === currentTakeoffMode);
    });
    const hint = $('takeoff-mode-hint');
    if (hint) {
      hint.textContent = currentTakeoffMode === 'hybrid'
        ? '当前生效：方案 B（前 0.4m 锁偏航速度脱盲，再切位置闭环）。适合绕过 9cm 盲区保护。'
        : '当前生效：方案 A（位置闭环直起）。若离地触发飞控保护自动降落，可一键切方案 B。';
    }
  }

  // 2.5 切换起飞模式
  const modeGrid = $('takeoff-mode-grid');
  if (modeGrid) {
    modeGrid.addEventListener('click', async (e) => {
      const btn = e.target.closest('.mode-btn');
      if (!btn) return;
      const mode = btn.dataset.mode;
      if (!mode || mode === currentTakeoffMode) return;
      const { data } = await apiPost('/api/takeoff_mode', { mode });
      if (data.ok) {
        renderTakeoffMode(data.takeoff_mode);
        showToast(data.message, 'ok');
      } else {
        showToast(data.message || '切换起飞模式失败', 'err');
      }
    });
  }

  // 3. 节点与常规按钮
  document.querySelectorAll('[data-action]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const action = btn.dataset.action;
      btn.disabled = true;
      try {
        const { data } = await apiPost('/api/action', { action });
        showToast(data.message || '操作已发送', data.ok ? 'ok' : 'err');
      } catch (err) {
        showToast('请求失败: ' + err.message, 'err');
      } finally {
        btn.disabled = false;
      }
    });
  });

  $('btn-focus-log').addEventListener('click', () => {
    $('log-section').scrollIntoView({ behavior: 'smooth' });
  });

  // 3.5 一键全部准备（飞控 + 相机 + 视觉预热）
  const btnOnekey = $('btn-onekey-prep');
  if (btnOnekey) {
    btnOnekey.addEventListener('click', async () => {
      btnOnekey.disabled = true;
      btnOnekey.textContent = '正在一键启动飞控/相机/视觉...';
      try {
        await apiPost('/api/action', { action: 'connect_fcu' });
        await apiPost('/api/action', { action: 'start_camera' });
        const { data } = await apiPost('/api/action', { action: 'start_vision' });
        showToast(data.message || '已一键启动全部准备节点，等待预热就绪', data.ok ? 'ok' : 'err');
      } catch (err) {
        showToast('一键准备失败: ' + err.message, 'err');
      } finally {
        setTimeout(() => {
          btnOnekey.disabled = false;
          btnOnekey.textContent = '一键全部准备（飞控 + 相机 + 视觉预热）';
        }, 1500);
      }
    });
  }

  // 4. 启动自动任务（去掉三勾确认弹窗，就绪后一键秒飞）
  $('btn-auto-mission').addEventListener('click', async () => {
    const btn = $('btn-auto-mission');
    if (btn && btn.disabled) return;
    missionTriggerPending = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = '正在触发起飞，请稍候...';
    }
    try {
      const { data } = await apiPost('/api/action', { action: 'start_mission', confirmed: true });
      showToast(data.message || '已触发自动任务', data.ok ? 'ok' : 'err');
    } catch (err) {
      showToast('启动失败: ' + err.message, 'err');
    } finally {
      setTimeout(() => { missionTriggerPending = false; }, 1200);
    }
  });

  const STAGE_LABELS = {
    STANDBY: '待命就绪',
    WAIT_READY: '起飞前检查中',
    PRESTREAM: '预流准备中',
    ARMING: '正在解锁',
    ARMED_HOLD: '已解锁稳机中',
    TAKEOFF: '正在起飞',
    HOVER: '悬停稳定中',
    FOLLOW: '正在巡线',
    BRAKE: '发现字母刹车中',
    OBSERVE: '观察确认字母中',
    ALIGN: '对准目标字母中',
    DESCEND: '缓慢下降中',
    AUTO_LAND: '自动降落中',
    RECOVERY_LAND: '保护降落中',
    DONE: '任务已完成',
    ABORT: '任务已中止',
  };
  const ACTIVE_STAGES = new Set([
    'WAIT_READY', 'PRESTREAM', 'ARMING', 'ARMED_HOLD',
    'TAKEOFF', 'HOVER', 'FOLLOW', 'BRAKE', 'OBSERVE',
    'ALIGN', 'DESCEND', 'AUTO_LAND', 'RECOVERY_LAND',
  ]);

  function updateMissionButtonState(t, nodes) {
    const btn = $('btn-auto-mission');
    const banner = $('mission-ready-banner');
    if (!btn || !banner) return;

    const stage = String(t.mission_stage || '').toUpperCase();
    const reason = t.mission_reason || '';
    const fcuOk = t.fcu_connected === true;
    const camOk = t.camera_connected === true;
    const missionRunning = nodes.mission_node === 'managed' || nodes.mission_node === 'external';
    const armed = t.armed === true;

    if (missionTriggerPending) {
      btn.disabled = true;
      btn.textContent = '正在触发起飞，请稍候...';
      banner.className = 'ready-banner running';
      banner.textContent = '已发送起飞指令，正在等待飞控与任务节点响应...';
      return;
    }

    if (ACTIVE_STAGES.has(stage)) {
      btn.disabled = true;
      const cn = STAGE_LABELS[stage] || stage;
      btn.textContent = `任务运行中：${cn}`;
      banner.className = 'ready-banner running';
      banner.textContent = `任务正在运行（${cn}）${reason ? '：' + reason : ''}。无需重复点击启动。`;
      return;
    }

    if (!fcuOk) {
      btn.disabled = true;
      btn.textContent = '等待飞控连接...';
      banner.className = 'ready-banner warn';
      banner.textContent = '请先点击“1. 连接飞控”，待飞控在线后再启动任务。';
      return;
    }

    if (!camOk) {
      btn.disabled = true;
      btn.textContent = '等待摄像头启动...';
      banner.className = 'ready-banner warn';
      banner.textContent = '请先点击“2. 启动摄像头”，确认画面正常后再启动任务。';
      return;
    }

    if (armed) {
      btn.disabled = true;
      btn.textContent = '飞控已解锁（禁止重复启动）';
      banner.className = 'ready-banner err';
      banner.textContent = '当前飞控处于已解锁状态，请先降落并上锁。';
      return;
    }

    if (stage === 'STANDBY') {
      btn.disabled = false;
      btn.textContent = '已就绪 · 点击立即起飞';
      banner.className = 'ready-banner ok';
      banner.textContent = '预热已完成（待命就绪）！点击下方按钮后将立即起飞。';
      return;
    }

    if (stage === 'DONE' || stage === 'ABORT') {
      btn.disabled = false;
      const cn = STAGE_LABELS[stage] || stage;
      btn.textContent = `重新启动自动任务 (上次: ${cn})`;
      banner.className = stage === 'DONE' ? 'ready-banner ok' : 'ready-banner err';
      banner.textContent = `上次任务已结束（${cn}${reason ? '：' + reason : ''}）。确认安全后可点击重新启动。`;
      return;
    }

    if (missionRunning) {
      btn.disabled = true;
      btn.textContent = '任务节点加载预热中，请稍候...';
      banner.className = 'ready-banner warn';
      banner.textContent = '正在加载任务节点并等待进入待命状态（约 5～10 秒），加载完后按钮会自动亮起。';
      return;
    }

    btn.disabled = true;
    btn.textContent = '请先点“一键全部准备”';
    banner.className = 'ready-banner warn';
    banner.textContent = '点击上方“一键全部准备”会自动启动飞控、相机、视觉与待命任务节点。';
  }

  // 5. 请求正常降落 (真实 MAVROS AUTO.LAND)
  $('btn-request-land').addEventListener('click', async () => {
    if (!window.confirm('确认向飞控发送 AUTO.LAND 正常降落请求？')) return;
    const { data } = await apiPost('/api/action', { action: 'request_land' });
    showToast(data.message || '已发送降落请求', data.ok ? 'ok' : 'err');
  });

  // 5.5 停止全部托管节点 / 退出并关闭控制台
  $('btn-stop-all').addEventListener('click', async () => {
    if (!window.confirm('确认停止由控制台启动的全部节点（飞控/相机/视觉/任务）？外部终端启动的进程不会被强杀。')) return;
    const { data } = await apiPost('/api/action', { action: 'stop_all_nodes' });
    showToast(data.message || '已停止节点', data.ok ? 'ok' : 'err');
  });

  $('btn-shutdown-gcs').addEventListener('click', async () => {
    if (!window.confirm('确认停止控制台启动的节点并彻底退出香橙派网页服务（释放 8080 端口）？')) return;
    const { data } = await apiPost('/api/action', { action: 'shutdown_gcs' });
    showToast(data.message || '控制台已关闭', data.ok ? 'ok' : 'err');
    if (data.ok) {
      $('video-feed').src = '';
      $('server-clock').textContent = '控制台已安全退出（可关闭此页面）';
      $('dot-ros').className = 'dot';
    }
  });

  // 6. 参数读取与保存
  async function loadParams() {
    const form = $('params-form');
    try {
      const res = await fetch('/api/params');
      const data = await res.json();
      if (!data.ok) {
        form.innerHTML = `<div class="hint-text">${data.message || '读取参数失败'}</div>`;
        return;
      }
      form.innerHTML = '';
      data.items.forEach((item) => {
        const wrap = document.createElement('div');
        wrap.className = 'param-item';
        const val = (item.value === null || item.value === undefined) ? '' : item.value;
        wrap.innerHTML = `
          <label for="p-${item.key}">${item.label}</label>
          <input id="p-${item.key}" name="${item.key}" type="number"
                 min="${item.min}" max="${item.max}" step="${item.step}" value="${val}" />
        `;
        form.appendChild(wrap);
      });
    } catch (err) {
      form.innerHTML = `<div class="hint-text">无法读取参数: ${err.message}</div>`;
    }
  }

  $('btn-reload-params').addEventListener('click', loadParams);

  $('btn-save-params').addEventListener('click', async () => {
    const inputs = document.querySelectorAll('#params-form input');
    const params = {};
    inputs.forEach((inp) => {
      if (inp.value !== '') params[inp.name] = Number(inp.value);
    });
    const { data } = await apiPost('/api/params', { params });
    showToast(data.message || '保存完成', data.ok ? 'ok' : 'err');
    const warnEl = $('params-restart-warn');
    if (data.ok && data.restart_required && data.restart_required.length > 0) {
      warnEl.textContent = `参数已写入 YAML，需重启节点 [${data.restart_required.join(', ')}] 后生效。`;
      warnEl.classList.remove('hidden');
    } else if (data.ok) {
      warnEl.classList.add('hidden');
    }
  });

  // 7. 实时遥测轮询 (5 Hz)
  async function pollTelemetry() {
    try {
      const res = await fetch('/api/telemetry');
      const payload = await res.json();
      const t = payload.telemetry || {};
      const nodes = payload.nodes || {};
      if (payload.takeoff_mode) {
        renderTakeoffMode(payload.takeoff_mode);
      }

      $('server-clock').textContent = `时间 ${payload.server_time || '--'} · ${t.ros_available ? 'ROS 2 已连接' : 'ROS 2 未连接'}`;
      $('dot-ros').className = 'dot ' + (t.ros_available ? 'ok' : 'warn');

      if (t.fcu_connected === true) setVal('t-fcu', '已连接', 'ok');
      else if (t.fcu_connected === false) setVal('t-fcu', '未连接', 'err');
      else setVal('t-fcu', NO_DATA);

      setVal('t-cam', t.camera_connected ? '在线' : '离线', t.camera_connected ? 'ok' : 'err');

      if (t.battery_percent !== null && t.battery_voltage !== null) {
        const cls = t.battery_percent < 25 ? 'err' : (t.battery_percent < 40 ? 'warn' : 'ok');
        setVal('t-bat', `${t.battery_percent}% / ${t.battery_voltage}V`, cls);
      } else if (t.battery_voltage !== null) {
        setVal('t-bat', `${t.battery_voltage}V`);
      } else {
        setVal('t-bat', NO_DATA);
      }

      setVal('t-mode', t.fcu_mode);
      if (t.armed === true) setVal('t-armed', '已解锁 (ARMED)', 'err');
      else if (t.armed === false) setVal('t-armed', '已上锁 (DISARMED)', 'ok');
      else setVal('t-armed', NO_DATA);

      setVal('t-alt', t.altitude_m !== null ? `${t.altitude_m.toFixed(2)} m` : NO_DATA);
      setVal('t-vel', t.horizontal_speed_mps !== null ? `${t.horizontal_speed_mps.toFixed(2)} m/s` : NO_DATA);
      setVal('t-yaw', t.yaw_deg !== null ? `${t.yaw_deg.toFixed(1)}°` : NO_DATA);
      setVal('t-fps', t.camera_fps !== null ? `${t.camera_fps} fps` : NO_DATA);

      const latCard = $('card-latency');
      if (t.landing_processing_ms !== null) {
        const high = t.landing_processing_ms > 500;
        latCard.classList.toggle('alert', high);
        setVal('t-lat', `${t.landing_processing_ms} ms${high ? ' (超时)' : ''}`, high ? 'err' : 'ok');
      } else {
        latCard.classList.remove('alert');
        setVal('t-lat', NO_DATA);
      }

      setVal('t-stage', t.mission_stage);
      if (Array.isArray(t.landing_letters)) {
        setVal('t-letters', t.landing_letters.length ? t.landing_letters.join(', ') : '未检测到');
      } else {
        setVal('t-letters', NO_DATA);
      }
      if (t.line_valid === true) setVal('t-line', '已识别', 'ok');
      else if (t.line_valid === false) setVal('t-line', '未识别', 'warn');
      else setVal('t-line', NO_DATA);

      $('badge-pose-hz').textContent = `Pose: ${t.pose_hz !== null ? t.pose_hz + ' Hz' : NO_DATA}`;
      $('ov-stage').textContent = `阶段: ${t.mission_stage || NO_DATA}`;
      $('ov-reason').textContent = `说明: ${t.mission_reason || NO_DATA}`;

      updateNodePill('mavros', '飞控', nodes.mavros);
      updateNodePill('camera_node', '相机', nodes.camera_node);
      updateNodePill('line_node', '黑线', nodes.line_node);
      updateNodePill('landing_node', '字母', nodes.landing_node);
      updateNodePill('mission_node', '任务', nodes.mission_node);
      updateMissionButtonState(t, nodes);
    } catch (_) {
      $('dot-ros').className = 'dot err';
      $('server-clock').textContent = '控制台连接断开';
    }
  }

  // 8. 实时日志轮询 (2 Hz)
  function renderLogs() {
    const box = $('log-box');
    const filtered = logFilter === 'warn'
      ? allLogs.filter((l) => l.level === 'WARN' || l.level === 'ERROR')
      : allLogs;
    box.innerHTML = filtered.map((l) =>
      `<div class="log-line ${l.level}">[${l.time}] [${l.level}] [${l.source}] ${l.message.replace(/</g, '&lt;')}</div>`
    ).join('');
    if ($('log-autoscroll').checked) {
      box.scrollTop = box.scrollHeight;
    }
  }

  async function pollLogs() {
    try {
      const res = await fetch(`/api/logs?since=${logSeq}`);
      const data = await res.json();
      const items = data.items || [];
      if (items.length) {
        items.forEach((it) => {
          allLogs.push(it);
          if (it.seq > logSeq) logSeq = it.seq;
        });
        if (allLogs.length > 400) allLogs = allLogs.slice(-400);
        renderLogs();
      }
    } catch (_) {}
  }

  $('log-filter-all').addEventListener('click', () => {
    logFilter = 'all';
    $('log-filter-all').classList.add('active');
    $('log-filter-warn').classList.remove('active');
    renderLogs();
  });
  $('log-filter-warn').addEventListener('click', () => {
    logFilter = 'warn';
    $('log-filter-warn').classList.add('active');
    $('log-filter-all').classList.remove('active');
    renderLogs();
  });
  $('log-clear').addEventListener('click', () => {
    allLogs = [];
    renderLogs();
  });

  loadParams();
  async function telemetryLoop() {
    await pollTelemetry();
    setTimeout(telemetryLoop, 500);
  }
  async function logLoop() {
    await pollLogs();
    setTimeout(logLoop, 1000);
  }
  telemetryLoop();
  logLoop();
})();
