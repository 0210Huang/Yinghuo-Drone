# 萤火无人机（Yinghuo-Drone）自主巡线与字母定点降落系统

> **适用对象**：接手调试与改进的团队成员及 AI Agent。  
> 本文档完整概述系统的硬件环境、软件架构、核心控制与视觉算法、相对老师基线代码的每一处修改、一键部署脚本用法，以及当前的实测进度与排错速查表。

---

## 1. 任务目标与硬件运行环境

### 1.1 任务流程
1. 启动前由现场人员指定目标降落字母（`A` / `B` / `C` / `D`，默认 `B`）。
2. 无人机从地面黑线上的起飞架自主起飞并悬停稳定。
3. 沿地面黑线自主巡线飞行，自动忽略非目标字母。
4. 识别到指定目标字母后刹车停稳、多帧复核、视觉对准中心，随后锁定水平位置缓慢下降并移交 PX4 `AUTO.LAND` 完成着陆。

### 1.2 机载硬件与软件环境
| 项目 | 配置详情 |
| --- | --- |
| 机载计算机 | Orange Pi Zero 2W（Ubuntu 24.04 ARM64，约 4 GB RAM） |
| 中间件 | ROS 2 Jazzy（`ROS_DOMAIN_ID=41`） |
| 飞控 | PX4 Autopilot v1.16（串口 `serial:///dev/ttyUSB0:460800`） |
| 视觉传感器 | 下视 USB 摄像头 `/dev/video1`（`640x480`，`MJPG`，约 `16~25 fps`） |
| 定位传感器 | 下视光流 + 激光测距（ToF）；起飞架离地高度约 `9 cm` |
| 机载工作空间 | `/home/orangepi/Huang/yinghuo_ws/`（`--symlink-install` 构建，修改 `src/` 下 Python 文件直接生效） |
| 网页地面站路径 | `/home/orangepi/Huang/web/`（监听端口 `8080`） |
| 实时任务日志 | `/home/orangepi/Huang/logs/latest_mission.log`（逐行 `fsync` 强制落盘，拔电不丢） |
| 供电要求 | **实飞及全视觉联调必须使用满电 4S 锂电池**（纯 USB 5V 供电会欠压重启） |

---

## 2. 仓库目录结构

```text
.
├── README.md                                  # 本说明书（架构、算法、部署与接手指南）
├── mission.py                                 # 早期独立参考脚本
├── robot_vision/                              # ROS 2 核心视觉与任务控制功能包
│   ├── config/
│   │   ├── mission_params.yaml                # 集中参数配置（相机/黑线/字母/起飞/巡线/降落）
│   │   └── mavros_minimal_plugins.yaml        # 轻量化 MAVROS 插件白名单
│   ├── launch/
│   │   ├── mavros_minimal.launch.py           # 轻量 MAVROS 启动文件
│   │   ├── mission_flight.launch.py           # 飞行任务启动文件
│   │   └── vision_debug.launch.py             # 地面纯视觉调试启动文件
│   ├── models/abcd_svm/
│   │   ├── letters-svm.xml.gz                 # OpenCV RBF-SVM 字母分类模型（A/B/C/D）
│   │   └── manifest.json                      # 模型 SHA-256 完整性校验清单
│   ├── robot_vision/
│   │   ├── camera_node.py                     # 下视相机采集节点（发布 /camera/image_raw）
│   │   ├── line_node.py                       # 黑线骨架提取与切线拟合节点（发布 /vision/line）
│   │   ├── landing_node.py                    # 字母检测节点（发布 /vision/landing）
│   │   ├── prepare.py                         # 字母候选框预处理与几何过滤（提速核心）
│   │   ├── letter_detector.py                 # SVM 模型加载、SHA-256 校验与推理封装
│   │   ├── mission_node.py                    # 核心任务状态机 + MAVROS 飞控适配层
│   │   └── offline_debug.py                   # 离线图片回放调试工具
│   └── tests/
│       └── test_robot_vision.py               # 离线单元测试与 Bug 回归测试套件
├── web/                                       # 轻量中文网页地面站（零第三方重框架）
│   ├── server.py                              # HTTP + MJPEG 服务端（端口 8080）
│   ├── ros_bridge.py                          # ROS 2 话题/服务桥接与遥测聚合
│   ├── process_manager.py                     # ROS 2 节点托管、参数读写、实时日志落盘
│   ├── start_web.sh                           # 香橙派端网页控制台启动脚本
│   ├── deploy_to_orangepi.sh                  # 一键同步代码并重启香橙派网页服务脚本
│   └── static/
│       ├── index.html                         # 主控页面（视频流/起飞模式开关/参数/日志）
│       ├── preflight.html                     # PX4 解锁前自检与事件码诊断向导页
│       ├── app.js                             # 前端轮询与按钮防误点状态机
│       └── style.css                          # 暗色界面样式
└── sim_mission/                               # 仿真任务参考脚本
```

---

## 3. 系统整体架构

```mermaid
flowchart LR
  subgraph HW["机载硬件层"]
    CAM["USB 下视相机 (/dev/video1)"]
    FCU["PX4 飞控 (/dev/ttyUSB0:460800)"]
  end

  subgraph ROS["ROS 2 节点层 (ROS_DOMAIN_ID=41)"]
    CN["camera_node\n/camera/image_raw"]
    LN["line_node\n/vision/line"]
    DN["landing_node\n(prepare + SVM)\n/vision/landing"]
    MN["mission_node\n状态机 + 控制器\n/mission/status\n/mission/trigger_takeoff"]
    MV["mavros_node\n/mavros/*"]
  end

  subgraph WEB["网页地面站层 (Port 8080)"]
    PM["process_manager.py\n进程托管 + YAML + fsync 日志"]
    RB["ros_bridge.py\n遥测聚合 + MJPEG"]
    SV["server.py + static/\n操作面板 + 预检页"]
  end

  CAM --> CN
  CN --> LN
  CN --> DN
  LN --> MN
  DN --> MN
  MN <--> MV
  FCU <--> MV
  MV --> RB
  CN --> RB
  LN --> RB
  DN --> RB
  MN <--> RB
  RB --> SV
  PM --> SV
  PM -. "启停与参数注入" .-> ROS
```

### 关键工程隔离设计
- **MAVROS 干净环境隔离（`MAVROS_ENV_PREFIX`）**：在 `web/process_manager.py` 中，视觉节点需要挂载 `$HOME/Huang/deps/root` 下的 `libcv_bridge.so`，但若把该目录注入 `mavros_node` 的 `LD_LIBRARY_PATH`，会导致 `mavros_node` 运行约 40 秒后触发 `SIGABRT (-6)` 崩溃。因此 `connect_fcu()` 强制 `unset LD_LIBRARY_PATH PYTHONPATH` 后仅加载系统 `/opt/ros/jazzy/setup.bash`。
- **外部进程尊重机制**：`ProcessManager` 通过纯 Python 扫描 `/proc`（带 3 秒缓存，零子进程 fork 开销）检测外部终端运行的节点，绝不擅自强杀队友的调试进程，避免抢占 `/dev/video1` 或 `/dev/ttyUSB0`。

---

## 4. 核心算法与控制设计

### 4.1 坐标系变换与相机安装角标定
- **图像坐标系**：左上角为原点，`x` 向右，`y` 向下。
- **图像到机体系（`mission_node.py: image_to_body`）**：
  ```python
  def image_to_body(vector, camera_yaw_deg):
      # 0 deg: 图像上方 = 机头正前方; +90 deg: 图像上方 = 机身右侧
      return rotate((-vector[1], vector[0]), math.radians(camera_yaw_deg))
  ```
- **机体系到世界系（NED ↔ ENU）**：
  - `mission_node` 内部统一使用 **NED**（北东地）；`MavrosTelemetry` 与 `mavros_target_fields()` 负责与 MAVROS 的 **ENU** 互转（自反变换，与老师基线完全一致）。
- **本机实测标定值**：
  - 本机下视摄像头物理上相对机头斜装了约 `46°`。经桌沿直线拟合与黑胶带主轴 SVD 拟合（误差 `< 1°`）并结合实飞方向验证，当前配置为 **`camera_yaw_deg: 134.0`**。
  - **重新标定口诀**：把手指放在机头正前方的镜头下，看手指在原始画面中相对正上方（12 点钟）的角度 `θ`：顺时针偏 `θ°` 填 `-θ`，逆时针偏 `θ°` 填 `+θ`。

### 4.2 完整任务状态机

```mermaid
stateDiagram-v2
  [*] --> STANDBY : standby_mode=true (零飞控输出)
  STANDBY --> WAIT_READY : /mission/trigger_takeoff
  [*] --> WAIT_READY : standby_mode=false
  WAIT_READY --> PRESTREAM : 遥测/高度/视觉就绪
  PRESTREAM --> ARMING : 预流 1.0s (零速度+锁偏航)
  ARMING --> ARMED_HOLD : OFFBOARD 且已解锁
  ARMED_HOLD --> TAKEOFF : 稳机 0.5s
  TAKEOFF --> HOVER : 达到目标高度且速度收敛
  HOVER --> FOLLOW : 悬停 1.0s 且连续 2 帧有效黑线
  FOLLOW --> BRAKE : 连续 2 帧目标字母触发
  BRAKE --> OBSERVE : 水平速度 <= 0.18 m/s 持续 0.5s
  OBSERVE --> ALIGN : 2.5s 内收齐 2 个严格新帧
  OBSERVE --> FOLLOW : 观察超时未确认 (防误降)
  ALIGN --> DESCEND : 误差<=0.20, 速度<=0.18, 稳0.5s且>=2帧
  ALIGN --> FOLLOW : 对准中丢目标超 2.0s
  DESCEND --> AUTO_LAND : 锁定固定XY缓降至 0.35m
  AUTO_LAND --> DONE : PX4 确认着陆并上锁
  TAKEOFF --> RECOVERY_LAND : 高度源失效
  FOLLOW --> RECOVERY_LAND : 高度源失效
  RECOVERY_LAND --> DONE : AUTO.LAND 落地
```

### 4.3 地面解锁机制与 QGC 兼容性
- **问题根因**：本机起飞架离地仅 `9 cm`，低于 PX4 默认参数 `EKF2_MIN_RNG = 0.1 m`。未改参数时，EKF2 拒绝地面测距融合，若在地面发送 `POSITION` 设定点，PX4 会触发 `check_modes_local_pos (EVENT 13835193)` 并拒绝解锁（`EVENT 133277`）。
- **代码层方案**：在 `PRESTREAM`、`ARMING`、`ARMED_HOLD` 三个地面阶段，发送零速度且锁定绝对偏航角的指令：
  - `Setpoint(kind='velocity_xyz', vx=0.0, vy=0.0, vz=0.0, yaw=self.yaw_hold, use_yaw_rate=False)`（`type_mask = 2503`）。
  - 仅依赖姿态与速度估计即可在 9 cm 起飞架上直接解锁，同时锁死机头不偏航。
- **与 QGC 完全兼容**：如果在 QGC 中将 `EKF2_MIN_RNG` 改为 `0` 并重启飞控，**本套代码无需修改任何一行即可无缝运行**，且离地瞬间估计更稳定。

### 4.4 双起飞模式与“牵引绳限幅”起飞算法
网页端提供 **起飞模式切换** 开关（`POST /api/takeoff_mode`，自动持久化并刷新待命节点）：
1. **方案 A（`takeoff_mode: 'position'`，默认推荐）**：
   - 离地后切入老师原版位置闭环（`hold_setpoint()` + 5 次多项式高度曲线，`takeoff_duration = 4.0 s`）。
   - **牵引绳限幅修复（解决“贴地 2 秒蓄力 → 离地瞬间猛窜拔高”）**：
     - 实飞日志表明，PX4 从怠速加推力到离地约需 `1.5~2.0 s`；原版曲线不看实际高度持续抬高 `ref`，导致刚离地瞬间误差攒到 `+0.56 ~ +0.76 m` 引发猛窜。
     - 现于 `takeoff_setpoint()` 中限制目标高度最多领先当前实际高度 **`0.30 m`** 且**单调只升不降**，同时关闭垂直速度前馈（`takeoff_velocity_feedforward: false`）：
       ```python
       lead_cap = min(self.cfg.takeoff_height, max(self.takeoff_start_height, self.vehicle.agl) + 0.30)
       bounded_ref = min(self.takeoff_reference(now), lead_cap)
       if not capture:
           bounded_ref = max(self.height_reference, bounded_ref)
       ```
2. **方案 B（`takeoff_mode: 'hybrid'`，防保护兜底）**：
   - 若在未改 `EKF2_MIN_RNG` 时刚离地触发 `PX4 failsafe`，可在网页一键切至方案 B：
   - 阶段 1：用 `velocity_xyz (0, 0, -0.30 m/s)` + 锁定 `yaw_hold` 平缓抬升至 `takeoff_vel_clear_height = 0.35 m` 脱离地面盲区；
   - 阶段 2：到达 `0.35 m` 后重新 `capture_home()` 抓点，无缝切入方案 A 位置闭环爬升至目标高度。

### 4.5 黑线检测与巡线控制
- **`line_node.py`**：灰度阈值 `90` 二值化 → 最大连通域筛选 → `0.5x` 缩放 Zhang-Suen 骨架提取 → 短毛刺裁剪 → 主干直段拟合。为适配实机反光与地面纹路，将 `max_fit_error` 放宽至 `6.0`，`tangent_half_length` 设为 `35.0`。
- **`mission_node.py: line_setpoint()`**：**100% 保留老师原版顺滑巡线公式**，恒定前飞 `forward_speed = 0.12 m/s` + 法向比例纠偏 `line_kp = 0.20` + 偏航跟踪 `yaw_kp = 1.0`（`line_ki = line_kd = 0.0`，`max_horizontal_speed = 0.40 m/s`，`max_yaw_rate = 0.50 rad/s`）。
- **防掉头保护**：在 `update_line()` 连续跟踪分支中，将相邻两帧切线点积门槛从老师原版的 `0.05`（允许单帧拐 `87°`）收紧到 **`0.50`**（单帧最大允许拐 `60°`），拦截经过非目标字母 `C` 时产生的假切线，防止 `last_direction` 被带偏后掉头反向飞。

### 4.6 字母识别与防误降逻辑
- **算力优化（`prepare.py`）**：收紧候选框宽高比（`0.35 < w/h < 2.8`）与最小尺寸/面积过滤，并限制每帧最多送入 SVM 推理 **`max_candidates = 4`** 个最大面积候选框；在香橙派上将单帧耗时从 `780~7944 ms` 降至 **`200~350 ms`**（实测 `2.1~3.2 fps`），同时 `landing_node` 以 `nice -n 5` 启动避免抢占飞控与黑线 CPU。
- **两阶段确认与降落参数**：
  - `FOLLOW` 连续 `2` 帧检测到目标字母 → `BRAKE`（速度降至 `<= 0.18 m/s` 持续 `0.5 s`）→ `OBSERVE`（`2.5 s` 窗口内收齐 `2` 个严格新帧）→ `ALIGN`（`align_kp = 0.20`，中心误差 `<= 0.20`，速度 `<= 0.18 m/s`，稳定 `0.5 s` 且 `>= 2` 帧）→ `DESCEND`（锁定 `landing_xy` 固定水平位置，以 `0.10 m/s` 降至 `0.35 m`）→ `AUTO_LAND`。
- **已修复的 2 个老师原版 Bug**：
  1. **Bug 1（观察窗口边界）**：用严格整数纳秒 `stamp_ns > observation_start_ns` 替代浮点 `>=`，防止刹车前的旧帧被误计入观察确认。
  2. **Bug 2（目标坐标跳变盲追）**：检测到目标中心单帧跳变超过 `target_jump_limit = 0.35` 时，直接拒绝该帧、清空当前 target 并原地悬停，不再覆写 `self.target` 或刷新丢目标计时器。

### 4.7 网页地面站（Web GCS）交互设计
- **预热秒飞 + 按钮状态机防误点**：点击“3. 启动视觉识别”时自动以 `standby_mode:=true` 预热 `mission_node`；预热未完成前和任务运行期间，“启动自动任务”按钮前后端双向锁定，防止重复点击杀进程重启，并实时显示当前中文阶段与阻塞原因。
- **实时强刷落盘日志**：`process_manager.py` 捕获 `mission_node` 标准输出，每行立即 `flush + os.fsync` 写入 `~/Huang/logs/latest_mission.log`，直接拔电池也能保留完整起飞与高度曲线。
- **自检向导页**：访问 `http://<香橙派IP>:8080/preflight` 可实时查看 PX4 `EVENT 11047904 / 13835193 / 133277` 解锁状态。

---

## 5. 一键上传、部署与运行脚本

### 5.1 从开发机一键同步并重启香橙派网页控制台
修改本地 `web/` 或 `robot_vision/` 后，直接运行仓库自带的一键部署脚本：

```bash
bash web/deploy_to_orangepi.sh orangepi <香橙派IP>
# 示例：
bash web/deploy_to_orangepi.sh orangepi 192.168.43.11
```

该脚本会自动完成（利用 SSH ControlMaster 仅需输入一次密码）：
1. 同步 `web/` 全部后端脚本、静态网页到 `/home/orangepi/Huang/web/`；
2. 同步 `mission_node.py`、`prepare.py`、`mission_params.yaml` 到 `/home/orangepi/Huang/yinghuo_ws/src/robot_vision/`；
3. 执行 `sync` 落盘与 `python3 -m py_compile` 语法校验；
4. 重启香橙派 `8080` 端口网页控制台并输出启动日志。

> **注意**：香橙派上的 `robot_vision` 使用 `--symlink-install` 构建，`build/robot_vision/robot_vision/*.py` 已软链接至 `src/`，因此同步到 `src/` 后无需重新 `colcon build`。

### 5.2 香橙派断电重启后拉起网页控制台
上电连上局域网热点约 30~40 秒后执行：

```bash
ssh orangepi@<香橙派IP> "setsid nohup ~/Huang/web/start_web.sh 8080 B > ~/Huang/web/web_gcs.log 2>&1 < /dev/null &"
```

随后浏览器打开 `http://<香橙派IP>:8080`，按界面按钮顺序操作：
1. 点击 **1. 连接飞控** → **2. 启动摄像头** → **3. 启动视觉识别**；
2. 等待启动按钮上方变绿、按钮亮起变为 **“已就绪 · 点击立即起飞”**；
3. 确认目标字母、起飞模式（默认方案 A）与遥控器手动接管就绪后点击起飞。

### 5.3 本地离线回归测试（无真机可随时跑）
每次修改 `robot_vision/` 代码后，先在本地运行回归测试：

```bash
python3 -m unittest discover -s robot_vision/tests -v
```

---

## 6. 当前状态与队友 / Agent 接手清单

### 6.1 已验证跑通的部分
- 网页控制台、MAVROS 稳定连接、黑线识别、SVM 字母识别提速、预热秒飞与按钮锁定均已在真机验证通过。
- 在传感器正常的情况下，已实飞跑通 **方案 A 笔直起飞 → 沿黑线巡线 → 飞抵目标字母 B 上空悬停**。
- 离线单元测试 `15/15`（3 个依赖外部回放图目录的用例自动跳过）及双起飞模式 + 2 秒贴地延迟起飞仿真全部通过。

### 6.2 待队友首次同步实飞验证的最新改动（重点）
仓库中最新一次本地改动**尚未同步到香橙派**，队友接手后的第一步建议直接跑一次 `web/deploy_to_orangepi.sh` 同步并验证：
1. **起飞牵引绳限幅（`+0.30 m`）+ 关闭 `takeoff_velocity_feedforward`**：验证是否彻底消除“前 2 秒贴地不动 → 离地瞬间猛窜过冲”现象。
2. **`camera_yaw_deg = 134.0°`**：验证巡线是否已转为严格沿机头正前方直飞。
3. **放宽后的 B 上空降落确认参数**（`observation_min_frames: 2`、`alignment_seconds: 0.5`、`alignment_min_frames: 2`、`stop_speed: 0.18`）：验证到达 `B` 上空后是否能干脆进入 `DESCEND → AUTO_LAND`。

### 6.3 排错与安全红线（供接手 Agent 严格遵守）
1. **安全红线**：
   - 未经现场人员明确授权，严禁自动解锁、起飞或将 `mission_params.yaml` 中的 `flight_enabled` 默认改为 `true`。
   - 调试前先检查是否有其他脚本占用 `/dev/video1` 或 `/dev/ttyUSB0`；始终以遥控器手动接管作为最高安全层。
2. **排查最新飞行问题必看文件**：
   - 实时任务日志：`~/Huang/logs/latest_mission.log`（看 `HEIGHT (local_ekf)`、`ref`、`TAKEOFF`、`OBSERVE`、`LANDING_BLOCKER`）。
   - 飞控日志：`~/.ros/log/mavros_node_*.log`。
3. **PX4 常见 EVENT 编号速查（本机已解码）**：
   - `11047904`：`commander_arming_check_summary`（第 12 字节 `127`=允许 OFFBOARD，`5`=被拦截）
   - `13835193`：`check_modes_local_pos`（9 cm 起飞架测距盲区拒解锁）
   - `133277`：`commander_arm_denied_resolve_failures`（解锁被拒，常见原因：遥控器急停开关未解除导致 `system_status=8`）
   - `2481841`：`check_imu_gyro_inconsistent`（双陀螺仪偏差超标，检查飞控固定与机械震动，必要时 QGC 重做陀螺仪/水平校准）
   - `9489139`：`commander_armed_by` / `4277609`：`commander_takeoff_detected` / `9844908`：`commander_landing_detected` / `16017271`：`commander_disarmed_by`
4. **若出现高度估计乱跳（如日志中曾出现 `+1.15 m → -2.23 m`）**：
   - 优先检查底部光流/激光测距模块镜头是否脏污、排线是否松动、电池重心是否居中；软件无法弥补硬件测距跳变。
