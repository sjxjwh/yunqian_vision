# 本机开发平台（无 NUC）

> 状态：结论已确认，**尚未改动任何代码**。最后整理：2026-11-15。
> 关联：[AGENTS.md](../AGENTS.md) §2.3（算力平台与机器人分支）、[ROADMAP.md](../ROADMAP.md) §2 / §3（P1–P4）。
> 本文回答一个问题：**手上没有 NUC 时，如何保证仿真重建逻辑能被实现和验证。**

## 1. 结论

1. **NUC 不是本地开发的必要条件。** NUC 只提供「x86_64 + Intel iGPU + 四个外设」，个人电脑占前两项，缺的是外设。
2. **「NX 的代码不能本地跑」只成立于部署包层**，不成立于业务逻辑层。业务逻辑与推理后端无关，PC 上编得出、跑得动。
3. **仿真重建逻辑本身不跑在 NX 上。** 它在 PC 上跑，消费的是遥测；NX 只是遥测的生产者。
4. 因此要保证的不是「在 NX 上验证重建逻辑」，而是「**重建逻辑只跟数据打交道，数据生产者不跟推理后端打交道**」。
5. 没有 NUC 反而有利：它迫使先做回放/替身，而这四件替身是 P1/P3/P4 的必需品；有 NUC 会诱导走「插上相机就开跑」的捷径，那条路在 NX 上不存在。

## 2. 平台分层：为什么本地能跑

| 层 | 内容 | 本地 PC（x86_64） | 原因 |
|---|---|---|---|
| 编译产物 | aarch64 ELF | ❌ | 架构不同 |
| 推理后端 | TensorRT engine、CUDA 预处理 | ❌ | engine 绑定 GPU 架构（`sm_87`）+ TensorRT 版本 |
| 业务逻辑 | `detector` 后处理 / `solver` / `tracker` / `target`(EKF) / `aimer` / `shooter` / 决策 / 遥测 / Bevy 重建 | ✅ **同一份源码** | 只依赖 Eigen / OpenCV / 本仓库数学工具 |

只有第三行是「逻辑」，前两行是「可替换的后端与产物」。把平台相关代码锁在 `YOLOBase` 之后，NX 的不可本地运行就退化成「最后一个 replaceable 后端」。

## 3. 本机体检（2026-11-15 实测）

| 项 | 状态 | 说明 |
|---|---|---|
| OS | Ubuntu 22.04.5 (jammy) | |
| 架构 | ✅ `x86_64` | 与 NUC 同类，NUC 代码无需改一行即可编译 |
| CPU | ✅ i9-14900HX / 32 线程 | 强于 NUC 的 i7-1260P |
| Intel iGPU | ✅ `00:02.0` | NUC 跑 OpenVINO 就靠这个 |
| NVIDIA 独显 | ⚠️ 有卡，驱动未加载 | 与本仓库路径无关，可忽略 |
| 编译器 / CMake | ✅ g++ 11.4 / cmake 3.22.1 | 满足 `cmake_minimum_required(3.16.3)` |
| OpenVINO | ❌ 未安装 | `/opt/intel/openvino*` 不存在 |
| 开发依赖 | ❌ 七个全缺 | OpenCV / Eigen / fmt / spdlog / yaml-cpp / nlohmann_json / Ceres |
| `can0` / `/dev/gimbal` | ❌ 无 | 物理外设，需替身 |
| `build/` | ❌ 无 | 尚未编译过 |
| 模型资产 | ✅ 齐全（88M） | `assets/yolo11.xml`、`yolov5`、`yolo11_buff_int8`、`best2-sim.onnx` |

**缺的全是「可安装的软件」+「四个外设」，没有一项是架构问题。**

## 4. NUC 独有依赖 → 替身映射

| NUC 独有 | 代码位置 | 替身 | 对业务逻辑的影响 | 状态 |
|---|---|---|---|---|
| 海康 / 迈德威视相机 | `io/camera.hpp` 的 `CameraBase` | `VideoCamera`（`cv::VideoCapture` / 图像序列） | 无 | 待实现 |
| CAN 下位机 | `io/cboard.*` | `FakeCboard`（打印 / 写 JSONL） | 无 | 待实现 |
| 云台串口 | `io/gimbal/*` | `FakeGimbal` | 无 | 待实现 |
| IMU | `io/dm_imu/*` | 固定四元数 / 从仿真 tf 读 | 无 | 待实现 |
| Intel iGPU + OpenVINO GPU 插件 | `configs/*.yaml` 的 `device` | `device: CPU`（或装 OpenVINO 用 iGPU） | 仅延迟，**不影响结果** | 配置一行 |
| ROS2 | 顶层 `CMakeLists.txt` 条件编译 | 本机暂不编 | 无（P1 需要时再装） | 无需处理 |

现有两个抽象正好是这两条缝，不必新造：

- `io::CameraBase::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)`
  契约是「带时间戳的出帧器」，视频文件天然满足。
- `auto_aim::YOLOBase::detect / postprocess`，工厂在 `tasks/auto_aim/yolo.cpp` 按 `yolo_name` 选择。

## 5. 本机最小可跑闭环

目标只编 `tools + io + auto_aim + detector_video_test`，**不装 ROS2、不装 Ceres、不编 `auto_buff`**。

### 第 0 步：装依赖（需 sudo，沙箱内无法代跑）

```bash
sudo apt update && sudo apt install -y \
  libopencv-dev libeigen3-dev libfmt-dev libspdlog-dev \
  libyaml-cpp-dev nlohmann-json3-dev
```

Ceres 先跳过，它只服务 `auto_buff`。

### 第 1 步：OpenVINO（注意硬编码陷阱）

`CMakeLists.txt` 与 `tasks/auto_aim/CMakeLists.txt` 都是硬编码：

```cmake
set(OpenVINO_DIR "/opt/intel/openvino_2024.6.0/runtime/cmake/")
```

`set()` 会**覆盖**命令行 `-DOpenVINO_DIR=...`，所以 pip 装的 OpenVINO 指不过去。两条路：

- **方案 A（推荐，代码零改动）**：下载 OpenVINO 2024.6.0 x86_64 archive，解压到 `/opt/intel/openvino_2024.6.0`，路径刚好对上。
- **方案 B（无 sudo）**：`python3 -m venv` + `pip install openvino==2024.6.0`，再把两处 `set()` 改成
  `if(NOT OpenVINO_DIR) set(...) endif()`。仅构建脚本改动，不碰语义，并让 apt 版与 pip 版同时可用。

### 第 2 步：切设备

`configs/standard3.yaml` 的 `device: GPU` → `CPU`（走方案 B 或未加载 Intel GPU 驱动时）。

### 第 3 步：编译与验收

```bash
cmake -B build
make -C build detector_video_test auto_aim_test -j$(nproc)
```

验收：拿 `assets/` 里现成模型对一段视频跑出检测结果。跑通后即拥有**第一个不依赖任何硬件的可信闭环**。

## 6. 平台缝的硬约束与等价性验证

四条硬约束（要靠可执行检查固定，不靠口头约定）：

1. **依赖方向**：仿真 / 重建 / 遥测代码只许 include `yolo.hpp` 与 `armor.hpp`，不许 include `yolo11.hpp`、`trt_engine.hpp`、`openvino/*`。
2. **开关位置**：`#ifdef SP_WITH_TENSORRT` / `SP_WITH_CUDA_PREPROCESS` 只允许出现在后端实现与 CMake 中。一旦出现在 `solver.cpp` / `target.cpp` / `aimer.cpp` / `tracker.cpp` / `detector.cpp` 的后处理里，「PC 验证过的行为」就不再等于「板上行为」。
3. **输入契约**：业务代码只认 `(bgr_img, camera_info, gimbal_quaternion, timestamp, bullet_speed)`，不认来源。PC 用回放喂，板端用相机 / ROS 喂，代码路径相同。
4. **输出契约**：遥测 schema 先行定义（见 [ROADMAP.md](../ROADMAP.md) §4），重建端只吃 schema，schema 不含任何后端字段。

唯一真正的风险点：**ONNX → OpenVINO IR 与 ONNX → TensorRT engine 是两条编译链，预处理与后处理语义必须共享同一份 C++。**

- `YOLOBase::postprocess(double scale, ...)` 的 `scale` 是分水岭。若 `cuda_preprocess` 自己算 letterbox 的 `scale` / padding，而插值与 OV 路径不一致，反变换出的检测框会系统性偏移，且**在 PC 上永远看不到**。
- CUDA 预处理只能是**位精确的加速**，不能有自己的语义：padding 值、插值方式、BGR 顺序、归一化参数必须来自同一份配置或常量。
- 验收方式：固定一批图，OV(x86) 与 TRT(`sm_87`) 的输出框在 1px / 0.01 置信度内一致才算过。这是**唯一必须上板才能验证**的一步，但它验证的是后端等价性，不是重建逻辑。

## 7. 图像来源与模型注意事项

- `data/` 目前为空（只有 `roleplay_data`）。P1 的图像来源三个，都不需要 NUC：bevy 仿真出帧、手机 / 相机实拍、静态图。
- `assets/best2-sim.onnx` 名字像**仿真专用模型**，来源待确认。若它只在仿真图上训过，则仿真闭环里用它验证的是「逻辑」；换成实机模型验证的是「识别」。P5 之前不要混用。

## 8. 没有 NUC 也保证不了、但也不需要保证的三件事

1. 相机驱动（aarch64 的 MVS）—— 与重建逻辑无关。
2. 真实延迟 / 帧率 / 丢帧 —— P5 量化，靠板上实测。
3. TensorRT FP16/INT8 量化误差 —— 靠 §6 的等价性脚本兜住。

## 9. 待办（按顺序）

| # | 事项 | 验收标准 | 状态 |
|---|---|---|---|
| 1 | 装依赖 + 编通 `auto_aim` / `io` / `tools` | `detector_video_test` 能对视频出检测结果 | 待办 |
| 2 | 写替身 `VideoCamera` + `FakeCboard` | `standard` 在无相机 / 无 CAN 下完整跑起来 | 待办 |
| 3 | 落遥测 schema（C++ 结构体 + JSON 示例） | PC 侧能按 schema 解析并重建 | 待办 |

顺序理由：1 立刻暴露依赖问题；2 与 3 的价值要靠 1 的编译结果验证。

## 10. 未决

1. 方案 A / B 二选一（影响是否改动两处 `CMakeLists.txt`）。
2. OpenVINO 版本是否锁定 2024.6.0（NUC 与板上一致）还是允许更新版本。
3. NUC 路径是否长期保留为第二后端（当前无 NUC 硬件，但可能有使用 NUC 的机器人）。
4. `best2-sim.onnx` 的训练数据来源与适用范围。

## 11. 仿真简单测试场景与坐标系约定（2026-12-10）

用于脱离比赛地图、无人值守地自动测自瞄（命中率、跟随曲线、弹道闭环）。仿真器源码在 `.sim/daedalus/`，**2026-12-10 起随仓库入库**（见 §11.5）；下列改动均已在仓库里，不需要重做。均由环境变量开启，不设置时行为与原来完全一致（发射计数发布顺序的修复除外，它是无条件的）。

### 11.1 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `DAEDALUS_SCENE=simple` | 只加载地面，生成我方步兵（原点）与 1 台蓝方步兵；不加载前哨站、科技核心、能量机关、标定板、英雄 | 比赛地图 |
| `DAEDALUS_ENEMY_DIST` | 敌方车沿我方车正前方的距离（m） | `3.0` |
| `DAEDALUS_ENEMY_LATERAL` | 敌方车横向偏移（m） | `0.0` |
| `DAEDALUS_AUTO_SPIN=1` | 启动即让敌方小陀螺（等同按 `U`） | 关 |
| `DAEDALUS_AUTO_AIM=1` | 启动即开自瞄跟随（等同按 `F5`） | 关 |
| `DAEDALUS_GIMBAL_PITCH` | 我方云台初始 pitch（度，仿真器侧符号，见 11.2） | 不设置（0） |
| `DAEDALUS_FLAT_GROUND` | 简单场景是否用 400×400 m 平板（顶面 y=0）代替比赛地面。`0` 恢复比赛地面（有坡、台阶，敌车在 5 m 左右会滑动，不能做距离扫描） | 平板 |
| `DAEDALUS_ENEMY_PLATFORM_H` | 敌方车下方的静态平台高度（m，顶面 y=该值，橙色），敌车放在平台上；用于验证误差是否与敌车高度有关。0.8 m 会挡住部分装甲板，建议 ≤0.6 | `0`（无平台） |
| `DAEDALUS_ENEMY_PLATFORM_SIZE` | 平台边长（m） | `1.4` |
| `DAEDALUS_BULLET_DUMP=路径` | 逐帧导出弹丸世界坐标（ROS 系）与物理时钟：`frame_seq,实体,x,y,z,timestamp_ns,fixed_elapsed`；daedalus 日志同时写 `[BulletSpawn] id fixed_elapsed wall_ns`。与 `AIM_CORR_DUMP` 的 `frame_seq` 对齐可做弹丸真值对比 | 关 |
| `DAEDALUS_ENEMY_STRAFE_AMP` / `_HZ` | 无人值守测试时让敌方车按正弦横向往复平移（`amp` 范围 `0~1`，`hz` 默认 `0.4`），可与 `DAEDALUS_AUTO_SPIN=1` 叠加 | `0.0`（关） |
| `DAEDALUS_SPREAD_DEG` / `DAEDALUS_SPEED_JITTER` / `DAEDALUS_SPREAD_SEED` | 弹丸单轴高斯散布（度）、初速高斯抖动（m/s）与可选固定种子（用于 Real2Sim 发射压测） | `0.0`（关） |

视觉侧（`sim_standard`）的诊断与推流开关：
- `PLATFORM_DBG=高度,边长,距离`：第 300 帧把平台顶面角点经 `solver.world2pixel` 投影，存 `/tmp/opencode/plat_dbg.png`，用来单独检验相机外参/内参（与弹丸无关）。
- `MUZZLE_DBG=1`：每 200 帧打印出膛点候选（`R_muzzle2world * m` 与 `R_gimbal2world * m`）。
- `MUZZLE_ORIGIN_ROT=muzzle`：AimCorrector 虚拟弹丸出膛点还原为旧算法；默认用含 25° `pose_correction` 的云台旋转（与 daedalus 实测出膛点吻合到 0.1 mm，见 `ballistic_closed_loop_status.md` §0.6）。
- `AIM_CORR_DUMP` 现有列：`id,t_flight,range,ey_deg,ep_deg,frame_seq,det_u,det_v,sim_u,sim_v,Px,Py,Pz`（`Px..Pz` 为 ROS 绝对坐标，可与 `DAEDALUS_BULLET_DUMP` 按 `frame_seq` 对齐）。

> 仿真器源码已入库（`.sim/daedalus/`，含平台、弹丸转储、发射计数发布顺序修复），模型资源 `.sim/run/assets/` 与构建产物 `.rust/` 不入库，见 §11.5。

| 变量 | 作用 | 默认 |
|---|---|---|
| `EKF_DUMP=路径` | 把前 500 帧的 tracker 输入（装甲四点、云台四元数、自身速度）和输出状态缓存在内存，第 500 帧一次性写盘，供离线回放（KI-005）。逐帧写盘会改变时序，不要改成逐帧 flush | 关 |
| `AIM_CORR_DUMP=路径` | 弹道闭环逐样本 CSV（`id,t_flight,range,ey_deg,ep_deg`），默认关闭 | 关 |
| `AIM_CORR_CROPS=目录` | 存前 60 张配对弹丸的 24 px 放大裁剪图（洋红 `+` 检测、黄 `×` 虚拟投影），仅 `range>2 m` 的样本，默认关闭 | 关 |
| `WEB_VIEWER_JPEG_THREADS` | 网页相机画面 JPEG 编码线程数（1~8）。1440×1080 单帧约 18 ms，单线程只有约 34 FPS；4 线程约 87~96 FPS。实机算力紧张时可降到 2 | `4` |
| `WEB_VIEWER_JPEG_WIDTH` | 推流前把图缩到该宽度（0 不缩）。叠加层坐标仍按原图，前端用状态里的 `img_w/img_h` 还原。只影响网页，不影响视觉主循环输入 | `720` |
| `SIM_GIMBAL_FRIC_FF_SCALE` / `SIM_GIMBAL_INERTIA_SCALE` / `SIM_GIMBAL_BIAS_NM` | 覆盖 `SimGimbalModel` 的摩擦前馈缩放、真实惯量缩放与常值扰动力矩（Nm），用于模拟云台前馈/动力学失配 | `1.0` / `1.0` / `0.0` |

推荐的无人值守启动命令：

```bash
DAEDALUS_SCENE=simple DAEDALUS_AUTO_SPIN=1 DAEDALUS_AUTO_AIM=1 DAEDALUS_GIMBAL_PITCH=-25 \
  ./scripts/run_sim.sh --wayland --corrector --profile
```

验证结果：启动约 30 s 后日志为 `检出装甲 2、跟踪目标 1、control=true、dist=3.1m、bearing≈-0.8°、muzzle_pitch≈2°`，即敌方正对前方 3.1 m，自瞄已接管。

### 11.2 坐标系与 pitch 符号约定（易错）

- 仿真器世界系：`Y` 向上，重力 `-Y`；我方车朝 `-Z`，初始位置 `(0, 1, 0)`，所以敌方放在 `(lateral, 1, -dist)` 才在正前方。
- 仿真器侧云台 pitch（`InfantryGimbal.pitch` 与云台节点 `Transform` 绕 X 轴旋转，限幅 ±0.785 rad）与视觉侧 `muzzle_pitch` **符号相反**，并且炮口模型自带 **25° 固定仰角**。实测：

  | 仿真器初始 pitch | 日志 `muzzle_pitch` |
  |---|---|
  | `0°`（默认） | `-25°`（视觉约定负为向上，即炮口朝天） |
  | `+25°` | `-50°` |
  | `-25°` | `≈ 0°`（水平，正对 3 m 处的敌方车） |

  换算：`muzzle_pitch(视觉, deg) = -25 - 仿真器 pitch(deg)`。要让炮口水平，设 `DAEDALUS_GIMBAL_PITCH=-25`。这个 25° 与视觉侧 `solver` 的 `+25°` `pose_correction` 对应。
- `InfantryGimbal.pitch` 只是数据，真正的姿态是云台节点的 `Transform.rotation`；自瞄 PID 启用后会每帧从 `Transform` 反推 pitch 覆盖数据，所以初始 pitch 必须同时写 `Transform`（`setup.rs` 已如此处理），只写 `InfantryGimbal.pitch` 无效。
- 默认场景下炮口朝天，因此只给敌方车而不改初始 pitch 时，`检出装甲` 会一直是 0。

### 11.3 仿真器相对上游的改动清单（`.sim/daedalus/`）

- `src/scene.rs`：`simple_scene_enabled()`、`load_simple_map()`、`LoadedMap::spawn_simple_robots()`，并在 `initialize_scene` 里按 `DAEDALUS_SCENE` 分支；敌方车带 `SlapperInfantry` + `ActiveSlapper`，使 `U` 作用于它。
- `src/systems/controller.rs`：新增启动系统 `apply_env_defaults`（读 `DAEDALUS_AUTO_SPIN` / `DAEDALUS_AUTO_AIM`）；`src/main.rs` 的 `Startup` 里注册。
- `src/setup.rs`：`setup_vehicle` 读 `DAEDALUS_GIMBAL_PITCH`，写入 `InfantryGimbal` 与云台节点 `Transform`。
- `src/scene.rs`（2026-12-10 追加）：`load_simple_map` 默认改用 400×400 m 浅灰平板（顶面 y=0，静态碰撞体），代替比赛地面模型。原因：比赛地面有坡和台阶，敌车在 5 m 左右会滑动、各距离高度不一致，不能做静止靶距离扫描。`DAEDALUS_FLAT_GROUND=0` 恢复原地面。平板的颜色可能影响地板误检（未验证）。
- `src/scene.rs`（2026-12-10 晚追加）：`load_simple_map` 之后的 `spawn_simple_robots` 读 `DAEDALUS_ENEMY_PLATFORM_H` / `DAEDALUS_ENEMY_PLATFORM_SIZE`，在敌车下生成静态平台（`Cuboid`、`RigidBody::Static`、环境碰撞层、橙色材质，中心 `y = H/2`），敌车 `y` 改为 `1.0 + H`。`H<=0` 时行为不变。
- `src/talos/plugin.rs`（**修复，不是诊断**）：`publish_talos_runtime_state_system` 增加 `.after(process_subscription)`。原先该系统只排在 `advance_talos_frame_stamp` 之后，发射在 `process_subscription` 里，可能先发布后发射，`launch_count` 晚一帧出现，视觉的 `t_feedback` 晚约 8.7 ms（见 `ballistic_closed_loop_status.md` §0.6）。这一条是无条件修复；若回退它，视觉的 `t_feedback` 会晚约 8.7 ms，小陀螺 `ey` 与云台角速度强相关（见 `ballistic_closed_loop_status.md` §0.6）。
- `src/talos/ground_truth.rs`：新增 `dump_bullets_system`（`Last`，`.after(advance_talos_frame_stamp)`，由 `DAEDALUS_BULLET_DUMP=路径` 开启，逐帧写 `frame_seq,实体,x,y,z,timestamp_ns,fixed_elapsed`），在 `talos/plugin.rs` 注册。
- `src/systems/projectile.rs`：`projectile_launch` 增加 `Res<Time<Fixed>>`，设了 `DAEDALUS_BULLET_DUMP` 时在 `commands.spawn(...).id()` 之后写 `[BulletSpawn] id fixed_elapsed wall_ns` 日志。
- 编译：`./scripts/build_daedalus.sh`（约 15 s）。

### 11.4 已知的配置不一致（待你确认）

`.sim/run/config.toml` 当前 `[projectile.aerodynamics] enabled = false`（仿真弹丸无空气阻力），但 `configs/sim.yaml` 的 `air_k` 已按有阻力改为 `0.0098`。两者需一致：要么 `enabled = true`，要么 `air_k: 0.0`。2026-12-10 平地静止靶 2~6 m 对照显示两种配置的 `ep` 最多差 `0.07°`（详见 `ballistic_closed_loop_status.md` §0.3），不是主要误差来源，但实机弹丸有阻力，`air_k` 应保留。

### 11.5 仿真器入库范围与新机器搭建（2026-12-10）

**已入库**：`.sim/daedalus/`（Bevy + Rust 源码、`crates/`、`third_party/`、`Cargo.lock`、`LICENSE`，约 4 MB）与 `.sim/run/config.toml`（仿真器运行配置，含 `present_mode`、`fixed_hz`、弹丸参数）。`.gitignore` 对 `.sim/` 用放行规则，只放行这两处。

**未入库（需自行准备）**：
- `.sim/run/assets/*.glb`（约 92 MB，车/地面/前哨站/能量机关等模型）：没有上游地址，来源不明，版权归属未确认，没有进 git。**新机器需要从现有机器拷贝** `.sim/run/assets/`，并保持 `.sim/daedalus/assets -> ../run/assets` 这个符号链接（已入库）。
- `.rust/`（约 25 GB：rustup、cargo 缓存、`target/`）和 `.sys/`（本地 sysroot）：由 `scripts/build_daedalus.sh` 与 `scripts/_env.sh` 使用，见各脚本头部说明；新机器上用系统 Rust 工具链也可编译，需自行处理依赖。
- `.sim/` 下的 `*.log`、`dump*`、`frame.*`、`gimbal_sysid.csv`、`tmp/`、`mnt/`：运行产物与临时文件。

**许可证**：`.sim/daedalus` 带 AGPL-3.0（`.sim/daedalus/LICENSE`），源码内未发现版权声明，README 只提到与 [Blackjack200/talos](https://github.com/Blackjack200/talos) 通信，**上游仓库地址未知**。仓库对外公开时需保留该 `LICENSE`；之后若要合入上游更新，需先找到上游出处。

**模型资源是否进 git LFS** 未定：单文件最大 29 MB，合计 92 MB；如要入库建议用 Git LFS，并先确认版权。
