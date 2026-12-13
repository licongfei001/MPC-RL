# 自适应权重 MPC 的 MuJoCo sim2sim 部署

入口为 `scripts/mujoco.sh` / `scripts/deploy_mujoco.py`。完整链路为：

`MuJoCo 状态 → 训练观测与历史 → MLP → 15 或 72 个权重 scale → 质心动力学 MPC → 全身力矩 → DC 电机 → MuJoCo`。

策略和 MPC 每 20 ms 更新，MuJoCo 每 2 ms 推进一次。部署使用原生 MuJoCo CPU 物理，不使用 MJX 做环境仿真；MPC 仍使用项目现有的 JAX `jit(vmap)` 接口。支持策略/MPC 运行于 CPU 或 `cuda:0`。

## 运行质心动力学训练得到的 checkpoint

以下命令都在仓库根目录运行，路径指向质心动力学 checkpoint。部署会从同目录的 `contract.json` 恢复 `weight_size`、`weight_param` 和 `scale_max`，支持 `linear`、`piecewise-log`、`blp` 和 `solp`。SOLP 的 actor 输出维数为 14 或 71。部署时请保持 `config_go2_cen.py` 的 `foot_tracking_frame` 与训练一致。旧 48/12 维及更早的 checkpoint 需要重新训练。

默认运行 checkpoint 的策略，用策略输出的 scale 调整 `contract.json` 保存的训练基准权重。`--nominal` 固定使用 `mpx/config/config_go2_cen.py` 的 `W_NOMINAL`，`--initial-weight` 固定使用 `contract.json` 保存的训练基准权重（含训练时通过 YAML 指定的权重）。两个选项互斥，均跳过策略推理并将全部 scale 固定为 1。

```bash
conda activate mpx_env
cd /home/cfli/mpx

# 带窗口，按照真实时间节拍运行 30 秒；默认 command 为机身系 vx=0.2 m/s
bash projects/mpc_rl/scripts/mujoco.sh \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --duration 30 --realtime

# 无窗口 CPU 测试；首次编译在正式 episode 之前完成
bash projects/mpc_rl/scripts/mujoco.sh --headless \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --duration 10 --episodes 3 --command 0.2 0 0 \
  --output artifacts/mpc_rl/mujoco/my_policy.json

# 固定使用配置文件的 W_NOMINAL
bash projects/mpc_rl/scripts/mujoco.sh --headless \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt --nominal \
  --duration 10 --episodes 3 --command 0.2 0 0 \
  --output artifacts/mpc_rl/mujoco/my_nominal.json

# 固定使用训练初始的基准权重
bash projects/mpc_rl/scripts/mujoco.sh --headless \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt --initial-weight \
  --duration 10 --episodes 3 --command 0.2 0 0 \
  --output artifacts/mpc_rl/mujoco/my_initial_weight.json

# 三帧历史；长度和高度图尺寸从 checkpoint 目录自动读取
bash projects/mpc_rl/scripts/mujoco.sh --headless \
  --checkpoint logs/go2_centroidal_weights/history3/model_final.pt \
  --duration 10 --output artifacts/mpc_rl/mujoco/history3.json
```

窗口按键：W/S 调整 vx，A/D 调整 vy，Q/E 调整 yaw rate，空格将命令归零，R 结束当前 episode 并进入下一个。要反复重置可以设置 `--episodes 100`。达到 `--duration`、跌倒、按 R 或关闭窗口都会明确记录结束原因；不会丢弃跌倒数据。默认一个 episode，到期后窗口关闭。

### 平地阶梯速度测试

速度测试使用自动生成的平地（`--terrain flat` 或 `plane`）。每个 episode 从零速开始，按仿真时间每 2 秒切换一次机身前向速度 `vx`，最后再保持零速 2 秒。`vy` 和偏航角速度始终为零。每次运行可选一项，`--duration` 默认使用表中的总时长，显式指定时也须使用该值。测试期间速度由脚本控制，窗口中的 R 键仍可结束当前 episode。

| 选项 | `vx` 序列（m/s） | 信号时长 | 总时长 |
| --- | --- | ---: | ---: |
| `--step-vel-test-1` | 0.0, 0.2, 0.4, 0.6, 0.4, 0.2, 0.0 | 14 秒 | 16 秒 |
| `--step-vel-test-2` | 0.0, 0.2, 0.4, 0.6, 0.8, 0.6, 0.4, 0.2, 0.0 | 18 秒 | 20 秒 |
| `--step-vel-test-3` | 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0 | 22 秒 | 24 秒 |

```bash
bash projects/mpc_rl/scripts/mujoco.sh --headless \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --step-vel-test-3 --duration 24 \
  --output artifacts/mpc_rl/mujoco/step_vel_test_3.json
```

### 推扰测试

`--push-test-1` 全程给定速度 `0 0 0`，`--push-test-2` 给定 `0.2 0 0`。每个 episode 共 12 秒，在仿真时间 2、4、6、8、10 秒各推一次。`--duration` 可省略，显式传入时须为 12。每次运行可选一项推扰或阶梯速度测试。

`--push-force` 取值为 0 到 1，默认 1。每次 push 给基座世界坐标系的 X、Y 速度分别叠加一个均匀采样的增量，每轴扰动上限为 `DEFAULT_PUSH_VELOCITY_LIMIT`（默认 0.5 m/s）乘以该比例。`--push-force 1` 对应训练课程达到上限时的扰动范围。`--push-force 0` 可运行同样的流程作为无扰动对照。`--seed` 固定随机序列，JSONL 在每个 push 时刻记录 `push_delta_v_xy`。

```bash
bash projects/mpc_rl/scripts/mujoco.sh --headless \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --push-test-2 --push-force 0.5 \
  --output artifacts/mpc_rl/mujoco/push_test_2.json
```

### 无窗口录制视频

```bash
bash projects/mpc_rl/scripts/mujoco.sh --headless --record-video \
  --checkpoint logs/go2_centroidal_weights/run1/model_2000.pt \
  --duration 10 --output logs/go2_centroidal_weights/run1/sim2sim/report.json
```

视频保存在 checkpoint 目录下自动创建的 `video/` 子目录中。上例生成 `logs/go2_centroidal_weights/run1/video/model_2000.mp4`，报告和控制日志写入 `--output` 指定的目录。镜头跟随机器人，按仿真时间录制所有正式 episode，预热不写入视频。

录制需要支持 H.264 编码的 `ffmpeg`，也可以在部署环境中运行 `python -m pip install imageio-ffmpeg`。Linux 无窗口录制默认使用 EGL。服务器配置了 OSMesa 时，可在命令前加 `MUJOCO_GL=osmesa` 使用软件渲染。

### 实时查看 policy 的 scale 和实际权重

打开 MuJoCo viewer 时，默认同时打开独立的曲线窗口，无需额外参数：

```bash
bash projects/mpc_rl/scripts/mujoco.sh \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --duration 30 --realtime

# 只看曲线，不渲染机器人；显示最近 5 秒的变化
bash projects/mpc_rl/scripts/mujoco.sh --headless --plot-scales \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --duration 30 --realtime --plot-window 5
```

72 个可训练通道分为 24 个面板，分别显示位置、姿态、线动量、角动量及各腿的足端力、关节位置、关节速度、足端位置跟踪和防滑权重。窗口可垂直滚动；每个面板显示三条曲线和最新数值（空间量为 x/y/z，关节量为 hip/thigh/calf），可以用复选框单独隐藏通道。

- **Scale / Actual weight**：切换策略的 scale 与实际 `W_nominal × scale`。虚线表示 nominal 基线（scale=1 或未缩放权重）。
- **Auto Y**：按可见曲线自动调整纵轴；取消后使用 checkpoint 的 scale 范围或对应实际权重范围。
- **Pause display**：冻结当前视图，控制和数据记录继续运行；恢复后显示最近的变化。
- 横轴使用 episode 内的**仿真时间**，默认滚动显示最近 10 秒；进入新 episode 后清空旧曲线。基准权重为 0 的通道标灰并显示 `×0`，即使 scale 改变，实际权重也仍为 0。

绘图运行在独立进程，以 `--plot-hz 10` 的默认频率刷新；控制端使用非阻塞队列发送数据。显示落后时允许丢弃显示样本，完整控制记录仍在 JSONL；丢弃数写入报告的 `scale_plot_dropped_samples`。这不会改动策略/MPC 的 50 Hz 更新频率，但显示进程仍会占用主机资源。

仿真结束后，机器人窗口关闭，曲线窗口默认保留最终曲线供检查，关闭曲线窗口后命令退出。`--plot-close-on-finish` 可让它随测试结束自动关闭；`--no-plot-scales` 可关闭默认绘图。手动关闭曲线窗口不会停止正在运行的部署。无窗口部署默认不开图。

GUI 使用 Python 标准库 Tkinter，本机已可直接使用，无需安装 Matplotlib。预览截图位于 `artifacts/mpc_rl/scale_gui/scales.png` 和 `weights.png`；已实测机器人与曲线双窗口运行 3 秒，150 个控制步、显示样本丢弃数为 0，并检查了 scale/weight 切换。

`--realtime` 只在计算提前完成时等待，不跳过物理步或 MPC 更新；没有设置此选项时尽快运行。CUDA 路径使用 `--device cuda:0`。单环境通常可以先使用默认 CPU，避免 CPU/GPU 数据搬运开销。

## 新 checkpoint 与部署文件

训练或 Isaac 回放初始化完成后会自动保存 `deployment.json`。一个可搬移的 checkpoint 目录包含：

- `model_final.pt` 或其他模型 checkpoint。
- `agent.yaml`：ActorCritic MLP 结构和 normalization 开关。
- `contract.json` 记录权重参数、actor 输出维数、基准权重及 MPC 和模型签名。
- `deployment.json` 记录实际关节顺序、默认关节状态、观测和历史、电机、更新频率以及 `weight_config`。部署也能读取没有 `weight_config` 的旧导出文件，并检查其中的上次动作观测是否与训练契约一致。

旧 checkpoint 缺少 `deployment.json` 时，先在已安装的 Isaac 环境中做一次导出：

```bash
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/export_deployment.py \
  --headless --num-envs 1 --checkpoint /path/to/run/model_final.pt
```

此命令只初始化环境并导出元数据，不重新训练，也不改写网络。随后的 MuJoCo 部署不启动、不导入 Isaac Lab / Isaac Sim；直接读取 PPO checkpoint，并在存在 empirical normalization 时加载其统计量。无需先运行 Isaac 回放或准备 TorchScript。

本机启动器在 Conda 环境中没有独立 torch 时复用 Isaac 目录中的 PyTorch wheel，**不会加载 Kit**。另一台机器可以单独安装 Python 3.10、MPX 所需 JAX/MuJoCo、PyTorch、RSL-RL v2.2.4、PyYAML，再直接用 Python 运行 `deploy_mujoco.py`；无需安装 Isaac Sim。将仓库根目录和 `projects/mpc_rl` 放入 `PYTHONPATH`。CPU 模式在导入 JAX 前设置 `JAX_PLATFORMS=cpu`。

## 地形和初始状态

`--terrain` 支持以下五种场景，运行时自动创建完整 Go2 MJCF 和碰撞地形。

| 选项 | 场景 |
| --- | --- |
| `flat`（默认） | 无限平地；兼容旧名称 `plane` |
| `rough` | 机器人出生点前方的 10×10 m 随机粗糙高度场，使用 `--seed` 固定生成结果 |
| `stair` | 沿世界 +X 方向的 8 级上楼梯、1.2 m 顶部平台、8 级下楼梯；宽 3 m |
| `slop` | 沿世界 +X 方向的 3 m 上坡、1.2 m 顶部平台、3 m 下坡，兼容名称 `slope` |
| `full` | 从出生点前方 1 m 开始，依次经过上坡、`random_rough`、`boxes` 和下坡 |

独立楼梯和斜坡从世界坐标 x=1 m 开始，默认出生点在平地。楼梯每级默认高 0.06 m、深 0.3 m，可用 `--stair-height`、`--stair-depth` 调整。独立斜坡默认 10°，用 `--slope-angle` 调整（大于 0°、小于 45°）。坡底与平地连续衔接。所有场景都保留无限地面，地形外的高度扫描仍能命中地面。`--scene` 优先于自动生成的地形。

`full` 沿机器人初始朝向铺设，水平位置随 `--origin` 移动。上、下坡高差固定为 0.5 m，共用 `--slope-angle`。默认角度约 5.71°，对应训练坡比 0.1，每段坡的水平长度为 5 m。默认路线从出生点前方 1 m 延伸至 16 m。

| 调节项 | 默认值 |
| --- | --- |
| 全程宽度 `--terrain-width` | 3 m |
| 粗糙段长度 `--rough-length` | 3 m |
| 粗糙段最大抬升 `--rough-height` | 0.015 m |
| 粗糙高度采样间距 `--rough-grid-size` | 约 0.1 m |
| 粗糙高度采样步长 `--rough-noise-step` | 0.005 m |
| 方块段长度 `--boxes-length` | 2 m |
| 方块网格边长 `--box-size` | 1 m，末端方块裁齐地形边界 |
| 方块高度偏差上限 `--box-height` | 0.015 m，各格顶面相对 0.5 m 基准面随机升降 |
| 方块间倒角 `--boxes-angle` | 默认使用垂直台阶，指定角度后启用倒角 |

`--boxes-angle` 是倒角斜面与较矮方块水平顶面的夹角，单位为度，取值大于 0°、小于 90°。有高差的相邻方块沿纵向和横向连续衔接，倒角的水平长度等于高差除以角度的正切。角度越小，倒角越长，较矮方块的平顶面积也可能随之缩小。

`--seed` 固定两段随机地形的采样。报告会记录综合地形参数。`--roughness` 控制独立 `rough` 的凸起密度，`full` 用 `--rough-grid-size` 调整采样密度。

```bash
# 平地
bash projects/mpc_rl/scripts/mujoco.sh \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --terrain flat --duration 30 --realtime

# 楼梯：以默认 +X 速度命令从出生平地接近楼梯
bash projects/mpc_rl/scripts/mujoco.sh \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --terrain stair --stair-height 0.06 --stair-depth 0.3 --duration 30 --realtime

# 斜坡
bash projects/mpc_rl/scripts/mujoco.sh \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --terrain slop --slope-angle 10 --duration 30 --realtime

# 综合地形
bash projects/mpc_rl/scripts/mujoco.sh \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --terrain full --terrain-width 3 --slope-angle 10 \
  --rough-length 3 --boxes-length 2 --boxes-angle 30 --duration 100 --realtime

# 出生点前方的可重复随机高度场；开启与训练同分布的观测噪声
bash projects/mpc_rl/scripts/mujoco.sh --headless \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --terrain rough --rough-height 0.06 --roughness 2 --seed 42 --observation-noise \
  --duration 10 --output artifacts/mpc_rl/mujoco/rough.json

# 使用已有的完整 Go2 MJCF 场景
bash projects/mpc_rl/scripts/mujoco.sh \
  --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --scene /path/to/go2_scene.xml --yaw 0.8 --realtime
```

默认是平地、无观测噪声、无质量随机化、固定速度命令，以便分辨仿真器切换的影响。`rough` 是用于测试的独立 MuJoCo 高度场，不等同于训练中的完整 Isaac 地形课程。整个粗糙区域位于出生点前方 1–11 m，中心在前方 6 m，宽 10 m；默认中心为世界坐标 `(6, 0, 0)`。设置 `--origin` 的水平位置或 `--yaw` 时，粗糙区域随出生位置平移并随初始朝向旋转，地面高度仍为世界 z=0。出生点及后方保持平地，高度场四周在 0.5 m 内逐渐过渡至平地。`--observation-noise` 复现导出配置中的噪声分布，两个引擎不保证同一随机样本序列。

`--start-height` 默认使用训练初始高度 0.4 m，关节角使用训练的默认姿态。`--origin x y z` 同时定义出生位置基准和策略局部位置原点。自定义场景需保留 `base` 自由基座、12 个同名关节、四个 FL/FR/RL/RR 足端 geom 和每个关节对应的单位传动比力矩 actuator。静态碰撞地形会自动分入高度扫描的 geom group 0，机器人不会被自己的高度射线命中。

`rough` 的起伏表面高于平地：`--rough-height` 表示相对世界 z=0 地面的最大高度，默认最高 0.06 m。内部最低点至少为设定高度的 25%（默认至少 0.015 m），四周过渡带逐渐降到地面；整个可行走表面均不低于地面。

`--roughness` 控制凸起密集程度，默认 `1`，范围 `0.25–4`。例如 `0.5` 生成较稀疏、较宽的凸起，`2` 更密集，`4` 最密集。该参数通过缩小起伏的水平尺度增加凸起数量，高密度时同步提高高度场分辨率；最高高度仍由 `--rough-height` 单独控制。使用相同 `--seed` 和地形参数可以复现同一场景，报告中保存 `roughness`。

## 对齐的实现约定

- 策略关节顺序使用训练时实际 USD 顺序：四个 hip、四个 thigh、四个 calf。MPC 仍使用 FL/FR/RL/RR、每腿 hip/thigh/calf 顺序，两者通过关节名转换。
- policy 的线速度使用机身坐标下的根链接 COM 速度；MPC 使用世界坐标下的链接原点线速度。MuJoCo 自由关节角速度保持机身系，四元数保持 wxyz。
- 高度图以 yaw 对齐，用与 Lab 相同的 float32 `arange`、meshgrid 和展开顺序，射线只击中地形。高度值为 `base_z - hit_z - 0.5`，之后按导出参数加噪声、截断和缩放。使用 [MuJoCo 官方 `mj_ray` 接口](https://mujoco.readthedocs.io/en/3.2.7/APIreference/APIfunctions.html#mj-ray)。
- 历史按每个 term 从旧到新展开，再拼接各 term；保留上次原始策略动作。重置后历史使用新 episode 的首帧填充，MPC warm-start、步态计时和 liftoff 也同时重置。
- Isaac Lab 按关节名从 MPC 的 Go2 MJCF 读取 `armature`。训练把 PhysX 实际生效的值连同 DC 电机的 23.5 N·m 力矩上限、30 rad/s 速度参数和摩擦参数写入 `deployment.json`，MuJoCo 按关节名加载。旧导出中的全零 `armature` 在部署运行时使用同一 MJCF 的值，实际使用的参数和来源会写入报告。
- 训练和部署每个物理子步都计算 `tau_ff + 3*(dq_ref - dq)`，再施加 DC 电机的速度相关限幅。`dq_ref` 来自 MPC 的 `U[0]`。
- MuJoCo 机器人几何与惯量来自现有 MPX MJCF，源任务使用官方 Go2 USD；两者并非完全相同的物理模型。MuJoCo 使用其自身接触求解器和摩擦模型，这正是本次 sim2sim 要检验的差异。

## 输出与已完成验证

`--output report.json` 同时生成 `report.jsonl`。报告包含每个 episode 的结束原因、跟踪误差、基座最低高度、实际电机峰值和预热后延迟。JSONL 逐步保存状态、速度命令、原始动作、scale、MPC 力矩和最后一个物理子步的电机 effort。原始动作和 scale 的顺序分别由报告中的 `action_names` 和 `scale_names` 指定，电机数组顺序见 `motor_joint_names`。`--trace-every N` 可降低记录频率。

时间统计覆盖观测构造、策略、数据转换、MPC 和物理子步，排除初始编译、记录、指标汇总、viewer 绘制和人为等待；因此不能视作实机硬实时保证。`deadline_misses` 按计算周期是否超过 20 ms 统计。

2026-11-17 本机测试结果保存在 `artifacts/mpc_rl/mujoco/`：

以下结果为迁移前 SRBD 版本的历史验证，不能视为当前质心动力学策略的训练或部署结果。

- 单帧 254 维和三帧历史 276 维，在非零姿态、线/角速度和关节状态下，与真实 Isaac observation manager 逐元素对比，最大绝对误差均为约 `1.91e-6`。直接加载的 checkpoint 与此前导出网络输出一致。
- 默认 CPU、自适应策略平地测试 2×10 秒，无跌倒，XY 误差约 0.127 m/s，控制计算 P95 约 3.29 ms；固定权重基线同样无跌倒，误差约 0.071 m/s。
- GPU 原生 MuJoCo 控制链路完成两个 2 秒 episode；三帧历史 checkpoint 完成两个 1 秒 episode，重置后轨迹一致。
- 已实际打开 MuJoCo viewer，完成带渲染的短时测试；粗糙高度场及训练噪声路径也已运行。
- 5 项 MuJoCo 单元测试覆盖关节映射、通过 COM 位置有限差分核对速度、yaw 旋转射线、机器人自遮挡排除、历史顺序/重置、速度相关电机限幅和地形可重复性。

历史 checkpoint 仅是此前 12 次更新的 SRBD 联调策略，不能据此宣称自适应权重优于固定权重。测试中的两个确定性平地 episode 用于检查重置一致性，不构成两个独立随机 seed 的统计实验。

复现检查：

```bash
JAX_PLATFORMS=cpu bash projects/mpc_rl/scripts/python.sh -m unittest discover \
  -s projects/mpc_rl/tests -p test_mujoco_deployment.py -v

# 此项需要一次真实 Isaac 环境来核对源观测
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/check_sim2sim.py \
  --headless --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --output artifacts/mpc_rl/mujoco/parity_1.json
```
