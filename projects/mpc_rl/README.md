# Go2：PPO 在线调整质心动力学 MPC 权重

完整策略的原生 MuJoCo sim2sim 运行、一次性部署导出和测试结果见 [MuJoCo 部署说明](docs/mujoco_deployment.md)。训练、回放和部署统一使用 `CentroidalMPCWrapper` 与 `config_go2_cen.py`。策略用 72 个独立 scale 或 15 个共享 scale 调整全部二次跟踪权重。新动作空间使用 schema 6，旧版 48/12 及更早的 checkpoint 需要重新训练。

这个独立项目通过 RSL-RL 的单阶段 PPO 训练一个普通 MLP。策略每 20 ms 输出一次质心动力学代价函数的独立权重 scale，然后并行求解整批 MPC，经全身力矩接口和电机模型驱动 Isaac Lab / PhysX 中的 Go2。训练和推理都包含 MPC；PPO 不需要穿过求解器反向传播。

参考任务是 Isaac Lab **v1.4.1** 的 [`UnitreeGo2RoughEnvCfg`](https://github.com/isaac-sim/IsaacLab/blob/v1.4.1/source/extensions/omni.isaac.lab_tasks/omni/isaac/lab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py) 和同目录的 `agents/rsl_rl_ppo_cfg.py`。项目直接继承配置，保留其事件、奖励、电机和地形课程，替换动作接口并增加机体位姿观测。没有预训练、模仿、teacher/student 或分阶段训练。

```mermaid
flowchart LR
  S[PhysX 状态与高度图] --> O[观测 / 可选历史堆叠]
  O --> P[MLP policy]
  P --> W[72 个独立或 15 个共享 scale]
  W --> M[每环境 W = W_nominal × scale]
  S --> M
  M --> J[JAX jit + vmap 并行质心动力学 MPC]
  J --> T[全身力矩接口 / 阻尼 / DC 电机限幅]
  T --> S
```

## 已安装版本

复用本机的 Isaac Sim 二进制包和 `mpx_env`，没有升级仿真器或替换现有 JAX/MuJoCo：

| 组件 | 版本 |
| --- | --- |
| Isaac Sim | 4.2.0 |
| Python | 3.10.22 |
| Isaac Lab | v1.4.1，commit `a520a883ce996d855cc9d5255d71fd1c1307633f` |
| RSL-RL | v2.2.4，commit `f80d4750fbdfb62cfdb0c362b7063450f427cf35` |
| PyTorch / torchvision | 2.4.0+cu118 / 0.19.0+cu118，由 Isaac Sim 提供 |
| JAX / jaxlib | 0.4.35 / 0.4.34 |
| MuJoCo / MJX | 3.2.7 |
| NumPy | 1.26.4 |

Isaac Lab v1.4.1 的 [README](https://github.com/isaac-sim/IsaacLab/blob/v1.4.1/README.md) 明确配套 Sim 4.2 和 Python 3.10。发行版 tag 与 pip 核心包版本号不同：本次安装的 `omni-isaac-lab` 显示为 `0.30.7`。RSL-RL 固定旧版以匹配此版 Lab 的 VecEnv / PPO 接口，避免安装其主分支的新接口。

源码在仓库的 `third_party/IsaacLab`、`third_party/rsl_rl`，均通过 editable 安装进 `mpx_env`；项目包名为 `mpx-rl`。依赖安装前后清单与日志在 `artifacts/mpc_rl/`。其他机器安装时：

```bash
conda activate mpx_env
cd /home/cfli/mpx
bash projects/mpc_rl/scripts/install.sh
```

安装脚本会应用 `patches/rsl_rl_git_diff.patch`，让 RSL-RL 保存 Git 快照时保留非 UTF-8 字节，避免仓库内缓存文件导致 `UnicodeEncodeError`，并支持重写上次失败留下的空 diff 日志。

前提是已有 Python 3.10 的 MPX 环境及 Isaac Sim 4.2 二进制包。`MPX_ISAAC_SIM_ROOT` 可指定其他二进制目录；启动器默认使用 `$CONDA_PREFIX/isaac-sim`，未激活环境时默认本机 `~/miniconda3/envs/mpx_env`。所有命令在仓库根目录运行。启动器复用原 Isaac 示例的动态库隔离和 X11 修复，设置 DLPack/JAX 所需环境变量，支持单张 `cuda:0`。

首次运行从 NVIDIA 资产服务加载官方 Go2 USD；`--robot-usd /path/to/go2.usd` 可使用完整的本地资产镜像。JAX 编译缓存保存在 `jax_cache/mpc_rl/`。首次求解需要编译，时间与环境数量、缓存及主机负载有关；改变批次大小也可能重新编译。

Isaac Sim 自带的 pip 包存在元数据依赖冲突，详见 `artifacts/mpc_rl/pip_check.log`，所以 `pip check` 未全绿。没有安装另一套 `usd-core` 覆盖 Kit 的 USD，也没有为了这些冲突改动原 JAX/SciPy 栈；下面的 GPU、PhysX、训练和回放验证均已实际通过。

## 训练与回放

### 在 Ubuntu 20.04 容器中训练

将整个 `~/mpx` 复制到服务器，包括 `third_party/` 和 `mpx/jax_ocp_solvers/` 的源码。镜像使用 Ubuntu 20.04，构建时从 NVIDIA 官方镜像提取 Isaac Sim 4.2.0，并在容器内重建 Python 3.10 的 `mpx_env`。构建需要访问 NVIDIA NGC、Amazon ECR Public、Ubuntu 软件源、conda-forge、PyPI 和 GitHub。服务器需已配置 NVIDIA Container Toolkit，将宿主机驱动和 GPU 提供给容器。 [NVIDIA 容器运行时说明](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)

```bash
cd ~/mpx
docker build --platform linux/amd64 \
  --build-arg MPX_UID="$(id -u)" --build-arg MPX_GID="$(id -g)" \
  -t mpx-env:isaac42-focal .
mkdir -p logs jax_cache docker-cache/ov
```

如果服务器已有可用的 PyPI 镜像，可在构建命令中加 `--build-arg PIP_INDEX_URL=<镜像地址>`。

下面以服务器分配的 GPU `0` 为例，容器内用 `cuda:0`。`ACCEPT_EULA=Y` 表示你接受 NVIDIA Omniverse 许可协议。训练日志、checkpoint 和缓存通过挂载写回 `~/mpx`。首次运行会获取 Go2 USD 资产并编译 JAX 求解器。 [NVIDIA Omniverse 许可协议](https://docs.omniverse.nvidia.com/app_isaacsim/common/NVIDIA_Omniverse_License_Agreement.html)

```bash
mpx_run() {
  docker run --rm --init --gpus device=0 --shm-size=2g \
    -e ACCEPT_EULA=Y \
    -v "$PWD/logs:/mpx/logs" \
    -v "$PWD/jax_cache:/workspace/mpx/jax_cache" \
    -v "$PWD/docker-cache/ov:/home/mpx/.cache/ov" \
    mpx-env:isaac42-focal "$@"
}

mpx_run nvidia-smi
mpx_run --num-envs 8 --small-terrain --rollout-steps 4 --max-iterations 1 \
  --log-dir logs/docker-smoke

mpx_run --num-envs 256 --max-iterations 1500 \
  --log-dir logs/go2_centroidal_weights/server-run1
```

第一条训练命令应生成 `logs/docker-smoke/model_final.pt` 和 `training_report.json`。续训时在训练参数中加 `--checkpoint logs/<训练目录>/model_final.pt`，并保留同目录的 `contract.json`。如果服务器无法访问 NVIDIA 资产服务，可在 `docker run` 中加入 `-v /服务器上的完整资产目录:/assets:ro`，并在训练参数中传入 `--robot-usd /assets/Go2/go2.usd`。完整资产目录需包含 Go2 USD 引用的文件。

容器内省略 `--log-dir` 时，训练会把日志写入 `/mpx/logs/go2_centroidal_weights/<香港时间戳>`。在运行中的容器里执行 `tensorboard --host 0.0.0.0 --port 6006` 即可读取该目录下的训练记录。通过 Docker 发布容器的 `6006` 端口后，可从宿主机访问面板。

### 本机训练

默认训练使用 256 个环境、20 秒 episode、单帧观测、17×11 高度图、24 步 rollout、MLP `[512, 256, 128]` / ELU、参考任务的 PPO 超参数，初始动作噪声从 1.0 调整为 0.3。默认 1500 次更新。

```bash
conda activate mpx_env
cd /home/cfli/mpx
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/train.py \
  --headless --num-envs 256 --max-iterations 1500 \
  --log-dir logs/go2_centroidal_weights/run1
```

修改高度图和历史长度仍使用相同的 MLP：

```bash
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/train.py \
  --headless --num-envs 64 --history 3 \
  --height-size 1.2 0.8 --height-resolution 0.1 \
  --log-dir logs/go2_centroidal_weights/history3
```

`--history 1` 表示当前帧。默认训练使用平地。可组合 `--boxes`、`--random-rough`、`--pyramid-stairs`、`--pyramid-stairs-inv`、`--hf-pyramid-slope` 和 `--hf-pyramid-slope-inv`，把选中的地形与平地一起加入训练。`--terrain rough` 一次开启全部，`--small-terrain` 将难度行数缩减到 4，并为每种地形保留列。

训练时用 `--boxes --boxes-angle 30` 为相邻方块的高差加上 30° 倒角。使用 `--terrain rough` 时也可指定该参数。角度相对较矮方块的水平面，单位为度，取值大于 0°、小于 90°。新训练默认使用垂直台阶。倒角角度会写入 `contract.json`，续训和回放默认沿用已保存的角度，也可用命令行覆盖。

地形的每一行对应一个难度等级。`boxes` 的高度起伏、正反金字塔坡的坡度绝对值和正反楼梯的台阶高度使用 Isaac Lab 自带的难度插值。`random_rough` 随等级提高离散噪声高度的上限。平地各行的几何形状相同。

- `--terrain-curriculum` 默认开启。各环境从第 0 行出发，在回合结束时按走过的距离升降级。
- `--terrain-curriculum-speed` 默认 `2.0`。升级所需距离是地形块长度的一半除以该值，数值越大越容易升级。`1.0` 恢复原升级距离。降级条件沿用 Isaac Lab 的规则。
- `--no-terrain-curriculum` 关闭按表现升降级。用相同 seed 和地形参数会生成相同的地形网格。各环境启动时从全部难度行均匀抽取一个等级，之后固定在该行。

例如，分别用 `--terrain rough --seed 42 --terrain-curriculum --terrain-curriculum-speed 2` 和 `--terrain rough --seed 42 --no-terrain-curriculum` 训练，其余训练参数保持相同并使用不同的 `--log-dir`。两个课程参数会记录在 `contract.json` 和 W&B 配置中。续训和回放可以通过命令行覆盖。旧 checkpoint 继续使用原来的升级距离，除非显式传入新的速度参数。

`--push` 在任意地形上开启随机推扰及其课程，随机间隔 10–15 秒给基座水平速度加一个扰动。每轴扰动上限随控制步数线性增加，25,000 步时达到 `DEFAULT_PUSH_VELOCITY_LIMIT`（默认 0.5 m/s）。地形选择和推扰开关会保存到 `contract.json`，续训和回放默认读取这些值，可分别通过地形参数及 `--push` 或 `--no-push` 覆盖。

**MPC 求解失败保护**按环境独立生效。输入有限且当前权重求出的 `X/U/V` 含 NaN 或 Inf 时，控制器使用支撑力回退方案，并对本步动作计一次 `mpc_failure` 惩罚。这个判断使用回退前的 `solver_valid`，不检查收敛性。默认 `--mpc-failure-weight -10`，乘控制周期 0.02 秒后每次扣 0.2。设为 0 可关闭扣分，保护仍然生效。续训和回放沿用 `contract.json` 中的值，可通过命令行覆盖。缺少该字段时使用默认值。

连续 3 次主求解失败时只重置对应环境，成功一次即清零连续计数。输入或最终控制出现非有限值时，该环境本步使用零力矩并提前结束回合。仅上一组权重求解或灵敏度计算出现非有限值时，保留当前控制，把该环境的 SCTR 系列变化率损失设为 1（乘奖励权重之前），并从 `sctr-reg` 的归一化范数中排除该行。此情况不计入主求解失败。

`--action-rate linear` 对相邻两步的 MPC 权重 scale 做差、平方并求和。`--action-rate log` 先对两步的 scale 分别取自然对数，再做差、平方并求和。两种模式都在 15 组或 72 个 scale 上求和。

`--action-rate sctr` 固定当前 MPC 的测量状态、参考轨迹和 warm start，在上一时刻的 scale 处仅对 SQP 的输入轨迹 `U`（关节速度和足端力）求方向导数 `D Δs`。在旧权重对应的状态轨迹处，把 MPC 的跟踪权重通过残差对输入的雅可比映射到输入空间，得到 `Wᵤ`，并在全部 `N` 个输入步上计算二次型 `Δsᵀ Dᵀ Wᵤ D Δs`。摩擦屏障仍参与 SQP 求解，二次型使用 MPC 的跟踪权重矩阵。

`--action-rate sctr-reg` 将同一步各并行环境的 SCTR 二次型组成向量 `q`，先计算 `q / (1 + ‖q‖₂)`，再乘惩罚系数 `-λ`。

以下四种模式对每个环境的原始 SCTR 二次型 `h` 独立计算，不做跨环境归一化。表中公式均在乘惩罚系数之前计算。

| `--action-rate` | 损失函数 | 公式 |
| --- | --- | --- |
| `pse-hub` | Pseudo-Huber | `sqrt(1 + h²) - 1` |
| `cau` | Cauchy | `ln(1 + h²)` |
| `wel` | Welsch | `1 - exp(-h²)` |
| `ge-mc` | Geman-McClure | `h² / (1 + h²)` |

所有模式的 episode 第一步都与基准 scale `1` 比较。用 `--action-rate-weight -0.01` 设置惩罚系数，启用模式时的默认值为 `-0.01`，对应 `λ = 0.01`。设为 `0` 可关闭惩罚。新训练省略 `--action-rate` 时默认关闭。续训会读取 checkpoint 的模式和系数，也可以通过命令行调整。

每个训练目录保存 `env.yaml`、`agent.yaml`、`contract.json`、`deployment.json`、TensorBoard 日志、代码 diff、周期 checkpoint 和 `model_final.pt`。`contract.json` 在训练开始时记录 `weight_size`、`weight_param`、`scale_max` 和 actor 输出维数 `num_actions`，以及观测配置、基准权重和控制器签名。回放、续训和部署从 checkpoint 所在目录恢复该配置。部署启动时会检查网络尺寸、观测历史和训练参数是否一致。

### 用 W&B 查看训练曲线

`--logger wandb` 按 PPO 迭代记录平均奖励和回合长度、各奖励项、PPO 损失、学习率和采样吞吐量。W&B 启动时会打印在线面板链接。TensorBoard 日志和 checkpoint 仍保存在训练目录。默认使用本地 TensorBoard，只有传入 `--logger wandb` 才启动 W&B。

```bash
conda activate mpx_env
# 已通过 install.sh 安装新增依赖时，可跳过 pip install
bash projects/mpc_rl/scripts/python.sh -m pip install -r projects/mpc_rl/requirements.txt
wandb login
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/train.py \
  --headless --num-envs 256 --max-iterations 1500 \
  --logger wandb --wandb-project go2_centroidal_weights --wandb-name run1 \
  --log-dir logs/go2_centroidal_weights/run1
```

团队项目可加 `--wandb-entity <团队名>`。离线训练时在启动命令前加 `WANDB_MODE=offline`，联网后运行 `wandb sync logs/go2_centroidal_weights/run1/wandb/offline-run-*` 上传。使用 `--checkpoint` 续训时，默认创建新的 W&B run，曲线横轴沿用 checkpoint 中的 PPO 迭代编号。

如果 Docker 容器需要通过代理访问 W&B，在容器中设置 `MPX_WANDB_PROXY=http://proxy.example.com:3128`，并把示例地址换成容器可达的 HTTP CONNECT 代理。`--logger wandb` 会在初始化 SDK 前设置训练进程的 `HTTP_PROXY` 和 `HTTPS_PROXY`，W&B 后台进程也会继承这些设置。使用 Docker 默认的桥接网络时，`127.0.0.1` 指向容器本身，宿主机上的代理应使用容器可达的宿主机地址。请确认 `NO_PROXY` 和 `no_proxy` 里没有绕过 W&B 的条目。

训练通过已有的 W&B 登录凭证或容器环境中的 `WANDB_API_KEY` 认证。单独运行 `wandb login` 或 `wandb sync` 时，直接给命令设置 `HTTPS_PROXY`。需要认证的代理地址和 API key 通过容器的私密配置传入。

### 断点续训与回放

```bash
# 断点续训；max-iterations 是本次追加的更新数
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/train.py \
  --headless --num-envs 256 --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --max-iterations 500 --log-dir logs/go2_centroidal_weights/resumed

# 策略 + 并行 MPC；去掉 --headless 可以查看仿真
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/play.py \
  --headless --num-envs 64 --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --steps 500 --output artifacts/mpc_rl/policy.json

# 相同场景和基准权重，全部 scale 固定为 1 的 MPC 基线
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/play.py \
  --headless --num-envs 64 --checkpoint logs/go2_centroidal_weights/run1/model_final.pt \
  --nominal --steps 500 --output artifacts/mpc_rl/nominal.json
```

回放默认保留训练观测噪声和随机化，`--clean` 关闭观测噪声、reset 外力事件和随机推扰。质量比较应使用相同配置并覆盖多个 seed。网络构建会消耗的 RNG 状态已恢复，避免它单独改变名义基线的环境随机序列。策略导致的异步终止和重置时刻仍可能不同。

回放自动导出 `exported/policy.pt`，其输出是策略原始动作；部署时仍需执行下面的 scale 映射、MPC 及全身力矩接口。它不是可以直接控制关节的网络。默认有限步回放结束后退出。

## 观测与动作约定

策略每帧依次读取机身坐标系线速度 3、角速度 3、投影重力 3、速度命令 3、相对默认关节角 12、关节速度 12、上次原始动作、机体位姿 7、足端接触 4。位姿是减去环境原点的位置和 `wxyz` 四元数。关节观测沿用官方 USD 的 DOF 顺序，`env.yaml` 与固定版本的 Lab 定义部署预处理。

默认 yaw 对齐的网格覆盖 1.6×1.0 米，间隔 0.1 米，端点包含在内，因此是 17×11。高度观测沿用参考任务的 `height_scan` 偏移、噪声与 `[-1, 1]` 截断。

策略观测维数为 `H × (47 + actor 输出维数)`。默认单帧 119 维，15 组 SOLP 单帧 61 维。历史按每个 term 由旧到新展开，再拼接各 term。每个环境重置时清空自己的历史，用新 episode 的首帧填充。包装器读取缓存，重复调用 `get_observations()` 不会额外推进历史。

默认 `--weight-size 72` 为每个可调对角权重分配一个 scale，顺序如下。

| 索引 | 质心动力学 MPC 权重 |
| --- | --- |
| 0–2 | `pos.x/y/z` |
| 3–5 | `rot.x/y/z`，四元数误差对应的三维旋转误差 |
| 6–8 | `vel.x/y/z` |
| 9–11 | `omega.x/y/z` |
| 12–23 | `grf`：FL、FR、RL、RR，每只足 x/y/z |
| 24–35 | `q`：FL、FR、RL、RR，每条腿 hip/thigh/calf |
| 36–47 | `dq` 关节速度，顺序同上 |
| 48–59 | `foot_tracking` 足端位置跟踪，每只足 x/y/z |
| 60–71 | `foot_slip` 支撑足防滑，每只足 x/y/z |

`--weight-size 15` 按下表分组。同组对角权重各自乘以同一个 scale，保留原有基准权重的比例。

| 索引 | 共享 scale |
| --- | --- |
| 0–3 | 基座 xy 位置、z 位置、xy 姿态、z 姿态 |
| 4–7 | 线动量 xy、线动量 z、角动量 xy、角动量 z |
| 8–10 | 所有足端力分量、所有关节位置、所有关节速度 |
| 11–12 | 四足位置跟踪 xy、z |
| 13–14 | 四足防滑 xy、z |

`--scale-max` 设置上界 γ，须大于 1，默认为 1000。下界自动取 1/γ。`--weight-param` 设置 actor 输出 `a` 映射到 scale `s` 的方法。

| 选项 | 映射 |
| --- | --- |
| `linear` | 将 `tanh(a)` 从 [−1, 1] 线性映射到 [1/γ, γ]。零动作对应区间中点。 |
| `piecewise-log`（默认） | 现有分段指数映射。令 `y = tanh(a)`，正半轴取 `γ**y`，负半轴取 `(1/γ)**(-y)`。 |
| `blp` | `s = exp(log(γ) * tanh(a))`。新训练使用互为倒数的上下界时与 `piecewise-log` 等价。 |
| `solp` | 用 Helmert 正交基计算 `v = B @ a`，再取 `s = exp(v / max(1, norm(v, inf) / log(γ)))`。15 或 72 个 scale 分别需要 14 或 71 维 actor 输出。 |

选择 `--weight-size 15 --weight-param solp --scale-max 5` 即可训练 15 组 SOLP 权重。续训和部署从 checkpoint 恢复映射、维数和范围。

在 `mpx/config/config_go2_cen.py` 中设置 `foot_tracking_frame`。默认 `"world"` 使用世界系足端位置差。`"body"` 用每个预测时刻的机身旋转矩阵计算 `R_WB.T @ (p_foot - p_ref)`，保留原规划轨迹。若某只脚的三个方向权重相同，两种坐标系的该脚位置代价值相同。支撑足防滑始终惩罚世界系速度。续训、回放和部署会检查当前坐标系是否与 `contract.json` 一致。

`foot_tracking` 和 `foot_slip` 可独立缩放。默认 `--initial-weight ones` 下这两项基准均为每足 `[10, 10, 10]`，`nominal` 下均为 `[10000, 10000, 100000]`。摆动足的力不计入代价，摩擦屏障参数保持固定。乘法缩放保持零基准为零，例如 `W_NOMINAL` 的 `pos.xy`。若希望这些通道生效，可在训练前通过 YAML 指定正基准。

```bash
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/train.py \
  --headless --nominal-weights projects/mpc_rl/config/nominal_weights.yaml \
  --log-dir logs/go2_centroidal_weights/custom_nominal
```

这样无需修改公共 `config_go2_cen.py`。checkpoint 保存实际使用的基准；回放和续训沿用保存值。

## 物理、MPC 与参考配置

`actions.py` 每个 RL 步调用一次 MPC，每个物理子步计算 `tau_ff + 3*(dq_ref - dq)`，其中 `dq_ref` 取第一步控制量 `U[0]` 的关节速度。训练使用 Go2 MJCF 中按关节名映射的 `armature`，并将 PhysX 实际生效的值导出给 MuJoCo 部署。策略与 MPC 为 50 Hz，PhysX 为 500 Hz。`bridge.py` 与 `multi_env_issac.py` 一样使用 `jax.jit(jax.vmap(...))` 和 GPU DLPack，不为每个环境创建进程，也不在求解循环中把状态搬到 NumPy。启动时的运动学核对除外。

仿真加载参考任务的官方 Go2 USD，MuJoCo/MJX 是 MPC 内部模型。显式按关节名映射至 MPX 的 FL/FR/RL/RR、hip/thigh/calf 顺序；足端同序。MPC 状态使用本地环境位置、世界系线速度、机身系角速度；通过 Lab 的 `root_link_state_w` 正确处理 COM 到链接原点的速度换算。速度命令保留机身/yaw 坐标系，MPX reference generator 负责旋转。控制器内部将实测速度转换为质心线动量和角动量，求解状态为 `[qpos, 线动量, 角动量]`（25 维），控制为 `[关节速度, 足端力]`（24 维），最后通过全身接口转换为 12 维关节力矩。

参考 Go2 的 DC 电机参数完整保留：23.5 Nm effort/saturation、30 rad/s velocity、25 stiffness、0.5 damping、0 friction。动作层每个子步把电机的位置和速度目标设置为实测值，使电机自身的 PD 误差为零，再将 MPC 前馈与关节反馈之和作为 effort 送入电机，按当前速度限幅。

保留的设置包括基座质量加性随机化 `[-1, 3] kg`、重置位置/yaw、材料分桶、观测噪声、reset 外力事件、速度命令重采样、接触终止、所有奖励项，以及按表现调整地形等级的 curriculum。参考 Go2 原本关闭随机 push；材料摩擦和 reset 外力的若干分布本来是退化区间，沿用原值，没有额外放宽。参考任务没有速度命令课程或电机参数随机化，本项目也没有额外加入。选用 `--action-rate` 时，`action_rate_l2` 记录对应的权重 scale 惩罚。

基座质量随机化作用于真实 PhysX；MPC 使用固定名义多刚体模型，并随关节构型更新质心动量矩阵，让策略面对模型误差。脚部规划沿用 MPX 的步态和落足参考，策略输出用于调整成本权重。

MPC 的轨迹、dual state、步态计时和 liftoff 状态按 reset mask 独立重置。公共接口中唯一必要的修改是把 `MPCData.W` 的类型从 `object` 改为 `dict[str, jax.Array]`：MJX 依据类型判定动态 pytree，否则时变权重会成为静态元数据并触发 tracer 泄漏。

## 本机验证

数值回归覆盖 72 维和 15 组映射、两种足端跟踪坐标系、摆动足力屏蔽、checkpoint 校验、真实批量求解和独立重置。以下历史记录不代表当前策略的 GPU 训练结果。

以下为迁移前 SRBD 版本于 2026-11-17 在 RTX 4060 Ti 16GB 上完成的历史 GPU 验证，不代表当前质心动力学版本的训练结果；`artifacts/mpc_rl/` 内旧 checkpoint 不可加载到当前版本：

- 8 环境、5×5 高度图、3 帧历史，完成两次 PPO 更新，Actor 参数发生变化并生成 checkpoint。
- 64 环境、默认 17×11 高度图、单帧、完整粗糙地形和课程，完成 10 次 PPO 更新、15,360 次控制环境转换；随后成功续训两次更新。
- 真实 PhysX 单环境超时检查：仅环境 0 重置，MPC reset 计数为 `[2,1,1,1,1,1,1,1]`；历史清空、timeout bootstrap 标记和 23.5 Nm 电机限幅正确。
- 参考任务的 events、rewards、电机参数与 curriculum 配置逐项比较一致；USD/MJCF 足端误差约 1.8 mm。
- checkpoint 回放、TorchScript 导出及导出网络与 Actor 数值一致性检查通过。
- 项目数值测试覆盖动作映射、权重正定性、权重契约、每环境权重对力矩的实际影响和独立 MPC 重置；原仓库的 SRBD 与 Isaac bridge 共 6 项回归测试通过。

可复现检查：

```bash
bash projects/mpc_rl/scripts/python.sh -m unittest discover -s projects/mpc_rl/tests -v
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/check_env.py \
  --headless --num-envs 8 --history 3 --height-size 0.4 0.4 --small-terrain
```

原始日志、训练报告和 checkpoint 位于 `artifacts/mpc_rl/`，重点查看 `train_64/`、`resume_64/`、`env_checks.json`、`unit_tests.log`、`srbd_regression.log` 和 `bridge_regression.log`。`policy_64.json` 与 `nominal_64.json` 保存两种推理模式的质量和时间统计。

64 环境、每环境 10 秒仿真、seed=42 的短回放结果如下。策略仅经历 12 次 PPO 更新，当前表现弱于名义 MPC，不能作为策略有效性的结论：

| 指标 | 联调策略 + MPC | 固定权重 MPC |
| --- | ---: | ---: |
| MPC 批次 P95 | 6.17 ms | 5.88 ms |
| 完整控制步 P95 | 50.34 ms | 47.84 ms |
| XY 速度误差均值（排除重置后的瞬间） | 0.546 m/s | 0.473 m/s |
| episode 结束次数 | 96 | 82 |

本次 64 环境批次的 MPC 求解满足 20 ms 预算，但完整物理/观测/控制循环尚不满足墙钟 50 Hz。这里没有把仿真中的 50 Hz 更新频率称为已达成的硬件实时能力，也没有做实机部署验证。

时间统计默认排除前 5 个控制步，分别报告 policy、MPC 桥接/求解和完整 `env.step` 的批次时间；MPC 时间不含 PhysX 推进，完整步还包括物理、传感器、奖励与重置。编译时间单独保留。不能把批量吞吐量等同于单台机器人的实时控制能力，两个 20 ms P95 判断分别用于 MPC 和完整周期。

这些结果验证实现可训练、可恢复和可推理，**尚未证明策略收敛或优于固定权重 MPC**。本次保存的 checkpoint 用于联调；性能结论还需足够训练、多 seed、统一命令分布和更长 episode 的对照实验。
