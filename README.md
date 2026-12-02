# MPX · Go2 质心动力学 MPC 与强化学习

MPX 是基于 JAX 的机器人模型预测控制（MPC）与轨迹优化库。求解器使用 JIT 编译和并行扫描，支持在 GPU 上批量求解多个环境的 MPC。本仓库在此基础上提供 Go2 权重学习流程，涵盖 Isaac Lab 训练、Isaac Sim 回放和原生 MuJoCo 跨仿真器评估（sim2sim）。

| 用途 | 入口 |
| --- | --- |
| Go2 多环境 MPC | [`mpx/examples/multi_env.py`](mpx/examples/multi_env.py)，支持原生 MuJoCo 和 MJX |
| Isaac Sim 多环境 MPC | [`mpx/examples/multi_env_issac.py`](mpx/examples/multi_env_issac.py)，使用 PhysX 推进环境，配置见 [Isaac Sim 说明](docs/isaac_sim.md) |
| PPO 训练、续训与回放 | [Go2 MPC-RL 项目文档](projects/mpc_rl/README.md) |
| 原生 MuJoCo 策略部署 | [MuJoCo sim2sim 部署说明](projects/mpc_rl/docs/mujoco_deployment.md) |

## 快速开始

以下命令在仓库根目录运行。`mpx/jax_ocp_solvers`、`third_party/IsaacLab` 和 `third_party/rsl_rl` 的源码随仓库提供，克隆后即可在这些路径下找到。

```bash
git clone https://github.com/licongfei001/MPC-RL.git mpx
cd mpx
```

### Go2 多环境 MPC

用于独立运行 MPC 的 Linux 环境可以通过 Pixi 创建。已有 JAX / MuJoCo / MJX 环境时，可以用环境中的 `python` 执行同一个模块。

```bash
pixi install
pixi run python -m mpx.examples.multi_env \
  --headless --dynamics-model cen --n-env 1 --episodes 1 \
  --command-mode constant --command 0.2 0 0
```

`--dynamics-model` 可选全身动力学 `wb`、单刚体动力学 `srbd` 或质心动力学 `cen`。质心模型优化 25 维状态（基座位置与姿态、关节位置、质心线动量与角动量）及 24 维输入（关节速度和足端力），再通过全身力矩接口输出 12 维关节力矩。可用 `--mpc-batch-size` 控制并行求解批次的大小，用 `--sim-backend mjx` 改用 MJX 并行推进物理。首次运行会编译 JAX 求解器，后续运行复用 `jax_cache/`。 [控制器实现](mpx/utils/mpc_wrapper_cen.py)

### Go2 PPO 训练环境

训练使用 Python 3.10、Isaac Sim 4.2.0、Isaac Lab v1.4.1 和 RSL-RL v2.2.4，在单张 NVIDIA GPU 上运行。配套环境使用 JAX 0.4.35、jaxlib 0.4.34 和 MuJoCo / MJX 3.2.7。已配置训练环境时，激活环境后可直接运行下面的训练命令。 [版本记录](projects/mpc_rl/versions.toml)

新环境先准备 Isaac Sim 4.2.0 二进制包和 Python 3.10 Conda 环境。启动器默认从 `$CONDA_PREFIX/isaac-sim` 加载 Isaac Sim，也可用 `MPX_ISAAC_SIM_ROOT` 指定安装路径。用下面的命令从当前检出的源码安装项目与依赖。 [Linux 启动器](projects/mpc_rl/scripts/python.sh)

```bash
conda activate mpx_env
# Isaac Sim 位于其他目录时，先设置 MPX_ISAAC_SIM_ROOT
python -m pip install setuptools wheel 'hatchling>=1.26'
bash projects/mpc_rl/scripts/python.sh -m pip install \
  -c docker/constraints.txt -r requirements-isaac42.txt -r projects/mpc_rl/requirements.txt
bash projects/mpc_rl/scripts/python.sh -m pip install --no-deps --no-build-isolation \
  -e . -e projects/mpc_rl -e third_party/rsl_rl \
  -e third_party/IsaacLab/source/extensions/omni.isaac.lab \
  -e third_party/IsaacLab/source/extensions/omni.isaac.lab_assets \
  -e third_party/IsaacLab/source/extensions/omni.isaac.lab_tasks
```

默认会加载 Isaac Lab 配置中的官方 Go2 USD。使用本地镜像时，传入 `--robot-usd /path/to/go2.usd`，并保留 USD 引用的资产。

### 训练、回放与 sim2sim

单阶段 PPO 的 actor 每 20 ms 根据观测输出一组权重参数。每个环境用映射后的 scale 缩放基准代价权重，再由批量质心 MPC 求解、全身力矩接口和 DC 电机模型驱动 Go2。PhysX 每 2 ms 推进一次。默认使用非对称 actor–critic，critic 可读取足端接触力、实际关节力矩及可选的上一轮 MPC 预测轨迹。

当前代码默认使用平地、4096 个环境、10000 次 PPO 更新、单帧观测，以及 48 个独立 scale。默认映射为 `piecewise-log`，scale 上界为 1000，下界为其倒数。`--terrain rough` 启用粗糙地形及地形课程，配合 `--small-terrain` 可缩小联调场景。用 `--weight-size 12` 共享权重，或通过 `--weight-param` 选择 `linear`、`piecewise-log`、`blp`、`solp`。接触、非接触足力和摩擦软约束使用固定权重。 [训练入口](projects/mpc_rl/scripts/train.py) · [训练配置](projects/mpc_rl/mpx_rl/runtime.py) · [权重映射](projects/mpc_rl/mpx_rl/weights.py)

先用少量环境完成一次 PPO 更新。`--log-dir` 为必填参数。

```bash
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/train.py \
  --headless --num-envs 8 --terrain plane --rollout-steps 4 \
  --max-iterations 1 --log-dir logs/go2-smoke
```

用生成的 checkpoint 在 Isaac Sim 中回放，再在原生 MuJoCo 中运行同一套策略和 MPC。MuJoCo 物理在 CPU 上运行，策略和 MPC 可选择 `--device cpu` 或 `--device cuda:0`。

```bash
bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/play.py \
  --headless --num-envs 8 --steps 500 \
  --checkpoint logs/go2-smoke/model_final.pt

bash projects/mpc_rl/scripts/mujoco.sh --headless \
  --checkpoint logs/go2-smoke/model_final.pt --duration 10
```

续训时在训练命令中加入 `--checkpoint`，并为新一轮训练指定 `--log-dir`。跨机器运行时，复制 checkpoint 所在的完整目录，其中包含 `model_final.pt`、`agent.yaml`、`contract.json` 和 `deployment.json`。旧 SRBD 24 维或早期质心 60 维 checkpoint 需要用当前版本重新训练。训练日志、checkpoint、评估报告和 JAX 缓存分别由运行命令写入 `logs/`、`artifacts/` 与 `jax_cache/`，在需要时单独传输。

### Docker 训练

仓库提供两份基于 Ubuntu 20.04 和 Isaac Sim 4.2 的 Dockerfile。[Dockerfile.server01](Dockerfile.server01) 使用 Isaac Sim 自带的 PyTorch 2.4 / CUDA 11.8。[Dockerfile.server2](Dockerfile.server2) 为 Blackwell（`sm_120`）配置 PyTorch 2.7 / CUDA 12.8。宿主机需要 NVIDIA 驱动和 NVIDIA Container Toolkit。下面以 `server01` 和宿主机 GPU 0 为例。

```bash
docker build --platform linux/amd64 -f Dockerfile.server01 \
  --build-arg MPX_UID="$(id -u)" --build-arg MPX_GID="$(id -g)" \
  -t mpx-env:isaac42 .

mkdir -p logs jax_cache
docker run --rm --init --gpus device=0 --shm-size=2g \
  -e ACCEPT_EULA=Y \
  -v "$PWD/logs:/mpx/logs" \
  -v "$PWD/jax_cache:/workspace/mpx/jax_cache" \
  mpx-env:isaac42 --num-envs 8 --rollout-steps 4 \
  --max-iterations 1 --log-dir logs/docker-smoke
```

`ACCEPT_EULA=Y` 表示接受 NVIDIA Omniverse 许可协议。 [许可协议](https://docs.omniverse.nvidia.com/app_isaacsim/common/NVIDIA_Omniverse_License_Agreement.html)

## 源码与文档

- **MPC 与轨迹优化**。控制器、模型和示例位于 `mpx/`。GPU 求解器提供基于 primal-dual iLQR 的 `mpc()` 和采用并行反向传播的 `fddp_mpc()`。 [求解器 README](mpx/jax_ocp_solvers/README.md) · [模型配置](mpx/config/) · [运行示例](mpx/examples/)
- **Isaac Lab**。提供训练用 PhysX 环境、传感器、机器人资源和参考任务。 [Isaac Lab README](third_party/IsaacLab/README.md) · [文档构建](third_party/IsaacLab/docs/README.md) · [框架](third_party/IsaacLab/source/extensions/omni.isaac.lab/docs/README.md) · [机器人与物体资源](third_party/IsaacLab/source/extensions/omni.isaac.lab_assets/docs/README.md) · [环境套件](third_party/IsaacLab/source/extensions/omni.isaac.lab_tasks/docs/README.md) · [Spot 任务致谢](third_party/IsaacLab/source/extensions/omni.isaac.lab_tasks/omni/isaac/lab_tasks/manager_based/locomotion/velocity/config/spot/README.md)
- **RSL-RL**。提供 PPO runner 与训练日志接口。项目默认记录 TensorBoard，可通过 `--logger wandb` 启用 W&B。 [RSL-RL README](third_party/rsl_rl/README.md)
- **机器人资源**。`mpx/data/` 包含 Go2、Aliengo、Spot 和人形机器人的模型。各模型 README 记录资产来源、MJCF 转换过程及许可证。 [Spot](mpx/data/spot/README.md) · [Boston Dynamics Spot](mpx/data/boston_dynamics_spot/README.md) · [PAL Talos](mpx/data/pal_talos/README.md) · [Unitree H1](mpx/data/unitree_h1/README.md) · [Unitree G1](mpx/data/unitree_g1/README.md)

## 许可与引用

MPX 采用 BSD 3-Clause 许可。Isaac Lab、RSL-RL 和机器人资产的许可见各自目录。 [MPX 许可证](LICENSE) · [Isaac Lab 许可证](third_party/IsaacLab/LICENSE) · [RSL-RL 许可证](third_party/rsl_rl/LICENSE)

MPX 求解器对应论文 *Primal-Dual iLQR for GPU-Accelerated Learning and Control in Legged Robots*，发表于 IEEE Robotics and Automation Letters。 [论文](https://arxiv.org/abs/2506.07823)

```bibtex
@article{amatuccisousa26ral,
  author = {Amatucci, Lorenzo and Sousa-Pinto, João and Turrisi, Giulio and Orban, Dominique and Barasuol, Victor and Semini, Claudio},
  title = {Primal-Dual iLQR for GPU-Accelerated Learning and Control in Legged Robots},
  journal = {IEEE Robotics and Automation Letters},
  year = {2026},
  volume = {11},
  number = {1},
  pages = {1010--1017},
  doi = {10.1109/LRA.2025.3632610}
}
```
