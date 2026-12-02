# Isaac Sim 多环境 MPC

实现入口为 `mpx/examples/multi_env_issac.py`，保留原文件名。环境物理推进已改用 Isaac Sim / PhysX；MuJoCo / MJX 仍是 MPX 控制器内部的运动学及动力学模型，不承担环境仿真。无需 Isaac Lab。

## 本机安装

2026-11-16 检查：Ubuntu 20.04.6、glibc 2.31、RTX 4060 Ti 16GB、NVIDIA 驱动 550.107.02。本机已有 Isaac Sim 4.2.0 二进制包，选择复用此版本，并接入 `mpx_env`。新版 pip 安装的 glibc 要求与本机不符；参见 [NVIDIA 的安装说明](https://isaac-sim.github.io/IsaacLab/v2.3.1/source/setup/installation/pip_installation.html)。

`mpx_env` 的 Python 已从 3.13.18 调整为 3.10.22，以匹配 Isaac Sim 4.2 自带的 CPython 3.10 扩展。安装的主要依赖：JAX 0.4.35、jaxlib 0.4.34、MuJoCo / MJX 3.2.7、NumPy 1.26.4、SciPy 1.14.1；PyTorch 2.4.0+cu118 由 Isaac Sim 提供。JAX 使用 CUDA 12，不要求与 PyTorch 的 CUDA 构建版本相同。nvcc wheel 固定为 12.4.131，避免新版命名空间 wheel 导致旧 JAX 导入失败。

环境内的 `isaac-sim` 符号链接指向已有二进制安装；`bin/mpx-isaac` 是启动命令，没有重复下载 Isaac Sim，也没有安装 Isaac Lab。原环境的 Conda / pip 清单保存在 `artifacts/isaac_sim/mpx_env_before_conda.txt` 和 `mpx_env_before_pip.txt`，原 Python 3.13 的 site-packages 目录保留。需要回退时先检查 `conda list -n mpx_env --revisions`，再选择安装前的 revision；Python 3.10 依赖安装记录见同目录日志。

## 运行

```bash
conda activate mpx_env
cd /home/cfli/mpx
mpx-isaac --headless --n-env 1024 --episode-length 10 \
  --warmup-updates 5 --output artifacts/isaac_sim/benchmark_1024.json
```

也可以使用仓库内的启动器：

```bash
bash mpx/examples/run_multi_env_isaac.sh --headless --n-env 1024
```

其他机器先准备 Python 3.10 Conda 环境和 Isaac Sim 4.2 二进制包，再安装 `requirements-isaac42.txt` 及 `pip install --no-deps -e .`，并设置 `MPX_ISAAC_SIM_ROOT`。启动器清除继承的 ROS、其他 Isaac Lab 和 CUDA 搜索路径，加载二进制包的 `setup_conda_env.sh`，优先使用 Conda 的数值库。headless 模式不加载机器人可视网格，物理碰撞几何保持有效；不支持图像观察基准。

去掉 `--headless` 可查看仿真；默认随机给每个环境分配速度命令，也可用 `--command-mode constant --command 0.2 0 0`。`--dynamics-model wb` 可切换全身模型，`--dynamics-model cen` 可切换质心动力学模型；两者的性能与默认 SRBD 不等同。

### 图形界面启动

```bash
conda activate mpx_env
mpx-isaac --n-env 16 --episode-length 10
```

默认执行 1 个 episode、每环境 10 秒仿真。图形模式完成测试、保存报告后会暂停仿真并保留窗口，直到用户关闭窗口；终端会明确打印 `Benchmark complete` 和 `Simulation paused`。需要持续运行更长时间时，增大 `--episode-length` 或 `--episodes`。需要测完自动退出时增加 `--close-on-finish`；headless 模式始终在测试完成后退出。

2026-11-16 报告的“运行中退出”已核对为有限时长测试结束：`benchmark.json` 记录 256 环境、500 次更新、零跌倒，保存后才关闭场景。`Unexpected reference count of 2 for UsdStage ... while being closed` 是 USD 场景关闭阶段的警告，此次退出由原脚本的 `app.close()` 触发。已实测新行为：短测试结束后窗口保持暂停状态，发送正常窗口关闭请求后进程以状态 0 退出。日志为 `artifacts/isaac_sim/gui_keep_open.log`。

图形界面曾在 `omni.kit.telemetry` 启动时出现 XCB `Unknown sequence number` 并段错误。原启动器可稳定复现；仅提前调用 `XInitThreads` 仍会崩溃。Conda Python 的 DT_RPATH 优先搜索环境中的 X11/XCB 库，可能与 Kit 使用的系统图形库混用。启动器现仅在图形模式下预加载 `/lib/x86_64-linux-gnu` 中同一套 X11/XCB 及其认证库，避免库版本混用，不替换系统或 Conda 的库文件。

Python 入口也在导入 Kit 前初始化 Xlib 线程支持，符合 [Xlib 对初始化顺序的要求](https://www.x.org/releases/X11R7.6/doc/libX11/specs/libX11/libX11.html)。无窗口模式保留原来的启动路径。

2026-11-16 修复后已完成真实图形界面短测：2 个环境、10 次 MPC 更新（每环境 0.2 秒仿真），包含窗口初始化及渲染，正常退出且无跌倒。输出为 `artifacts/isaac_sim/gui_fixed.json` 和 `.log`。请通过 `mpx-isaac` 或仓库的 shell 启动器运行，以应用动态库选择；可视化先使用少量环境，1024 环境的性能基准继续使用 headless 模式。

## 接口约定

- 按 [issue #9 维护者的建议](https://github.com/iit-DLSLab/mpx/issues/9#issuecomment-3540680661)，在导入 JAX 前设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false`，用 DLPack 双向交换 GPU 张量，并以 `jax.jit(jax.vmap(...))` 求解整批 MPC。
- 显式按关节名映射 PhysX 的广度优先 DOF 顺序到 MPX 的 FL、FR、RL、RR，每腿 hip、thigh、calf 顺序；力矩使用相同映射写回。
- 四元数为 wxyz。基座和足端位置减去各环境原点。PhysX 的角速度从世界坐标旋转到机身坐标；线速度从基座质心换算至基座链接原点，再以世界坐标输入 MuJoCo 自由关节状态。PhysX 的质心速度约定见 [NVIDIA tensor API](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/108.0/extensions/runtime/source/omni.physics.tensors/docs/api/python.html)。
- 足端通过实测小腿刚体姿态和原 MJCF 中的接触点偏移计算；初始化时与 MuJoCo 正运动学对比，并核对所有环境的批次顺序。
- 物理与状态张量使用 GPU pipeline；隔离不同环境之间的碰撞，保留地面接触。默认关闭自碰撞，可通过 `--self-collision` 开启。
- SRBD 输出经过现有全身接口转换为关节力矩，物理子步施加与 `multi_env.py` 相同的 `tau - 3*dq` 阻尼，并按 MJCF 执行器范围限幅。

## 基准口径

默认 1024 环境，MPC 50Hz，物理 500Hz，每个控制步推进 10 个物理子步；预测时域 25 步、间隔 0.02s。每个环境独立随机命令，固定 seed=0。编译与预热单独计时；报告均值、中位数、P95、最大延迟、总吞吐量、基座高度、速度误差和曾跌倒环境比例。所有性能计时都同步 CUDA；总时间包含测量、数据转换、验证及可选渲染，不包含策略网络训练。

`mpc_solves_per_second` 是仅 MPC 接口吞吐量，包含状态获取、DLPack 及全身力矩接口。`control_env_steps_per_second` 是完整控制转换吞吐量；`physics_env_steps_per_second` 包含 10 倍物理子步，不能当成 RL 控制转换数。`real_time_factor=1` 表示每个环境的仿真速度等于真实时间；50Hz 的实时 MPC 预算为每批 20ms。

用户未指定 RL 的吞吐量门槛，`--target-env-steps-per-second` 默认 10,000 仅作可调整的评估目标。达到目标不等于验证了 RL 训练：仍需任务奖励、策略学习、随机化、单环境终止与异步重置。当前示例按整批 episode 重置，跌倒会记录而不自动移除，以免掩盖闭环稳定性问题。

## 本机 1024 环境实测结果

2026-11-16 完成：SRBD、1024 环境、500 个控制步、每环境仿真 10 秒，共 512,000 次 MPC 求解和 5,120,000 个物理环境子步。原始输出为 `artifacts/isaac_sim/benchmark_1024.json`，完整启动及运行日志为同名 `.log`。

| 项目 | 结果 |
| --- | ---: |
| 编译及 5 次预热 | 18.17 s |
| 正式运行墙钟时间，含 episode 重置及验证 | 32.81 s |
| 每批 MPC 平均 / P95 | 21.82 / 24.75 ms |
| 每控制步的 10 次物理推进平均 / P95 | 42.12 / 46.35 ms |
| 完整控制步平均 / P95 | 65.57 / 71.17 ms |
| 仅 MPC 吞吐量 | 46,919 环境求解/s |
| 完整控制转换吞吐量 | 15,605 环境步/s |
| 物理子步吞吐量 | 156,055 环境子步/s |
| 每环境实时系数 | 0.305x |
| 曾跌倒环境比例 | 0 / 1024 |
| 运行中基座高度范围 | 0.2675–0.3064 m |
| 平均 XY 速度跟踪误差 | 0.1302 m/s |
| 初始足端正运动学最大误差 | 约 6 μm |

采样吞吐量达到示例的 10,000 控制环境步/s 目标，1024 环境在本次 10 秒随机命令测试中保持稳定，因此可以继续用于接入 MPC + RL 的采样试验。按本次速度估算，采集 100 万次控制转换约需 64 秒，不含策略推理、梯度更新及额外训练逻辑。该结果只验证此硬件、配置及 seed 下的短时闭环与吞吐量，尚未验证完整 RL 训练收敛。

**不满足每批 50Hz 的实时要求**：单批 MPC 的 P95 为 24.75ms，超过 20ms 预算；完整控制周期约 65.57ms。批量离线 RL 采样与实时机器人控制应分别判断。

JAX 报告的分配峰值约 275 MiB，PyTorch 分配峰值约 10 MiB；这两项不包含 PhysX、渲染器、驱动及其他进程的全部显存，不能当作整卡峰值显存。测试期间没有显存不足或 PhysX 碰撞缓存溢出。大批量所需的 `foundLostAggregatePairsCapacity` 已显式增大，避免遗漏碰撞。

## 验证

`tests/test_isaac_bridge.py` 检查非零机身旋转、质心到链接原点的速度换算及 DLPack 共享存储；`tests/test_srbd_multi_env.py` 检查现有批量控制器接口。测试日志在 `artifacts/isaac_sim/`。

最终测试共 9 项，8 项通过；本次新增的 3 项接口测试与 3 项 SRBD 回归测试全部通过。另完成 Python 语法检查、启动器 shell 语法检查及 1024 环境端到端实测。

工作区原有的 `test_only_foot_spheres_generate_robot_contacts` 与当前模型不一致：它要求仅足端有碰撞，而当前 `go2_mjx.xml` 保留机身及腿部碰撞。该测试失败与本次新增 Isaac 接口无关；没有修改用户已有模型或该断言。
