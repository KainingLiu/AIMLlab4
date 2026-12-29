# LAB4 · 第 11 组代码复现

本地冻结版本对应 TensorJudge #210。上传的推理 ZIP 只含 `submission.py`。在此复现包里，`src/submission.py` 是导出产物，`src/decision.py`、`src/kitchen.py`、`src/partner.py`、`src/team.py` 和 `src/joint.py` 是便于阅读的分模块源码。正式推理仅导入 `collections` 和 `heapq`，参数已写入模块。

## 环境

训练和验收使用 Windows x64、Python 3.13.5、NumPy 2.5.5、JAX 和 jaxlib 0.6.2。硬件为 Intel Core Ultra 9 290HX Plus，24 个逻辑核，系统内存约 32 GiB。训练与评测都使用 CPU。JAX 仅供课程模拟器使用。以下命令在复现包解压后的根目录执行。保留原压缩包，在独立解压副本中复现，完整重训会改写该副本的结果文件。

```bash
uv venv --python 3.13.5 .venv
uv pip install -r requirements-simulator.txt
uv pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
```

使用 PowerShell 时通过 `.venv\Scripts\Activate.ps1` 激活，Linux / WSL2 下使用 `source .venv/bin/activate`。也可按 `README.txt` 使用 Conda。以下示例中的 python 均指向新环境。

## 用已保存的训练产物重建提交

```bash
python -B experiments/replicate.py
python -B experiments/replicate.py --official --workers 4
```

第一条从已保存的参数、公开地图搜索记录和策略表重建 `packages/repeat.zip`，校验提交文件摘要，并检查动作类型、重置、重排和批内独立性。第二条还会重新运行所有 180 个本地条件，对照逐回合订单。压缩库版本可能影响 ZIP 字节，首要核对解压后的 Python 文件。最初提交与模块的 SHA-256 均见 `packages/mix.json`。

## 从零训练

两个 C++17 工具仅用于离线搜索。原运行采用 MSVC 19.44 x64，优化等级 /O2，在 x64 Native Tools Command Prompt 中编译并运行。

```bat
cl /EHsc /nologo /std:c++17 /O2 /utf-8 experiments\search\beam.cpp /Fe:beam.exe
cl /EHsc /nologo /std:c++17 /O2 /utf-8 experiments\search\respond.cpp /Fe:respond.exe
python -B experiments/replicate.py --full --official --beam beam.exe --respond respond.exe --workers 8
```

也可在 Linux 上用 `g++ -std=c++17 -O2 experiments/search/beam.cpp -o beam` 和对应的 `respond.cpp` 编译，参数改为 `--beam ./beam --respond ./respond`。不同 STL 对同值排序及浮点运算的处理可能令宽度受限的搜索产生其他有效路径。严格重建提交时可直接使用保存的轨迹和表。脚本遇到模块摘要差异会停止，并在 `results/export_check.json` 中保留比较结果。

### 分步命令

运行 `replicate.py --full` 已涵盖核心训练和导出过程。下列命令给出实际的分阶段预算，也可单独执行。

```bash
python -B experiments/verify_model.py
python -B experiments/ablation/train.py --workers 12 --iterations 12 --population 12
python -B experiments/ablation/evaluate.py --workers 8
python -B experiments/search/build_plans.py --exe ./beam.exe --width 1200 --workers 5
python -B experiments/search/build_plans.py --exe ./beam.exe --width 4000 --start 1 --count 8 --workers 8
python -B experiments/search/build_plans.py --exe ./beam.exe --width 14800 --start 9 --count 21 --workers 7 --ids 1 2 3 4 5 6 7 8 9
python -B experiments/search/distill.py --exe ./respond.exe --workers 10 --episodes 900 --depth 80 --width 280 --mode 3 --policy 22 --out strong
python -B experiments/search/distill.py --exe ./respond.exe --workers 7 --episodes 1800 --depth 106 --width 900 --mode 3 --policy 11 --out wide
python -B experiments/freeze.py --tag repeat --source mixed --min-count 1 --seed 22
python -I -B experiments/check_zip.py repeat
python -B experiments/bench.py --tag repeat --out repeat_official --trace --workers 4 --official --styles self balanced patient delivery rule random
python -B experiments/bench.py --tag repeat --out repeat_novel --styles self balanced --episodes 4 --novel 12 --workers 6
```

## 方法与范围

### 计算成本

以下时间为首轮有效产物中各任务耗时的合计。任务并行执行，不能把合计值当作整次运行的墙钟时间。12 份 CEM 日志在独立目录复跑一遍，最慢任务用时约 229 秒。冻结包通过课程模拟器跑完 2,880 个本地回合用时约 134 秒，重新导出后的第二轮约 116 秒。

| 环节 | 工作量 | 单项任务计时之和 |
| --- | --- | --- |
| 交叉熵策略搜索 | 13,996,800 个联合环境步 | 1,531.46 秒 |
| 公开图联合规划 | 279 次搜索，16,744,435,904 次模型扩展 | 971.13 秒 |
| 响应表 strong | 7,200,000 个联合环境步 | 278.73 秒 |
| 响应表 wide | 14,400,000 个联合环境步 | 1,780.60 秒 |

保留用于冻结版本的训练任务共 35,596,800 个联合环境步。额外的调试、独立复跑、开发集评估及模型内前瞻扩展未计入此数。两份响应表是不同规划预算的候选，最终按公开布局与角色择优。

### 数据与方法

- 消融阶段冻结在 `experiments/ablation/`。回合策略由一个 16 维评分函数和搜索器共同决定。CEM 在对数参数空间采样，按完整回合交付量更新分布。训练只用公开地图、四张补充地图以及 balanced 队友或自协作。每次更新评价 6 对正负扰动，按总订单选出 3 个精英。初始尺度 0.64，均值更新权重 0.78，标准差更新权重 0.45，下限 0.12。
- A 开启队友动作预测，B 将交叉协作的深度与束宽从 9/4 改为 22/10，自协作宽度从 4 提到 14。训练集上的 18 回合固定探针每 3 轮运行一次，保留探针订单最高的检查点，同值取较晚轮。横轴统计候选、当前均值策略和探针实际走过的联合环境步。训练和本地对照用确定性转移模型。最终复测使用课程 Engine。
- `results/controls.jsonl` 中比较四配置 × 三种子，外加 AB 初始参数。对每个版本使用 20 图、3 种搭配（自协作和 delivery 双角色）、各 16 回合。这里的自协作由联合规划器直接执行，知道是自协作。交叉实验也明确指定本方角色。正式接口自行根据预测与观察的一致性切换模式，另有离线搜索和通道改动，两者指标分开报告。
- 最终主参数用 AB、种子 22。公开布局离线搜索枚举 279 次联合规划，筛选可复演的高订单路径。两组噪声队友训练覆盖各公开布局和角色，width 900 的平均训练订单比 width 280 高出 0.05 以上时采用前者。导出保留实际访问过的可见状态及其决策。布局键仅含可见地形，不含隐藏地图或队友编号。新布局直接在线规划。每个回合隔离保存动作、历史与进度。
- `results/mix_official/` 中有各条件逐回合订单、种子、加载和调用时间，`traces/` 保存每个条件的最弱回合，分别记录两方动作、动作后状态和订单。状态为两方位姿、两方手持物、两个锅状态、柜台物品。位姿编码为 4 × (y × 宽 + x) + 朝向，物品编码为 16 × 格号 + 物品号。只有一口锅时第二槽为 99。
- `results/mix_novel/` 记录 60 张生成地图的额外压力测试。运行时从五类地图各取连续 12 个地图种子，起点为 30000、30500、31000、31500、32000。压力测试用于发现与排除卡死，不能将其视作未接触过的独立测试集。
- `results/pilot_failure.txt` 是早期接力策略的反例。用 `python -B experiments/pilot/probe.py 18 6 8 1 full` 可重放。若未激活 PYTHONPATH，在 PowerShell 先运行 `$env:PYTHONPATH="src"`，Linux 使用 `export PYTHONPATH=src`。运行后可关闭当前终端。
- 未知布局、冻结教师策略和 OJ 测试种子均不在此包内。本地条件数和队友组成与正式榜单有差异，不能重建教师隐藏评测。
