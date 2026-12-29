# LAB4 · 多智能体协作强化学习

**3–4 人一组，2027 年 1 月 4 日 06:00 前完成全部提交。** 两名智能体在厨房里配合，每回合共 400 步。目标是交付更多订单，并验证换队友、换角色、换地图后还能否协作。

[官方题目 PDF](lab4.pdf) · [课程页](https://aiml.temaurinum.moe/labs/#lab4) · [开发包说明](README.txt) · [OJ 分组与榜单](https://oj.temaurinum.moe/lab4.html) · [Blackboard](https://bb.ustc.edu.cn/)

| 交到哪里 | 谁交 | 交什么 |
| --- | --- | --- |
| OJ | 已绑定的任一成员 | 一个推理 ZIP。根目录直接放 `submission.py`、所需权重和依赖模块，压缩前后均 ≤ 512 MiB，最多 2,000 个文件 |
| Blackboard | 小组代表一人 | 一份报告 PDF（建议正文 10–15 页，附录不限）和一个训练复现包。两者都要对应 OJ 榜单采用的最优提交 |

## 第 11 组 · OJ #210 有效

**120/120 个条件完成，综合平均订单 B = 11.415**，95% 区间 11.385–11.445。分项为同策略 14.167、陌生队友 9.804、新地图 11.080，评测耗时 776.474 秒。2026-12-28 23:53:53 榜单第 15 名，含参考队，后续可能变化。B 衡量每回合订单量。

2026-12-28 23:33:10，OJ 已受理[代码包](packages/LAB4-Team11-code.zip)。仅上传 [submission.py](src/submission.py)，其中包含冻结参数与策略数据。服务器所示 SHA-256 与本地一致。见[提交记录](results/oj210.json)和[选模记录](packages/mix.json)。

- [可读策略入口](src/decision.py) · [训练程序](experiments/ablation/train.py) · [离线搜索](experiments/search/beam.cpp) · [冻结导出](experiments/freeze.py)。
- [复现说明](REPRODUCE.md) · [本地复现包](packages/LAB4-Team11-reproduce.zip) · [独立复跑核对](results/export_check.json)。12 份训练产物独立重训一致，使用保存的搜索结果重建推理包字节相同，2,880 个开发回合的订单逐一相同。
- 报告草稿仅保存在本地。成员具体分工及交叉核验待小组据实补充。Blackboard 作业页显示 2027-01-11 06:00，课程页与题面为 2027-01-04 06:00，按较早时间准备。

## 四项任务与证据

| 任务 | 要做的实验 | 报告要保留的证据 |
| --- | --- | --- |
| 1 · 基准（第 4 页） | 在相同条件下比较随机、规则和本组强化学习策略。至少 3 个独立训练种子 | 从训练、导出到重载评估的命令与模型摘要。横轴用联合环境步数，画原始订单曲线和种子间波动。另做一项独立核验，如导出前后动作概率一致 |
| 2 · 改进（第 4 页） | 提出两个可验证假设，做基准、仅 A、仅 B、A+B 四组对照。主要结论至少覆盖 3 个训练种子 | 说清针对的失败现象、控制变量、支持或否定假设的证据、两项改动是否冲突。保留失败实验。若无法组合，分别做完整对照并解释原因 |
| 3 · 泛化（第 5 页） | 至少 3 种开发队友，各测角色 0 和 1。五类地图每类至少留出 2 张未参与训练的地图，对比已知与新地图 | 记录训练与验证划分、地图种子、双角色矩阵、各类地图结果。主要条件建议各跑至少 16 回合，报均值、波动与零订单比例。做一次压力检查，保存最弱条件的配置或轨迹，用具体状态和动作分析失败与修正 |
| 4 · 冻结（第 5、7 页） | 根据开发集选定代码和权重，记录摘要。用新进程加载实际打包的文件，复测双角色 | 串起配置、日志、模型和 OJ 编号。记录环境、硬件、训练步数、实际用时与推理耗时，写清各成员贡献、交叉核验、引用和 AI 用途 |

## 实验记录

[本地测分与 OJ #210 对照](本地测分.md)

- [训练记录.csv](训练记录.csv) 含 4 种配置 × 3 个种子的 12 份日志索引。A 使用队友动作预测，B 增加规划预算。[同条件对照](results/comparison.csv)平均订单从 7.870 增至 10.898。同架构下 A+B 训练前后从 10.638 到 10.898。
- [地图划分.csv](地图划分.csv) 含去重后的 14 张训练图与 10 张留出图。生成种子 1000 和公开图 known-open 一致。另有 60 张图的[通道压力测试](results/mix_novel/summary.json)。
- [评估记录.csv](评估记录.csv) 包括双角色矩阵、三种开发队友、随机及规则基准和失败轨迹。[课程模拟器本地评估](results/mix_official/summary.json)分别得到自协作 14.167、交叉协作 11.848、新图迁移 10.976，本地分层加权 12.261。本地使用三种公开规则队友。正式陌生队友分项低于本地 2.044 单，推测与队友组成差异有关，具体原因无法从榜单确认。

## 运行顺序

在 Linux 或 WSL2 下克隆仓库并进入项目目录。首次安装按[环境文件](environment.yml)和指定版本运行。

```bash
git clone https://github.com/KainingLiu/AIMLlab4.git
cd AIMLlab4
conda env create -f environment.yml
conda activate ai3002-lab4
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
python -c "import jax; print(jax.devices())"
mkdir -p results
python src/dev_run.py --map cramped_room --policy greedy --partner greedy --episodes 4 --output results/check.json
python src/dev_run.py --map generated:handoff --seed 73 --policy greedy --partner self --episodes 4 --output results/check-map.json
```

复测当前冻结的 `Agent` 时，先做同条件基准和双角色测试，再测留出地图。每次换模型请更换输出目录，避免覆盖记录。

```bash
for policy in random greedy submission; do
  python src/dev_run.py --map cramped_room --seed 42 --policy "$policy" --partner self --episodes 16 --output "results/$policy.json"
done
for role in 0 1; do
  python src/dev_run.py --map cramped_room --seed 42 --policy submission --partner greedy --role "$role" --episodes 16 --output "results/role$role.json"
done
python src/dev_run.py --map generated:handoff --seed 1320 --policy submission --partner self --episodes 16 --output results/handoff-1320.json
```

**读结果时留意三点**

1. [dev_run.py](src/dev_run.py) 只做评估。输出的 `soups` 是逐回合订单，团队奖励只计一次。若训练使用额外奖励，另存原始订单。脚本的 `wall_seconds` 包括初始化和模拟，推理耗时需单独测量。
2. `--partner greedy` 默认只调用 `balanced`。测另两种风格时，在自己的评估脚本中调用 [policy_lib.py](src/policy_lib.py) 的 `greedy(obs, role, rng, style="delivery")` 或传入 `style="patient"`。标出各队友是否参与训练。
3. 对生成地图，`--seed` 同时决定布局和回合种子起点。比较同一张图时固定该参数。若只想换回合随机性，在评估脚本中分别设置地图种子和 `env_seeds`。

## 排名与提交前检查

**综合平均订单 B =（2 × 同策略协作 + 3 × 陌生队友协作 + 2 × 新地图迁移）÷ 7。** 陌生队友权重最高。官方在 20 张地图上评测 120 个条件，每条件 16 回合。分项按角色、队友、地图和类别分层平均，新地图内自协作与陌生队友各占一半。直接平均 120 个条件会改变权重。排名用 B 的点估计，报告另行审阅。

- [x] **接口**　冻结参数嵌入代码，无外部权重文件。按角色和回合重置记忆。每条观测返回一个 Python 整数，按顺序组成列表。0 上、1 下、2 右、3 左、4 等待、5 交互。地图尺寸可变，坐标为 (x, y)，数组按 [y, x] 访问。
- [x] **推理**　冻结模块仅使用 Python 标准库。OJ 环境无 JAX、无网络、目录只读，1 CPU、2 GiB 内存。加载初始化 ≤ 30 秒，单批 ≤ 5 秒，单条件累计推理 ≤ 120 秒，完整评测 ≤ 30 分钟。
- [x] **OJ**　全组每天共 2 次，零点重置。产生正式编号才计次，已受理后程序错误或超时也占额度。保留 B 最高的一整份有效提交，同值取较早者。记下榜单实际采用的编号和对应权重。
- [ ] **Blackboard**　报告首页写组号、全员姓名和学号，正文写最优提交编号，末尾写分工与核验。复现包放训练及评估脚本、环境说明、配置和关键日志，剔除缓存及多余中间权重。

资料核对于 2026-12-28。官方文件取自[学生仓库 da195c3](https://github.com/Intelligent114/ALML_public/tree/da195c387fc8b107b9f8ab6a32ca5bf935d23089/LABs/LAB4)，与[课程开发包](https://aiml.temaurinum.moe/assets/files/alml-public/labs/lab4-starter.zip)逐文件核对。另有[题面纯文本](lab4.txt)和[LaTeX 源文件](lab4.tex)供检索。
