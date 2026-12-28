# Sokoban Transformer

**简体中文** · [English](README.en.md)

这个循环 Transformer 解出了 Boxoban 基准中 Unfiltered Test 和 Hard 的全部 **4,332 道 Sokoban（推箱子）题**。
模型的 **38,651 个参数**由手写公式生成，无需训练。
它直接读取 10 × 10 字符棋盘，输出完整的上下左右动作序列。

A hand-written recurrent Transformer solved all 1,000 Boxoban Unfiltered Test
and 3,332 Hard levels with the same frozen weights. Every move is archived.
See the [architecture and numerical argument](METHOD.md),
[evaluation protocol](PROTOCOL.md) and [timing log](RUNLOG.md).

## 首轮成绩

| 顺序 | 官方题集 | 通过 | 合法动作 | 推箱次数 | 评测墙钟时间 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | [Unfiltered Test](results/test.json) | 1,000 / 1,000 | 31,986 | 12,957 | 26.1769 s |
| 2 | [Hard](results/hard.json) | 3,332 / 3,332 | 189,474 | 61,518 | 40.5600 s |
| | **总计** | **4,332 / 4,332** | **221,460** | **74,475** | **66.7369 s** |

[Test 逐题记录](results/test.jsonl) · [Hard 逐题记录](results/hard.jsonl)
· [查看重复检查与分位数](results/audit.json)

每关只运行一次。模型必须输出逐格动作并正常结束。撞墙、非法推动、未覆盖所有目标、
超出预算或缺少 EOS 都算失败。两套独立实现从原始地图逐步回放，全数通过。
评分只要求合法通关，没有用外部最优解做对照。开发用的 2,000 题单独记录，
不计入正式成绩。四组棋盘连同旋转、镜像一起检查，也没有重复。

## 从哪里开始看

- [构造权重](build_model.py) 中写明了注意力、ReLU 和状态转移的每个公式。
  [矩阵生成器](layers.py) 把它们展开成固定的稠密矩阵。构造过程不读题库、
  现成权重或逐题答案，也没有训练、拟合或参数搜索。
- [NumPy 推理](net.py) 可以独立运行。它用完整的 softmax 读取所有历史行。
  [C++ 后端](indexed.hpp) 把这组权重特有的两类注意力加速为数组和哈希索引。
  **正式计时用的是索引版**。哈希表在这里起到已访问状态查询的作用。
  哪些键有效、如何扩展状态、何时回溯和输出什么动作由网络计算。
- [首轮验分](check.py) 和 [独立复核](verify.py) 只在输出后检查动作。
  没有用外部求解器生成、修补或筛选解答。

## 先验分，再复现

### 只核对已保存的 4,332 份答案

Python 3.10 及以上即可。下面两条命令只用标准库，无需编译或运行模型。

```sh
python3 fetch_levels.py
python3 verify.py test hard
```

下载脚本只取官方仓库中已锁定的七个文件。每个文件都按
[levels.lock](levels.lock) 检查 Git 对象 ID。也可以把指定版本的
Boxoban 数据放到 `levels/` 下。运行 `python3 audit.py --include-dev`
可额外复核开发集、棋盘重合、汇总统计和缓存行数。

### 从公式生成权重并跑一张小棋盘

推荐 Python 3.12、NumPy 2.4.6、C++17 编译器。原始实验环境为 macOS arm64。
在项目根目录执行以下命令。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python build_model.py
python solve.py --dense
python compile_net.py
python solve.py
python -m unittest -v
```

两次示例运行应当都输出 `RRDLLRRRU`，共 1,120 次解码迭代、9 步移动、3 次推动。
`python solve.py --file board.txt` 可处理自备的 10 行棋盘，保留空格，
四周需封墙，有一个玩家、四个箱子和四个目标。完整 softmax 的计算量随步数平方增长，
所以示例的 `--dense` 默认只跑 2,000 步，可用 `--limit` 修改。

### 按原顺序从头评测

```sh
python evaluate.py test --workers 4 --out runs/reproduction
python evaluate.py hard --workers 4 --out runs/reproduction
python verify.py test hard --out runs/reproduction
python audit.py --out runs/reproduction --match-archive
```

每道题的步数预算为 32,000,000，包含扫描、搜索、回溯和输出。
已有结果不会被覆盖。再运行时请指定新的目录。内存有限时可将 `--workers` 调为 1。
逐题耗时随机器而变，所以复现时应比较动作、终止符和步数，另行记录时间。

### 对照完整注意力

```sh
python compare.py
python compare_extra.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python compare_long.py
```

正式评测前在手工样例和开发集上逐项比较了 21,700 行隐藏状态，
另抽查了 20 个长历史上的单步转移。详见[第一组记录](results/equivalence.json)和
[第二组记录](results/equivalence_extra.json)。最后一条命令是评测后追加的长轨迹检查，
需要几分钟或更久。它保留每个历史键值，完整计算 softmax。
[两道开发题](results/equivalence_long.json)分别跑完 42,298 步和 181,938 步，
直至 EOS 的 6,727,080 个解码状态标量全部相等。
正式题集没有再用全量稠密注意力重跑。

## 时间与代价

从本次任务开始到首次导出权重用时 **6 分 49 秒**，到冻结推理与验分代码用时
**12 分 37 秒**，到两轮首测全部结束约 **13 分 49 秒**。这些时间包含本次数据准备
与开发检查，未计入此前阅读相关工作的时间和后续整理、追加核对及上传。
评测用 4 个 CPU 工作进程，表内耗时包含首轮验分。

| 逐题指标 | Unfiltered Test | Hard |
| --- | ---: | ---: |
| 动作数中位数 | 30 | 55 |
| 推动数中位数 | 12 | 18 |
| 解码迭代数中位数 | 157,388 | 106,090 |
| 解码迭代数第 99 百分位 | 4,366,569 | 2,207,830 |
| 最多解码迭代 | 11,394,162 | 9,465,361 |
| 最多有效状态键 | 3,056,529 | 2,449,062 |

Hard 的典型解更长，模型在 Hard 上的典型迭代次数却更少。按首轮记录截断，
如果每题上限为 100 万步，Test 通过 891 题，Hard 通过 3,156 题。
小参数量并不保证低计算量。两轮共执行 **1,297,690,231** 次解码迭代，
每道题都要维护随搜索增长的历史缓存。这里的结果限于这两组固定规格的题目。

## 可追溯性

| 阶段 | 本地 Git 提交 |
| --- | --- |
| 写下规则、文件校验值和预算 | [f26c97e](https://github.com/aflicuried/sokoban-transformer/commit/f26c97ec3b270dc57f129f37b07cba4b9487e902) |
| 首次提交权重和 NumPy 实现 | [11a04e3](https://github.com/aflicuried/sokoban-transformer/commit/11a04e321eec86b061ff4589005236319f1a0b50) |
| 冻结模型、后端及验分程序 | [d9d3bfa](https://github.com/aflicuried/sokoban-transformer/commit/d9d3bfa9b8048010d946641cc1c0e2bcb8e2ba35) |
| 保存 Test 结果 | [215fead](https://github.com/aflicuried/sokoban-transformer/commit/215feaddb6e63fd1ff22dbcb38299f029a1bb920) |
| 保存 Hard 结果 | [b191b59](https://github.com/aflicuried/sokoban-transformer/commit/b191b59954e0465a0502f038d8fd16309c8e303b) |

权重文件 SHA-256 为 `7de01ec2776132eca729e056545950eb0851755b58baa3fd67db258ddf1fb736`。
时间线由本地日志和提交记录支持，评测结束后统一上传。原始协议中上游提交号的笔误见
[勘误](RUNLOG.md#revision-erratum)，七个数据文件的校验值始终未变。

## 来源与致谢

- 数据来自 Arthur Guez 等人的 [Boxoban levels (2018)](https://github.com/google-deepmind/boxoban-levels/tree/78011d8c86ad423bfb2e1005012393b4c3c24409)。
  本仓库不包含原题文件。[上游建议的引用格式](https://github.com/google-deepmind/boxoban-levels#bibtex)。
- 这次独立实验由 GPT 在 Codex 中完成。设计动机来自此前对
  [Looped Weight-Space Programming](https://arxiv.org/abs/2612.41432) 的讨论。
  手写权重、架构、数据集和评测口径都针对本次任务。不能用这些时间和分数直接比较不同大模型的能力。
