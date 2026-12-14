# 强化学习练习 · 从一张 Q 表开始

一个 4 × 3 的迷宫，四种动作。机器人到达目标得 1 分，碰到障碍扣 1 分，其他格子不计分。它怎样从一次次尝试中，学会在同一个位置选不同方向？

建议先看 [car_qlearning](car_qlearning/)。名字里有「car」，这个目录实际运行的是迷宫。每个位置占表格的一行，每个方向占一列；机器人走一步，就用刚收到的奖励和下一步可能取得的最好成绩，修正当前这个格子里的分数。

## 不开图形窗口：先做三个小测试

在仓库根目录打开终端，使用独立的 Python 3 环境。这里只需 NumPy 和 pandas，不需要 GPU、TensorFlow 或 Tk 窗口。

```bash
python -m pip install numpy pandas
python -m unittest discover -s car_qlearning -p "test_q_learning.py"
```

正常时末尾显示 `Ran 3 tests` 和 `OK`。这三个例子分别检查：

- 第一次到达某个位置时，所有方向的分数从零开始。
- 再次到达时，之前学到的分数还在；到达终点只计这一步的奖励。
- 还没结束时，下一步能拿到的最好成绩会按折扣计入当前分数。

## 有图形桌面：观察 100 个回合

先用 `python -m tkinter` 确认能打开测试窗口，再关闭它。在仓库根目录执行：

```bash
python car_qlearning/play.py
```

[主循环](car_qlearning/play.py)会重置迷宫、选择动作、获得奖励，再更新 Q 表。窗口显示移动过程，终端打印每回合的步数和 Q 表。动作带随机性，单个回合变长不代表算法退步。对照阅读：[环境与奖励](car_qlearning/env.py) · [选动作和更新分数](car_qlearning/q_learning.py)。

## 其他练习

| 目录 | 内容 | 阅读前要知道 |
| --- | --- | --- |
| [DQN_Maze](DQN_Maze/) | 用神经网络估计各个动作的分数 | [旧版实现](DQN_Maze/deep_q_learning.py)使用 TensorFlow 1.x 风格的 `Session` 和 `placeholder`，还存在 `stop_gardient` 拼写问题，不能按上面的环境直接运行。 |
| [excises](excises/) | 图像分类等基础练习 | [main.py](excises/main.py)使用 PyTorch 和 torchvision，会请求下载 CIFAR-10。 |
| [mooc_lstm_music](mooc_lstm_music/) | MIDI 音符处理和 LSTM 练习 | 依赖 Keras、TensorFlow、music21 等。部分脚本读取序列化文件，只加载来源可信的内容。 |

各目录是独立练习，依赖不统一。上面的三个测试只覆盖表格法，不代表其他目录、图形窗口或历史训练结果已验证。仓库未附统一许可文件；如需再发布代码、数据或音乐素材，请先分别确认授权。
