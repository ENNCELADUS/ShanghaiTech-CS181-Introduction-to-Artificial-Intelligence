## DQN：

* 核心在于它的  **`State representation` (状态表示)** 。我们将一个 9x9 大小的棋盘转换成一个 `(9, 9, 1)` 的 `tensor` (张量)，让神经网络能够理解。
  * 具体来说，每种类型的格子都有一个标准化的数值：
    * 未揭开的 (`Unrevealed`) 格子，原始值是 'U'，标准化后是 `-0.125`。
    * 空白 (`Empty`) 格子，表示周围没有雷，原始值是 0，标准化后是 `0.0`。
    * 数字 (1-8) 格子，表示周围雷的数量，原始值是 1到8，标准化后是 `0.125` 到 `1.0`。
    * 已揭开的雷 (`Mine (revealed)`)，原始值是 'B'，标准化后是 `-0.25`。
* 我们的网络架构采用了7个 `Conv2D` 层and  `3x3` 大小的 `kernel` (卷积核)。
* 为了平衡探索和利用，我们的  **`Exploration rate` (探索率)，也就是 ε (epsilon)** ，会随着训练时间的增加而衰减。这意味着AI在训练初期会更多地尝试随机走法，后期则更倾向于选择它认为最优的走法。

---

## DQN

我们的 `Hybrid` 方法通过引入明确的逻辑推理模块，并在 `DQN` 的状态表示和网络结构上进行了增强，旨在实现比纯 `DQN` 方法更优的性能和更智能的决策。


与完全依赖 `DQN` 进行决策的 `Pure DQN Method` (纯DQN方法) 不同，我们的 `Hybrid` 方法采用了一种**分层决策**的原则。这意味着，我们会首先咨询一个增强的 `Logic AI` (逻辑AI) 来做判断。只有当 `Logic AI` 无法给出明确的指令时，`DQN` 才会作为后备方案介入。

在**决策流程**方面，`Hybrid` 方法遵循一个清晰的顺序：

1. 首先，`Logic AI` 会尝试执行一个 `safe move` (安全移动)。
2. 如果找不到绝对安全的移动，`Constraint Programming (CP)` (约束编程) 和 `Bayesian Probability Inference` (贝叶斯概率推理) 会尝试根据概率进行移动，这个概率会受到一个叫做 `logic_weight` 的参数影响。
3. 再之后，`Logic AI` 可能会进行一次 `smart random move` (智能随机移动)。
4. 最后，如果以上逻辑步骤都无法确定行动，我们的 `Enhanced DQN` (增强DQN) 才会介入，选择最终的行动。

一个非常关键的区别在于  **`State Representation` (状态表示)** 。纯 `DQN` 方法通常使用一个单通道的2D网格来表示棋盘。但是，在我们的 `Hybrid` 方法中，我们采用了一个包含5个通道的增强状态 (`5-channel enhanced state`)。
具体来说，这些 **`State Channels` (状态通道)** 包括：

* 通道0：依然是基础的游戏状态，就像纯 `DQN` 那样，包含 `Unrevealed` (未揭开)、`Empty` (空白)、`Number` (数字) 和 `Mine` (雷) 的信息。
* 通道1：由 `Logic AI` 识别出的已知雷区 (`Known Mines`)。
* 通道2：由 `Logic AI` 识别出的已知安全区 (`Known Safes`)。
* 通道3：一个 `Uncertainty Map` (不确定性地图)，表示对格子预测的置信度。
* 通道4：一个 `Probability Map` (概率地图)，是 `Logic AI` 对每个格子是雷的概率估计。

这种更丰富的状态表示，自然也要求我们的 **`Network Architecture` (网络架构)** 做出相应调整。纯 `DQN` 通常是单流的卷积层。而在 `Hybrid` 方法中，我们使用了针对基础状态和逻辑特征的 **双流处理 (`Dual-stream processing`)** 。

* 其中，`Base State Stream` (基础状态流) 依然采用7个 `Conv2D` 层（通常是64个 `filters` 和 `3x3 kernel`）来处理通道0的基础游戏信息。
* 新增的 `Logic Features Stream` (逻辑特征流) 则使用3个 `Conv2D` 层（比如32个 `filters` 和 `3x3 kernel`）来专门处理由 `Logic AI` 产生的额外4个通道的特征信息。
* 最后，这两个流的输出会通过 `Feature Fusion` (特征融合) 的方式被 `concatenate` (连接) 起来，并由一个最终的 `Conv2D` 层处理，以产生决策所需的Q值。
