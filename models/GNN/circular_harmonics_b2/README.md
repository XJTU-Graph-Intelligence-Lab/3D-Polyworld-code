# B2：M=2 二维圆谐 GeometryAwareGraphTransformer

本目录实现 `SPHERE_2D_ANALYSIS_DESIGN.md` 中的 B2。默认 `mmax=2`，显式维护一阶、二阶方向状态。原模型保持不变；主工厂现支持通过 `gnn.implementation` 显式选择 B2，未指定该字段的原配置继续使用原模型。

## 文件与运行

| 文件 | 用途 |
| --- | --- |
| `model.py` | 圆谐编码、分频率归一化/投影、消息传递、边更新、读出及模型包装 |
| `__init__.py` | 导出 B2 模型及核心模块 |
| `build_gnn.py` | 可选 B2 工厂；识别原有两种几何 GNN 类型，侧面模型仍转交原工厂 |
| `test_b2.py` | 编码、等变性、梯度、完整接口和 checkpoint 测试 |

在 `3D_Polyworld_release` 下运行：

```bash
python -m pytest models/GNN/circular_harmonics_b2/test_b2.py -q
```

依赖与原实现相同：PyTorch、PyG、torch_scatter、SciPy；测试额外使用 pytest。本实现不是自包含的替代工程，而是复用同一项目中的图构建、径向展开、邻居嵌入和沿边图像采样代码。

## 直接使用

原配置对象可直接传入，未指定 `mmax` 时默认是 2：

```python
from models.GNN.circular_harmonics_b2 import GeometryAwareGraphTransformer

# cfg 为原 gnn 配置，包含 graph_transformer_params 和 output_params。
model = GeometryAwareGraphTransformer(cfg)
desc, offset = model(feat, graph, feature_map, paddings)
desc, edge_state, edge_index = model.forward_with_edges(
    feat, graph, feature_map, paddings
)
```

也可以使用本目录工厂：

```python
from models.GNN.circular_harmonics_b2.build_gnn import build_gnn

model = build_gnn(cfg)
```

外层接口与原实现一致：`feat: [B,C,N]`、`graph: [B,N,2]`、`feature_map: [B,C,H,W]`、`paddings: [B,N]`，其中 `True` 为有效节点，坐标继续使用原来的归一化图像坐标。`forward` 返回 `([B,C,N], None)`；`forward_with_edges` 返回描述子、`[E,C]` 边状态和展平节点编号的 `[2,E]` 边索引。

现有主工厂已接入选择字段；无需替换全局导入。在 `model.gnn` 内设置 `implementation: circular_harmonics_b2` 即可。保留 `geometry_aware_graph_transformer` 或 `edge_augmented_geometry_aware_graph_transformer` 类型字符串，避免上层推理器按类型分支时丢失图像特征/掩码输入。

配置片段（合并到现有 gnn 配置，其他字段保留）：

```yaml
implementation: circular_harmonics_b2
graph_transformer_params:
  mmax: 2
  eps_dir: 1.0e-8
  vecnorm_type: rms
output_params:
  hidden_channels: 64
```

`output_params.mmax` 默认继承表示模型；若显式指定，必须一致。支持 `mmax=1` 作为同结构的一阶对照，但由于读出和投影已重构，它不是原模型逐参数、逐数值兼容的重现。

顶部多边形训练配置为 `training/configs/train_roof_anchored_topology_bonai_b2.yaml`，启动脚本为 `training/scripts/train_roof_anchored_topology_b2.sh`。先设置配置内的 BONAI 标注、`cache_path` 和 roof detector 权重路径，再运行脚本。`--dry-run` 仅解析配置和打印命令；默认不会加载旧完整拓扑模型。

## 相对原实现的变动

| 项目 | 原实现 | B2 |
| --- | --- | --- |
| 方向输入 | `[E,2]` 单位方向 | `[E,2,2]`，分别为 `[ux,uy]`、`[ux²−uy²,2uxuy]` |
| 节点方向状态 | `[N,2,C]` | `[N,M,2,C]`，默认 `M=2` |
| 通道投影 | 单组无偏置 Linear | 各频率独立无偏置 Linear，同组两个方向共享权重 |
| 消息门控 | 两组 C 通道系数 | 每阶独立的传播/方向注入系数，以及残差门控 |
| 标量几何反馈 | 对二维轴做内积 | 各阶分别内积，拼接 `[N,M*C]` 后无偏置投影到 C |
| 拒斥投影 | 物理二维边方向 | 每阶在其各自二维表示空间中拒斥 |
| 几何边更新 | 单组拒斥后内积 | 各阶拒斥后内积，拼接并投影后进入原门控残差公式 |
| 归一化 | 单个方向组 | 每频率独立 RMS/max-min；可学习权重 `[M,C]` |
| 标量读出 | 一个向量范数 | 每阶范数分别输入 MLP，方向状态逐阶门控 |
| 反向编码 | `-direction` | 奇数阶变号、偶数阶不变，即 `[-H1,+H2]` |
| 零方向 | 加 epsilon 归一化 | 长度 `≤eps_dir` 时所有阶明确为零 |

旋转 `α` 后，一阶按 `R(α)`、二阶按 `R(2α)` 变换。不同阶方向不直接相加或线性混合；它们通过标量不变量交流。未实现一般张量积耦合。

### 消息与读出

每阶消息采用：

```text
message_V[m] = V_j[m] * s1[m] + H_m(direction) * s2[m]
dV[m] = projected_V3[m] * residual_gate[m] + sum_j(message_V[m])
vec_dot = Linear(concat_m(sum_direction(V1[m] * V2[m])))
dx = vec_dot * scalar_gate + scalar_bias
```

读出对每阶独立做无偏置通道投影，计算其二维范数并拼接到标量节点特征；MLP 同时产生新标量和各阶方向门控。保留原来的两层 gated readout 及零系数梯度连接。

### 保持的计算与派生模式

- 沿用原图搜索、候选边、RBF、邻居嵌入、视觉边采样、节点对边更新、`edge_update_scale`、最后一层不更新边的策略。
- 沿用原注意力中乘原始边长的计算，没有同时改成 cutoff、softmax 或其他注意力机制。
- `vertex_type="None"` 和 `"Edge"` 使用同一基础公式，符合原文件中两种实现的关系。
- `vertex_type="Node"` 额外计算逐阶节点内拒斥内积。本版保留原有 `t1/t2` 都基于 `vec_i` 的语义，没有顺带改成端点间内积。
- 几何边更新仍使用本层输入的归一化方向状态；第一层初始状态为零，因此第一层该几何项为零，方向消息在本层建立方向状态。

### 额外的局部适配

- 新版 `PlanarDistance` 始终先构造带自环的 padding 图，再按 `add_loop` 一致过滤消息边和有效采样掩码，避免原 helper 在 `add_loop=False` 时索引与掩码长度不一致。默认 `add_loop=True` 时沿用原图构建结果。
- RMS 使用先 clamp 平方范数再 sqrt 的方式，避免全零状态的 sqrt 反向问题；半精度方向编码和归一化在 float32 中累计，再返回原 dtype。
- 状态初始化继承输入特征的 dtype/device，不再默认创建 float32 方向状态。

## 权重、适用范围和验证

**B2 需要重新训练，不能直接加载完整旧 GNN checkpoint。** 方向投影、门控、几何内积投影和读出均有新参数/形状。PyTorch 的 `strict=False` 也不会自动忽略同名参数的形状不匹配。此版本没有提供隐式旧权重迁移；项目其他部分（例如视觉骨干）的权重可按原流程独立使用。B2 自身的 `state_dict` 保存与严格加载已测试。

测试环境：CPU，PyTorch `2.5.1+cu124`、PyG `2.6.1`。验证覆盖：

- `M=1/2` 编码旋转规律、反向奇偶性、零位移/极短边及梯度。
- RMS/max-min/none 的零状态有限梯度，float32/bfloat16 dtype，以及分频率归一化等变性。
- `None/Edge/Node` 模式，`M=1/2` 两层几何消息与读出的旋转/反射性质，节点与边状态及所有参数的有限梯度。
- 完整模型的多图 batch、不等有效节点数、重合坐标、自环开关、输出形状、掩码隔离、反向传播和 B2 checkpoint 严格加载。
- 主工厂根据新训练配置选择 B2，原训练配置继续选择原模型。

这些测试验证几何分支和接口正确性，不表示任务精度已经提高。未运行训练、GPU 或端到端图像旋转评测。视觉骨干、取整采样及候选图离散选择仍沿用原实现，不据此宣称完整系统严格等变。原采样路径要求传入有效节点掩码，且每张图至少有一个有效节点；空图支持未在本次扩展。
