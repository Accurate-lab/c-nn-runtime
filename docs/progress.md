# 开发进度

实际日期：2026-12-27（本地）。计划里程碑见方案 v2；只记录已发生的事实。

| 里程碑 | 状态 | 证据 |
|---|---|---|
| M0 立项、归档、VS2026 构建骨架 | 已完成 | 归档提交 `493646b`；原始源码 blob 与磁盘 SHA-256 一致；VS2026 Release x64 构建通过 |
| M1 Arena | 已完成 | `feat/arena` → `v0.1.0`；`test_arena` 4 组断言通过 |
| M2 ABI/注册表/DLL | 已完成 | `feat/abi-registry` → `v0.2.0`；`fc.dll`/`relu.dll` 加载，registry 正常/异常路径通过 |
| M3 FC/ReLU 图、反向、XOR | 已完成（RAII 外观提前交付） | `feat/xor-mlp` → `v0.3.0`；6/6 CTest 通过；XOR loss 0.765881→0.002392，预测 `[0,1,1,0]` = 标签，4/4 |
| M4 Adam、权重存取、C++20 外观 | 部分完成 | C++20 `Runtime/Graph` RAII 与 `sgd_step` 已通过 `cpp_facade_xor`；Adam、正式权重文件尚未实现 |
| M5+ CNN 算子、对齐、训练 | 未开始 | — |

## v0.3.0 验证环境与结果

- 日期：2026-12-27 晚间。
- CMake：`4.3.1-msvc1`，`-G "Visual Studio 18 2026" -A x64`。
- 编译器：MSVC `14.51.36231`，Release，`/MD`，C99 核心和 DLL，C++20 外观。
- 构建：`cmake --build build --config Release --parallel 1`，退出码 0，最终一次增量编译无编译错误。
- CTest：`arena`、`registry`、`grad_check`、`graph`、`xor_training`、`cpp_facade_xor` 共 6/6 通过，总时间 0.06 秒。
- 梯度校验：FC 的权重/偏置解析梯度与中心有限差分一致；ReLU backward 正确；Softmax-CE logits 梯度有限差分一致且极端 logits `[1000,-1000,0]` 数值稳定。
- 两个 XOR 示例均退出码 0，预测 `[0,1,1,0]`，与标签完全一致。
- 尚未做：Adam、通用权重序列化、conv2d/maxpool2d/flatten/dropout、PyTorch 对齐、完整 CNN 训练。

## v0.3.1：VS2026 Ctrl+F5 工作目录修复

- 现象：在 VS2026 直接运行 `mlp_xor_cpp` 报 `nn_runtime_load failed (code -8)`；-8 是 `NN_ERR_IO`，即当前目录找不到默认 `registry.json`。
- 原因：命令行/CTest 在 `build/bin` 运行，但生成的 VS 调试配置默认工作目录不是该目录。
- 修复：在 `CMakeLists.txt` 为 `mlp_xor`、`mlp_xor_cpp` 设置 `VS_DEBUGGER_WORKING_DIRECTORY=$<TARGET_FILE_DIR:...>`；重新生成后 `.vcxproj` 的 Release x64 `LocalDebuggerWorkingDirectory` 指向 `build/bin`。
- 复验：从 `build/bin` 不带参数运行 C++ 示例，退出码 0、输出 `correct=4/4 nodes=3`；纯 C 示例退出码 0；CTest 6/6 通过。标签 `v0.3.1`。

## v0.4.0：Adam 和权重文件完成

实际完成日期：2026-12-27 晚间；工具链仍为 VS2026 Release x64。

### Adam（分支 `feat/adam`，标签 `v0.4.0-adam`）

- `nn_adam_t` 对冻结图中每个唯一参数的每个元素分别保存 `exp_avg`、`exp_avg_sq`；首个参数位于 FC 节点，两个 FC 实例各自有状态。
- 默认配置与 PyTorch 对齐：lr=0.001、β1=0.9、β2=0.999、eps=1e-7；无 weight decay。按 `t=1,2,3...` 做偏差修正，`pow`/`sqrt` 中间计算用 double，矩估计存 float。
- `test_adam`：手工给定的 6 个参数、3 步梯度，逐元素与 torch 2.7.1+cpu `torch.optim.Adam` 对比，容差 `2e-7`，通过。非法 epsilon 返回 `NN_ERR_INVALID_ARGUMENT`；未冻结创建返回 `NN_ERR_NOT_FROZEN`。
- `mlp_xor_cpp registry.json adam`：C++ `cnn::Adam(graph, 0.01f)`，4000 步后 loss=8.71332e-05、预测 `0,1,1,0`、4/4，退出码 0。
- C++ 外观新增 `cnn::Adam`，禁止拷贝、可移动、析构自动释放；原 SGD 路径保留，回归通过。

### 权重存取（分支 `feat/checkpoint`）

- 新 API：`nn_checkpoint_save/load`，C++ 外观 `cnn::save_checkpoint/load_checkpoint`。
- `.nnckpt` 格式：8字节 magic `NNCHKPT1`；u32 version=1；u32 tensor count；每个张量含 u32 name长度、ASCII名 `node{节点号}.{weight/bias}`、u32 rank、各维 u32、u32 元素数、float 的 little-endian IEEE754 位模式。参数按图节点顺序输出，共享上下文只导出一次。
- 加载先验证 magic/version/数量/名称/rank/各维度/元素数，新的值先放临时缓冲，全部通过后才统一覆盖参数；错误不会只改一半模型。
- `test_checkpoint`：3→2 FC 保存→清零权重→加载→权重逐字节恢复、重新前向输出逐字节等于原输出；未冻结保存返回 NOT_FROZEN；缺文件 IO；坏 magic PARSE；将 3→2 权重加载到 3→3 图返回 SHAPE 且目标权重不被修改。测试文件 106 字节。

### 当前验证汇总

- `cmake --build build --config Release --parallel 1`：成功。
- CTest：`arena, registry, grad_check, graph, xor_training, cpp_facade_xor, adam, xor_adam, checkpoint` 共 **9/9 通过**。
- 最新正式里程碑标签：**`v0.4.0`**；`v0.4.0-adam` 为 Adam 完成时的中间标签。
- 下一步：M5 CNN 算子（`conv2d`、`maxpool2d`、`flatten`、`dropout`），目前仍未实现、未训练 MNIST CNN。

## v0.4.1：用新运行时复测原版 784–114–10 MLP

这不是 CNN，而是对原版的真实 MNIST 回归/性能对照；代码在 `examples/mlp_mnist.cpp`，使用新运行时的 FC DLL、ReLU DLL、图、SGD 和 C++ RAII。

- 网络结构：FC(784→114) → ReLU → FC(114→10)，可训练参数90,640，与原版一致。
- 训练配方按原版：U(-0.01,0.01)权重、偏置0.1，逐样本SGD lr=.01，batch=1，遍历前55,000张一次；使用固定xorshift种子复现实验，非原版`rand/time(NULL)`序列。
- 数据：解压后的官方 IDX 位于被 Git 忽略的 `data/MNIST/raw`；训练只使用前55k；训练结束评估训练集末尾5k留出及官方t10k各一次。
- 三个固定种子的实测：

| 种子 | 训练秒 | 留出正确/5000 | 留出准确率 | 官方正确/10000 | 官方准确率 |
|---:|---:|---:|---:|---:|---:|
| 20261227 | 7.5864577 | 4823 | 96.46% | 9567 | 95.67% |
| 42 | 7.4977860 | 4825 | 96.50% | 9571 | 95.71% |
| 2025 | 7.5714591 | 4813 | 96.26% | 9537 | 95.37% |
| 均值 | 7.551901 | 4820.33 | 96.4067% | 9558.33 | 95.5833% |

- 留出评估每次另约0.153秒；三个原始日志在 `docs/evidence/v0.4.1-mlp-mnist*.txt`。
- 与原版三次实测（训练集末尾5000平均96.2267%、约10.182秒）相比：新运行时同结构留出平均高约0.18个百分点、平均训练时间少约25.8%；差异来自随机初始化序列、编译/运行实现，不是新算法改变了MLP。
- 新运行时在官方10,000张测试集的平均准确率为 **95.5833%**，比留出集低约0.823个百分点，说明只看末尾5000张会偏乐观；PyTorch CNN的官方99.14%仍是当前显著更高的正式基线，二者训练配方/预算不同，不能直接当作同条件提升。
- CTest现有9项回归全部通过。标签 **`v0.4.1`**。下一步仍为 M5 CNN算子。

## M5 进行中：Conv2d 已完成（`v0.5.0-conv2d`）

- 分支 `feat/conv2d`；源码 `ops/conv2d/conv2d.c`，生成 `build/bin/conv2d.dll` 并已登记到 `config/registry.json`。
- 算子 ABI 与前向/反向：NCHW float32，valid卷积，kernel=3、stride=1、pad=0；权重形状 `[Cout,Cin,3,3]`，参数视图 `weight`、`bias` 及对应梯度。
- `init`：attrs `[Cin,Cout,K]`，仅支持K=3；Xavier均匀 fan_in=Cin×9、fan_out=Cout×9；偏置0；独立缓存 `last_x` 及上次前向的N/H/W/OH/OW。
- `forward`：要求4维输入/输出并严格检查通道和输出shape；输出 `[N,Cout,H-2,W-2]`。
- `backward`：计算并**累加** dW/db，清零 `grad_in` 后累加 dX；数据布局严格NCHW。
- `test_conv2d`：
  - 固定 fixture：N=1,Cin=2,Cout=2,H=W=4,K=3，输入0.1..3.2、权重-1.7..1.7、bias=[0.25,-0.5]、上游梯度0.1..0.8；输出8个数、dX 32个数、dW 36个数、db 2个数与 `torch.nn.functional.conv2d` 结果对照，容差2e-5，通过。
  - 以上述目标函数中心差分检查全部 dX/dW/db，步长1e-3，容差相对3e-3，通过。
  - 错误通道/输出shape返回 `NN_ERR_SHAPE`。
- 注册表现在3个算子，按名称排序为 `conv2d(0), fc(1), relu(2)`；`test_registry` 更新排序断言后正常。
- VS2026 Release x64 重建成功；CTest **10/10通过**（新增 `conv2d`），其余9项回归全过。日志 `docs/evidence/v0.5.0-conv2d-ctest.txt`。
- 还没有 `maxpool2d/flatten/dropout`，没有完整CNN图，也没有性能优化；下一步继续这些算子。

## v0.5.0：CNN 算子集合完成

### MaxPool2d（`feat/maxpool2d`，中间标签 `v0.5.0-maxpool2d`）

- `ops/maxpool2d/maxpool2d.c`，生成 `maxpool2d.dll`。
- 2×2、步长2、无重叠；NCHW；输出 `[N,C,floor(H/2),floor(W/2)]`。init只接受kernel=2（可选stride=2）。
- forward 用 argmax 缓冲记录每个输出窗口胜出元素（0..3），容量不足仅在首次更大输入时 realloc；反向按索引只把梯度送回胜者，其余输入梯度为0。并列时保留先出现的元素。
- `test_maxpool2d`：1×1×4×4取1..16 → PyTorch fixture `[6,8,14,16]`；上游梯度 `[1,2,3,4]` → dX 仅在(1,1),(1,3),(3,1),(3,3)为1,2,3,4；负值第二组确认argmax缓冲正确复用；错误输出形状和非法kernel被拒绝。通过。

### Flatten 与 Dropout（`feat/flatten-dropout`）

- `ops/flatten/flatten.c`：保存输入rank/shape，`[N,...]` 按行主序拷贝到 `[N,features]`；backward 严格检查并恢复原rank/shape，梯度逐元素复制。`test_flatten`：`[2,2,2,3]` 24个浮点到 `[2,12]`，前向顺序/反向逆映射一致，错误输出形状拒绝。
- `ops/dropout/dropout.c`：固定 inverted dropout p=.5。forward 读取图当前 `training` 状态：训练时xorshift确定性生成mask（1保留），保留值×2；测试/构建时恒等。mask缓冲首次按需分配，后续复用。backward 训练时只在同mask保留位置×2，推理时恒等。无参数。
- `test_dropout`：正在构建/推理时恒等且记录节点；冻结后切训练，用种子20261227得到7丢弃、9保留，输出只能是0或2x；反向dX与保留位置一致为0或2；切回推理输出dX恢复恒等。通过。
- registry 现有6项，按名称排序 `conv2d(0), dropout(1), fc(2), flatten(3), maxpool2d(4), relu(5)`；`test_registry`更新后通过；其余旧测试按名称查找全部回归通过。
- VS2026 Release x64构建成功，CTest **13/13通过**：新增 `maxpool2d, flatten, dropout`；日志 `docs/evidence/v0.5.0-*.txt`。

**当前边界**：六个算子的单测都通过，但尚未新增整网示例证明 `Conv→ReLU→Pool→Conv→ReLU→Pool→Flatten→Dropout→FC` 在图上串起来端到端正确；也未导入 PyTorch权重或训练MNIST CNN。下一步是 v0.6.0 整网推理与同权对齐。标签 `v0.5.0`。

## v0.6.0：完整 CNN 同权推理对齐通过

- 分支 `feat/cnn-parity`；新增 `examples/cnn_mnist_eval.cpp`、`tools/cnn_parity.py`、`reference/cnn_baseline.nnckpt`。
- 计算图9个节点，顺序：
  `node0 Conv(1→32) → node1 ReLU → node2 MaxPool2d → node3 Conv(32→64) → node4 ReLU → node5 MaxPool2d → node6 Flatten → node7 Dropout → node8 FC(1600→10)`。
- 测试batch=100，10,000张恰好100批；输入 `/255` float32 NCHW；`graph.training(false)`，Dropout为恒等。图容量12，实际9节点。所有中间缓冲区由示例的`std::vector`持有，图节点保存视图。
- 权重由 `tools/cnn_parity.py export` 从已复验的 PyTorch `model_final.pt` 严格加载state_dict后转换；映射 `conv1/conv2/fc.weight/bias` 到 `.nnckpt` 的 `node0/node3/node8.weight/bias`，参数34,826；检查点139,510字节，SHA-256 `3e25c90f28ec84a470d84081a4b644a4ec3b8418e946eb5c78c1323bfc187354`。转换文件已提交Git（小型模型权重），原始PyTorch `.pt` 保留在PyTorch基线目录。
- 自研运行时实测：`Graph nodes=9 | params=34826 | batch=100`，`OFFICIAL_TEST correct=9914/10000 accuracy=99.14%`，退出码0。前向含复制/归一化/计数7.997秒，平均0.800ms/图。
- PyTorch 2.7.1+cpu 在相同 `model.eval()`、batch=100、10,000张上计算参考 logits（仅作对照）：正确9,914，准确率99.14%。逐样本比较：
  - 预测分歧 **0/10000**；
  - logits最大绝对误差 **3.4332275390625e-05**；
  - 平均绝对误差 **2.3515408429375384e-06**；
  - `np.allclose(atol=1e-4, rtol=0)` 为真。
- 实际证据：`docs/evidence/v0.6.0-c-inference.txt`、`docs/evidence/v0.6.0-parity.json`；报告含torch权重哈希、自研checkpoint哈希、C logits哈希。Python脚本声明仅为PyTorch对照的开发依赖，不参与C构建/CTest。
- 现有CTest仍13/13通过；本轮没有新增独立整网梯度测试（同权前向对齐用于验证整网推理；从零训练仍需v0.7优化后验证反向整链路）。
- 标签 **`v0.6.0`**。下一步 v0.7：优化朴素卷积（im2col+SGEMM、OpenMP）并保持与参考/对齐一致，再v1.0从零训练。

## v0.6.1：朴素卷积从零训练试跑 → 按 10 分钟上限止损

- 分支 `feat/cnn-train`；新增 `examples/cnn_mnist_train.cpp`，完整9节点CNN，Xavier初始化，Adam(.001,.9,.999,1e-7)，batch128，训练前54,000、验证后6,000、官方测试10,000，15轮；batch尾部按真实样本数计算CE/梯度；带`--max-seconds`时间上限和每批日志。
- VS2026 Release x64编译成功。实际启动命令`--epochs 15 --max-seconds 570`，实时监控首批速度：
  - batch1：0.391秒；
  - batch10：累计3.545秒，平均0.3545秒/batch；
  - batch50：累计17.602秒，平均0.3520秒/batch。
- 据此投影：每轮训练块约 **148.6秒**，15轮训练块约 **2228秒≈37分钟**，尚未包含每轮验证约数十秒及开销。用户限定最多10分钟、太慢即停，因此立即终止后台训练进程。
- **结果：没有完成任何一轮，没有保存模型权重，没有验证/测试准确率；不能声称训练成功或模型收敛。** 仅有真实速度基准。日志：`docs/evidence/v0.6.1-naive-train-speed.txt`。
- 这验证了v0.7优化必要性；下一步应先优化卷积+OpenMP并重新基准，再决定10分钟内能跑到什么程度。标签 `v0.6.1-benchmark` 只代表可重复测速的训练脚手架，不代表训练完成。
