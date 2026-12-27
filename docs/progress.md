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

## v0.7.0：im2col+SGEMM、OpenMP 优化并完成首次从零训练

- 分支 `perf/conv-im2col-openmp`。`ops/conv2d/conv2d.c` 完全替换为：转置im2col（K×P布局，K=Cin×3×3，P=N×OH×OW）；前向每个(oc,n)对空间维连续累加 W[oc,k]*col[k,p]；反向用同一缓存算dW，再由dW公式旁路dCol=Wᵀdy并col2im累加dX，db对dy求和。前向/反向工作区在ctx缓存，初始化之外按需扩容后复用。
- OpenMP：`find_package(OpenMP)`，MSVC OpenMP2.0。尝试经典`omp parallel for private(...)`在MSVC运行时出现崩溃，最终改用`#pragma omp parallel`与`omp_get_thread_num/get_num_threads`，所有循环/临时变量在每个线程块内声明或手动分片，避免shared race。前向按(oc,n)任务，im2col按n，dW按oc，dCol按k，col2im按n；dW无跨线程写同一个梯度元素，col2im每线程只写自己的dX[n]。`dll_loader.c` Windows端不再`FreeLibrary`已用OpenMP的DLL（进程退出统一回收），因为卸载带vcomp工作线程的DLL会崩溃；这是当前已知资源生命周期权衡，Linux分支保留dlclose。
- 编译优化：对conv2d加MSVC `/arch:AVX2`（本机支持）；浮点仍默认精确模型。回归：`test_conv2d`在OMP_NUM_THREADS=1/2/4/8全部通过PyTorch fixture和有限差分；CTest13/13全过。优化后同权推理仍9,914/10000、0分歧、max abs logit error3.4332e-5；10k前向从7.997s到约3.013s（约2.65x）。
- **训练速度对照**：
  - 此前朴素版实测平均0.352043s/batch，投影15轮训练块2228.43s，中止；见v0.6.1记录。
  - 优化版探测（OMP8，AVX2前）0.0879s/batch；加AVX2后探测平均约0.0851s/batch。
  - 正式完整训练：`OMP_NUM_THREADS=8`，`cnn_mnist_train --epochs 15 --max-seconds 590 --out-dir build/artifacts/cnn_train_optimized`。每轮训练约34.7～35.3秒+验证约1.55秒，稳定在约0.085秒/batch，末段约0.08244秒/batch（较朴素约4.1～4.27倍）。
  - **实际完整耗时551.913秒＝9分11.9秒**，包括15轮训练、每轮验证、最终官方测试、权重保存；在10分钟限制内，进程退出码0。不是按投影估算的完成，而是真实跑完。
- **自训结果**：seed=20261227；Xavier均匀初始化 conv1 seed101、conv2 seed202、fc seed303，bias0；Dropout seed777；Adam lr=.001 β(.9,.999) eps1e-7无weight decay；batch128，训练前54,000、验证后6,000，官方t10k仅最终测一次。
  - 第1轮：train_loss .371404 / acc88.85%，val_loss .0868108 / acc97.7833%
  - 第2轮：train_loss .120324 / acc96.3407%，val_loss .0601866 / acc98.3167%
  - 第5轮：val_loss .0429143 / acc98.8833%
  - 第10轮：val_loss .0331793 / acc99.15%
  - 第15轮：train_loss .0346324 / acc98.9019%，val_loss .0291578 / acc99.2333%
  - **最终官方测试：correct=9918/10000，accuracy=99.18%，loss=0.0264816**。保存best.nnckpt与final.nnckpt，两者SHA-256均为`230c638f7bc97838082542d70c483115f078dbd1fa0174bf6ecc928803ef0af5`（最终轮验证也是最高，故相同）；复制自训权重至`reference/cnn_self_trained_seed20261227.nnckpt`。用独立`cnn_mnist_eval`从磁盘重新加载同一权重，再跑官方测试仍为9918/10000=99.18%，退出码0。
  - 对比：PyTorch CPU基线seed42官方9914=99.14%、训练80.99秒；自研单次9918=99.18%，多对4张（+0.04pp），属于不同RNG/实现下的合理波动，不能宣称普遍更强。自研仍慢约6.8倍，但已实现从零训练且满足10分钟预算。
- 证据：`docs/evidence/v0.7.0-history.csv`、`v0.7.0-training.json`、`v0.7.0-reload-best-eval.txt`；逐批实时日志由运行输出核对，history.csv为训练进程写入的真实15轮数据。标签 **`v0.7.0`**。
- 范围：本次正式训练只跑了一个随机种子；未做多seed均值/置信区间；AVX2路径当前绑定支持该指令集的x64 CPU，可移植fallback尚未实现。下一步最终发布整理。

## v0.7.1：分项性能剖析（不改变训练结果）

- 新增 `bench/profile_c_runtime.cpp`（逐算子墙钟，预热3批、20批中位数）与 `bench/profile_torch.py`（前向/整步墙钟＋profiler反向叶算子），原始输出 `docs/evidence/v0.7.1-*`，完整对照见 [performance_profile.md](performance_profile.md)。
- C运行时整步中位数79.0ms；PyTorch墙钟11.8271ms，自研整体慢约6.68倍。自研前向含损失31.849ms（40.3%），反向47.220ms（59.8%），Adam0.1001ms，zero_grad0.0038ms。
- 自研最大热点：Conv2 forward **23.784ms（30.1%）**，Conv2 backward **34.068ms（43.1%）**，两者57.852ms=整步73.2%；两层卷积合计64.96ms=82.2%。
- PyTorch参照：Conv2 forward1.031ms、backward1.681ms；整体前向6.3895ms、反向4.7102ms、Adam0.6228ms。自研Adam约快6.2倍、zero_grad约快12.7倍、Dropout前向约快2倍、损失约快5倍；主要差距在卷积（Conv2 fwd约23倍、bwd约20倍），另有FC反向约19倍、部分ReLU反向差距。
- 结论：下一步先优化Conv2的forward和backward（寄存器/cache分块、复用im2col；提升GEMM算术强度），不要先动Adam/Dropout。profiler细分是核self CPU，与自研墙钟粒度不同，报告已明确口径，不把不同口径的细项强相加。

## v0.8.0：Conv2前向寄存器分块 + FP-fast（性能版本，未重跑完整训练）

- 分支 `perf/v0.8-conv-forward-blocking`。保留v0.7.0可靠标签作为回退。
- Conv2前向由“每个输出通道独立扫描im2col”改成**8输出通道×8空间位置寄存器块**：每个任务在局部acc[64]中累加一个tile，每读取一份im2col元素供8个通道复用；尾部通道/空间位置按实际数量处理。线程并行按样本、通道块、空间块划分，输出互不重叠。测试过4×16与8×8，最终选8×8。
- Conv2 DLL增加MSVC `/fp:fast`（继续`/arch:AVX2`、OpenMP）。这会使浮点舍入与旧版略有不同，因此重验。
- 20次中位数分项（batch128,OMP8）：整步 **64.14ms**，对比v0.7.0剖析79.0ms约**1.23倍加速**；前向约31.85→27.3ms，反向约47.22→37.45ms（编译器优化+前向块布局的连带效果）。Conv2 forward23.784→18.633ms；Conv2 backward34.068→25.924ms。不是全部由显式反向分块带来，反向代码未重写。
- 正确性：CTest13/13；`test_conv2d`在1/2/4/8线程全过，PyTorch fixture与有限差分通过。同权推理仍9914/10000=99.14%，预测分歧0，max abs logit error 3.62396e-5，仍小于1e-4（旧版3.4332e-5，略增符合FP-fast舍入变化）。10k前向约3.013→2.042秒。
- **未完成**：本轮没有重跑15轮从零训练，因此v0.7.0的99.18%是旧优化级别结果，不冒充v0.8.0重训结果；下一步如认可可重训（按batch提速推算约需7～8分钟，需实测）。也未实现dW/dCol的显式寄存器分块，仍为后续优化点。
- 证据`docs/evidence/v0.8.0-*`。标签`v0.8.0-perf`。

## v0.9 探索：dCol K块失败并回退，main保持v0.8.0

- 在分支`perf/v0.9-conv-dcol-blocking`尝试dCol一次算4或8个k行复用dY。正确性通过但整步65.47/66.10ms均慢于v0.8的64.14ms，Conv2 backward27.70/27.64ms也慢于25.924ms。
- 按“只有实测提升且正确性通过才保留”的原则全部回退，源码恢复main/v0.8.0，无新性能标签。详情 [optimization_experiments.md](optimization_experiments.md)。
- 结论：接下来应拆解dW/dCol/col2im的各自耗时，并考虑真正手写AVX2/FMA微内核；不要保留负收益的复杂度。

## v0.9.0 执行记录：Conv2 backward 内部剖析完成

- 在 `bench/conv-backward-breakdown` 加入默认关闭的Conv2反向阶段计时接口与bench统计，正式路径不变。20次中位：整步64.01ms，Conv2反向26.389ms。
- **内部拆解：db 0.0746ms、dW 5.3166ms、dCol 20.083ms、col2im 0.8273ms**，合计26.3015ms与外层吻合。dCol占Conv2反向76.1%，是唯一值得马上重做的热点；db可忽略，dW较高效，col2im很小。
- CTest13/13。新增证据`docs/evidence/v0.9.0-conv-backward-breakdown.txt`，详细 [performance_profile.md](performance_profile.md) 第五节。未改训练/推理结果，没有重新训练或新精度宣称。标签`v0.9.0-profile`。
- 下一步方向：dCol改为dY转置成`[P,OC]`连续、权重打包`[K,OC]`，按输出块做点积/AVX2微内核，每输出只写一次；取代当前每oc反复读写的axpy方式。

## v0.9.0：dCol布局转换+分块点积，性能提升保留

- 分支`perf/v0.9-dcol-layout-kernel`。Conv2上下文新增`dyt_cache`（[P,OC]）与`wt_cache`（[K,OC]）工作区，按需扩容复用，release释放。
- 反向dCol：并行把dY由NCHW转成[p,oc]连续；权重打包W[oc,k]→W_T[k,oc]；OpenMP手动分片后，每个任务独占一块p（CONV_DCOL_P_BLOCK=32），对每个k做OC=64连续点积，结果直接写入dcol[k,p]一次。跨线程输出互不重叠，无需归约/原子操作。
- 同条件20次中位：整步**46.39ms**（v0.8 64.14ms，约1.38×；相对最原始79ms约1.70×）；Conv2 forward18.167ms；Conv2 backward25.924→**9.211ms（约2.81×）**。内部：dCol20.083→**3.1097ms（约6.46×）**，dW5.2303ms、col2im0.6682ms、db0.1119ms。dCol降到Conv2反向33.8%，不再是绝对支配项；现在float前向与dW成为更大项。
- 正确性：CTest13/13；Conv2的PyTorch fixture和有限差分在1/2/4/8线程全过；同权推理9914/10000、0预测分歧；max abs logit error3.62396e-5（与v0.8一致），mean2.3484e-6，allclose1e-4通过。10k前向约2.055s（与v0.8约2.04s相当；本次优化主要针对训练反向）。
- **未重跑完整15轮训练**，99.18%仍是v0.7.0结果；按当前速度预计会更短，但必须实测后才能声明新耗时/精度。AVX2、FP-fast与Windows OpenMP DLL映射边界沿用v0.8说明。
- 证据`docs/evidence/v0.9.0-*`，标签**`v0.9.0-perf`**。此前`v0.9.0-profile`是诊断标签，不冲突。

### v0.9.0 用新内核重新完整训练15轮：成功

- 同v0.7.0配方/seed=20261227，OMP8，新目录`build/artifacts/cnn_train_v09`，硬上限590秒。真实退出码0，**完整15轮，总耗时333.717秒＝5分33.7秒**（包括每轮验证、最终官方测试与权重保存），比v0.7.0的551.913秒少218.196秒、快约1.65倍。
- 逐轮：第1轮val_acc97.7667%，第4轮98.8167%，第8轮99.0167%，第10轮99.1333%，第14轮99.2167%（本轮验证最高），第15轮train_loss .0343568/train_acc98.9204%、val_loss .0290519/val_acc99.1667%。每轮训练约20.7秒+验证约1.25秒。
- 程序对最终epoch15权重评估官方t10k：**correct=9918/10000，accuracy=99.18%，loss=0.026293**。与v0.7.0同seed最终9918相同；loss略低。两次单seed结果不能宣传普遍更强。
- 保存`best.nnckpt`为val最高epoch14，独立重载测官方9916/10000=99.16%（SHA-256 a705b990...）；`final.nnckpt`为epoch15，独立重载测得9918/10000=99.18%（SHA-256 ea827af0...）。报告主结果使用训练程序预先指定的最终轮模型9918，不拿val最佳替换为最终成绩。
- 复制到`reference/cnn_v09_best_epoch14.nnckpt`、`cnn_v09_final_epoch15.nnckpt`；真实历史`docs/evidence/v0.9.0-training-history.csv`，汇总`v0.9.0-training.json`，重载`v0.9.0-reload-best.txt`、`v0.9.0-reload-final.txt`。
- 标签升级为**`v0.9.0-trained`**（保留原`v0.9.0-perf`标签）。当前仍只有一个正式seed的多种子统计缺失；结果可靠但普遍优越性未证明。

## v0.10.0：Conv2显式AVX2/FMA微内核

- 分支`perf/v0.10-conv-avx2`。在`NN_AVX2`构建宏下加入`<immintrin.h>`：前向完整8×8 tile用8个`__m256`累加器，每个k一次`_mm256_loadu_ps`读8个空间im2col值，各通道`_mm256_set1_ps`广播权重并`_mm256_fmadd_ps`，最后`_mm256_storeu_ps`写回。尾部/非完整tile继续原标量安全路径，线程划分不变。
- 20次中位（batch128,OMP8）：整步**33.61ms**（v0.9 46.39ms，约1.38×；v0.8 64.14ms约1.91×；原始79ms约2.35×）。Conv2 forward**18.167→6.1166ms（约2.97×）**；Conv2 backward本次10.221ms（前次9.211ms，属波动/未改该路径）；dW6.31ms、dCol3.07ms、col2im.70ms、db.076ms。现整步耗时更均衡，forward、backward各约12.98/20.68ms（其中其它层反向也占几ms）。
- 10,000张官方推理：**0.874608秒**（v0.9约2.055秒，约2.35×），正确9914/10000、0预测分歧，max abs logit error3.62396e-5、mean2.3484e-6，allclose1e-4通过。CTest13/13，Conv2 fixture/有限差分及OMP线程1/2/4/8均过。
- **未再次完整训练**：v0.9训练结果333.717s/99.18%仍是最后一次完整训练事实；按新步速推算v0.10训练可能约4分钟，但须实测才可声明。新版本仍依赖支持AVX2的x64 CPU。证据`docs/evidence/v0.10.0-*`，标签**`v0.10.0-perf`**。

## v0.11.0：Conv2 dW显式AVX2 + 全算子AVX2/FMA编译优化

- 分支`perf/v0.11-avx2-dw-and-ops`。dW：每个oc线程内，一次取8个k行的col指针与8个`__m256`累加器；沿空间每步加载一次8个dY值，供8行FMA复用；末尾水平归约，空间/ K余数用标量尾部正确累加（conv1 K=9最后1行走标量，spatial676余4；conv2 spatial121余1）。
- 其余fc/relu/maxpool2d/flatten/dropout DLL统一加`/arch:AVX2 /fp:fast`（原只conv2d）。这是编译器向量化调优，不声称全部为手写intrinsic；收益依算子不同。
- 20次中位batch128/OMP8：整步**28.83ms**（v0.10 33.61，约1.17×；原始79约2.74×）。Conv2 forward5.4416ms；Conv2 backward7.5477ms；内部dW6.31→**3.5885ms（约1.76×）**、dCol2.9907、col2im.7085、db0.0817ms。其他实测：conv1_fwd约2.345→0.757ms，pool1_fwd约1.118ms、pool2_fwd0.3947ms、fc_fwd0.0942ms均明显下降；relu1_fwd1.131ms、relu2_fwd0.4088ms、relu1bwd2.7408ms、relu2bwd1.2164ms、fc_bwd1.8416ms，这些并未较v0.9明显改善（噪声/内存带宽），下一步可再做专门AVX2/融合。
- 10k推理**0.6684s**（v0.10 .8746s，再快约1.31×）。同权推理9914/10000、0分歧，max abs logit error**9.5367e-6**、mean7.976e-7（更好，均小于1e-4）；CTest13/13；fixture/有限差分/1,2,4,8线程全过。
- **尚未完整重训**，最近完整训练仍v0.9的333.717s/99.18%。证据`docs/evidence/v0.11.0-*`，标签**`v0.11.0-perf`**。

## v0.12.0：FC/ReLU/Dropout AVX2优化 + 可靠性评估

- 分支`perf/v0.12-avx2-fc-relu-dropout`。FC backward按输入维8列块并行，`__m256` FMA累加dX/dW（i块互不重叠），grad_bias单独按n顺序；ReLU显式AVX2比较/掩码；Dropout backward显式AVX2掩码，forward RNG未改。
- 20次中位：整步**23.23ms**（v0.11 28.83，约1.24×；原始79约3.40×）。fc_bwd1.842→0.0874ms；dropout_bwd0.7645→0.0496ms；relu1_fwd1.131→0.646ms、relu1_bwd2.741→1.467ms、relu2_fwd0.409→0.225ms、relu2_bwd1.216→0.466ms。同权推理0.6086s，9914/10000、0分歧，max abs logit error9.537e-6；CTest13/13。
- 完整重训（同seed20261227、OMP8、15轮）：**152.481秒=2分32.5秒**，退出码0；比v0.9 333.717s快2.19×、比v0.7 551.913s快3.62×。最终epoch15官方**9913/10000=99.13%，loss0.0259712**；比v0.9少5张(−0.05pp)，loss略低。训练轨迹因FP舍入顺序变化，不宣称更准。最佳验证epoch14=99.2333%，best重载官方9911；final重载仍9913。
- 可重复性：独立1轮训练OMP8两次和OMP4一次，最终权重SHA256完全相同`2764060f4d8643483e32470c0978bbc...`，epoch1指标相同（记录中仅秒数不同）。CTest完整重复10/10、testconv每线程配置20/20。详细报告 [reliability_v0.12.md](reliability_v0.12.md)。
- 结论：功能/梯度/同权/确定性/压力通过；风险为单seed精度统计不足、AVX2无CPUID回退、未用ASan/TSan。标签**`v0.12.0-trained`**。

## v0.13.0：dCol多位置寄存器点积 + MaxPool backward并行（未完整重训）

- 分支`perf/v0.13-conv-maxpool-kernels`。
- dCol：OC=64/32时一次处理4个空间位置q，8个`__m256`累加器（每q两组、每组覆盖8个OC）；每16个OC加载的2个权重向量由4个q共享，FMA后水平归约；其余q/OC走原标量路径。dCol约2.99→**2.03ms**（v0.12分项2.9907，20次中位），约1.47×。
- MaxPool2d backward：stride2/kernel2的2×2窗口互不重叠，按(n,c)平面手动OpenMP分片；每线程只清零并写入自己的平面，用winner直接赋值替代全局memset+scatter+=。MaxPool1 backward约1.805→**0.76～0.95ms**（不同复测），约2倍。MaxPool2 backward约0.15ms。
- Conv2 dW现有“8个k行共享dY向量、8个ymm累加器”保持，未找到更好块大小；本轮测得3.52～3.61ms（v0.12约3.59），无实质改善，不虚报。Conv2 forward尝试权重重排[oc,k]→[k,oc]后5.74ms无收益，已回退；最终复测forward约5.50ms（首次单次4.46ms可能受系统波动，不当作稳定提升）。
- 最终profile反复独立运行：**整步20.30～20.90ms**（v0.12 23.23ms，约1.13×；原始79ms约3.8×），forward约9.5ms、backward约11.1～11.8ms。相对PyTorch 11.827ms仍慢约1.72倍。
- 正确性：CTest13/13；Conv2 fixture/有限差分OMP1/2/4/8全过；同权推理0.6197s，9914/10000=99.14%，0预测分歧，max abs error9.5367e-6，mean7.976e-7，allclose1e-4通过。
- **未重新完整训练**：最近完整训练仍是v0.12的152.481s/9913/99.13%。证据`docs/evidence/v0.13.0-*`，标签**`v0.13.0-perf`**。

### v0.13.0 完整训练测试失败：MaxPool并行回退，v0.13.1修正版通过

- 用v0.13.0原样跑15轮（seed20261227、OMP8）：虽然144.707s完成且退出0，但第1轮val仅96.70%，最终官方**9871/10000=98.71%**，相对v0.12 9913明显退化。正确性测试/同权前向没有发现，因为同权只测推理、CTest的MaxPool尺寸也较小。
- 隔离：恢复v0.12 Conv2、保留v0.13 MaxPool →第1轮仍96.2667%；恢复v0.12 MaxPool、保留v0.13 Conv2 →第1轮97.7833%、train_loss0.371472，恢复v0.12轨迹。确认dCol新内核正常，问题在MaxPool backward并行改动。原因细节尚未完全定位（该改动数学上看起来等价、但真实大网络梯度退化，必须视为不可靠），**不把快速但错误的版本留作最终版**。
- 永久回退`ops/maxpool2d/maxpool2d.c`与CMake OpenMP关联到v0.12；保留v0.13 dCol四位置显式AVX2（约2.99→2.01ms）。漏出的错误实现仅存历史提交/tag v0.13.0-perf，已废弃，不用于提交。旧v0.13 profile里的pool1_bwd0.76-0.95ms和总步20.3-20.9ms也作废；修正版重新实测：整步**21.68ms**（v0.12 23.23，约1.07×），Conv2 forward5.457、backward6.486ms，dCol2.006ms、dW3.647ms，pool1_bwd1.730ms。
- **v0.13.1完整从零训练15轮再次通过**：144.564秒（2分24.6秒），退出码0，官方最终**9914/10000=99.14%，loss0.026413**；第1轮97.7833%恢复。最终epoch15 val_loss0.0286093/val_acc99.2%；验证最佳epoch14 val_acc99.2167%。最终模型独立重载仍9914/10000，SHA256 `abe2201d69049c2d61394a6b52e9047d516c0cfc18b6d21792899be3c9588504`。比v0.12的152.481s快约1.055×，准确率高1张；单seed不宣称普遍更准。
- 证据`v0.13.1-training-history.csv`、`v0.13.1-reload-final.txt`、`v0.13.1-kernels-profile.txt`，权重`reference/cnn_v0131_final_epoch15.nnckpt`、`cnn_v0131_best_epoch14.nnckpt`。标签**`v0.13.1-trained`**为最终推荐版；旧`v0.13.0-perf`仅保留审计，不推荐使用。
- 教训：同权前向+小尺寸单元测试不足以验收反向训练优化；必须跑真实训练检查学习曲线。MaxPool并行版本待补充中层形状梯度对照后再考虑。

## v0.14.0 泛化对比实验（不改运行时算法）

- 新增UCI digits MLP实验：64→64→10、4,810参数、同一导出初始权重、全批量Adam300轮；自研与PyTorch均训练1435/1437=99.8608%、测试349/360=96.9444%，分类结果一致。单线程自研0.3904s vs PyTorch0.2104s（约1.86×慢）；8线程0.2235 vs0.1390s（约1.61×慢）。注意初版bench误把x留零导致随机准确率，修复后仅采用正确结果，不把失败试跑当结果。
- 通过Gitee官方渠道下载Fashion-MNIST：Gitee大文件要求登录/API截断，最终用官方AWS S3的HTTP端点成功；四文件MD5/大小/gzip/IDX结构/标签范围校验，兼容命名副本放`data/FASHION_MNIST/raw`。原下载被gitignore，来源记录`fashion-mnist-download.txt`。
- 换数据集：同9节点CNN在Fashion-MNIST 15轮真实训练。自研v0.13.1 146.34秒、官方9014/10000=90.14%、loss0.269743；PyTorch 79.665秒、9040/10000=90.40%、loss0.267945。自研少26张(−0.26pp)、慢约1.84×；比MNIST的−1张/慢约1.8×量级一致。两边随数据集变难同步从约99%降到约90%，说明自研并非只适配MNIST特例。
- 详细报告 [experiments_cross.md](experiments_cross.md)，脚本`bench/prepare_digits.py`、`bench/mlp_digits_train.cpp`、`bench/torch_digits_mlp.py`、`bench/torch_fashion_cnn.py`；证据`docs/evidence/v0.14.0-*`及`fashion_cnn_v0131_torch/`。运行时最终代码仍为v0.13.1-trained，无新算法/权重宣称；标签`v0.14.0-experiments`。

## v0.14.1：代码清理（无算法变更）

- 修复最后两处编译警告：Dropout反向局部向量`g`重命名`gv`避免遮蔽参数；FC backward的标量路径索引`i`只在`#else`分支声明，AVX路径不再带未使用变量。FC forward的`i`保持正确声明。
- 删除Conv2d上下文从未读取的`kernel`字段及其赋值；删除im2col中未使用的局部K和`(void)K`；修正Conv2向前向内核过时的4×16注释为实际8×8；训练示例过时的“Naive/unoptimized”说明更新，默认输出目录从`cnn_train_naive`改为`cnn_train`，CLI选项和训练数值逻辑不变；CMake project版本更新为0.13.1。
- README重写为最终交付入口：当前最终成绩、其他模型/数据集对比、优化/可靠性摘要、构建运行、目录和限制集中说明；历史细节仍在progress/performance/experiments文档，避免顶部互相矛盾的旧状态。
- 干净Release全量重建：**0警告、0错误**；CTest13/13；用v0.13.1最终权重重新推理仍9914/10000、forward约0.603s。证据`v0.14.1-cleanup-*`。未删除训练权重、原始证据或用户数据。
- 标签**`v0.14.1-cleanup`**；最终可运行版本仍为`v0.13.1-trained`。
