# c-nn-runtime

自研的轻量顺序神经网络训练/推理运行时。当前已实现 **FC、ReLU、Conv2d、MaxPool2d、Flatten、Dropout 六个算子**，并打通反向传播、Softmax 交叉熵、SGD、Adam 与权重保存/加载；通过 13 项 VS2026 测试。**九节点完整 CNN 已加载 PyTorch 权重并在官方 MNIST 10,000 张上复现 99.14% 与全部预测**；尚未完成卷积优化和从零训练。实际状态以 `git tag`、测试日志和 [docs/progress.md](docs/progress.md) 为准。

## 方案与工具链

- 设计基线：[方案 v2](<../c-nn-runtime方案_v2.md>)
- 实施路线：[完整实施路线](<../c-nn-runtime完整实施路线.md>)
- 工具链：**Visual Studio 2026（MSVC v145）+ CMake 4.3 `Visual Studio 18 2026` 生成器，x64**。
- 语言分层：C99 核心和算子内核 → 稳定 C ABI → C++20 薄外观层。

## 构建（已实际执行）

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

实际验证的编译器：Visual Studio 2026 / MSVC `14.51.36231`，CMake `4.3.1-msvc1` 的 `Visual Studio 18 2026` 生成器，Release x64。生成 `build/cnnruntime.slnx`、核心静态库、`fc.dll`、`relu.dll` 和示例/测试 exe，运行产物位于 `build/bin`。

## 已实现并验证

| 模块 | 实现 | 验证 |
|---|---|---|
| Arena | 32/64 字节对齐、容量溢出不移动 offset、mark/restore、reset | `test_arena` |
| C ABI / 注册表 | C99 兼容头、版本化函数表、名称排序分配 code、相对配置目录加载 DLL、错误清理 | `test_registry`，包含错 ABI、缺符号、缺 DLL、重复名等失败路径 |
| 算子 DLL | `fc.dll`（Xavier均匀初始化、W/b梯度）、`relu.dll` | `test_grad_check` 有限差分通过 |
| 计算图 | 建图 push、freeze、重复前向、逆序 backward、梯度清零、训练模式；运行时分配各节点 grad_in 缓冲 | `test_graph` |
| 训练 | 稳定 Softmax 交叉熵、SGD | `test_grad_check`；`mlp_xor` |
| Adam | 每参数独立 `exp_avg/exp_avg_sq`、偏差修正，lr=.001、β=(.9,.999)、eps=1e-7 | `test_adam` 三步与 PyTorch 2.7.1 CPU 对照；`xor_adam` 4/4 |
| 权重存取 | 带 magic/version/名称/形状/元素数的 little-endian `.nnckpt`，严格校验后统一写入 | `test_checkpoint`：保存→清零→加载→权重与输出精确恢复；错形状不破坏参数 |
| Conv2d | NCHW、valid 3×3、stride1、无 padding；W `[Cout,Cin,3,3]`、bias、Xavier 初始化 | `test_conv2d`：前向/反向与 PyTorch fixture 对比；dX/dW/db 有限差分通过；形状错误被拒绝 |
| MaxPool2d | 2×2、stride2，缓存每个窗口argmax，反向仅送回胜出位置 | `test_maxpool2d`：前向/反向与 PyTorch fixture一致；负值第二组复用缓冲正确 |
| Flatten | 保留第0维（batch），其余维按NCHW顺序展平成 `[N,features]`；反向恢复原形状 | `test_flatten`：24元素 `[2,2,2,3]→[2,12]` 顺序一致，梯度逆映射一致 |
| Dropout | 固定 p=.5 inverted dropout：训练用可复现mask、保留值×2，推理恒等；反向复用同一mask | `test_dropout`：16维中7丢弃9保留；训练梯度仅保留位置×2；推理前后向恒等 |
| C++20 外观 | `cnn::Error`、`cnn::Runtime`、`cnn::Graph` RAII、`cnn::sgd_step`、`cnn::Adam`、`save_checkpoint/load_checkpoint` | `mlp_xor_cpp` 默认 SGD 及 `adam` 模式均 4/4 |

### XOR 实测

`mlp_xor --config build/bin/registry.json`：2→8(ReLU)→2，Xavier 均匀初始化，全批量 SGD，学习率 0.1，4000 步：

```text
epoch=   1 loss=0.765881
epoch= 800 loss=0.017496
epoch=1600 loss=0.007114
epoch=2400 loss=0.004347
epoch=3200 loss=0.003097
epoch=4000 loss=0.002392
final_loss=0.002392 predicted=[0,1,1,0] labels=[0,1,1,0] correct=4/4
```

RAII 版本默认 SGD 输出形如：`C++20 RAII facade (SGD lr=0.1): final_loss=0.00239169 predictions=0,1,1,0 correct=4/4 nodes=3`。

Adam 模式：

```powershell
.\build\bin\mlp_xor_cpp.exe .\build\bin\registry.json adam
# C++20 RAII facade (Adam lr=0.01): final_loss=8.71332e-05 predictions=0,1,1,0
# correct=4/4 nodes=3
```

### 用新运行时复测原版 MLP 结构

新增 `mlp_mnist` 示例（[examples/mlp_mnist.cpp](examples/mlp_mnist.cpp)）：**784 → 114(ReLU) → 10**，90,640 个参数，U(-0.01,0.01) 初始化、偏置0.1，逐样本 SGD lr=0.01，一次遍历前55,000张，再在训练集末尾5,000张留出和官方10,000张测试集评估。固定3个不同随机种子，结果如下：

| 种子 | 训练55,000步（秒） | 留出5,000正确 | 留出准确率 | 官方测试10,000正确 | 官方准确率 |
|---:|---:|---:|---:|---:|---:|
| 20261227 | 7.586 | 4,823 | 96.46% | 9,567 | 95.67% |
| 42 | 7.498 | 4,825 | 96.50% | 9,571 | 95.71% |
| 2025 | 7.571 | 4,813 | 96.26% | 9,537 | 95.37% |
| **平均** | **7.552** | **4,820.33** | **96.407%** | **9,558.33** | **95.583%** |

留出评估另耗时平均0.153秒/5,000张。新运行时平均训练耗时约比原版10.182秒少25.8%（快约1.35倍），留出平均高约0.18个百分点；但这是不同随机初始化序列下的同分布、同结构比较。官方测试比末尾留出低约0.82个百分点，说明原版只看末尾5,000张偏乐观，也说明新库可以跑真实MNIST MLP，尚未到CNN。

运行（仓库根目录，数据需解压到被Git忽略的 `data/MNIST/raw`）：

```powershell
.\build\bin\mlp_mnist.exe --registry .\build\bin\registry.json --data-dir .\data\MNIST\raw
```

### v0.6.0：完整 CNN 同权推理与 PyTorch 对齐

示例 `cnn_mnist_eval` 在运行时中建立9节点图：

```text
Conv2d(1→32,3×3) → ReLU → MaxPool2d
→ Conv2d(32→64,3×3) → ReLU → MaxPool2d
→ Flatten(1600) → Dropout(eval恒等) → FC(1600→10)
```

权重来自本仓库早先训练并复验的 PyTorch 模型 `cnn-pycharm-baseline/artifacts/model_final.pt`，由 `tools/cnn_parity.py export` 转成 [reference/cnn_baseline.nnckpt](reference/cnn_baseline.nnckpt)（139,510字节，SHA-256 `3e25c90f28ec84a470d84081a4b644a4ec3b8418e946eb5c78c1323bfc187354`）。模型34,826个参数；评测batch=100覆盖全部10,000张，未参与任何更新，Dropout关闭。

| 指标 | PyTorch 2.7.1+cpu | 自研 C 运行时 |
|---|---:|---:|
| 官方测试正确 | 9,914 / 10,000 | **9,914 / 10,000** |
| 准确率 | 99.14% | **99.14%** |
| 预测不一致样本 | — | **0 张** |

10,000×10个 logits 的最大绝对误差 **3.4332×10⁻⁵**，平均绝对误差 **2.3515×10⁻⁶**，`allclose(atol=1e-4,rtol=0)` 通过。自研朴素单线程前向（含输入复制/归一化与预测计数）约 **7.997秒/10,000张**，平均 **0.800毫秒/张**；这是同权推理耗时，不是训练耗时，也尚未优化。

### 朴素卷积从零训练试跑：按 10 分钟上限止损

新增带时间上限的完整训练程序 `cnn_mnist_train` 后实测首批速度：batch1 0.391秒、batch10平均0.3545秒/batch、batch50平均0.3520秒/batch。投影每轮约149秒、15轮仅训练约 **37分钟**，超过用户给的10分钟限制，因此实时终止。**未完成一轮、未生成可用模型、没有自训准确率**；这是 `v0.6.1-benchmark` 的真实性能基线，说明必须先做 v0.7 优化。

复现命令（PyTorch仅用于导出和对照，需在有torch/numpy的开发环境）：

```powershell
python tools\cnn_parity.py export
.\build\bin\cnn_mnist_eval.exe --registry .\build\bin\registry.json --data-dir .\data\MNIST\raw --checkpoint .\reference\cnn_baseline.nnckpt --logits-out .\build\artifacts\c_logits.bin
python tools\cnn_parity.py compare --c-logits .\build\artifacts\c_logits.bin --report .\docs\evidence\v0.6.0-parity.json
```

在 Visual Studio 2026 中可将 `mlp_xor_cpp` 设为启动项目后按 Ctrl+F5；CMake 已为两个示例设置 `VS_DEBUGGER_WORKING_DIRECTORY=$<TARGET_FILE_DIR:...>`，使调试器在 `registry.json`、算子 DLL 所在目录启动。若修改 `CMakeLists.txt` 后 VS 尚未自动重配，执行一次 `cmake --build build --config Release --parallel 1` 后重试。

运行示例（仓库根目录）：

```powershell
.\build\bin\mlp_xor.exe --config .\build\bin\registry.json
.\build\bin\mlp_xor_cpp.exe .\build\bin\registry.json
```

注意：VS 多配置生成器在本机并行 MSBuild 时曾出现 CL 跟踪器瞬时错误，单个项目可正常编译；本轮验证使用 `--parallel 1`。后续应重测并行并记录，不把工具瞬时错误当代码错误。

## 下一步

当前最新标签 **`v0.6.0`**：整网同权重推理与 PyTorch 对齐，99.14% 和全部预测一致。下一步是 v0.7 卷积优化（im2col+SGEMM、OpenMP）与从零训练对比。未通过测试的功能不会写入已完成列表。实训 Git 路线见仓库外的 [完整实施路线](<../c-nn-runtime完整实施路线.md>)；阶段实际状态以 [docs/progress.md](docs/progress.md) 为准。
