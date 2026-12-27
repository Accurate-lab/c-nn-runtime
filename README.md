# c-nn-runtime

自研的轻量顺序神经网络训练/推理运行时。已实现 **FC、ReLU、Conv2d、MaxPool2d、Flatten、Dropout 六个算子**，打通反向传播、Softmax 交叉熵、SGD、Adam、权重存取；通过 13 项 VS2026 测试。**优化后的自研库已从随机初始化完整训练15轮，在官方 MNIST 10,000 张上得到 99.18%（9,918正确）**。同权推理也与 PyTorch 完全对齐（99.14%，0预测分歧）。实际状态以 `git tag`、测试日志和 [docs/progress.md](docs/progress.md) 为准。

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

### v0.7.0：优化的 Conv2d 与首次完整从零训练

- Conv2d 从七重朴素循环改为 **转置 im2col + 连续矩阵乘 + OpenMP 并行（8线程）+ MSVC `/arch:AVX2`**；每层缓存工作区由arena式持久缓冲复用（实际位于conv ctx），不再每批分配。
- 同权推理校验仍为9,914/10,000、0预测分歧、最大logit绝对误差3.4332e-5；优化前10k前向7.997秒，优化后约3.013秒，约2.65倍。
- 朴素训练实测0.352秒/batch，投影15轮约37分钟而止损；优化训练稳定在约0.085秒/batch（约4.1倍），完整15轮+每轮验证在 **551.913秒（约9分12秒）** 完成，低于10分钟上限。
- 最终模型：官方测试正确 **9,918/10,000，准确率99.18%，loss 0.0264816**；第15轮训练损失0.0346324/准确率98.9019%，验证损失0.0291578/准确率99.2333%。模型`reference/cnn_self_trained_seed20261227.nnckpt`独立重新加载复测同为9,918。该单次结果比PyTorch复现的9,914多4张（+0.04pp），属于合理初始化波动，不能宣称普遍更强。PyTorch CPU训练80.99秒，自研当前约551.9秒（约6.8倍慢），但已满足10分钟预算。
- 训练逐轮日志：[docs/evidence/v0.7.0-history.csv](docs/evidence/v0.7.0-history.csv)；汇总：[v0.7.0-training.json](docs/evidence/v0.7.0-training.json)；重新加载复测：[v0.7.0-reload-best-eval.txt](docs/evidence/v0.7.0-reload-best-eval.txt)。
- 当前最新标签 **`v0.7.0`**。下一步为独立发布整理：文档/可复现性核对/最终版本说明。未通过测试的功能不会写入已完成列表。

### v0.7.1：分项计时与下一步方向

实测一个 batch=128 的 C 运行时训练步约79ms，其中 **Conv2 forward 23.784ms + backward 34.068ms = 57.852ms，占73.2%**；PyTorch同条件整步约11.827ms（快约6.68×）。自研Adam、zero_grad等反而更快，主要差距在卷积。详见 [docs/performance_profile.md](docs/performance_profile.md) 与 `bench/profile_c_runtime.cpp`、`bench/profile_torch.py`。

当前标签 **`v0.7.1-profile`**。若继续性能优化，优先做Conv2前后向的寄存器/缓存分块；之后才考虑发布整理。

### v0.8.0：寄存器分块与FP-fast性能版

Conv2前向改为8输出通道×8空间位置分块，每份im2col供8通道复用；Conv2编译加`/fp:fast`。20次中位训练步从79.0ms降到**64.14ms（约1.23×加速）**，其中Conv2前向23.78→18.63ms、反向34.07→25.92ms。CTest13/13、1/2/4/8线程、有限差分通过；同权推理仍9914/10000、0分歧，logit最大绝对误差3.624e-5。**此版本未重跑15轮完整训练，99.18%仍是v0.7.0的结果**。标签`v0.8.0-perf`。

### v0.9.0 profiling：Conv2反向内部定位

实测Conv2反向26.389ms中：**dCol 20.083ms（76.1%）**、dW5.317ms、col2im0.827ms、db0.075ms。下一步唯一优先是重做大块dCol写入（转置dY与权重打包、输出块点积），不是继续加普通C循环。详见[性能报告](docs/performance_profile.md)第五节，标签`v0.9.0-profile`。

### v0.9.0 性能版：dCol布局/点积内核

dCol改为 dY转置[P,OC]＋权重打包[K,OC]＋按位置块做64通道点积，每个输出只写一次。20次中位整步从64.14→**46.39ms**；Conv2反向25.924→**9.211ms**，其中dCol20.083→**3.110ms（约6.46×）**。CTest13/13、有限差分、1/2/4/8线程与同权9914/10000/0分歧全部通过。**尚未重训15轮，99.18%仍是v0.7.0结果**。标签`v0.9.0-perf`。

### v0.9 重新从零训练15轮（已完成）

同seed=20261227、同Adam/batch128配置真实跑完：**总时间333.717秒（5分33.7秒）**，比v0.7.0的551.913秒快约1.65倍；最终epoch15模型官方测试**9,918/10,000，99.18%，loss 0.026293**，独立重载复验仍9918。最佳验证在epoch14（99.2167%），该checkpoint官方为9916；主结果使用最终轮9918。单seed结果不可宣称普遍更强。标签`v0.9.0-trained`。

### v0.10.0：显式AVX2/FMA微内核（尚未重训）

Conv2前向完整8×8 tile改为手写AVX2：8个`__m256`累加器、每k加载8个im2col值、按通道广播权重FMA，尾部走标量路径。20次中位单步**33.61ms**（v0.9 46.39ms，约1.38×；最初79ms约2.35×）；Conv2 forward**6.117ms**（约2.97×）；10k推理**0.875s**（约2.35×）。CTest13/13、有限差分、1/2/4/8线程、同权9914/10000/0分歧全部通过。**v0.10尚未重新完整训练**，v0.9的333.717s/99.18%仍是最近完整训练结果。标签`v0.10.0-perf`。

### v0.11.0：AVX2 dW与全算子向量编译（尚未重训）

dW一次算8个k行复用dY向量；其余算子也启用AVX2/FP-fast。20次中位训练步**28.83ms**（v0.10 33.61，原始79约2.74×）；Conv2 backward10.22→7.55ms，其中dW6.31→3.589ms；fc_fwd0.094ms、conv1_fwd0.757ms等受益。10k推理0.668s，同权9914/10000、0分歧，logit最大误差9.54e-6；CTest13/13。部分ReLU/FC反向无明显收益，留待后续。**v0.11未完整重训**，v0.9的333.717s/99.18%仍是最近完整训练结果。标签`v0.11.0-perf`。

### v0.12.0：FC/ReLU/Dropout AVX2 + 可靠性评估

FC backward输入维8列AVX2并行FMA，ReLU前反向显式AVX2，Dropout反向AVX2。20次中位整步**23.23ms**（比v0.11快约1.24×）；FC backward1.842→0.0874ms、Dropout backward0.7645→0.0496ms、ReLU1反向2.741→1.467ms。完整从零训练**152.481秒（2分32.5秒）**，最终模型官方**9,913/10,000=99.13%**（v0.9为9,918，少5张，属同seed浮点轨迹变化，不宣称更准），独立重载仍9913；最佳验证epoch14重载9911。重复确定性：两次OMP8和一次OMP4的一轮训练最终权重SHA256相同；CTest重复10/10、Conv2多线程压力各20/20通过。详见[可靠性报告](docs/reliability_v0.12.md)。标签**`v0.12.0-trained`**。剩余风险：单seed精度统计、AVX2无运行时回退、未做sanitizer。

### v0.13.0：dCol四位置点积与并行MaxPool反向（尚未重训）

dCol一次算4个空间位置、权重向量复用并显式AVX2/FMA，2.99→**2.03ms**；MaxPool backward按(n,c)平面并行清零/回填winner，1.805→**0.76～0.95ms**。Conv2前向权重重排试验无收益已回退；dW保持原8行寄存器块，未实质提升。最终复测整步**20.30～20.90ms**，10k推理0.620s，同权9914/10000、0分歧、max logit error9.54e-6，CTest13/13、多线程通过。**未完整重训**，v0.12的152.481s/99.13%仍是最近完整训练结果。标签`v0.13.0-perf`。

**重要更正：`v0.13.0-perf`的MaxPool backward并行改动未通过真实训练验证，已废弃/回退。**该版本15轮虽在144.707秒完成，但官方仅9871/10000=98.71%，明显退化；诊断确认问题来自MaxPool改动，dCol新内核正确。请只使用修复版 **`v0.13.1-trained`**：MaxPool恢复v0.12，保留dCol优化；完整15轮**144.564秒（2分24.6秒）**，官方最终**9,914/10,000=99.14%，loss0.026413**，独立重载仍9914；整步复测21.68ms（v0.12 23.23），CTest13/13。详见[progress.md](docs/progress.md)及`docs/evidence/v0.13.1-*`。

### v0.14.0：换模型/换数据集对比实验

- **Fashion-MNIST + 同CNN**：自研146.34s、官方9014/10000=90.14%；PyTorch79.665s、9040/10000=90.40%。差−26张(−0.26pp)，自研慢约1.84×，两边随数据变难同步从约99%降到约90%。
- **digits 8×8 + MLP64→64→10**：同初始权重、Adam300轮；自研与PyTorch均训练99.8608%、测试349/360=96.9444%，分类一致。单线程自研0.3904s vs PyTorch0.2104s；8线程0.2235 vs0.1390s。详见[双数据集双模型实验](docs/experiments_cross.md)。运行时仍为v0.13.1，标签`v0.14.0-experiments`。
