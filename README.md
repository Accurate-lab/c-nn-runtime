# c-nn-runtime

一个从零实现、用于大数据实训的轻量机器学习运行时：**C99核心与算子DLL + 稳定C ABI + C++20 RAII外观**。不调用PyTorch/MKL做训练或推理；PyTorch仅用于导出对照权重、数值对照和性能基线。

## 最终状态

- **最终运行版本：`v0.13.1-trained`**（tag见Git）。
- **最终对比实验：`v0.14.0-experiments`**，只增加实验脚本与报告，不改变运行时。
- 六类算子：FC、ReLU、Conv2d、MaxPool2d、Flatten、Dropout；支持反向传播、Softmax交叉熵、SGD、Adam和checkpoint存取。
- 当前只做**顺序4D NCHW卷积CNN、全连接MLP和float32**。分支/DAG、Conv3d、更多dtype不在本次范围；分支网络留给v1。
- `v0.13.0-perf`含未通过真实训练验收的MaxPool反向并行试验，**已废弃**；`v0.13.1-trained`已回退该改动并重新完整训练。历史与原因见[docs/progress.md](docs/progress.md)。

## 最终实测

### MNIST自研CNN

结构：`Conv(1→32,3×3)→ReLU→Pool2→Conv(32→64,3×3)→ReLU→Pool2→Flatten(1600)→Dropout0.5→FC(10)`，34,826参数。

| 项目 | 结果 |
|---|---:|
| 训练配置 | seed=20261227，Adam(lr=.001,.9,.999,eps=1e-7)，batch=128，15轮，OMP8 |
| 训练/验证/官方测试 | 54,000 / 6,000 / 10,000 |
| 完整训练＋验证＋最终测试耗时 | **144.564秒（2分24.6秒）** |
| 最终模型官方测试 | **9,914/10,000 = 99.14%**，loss=0.026413 |
| 验证集最佳 | epoch14，99.2167% |
| 最终模型独立重载 | 仍为9,914/10,000；SHA-256见[v0.13.1证据](docs/evidence/v0.13.1-reload-final.txt) |
| CTest | **13/13通过** |

完整日志：[docs/evidence/v0.13.1-training-history.csv](docs/evidence/v0.13.1-training-history.csv)。最终模型：[reference/cnn_v0131_final_epoch15.nnckpt](reference/cnn_v0131_final_epoch15.nnckpt)。

### 同权推理对齐PyTorch

使用PyTorch训练并导出的同一权重，10,000张官方测试：

| 指标 | 结果 |
|---|---:|
| 正确率 | 9,914/10,000＝99.14% |
| 与PyTorch预测不一致 | **0张** |
| 最大logit绝对误差 | 9.5367×10⁻⁶ |
| 平均绝对误差 | 7.976×10⁻⁷ |
| `allclose(atol=1e-4,rtol=0)` | 通过 |

### 其他模型/数据集对比

详细见[docs/experiments_cross.md](docs/experiments_cross.md)。

| 实验 | 自研 | PyTorch | 结论 |
|---|---|---|---|
| Fashion-MNIST＋同CNN，15轮 | 90.14%，146.34秒 | 90.40%，79.665秒 | 自研少26张、慢约1.84倍；换数据集后仍能正常训练 |
| sklearn digits 8×8＋MLP64→64→10 | 训练99.8608%，测试349/360＝96.9444% | 同初值下完全相同 | 测试loss约差2.3×10⁻⁵；自研单线程慢约1.86倍，8线程约慢1.61倍 |

Fashion-MNIST数据下载与MD5校验见[docs/evidence/fashion-mnist-download.txt](docs/evidence/fashion-mnist-download.txt)。数据目录被Git忽略，不随仓库分发。

### 优化与可靠性

- 初始朴素训练约0.352秒/batch，15轮预计约37分钟；最终优化后整步约**21.68ms**（batch=128、20次中位），主要热点为Conv2 forward和反向。
- 实现包括转置im2col、连续GEMM、dY转置/权重点积、显式AVX2/FMA、OpenMP并行、FC/ReLU/Dropout向量化。具体实验及失败回退记录见[docs/performance_profile.md](docs/performance_profile.md)、[docs/optimization_experiments.md](docs/optimization_experiments.md)。
- 数值检查：Conv2d前向/反向PyTorch fixture、dX/dW/db有限差分、线程1/2/4/8测试通过。
- 可靠性评估见[docs/reliability_v0.12.md](docs/reliability_v0.12.md)：固定seed下独立OMP8运行两次及OMP4运行一次得到逐字节相同权重；CTest重复10/10；每线程配置Conv2压力20/20。该评估针对v0.12；后续v0.13.1已再次通过完整训练和CTest，但不夸大未重做的统计。

## 构建与运行

要求：Windows x64、VS2026（MSVC 14.51）、CMake 3.25+、支持AVX2的CPU。本环境生成器为`Visual Studio 18 2026`，Release x64；建议`--parallel 1`规避本机MSBuild瞬时错误。

```powershell
$cmake = 'D:\S_File\Programme\VS\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
& $cmake -S . -B build -G 'Visual Studio 18 2026' -A x64
& $cmake --build build --config Release --parallel 1
$ctest = 'D:\S_File\Programme\VS\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe'
& $ctest --test-dir build -C Release --output-on-failure
```

MNIST完整训练（数据需在`data/MNIST/raw`解压为IDX文件）：

```powershell
$env:OMP_NUM_THREADS='8'
.\build\bin\cnn_mnist_train.exe --registry .\build\bin\registry.json --data-dir .\data\MNIST\raw --out-dir .\build\artifacts\cnn_train --epochs 15 --max-seconds 300
.\build\bin\cnn_mnist_eval.exe --registry .\build\bin\registry.json --data-dir .\data\MNIST\raw --checkpoint .\reference\cnn_v0131_final_epoch15.nnckpt
```

`cnn_mnist_train --data-dir`可指向另一套28×28同类别数据（例如`data/FASHION_MNIST/raw`）。Fashion官方文件名使用`-`，旧训练器读取`.`命名，已在本地创建同内容兼容副本；下载的原始压缩文件保留。

## 目录

| 路径 | 内容 |
|---|---|
| `include/nn/`, `src/` | C ABI、arena、注册表、图、损失、优化器、checkpoint、DLL加载 |
| `include/cnn/runtime.hpp`, `cpp/runtime.cpp` | C++ RAII外观 |
| `ops/` | 六个算子DLL源码 |
| `tests/` | 13项CTest |
| `examples/` | 训练/推理/XOR示例 |
| `bench/` | 分项计时、PyTorch对照、digits MLP实验脚本 |
| `tools/cnn_parity.py` | PyTorch权重导出与同权推理对照 |
| `reference/` | 原始PyTorch导出权重与各阶段自训权重 |
| `docs/` | 进度、性能、可靠性、对比实验与原始证据 |
| `legacy/original_mnist_mlp/` | 用户大一大作业原始MLP，保留用于来源对照 |

## 已知边界

1. 仅当前机器/工具链验证充分；需要AVX2/FMA的CPU，MSVC构建没有运行时CPUID分派和标量回退。
2. 仅float32、顺序图、当前六类算子；无DAG/分支、无Conv3d、无动态shape/broadcast。
3. 单seed结果不能证明普遍优于PyTorch；准确率的小幅差异属正常初始化/舍入轨迹变化。
4. 未使用ASan/TSan等动态检测器；可靠性证据来自测试、有限差分、同权对齐、压力与重复运行。
5. Windows下带OpenMP的算子DLL保持映射到进程退出；同一计算图不支持多个宿主线程同时调用。
6. 这是教学/实训用途的自研运行时，不声称具备PyTorch的通用性、可移植性或性能。
