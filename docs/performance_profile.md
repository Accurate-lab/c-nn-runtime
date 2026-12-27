# v0.7.1 分项性能剖析

日期：2026-12-28。目的：在继续优化前确认一个训练批次中各组件真实占比，并与 PyTorch 2.7.1+cpu 的分项计时比较。本文只是性能剖析，不是新的精度验收。

## 方法

- 两边均为 CPU、batch=128、完整训练前向+反向，线程数8，数据为同形状 float32（C用确定性合成输入，PyTorch用随机输入；算子耗时主要由规模决定）。
- 自研 C 运行时：[bench/profile_c_runtime.cpp](../bench/profile_c_runtime.cpp)。手动按相同顺序调用9个算子，每个算子用`steady_clock`包住，预热3批后计时20批取中位数；反向缓冲清零也计入对应算子。Adam/zero_grad单独计时。
- PyTorch：[bench/profile_torch.py](../bench/profile_torch.py)。前向每层、总反向、Adam和整步用`perf_counter_ns`计时，预热3批后20批取中位数。反向细分用`torch.profiler`对20个训练步累计各反向叶算子的 self CPU time后除以20；`aten::convolution_backward`等按输入形状区分第一/第二层。C++为实际 CPU 墙钟，PyTorch前向/整步也是墙钟；PyTorch反向细分是 profiler 核时间，二者不能逐位相加，整步对比以墙钟为准。
- PyTorch使用已保存的正式CNN权重并处于train模式（Dropout开启），Adam同配置；这只是计时，不更新我们交付的模型。
- 原始文件：`docs/evidence/v0.7.1-c-profile.txt`、`v0.7.1-torch-profile.txt`、`v0.7.1-torch-profile.json`（含完整profiler事件和wall_ms）、`v0.7.1-torch-profile.profiler.json`（完整shape分组事件）。

## 一、整步与粗分项（中位数，毫秒/batch）

| 组件 | 自研 C（ms） | 占自研总时间 | PyTorch（ms） | 自研/PyTorch |
|---|---:|---:|---:|---:|
| 前向9层＋损失（各项合计） | 31.849 | 40.3% | 6.3895 | 5.0×慢 |
| 反向全部（墙钟/图总） | 47.220 | 59.8% | 4.7102 | 10.0×慢 |
| Adam step | 0.1001 | 0.13% | 0.6228 | **6.2×快** |
| zero_grad | 0.0038 | 0.005% | 0.0483 | **12.7×快** |
| **整步合计** | **79.0** | 100% | **11.8271** | **6.68×慢** |

自研79ms与完整训练日志稳态约82～85ms/batch一致，差值是数据拷贝、调度/日志等外围。

## 二、自研 C：逐层前向与反向

每行是对应算子调用耗时，包含其内部的 OpenMP 并行区。前向合计这里含损失；反向合计不含优化器和梯度清零。

| 层/操作 | forward ms | 占比 | backward ms | 占比 |
|---|---:|---:|---:|---:|
| Conv1（1→32） | 2.0915 | 2.65% | 5.0205 | 6.36% |
| ReLU1 | 1.0389 | 1.32% | 2.5641 | 3.25% |
| MaxPool1 | 1.9176 | 2.43% | 1.6321 | 2.07% |
| Conv2（32→64） | **23.784** | **30.11%** | **34.068** | **43.13%** |
| ReLU2 | 0.4000 | 0.51% | 1.0488 | 1.33% |
| MaxPool2 | 0.9306 | 1.18% | 0.1526 | 0.19% |
| Flatten | 0.0355 | 0.045% | 0.0244 | 0.031% |
| Dropout(训练) | 0.8673 | 1.10% | 0.7167 | 0.91% |
| FC(1600→10) | 0.7709 | 0.98% | 1.9931 | 2.52% |
| 损失 / zero_grad / Adam | 0.0124 / 0.0038 / 0.1001 | — | — | — |

**关键发现：**

- **Conv2 forward 23.784ms + backward 34.068ms = 57.852ms，占整步73.2%。**
- 加上 Conv1，两层卷积合计 **64.96ms，占82.2%**。
- 反向总47.22ms，其中Conv2反向单独34.07ms，占整步43.1%，是最贵的单个计算。
- Adam仅0.100ms、Dropout反向0.717ms、Flatten等已经很小；先优化它们收益有限。下一轮应集中改Conv2前向与反向的GEMM微内核/缓存复用。

## 三、PyTorch 分项参照

### 前向（墙钟中位数）

| 层 | PyTorch ms |
|---|---:|
| Conv1 | 0.6050 |
| ReLU1 | 0.2178 |
| MaxPool1 | 2.0587 |
| Conv2 | 1.0314 |
| ReLU2 | 0.0943 |
| MaxPool2 | 0.4572 |
| Flatten | 0.0243 |
| Dropout | 1.7221 |
| FC | 0.1140 |
| 损失 | 0.0647 |

PyTorch的前向里 MaxPool1 和 Dropout 反而比卷积贵；oneDNN卷积很快（Conv2 forward约1.03ms）。

### 反向叶算子（profiler self CPU，平均每步）

| 层/操作 | PyTorch ms | 自研 C ms | 自研/PyTorch |
|---|---:|---:|---:|
| Conv1 backward | 0.8092 | 5.0205 | 6.20×慢 |
| ReLU1 backward | 0.8597 | 2.5641 | 2.98×慢 |
| MaxPool1 backward | 0.2808 | 1.6321 | 5.81×慢 |
| Conv2 backward | **1.6809** | **34.068** | **20.27×慢** |
| ReLU2 backward | 0.1071 | 1.0488 | 9.79×慢 |
| MaxPool2 backward | 0.0704 | 0.1526 | 2.17×慢 |
| FC backward（mm+mm+sum） | 0.1023 | 1.9931 | 19.48×慢 |

PyTorch各反向叶算子之和约4.58ms，总反向墙钟4.7102ms，余下约0.13ms含Dropout/Flatten反向与autograd调度。自研显式Dropout+Flatten反向约0.741ms。两边粒度不完全相同，因此不把这几项强行逐项算倍率。

### 同为墙钟的前向逐层倍率

| 操作 | 自研/PyTorch 耗时比 |
|---|---:|
| Conv1 fwd | 3.46×慢 |
| ReLU1 fwd | 4.77×慢 |
| MaxPool1 fwd | **0.93×（略快）** |
| Conv2 fwd | **23.06×慢** |
| ReLU2 fwd | 4.24×慢 |
| MaxPool2 fwd | 2.04×慢 |
| Flatten | 1.46×慢 |
| Dropout fwd | **0.50×（约快2倍）** |
| FC fwd | 6.76×慢 |
| 损失 | **0.19×（约快5倍）** |
| Adam | **0.16×（约快6倍）** |
| zero_grad | **0.08×（约快12倍）** |

## 四、优化结论

1. 自研整体慢约6.68倍，但**不是所有组件都慢**：Adam、zero_grad、损失、Dropout前向不慢；问题主要是卷积与部分矩阵乘/激活的反向。
2. 下一步最高优先级是 **Conv2 forward + backward**（73.2%）：用寄存器/cache分块提高卷积核和im2col数据复用，同时对dW/dCol复用同一分块GEMM内核。只改前向最多触及约30%时间；必须同时优化反向才能明显缩短整步。
3. 次要优先级：Conv1、ReLU1/2反向、FC反向。它们的绝对耗时小得多，等Conv2降下来后才值得继续处理。
4. 不建议先调Adam或Dropout——它们已经比PyTorch参考更快，收益空间很小。

## 五、v0.9 进一步细化：Conv2 backward 内部四阶段

日期：2026-12-28。在 `conv2d.c` 中加入默认关闭的 `QueryPerformanceCounter` 诊断计数（`nn_conv2d_profile_enable/reset/read`），只在 bench 中打开；正式训练不启用。20次中位数，batch128，OMP8：

| Conv2 backward 阶段 | 耗时 ms | 占Conv2反向 | 说明 |
|---|---:|---:|---|
| db | 0.0746 | 0.28% | 对dY按通道求和，很小 |
| dW | **5.3166** | **20.15%** | 已较高效的点积+规约 |
| dCol | **20.083** | **76.10%** | **绝对大头** |
| col2im | 0.8273 | 3.13% | 重叠scatter |
| 四项合计 | 26.3015 | 99.67% | 外层总计时26.389ms，差0.087ms为计时/调用开销 |

同一轮外层计时：整步64.01ms，Conv2 forward18.418ms，Conv2 backward26.389ms，与前次64.14/18.633/25.924吻合。CTest仍13/13；诊断开关关闭时不影响计算路径。

**新结论**：之前把 `dCol` 拆成K方向多行累积没有提速，原因更清楚了——它本来就在20ms里反复写回大块dCol缓冲，多行同时写让缓存更差。真正应改的是**减少dCol的反复读写**：把dY从NCHW重排为`[P,OC]`连续布局，权重预排成`[K,OC]`，然后按k/p输出块对OC=64做点积/SIMD，每个dCol元素只在最后写一次，而不是每经过一个oc就写一次。这属于真正的布局+微内核改造，不再继续叠加普通C循环块。
