# 实测基线

## 原创 C++ MLP（大一作品）

- 源码：`legacy/original_mnist_mlp/mnist_mlp.cpp`，SHA-256 `F4DA04A3DBF8F7DA72383817EC5DBB4138CEE72F2AF30114B6528FB97FAA82BC`。
- Visual Studio 2026，Release x64 重新编译原版成功。
- 未改路径版本运行退出码 1：硬编码的 `C:/Users/Lenovo/...` 不存在。
- 只在临时副本修改两处数据文件名后，三次重复运行：10.202、10.147、10.197 秒；正确数 4,812、4,801、4,821 / 5,000；平均准确率 96.2267%。
- 口径：训练集末尾 5,000 张留出评估，不是官方测试集。朴素单线程逐样本训练，有效算力粗估约 2 GFLOP/s。

## PyTorch CNN（对照基线）

- 结构：Conv(1→32,3×3)+ReLU+MaxPool2 → Conv(32→64,3×3)+ReLU+MaxPool2 → Flatten1600 → Dropout0.5 → Linear1600→10，34,826 参数。
- Python 3.10.4、torch 2.7.1+cpu、NumPy 2.2.6、CPU 8 线程；Xavier 均匀初始化、Adam(lr=0.001, eps=1e-7)、batch128、15轮、seed42。
- 划分：训练 54,000、验证 6,000、官方测试 10,000（仅最终评估一次）。
- 结果：官方测试正确 9,914/10,000，准确率 **99.14%**，错误率 0.86%，损失 0.025237，Macro-F1 0.991322。
- 训练 80.99 秒（平均 5.398 秒/轮），全流程 84.14 秒。
- 外部参考：Keras 官方 Simple MNIST convnet 文档示例 99.19%；LeCun 1998 LeNet-5 测试错误率 0.95%。
- 权重经严格要求重新加载后复测指标一致。
