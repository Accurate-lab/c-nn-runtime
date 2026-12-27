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
