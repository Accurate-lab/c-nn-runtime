# c-nn-runtime

自研的轻量顺序神经网络训练/推理运行时。当前正在从零构建，实际状态以 `git tag`、测试日志和 `docs/progress.md` 为准。

## 方案与工具链

- 设计基线：[方案 v2](<../c-nn-runtime方案_v2.md>)
- 实施路线：[完整实施路线](<../c-nn-runtime完整实施路线.md>)
- 工具链：**Visual Studio 2026（MSVC v145）+ CMake 4.3 `Visual Studio 18 2026` 生成器，x64**。
- 语言分层：C99 核心和算子内核 → 稳定 C ABI → C++20 薄外观层。

## 构建

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## 目前状态

见 [docs/progress.md](docs/progress.md)。未通过测试的功能不会写入已完成列表。
