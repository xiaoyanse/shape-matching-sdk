# 贡献指南

每项需求或缺陷对应一个仓库 Issue，动态进度只更新项目看板的 Status。建单可留空，实际开发团队按需在 Issue 记录负责人。事项迁移及交付边界见 [项目协作规范](.github/project-workflow.md)。

小改使用 Issue 和关联 PR。涉及模型容器格式、C ABI、绑定兼容或运行库换装的复杂变更，先复用仓内现有契约，按需补充设计与验收条件。从 Issue 和 PR 链接适用的 [C ABI 头文件](include/shape_matching.h)、[兼容和迁移说明](README.md)、[更新日志](CHANGELOG.md) 或仓内设计记录。

## 验证入口

当前验证在 Windows x64 本机执行。准备 [构建环境](README.md#构建) 及 Python（NumPy `>=2,<3`），在仓库根目录按改动范围运行：

- 原生 SDK 与 Python 主链运行 `./scripts/build_native.ps1 -BuildTests`。它核对 vendor、执行 C++ 测试、装配 `dist/runtime`，并对刚装配的运行库执行 Python 主链回归。
- Rust 绑定以同一份已装配运行库执行 `cargo test --locked --manifest-path bindings/rust/shape-sdk/Cargo.toml`。将 `SHAPE_SDK_RUNTIME` 指向装配好的运行库。诊断与模板审计测试还从固定路径加载，请先将同一套运行库文件分别复制到 `build/t2a/runtime` 和 `build/t2b/runtime`。
- 涉及匹配行为时运行[合成图基准](README.md#基准与回归)。涉及 CUDA 时使用 `./scripts/build_gpu.ps1 -Mode both` 对照 CPU 与 CUDA 构建并运行测试。记录环境、样本、运行结果和待验范围。
