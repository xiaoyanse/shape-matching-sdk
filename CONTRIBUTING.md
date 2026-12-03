# 贡献指南

每项需求或缺陷对应一个仓库 Issue，进度在 Project 更新。提交审查时关联 Issue，记录验证对象、命令和结果。事项迁移及交付边界见 [项目协作规范](.github/project-workflow.md)。

## 验证入口

当前验证在 Windows x64 本机执行。准备 [构建环境](README.md#构建) 及 Python（NumPy `>=2,<3`），在仓库根目录按改动范围运行：

- 原生 SDK 与 Python 主链运行 `./scripts/build_native.ps1 -BuildTests`。它核对 vendor、执行 C++ 测试、装配 `dist/runtime`，并对刚装配的运行库执行 Python 主链回归。
- Rust 绑定以同一份已装配运行库执行 `cargo test --locked --manifest-path bindings/rust/shape-sdk/Cargo.toml`。如果使用独立运行库目录，显式设置 `SHAPE_SDK_RUNTIME` 指向该目录。
- 涉及 GPU 或匹配行为时，按 [基准与回归](README.md#基准与回归) 选择相应验证，记录环境、样本和运行结果。缺少设备或样本时记录待验范围。
