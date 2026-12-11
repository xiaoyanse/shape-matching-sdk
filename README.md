# Shape Matching SDK

面向工业视觉定位的形状模板匹配 SDK。从参考图训练模板，在待测图中定位同类目标，并返回位置、角度、尺度和匹配分数。适用于工件定位、姿态估计和同帧多模板匹配。

A shape-template matching SDK for industrial vision on Windows x64. Train a model from a reference image and locate targets across rotation and scale through the C ABI, Python, or Rust.

**下载 v0.4.0（Windows x64，OpenCV 4.10）**

[CUDA 发布包（ZIP）](https://github.com/xiaoyanse/shape-matching-sdk/releases/download/v0.4.0/shape-matching-sdk-0.4.0-windows-x64-cuda.zip) · [SHA-256 校验文件](https://github.com/xiaoyanse/shape-matching-sdk/releases/download/v0.4.0/shape-matching-sdk-0.4.0-windows-x64-cuda.zip.sha256)

![形状匹配概念图，左侧是带参考轮廓的工件，右侧是旋转后的定位示意](docs/images/shape-matching-hero.png)

*AI 生成的概念图。青色标出参考轮廓，橙色示意匹配后的轮廓和中心。*

## 能力与支持范围

- **训练与复用**：支持矩形 ROI 和带孔多边形掩码。训练后的模型可导出、保存和重新加载。
- **目标定位**：支持旋转、尺度搜索及同帧多模型批量匹配，返回候选的中心、角度、尺度、边界与相似度。
- **模板检查**：可查询训练预算、建议轮廓、检查模型健康度，并用正负样本评估区分度。
- **运行环境**：当前构建和验证环境为 Windows x64。默认快速入门使用 CPU 构建，可通过 [GPU 构建脚本](scripts/build_gpu.ps1) 运行独立的 CUDA 构建及测试。

## 构建

以下命令以仓库默认分支为准。准备 Windows x64、MSVC C++ 工具链（含 Windows SDK）、CMake 3.21 或更高版本、Ninja、PowerShell 和 **OpenCV 5.0.0 C++ SDK**。Python 示例另需 Python 和 NumPy，后面的安装命令会按绑定包声明安装 NumPy。

从仓库根目录执行。请将第一行改为本机 OpenCV C++ SDK 的 x64 目录，构建前将其 `bin` 加入当前会话的 DLL 搜索路径。

```powershell
$opencvRoot = 'C:\opencv-5.0.0\opencv\build\x64\vc16'
$env:Path = "$(Join-Path $opencvRoot 'bin');$env:Path"
.\scripts\build_native.ps1 -OpenCvRoot $opencvRoot
```

脚本通过 `-OpenCvRoot` 定位 `lib/OpenCVConfig.cmake`。MSVC 自动发现失败时可用 `-VcVarsPath` 指定 `vcvars64.bat`。

构建完成后，`dist/runtime/` 包含 `visionforge_shape.dll`、配套 OpenCV DLL、第三方许可和 `runtime-manifest.json`。部署时使用整套运行库，Python 和 Rust 绑定会在加载时核对文件哈希和 C ABI 版本。

## 快速开始 / Quick start

下面的 Python 示例在进程内生成测试图，依次演示模板训练、加载、单帧匹配和批量匹配，无需准备图片或模型。

```powershell
python -m venv .\bindings\python\.venv
$python = ".\bindings\python\.venv\Scripts\python.exe"
& $python -m pip install .\bindings\python
$env:SHAPE_SDK_RUNTIME = (Resolve-Path .\dist\runtime).Path
& $python .\examples\python\train_match_batch.py
```

运行成功后会打印单帧目标的最佳分数和中心坐标，以及同帧批量匹配的结果。输入图像为连续的 8 位三通道 BGR 数据，坐标原点在左上角。分数用于相似度排序和阈值过滤，取值 0–100。

| 接入方式 | 从这里开始 |
| --- | --- |
| Python | [完整示例](examples/python/train_match_batch.py) / [绑定源码](bindings/python/shape_sdk) |
| C / C++ | [C ABI v3 头文件](include/shape_matching.h) / [动态加载指引](examples/README.md) |
| Rust | [Cargo 绑定](bindings/rust/shape-sdk) / [可运行的训练与匹配测试](bindings/rust/shape-sdk/tests/conformance.rs) |

## 基准与回归

![四帧合成基准匹配耗时依次为 11.2、5.8、11.1 和 9.9 毫秒，四帧均通过](docs/images/synthetic-benchmark-latency.png)

图中是 Windows x64 CPU 构建在 1280 × 960 合成帧上的一次本机实测。训练 13 个位姿用时 644.4 ms。三帧有锚目标，中心偏差最大为 0.14 px。第二帧预期无锚，实际无命中。

从快速开始的同一 PowerShell 会话运行四帧合成基准：

```powershell
& $python -m pip install ".\bindings\python[benchmark]"
& $python .\benchmarks\run_facts.py
```

基准分别检查目标是否在场、命中中心是否达到像素容差，并输出训练和匹配耗时。数据、预期结果和来源见[合成基准说明](benchmarks/shape-facts-v1/README.md)。实际项目可用自己的图像测量精度与耗时。运行 Python 主链门禁前，请让 `python` 指向已安装 NumPy 的环境。原生测试、Python 主链、Rust 回归和 GPU 验证入口见[贡献指南](CONTRIBUTING.md#验证入口)。

## 兼容性与迁移

升级时按同一构建的整套运行库换装。带 OpenCV 版本标记的模型要求运行库使用同一 OpenCV 版本。旧模型的兼容规则、检测参数迁移和多边形接口见[集成与迁移指南](docs/integration.md)。

本文的构建要求对应默认分支源码。历史标签的依赖和交付内容请以对应版本的[更新日志](CHANGELOG.md)及 [GitHub Releases](https://github.com/xiaoyanse/shape-matching-sdk/releases) 为准。

## 致谢

感谢 [meiqua/shape_based_matching](https://github.com/meiqua/shape_based_matching) 的作者和贡献者。SDK 的形状匹配内核基于该项目的 line2Dup 实现。上游版本和本地修改见[引入版本清单](vendor-integrity.json)及[上游补丁记录](UPSTREAM_PATCHES.md)。

感谢为本 SDK 提供代码、测试、问题报告和文档改进的贡献者。

## 贡献与许可

问题和建议可在 [GitHub Issues](https://github.com/xiaoyanse/shape-matching-sdk/issues) 提交。复现报告请附 SDK 版本、运行环境、最小步骤和可公开分享的样本。开发流程见[贡献指南](CONTRIBUTING.md)。

第三方组件的许可证和署名见[第三方声明](THIRD_PARTY_NOTICES.md)。仓库目前未声明 SDK 自身的项目级许可证。
