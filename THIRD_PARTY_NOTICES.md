# 第三方代码与资源说明

## Isaac Lab

本项目基于 Isaac Lab 项目模板及相关示例扩展，保留原文件中的版权和 SPDX 声明。

- 上游项目：https://github.com/isaac-sim/IsaacLab
- 上游贡献者：https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md
- 上游许可证：BSD-3-Clause，完整正文与版权声明保留于本项目根目录 [LICENSE](LICENSE)。

## 软件依赖

Isaac Sim、skrl、PyTorch、Viser 及其他依赖按各自发行版附带的许可证和条款使用。本项目代码的 BSD-3-Clause 许可不替代这些依赖的许可。

## 模型、motion 与 checkpoint

根目录 LICENSE 适用于本项目代码，不自动授予第三方模型、mesh、纹理、动作数据或预训练权重的使用与再分发权。

本项目使用或支持 Isaac 人体资产、骨骼与外骨骼 USD/MJCF 资源，以及来自 LAFAN1、AMC 等来源的动作数据。资源的转换格式和在本项目中的保存位置不改变原有许可；各具体资源的作者、来源及授权应以其随附说明为准。

对外发布独立资源包或 checkpoint 时，应随包提供：

- 原始来源、作者和获取地址，以及适用的许可证或授权说明。
- 转换、重定向或修改说明，并保留原资源要求保留的声明。
- checkpoint 对应的任务、代码版本、训练配置、所需人体基座与训练数据来源；权重的发布还需符合相关来源的条款。

尚未确认再分发授权的资源，先提供原始获取地址和准备步骤。将资源放入 GitHub Releases 或其他下载站点不会改变其许可范围。
