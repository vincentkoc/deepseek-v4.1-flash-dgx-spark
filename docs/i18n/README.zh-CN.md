![一只手托着袖珍海洋，两头蓝鲸沐浴在斑驳的阳光下](../pocket-ocean.jpg)

# DeepSeek V4.1 Flash 1214 · 2× DGX Spark

用一根 ConnectX 线缆直连两台各配备 128 GB 内存的 Spark，通过一个兼容 OpenAI 的端点提供 DeepSeek 推理服务。

[![Python 3.11+](../badges/python.svg)](../setup.md#before-the-first-run) [![许可证：Apache 2.0](../badges/license.svg)](../../LICENSE) [![在 GitHub 上赞助](../badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · **简体中文** · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

TensorFold 将模型拆分到两块 GPU 上运行。每台 Spark 都从自己的 NVMe 硬盘读取各自负责的那一半 Engram 表。文本生成和工具调用共用两个槽位，每个槽位可容纳 131,072 个 token。视觉功能和会话保存功能均已关闭。

本方案基于 [Mia 的双 Spark 部署方案](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md)，使用单条 RoCE 链路、**2.92 bpw EXL3** 检查点、完整的专家路由和 DSpark。

## 快速开始

- [配置两台 Spark 及其直连链路](../setup.md)。使用 Mac 或 Linux 机器作为控制机，安装 Python 3.11+，并配好用于登录两台 Spark 的 SSH 密钥。
- 首次构建时，请在 **主节点上预留 900 GiB**、在 **从节点上预留 650 GiB** 的磁盘空间。
- 两块 GPU 都必须空闲。每台 Spark 至少需要 110 GiB 可用内存。

在控制机上的仓库根目录中复制示例配置文件，只需执行一次：

```sh
cp scripts/local.example.toml local.toml
```

在 `local.toml` 中，将 `leader` 和 `follower` 分别设为主节点和从节点的 SSH 别名。每个别名必须与对应 Spark 的短主机名一致。下载权重前，先检查两台机器的配置：

```sh
./prepare.sh --check
```

检查通过后，准备两台机器并启动服务。主节点会下载权重、构建推理引擎，再通过直连线缆将模型传给从节点。

```sh
./prepare.sh
./start.sh
```

在我们这两台机器上，首次加载耗时约 9½ 分钟。控制机会先启动从节点，然后检查两个 rank 的 RoCE 连接。接着，控制机会让模型计算 17 + 25，借此打开 Engram 表，再检查两个 rank 是否都从本地读取数据。

请等到出现 `Ready. The leader serves http://127.0.0.1:8888/v1`。停止服务或重启机器后，只需在原来的仓库工作目录中运行 `./start.sh`。

如需处理长提示词，请在准备阶段运行 `./prepare.sh --prefill-4k`。对于 32K token 的输入，[4K 分块预填充](../tuning.md#long-prompts) 使首段文本的返回时间中位数缩短了 **12.64%**。

## 发送请求

在主节点上运行以下命令，或先[设置端口转发](../setup.md#remote-clients)，再在控制机上运行：

```sh
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "Write a Python function to reverse a list."}],
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

在 `choices[0].message.content` 中查看返回的 Python 函数。

## 常用命令

| 命令 | 作用 |
| --- | --- |
| `./start.sh status` | 检查两个 rank 和主节点的 API。 |
| `./start.sh bench` | 在两台机器均空闲时运行 32K 检索测试，报告答案是否正确、首段文本输出延迟、预填充速率和总耗时。 |
| `./stop.sh` | 在两台机器均空闲时停止服务，先停主节点。 |
| `./start.sh` | 停止服务或重启机器后重新启动服务。 |
| `./start.sh restart` | 重启两个 rank，无需重启任何一台主机。 |

## 实测性能

[将预填充批次从 2K 调到 4K](../../README.md#measured-performance) 后，输入 32K 个 token 时，看到首段文字的等待时间中位数从 12.962 秒降至 **11.324 秒**。在一条 200 Gb/s 链路上，每种配置各测六轮。使用 4K 时，单个客户端生成文章的速度中位数为 **55.1 token/秒**，两个客户端合计为 **85.8 token/秒**。

在另一项独立测试中，模型从 122,923 个 token 的输入中找到了正确的 12 位字符代码。

这些硬件测试使用了我们本地环境专用的启动器。可移植脚本使用相同的模型和引擎输入参数，通过标准 OpenSSH 连接。我们另行测试了可移植版控制程序。

[测试结果与局限](../results.md) · [故障排查](../setup.md#troubleshooting) · [上游代码与调优](../tuning.md)

## 致谢

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) 提供了配置、[EXL3 模型包](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635)和补丁。[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) 提供了 Engram。运行时整合了 [TensorFold](https://github.com/ashhart/TensorFold)、[jayleaton 在 Spark 上的工作成果](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)和 [NVIDIA NCCL](https://github.com/NVIDIA/nccl)。详见 [NOTICE](../../NOTICE) 和 [LICENSE](../../LICENSE)。
