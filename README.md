# 激情语音工作台

基于 **IndexTTS-2.5 / T8star-Aix Desktop 源码**实现的配置与运行入口。首版目标：中文配音、声音克隆、可保存的风格与批量流程；直播随后接入。开发与正式部署资源分别安排。

现有实现提供 `init`、`status`、`serve`、`seed-voices`、`synthesize`：复用上游角色库和WebUI/API，管理本地配置、起始声音风格、生成WAV与请求记录。音色、情绪和真人感仍需以实际输出试听验收。

从[运行指南](docs/运行指南.md)开始安装和使用；查看[实施状态](docs/实施状态.md)确认当前真正通过的范围。换机试用时解压源码部署包，把模型ZIP放在旁边，双击 `setup.cmd` 安装，之后用 `start.cmd` 启动。默认本地入口为 `http://127.0.0.1:7861`。

| 入口 | 用途 |
|---|---|
| [运行指南](docs/运行指南.md) | 安装、配置、运行、生成与问题定位 |
| [任务接续](docs/任务接续.md) | 在另一台机器继续开发时先读，包含任务约束与接续提示词 |
| [实施状态](docs/实施状态.md) | 当前完成项、阻塞与下一步；唯一现状记录 |
| [实施方案](docs/实施方案.md) | 架构、复用边界、实施阶段与验收条件 |
| [开发日志](docs/开发日志.md) | 已发生的执行与测试证据 |
| [文档约定](docs/文档约定.md) | 文档职责和更新规则 |
| [语音引擎调研](docs/项目调研.md)、[桌面底座核查](docs/桌面底座核查.md) | 选型与源码核查档案 |
| [源码清单](config/sources.lock.json)、[模型下载清单](config/model-downloads.lock.json) | 固定源码、权重来源与内容校验 |
| [配置样例](config/workbench.example.json)、[评测输入](samples/evaluation-cases.jsonl) | 可复用配置与声音测试输入 |

仓库保留固定版本的上游运行源码及原许可，二开修改保存在 `patches/`。模型、输出、个人素材与含密钥的本地配置不纳入源码提交。依赖锁文件按运行配置保存在 `config/`，实际环境与音质验证记录各自独立。

从GitHub下载源码ZIP或克隆后，同样可用 `setup.cmd`。找到模型ZIP会校验并解压；没有模型ZIP时，调用固定版本下载器从ModelScope下载缺失文件，已有完整模型直接复用。可用 `-ModelSource huggingface` 切换来源。对包内源码做了有意修改后，使用Python执行 `scripts/refresh_manifest.py` 更新源文件清单，再运行部署入口；发布时使用 `scripts/package_release.py` 重新生成部署包。
