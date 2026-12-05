# 在服务器运行 ALFWorld 记忆实验

两个系统共用 ALFWorld 的文本环境、动作代理和训练轨迹。默认从官方 `train` 和 `valid_unseen` 按六类任务分层各抽 24 个实例，两个系统评测同一批 `valid_unseen` 任务。环境的 `won` 信号决定是否成功。评测阶段冻结记忆，任务日志保存实际注入的条目，可据此挑选后续重放案例。

## 安装和准备数据

在 Linux 服务器克隆仓库并运行初始化脚本。建议使用 Python 3.11。初始化需要访问 GitHub、PyPI 和 ALFWorld 的数据下载站点。若 TextWorld 从源码构建，系统上需要编译工具和 libffi 开发库。 [TextWorld 安装说明](https://pypi.org/project/textworld/1.8.0/)

```bash
git clone https://github.com/China-PIG/motivation_experiments.git
cd motivation_experiments
bash setup_server.sh
```

脚本会创建 `.venv`，拉取 `run_alfworld.py` 锁定版本的 ReasoningBank 和 ExpeL，并把 ALFWorld 数据下载到 `./alfworld-data`。末尾会从训练集和评测集各加载一个游戏并检查初始观察与动作列表。两行 `reset succeeded` 表示文本环境能启动。这一步无需启动模型服务。 [ALFWorld 数据下载说明](https://github.com/alfworld/alfworld#installation)

如果服务器已有 ALFWorld 数据，先 `export ALFWORLD_DATA=/path/to/alfworld-data` 再运行初始化，脚本会检查并复用该目录。目录须包含 `json_2.1.1/train`、`json_2.1.1/valid_unseen` 和 `logic`。如需指定 Python，可用 `PYTHON=/path/to/python bash setup_server.sh` 创建虚拟环境。

## 运行

在服务器配置已可用的 OpenAI 兼容地址、密钥和模型名。端点需要支持 Chat Completions，动作模式建议关闭服务端思考输出。

```bash
export OPENAI_BASE_URL='http://127.0.0.1:8000/v1'
export MEMORY_MODEL='你的服务所提供的模型名'
# 使用已注入的 OPENAI_API_KEY，或者在交互终端输入。
if [ -z "${OPENAI_API_KEY:-}" ]; then
    read -rsp 'Model API key: ' OPENAI_API_KEY
    export OPENAI_API_KEY
    printf '\n'
fi

.venv/bin/python -u run_alfworld.py \
    --model "$MEMORY_MODEL" --out runs/alfworld-seed42 \
    --train 24 --eval 24 --steps 20 --retries 2 --seed 42 \
    --rb-feedback environment
```

在同一服务器再次运行时，请指定新的 `--out`。`--rb-feedback judge` 可改用模型判断轨迹成败。默认两套系统以相同的环境反馈建立记忆。

### 使用本机 Qwen/vLLM

如果模型已用 `qwen-task` 注册在同一容器的 `127.0.0.1:8000`，并且端点无需密钥，可直接运行下列命令。`local` 是客户端需要的占位值。`--disable-thinking` 会为每次请求发送 `chat_template_kwargs.enable_thinking=false`。 [vLLM 参数说明](https://docs.vllm.ai/en/latest/features/reasoning_outputs/)

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=local \
    .venv/bin/python -u run_alfworld.py \
    --model qwen-task --disable-thinking --out runs/qwen-task-seed42
```

## 输出

| 文件 | 内容 |
|---|---|
| `manifest.json` | 参数、上游提交、训练和评测任务清单 |
| `train_trials.jsonl` | 两套系统共用的交互轨迹和任务结果 |
| `reasoningbank/memory_lifecycles.json`、`expel/memory_lifecycles.json` | 每条记忆的 `created_at`，按顺序记录的 `modified_at`，以及仅在删除时出现的 `deleted_at` |
| `*/memory_events.jsonl` | 逐个创建、修改、删除事件，带 UTC 时间、事件序号、更新轮次、稳定记忆 ID、来源轨迹和变更内容 |
| `expel/rule_updates.jsonl` | ExpeL 每轮提出的操作，包括未引起状态变化的轮次 |
| `*/eval_trials.jsonl` | 评测轨迹、是否成功及实际注入的记忆 ID 和内容 |
| `summary.json` | 训练成功数、各系统的评测成功率和事件计数 |

ExpeL 对规则正文和权重的变更都记为修改。权重降低到实际从活跃列表移除时才记录删除。原始成功示例单独标为 `example`，创建时间指它进入 ExpeL 示例库的时间。ReasoningBank 的基本写入流程是追加，预计只产生创建事件。用 `update_index` 计算经过的记忆更新轮次，用 `time_utc` 对应实际运行时间。一次 ReasoningBank 更新处理一条轨迹，一次 ExpeL 更新处理一个成败对照或一批成功轨迹。比较留存时，同时查看事件关联的源轨迹数量。

## 与原始实现的对应

这是共用 ALFWorld 环境的移植。ReasoningBank 复用官方成功和失败轨迹的提炼提示、分条方式及追加机制，应用到固定的 ALFWorld 训练轨迹池。ExpeL 复用官方批次提示、操作解析和规则更新代码，包含成功／失败对比、成功批次提炼及原始成功示例召回。两套系统使用共用的动作代理和基于任务文本的词项余弦检索，代替论文各自使用的代理和嵌入服务。结果适用于这个移植协议。
