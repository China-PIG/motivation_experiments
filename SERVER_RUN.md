# 在服务器运行 ALFWorld 记忆实验

两个系统共用 ALFWorld 的文本环境、动作代理和训练轨迹。默认从官方 `train` 和 `valid_unseen` 按六类任务分层各抽 24 个实例，两个系统评测同一批 `valid_unseen` 任务。环境的 `won` 信号决定是否成功。评测阶段冻结记忆，任务日志保存实际注入的条目，可据此挑选后续重放案例。

## 安装和准备数据

把 `run_alfworld.py` 放到 Linux 服务器的一个新目录，然后在该目录执行。建议使用 Python 3.11。TextWorld 若需源码构建，要有 C 编译器和 `make`。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install 'alfworld==0.4.2' 'textworld[pddl]==1.8.0' openai pyyaml requests termcolor

mkdir -p upstream
git clone https://github.com/google-research/reasoning-bank.git upstream/reasoning-bank
git -C upstream/reasoning-bank checkout ed80611788292ea739f1effd31f16c53823b8a0d
git clone https://github.com/LeapLabTHU/ExpeL.git upstream/ExpeL
git -C upstream/ExpeL checkout e41ec9a24823e7b560c561ab191441b56d9bcefc

export ALFWORLD_DATA="$PWD/alfworld-data"
alfworld-download --data-dir "$ALFWORLD_DATA"
```

如果服务器已有数据，把 `ALFWORLD_DATA` 指向包含 `json_2.1.1/train` 和 `json_2.1.1/valid_unseen` 的目录即可。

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

python -u run_alfworld.py \
    --data "$ALFWORLD_DATA" --model "$MEMORY_MODEL" --out runs/alfworld-seed42 \
    --train 24 --eval 24 --steps 20 --retries 2 --seed 42 \
    --rb-feedback environment
```

在同一服务器再次运行时，请指定新的 `--out`。`--rb-feedback judge` 可改用模型判断轨迹成败。默认两套系统以相同的环境反馈建立记忆。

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
