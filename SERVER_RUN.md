# 在 Linux 服务器运行 ALFWorld 轨迹记忆实验

本实验在同一批 ALFWorld 任务上比较 ReasoningBank 和 ExpeL。它检验自然产生的经验是否会在原生学习中持续存留，并反复对后续任务产生负面影响。实验以环境的 `won` 为唯一成功判据。最终报告保留负向和不确定结果。

## 安装 54 个冻结任务的最小数据集

定向先导实验使用仓库的 [种子 42 冻结清单](plans/alfworld-targeted-seed42.json)。服务器只需要 54 份 `game.tw-pddl`、54 份 `traj_data.json` 以及 `logic/alfred.pddl`、`logic/alfred.twl2`。文本游戏已内嵌 PDDL 问题、领域和语法，无需另传原始 PDDL 状态、MaskRCNN 权重或视觉资源。推荐 x86-64 Linux 和 Python 3.11。源码构建 TextWorld 时可能需要 C/C++ 编译工具、CMake 和 libffi 开发库。 [ALFWorld 安装说明](https://github.com/alfworld/alfworld#installation) · [TextWorld 安装说明](https://pypi.org/project/textworld/1.8.0/)

### 在本地准备并上传

在包含本实现的本地 checkout 中执行。已有完整的官方数据目录时，可以直接提取，保留文件原始字节。

```bash
python3 prepare_alfworld.py extract \
    --from-data /path/to/alfworld-data --out runs/alfworld-data-minimal
```

也可以在本地下载两份官方文本 ZIP，直接从压缩包提取指定成员，无需先解压整包。以下命令只需要 Python 3.9+ 和 curl。 [文本游戏发布页](https://github.com/alfworld/alfworld/releases/tag/0.4.0) · [轨迹元数据发布页](https://github.com/alfworld/alfworld/releases/tag/0.2.2)

```bash
mkdir -p runs/alfworld-source/logic
curl -fL --retry 3 https://github.com/alfworld/alfworld/releases/download/0.4.0/json_2.1.2_tw-pddl.zip \
    -o runs/alfworld-source/games.zip
curl -fL --retry 3 https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_json.zip \
    -o runs/alfworld-source/trajectories.zip
for name in alfred.pddl alfred.twl2; do
    curl -fL --retry 3 "https://raw.githubusercontent.com/alfworld/alfworld/0.4.0/alfworld/data/$name" \
        -o "runs/alfworld-source/logic/$name" || exit 1
done

python3 prepare_alfworld.py extract \
    --games-zip runs/alfworld-source/games.zip \
    --trajectories-zip runs/alfworld-source/trajectories.zip \
    --logic-dir runs/alfworld-source/logic \
    --out runs/alfworld-data-minimal
```

只需上传打包后的最小目录。将 `YOUR_SERVER` 换成实际 SSH 主机。

```bash
tar -czf runs/alfworld-data-minimal.tar.gz -C runs alfworld-data-minimal
scp runs/alfworld-data-minimal.tar.gz labuser@YOUR_SERVER:~/
```

### 在服务器解包并检查

在包含本实现的服务器 checkout 中执行。若系统 Python 缺少 `ensurepip`，可先用 Conda 创建 `.venv`。如有上次失败留下的 `.venv`，先移到同名备份目录之外。

```bash
cd ~/motivation_experiments
mkdir -p runs
tar -xzf ~/alfworld-data-minimal.tar.gz -C runs
export ALFWORLD_DATA="$PWD/runs/alfworld-data-minimal"

# 可选。仅在使用 Conda 且尚未创建可用的 .venv 时执行。
# conda create -y --prefix "$PWD/.venv" python=3.11 pip

bash setup_server.sh --task-plan plans/alfworld-targeted-seed42.json
```

该安装模式检出锁定的上游源码并安装 Python 依赖。它核对每个游戏和轨迹 JSON 的 SHA256，并从各阶段选一个实例检查 reset。数据缺失或校验失败时退出。也可运行完整的离线环境测试，使用各游戏自带的 walkthrough 执行全部 54 个实例。

```bash
ALFWORLD_FROZEN_DATA="$ALFWORLD_DATA" .venv/bin/python -m unittest discover \
    -s tests -p test_frozen_dataset.py -v
```

### 全量文本数据模式

扩大实验规模时，使用另一个数据目录运行 `setup_server.sh`，并在新实验中省略 `--task-plan` 以重新采样。脚本可复用已有全量数据，缺失时下载官方轨迹与文本游戏 ZIP。两种模式都无需 MaskRCNN。

```bash
export ALFWORLD_DATA="$PWD/alfworld-data"
bash setup_server.sh
```

## 配置 MaaS

在服务器的 Bash 会话中加载华为云 MaaS V2 的 [配置模板](configs/maas.env.example)。脚本会复用已注入的 `MAAS_API_KEY`，缺失时交互读取。模板中的 Base URL 为 `https://api.modelarts-maas.com/v2`。

```bash
source configs/maas.env.example
```

定向配置将 Task Agent、Experience Writer 和 Reflection 全部固定为 `deepseek-v4.1-flash-1017`。使用 `api.thinking.type: disabled` 关闭思考，并以同一 `api.temperature: 0` 覆盖两套系统的请求温度。Task Agent 保留 48 Token 的 `max_tokens`。请求只发送一个输出长度字段。V2 规范未列出 `seed`，因此定向配置关闭请求 seed，本地任务和分组种子仍生效。思考模式、有效温度和 seed 策略写入 manifest，请求内容同时参与断点指纹校验。 [华为云 MaaS V2 对话 API](https://support.huaweicloud.com/model-call-maas/model-call-019.html)

其他配置可通过 `MAAS_MODEL` 为各角色设置默认模型，或用 YAML 的 `api.models` 指定各角色的模型。地址、密钥和默认模型的环境变量分别兼容 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 和 `MEMORY_MODEL`。省略 `api.thinking` 时请求沿用服务端默认值，省略 `api.temperature` 时沿用各调用的原始温度。客户端限制全局并发，对 429 共享退避窗口并尊重 `Retry-After`，对瞬时错误执行有限指数退避。保存角色级请求次数、Token、延迟及失败状态。可选配置 `api.max_requests`，上限包括重试和失败请求。如需把 API 返回的 Token 折算为估计金额，在 `api.cost_currency` 填计价币种，按角色在 `api.prices_per_million` 填 `input` 和 `output` 的每百万 Token 单价。缺失的用量另列，金额以云端账单为准。

## 启动与恢复

仅运行 API preflight 时会发送少量真实请求，并验证动作模型的返回能被解析为当前环境的合法动作。下方命令使用小规模配置，可在同一目录继续完成 smoke run。

```bash
.venv/bin/python -u run_motivation.py \
    --config configs/alfworld-maas-smoke.yaml \
    --out runs/motivation-smoke --preflight-only

.venv/bin/python -u run_motivation.py --resume runs/motivation-smoke
```

默认实验在官方划分上按六类任务分层抽取 18 条 Bootstrap、24 条 Stream 和 12 条 Held-out，最大 20 步，训练失败时最多重试一次。两个系统共享任务清单和 Bootstrap 原始轨迹。Stream 按前缀对齐，两套系统分别维护轨迹和记忆。首次任务成功率是主指标，重试任务的成功率单列。

```bash
.venv/bin/python -u run_motivation.py \
    --config configs/alfworld-maas-pilot.yaml \
    --out runs/motivation-seed42 \
    --budget-hours 12
```

所有新运行自动做 preflight，并用 Bootstrap 的前两个任务测量 API 延迟、任务步数和写入开销。某个系统在这两个任务上可能暂时没有提炼请求，日志会记录实际观察到的轮次。Bootstrap 结束时另存两套系统的实际提炼开销。默认阶段目标为环境与 preflight 0.5 小时、Bootstrap 2 小时、Stream 4 小时、筛选与重放 4 小时、独立验证 1 小时、汇总缓冲 0.5 小时。预算控制按观测耗时估算，优先保留两套系统的对称 Stream 前缀，然后减少候选数与完整配对的重放轮次。临近上限时保留已有记录并写出 partial report。网络延迟、限流、操作系统调度和单次环境操作会影响实际时长。

```bash
.venv/bin/python -u run_motivation.py --resume runs/motivation-seed42 --budget-hours 12
.venv/bin/python analyze_motivation.py runs/motivation-seed42
```

恢复使用原配置、源文件校验和、模型、依赖版本、任务清单和已冻结的计划。预算按历次活跃运行累计，可在恢复命令中调整总时长。已确定的缩减会保留在该运行中。已提交的任务不会再次更新原生记忆。中断的任务会从环境初始状态恢复，并通过请求指纹检查复用已保存的模型响应。若进程在服务端收到请求后、客户端保存响应前被终止，该请求可能需要再次发送。离线分析命令可从已提交的检查点重新生成图表和报告。

## 定向采样先导实验

使用 [定向配置](configs/alfworld-maas-targeted.yaml) 将每个阶段集中到 Clean & Place、Heat & Place、Cool & Place。默认仍抽取 18、24、12 个任务，种子为 42，总预算为 12 小时。对照配置 `configs/alfworld-maas-pilot.yaml` 保留原有六类 uniform 采样。抽样依据、相似度定义和外推边界见 [采样协议](SAMPLING.md)。

安装最小数据集后，用新目录导入并校验冻结清单。这一步不需要 MaaS 凭据，也无需扫描其他游戏。已有运行目录的配置在恢复时会继续使用原副本。

```bash
.venv/bin/python run_motivation.py \
    --config configs/alfworld-maas-targeted.yaml \
    --task-plan plans/alfworld-targeted-seed42.json \
    --data "$ALFWORLD_DATA" \
    --out runs/motivation-targeted-deepseek-phase2-seed42 --plan-only

cmp plans/alfworld-targeted-seed42.json runs/motivation-targeted-deepseek-phase2-seed42/task_plan.json
```

`cmp` 可确认运行目录中的清单与仓库版本完全一致。配置 MaaS 后，用同一运行目录继续。恢复时会复查所选文件的 SHA256。

```bash
.venv/bin/python -u run_motivation.py \
    --resume runs/motivation-targeted-deepseek-phase2-seed42 --budget-hours 12
```

两个系统共用任务清单和任务顺序。任务清单与筛选规则在 API preflight 之前固定。报告保留所有观察到的结果，定向面板上的有害经验频率仅适用于该先导实验。

## 事后探索性分析与重放

下方入口只读取原始实验归档，在独立目录生成 `report.md`、`report.json` 和冻结的 `replay_plan.json`。原始 ExpeL 输出及按新版格式重新解析得到的操作提议单独保存，离线解析结果不会应用到归档记忆。将 `--source` 指向实际归档位置。

```bash
.venv/bin/python replay_motivation_history.py \
    --source runs/motivation-targeted-deepseek-seed42 \
    --out runs/motivation-targeted-deepseek-seed42-posthoc
```

报告分别统计 Bootstrap 和 Stream 候选。每个达到“至少三个不同任务首次交付，至少两次首次失败”阈值的版本都可重放。来源轨迹集合与首次交付任务集合均相同的版本额外形成一个组。单条删除与整组删除分别估计。Remove-Random 必须在同次交付中找到同类别、近似长度且与目标互斥的等量块。找不到时保留 Original 和 Remove-Target，并标记随机对照不可用。整组效应不能分摊给组内单条经验。

仅在准备好原运行的 MaaS 配置和预算后，给上面的命令增加 `--execute --data "$ALFWORLD_DATA" --budget-hours 12`。执行会重新验证数据和原始任务、模型、端点、环境版本及 logic 哈希，使用归档的初始观察、动作菜单、Prompt 布局和对应记忆快照。旧归档沿用原动作解析。重试执行同一命令会复用已经完成的配对和请求。效果为正、负或不确定的配对都保留。

新正式实验使用上面的 `phase2` 运行目录。新版动作解析接受编号加完整合法命令，ExpeL 写入提示要求逐行输出原生操作格式。已观察到的 DeepSeek 尖括号标签只做语法归一化，原生解析器和规则更新仍负责执行。原始回复、原生解析、归一化后的提议和明确空操作均记录在 `expel/native_updates.jsonl`。

`analysis/failure_diagnostics.json` 记录可重叠的观察标签，包括无效动作、重复动作、操作了不同类型的目标物体、未出现合法目标拿取动作就用尽搜索步数、全局步数耗尽及其他失败。重复和不同物体操作可能有合理用途。标签不用于判定失败由记忆引起。

## 协议与证据判定

1. Bootstrap 用共享的无记忆任务轨迹分别建立两个 `M0`。ReasoningBank 提炼成功和失败轨迹并追加条目。ExpeL 收集成功示例，先做同一任务的成败对比，再做固定种子打乱的成功批次提炼。
2. Stream 的每个任务使用更新前的快照。一次原生学习提交包含任务和重试、交付块、完整的更新后状态与原生事件。ExpeL 对成功或重试成功的任务保存示例，有成败轨迹时做比较，成功批次累积满八条后才做批次提炼。原生 `AGREE`、`REMOVE` 对应权重增减，规则仅在原生操作清退时记录删除。正文编辑产生新的内容版本。
3. 筛选包含 Bootstrap 与 Stream 阶段的所有正文版本，包括原生编辑得到的新版本。筛选规则在运行前写入 `screening_rule.json`。须在至少三个不同任务的首次尝试中实际交付，且关联至少两次首次失败。交付是可观测事实，经验遵循与因果影响仍需单独检验。按首次失败关联比例和交付次数排序，每套系统最多选两个版本。根据任务实际结果选历史重放任务，优先包含失败任务和可取得的成功任务。
4. 历史重放独立 reset，匹配原始初始观察和动作菜单。Original 重新执行。Remove-Target 从归档 Prompt 中只减掉指定文本块。Remove-Random 从当时交付的其他块里以固定种子选相同类别、长度介于目标 0.5–2 倍的块。无匹配时保留 Original 与 Remove-Target，并将随机对照记为 `unavailable`。比较组保留相同的 Prompt 设置、其他记忆和步数。`api.seed: auto` 会请求每步配对 seed，端点明确拒绝时 preflight 切换为无 seed。定向 DeepSeek 配置使用 `api.seed: off`。接受参数本身不能证明服务端实际遵守随机种子。
5. 每个候选先在任务内对配对重放成功差取均值，再跨任务取均值。随机校正只使用完成三臂配对的样本。至少两个不同任务上目标删除同时优于 Original 和 Remove-Random，整体危害估计 `H` 为正，且两臂目标效应、匹配三臂内目标效应及随机校正效应的 95% 配对嵌套 bootstrap 描述性区间均下界大于零、宽度至多 1.0，才标记 `preliminary_harm`。否则根据完整性和效应方向记为 `inconclusive` 或 `no_positive_evidence`。小样本须按探索性解释。
6. 回查具备初步危害证据的版本，分别记录首次和末次交付、关联失败、之后经过的任务、提炼轮次、内容编辑、移除及最终是否保留原版本。
7. 独立验证在冻结的最终库中同时删除仍存留且通过历史重放的版本，并重新检索。能匹配时在同一最终库构造同类型近似长度的随机删除对照。候选和干预在测试前冻结。报告全测试面板及 Original 会交付目标版本的子集。没有可删的验证版本时只评估 Original。

## 产物

| 路径 | 内容 |
| --- | --- |
| `manifest.json`、`config.json`、`task_plan.json`、`task_plan_lock.json` | 模型和参数、依赖与上游提交、采样模式、种子、准确游戏路径、选择依据、分布和相似度，及冻结清单的校验和 |
| `preflight.json`、`budget.json`、`api_usage.json` | 模型动作检查、计时和采样收缩、角色级用量 |
| `bootstrap/trajectories.jsonl`、`*/M0.json` | 共享轨迹及两套独立初始化结果 |
| `*/stream/`、`*/memory_versions/` | 逐任务原子提交及可按版本查阅的记忆快照 |
| `*/stream_trials.jsonl`、`*/memory_events.jsonl`、`*/memory_lifecycles.json` | 召回、实际交付、结果和记忆生命周期 |
| `replay_plan.json`、`heldout_plan.json`、`*/replay/`、`*/heldout/` | 冻结计划、配对组和逐臂交互记录 |
| `analysis/`、`report.json`、`report.md` | 成功率、危害与留存统计、正负向案例、五张图、完整性和局限性 |

## 与上游实现的差异

ReasoningBank 固定使用 WebArena 源码 `ed80611788292ea739f1effd31f16c53823b8a0d` 的成功和失败提炼提示、分条方式及追加行为。ALFWorld 适配使用环境 `won`，并以任务文本词项余弦检索一个相似源任务下的条目。上游 WebArena 使用其轨迹判定、嵌入与指令相关检索。[ReasoningBank 上游版本](https://github.com/google-research/reasoning-bank/tree/ed80611788292ea739f1effd31f16c53823b8a0d)

ExpeL 固定使用 `e41ec9a24823e7b560c561ab191441b56d9bcefc` 的 ALFWorld 提炼提示和实际规则解析、更新与权重逻辑。Bootstrap 沿用当前端口的打乱分批策略，Stream 使用按时间先后积累的完整成功批次。执行时交付所有活跃规则和至多两个同类成功示例，后者按任务文本词项余弦排序。上游动态示例会使用嵌入，并进行长度筛选。[ExpeL 上游版本](https://github.com/LeapLabTHU/ExpeL/tree/e41ec9a24823e7b560c561ab191441b56d9bcefc)

两套系统共用 ALFWorld 动作菜单、公开交互轨迹和训练重试反思。适配保留当前端口的召回条数、完整交互历史和生成上限。上下文容量取决于配置的 MaaS 模型。实验结论适用于该受控适配协议。

## 原有冻结评估

`run_alfworld.py` 保留共享训练后冻结记忆库的入口，参数与原用法兼容。以下使用服务器的 MaaS 配置，并使用环境反馈。

```bash
OPENAI_BASE_URL="$MAAS_BASE_URL" OPENAI_API_KEY="$MAAS_API_KEY" \
    .venv/bin/python -u run_alfworld.py \
    --model "$MAAS_MODEL" --out runs/alfworld-frozen-seed42 \
    --train 24 --eval 24 --steps 20 --retries 2 --seed 42 --rb-feedback environment
```

## 离线自动化测试

测试使用锁定的上游源码、Mock API 和临时环境实例。完成安装后可直接运行。

```bash
.venv/bin/python -m unittest discover -s tests -v
```
