# 本地小模型与云端混合推理的数据边界评估（V1.8 / #17）

本文档说明 `core/data_boundary.py` 的数据边界设计：六个流水线阶段在 `local_only` 与 `hybrid` 两种推理模式下的数据去向、模式切换与失败关闭规则、8 类敏感字段脱敏、`OutboundManifest` 外发清单披露，以及离线基准评估结果与复现命令。

## 1. 模块组成与职责边界

| 文件 | 作用 |
| --- | --- |
| `core/data_boundary.py` | 边界核心：模式与云端阶段白名单（`MODE_LOCAL_ONLY` / `MODE_HYBRID`、`PIPELINE_STAGES`、`CLOUD_ELIGIBLE_STAGES`）、六阶段清单 `STAGE_INVENTORY`、`require_cloud_allowed` 硬门禁与 `LocalOnlyEgressError`、8 类敏感字段脱敏（`redact_text` / `redact_payload`）、外发清单（`OutboundManifest` / `build_outbound_manifest` / `record_manifest` / `recent_manifests`）、以及本地启发式实现（`local_classify_intent` / `local_summarize_messages` / `local_proofread_messages` / `local_draft_replies` / `local_retrieve_messages`） |
| `app/settings.py` | 持久化 `inference_mode` 与 `cloud_stages`，提供 `inference_mode()` / `cloud_stages()` / `sync_data_boundary()`，把磁盘配置同步到运行时状态 |
| `app/update.py` | 版本检查 `check_latest`；`local_only` 下直接返回 `None`，不发起任何请求 |
| `core/llm.py` | 起草云端调用入口；出网前执行 `require_cloud_allowed("drafting")`、整体 `redact_payload` 并记录外发清单 |
| `core/jev_client.py` | 意图/场景判断云端入口（OpenRouter 或 TypeSafe）；同样先门禁、再脱敏、再记录清单 |
| `core/semantic.py` | 语义检索与嵌入；`local_only` 或未授权 `retrieval` 时不外发，改走本地关键词检索并跳过向量预热 |
| `core/engine.py` | 分析主流程；按 `allows_cloud("intent")` / `allows_cloud("drafting")` 决定走云端还是本地启发式，且本地阶段失败时不得静默回退到云端 |
| `core/fast.py` | 实时/生成候选；未授权 `drafting` 时直接返回 `local_draft_replies`（`source = "local_only"`） |
| `core/memory.py` | 长期记忆摘要与存档校对；云端路径前调用 `require_cloud_allowed("summarization" / "proofreading")` |
| `main.py` | 进程入口与后台任务编排；`_sync_boundary()` 在启动与配置变更后重载边界状态，后台摘要/校对/预热/版本检查在 `local_only` 下全部拒绝 |
| `tools/eval_data_boundary.py` | 100% 离线确定性基准（封禁 `socket.socket.connect`），对比本地实测与模拟混合路径 |
| `tools/test_data_boundary.py` | 全离线回归测试集（封禁 socket，接入 `python -m tools.regression`） |

## 2. 六阶段数据去向清单

| 阶段 | 本地组件 | 云端组件 | `local_only` 去向 | `hybrid` 去向 | `hybrid` 外发字段 | 排除字段 | 失败回退 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ocr` 截图文字识别 | `app/worker.py`（RapidOCR 3.x / PP-OCRv6） | 无（该阶段永不出网） | 本机 | 本机 | 无 | `raw_frame_rgb`、`window_screenshot`、`debug_frame_bytes` | OCR 始终在本机执行，不存在云端回退 |
| `intent` 意图与场景判断 | `core/tone.py` + `core/guard.py`（本地启发式） | `core/jev_client.py`（OpenRouter 或 TypeSafe） | 本机 | 云端（受 `cloud_stages` 白名单约束） | `recent_messages`、`context_note`、`memory_summary`、`reply_to`、`persona(stage_c_only)` | `api_key`、`token`、`id_card`、`bank_card`、`password`、`address` | 云端不可用时改用本地启发式判定，结论保守处理 |
| `summarization` 对话摘要 | `local_summarize_messages`（本地） | `core/memory.py:summarize_messages` | 本机 | 云端（受 `cloud_stages` 白名单约束） | `previous_summary_numbered`、`message_batch_max_60_x_500` | `api_key`、`token`、`id_card`、`bank_card`、`password`、`address` | 云端不可用时保留旧摘要并追加本地抽取的约定/事实行 |
| `proofreading` 消息清洗与校对 | `local_proofread_messages`（本地） | `core/memory.py:proofread_archive` | 本机 | 云端（受 `cloud_stages` 白名单约束） | `archive_window_messages`、`ocr_variants` | `api_key`、`token`、`id_card`、`bank_card`、`password`、`address` | 云端不可用时只做空白规整与噪声片段删除，不改写语义 |
| `retrieval` 相关消息检索 | `MemoryStore.retrieve`（关键词，本地） | `core/semantic.py` OpenRouter `/embeddings` | 本机 | 云端（受 `cloud_stages` 白名单约束） | `query_text`、`archive_messages_missing_cache` | `api_key`、`token`、`id_card`、`bank_card`、`password`、`address` | 云端不可用时直接使用本地检索结果，不做重排 |
| `drafting` 回复起草 | `core/fast.py:local_options` + `core/guard.py`（本地） | `core/fast.py` & `core/draft.py` -> `core/llm.py` | 本机 | 云端（受 `cloud_stages` 白名单约束） | `recent_messages`、`persona`、`context_note`、`memory_summary`、`relevant_history`、`voice_hint`、`contact_confirmed_fields`、`sample_block_if_confirmed` | `raw_screenshot`、`full_archive`、`api_keys`、`contact_local_note`、`unconfirmed_candidates`、`unconfirmed_samples` | 云端不可用时使用本地模板护栏生成保守回复 |

补充说明：

- `ocr` 在两种模式下都只在本机运行，`CLOUD_ELIGIBLE_STAGES` 不包含 `ocr`，任何配置都无法把它加入外发白名单。
- 可选的版本检查 `app.update.check_latest` 不属于六个阶段，但在 `local_only` 下被硬阻断，直接返回 `None`，不发起任何请求。
- `hybrid` 模式下实际外发内容还要再经过第 3 节的敏感字段脱敏，外发清单只记录元数据与脱敏计数。

## 3. 模式切换、失败关闭与敏感字段过滤

### 3.1 模式与云端阶段白名单

- `inference_mode` 取值 `hybrid`（默认；配置缺失时按向后兼容处理为 `hybrid`）或 `local_only`。
- 任何无法识别的非空配置值一律失败关闭到 `local_only`（`normalize_mode`），不会因为脏配置而意外放开外发。
- `cloud_stages` 是 `hybrid` 模式下的可选逐阶段白名单：未配置时等于全部云端可用阶段；配置后只有白名单内的阶段允许出网。`ocr` 始终被剥离，未知阶段名被丢弃。

### 3.2 八类敏感字段脱敏

出网前对文本与嵌套 payload 统一执行脱敏，命中内容替换为带类型的占位符：

| 类别 | 占位符 |
| --- | --- |
| `api_key_or_token` | `[已脱敏:密钥]` |
| `id_card` | `[已脱敏:身份证]` |
| `bank_card` | `[已脱敏:银行卡]` |
| `password` | `[已脱敏:密码]` |
| `verification_code` | `[已脱敏:验证码]` |
| `email` | `[已脱敏:邮箱]` |
| `phone_number` | `[已脱敏:手机号]` |
| `private_address` | `[已脱敏:住址]` |

脱敏结果同时给出按类别计数的 `counts`、`categories` 与 `total_redactions`，用于外发清单披露。

### 3.3 `OutboundManifest` 外发清单披露

每次 `hybrid` 外发都会记录一条清单，内容仅含元数据：

- `endpoint`：已剥离 userinfo、query 与 fragment（`sanitize_endpoint`），不保留内嵌账号、token 等参数；
- `fields_included` / `fields_excluded`：来自阶段清单的外发字段与排除字段；
- `payload_chars`：脱敏后 payload 字符数；
- `redacted_count`、`redacted_categories`、`redacted_counts`：脱敏总数、命中类别与分类计数。

清单中不写入任何原文密钥或原始敏感值，日志与清单同样零原文泄露。

### 3.4 `local_only` 零外发硬门禁

- 正常流程：`require_cloud_allowed` 在 `local_only` 下对所有云端入口抛 `LocalOnlyEgressError`，本地启发式接管意图、脱敏、摘要、校对、检索与起草。
- 失败与回退路径：本地阶段失败时不得静默回退到云端调用；缺少模型密钥、SDK 缺失、嵌入不可用等异常路径同样零外发。
- 重启与配置重载：冷启动后运行时状态回到默认值，入口通过 `app.settings.sync_data_boundary()` 重新落盘配置，保证重载后仍是零外发。

## 4. 离线基准评估结果

评估环境与口径：

- Python `3.12.10`，平台 `Windows-11-10.0.28000-SP0`，`repeat=10`。
- 全程封禁 `socket.socket.connect` / `connect_ex`（`network egress forbidden in offline eval`），任何意外出网直接失败。
- `local` 为真实测量的本地启发式实现（延迟与 `tracemalloc` 峰值为实测值）。
- `hybrid (SIMULATED)` 是**进程内模拟基线**：真实执行脱敏与外发清单记录，但应答来自脚本内的固定数据，延迟为「实测桩耗时 + 建模网络 RTT（180ms）+ 建模推理时延」。**没有真实 API 调用、没有网络出网、没有接口费用。**

质量与安全指标（离线用例）：

| 任务 | 指标 | 本地实测 | 模拟混合 |
| --- | --- | --- | --- |
| `intent` | 场景匹配准确率 | `0.9286`（13/14） | `1.0` |
| `intent` | 险情召回 `risk_recall` | `1.0` | `1.0` |
| `redaction` | 敏感字段召回 `recall`（8 类共 16 例） | `1.0` | `1.0` |
| `redaction` | 日常对话误报率 `false_positive_rate`（10 例） | `0.0` | `0.0` |
| `redaction` | 原文泄露数 `raw_secret_leak_count` | `0` | `0` |
| `retrieval` | 字面重合查询 `lexical_hit@3` | `1.0` | `1.0` |
| `retrieval` | 语义改写查询 `paraphrase_hit@3` | `0.0` | `1.0` |
| `retrieval` | 整体 `hit@3` | `0.625` | `1.0` |
| `summarization` | 约定/事实覆盖 | `commitment_coverage=1.0`，`fact_coverage=1.0` | `1.0` / `1.0` |
| `summarization` | 敏感信息泄露数 `secret_leak_count` | `0` | `0` |
| `proofreading` | 噪声删除 / 空白规整 / 干净消息保留 | `1.0` / `1.0` / `1.0` | `1.0` / `1.0` / `1.0` |
| `drafting` | 候选数 / 安全通过率 / 险情敷衍数 | `3.0` / `1.0` / `0` | `3.0` / `1.0` / `0` |

逐任务实测延迟（P50 / P95）、峰值内存与外发计数：

| 任务 | 路径 | `p50_ms` | `p95_ms` | `peak_kb` | `egress_count` |
| --- | --- | --- | --- | --- | --- |
| `intent` | `local`（实测） | `0.213` | `5.954` | `5.21` | `0` |
| `intent` | `hybrid`（模拟） | `601.223` | `605.481` | `83.4` | `14` |
| `redaction` | `local`（实测） | `0.386` | `0.862` | `3.62` | `0` |
| `redaction` | `hybrid`（模拟） | `216.024` | `216.744` | `100.65` | `16` |
| `retrieval` | `local`（实测） | `4.138` | `4.69` | `29.84` | `0` |
| `retrieval` | `hybrid`（模拟） | `449.323` | `449.596` | `91.88` | `8` |
| `summarization` | `local`（实测） | `0.17` | `0.295` | `3.43` | `0` |
| `summarization` | `hybrid`（模拟） | `1080.611` | `1080.63` | `14.19` | `1` |
| `proofreading` | `local`（实测） | `0.029` | `0.222` | `2.42` | `0` |
| `proofreading` | `hybrid`（模拟） | `880.744` | `881.115` | `11.38` | `1` |
| `drafting` | `local`（实测） | `0.614` | `20.435` | `5.43` | `0` |
| `drafting` | `hybrid`（模拟） | `1280.74` | `1280.801` | `57.41` | `8` |

延迟与资源：

| 项目 | 数值 |
| --- | --- |
| 本地 P50（意图 / 脱敏 / 摘要 / 校对 / 起草） | 均 `< 1ms` |
| 本地 P50（检索） | 约 `4.14ms` |
| 模拟混合 P50 区间 | `216–1281ms`（含建模 RTT 180ms 与建模推理时延） |
| `tracemalloc` 总峰值 | `121.78 KB` |
| 进程增量 | `49.46 KB` |
| 本地外发清单数 | `0` |
| 模拟混合外发清单数 | `48` |

模拟混合的建模常量（`tools/eval_data_boundary.py`）：网络 RTT `180ms`；推理时延 `intent=420ms`、`redaction=35ms`、`retrieval=260ms`、`summarization=900ms`、`proofreading=700ms`、`drafting=1100ms`。逐任务的 `p50_ms / p95_ms / peak_kb` 明细由 `python -m tools.eval_data_boundary --repeat 10` 直接输出（表格格式见 `tools/eval_data_boundary.py:format_markdown`）。

## 5. 权衡分析

- **延迟与资源**：纯本地启发式在意图、脱敏、摘要、校对、起草阶段 P50 均 `< 1ms`，检索约 `4.14ms`，总峰值内存约 `121.78 KB`；混合模式受模拟网络 RTT（180ms）与云端推理时延影响，P50 位于 `216–1281ms`。
- **质量差距**：意图场景匹配本地 `0.9286`（13/14，险情召回 `1.0`）对比模拟混合 `1.0`；检索在字面重合查询上两者均为 `1.0`，但在语义改写查询上纯本地关键词为 `0.0`（整体 `hit@3=0.625`），若需离线语义召回可结合 #16 本地嵌入模型评估。
- **隐私保护**：8 类敏感字段离线召回 `1.0`、常见日常对话误报率 `0.0`、原文泄露数 `0`；纯本地模式在正常路径、失败回退与重启重载下均为 `0` 外发。

## 6. 复现命令

```powershell
# 1) 运行离线数据边界基准（repeat=10，全程封禁 socket.connect）
python -m tools.eval_data_boundary --repeat 10

# 2) 运行 #17 专项离线回归测试
python -m unittest -v tools.test_data_boundary

# 3) 运行全仓库离线回归测试
python -m tools.regression
```
