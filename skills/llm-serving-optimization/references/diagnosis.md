# 诊断：把“慢”拆成可计算的账

## 1. 指标代数

```
total tok/s = (input_tokens + output_tokens) / wall_clock
            = output_tok/s × (1 + input/output)
```

- 例：4K 场景（4096 输入 / 1024 输出）：总量 = 输出速率 × **5**。
- 例：16K 场景（16384 / 1024）：总量 = 输出速率 × **17**。
- 分母包含 prefill、decode、排队、换出重算、采样、host 空隙。

**先算场景权重**：一个只改善 decode 的改动，在 16K 里只影响 1/17 的 token，但在 4K 里影响 1/5。不要用短上下文的收益去推长上下文。

## 2. 容量账（最先算）

```
kv_bytes_per_token = 2 × L × KVH × D × bytes_kv      # 对称布局
                   = L × (K_bytes + V_bytes) × KVH × D  # 非对称/分块
kv_pool_tokens     = (M_total × util − W − A) / kv_bytes_per_token
capacity_requests  = kv_pool_tokens / (S + O + slack)
```

- `M_total`：显存；`util`：`--gpu-memory-utilization`；`W`：权重；`A`：激活、图、碎片预留。
- 如果 `capacity_requests < concurrency`，一定出现排队/换出/重算。**这是吞吐上限，不是 kernel 问题。**
- 压缩后的容量收益要按“实际字节”算，包括 scale、padding、热窗保留的高精度部分。
- 容量用峰值上下文 `S+O`，带宽用平均上下文 `S+O/2`；显存注意 GB 与 GiB（差约 7%）。容量比落在 0.9–1.1 时，这些口径足以翻转结论，必须实测 KV pool。
- decode 总步数 = 请求数 × 输出长度 / 有效并发，不是一波的输出长度。

示例（2B 级模型：42 层、2 KV 头、head_dim 128、bf16，32 GB 卡）：约 **43 KB/token**。0.85 利用率、4.7 GB 权重、2 GB 开销 → KV 池约 20.5 GB → 47.8 万 token；16K 请求（约 17.4K token）只能装 **27 条**，而并发要求 64——容量比 2.3，必然排队。

## 3. 带宽账（decode）

```
bytes_per_decode_step ≈ C × ctx_avg × kv_bytes_per_token
                      + W_bytes
                      + activation_bytes
t_step_floor ≈ bytes_per_decode_step / BW_effective
```

- `C`：同时在跑的请求数；`ctx_avg`：平均已生成上下文。
- 权重每步都会被读一遍；如果 kernel 层融合不好，实际读数可能高于 `W_bytes`。
- 用**有效带宽**（实测 probe），不要用标称。小批量 GEMM、逐层开销、host 同步会加在 floor 之上。

判断：

- 如果实测 `t_step` ≈ floor：decode 已贴地板，只有“少读字节”能继续。
- 如果实测是 floor 的 2–5 倍：先查小批量 GEMM、kernel launch、逐层 host 开销。
- 如果 Attention 只占 `t_step` 的 10–30%：不要再磨 attention kernel，去查 GEMM/采样/元数据。

## 4. 算力账（prefill）

```
flops_linear   ≈ 2 × P × S                     # 每个 token 过一遍权重
flops_attn     ≈ 2 × L × Q_heads × D × S²      # 因果 attention 的 QK^T + AV
flops_total    ≈ flops_linear + flops_attn
t_prefill_floor ≈ flops_total / TFLOPS_effective
```

- 长上下文里 attention 占比随 `S` 增长；上例（16 Q 头、128 维、2.3B 参数）在 4K 约 13%、16K 约 38%，`Q_heads × D / P` 更大的模型会更高。
- 用有效峰值（实测 GEMM），不要用标称；小 SM 数、warp 宽度、tile 形状都会拉低有效峰值。
- 如果 prefill 已贴算力地板：只有量化（W8A8/W4）、稀疏/近似、或减少重复计算能继续。

## 5. Roofline 速判

```
arithmetic_intensity = flops / bytes
ridge_point          = TFLOPS_effective / BW_effective
```

- `intensity < ridge`：带宽受限 → 优先少读字节。
- `intensity > ridge`：算力受限 → 优先少算/量化。
- 同一个模型，prefill 和 decode 的 intensity 差一个数量级，必须分开算。

## 6. 排队与换出

如果 `C × (S + O) > kv_pool_tokens`：

- 新请求排队，或在跑请求被换出；长上下文的 prefill 是 O(S²)，重算代价极高。
- 观察日志：preemption 次数、swap 次数、TTFT 的分布（长尾）、并发扫描的拐点。
- 修法优先级：扩容量（KV 压缩/分页/换出策略）> 调度策略 > kernel 优化。

## 7. Profile 步骤

1. **官方日志**：先拿到多轮 `summary_*.csv`，算中位数、波动、首轮冷启动。不要用单轮。
2. **端到端拆段**：TTFT ≈ 排队 + prefill；TPOT/ITL ≈ decode；总 duration = 两段之和。
3. **kernel 级**：注意 EngineCore 是子进程，主进程的 profiler 抓不到 GPU kernel；在 worker 内埋点或用 nsys。
4. **逐算子隔离**：用真实 decode 形状（M=并发数）测 GEMM、attention、采样、norm，找出“找不到主人”的时间。
5. **硬件 probe**：HBM 有效带宽、bf16 峰值、SM 数、smem 上限、warp 宽度。写入项目笔记，后续所有“利用率”都以它为准。
6. **容量 probe**：不同 `max_num_batched_tokens`、不同 KV dtype 下的 KV pool tokens；确认容量与 chunk 大小是否无关。
7. **对照**：同机同日、交错 A/B、多轮中位数；记录环境漂移（驱动、邻居、降频）。

## 8. 诊断产出模板

```
场景：____（输入/输出长度），平台：X，并发：C
墙钟：T_total = T_queue + T_prefill + T_decode + T_sample + T_host
占比：prefill __%，decode __%，queue __%，sample __%
绑定资源：带宽 / 算力 / 容量 / 发射
地板：t_floor = __；实测 = __；已用 __%
结论：天花板由 __ 决定；下一步只做 __
证据：日志/CSV/profile 路径
```

没有这张表，不要开始改代码。