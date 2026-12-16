# 案例集：赛道二方案与赛道一算子模式

> 用途：别人已经把可行域走了一遍。这份集合记录“他们判断了什么瓶颈、换了什么表示、怎么落到 kernel”，用来校准自己的候选表和上限判断。
>
> 口径分三级，正文逐条标注：
> - `[榜单]` 官方公示与复验（2026-12-03，Track 2，100 支队伍）。
> - `[PR 自报]` 参赛 PR 里的自测数字，测试条件可能不同，不可直接横向比。
> - `[代码]` 本轮直接读 PR diff 得到的实现事实。
>
> 赛道二在前（我们的主赛道），赛道一在后（只作模式参考）。

---

## 0. 先看结论

1. **前十没有一支靠调 tile。** 全部动了表示层：KV 低比特/非对称、W8A8/W4、稀疏注意力、采样尾部融合。调参是入场券，不是名次来源。
2. **分数差距的 84% 在“天数”这一列。** 我们与第一名的分差 1433 分里，天数性能差占 1204 分，沐曦占 228 分，创新分只占 1.4 分。[榜单]
3. **官方总分 = 0.7 × (天数提升% + 沐曦提升%) + 创新分。** 用 70 组可解析的双平台数值验证，误差 <0.05；100 组均满足“天数分 + 沐曦分 + 创新分 = 总分”（见 §1.2）。它意味着：1 个创新分 ≈ 单平台 1.43 个百分点；两个平台按“百分比”等权，不按绝对 tok/s。
4. **采样尾部是被低估的公共杠杆。** 至少 5 支队伍报告了采样耗时 4–40× 的下降：28.50→0.99 ms、28.2→0.73 ms、4.086→0.381 ms。[PR 自报]
5. **默认配置决定复验成绩。** starwing 的自研 INT8 KV 默认关闭，官方只复验到 bf16 栈（+107.88%），而不是打开 INT8 的自报 2.29×。[榜单][PR 自报] 最好的配置必须默认开。
6. **单平台失败和规则违规能吞掉名次。** SanGuoShaNB 的天数 +332.80%（天数第四），但沐曦 −0.53%、创新分 0、两项违规，总分第 20。[榜单]

---

## 1. 赛道二：榜单与计分

### 1.1 官方前十

`天数/沐曦` 为官方最后有效复验相对官方基线的提升百分比。`创新分` 单独加在性能分上。

| 名次 | 队伍 | 奖项 | 天数 | 沐曦 | 创新分 | 公开 PR | 一句话方法 |
|---:|---|---|---:|---:|---:|---|---|
| 1 | heyewuyue | 一等奖 | +1862.17% | +359.85% | 18.18 | #827 | 跨层金字塔预填 + K4V2 KV + 无排序采样 |
| 2 | lxyIsVibing | 二等奖 | +714.85% | +134.98% | **24.09** | #825 | 免校准在线 W8A8 + 编译期图融合 + 零同步运行时 |
| 3 | DPXFLY | 二等奖 | +354.29% | +133.27% | 22.89 | #823 | K8/V4 分页 KV + 容量感知准入 + Cohort 调度 |
| 4 | jaykay233 | 三等奖 | +307.81% | +113.36% | 17.84 | 无 | 未公开实现，方法未知 |
| 5 | xioshark | 三等奖 | +300.77% | +112.49% | 13.70 | #821 | 容量回收 + 4×32 准入 + 单趟 Gumbel 采样（有违规项） |
| 6 | platinum | 三等奖 | +308.47% | +92.27% | 14.70 | #824 | K8V5 位平面 KV + 双累加器 SwiGLU + 8-Pivot 采样 |
| 7 | EchoStone | 三等奖 | +293.69% | +96.65% | 16.47 | #828 | 页级 K 最值摘要稀疏 + INT8 KV + INT8 gate/up |
| 8 | starwing | 三等奖 | +288.52% | +107.88% | 11.28 | #831 | 双平台自研 attention/采样/GEMM 内核族 |
| 9 | Pramanix | 三等奖 | +270.52% | +98.97% | **23.64** | #835 | 融合 gate/up+SiLU、QKV+RoPE、采样与原地输出 |
| 10 | XLANG2026 | 三等奖 | +267.45% | +101.58% | 15.20 | #822 | 页对齐厂商预填 + 分段 paged decode + 融合采样尾 |

对照行：

| 名次 | 队伍 | 天数 | 沐曦 | 创新分 | 说明 |
|---:|---|---:|---:|---:|---|
| 15 | nobody | +310.18% | +58.36% | 0.00 | 违规：安装前打补丁、另装冻结源码 |
| 20 | SanGuoShaNB | +332.80% | −0.53% | 0.00 | 违规：双平台未分别替换源码；沐曦 4K TTFT 超限 |
| 21 | j2026113 | +239.29% | +92.65% | 0.00 | 违规：双平台未分别还原独立源码 |
| 52 | linya（我们） | +142.62% | +34.37% | 16.74 | 无违规；插件层为主 |

### 1.2 反推的计分公式

用榜单数值拟合：

```
总分 = 0.7 × (天数提升% + 沐曦提升%) + 创新分
```

验证（全部吻合到小数点后两位）：

| 队伍 | 0.7×(A+B) | +创新分 | 榜单总分 |
|---|---:|---:|---:|
| heyewuyue | 1555.41 | 18.18 | 1573.59 |
| lxyIsVibing | 594.88 | 24.09 | 618.97 |
| DPXFLY | 341.29 | 22.89 | 364.18 |
| xioshark | 289.28 | 13.70 | 302.98 |
| SanGuoShaNB | 232.58 | 0.00 | 232.59 |
| 我们 | 123.89 | 16.74 | 140.63 |

> `[榜单]` 反推，非官方公式。用 70 组可解析的双平台数值验证，误差 <0.05；100 组均满足“天数分 + 沐曦分 + 创新分 = 总分”。未观测到封顶或分段，使用时保留这个不确定性。

三条直接推论：

- **创新分很便宜，也很贵。** 1 分 ≈ 单平台 1.43 个百分点。花一周把创新分从 16.74 提到 24，等于单平台 +10.4 个百分点；而头部在天数上是 +1700 个百分点。创新分值得拿，但不能替代性能。
- **两平台按百分比等权。** 在慢平台上拿同样百分比，绝对 token 更少，但分数一样。资源应按“哪边还有百分比空间”分配。
- **差距分解。** 与第一名的 1433 分差距：天数 1204 分（84%）、沐曦 228 分（16%）、创新 1.4 分（0.1%）。我们输的不是“少一个融合算子”，是天数上少了一个数量级的表示变更。

### 1.3 一个不舒服但重要的事实

前十的沐曦成绩集中在 +92% 到 +360%，天数从 +267% 到 +1862%。**天数（BI-V150，32 GiB，16 SM [待核]）是名次的主要来源。** 它的基线低（4K 2028 tok/s、16K 915 tok/s）、显存小、核数少，表示层改动（KV 压缩、稀疏、量化）的边际收益最大。

---

## 2. 逐队方法拆解

每队按同一结构：**他们判断的瓶颈 → 表示变更 → 算法/融合 → 调度与工程 → 数字 → 创新点 → 可迁移点。**

### 2.1 第一名 heyewuyue（#827）

**瓶颈判断**：16K 的墙钟同时被三件事占据——prefill 的 O(S²) 注意力、KV 容量导致的抢占重算、全词表采样排序。三者都要动，只调 attention kernel 拿不到 30×。

**表示变更（核心）**

- **K4V2 压缩 KV**：K 4-bit；42 层中 30 层 V 用 2-bit；group=128；热窗 128 token 保留 INT8；每 token-head 132 B，较 BF16 压缩 3.88×。`[PR 自报]`
- **W8A8 预填**：42 层线性层全部 W8A8，H128 旋转；解码用低误差 W4 `gate_up`；`gate_up` 紧凑交错布局。
- **沐曦 INT8 KV**：交换维度的纯 Triton 解码核，配合零拷贝元数据同步。

**算法变更**

- **智能跨层金字塔预填（Smart Pyramid Prefill）**：在 L10/L19/L27 阶段边界，用末尾 256 token 的观测窗做多层累计投票，逐头中段归一化，再做 1D 邻域平滑 `[0.5, 1.0, 0.5]`，据此逐级物理页剪枝：卡 A 保留 50%/25%/12.5%，卡 B 保留 35%/18%/9%。配合 `kept-only o_proj/MLP` 保持无损；L41 只对末位置做投影与 MLP。`[PR 自报][代码结构]`
- **沐曦 GQA `cp25` 块稀疏因果预填**：`BT=8, BK=64`，以 128-token 块为单位在线选 Top-25% 关键历史块，8 个 Q 头复用同一份 KV。纯 Triton。
- **无排序 `top_p_mask_`**：在 130,560 维词表上用二分概率阈值替代排序，保持 `temperature=1.0 / top_p=0.95` 语义。沐曦采样 28.2 → 0.73 ms。

**调度与工程**

- `BlockPool.cache_full_blocks` 跳过哈希守卫；超界长度（如 20k）平滑回退，保证前缀缓存开/关都无 KV 串扰。
- 新块直写 fresh KV；异步恢复采样交接修复。
- 零拷贝元数据：`PyramidDecodeState.sync()` 签名缓存 + 锁页 NumPy，单步 0.005 ms。

**数字**

| 口径 | 天数 | 沐曦 |
|---|---:|---:|
| 自报默认档（4K/16K） | 9.26× / 32.53× | 4.08× / 5.55× |
| 自报极速档（4K/16K） | 20,477 / 37,106 tok/s | — |
| 官方复验 | +1862.17% | +359.85% |

> 官方天数 +1862% ≈ 19.6×，与自报极速档的两场景均值 19.6× 吻合（推算）；默认档均值约 20.9×，也接近。具体采用哪一档未在 PR 中说明。`[榜单][PR 自报]`

**创新点**

1. 用“末尾观测窗 + 跨层投票 + 邻域平滑”估计页重要性，而不是训练或离线校准——把跨层冗余变成了免训练的稀疏信号。
2. K4V2 叠加 INT8 热窗：冷页极低比特、热页保精度，同时守住长上下文（RULER 18/18、LongBench 85.30%/88.50%）。
3. 二分阈值 top-p：把 O(V log V) 排序换成 O(V) 阈值比较，且严格保留采样语义。

**可迁移**

- “分层剪枝比例”比“一刀切稀疏”稳；比例要按阶段递减，并保留末层末位置的全精度路径。
- 压缩必须配热窗，否则精度和长上下文一起掉。
- 采样尾部先量占比：如果 step 里占 10%，40× 就是 9.7% 的端到端。

### 2.2 第二名 lxyIsVibing（#825）——创新分最高

**瓶颈判断**：16K 是“容量 + 线性层算力 + 图开销 + host 同步”的叠加；只做 attention 不够。天数 32 GiB 上，权重占 4.66 GB，KV 池是硬约束。

**表示变更**

- **免校准在线 W8A8**：加载期完成 GQA 的 V/O 权重吸收、Hadamard 旋转、2 的幂通道平滑、最小二乘分块流式量化；不需要外部校准集，把主干 168 个线性层和 `lm_head` 转成同构 W8A8，释放约 2.09 GiB。`[PR 自报]`
- **天数 K8V4**：非对称 8/4 位分页 KV，容量提到 **1,533,088 tokens**；混合精度 prefill + INT8 decode paged GQA。

**算法/编译**

- **PostGrad FX 图融合**：`QuantFusionPass`、`RopeKvFusionPass`、`CompositePostGradPass`，融合 `RMSNorm/FusedAddRMSNorm + Quant`、`SiLU*Mul + Quant`、`AttnOut + Quant`、`RoPE + KV Cache 写入`，消除 AOT 开销。
- **零同步 Worker**：`step_prep.py` 融合 GPU step 准备与异步输出环；`sampler.py` 用片上二分 Sort-Free Top-P + 分块 Penalty；`locality_block_queue.py` 按 HBM 局部性排 KV block。
- **沐曦**：解析式 Split-KV、双 CUDAGraph 路由、Block Table 增量同步。

**配套 FlagGems**：`tile_solver`、`fast_launcher`、`quant_config`、`quant_precondition`、`libentry`，以及 `argmax/bmm/index/linear/rms_norm/where/fused_add_rms_norm` 等算子补丁。`[代码]`

**数字**：自报天数 4K 5.75×、16K 11.44×；沐曦 2.89×/1.83×。官方 +714.85% / +134.98%。创新分 24.09，全场最高。

**创新点**

1. **免校准量化**：Hadamard 旋转 + 2 的幂平滑 + 最小二乘流式量化，把“要校准集”这个部署障碍拿掉了。
2. **编译期融合量化**：把量化 epilogue 融进图，而不是每次 eager 调用。
3. **零同步运行时**：step 准备、采样、KV block 分配都不回 host。

**可迁移**

- 量化不只省 decode 带宽，也省显存给 KV——在 32 GiB 卡上这是双重收益。
- 图融合要落在编译期，不要指望运行时把相邻小算子自动合掉。
- 创新分高的方案往往有“可命名的机制”（免校准、零同步），而不只是“我用了 W8A8”。

### 2.3 第三名 DPXFLY（#823）

**方法**

- 天数：K8/V4 分页 KV；插件按压缩后的页布局分配缓存；接纳新请求时估算剩余页数，减少长上下文抢占与重算；压缩词嵌入 + 采样算子。
- 沐曦：INT8 KV、分段 Decode Attention、融合投影与采样；调度器 **Cohort=2**：连续完成 prefill 请求后穿插 decode 步，兼顾吞吐与 TTFT。
- 精度：天数 97.14%、沐曦 98.10%。

**数字**：天数 4K 10,058（2–4 轮均值）、16K 6,264；沐曦 14,359 / 12,971。官方 +354.29% / +133.27%，创新分 22.89。

**创新点**：容量感知的准入估算；Cohort 调度把 prefill 与 decode 的争抢显式化。

**可迁移**：调度不是“调参”，是把排队从墙钟里拿掉；在容量不足时它比 kernel 更有效。

### 2.4 第四名 jaykay233

榜单 +307.81% / +113.36%，创新分 17.84；未找到公开 PR，方法未知。**不猜测、不补全。**

### 2.5 第五名 xioshark（#821）

**方法**

- **预填 GQA**：在 128 KB SM 共享内存约束下用 16-warp、`BLOCK_Q=32`（`BLOCK_M=256`）；4-page（64 token）连续块加载快路径；1024-block 连续 `BlockPool` Slab 分配器；BF16/FP16 `NOMAX` 静态尺度 softmax。
- **采样**：融合 BF16→FP32 温度缩放与持久化 logits 缓存；单趟寄存器级 Gumbel-Max + 64-CTA Triton Top-K/Top-P；采样 28.50 → 0.99 ms。
- **容量**：KV 回收至 558,896 tokens / 34,931 页；容量感知准入，16K 的 128 条请求按 `4 × 32` 零抢占完成；16K 混合步数 576 → 64。
- **host 开销**：消除逐层 `prefill_seq_lens.tolist()` 的 D2H；连续 KV 时走 `flash_attn_varlen_func(block_table=None)` 快路径。
- **混合分发**：`mm_out` 进 `flagos_blacklist`，42 层走 C++ `mcBLAS`，`LMHead` 走调优过的 FlagGems `mm_kernel_nt`。

**数字**：官方 +300.77% / +112.49%，创新分 13.70。**违规项：沐曦起服须将批次 token 上限调至 16448。**

**创新点**：容量回收 + 4×32 波形准入；NOMAX 静态尺度 softmax；单趟 Gumbel 采样；厂商库与 FlagGems 的混合分发。

**可迁移**

- “零抢占”是可以工程化的：算清容量、按波形放请求。
- 不是所有层都该走 Triton。大 M 的 `mm` 交给厂商库、小 M 的 `LMHead` 留给 Triton，是务实的组合。
- 规则违规被记录但不一定按比例扣分；**不要依赖这一点**，起服参数是硬红线。

### 2.6 第六名 platinum（#824）

**方法**

- **K8V5 位平面 KV**：Key 用 `I8G16`、Value 用 `I5G32` 的位平面分离格式，扩容 KV 以消除 16K 高并发抢占；两阶段软件流水 `16×16×16` WMMA 解码核；融合变长预填。
- **融合 SwiGLU**：单次加载输入激活，双累加器同时算 gate 与 up 投影。
- **采样**：两遍 Gumbel 锦标赛 + 8-Pivot 收缩，替代全词表排序。
- 动态批处理、`CachedOp` 编译直连、`FULL_DECODE_ONLY` 图。

**数字**：官方 +308.47% / +92.27%，创新分 14.70。

**创新点**：把 V 压到 5-bit 并用位平面保住行宽；8-Pivot 收缩把 top-p 的候选集快速缩小。

**可迁移**：非整数比特（5-bit）也能用，只要布局按位平面设计；压缩粒度不必是 4/8。

### 2.7 第七名 EchoStone（#828）

**方法**

- **页摘要稀疏注意力**：每个 KV 页维护 K 的逐维 min/max；用 query 估计页重要性，生成各查询头共用的紧凑页表；长上下文保留起始页、近期页、高分历史页；prefill 按查询分组共享选页，末段保持密集。
- **INT8 KV + Hybrid GQA**（天数）：按 token、KV head 量化；decode 直读 INT8 页，prefill 按需反量化；长任务优先、宽 prefill 分块、固定锚点 softmax、转置 PV。
- **Gate/up INT8 数据流**：激活按行、权重按输出通道量化；尺度恢复与 `SiLU × up` 融合；沐曦加载时转 INT8 并只留一份权重，释放 BF16 副本；天数仅大批量 prefill 走 INT8。
- **采样/框架**：沐曦用概率质量边界搜索 + 稳定同分处理替代全词表排序；天数把单行词表采样分到多个计算单元；复用相近 M 的 GEMM 调优配置；每步只构造一次累计长度、各层共享。

**数字**：自报天数 5,428 / 5,534，沐曦 10,308 / 11,741；官方 +293.69% / +96.65%，创新分 16.47。

**创新点**

1. 页级 min/max 摘要几乎零成本：存 KV 时顺手算，不用额外前向。
2. 页表跨查询头共享，把“每头独立选页”的元数据成本摊掉。
3. 权重只留一份 INT8，显存直接变成 KV 容量。

**可迁移**：稀疏的信号可以从已有数据里“顺手”得到，不必训练一个 scorer；共享粒度（页/头/层）决定元数据开销。

### 2.8 第八名 starwing（#831）

**方法**（29 文件，+15.9k 行）

- 天数：`il_attn_v2`、`unified_attention_iluvatar`、`il_sampler` 三套自研 kernel；prefill/decode 分流；大量按形状与厂商钉死的 `num_warps`。
- 沐曦：原生 decode attention + INT8 KV（`q1_int8.cuh`、`mx_kv_int8.py`）、融合采样（`topk_topp_sampler.py`、`fused_sampler.py`）、融合 add-RMSNorm、GLU skinny kernel、`mm` 的 nn/nt/subdot/pinned/slab 五种形态、`quantize_rows`、RoPE-KV 写入。
- 配套 FlagGems patch。

**数字**：bf16 合规栈自报天数 2.82×/4.84×、沐曦 2.48×/1.75×；打开自研 INT8 KV 后沐曦 2.66×/1.92×（默认关）。官方 +288.52% / +107.88%——与 bf16 默认栈吻合。`[榜单][PR 自报]`

**创新点**：内核族按形状/厂商细分到“每个 M 区间一个 kernel”，工程完成度高。创新分 11.28，是前十最低。

**可迁移**

- **默认档就是复验档。** 默认关掉的优化等于没交。
- 内核族（多形态 + 分发）比单个万能 kernel 更容易吃满不同形状，但维护成本高。

### 2.9 第九名 Pramanix（#835）——创新分第二

**方法**

- 沐曦：优化 top-p 采样；融合 gate/up 投影 + SiLU；融合 QKV 投影 + RoPE；flash-attention 结果直接写入输出缓冲。
- 天数：融合 gate/up + SiLU；改进 prefill QKV staging 与 decode attention；优化 top-p。
- 配套 FlagGems patch：`mm`、`linear`、`index`。

**数字**：自报天数 +189.3%/+404.3%，沐曦 +144.4%/+54.2%；官方 +270.52% / +98.97%，创新分 23.64。

**创新点**：杠杆数量不多，但每个都“消除一次中间写回/读回”；创新分明显高于同分段队伍。

**可迁移**：创新分评价的是机制的新颖与完成度，不是杠杆数量。一个“输出原地写”也能拿高分。

### 2.10 第十名 XLANG2026（#822）

**方法**

- 沐曦：融合 top-k/top-p 采样尾，替代三步 mask/compact/renormalise，4.086 → 0.381 ms；单一 `nn` 权重布局 + `mcBLAS` 走大 M prefill，形状门控回退 `nt`；可选启动 GEMM 预热（默认关）。
- 天数：页对齐厂商预填 attention，双 gather 去分页 + varlen `out=` 路径；分段 paged-decode（base-2 在线 softmax，工作单元 = seq × kv_head × segment）并钉 launch 配置；融合门控 MLP 双累加器；融合采样尾。
- 配套 FlagGems：`top_p_sample`、`sampler_fused`、`paged_decode_attention`、`_iluvatar/fused/mm_silu_mul`，以及两平台 `mm` 路由与 autotune cache key 修复。
- 数值：paged decode 对 PyTorch 参考最大误差 3.05e-5（A20）、3.905e-3（A48/A60）。

**数字**：自报天数 3.21× 均值、沐曦 1.94×；官方 +267.45% / +101.58%，创新分 15.20。

**创新点**：base-2 在线 softmax 的分段工作单元；页对齐厂商预填 + 去分页双 gather。

**可迁移**：工作单元的选择（seq / kv_head / segment）决定负载均衡；分段让长短请求能共用一个 kernel。

### 2.11 反例：高分但总分不高

| 队伍 | 做对了什么 | 为什么名次不高 |
|---|---|---|
| SanGuoShaNB #864 | 天数 +332.80%，K8/V16 自定义 KV、W4 派生权重、显存画像与 future-KV 预留、温度=1 快速路径 | 沐曦 −0.53%（4K TTFT 超限）；创新分 0；双平台未分别替换源码（违规） |
| j2026113 #797 | 双平台各有完整栈：W8A8 投影、分页 KV、门控 MLP 图融合、4 个 vLLM 源码覆盖 | 创新分 0；双平台未分别还原独立源码（违规） |
| xioshark #821 | 天数 +300.77%，容量与采样都做到位 | 沐曦起服参数违规（批次 token 16448）；创新分 13.70 |
| fanqh18 #778 | FlagGems 融合 RMSNorm/RoPE/SiLU，严格 fp32 累加 | 只做融合，没有表示变更；+96 行、2 文件，未进前 100 |

**教训**：总分是乘法结构，不是加法结构——一个平台接近零、创新分为零、或规则违规，都会把另一个平台的漂亮数字压掉。

---

## 3. 赛道二的六条横切谱系

### 3.1 KV 压缩谱系

| 做法 | 谁 | 容量/压缩比 | 风险 |
|---|---|---|---|
| K8V4 非对称分页 | lxy #825 | 1,533,088 tokens | 4-bit V 的精度与行宽 |
| K8/V4 + 页级准入 | DPXFLY #823 | 未给绝对容量 | 准入估算误差导致抢占 |
| K4V2 + INT8 热窗（128 token） | heyewuyue #827 | 132 B/token-head，3.88× | 冷页 2-bit 的精度；热窗大小 |
| K8V5 位平面（I8G16 / I5G32） | platinum #824 | 消除 16K 抢占 | 5-bit 打包/解包成本 |
| INT8 KV | xioshark #821、EchoStone #828、starwing #831、DPXFLY | 558,896 tokens（xioshark） | 行宽 132B padding 陷阱；默认档 |
| K8/V16 自定义存储 | SanGuoShaNB #864 | 未给容量 | 只覆盖天数；沐曦缺失 |

**共同点**：没有一支只压 K 或只压 V；都是非对称。**没有一支用“统一 INT8 + padding”**——这正是我们 fp8 KV 失败时踩的布局坑。

### 3.2 采样谱系

| 做法 | 谁 | 效果 | 语义风险 |
|---|---|---|---|
| 二分概率阈值（无排序） | heyewuyue #827 | 28.2 → 0.73 ms | 阈值边界、同分处理 |
| 单趟 Gumbel-Max + 64-CTA Top-K/Top-P | xioshark #821 | 28.50 → 0.99 ms | 温度缩放必须同核 |
| 两遍 Gumbel 锦标赛 + 8-Pivot 收缩 | platinum #824 | 未给绝对耗时 | 锦标赛的随机性复现 |
| 概率质量边界搜索 + 稳定同分 | EchoStone #828 | 未给绝对耗时 | 边界搜索的精度 |
| 融合 top-k/top-p 尾（三步合一） | XLANG2026 #822 | 4.086 → 0.381 ms | mask/compact/renorm 的等价性 |
| 片上二分 Sort-Free Top-P + 分块 Penalty | lxy #825 | 未给绝对耗时 | penalty 与 top-p 的顺序 |

**共同点**：都在消除“全词表排序”和“多趟 kernel”。词表 130,560 维时，排序是 step 里最不划算的部分。

### 3.3 稀疏谱系

| 做法 | 谁 | 粒度 | 信号来源 |
|---|---|---|---|
| 跨层金字塔 + 末尾观测窗投票 + 邻域平滑 | heyewuyue #827 | 物理页，按层递减比例 | 末尾 256 token 的注意力观测 |
| 块稀疏因果预填 Top-25% | heyewuyue #827 | 128-token 块，8 Q 头共享 | 在线块打分 |
| 页级 K 逐维 min/max 摘要 | EchoStone #828 | KV 页，跨头共享 | 存 KV 时顺手统计 |
| 分段 paged decode | XLANG2026 #822 | seq × kv_head × segment | 无稀疏，靠分段均衡 |
| 长任务优先 + 宽 prefill 分块 | EchoStone #828 | 请求级 | 调度 |

**共同点**：信号都来自“已经存在的数据”（注意力、K 统计），没有训练 scorer；共享粒度越粗，元数据越便宜。

### 3.4 量化谱系

| 做法 | 谁 | 校准 | 作用点 |
|---|---|---|---|
| 免校准在线 W8A8 + Hadamard + 2 的幂平滑 | lxy #825 | 不需要 | 168 线性层 + lm_head |
| W8A8 预填 + W4 gate_up 解码 | heyewuyue #827 | 未说明 | prefill / decode 分开 |
| INT8 gate/up 单份权重 | EchoStone #828 | 按通道 | MLP，释放 BF16 副本 |
| W4 派生权重缓冲 | SanGuoShaNB #864 | 派生 | 天数 |
| 压缩词嵌入 | DPXFLY #823 | — | embedding |
| W8A8 投影 | j2026113 #797 | — | 沐曦 |

**共同点**：量化不是“全模型一个格式”，而是按层/按阶段选格式；decode 与 prefill 可以用不同精度。

### 3.5 调度谱系

| 做法 | 谁 | 解决的问题 |
|---|---|---|
| 容量感知准入 + 4×32 波形 | xioshark #821 | 16K 零抢占 |
| Cohort=2（prefill 后插 decode） | DPXFLY #823 | 吞吐与 TTFT 的争抢 |
| HBM 局部性 KV block 队列 | lxy #825 | block 访问局部性 |
| 长任务优先 + 宽 prefill 分块 | EchoStone #828 | 长短请求混跑 |
| future-KV 预留 + 显存画像 | SanGuoShaNB #864 | 接纳时不 OOM |
| 动态批处理 + CachedOp 直连 | platinum #824 | 图开销 |

### 3.6 运行时/工程谱系

| 做法 | 谁 | 收益 |
|---|---|---|
| 零拷贝元数据（锁页 NumPy + 签名缓存） | heyewuyue #827 | 0.005 ms/step |
| 消除逐层 D2H `tolist()` | xioshark #821 | 每层一次同步消失 |
| 零同步 Worker（step 准备 + 异步输出环） | lxy #825 | host 空隙 |
| PostGrad FX 图融合 | lxy #825 | 小算子 launch |
| 混合分发（厂商 mm + FlagGems LMHead） | xioshark #821 | 大 M / 小 M 各取所长 |
| 页对齐厂商预填 + 去分页双 gather | XLANG2026 #822 | 厂商 kernel 可用 |
| `FULL_DECODE_ONLY` 图 | platinum #824、SanGuoShaNB #864 | decode 图开销 |

---

## 4. 赛道一：算子模式库

### 4.0 先校准口径

- 赛道一的倍率是**单算子相对基线实现**。基线常常是 Python 循环、多次 eager 调用或未向量化实现，所以 13,569× 不代表端到端 13,569×。
- 不同算子的倍率不可横向比较；同一算子的不同厂商也不可比。
- **同一算子也可能有多个实现**：榜单倍率属于榜首团队，公开 PR 可能是另一支队伍的版本。读代码学写法可以，别把写法当成榜首成绩的原因。
- 真正可迁移的是**写法与判断**，不是数字。

### 4.1 Top 算子索引（本轮读过代码的）

| 算子 | 榜首倍率 | 本轮读的 PR | 模式 | 一句话写法 |
|---|---:|---|---|---|
| ep_scatter | 15201× | #219 | 角色分工 + 前缀排名 + 字节搬运 | 一次发射里专家建 slab、token 算 rank；`reinterpret(uint8)` 搬变长行 |
| relu2 | 13569× | #159 | 网格步长 + 形状快路径 + 厂商配置 | 扁平 grid-stride；`S1==1 and S0==D` 时 offset 直接等于 i |
| concat_and_cast_mha_k | 1910× | #148 | 布局特化 + 打包搬运 | 四个 kernel 按 stride/dtype 选；bf16 视作 uint64，一次搬 4 个 |
| compute_position | 1748× | #143 | 前缀和复用 | 向量内 exclusive prefix；G=2 分组共享前缀 |
| moe_align_block_size | 1075× | #152 | 打包排序键 | `sort(bucket*BN + i)` 一次排序得到分组顺序；cumsum 出 group id |
| apply_token_bitmask | 709× | #56 | 位解包 + 核心数网格 | 32 位一字解包；2048 block、8 warps；`CORES` 个 tile 循环 |
| chunk_state_varlen | 707× | #61 | 3D 网格 + 头折叠 | `block_m = HEADS_PER_TILE*BLOCK_P`；acc reshape 回头维 |
| fused_rmsnorm | 703× | #59 | 最小正确核 | 一行一个 program，`next_pow2(W)`，2 warps，20 行 |
| fixup_zero_kv | 660× | #140 | 哨兵 + 特化 | 零长 KV 用 `-inf` LSE；`hd==BLOCK_HD` 走无 mask 分支 |
| w8a8_block_int8_matmul | 659× | #101 | 动态 tile + 组量化 | `BLOCK_M=_pow2_at_most(M,64)`；`tl.dot(..., out_dtype=int32)` |
| per_group_transpose | 632× | #39 | tile 内转置 | 2D 网格 (expert, k_block)，`tl.trans` 32×32 |
| chunk_kda_scaled_dot_kkt | 476× | #268 | 常量元组 + 精度拆分 | `META` 打包所有 stride；`_pair_sum` 高低位拆和 |
| unpad_draft_extend_output | 423× | #144 | 去 padding 直写 | 按 cu_seqlens 直接算目的偏移，不生成中间 padded 张量 |
| create_flashinfer_kv_indices | 417× | #126 | 索引生成 + 宽度选择 | 2D 网格 (batch, chunk)，`CH` 步长循环；int64 视作 int32 |
| w8a8_block_fp8_matmul | 377× | #304 | 打包解码 + 双路解码 | fp8 从 uint32 字里 `p//2` 取；A/B 同一 kernel 解码 |
| create_flashmla_kv_indices | 344× | #138 | 索引生成 | 分段循环 + 边界 clamp，固定 launch |
| decode_grouped_attention | 303× | #52 | 在线 softmax + GQA 工作单元 | `(batch, cdiv(group_size, block_h), kv_heads)`；running max/sum |
| fused_gdn_gating | 288× | #103 | 扁平化 + 阈值保护 | `batch*heads` 一维；softplus 用 `beta*x<=threshold` 分支避免溢出 |
| murmur_hash32 | 282× | #398 | uint32 环绕算术 + 常量元组 | 乘法全转 uint32；`META` 传 stride；小 M 走 B=64 的 tiny kernel |
| store_cache_4d | 207× | #200 | 地址映射 + 索引宽度 | `_src/_save/_pair/_flat` 四形态；`NP*P<2^31` 时用 int32 |
| qkv_lora_b | 182× | #58 | 小 GEMM 融合 | `tl.dot` + 固定 tile；LoRA B 与主投影合并 |
| fused_recurrent_kda | 146× | #409 | 静态展开的递推 | `static_range` 展开时间步，状态留在寄存器 |
| indexed_scale_shift | 143× | #149 | gather + 融合 | 索引读、缩放、移位一个 kernel |
| decode_attention | 103× | #53 | 多种 decode 形态 | serial/dot/group4/split 四套，按形状分发 |
| linear_decode_forward | 97× | #175 | 多形态 + 行块 | full/loop/rowblock/masked/single 五套，按 batch 选 |
| fused_moe_dispatch_index | 85× | #117 | 直方图 + 前缀 + atomic 回退 | hist/scan/scatter 三核；小规模走 atomic |
| deepep_post_reorder | 79× | #118 | 全行特化 + 索引宽度 | `fullrow_i32/i64`、`generic_i32/i64`、`wide` 多形态 |
| chain_speculative_sampling | 78× | #100 | 静态展开的拒绝采样 | 大量 load/gather + `atomic_max` 归约，时间步展开 |
| quant_store_kv_mxfp8 | 63× | #301 | 位编码 + 直接存 | `_encode_byte/_quant_word` 在写 KV 时完成 mxfp8 |
| fla_layernorm_gated | 61× | #91 | 融合 norm + gate | 一次读入，norm 与 gate 同核 |
| moe_fused_gate | 59× | #71 | 行内 top-k + 归一化 | 专家循环静态展开；`tl.where` 做 mask/renorm |
| softcap_out | 59× | #62 | 逐元素 + 厂商配置 | `tanh` 软化 logits；按 S60/通用选 launch |
| chunked_sgmv_expand | 55× | #90 | 分块 GEMM | LoRA expand 按 token 分块，`tl.dot` |
| create_chunked_prefix_cache_kv_indices | 52× | #164 | int32 索引 + 满块/尾块 | 注释里证明 `pool_index*max_context` 不溢出；满块无 mask |
| build_trtllm_mha_page_table | 39× | #122 | 两级页表生成 | `_page_rows` + `_page_blocks`；`num_warps=1` |
| interleaved_rope | 39× | #63 | 交错布局的 where 选择 | 不 gather，按列奇偶 `tl.where` 选 cos/sin |
| hadamard_transform | 33× | #220 | reshape/permute/join/split 实现 FWHT | 多层 `static_range`，无跨线程通信 |
| awq_dequantize | 28× | #314 | 反量化 + interleave | 权重按 pack 布局 `tl.interleave` 还原；`inline_asm` 少量热点 |
| reshape_and_cache_flash | 26× | #375 | 快路径 + 通用路径 | `_flat/_flat_cuda/_stripes/_strided` 四形态；grid 按 token 数截断 |

> **归因注意**：`榜首倍率` 属于该赛题榜首团队；`本轮读的 PR` 是公开仓库里同算子的合并实现。两者**不一定同源**——例如 `relu2` 榜首是 KLANG2026，而公开 PR #159 的作者是 gameayagame；`moe_align_block_size`、`apply_token_bitmask`、`fixup_zero_kv`、`w8a8_block_int8_matmul` 等也如此。**表中的“写法”只归因于 PR 代码，不代表榜首的实现。** 同源的只有 c2flow/c2flowDS、torpedo/torpedo-leaf、HAiWORLD/HAi-WORLD 这类 handle 可对应的。
>
> 倍率与名次来自 `[榜单]`；写法来自 `[代码]`。未读实现的算子不在此表。

### 4.2 十六个可复用的写法

#### P1 先写“最小正确核”，再谈融合

`fused_rmsnorm` 只有 20 行：一行一个 program，`BLOCK=next_pow2(W)`，2 warps，一次读、一次归约、一次写。703× 来自“把逐行 Python 变成一个 kernel”，不是来自复杂优化。

```python
row = tl.program_id(0)
c = tl.arange(0, B); m = c < W
x = tl.load(x_ptr + row*W + c, mask=m, other=0.).to(tl.float32)
inv = 1.0 / tl.sqrt(tl.sum(x*x) / W + eps)
w = tl.load(w_ptr + c, mask=m, other=0.).to(tl.float32)
tl.store(out_ptr + row*W + c, x*inv*w, mask=m)
```

**判断**：如果一个算子还在“每行一个 Python 调用”，先做 P1；融合是下一步。

#### P2 形状/布局特化 + 回退链

`concat_and_cast_mha_k` 有四个 kernel：`_packed_contiguous`（全连续 + bf16）、`_copy`（通用 stride + 网格步长）、`_segments`（按列分段）、`_rows`（按 token/头成行）。dispatch 先算一个 `packed` 谓词，再选 kernel。

```python
packed = (dtype == bf16 and dn % 4 == dr % 4 == 0
          and stride(-1) == 1 and stride(0) % 4 == 0 ...)
if packed and contiguous: _packed_contiguous[...]
else:                    _copy[...]   # 通用回退
```

**判断**：为最常见的 2–4 种形状各写一个核，永远保留一个通用回退；不要写“一个核吃所有 stride”。

#### P3 打包搬运：把 4 个元素当一个字

同一个核里把 bf16 指针转成 `uint64`，`SIZE//4`、stride 也除 4，一次搬 4 个元素：

```python
if PACK:
    N = N.to(tl.pointer_type(tl.uint64))
    OUT = OUT.to(tl.pointer_type(tl.uint64))
i = tl.program_id(0)*512 + tl.arange(0, 512)   # 512*8B = 4KB
```

fp8 版本则从 `uint32` 字里取两个 fp8（`p // 2`）。`store_cache_4d`、`reshape_and_cache_flash` 也各自有打包/非打包两路。

**判断**：拷贝/拼接类算子的上限是带宽；先保证每次事务搬满 8/16 B。

#### P4 角色分工：一次发射做两件事

`ep_scatter` 的小规模路径把网格设成 `E + T`：前 `E` 个 program 建每个专家的 slab 起点，后 `T` 个 program 处理 token。两类角色在同一个 kernel 里，靠 `pid` 区分。

```python
if pid < E:   # 专家：写 slab 起点
    ...
else:         # token：算 rank、写目标
    starts = tl.sum(tl.where(es[None,:] < experts[:,None], counts[None,:], 0), 1)
```

**判断**：两个相邻阶段都很小、且第二个阶段只依赖第一个阶段的输出时，合成一次发射能省掉一次全局同步。

#### P5 两遍直方图 + 前缀 + atomic scatter

大规模 `ep_scatter` 拆成 `_prepare`（每专家起点、`m_indices`）和 `_dispatch`（每 token 一个 program，`num_warps=1`）。写入位置用 relaxed atomic 拿序号：

```python
slot = tl.atomic_add(S + e * S0, 1, sem="relaxed")
tl.store(out + slot, row)
```

`fused_moe_dispatch_index` 也是 hist → scan → scatter 三核，小规模回退到 atomic。

**判断**：需要稳定顺序时用前缀和；不要求顺序时用 atomic，省掉一整遍扫描。

#### P6 打包排序键：一次排序得到分组顺序

`moe_align_block_size` 把 `(bucket, index)` 编码进一个整数再排序：

```python
bucket = tl.where(...)          # 每个 token 属于哪个 block
ordered = tl.sort(bucket * BN + i)
group = tl.cumsum(...)          # 有序键上的组号
```

sentinel 用 `N` 填充，排序后尾部自然聚在一起。

**判断**：多键排序先编码成一键；比“排序 + 稳定重排”少一趟。

#### P7 前缀和复用：一组算一次

`compute_position` 先用向量内归约算 exclusive prefix，再在 `_grouped` 路径里让 G=2 行共享同一份前缀。`EchoStone` 在模型层也做了同样的事：每步只构造一次累计长度，各层共享。

**判断**：扫描结果只依赖组内前面元素时，按组摊一次，不要每行重算。

#### P8 索引宽度：证明上界后用 int32

`create_flashinfer_kv_indices` 把 int64 张量 `view(torch.int32)`，stride 翻倍，用两个 int32 表示一个 int64 索引。`create_chunked_prefix_cache_kv_indices` 在注释里证 `pool_index * max_context` 不溢出 int32。`store_cache_4d` / `murmur_hash32` 按 `NP*P < 2^31` 选 int32/int64。

```python
if t.dtype == torch.int64:
    return t.contiguous().view(torch.int32), 2   # stride *= 2
```

**判断**：索引算术是真实的内存与指令成本；先写清上界，再决定宽度。

#### P9 哨兵与掩码消除分支

- `fixup_zero_kv`：零长 KV 的 LSE 填 `-inf`，后续 softmax 自然得到 0；`hd == BLOCK_HD` 时走无 mask 的特化分支。
- `apply_token_bitmask`：掩码按 32 位字解包，保留/丢弃用 `tl.where`，不写分支。
- `moe_align`：padding 用 `N` 作哨兵。

**判断**：GPU 上分支比掩码贵；能用一个不可能值表达“无效”，就不要写 if。

#### P10 量化 GEMM：tile 从形状推导，组 scale 用整除索引

```python
BLOCK_M = _pow2_at_most(M, 64)          # 随 M 收缩，避免小 M 浪费
BLOCK_N = 64 if block_n >= 64 else block_n
acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
for k in range(0, tl.cdiv(K, BLOCK_K)):
    a = tl.load(...); b = tl.load(...)
    prod = tl.dot(a, b, out_dtype=tl.int32)
    ks = (k * BLOCK_K) // group_k       # 组 scale 的下标
    acc += prod.to(tl.float32) * ascale[ks] * bscale[ks]
```

fp8 版本在同一个 kernel 里解码 A 和 B（`_decode_both`），并保留 `input_precision="ieee"` 的慢路径。

**判断**：serving 的 M 从 1 到几千，固定 tile 一定浪费；tile 要跟 M 走，scale 下标用整除而不是查表。

#### P11 转置在 tile 内完成

`per_group_transpose` 的网格是 `(num_experts, cdiv(K, 32))`，每个 program 循环自己专家的行，读 `32×32` tile，`tl.trans` 后写回：

```python
values = tl.load(in_ptr + group_base + rows[:,None]*K + ks[None,:], mask=...)
tl.store(out_ptr + group_base + ks[:,None]*group_rows + rows[None,:],
         tl.trans(values), mask=...)
```

**判断**：ragged 分组转置不要先 pad 成一个大矩阵；按组切 tile，组内转置。

#### P12 3D 网格 + 头折叠：把小 M 填满

`chunk_state_varlen` 把多个头折进 dot 的 M 维：

```python
block_m = HEADS_PER_TILE * BLOCK_P
acc = tl.zeros((block_m, BLOCK_N), tl.float32)
acc = tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), acc)
acc = acc.reshape((HEADS_PER_TILE, BLOCK_P, BLOCK_N))
```

`decode_grouped_attention` 则把 GQA 的 query 组当工作单元：网格 `(batch, cdiv(group_size, block_h), kv_heads)`，配置 `(block_h, block_n, warps)` 取 `(16,32,4)` 或 `(128,32,8)`。

**判断**：decode 的 M 很小，单头单 batch 填不满 tensor core；把头/组折进 M 是标准解。

#### P13 在线 softmax：running max/sum 与分段

```python
running_max = tl.full((BLOCK_H,), -inf, tl.float32)
running_sum = tl.zeros((BLOCK_H,), tl.float32)
for start in tl.range(0, end, BLOCK_N):
    s = tl.dot(q, tl.trans(k)) * scale
    m_new = tl.maximum(running_max, tl.max(s, 1))
    p = tl.exp(s - m_new[:, None])
    running_sum = running_sum * tl.exp(running_max - m_new) + tl.sum(p, 1)
    acc = acc * tl.exp(running_max - m_new)[:, None] + tl.dot(p, v)
    running_max = m_new
```

**判断**：分段/分页 decode 的核心就是这个递推；先把 rescale 写对，再谈 tile。

#### P14 位运算与格式编码

- `murmur_hash32`：所有乘法 `.to(tl.uint32)` 强制环绕；种子按 dtype 分路（int32/int64）。
- fp8 编码：`rounded = (abs(v) + magic_bits).to(uint32, bitcast)`，NaN 写 `127 | sign`，最后 `& 255`。
- `quant_store_kv_mxfp8`：`_encode_byte`/`_quant_word` 在写 KV 时完成编码。
- `quantize_fp4_indexer`：E2M1 码表 + `inline_asm` 处理成对有限值。

**判断**：格式转换是位操作，放在 epilogue；舍入语义要逐位对齐参考实现。

#### P15 静态展开 + 常量元组

`chunk_kda_scaled_dot_kkt` 把所有 shape/stride 打进 `META: tl.constexpr` 元组，kernel 里用 `META[i]` 取；`hadamard_transform` 用多层 `static_range` 展开 FWHT；`chain_speculative_sampling` 静态展开拒绝采样链。

```python
M: tl.constexpr = META[0]; SS: tl.constexpr = META[1]
...
for step in tl.static_range(STEPS): ...
```

**判断**：固定深度的算法（FWHT、扫描、投机链）展开后没有循环开销；shape/stride 进 constexpr 能让编译器消掉大量算术。

#### P16 网格步长 / 核心数适配 / 厂商配置

`relu2` 的网格步长循环：

```python
for i in range(pid*B, N, num_programs*B):
    ...
```

`apply_token_bitmask` 用 `CORES` 个 tile 循环覆盖 `n_tiles`。`relu2` 的 block 按厂商钉：Ascend 16384×40、Enflame 16384×128（2 warps）、通用 1024。`decode_grouped_attention`、`softcap_out`、`linear_decode_forward` 也各有配置表。

**判断**：serving 里不要运行时 autotune；离线测出每厂商/每形状的配置，钉死在表里。

### 4.3 从这些 PR 能学到的工程习惯

- **一文件一算子**，带 `__all__`、参数校验、同文件 `reference` 实现和测试。review 和合并成本低。
- **注释写“为什么”**：为什么 int32 不溢出、为什么这个 stride 能打包、为什么 `num_warps=1`。
- **回退路径永远存在**：每个特化核旁边都有一个通用核。
- **数值对齐写进 PR**：最大误差、测试形状、参考实现。
- **小步提交**：一次一个算子，便于定位性能回归。

---

## 5. 赛道一 → 赛道二迁移表

本题（MiniCPM5-2B，dense，GQA 16/2，42 层，无 MoE，无线性注意力）真正能吃到的只有六类：

| 赛道一模式 | 赛道二落点 | 证据 | 我们的状态 |
|---|---|---|---|
| KV 索引/页表生成（#126 #138 #122 #164） | 每步 decode 的元数据；小核但在关键路径 | xioshark 消除逐层 D2H；heyewuyue 零拷贝 0.005 ms | 部分做了 launch 合并 |
| KV 存储/布局（#200 #375 #301） | prefill 写 cache；融合 cast/quant/layout | platinum 位平面、EchoStone INT8 写页 | 未做压缩布局 |
| 采样（#56 #62 #100） | top-p/top-k 尾；全词表排序是公共浪费 | 4 支队伍 5–40× | 只做了 MetaX 直方图 top-p |
| 量化 GEMM（#101 #304 #314） | 线性层 W8A8/W4；decode 带宽与 prefill 算力 | 头部全部使用 | 未做 |
| MLP/小算子融合（#402 #72 #58 #63） | gate/up+SiLU、QKV+RoPE、norm | Pramanix、XLANG2026、starwing | 未做 |
| attention 工作单元/在线 softmax（#52 #53 #61） | paged prefill/decode、GQA 头折叠 | XLANG2026 分段、xioshark 16-warp | 做了 prefill 加宽，decode 未换表示 |

**不适用但模式可借**：

- MoE dispatch/align（#219 #152 #117 #118 #71）：本题无 MoE。可借的是“角色分工”“打包排序键”“hist→scan→scatter”。
- 线性注意力/状态扫描（#61 #268 #409 #90）：本题不是线性注意力。可借的是“3D 网格 + 头折叠”“常量元组”。

**优先级（按赛道二证据）**：

1. KV 表示（容量 → 抢占 → 16K 墙钟）：收益最大，风险在精度与行宽。
2. 采样尾（低风险、可独立验证）：先量占比，再决定。
3. 量化（W8A8 预填 / W4 解码）：收益大，但需要精度与规则确认。
4. attention（分段、头折叠、在线 softmax）：中收益，工程量大。
5. 元数据/同步（零拷贝、去 D2H、融合 launch）：低风险，常被忽略。
6. 小算子融合（gate/up、QKV+RoPE）：低风险，边际收益看占比。

---

## 6. 创新点清单：哪些是“真新”，哪些是“组合得好”

| 创新 | 类型 | 谁 | 为什么算新 | 可复用性 |
|---|---|---|---|---|
| 末尾观测窗 + 跨层投票 + 邻域平滑的页剪枝 | 算法 | heyewuyue #827 | 免训练的跨层冗余信号；比例按层递减 | 高（任何多层 Transformer） |
| K4V2 + INT8 热窗 + 132B 行 | 表示 | heyewuyue #827 | 冷/热分层精度，兼顾容量与长上下文 | 高 |
| 二分阈值无排序 top-p | 算法 | heyewuyue #827 | O(V) 替代 O(V log V)，语义严格 | 高 |
| 免校准在线 W8A8（Hadamard + 2 的幂平滑 + 最小二乘流式） | 表示/工程 | lxyIsVibing #825 | 去掉校准集这个部署障碍 | 高 |
| PostGrad FX 图融合量化 | 编译 | lxyIsVibing #825 | 量化 epilogue 进图，而非 eager | 中（依赖框架） |
| 零同步 step 准备 + 异步输出环 | 运行时 | lxyIsVibing #825 | 把 host 往返从 step 里拿掉 | 高 |
| K8V5 位平面（I8G16 / I5G32） | 表示 | platinum #824 | 5-bit 也能保行宽 | 中（打包复杂） |
| 两遍 Gumbel 锦标赛 + 8-Pivot 收缩 | 算法 | platinum #824 | 候选集快速收缩 | 高 |
| 页级 K 逐维 min/max 摘要 | 算法 | EchoStone #828 | 存 KV 时顺手得到重要性信号 | 高 |
| 容量感知准入 + 4×32 零抢占波形 | 调度 | xioshark #821 | 把容量变成可编排的波形 | 高 |
| Cohort=2 prefill/decode 穿插 | 调度 | DPXFLY #823 | 显式处理两类请求的争抢 | 高 |
| 混合分发（厂商 mm + FlagGems LMHead） | 工程 | xioshark #821 | 按 M 大小分工 | 高 |
| base-2 在线 softmax + 分段工作单元 | 算法 | XLANG2026 #822 | 长短请求共用 kernel | 中 |
| 双累加器融合 SwiGLU | 融合 | platinum #824、Pramanix #835 | 一次读入算两个投影 | 高 |
| 单趟 Gumbel-Max + 64-CTA 采样 | 算法 | xioshark #821 | 寄存器级采样 | 高 |
| fp8 位编码 + NaN 保留 | 算子 | yzw1128 #402 | 位魔法舍入，嵌进融合核 | 高 |

**判断标准**：真新 = 改变了“表示”或“算法”，能说清为什么成立；组合得好 = 把已知手段在本硬件上落到默认路径。两者都能得分，但前者撑上限，后者撑稳定性。

---

## 7. 复现与引用注意

### 7.1 官方复验 ≠ PR 自报

| 队伍 | 自报 | 官方 | 差异来源 |
|---|---|---|---|
| heyewuyue | 天数 9.26×/32.53×（默认）、20,477/37,106（极速） | +1862.17% | 官方对应极速档（推算） |
| lxyIsVibing | 天数 5.75×/11.44× | +714.85% | 接近（自报均值约 8.6×，官方 8.15×）；轮次口径不同 |
| starwing | 沐曦 bf16 2.11× 均值；INT8 开 2.29× | +107.88% | 官方按默认（INT8 关） |
| SanGuoShaNB | 天数 3.473×/5.464× | +332.80%（天数） | 天数吻合；沐曦未过 10% 门槛 |
| XLANG2026 | 天数均值 3.21×、沐曦 1.94× | +267.45% / +101.58% | 接近 |

**规则**：引用别人数字时，先问“官方复验还是自报”；两者不能混在同一个表里做比较。

### 7.2 违规清单（榜单明示）

- 起服参数被改（批次 token 上限、图配置）：xioshark、HeriTech。
- 双平台未分别替换/还原独立源码快照：SanGuoShaNB、j2026113、LuminousBazaar、StackFlux、nobody。
- TTFT 超限：SanGuoShaNB（沐曦 4K）、limitless（沐曦 4K/16K）。
- 精度不达标：kkk123（天数 94.29%）。
- 轮次被改（4 轮改 1 轮）：kkk123。

**规则**：这些都是“一票否决/清零”级别的，不是性能问题。开工前把规则清单书面确认。

### 7.3 PR 状态

- 赛道二 10 个公开 PR 全部为 `open`（含 #827、#825 等）；另有 #778、#864 用不同标题，未进“赛道2”检索。
- 赛道一 247 个 PR，其中 210 merged、31 open、6 closed。引用时注明状态。
- jaykay233（第 4）无公开 PR；不要推测其方法。

### 7.4 单算子倍率

- 13,569×（relu2）、15,201×（ep_scatter）是相对极慢的基线实现；端到端收益要看该算子占 step 的比例。
- 同一算子的不同 PR 倍率不可比（基线可能不同、厂商可能不同）。
- 赛道二的端到端倍率同样受基线影响：官方基线是固定镜像下的 `vllm serve`，自报复现基线可能低 5–7%。

---

## 8. 一页总结

- **名次来自表示层**：KV 压缩、量化、稀疏、采样融合；调 tile 只能逼近已有地板。
- **天数决定名次**：分差的 84% 在天数；32 GiB / 16 SM [待核] 让容量与算力同时紧，表示变更的边际收益最大。
- **采样尾是公共便宜分**：全词表排序在 130,560 维下是纯浪费，5 支队伍用不同办法把它拿掉。
- **默认档就是复验档**：默认关掉的优化等于没交；最好配置必须默认开、可回滚。
- **规则与单平台是乘法项**：一个平台接近零、创新分为零、或起服参数违规，都能把另一个平台的漂亮数字压掉。
- **算子级迁移的是写法**：最小正确核 → 布局特化 → 打包搬运 → 前缀复用 → 位编码 → 常量元组 → 厂商配置；不是倍率。
- **创新分的来源是可命名的机制**：免校准、零同步、页摘要、波形准入、二分采样。不是“我用了 W8A8”。