# 杠杆目录：先换表示，再换算法，然后融合，最后调参

每个杠杆都按同一模板写：**改什么 / 何时赢 / 何时输 / 怎么验**。
案例数字只作量级参考，不要跨硬件照搬。

---

## 1. KV Cache 压缩（最高杠杆）

**改什么**：KV 的存储精度、布局、分块、热窗。

常见形态：

- **K8V4**：K 8-bit、V 4-bit（必须打包）；容量约 2.67×（不含 scale），含 per-token K scale 与 group-32 V scale 约 2.5×；decode 的 KV 读字节降到约 0.4×。
- **K4V2**：K 4-bit、V 2-bit；容量可达 5×；通常对热窗（最近 N token）保留 INT8，避免精度崩。
- **INT8 KV**：容量 2×，实现简单；注意 per-head/per-token scale。
- **分页/分块 + scale 单独成张量**：避免把 head_dim 垫到非对齐宽度。

**何时赢**：

- 并发需求 > KV 容量（长上下文常见）。
- decode 已贴带宽地板，只能靠少读字节。
- 长上下文、容量敏感、换出/重算明显。

**何时输**：

- 压缩后每行有效字节 < 16B，向量化从 16B 退化成 4B，带宽收益被吃掉。
- 只换 dtype 不换布局；padding 破坏对齐（典型：128 → 132）。
- 没有热窗/分层精度，长上下文精度掉。
- 与 CUDA Graph / 静态页表不兼容。

**怎么验**：

- 先算容量与字节收益；再测各计分场景端到端。
- 精度：math/长上下文/RULER/边界输入；至少两类。
- 行宽：检查生成的 Triton/CUDA 代码是否仍是宽向量。
- 逐步：先 INT8 → 再 K8V4 → 再 K4V2；每步单独 A/B。

---

## 2. 权重/激活量化（W8A8、W4）

**改什么**：prefill 的线性层算力、权重带宽；加载期从 BF16 派生 INT8/INT4 权重。

**何时赢**：prefill 算力受限（长上下文常见）；有效峰值低、SM 少；权重读取占 decode 字节的一部分。

**何时输**：精度红线；小批量 GEMM 的 dequant 开销；没有对应硬件的 INT8/INT4 指令；规则不允许。

**怎么验**：官方精度集 + 长上下文；prefill 单请求 MFU；端到端两场景；检查 dequant 是否在关键路径。

---

## 3. 采样尾部（常被忽略的高杠杆）

**改什么**：`top-k/top-p` 的全词表排序、mask、renormalize 链。

常见形态：

- **无排序 top-p**：按概率质量分桶/二分找阈值，O(V) 而不是 O(V log V)。
- **融合 top-k + top-p + 采样**：一次 kernel 完成。
- **直方图两遍扫描**：第一遍累计质量，第二遍取阈值。

**何时赢**：词表大（10 万+）；decode 每步都过；采样在 step 时间中占比高（小批量时尤其明显）。

**何时输**：语义边界（概率近乎相等的 token 可能多留/少留）；温度/top-p 语义必须一致；CUDA Graph 捕获。

**怎么验**：与 PyTorch 参考做分布/贪心对比；TV distance 在采样噪声内；端到端 TPOT；边界 p 值（0、1、极小）。

---

## 4. Prefill Attention

**改什么**：query tile、KV tile、launch 顺序、页对齐、稀疏/近似。

常见形态：

- **BLOCK_Q 按 token 数而不是 GQA 头比**：上游常用 `BLOCK_M=16/BLOCK_Q=2`，prefill 每个 program 重读整段 KV；加宽到 8 可把重复读取降到 1/4。
- **launch 顺序反转**：长 KV 前缀的 q-block 先发，削小 SM 设备的尾部空闲。
- **页对齐的厂商 prefill**：两 gather 去分页、varlen `out=`。
- **块稀疏/金字塔剪枝**：按观测窗/投票剪 KV 页；近似 attention。

**何时赢**：长上下文、prefill 占比高；SM 少；KV 重读明显；精度有余量。

**何时输**：tile 跨 warp 宽度不通用（32 vs 64）；smem 超限；近似导致长上下文精度掉；混合批把 decode 也推上 prefill 路径。

**怎么验**：单请求 prefill MFU；各场景多轮；精度 + 长上下文；检查回退路径（失败要显式，不要静默换 tile）。

---

## 5. Decode Attention

**改什么**：分页寻址、KV tile、线程/warp 映射、输出写入。

**何时赢**：decode 占大头（短上下文、长输出）；已贴带宽地板时，改布局/字节；分页版与连续版数值一致后再上。

**何时输**：只调 tile，不减少字节；行宽退化；GQA head 映射错；CUDA Graph 不兼容；原子操作/同步过多。

**怎么验**：与 PyTorch 全注意力对拍；贪心 token 逐位一致；单步 µs/层；端到端 TPOT；不同并发。

---

## 6. 融合算子

**改什么**：把多次 eager launch 合成一个 kernel。

常见形态：gate/up + SiLU、QKV + RoPE、norm + residual、sampling、MoE align、KV store。

**何时赢**：小批量、逐层调用多、host 空隙大；算子库有缺口。

**何时输**：融合后寄存器/共享内存压力大；编译器不支持；语义边界（NaN、in-place、stride）。

**怎么验**：逐位/容差对比；launch 数；host 时间；端到端。

---

## 7. 调度与容量

**改什么**：连续批、chunked prefill、前缀缓存开关、`max_num_batched_tokens`、混合批拆分、换出策略。

**何时赢**：容量临界、请求长度混合、前缀可复用（真实业务）；随机 prompt 的评测里前缀缓存常为负。

**何时输**：改调度可能超出“只改算子/插件”的规则；混合批拆分可能更慢；chunk 调大不改变容量。

**怎么验**：并发扫描；preemption/swap 计数；TTFT 分布；多轮吞吐；规则确认。

---

## 8. Launch / Tile / Warps（最后做）

**改什么**：`num_warps`、`num_stages`、BLOCK 大小、launch 顺序。

**何时赢**：已经贴地板、只差几个百分点；特定形状有稳定收益。

**何时输**：跨芯片不通用（warp 宽度、smem、寄存器）；收益在噪声内；把“没生效”误判成“没收益”。

**怎么验**：单轮扫描只用于排序；最终用官方多轮；确认补丁真的接管（日志/计数）；跨芯片重扫。

---

## 9. Host 同步 / CUDA Graph

**改什么**：减少 `.item()`、D2H、每步元数据同步；把 decode 图化。

**何时赢**：host 空隙占比高；小 batch；逐层 Python 开销。

**何时输**：图捕获不支持动态形状/分页；静态页表不兼容；收益被 GPU 时间掩盖。

**怎么验**：host 时间 probe；逐位一致；端到端；图捕获成功日志。

---

## 杠杆选择速查

| 现象 | 优先杠杆 |
|---|---|
| 长上下文换出/重算、TTFT 长尾 | KV 压缩扩容量、换出策略 |
| decode 占比高、attention 贴地板 | KV 字节、采样融合、decode 布局 |
| prefill 占比高、MFU 低 | W8A8/W4、prefill tile/页对齐、稀疏 |
| 采样耗时 10ms+ | 无排序 top-p、融合采样 |
| host 空隙大、launch 多 | 融合算子、CUDA Graph、减少同步 |
| 只差 3–5% | tile/warps/launch（最后做） |