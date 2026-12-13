# 双 RTX 2080 Ti 上的 MiniMax H3 推理优化

## 张量并行、主机权重缓存复用与显式精度取舍

Luna-AI-Infra | 工程实验报告 | 2026年10月25日

## 摘要

本文记录在两张22GB RTX2080Ti上运行MiniMax H3的ComfyUI工程优化。实现组合了TP2、事件驱动P2P、分组权重流式搬运、canonical CPU打包缓存、Qwen流式编码、VAE预载及可选SM75内核。一次配对组合实验将5秒视频的完整请求耗时从115.734秒降至110.617秒；另一组切换长度的连续任务中，主干准备从62.234秒降至约0.5秒，并避免重复打包。实验包含480p的5秒、10秒和15秒完整输出。这些结果不能累乘为统一加速比，也不能证明画质不变。部分低精度选项有局部误差，部分更快候选因失败撤回，重复重任务中的CUDA错误尚未定位。

## 1. 研究范围与主要工作

主机内存诊断补充（2026年11月7日）：E103 的纯 CPU 加载复现了 4GiB cgroup OOM kill。需要区分物理内存、继承的服务限额、模型文件及保留的 CPU packs，详见[主机内存排查](../HOST_MEMORY.md)。启动器拒绝低于8GiB预算的进程，并不表示8GiB可完整生成，也不是64GB支持验证。下文历史性能数据不变。

新增显式磁盘映射 pack 实验方案，保留张量存储值，同时允许回收文件页。CPU布局和生命周期检查已通过，真实模型CPU准备验证已结束，范围见以下补充。它改变存储和调度，不是新的精度档或已测得的加速；默认速度配置仍为pinned RAM。

目标是在双路DDR3旧平台和有限单卡显存条件下完成实际视频生成。本文的贡献是可集成的工程实现、测量记录和精度取舍分析，不是新视频模型，也不主张达到通用最先进推理速度。

- 专用双卡H3运行时：整数线性层、分块P2P通信、有边界的分组权重驻留。
- canonical不可变主机权重母版：不同token数量使用不同GPU分组时复用CPU布局，避免换长度后重打包。
- Qwen编码器、参考编码器和视频VAE分别优化，通过ComfyUI节点及显式进程开关组合。
- 提供带来源说明的CUDA源码、可移植构建和启动入口，并保留成功、撤回和失败证据。

实现基于Comfy-H3-MultiStream，新增TP2路径与继承的通用MultiStream路径不同。本文测量域是有直接P2P的双SM75显卡，不覆盖任意卡数、新架构或多进程并发生成。

本文为工程报告，未经同行评审。完整生成结果多数是单台机器上的单次观测。公开包使用新的源码历史；历史速度不能自动视为每一项公开打包改动都已通过新的端到端性能验证。

<!-- pagebreak -->

## 2. 实验平台、模型与测量口径

| 项目 | 核实配置 |
|---|---|
| 主机 | Supermicro X9DAi；双Xeon E5-2620 v2，2.10GHz；共12核24线程 |
| 内存 | DDR3 64GB×4，共256GB；配置1066MT/s；双NUMA节点 |
| 显卡 | RTX2080Ti 22GB×2；NVLink，拓扑NV2 |
| 系统 | Ubuntu22.04.5 LTS；Linux5.15.0-191-generic；NVIDIA595.91.07 |
| 运行时 | Python3.11.16；PyTorch2.11.0+cu130；PyTorch CUDA运行时13.0 |
| 内核编译 | CUDA Toolkit12.8；调优INT8 FC2使用CUTLASS3.8.0 |
| ComfyUI | 0.42.0；运行时代码基线46aad33e4d4c0696582611bf450dd93742fa9090 |
| 依赖 | comfy-kitchen0.2.39；comfy-aimdo0.5.6；gguf0.19.0；前端1.57.1 |

记录中的应用HEAD8b21928只在运行时基线上增加部署文档；最终H3运行时记录为4369debd。本公开包不要求功能性的ComfyUI核心补丁，也不要求显卡算力解锁。早期实验采用不同H3实现提交，原报告分别记录。

| 模型组件 | 实际采用版本 |
|---|---|
| 主干 | 完整、未剪枝的FL2VA或Ref2VA INT8 ConvRot；保留原AdaLN结构 |
| 条件编码器 | H3专用Qwen3-VL-32B，50层变体，GGUF Q4_K_M |
| 视频 / 音频VAE | FP16视频权重文件 / FP32音频权重文件 |
| Turbo适配器 | Larry v4 step600 EMA，BF16存储，运行时FP32增量，强度1 |

FL2VA与Ref2VA属于不同任务版本，不能随意互换。Qwen的Q4_K_M只描述其量化存储，不意味着H3主干是4位。仓库模型清单提供文件名、字节数、SHA256、固定版本下载URL；本仓库不分发权重。

### 测量定义

完整请求耗时定义为ComfyUI history的execution_start至execution_success，包含条件编码、准备、采样、VAE和保存，不包含排队、服务启动与一次性RAM预载。首请求冷打包、热缓存复用和独立采集运行分开标记。失败没有成功端到端成绩；子范围不得再次加到父范围。

<!-- pagebreak -->

## 3. 权重驻留与canonical主机缓存

主干按连续层分组，每个rank使用两个GPU槽，复制stream通过CUDA事件等待槽位最后一次消费者结束。事件驱动P2P在两卡之间直接交换激活分块。这些改变针对调度和搬运，应与量化、稀疏注意力分别讨论。

canonical布局为每个rank保留不可变CPU权重母版。token数变化后，可以重新选择GPU分组，而只为原CPU布局创建视图。旧grouped布局可能在换组时重新打包。缓存key包含模型身份、相关张量状态、适配器及显式generation；外部任意修改张量仍需要手动失效缓存。

### E60：一次成功的长度切换序列

| 请求 | 端到端 | 主干准备 | CPU打包 |
|---|---:|---:|---:|
| 纯文生5秒，冷 | 216.657秒 | 62.234秒 | 58.015796秒 |
| 纯文生10秒，命中 | 235.156秒 | 0.504秒 | 0.000006秒 |
| 纯文生5秒，热回切 | 123.774秒 | 0.506秒 | 0.000006秒 |

三轮固定864×480、24fps、seed231058、Larry8步Euler/simple、完整FL2VA INT8与Kitchen50。第二轮token更多，不能因为缓存热就预期完整耗时一定比第一轮短。分组视图创建约5.5至6.7毫秒；打包scope的微秒级命中表示跳过工作，不代表整个准备过程没有成本。

![E60阶段耗时](../figures/e60-stage-times.png)

图1：互斥主机节点阶段的耗时堆叠，其余耗时合并在末尾，不是精确GPU事件轨迹。主干准备包含在采样器范围中，不能再相加。

与历史E58观测相比，10秒任务耗时减少24.6%，5秒热回切减少31.1%。由于运行历史、缓存状态不同且均为单次观测，不能把全部差额因果归于canonical；直接证据是CPU缓存命中和重复打包消失。

<!-- pagebreak -->

## 4. 完整视频生成结果

| 实验 | 输出与请求状态 | 完整请求耗时 |
|---|---|---:|
| E52基线 | FL2VA，5秒，热跑 | 115.734秒 |
| E52组合 | 同场景、同seed，热跑 | 110.617秒 |
| E57 | FL2VA，15秒，RAM预载后的首次请求 | 501.450秒 |
| E60 | FL2VA纯文生，10秒，canonical命中 | 235.156秒 |
| E60 | FL2VA纯文生，5秒，热回切 | 123.774秒 |
| E65 | Ref2VA，5秒，双参考，冷请求 | 256.894秒 |
| E75 | Ref2VA，5秒，双参考，未解锁冷请求 | 223.048秒 |

以上均为864×480、24fps，5/10/15秒分别交付120/240/360帧。任务、模型变体和缓存状态不同，不构成等价输入排行榜。E57有首尾帧条件，E60为纯文本。

### E52的配对组合比较

最终组合保留主干original内部输出，启用chunk4096、调优FC2、offset路由、VAE vector融合与局部FP16 FFN累加，LoRA仍采用FP32增量。每种设置各测一次，请求耗时减少4.42%，约1.046倍；视频VAE由18.922降至16.692秒。多项开关同时改变，不能拆出每项的独立收益，也不能证明无损。

最初“全部开启”组合将主干内部线性输出改为FP16，在block18 FC2出现非有限值而撤回。其更快单步耗时不能作为成功生成结果。

### 容量与启动成本分开记录

E57成功交付带音轨的360帧视频。首请求包含CPU打包；启动阶段937.343秒权重预载不计入501.450秒。五份权重约54.8GiB，另有CPU打包副本和运行时分配。GPU峰值19.477/17.135GiB，主机最低可用内存约89.5GiB；没有测第二次完整热跑。

仓库附E52的5秒、E60的10秒和E57的15秒成片。它们证明当次完整输出，不是盲测画质结论。私人历史参考输入未分发，因此涉及这些输入的案例不能仅凭公开素材逐字节复现。

<!-- pagebreak -->

## 5. 局部内核、精度与误差

| 范围 | 基线到候选 | 解释 |
|---|---|---|
| E22早期同输入单卡/TP2 block | 238.039→176.618毫秒 | 1.348倍，旧chunk2048实现，不是当前默认档 |
| E29同输入单卡/TP2 FP32 VAE | 105.816→57.684秒 | 1.834倍，第二遍解码、不含加载，有数值差异 |
| E39真实TP2 VAE block | 混合41.364→FP16 17.546毫秒 | block级2.358倍，精度不同 |
| E44主干TP2 block，原输出精度 | 223.272→220.378毫秒 | 1.013倍，远小于部分孤立GEMM收益 |
| E51 B4 VAE FFN，GPU0/1 | 7.658/7.407→5.376/5.355毫秒 | 约1.38至1.42倍，局部FP16累加 |
| E65 FP32八图参考编码夹具 | 3.776→1.426秒 | 2.647倍，夹具输出逐值一致 |

E39使用真实B4/T1797/C2048 block，包含两次P2P归约、线程派发、cast和同步，不是完整解码器；正常计时采用交错重复且不启用profiler。E44整数检查只覆盖被测shape的局部INT32结果，不代表完整视频逐像素相同。

![E44调优与block范围](../figures/e44-fc2-tuning.png)

图2：只展示原输出精度的完整block比较，223.272与220.378毫秒。1.013倍是温和的整块收益，不是孤立GEMM加速比。不能根据局部更快就晋升Split-K或异步候选。

E51同时改变累加精度和FC2输出舍入，真实局部FFN的relative RMSE约0.42%。它不是纯累加器单因素实验、全VAE误差上界或画质不变证明。主干INT8 GEMM内部累加为INT32，随后缩放转浮点；看到FP32输出张量，不能等同于“FP16乘法加FP32 Tensor Core累加”。

<!-- pagebreak -->

## 6. 重叠证据与失败方案剔除

![E52独立CUDA事件采集](../figures/e52-transfer-overlap.png)

图3：独立事件采集运行中，最后一组计算stream范围与解码器上传窗口。stream范围包含等待，不能视作kernel活跃利用率；采集运行耗时不是正常110.617秒成绩。计算与复制重叠部分不能重复计入墙钟节省。

以下失败和限制保留在公开记录中：

- FP16运行时Larry增量在完整运行中造成音频NaN，推荐配置保留FP32增量。
- E52主干内部FP16输出失败，最终性能配置恢复original。
- 部分half长视频参考DP更快但数值不匹配，保留默认门控，不计为通过验证的加速。
- E58的720p5秒尝试出现非法指令，随后720p10秒未提交；失败耗时不是生成成绩。
- 历史未解锁E61/E64及E73重复请求出现非法指令/Xid。根因未定位，近期冷请求成功不能证明故障已修复。

E75未解锁Ref2VA请求223.048秒；另一次探索性硬件状态下冷观测222.385秒，稳定步中位数分别10.205和10.200秒。单次观测没有显示明显主干采样收益，但不构成统计等价检验。本项目不分发、也不要求显卡算力解锁机制。

现有证据支持部分局部和工作流层面的有效优化，同时表明延迟、精度与稳定性必须分别验证。

<!-- pagebreak -->

## 7. 显式默认值与接入配置

| 设置 | 源码默认 | 性能配置 |
|---|---|---|
| 注意力与保留率 | Sage；选Kitchen时keep0.5 | Kitchen INT8 / 0.5 |
| chunk与驻留 | 2048 / three_groups | API中4096 / auto_tokens |
| CPU权重缓存 | packed_cache关闭，canonical布局 | packed_cache开启，canonical |
| 调优FC2 | vendor | sm75_tuned |
| 主干SwiGLU | joint | joint |
| shared-KV / 索引方案 | 关闭 / baseline | 开启 / offset |
| 主干内部输出 | original | original |
| Qwen执行 | original | stream_tp2 |
| VAE精度 / 激活融合 | tp2_fp16 / off | tp2_fp16 / vector |
| VAE FFN累加 | fp32 | fp16，显式近似 |
| 解码器预载 / 末步预取 | false / false | 配套图中true / true |
| RAM权重加载 | 未开启 | 独立可选启动配置 |

公开启动器省略config时默认加载性能配置，先构建所需库并搭配对应工作流；这项部署选择不是新的性能测量。节点输入和进程配置仍需配套，手动建节点的源码回退值不同于推荐部署。保守配置保留为显式排查选项，不是全FP32画质参考图。

公开启动器关闭全局TF32、低精度reduction及全局FP16累加；VAE局部half累加后端独立于这些全局设置。pipeline/decode精度与generation必须匹配。末步解码器槽位移交只验证了符合条件的Euler、末sigma0与单条件配置。

公开包通过custom_nodes接入，不包含模型。打包增加了库相对路径、构建脚本和可配置RAM启动器。E77重新构建六个C ABI库，并通过双SM75小规模检查：INT8 FC2完整输出及所测SwiGLU/vector结果一致，局部half累加输出有限。这些仅是打包/内核冒烟，不是新的完整视频验证。

使用ComfyUI标准串行队列。3个同时提交的轻量控制任务已串行完成；E60有成功的三次生成序列，但无人值守重任务稳定性仍未解决。致命GPU错误后，不能认为标准队列继续执行就能恢复有效CUDA上下文。

<!-- pagebreak -->

## 8. 复现边界、局限与结论

复现需要同时固定正确的FL2VA/Ref2VA权重、H3 Qwen变体、LoRA、VAE策略、注意力后端、采样器、seed、尺寸帧数、进程配置与缓存历史。公开仓库提供权重哈希/下载版本、UI/API示例、配置及带来源的原生源码。精选历史报告已脱敏，不是原始日志的逐字节副本；原报告SHA256提供来源关联而不暴露私人路径。

局限包括单机、完整生成多数单次、场景seed有限、完整画质消融不足、私人输入省略、经验规划器边界、软硬件组合覆盖不足及重复任务CUDA错误未定位。公开RAM启动器的路径适配仍需要完整模型回归。本文性能属于各自历史实现，不自动覆盖每个公开打包版本。

最直接的证据是有限显存下成功的TP2完整生成、换长度后避免重复CPU打包、调优内核在原精度完整block上的小幅收益，以及VAE明确的精度与性能取舍。5秒视频110.617秒只有连同缓存、任务和精度配置一起报告才有意义。局部加速不能累乘成端到端承诺，局部一致也不能证明整片无损。

## 参考来源与实验关联

- [1] Comfy-H3-MultiStream，上游源码与来源：https://github.com/martonsagi/Comfy-H3-MultiStream
- [2] ComfyUI，H3运行时代码：https://github.com/Comfy-Org/ComfyUI
- [3] MiniMax H3权重集合：https://huggingface.co/Comfy-Org/MiniMax-H3
- [4] H3 Q4_K_M编码器：https://huggingface.co/leejet/MiniMax-H3-GGUF
- [5] Larry H3 Turbo LoRA：https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora
- [6] Sparse Kitchen依赖：https://github.com/Zironic/H3-Optimizations
- [7] NVIDIA CUTLASS：https://github.com/NVIDIA/cutlass
- [8] 本公开版本：https://github.com/Luna-AI-Infra/ComfyUI-H3-2080Ti-TP

E52实现eb7ab3c；E57实现1d1a3ba；E60记录源码bb1fd3c，canonical实现b1c39d2；E75运行时4369debd。公开源码采用全新Git历史，不分发私人历史提交邮箱。实验ID把表格、图和docs/experiments中的脱敏报告关联起来。

E103 另在64GiB、无swap限制下复现了第二rank准备阶段的OOM。磁盘方案在56GiB、无swap下完成真实模型CPU准备，16组抽选字段逐值一致。测试沿用已有H3 GGUF兼容补丁，未运行GPU推理，也不等于物理64GB机器完整生成验收。检查结束后的解释器退出阶段有3条被忽略的ModelPatcher析构异常。见[验证数据](../validation/E103-host-memory.json)。


新增显式自适应启动配置 `configs/performance-auto-memory.json`，需指定Linux SSD目录 `H3_HOST_PACK_DIR`。
有效总额度至少96GiB、当前有效可用至少80GiB时选pinned，否则选disk并禁用原始权重pinning；未知额度也选disk。
这两个值是保守策略阈值，不是实测最低内存。缺目录、不支持的平台或RAM预载组合会明确拒绝。
它只在启动时选择，不是运行中迁移，不会在OOM后重试，不改变精度；后续其他任务挤占内存仍可能OOM。
CPU策略边界测试已覆盖，自动配置完整GPU生成未验收；原默认速度配置不变。


### E103 有上限的混合packs（实验配置）

新增 `performance-hybrid-memory.json`，仍需显式Linux SSD目录。启动时按当前有效可用内存计算主干packs RAM上限：max(0,min(32,可用GiB-40))。
Qwen和准备VAE packs放SSD；主干整份分配能放进剩余额度才走RAM，否则直接走SSD；不会捕获CUDA失败再重试。
视图还在使用时不会提前归还额度。56GiB可用时约允许16GiB packs，即当前一张TP rank；并非两张都常驻。
这是分配顺序策略，不是已经测量过kernel热度的调度；40GiB保留量是启发式，不保证后续推理一定不OOM。
原始权重禁用pinning、不兼容RAM预载，精度和布局不变；默认速度配置和此前auto配置不变。
容量、数值与性能分开报告：混合方案目前只做CPU存储/额度验收，完整GPU生成和加速幅度未验证。
回退：停止候选进程，原performance.json、去掉HOST_PACK变量重启。父提交cf1b872，独立实现提交见分支日志。

### E107：阶段所有权（2026年12月12日）

新增可选内存平衡档：编码及复制流结束后释放Qwen CPU packs；私有VAE完成两rank打包后，仅释放被替代的transformer参数。用户原模型、主干pinned packs、GPU预取及精度不变。CPU所有权/策略测试通过，最新候选64GiB完整生成与吞吐验收因监控失败停止。自动阈值是策略启发式，不能当最低内存承诺。见[内存管理](../HOST_MEMORY.md)。

### E107 验证状态（2026-12-12）

第一阶段 f93cbe2 已在64GiB cgroup、无swap下完成5秒480p视频：首次1007.990秒，包含NAS冷读取和首次打包；打包后的8次50-block执行为10.26–10.91秒，视频VAE17.885秒。Qwen关闭15.525GiB pack、私有VAE释放4.502GiB来源。没有OOM或新Xid，但这不等于物理64GB最低容量或热跑速度已验证。

后续6ee8bfa把语言pack容量从14.412GiB限制为0.576GiB，并改用meta布局扫描及显式缓存策略。实际参考/文本编码结果SHA256与第一阶段一致；初始噪声采集为空，不能据此证明噪声一致；新候选在主干准备期间因nvidia-smi进程查询超过10秒而保护停止，尚无新候选完整采样/热跑成绩。没有重试、发布或把该候选设为默认。详见[脱敏验证范围](../validation/E107-host-lifecycle.json)。


### E108：SSD与受限内存后续（2026-12-12）

五份权重迁入并校验本地SSD后，39074f0显式注册式锁页分配在64GiB/no-swap完成5秒480p首次/热跑：**589.795 / 225.583秒端到端**。热跑编码/采样/视频VAE为107.959/91.103/16.924秒。下一轮热跑GPU1出现Xid13/43及CUDA illegal instruction，整组停止，allocator OOM/retry为0；不能当长队列稳定或物理64GB认证。速度档匹配对照、更长/更高分辨率均未测。可选VAE精确文件来源/pack后备及闲置页回收已有两条完整GPU成片，但连续请求验收失败，不是默认。旧空噪声/逐步sampler记录不证明一致性或有限值，真实解码浮点媒体检查仍有效。见[脱敏结果](../validation/E108-ssd-memory.json)。


### 实验性来源批量刷盘

显式 `H3_HOST_SOURCE_FLUSH=batch` 在原VAE来源复制完后统一刷盘再重绑Parameter；默认仍为 `per_tensor`。CPU字节/身份/失败事务检查通过，真实权重I/O耗时与GPU验收待测，脏页驻留可能增加，尚无吞吐提升或容量下降结论。

后续Linux修复通过有类型声明的 `ctypes.CDLL` 同步调用 `msync`，在SSD写入时释放Python解释器锁；刷盘完成/错误语义及监控门限不变。CPU文件字节、绑定、边界与失败检查通过，GPU链路待验收。

独立compact候选 `H3_HOST_VAE_KEEP_GPU=1` 在成功解码后保留精确GPU分片、释放CPU packs；过大的捐赠缓冲先压缩，双rank同步完成后再交接，预留每卡2GiB分配余量。目标以每卡约2.3GiB常驻显存换掉本机约8GiB CPU锁页预留。CPU字节/forward/失败及租约测试通过，GPU容量与吞吐待验收。默认关闭，不改精度，不增加失败自动重试。

独立 `H3_HOST_QWEN_RELEASE_VISION=1` 在视觉H2D事件完成后释放CPU pack，保留GPU数据及布局供同次其余参考图复用，原参数身份不变。目标降低语言层阶段约2GiB临时锁页预留；CPU实际forward/复用/失败门禁通过，GPU容量及速度待验收。默认关闭，不改精度，不重试工作负载。

### E108：SSD后备实测补充

文件后备候选06f50f3完成64GiB/no-swap首次764.122秒、热跑294.549秒，匿名内存采样峰值约63.247→46.667GiB。热跑编码159.434、sampler107.655、视频VAE17.895秒，尚未达到低损耗目标；下一轮第5步再次GPU1 Xid13/43/illegal instruction停组。4组短dense Flash/no-LoRA block通过不能替代生产Kitchen/LoRA/streaming验证。新采集器证实三轮非空noise/conditioning一致，成功轮各8步与失败轮前4步有限；两份媒体完整解码通过。同输入重复抽样8帧PSNR21.530dB，音频RMSE0.005296，并非逐值一致；原因未隔离，不能称质量无损。该策略不作为速度默认，无匹配speed或长/高分辨率结果。详见[脱敏完整证据](../validation/E108-ssd-memory.json)。

### 2026-12-13 内存链路实测更新

37d8d86在每卡200W下完成10次生成。128GiB热E2E：480p5秒133.192/136.474秒、480p10秒279.081秒、1280×7365秒297.027秒。64GiB5秒为248.950/272.095秒；编码124.432/145.537秒、每次约16.66GB SSD回读，sampler/VAE仍96–99/18秒。低损耗64GB目标尚未达成，应用限额不等于物理64GB整机认证，不同尺寸/分组不算严格加速比。

773c4a1 GPU VAE驻留已验证CPU/压缩前后GPU全部pack字节一致，host allocator预留40→32GiB；cold包含全SHA与额外重解且成功，但hot1第3步GPU1 Xid13/43/illegal instruction，重复验收失败，没有有效完整热性能。最后GPU1为51°C、空闲8026MiB、allocator0/0，硬件/驱动/代码生命周期原因未隔离，开关保持关闭。固定latent重解RMSE0.00600054、relative0.00960034、max0.869579，不称无损；原720p对照latent/音频一致而解码8帧PSNR51.645dB，也需进一步控制归因。f219fd9视觉释放仅CPU通过，60GiB/事件trace未运行。异常后不自动重试、reset或重启，未改默认/精度或发布。见[脱敏数据](../validation/E108-memory-chain-20261213.json)。

### 实验性VAE分段锁页缓冲（仅CPU验证）

`H3_HOST_VAE_SEGMENTED=1`，默认0；要求 `H3_HOST_MEMORY_PROFILE=compact`、`H3_HOST_PACK_STORAGE=pinned`、`H3_HOST_VAE_PACK_STORAGE=inherit`。更改后重启。将CPU权重分为不超过1GiB的2幂锁页块，在原copy stream上复制至原连续GPU布局，保持dtype、计算与GPU驻留策略，不新增磁盘回退。按已测两pack大小，块申请总计4.515GiB，替代原8GiB取整，理论省3.485GiB；这是字节预算，尚未实测GPU allocator/E2E。CPU已覆盖实际Pack构建/绑定、跨块字段、forward一致、重复复制、所有权和失败传播；新增H2D调用的速度影响、真实64GB和无权重回读待GPU验收。关闭设0并重启。外部诊断需遍历pack.host.chunks，不再假设CPU pack是单Tensor；GPU pack仍连续。

## 内存配置与旧版兼容

原默认启动入口、性能/精度设置、参考工作流及GPU驻留/分组/槽位保持原开源版口径。故障定位使用的降功率、固定分组属于实验，不写入公开预设。VAE额外GPU驻留默认关闭，自动模式也不会启用此前未通过重复验收的GPU缓存。

按有效内存（含容器/服务限额）自动选择主机生命周期，可显式使用：

```bash
python scripts/launch_comfyui.py --comfyui /path/to/ComfyUI --config configs/performance-memory-auto.json
```

| 启动时有效内存 | 自动策略 | 说明 |
|---|---|---|
| 总量至少160GiB且可用至少128GiB | speed | 保留原权重/缓存生命周期 |
| 64GB、128GB、其他内存繁忙或预算未知环境 | compact | 有界Qwen CPU缓冲、释放私有VAE冗余副本及阶段缓存；不是容量保证 |

此预设保持锁页RAM packs、原CPU VAE来源及原GPU策略；不自动启用SSD映射、额外VAE显存常驻、视觉提前释放或VAE分段缓冲。全RAM仍需足够容量，尚未证明64GB零回读/无速度损失；已完成的64GiB实验显式使用原VAE文件后备，不能套用为此新RAM预设的验收。禁用swap也不阻止checkpoint mmap文件页回读。

手动配置请复制JSON，把H3_HOST_MEMORY_PROFILE设为speed或compact。performance-memory-register.json显式选择锁页注册；performance-memory-ssd.json须提供scratch路径才使用磁盘后备。H3_HOST_VAE_SEGMENTED=1及H3_HOST_QWEN_RELEASE_VISION=1仍是独立、默认关闭且仅CPU验收的选项，启用前阅读HOST_MEMORY.md。JSON环境项覆盖继承的环境变量，需覆盖时编辑自己的JSON，切换后重启。恢复旧版行为使用configs/performance.json，并在新进程取消实验H3_HOST_*环境变量。预设不改驱动、功率或其他服务。
