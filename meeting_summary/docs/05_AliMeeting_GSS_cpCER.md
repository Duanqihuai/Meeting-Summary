# AliMeeting：重叠检测、GSS、SenseVoice 与 cpCER

本实现处理 AliMeeting 的 8 通道远场音频：

```text
多通道 WAV
  → 自动说话人日志
  → pyannote 7 类 powerset 独立重叠检测
  → WPE + cACGMM + Souden MVDR GSS
  → 每个匿名说话人一条增强音轨
  → SenseVoiceSmall 逐人识别
  → 全局 speaker permutation cpCER
```

## 为什么不能只看普通 CER

普通 CER 把整场会议拼成一段文本，既可能让不同说话人的内容互相顶替，
也不会惩罚“文本识别对了但说话人张冠李戴”。AliMeeting 评测使用
cpCER：

```text
cpCER =
  min_speaker_permutation Σ edit_distance(reference_i, hypothesis_perm(i))
  ------------------------------------------------------------------------
                      全部参考中文字符数
```

实现会为所有参考/匿名识别说话人建立完整的编辑距离代价矩阵，再做全局
最小代价匹配。缺失的分离或 ASR 输出以空字符串参与匹配，因此删除错误
一定进入分子，不会被静默丢弃。

## GSS 的官方实现边界

GSS 数值核心来自 MIT 许可的
[desh2608/gss](https://github.com/desh2608/gss)，固定版本
`10fad18cae85e2e4342c77421abc70c9c5da23ed`。项目只接入了：

- STFT/ISTFT；
- WPE；
- cACGMM 引导掩码；
- Souden MVDR 与 blind analytic normalization。

项目自己的数据层直接把 NumPy 多通道数组和说话人活动矩阵交给这些模块，
不依赖 Lhotse。没有把已有的 ULUNAS 目标说话人提取器改名为 GSS。

重叠检测不是从“最终日志轮次相交”单一来源得到。sherpa-onnx 的最终日志
会为每帧只保留少数说话人，短重叠可能在聚类后被抹掉；因此实现另外读取
pyannote segmentation-3.0 的 7 类原始 powerset 输出，在聚类前标记
多说话人帧。检测结果再用相邻日志轮次补上两个匿名说话人活动，交给 GSS。

## 安装

AliMeeting 路径和本项目均要求 16 kHz。ASR、声纹、VAD、SenseVoice 建议
继续使用已经配置好的 `voiceqa` 环境。

```powershell
D:\Miniconda3\envs\voiceqa\python.exe -m pip install -r requirements-gss.txt
```

Windows 上 `cupy-cuda12x[ctk]` 会提供 NVRTC 编译所需的 CUDA 头文件。
CUDA 12 wheel 可由更新的向后兼容 NVIDIA 驱动使用。若 CUDA、CuPy 或
驱动不可用，流程会明确报错，不会悄悄把混合音频当成 GSS 输出。

项目内部会在含中文的临时路径上建立仅当前进程可见的 ASCII 盘符映射，
解决 Windows NVRTC 不能打开中文临时文件名的问题。

## 自动模式

```powershell
D:\Miniconda3\envs\voiceqa\python.exe -m scripts.run_alimeeting_gss `
  --audio ..\..\data\raw\alimeeting_eval\Eval_Ali\Eval_Ali_far\audio_dir\R8001_M8004_MS801.wav `
  --textgrid ..\..\data\raw\alimeeting_eval\Eval_Ali\Eval_Ali_far\textgrid_dir\R8001_M8004.TextGrid `
  --out ..\..\outputs\alimeeting_gss_auto `
  --start 60 --end 120 `
  --diarization auto --num-speakers 4 `
  --gss-context 1.5 --gss-iterations 20 --device cuda
```

`--num-speakers` 可省略，让 sherpa-onnx 自动估计簇数；对已知参会人数的
会议室实验，显式给出人数通常更稳定。TextGrid 在自动模式中只用于评测，
不会进入日志、重叠检测或 GSS 的输入。

## Web 页面可选开关

在 MeetMind 的“01 级联处理”页面中，点击：

```text
启用 GSS 全自动增强（AliMeeting 多通道）
```

即可在原有方法和 GSS 方法之间切换。开关默认关闭，因此普通单声道录音
仍走原路线。打开后会：

- 显示参会人数输入框，`-1` 表示自动估计；
- 强制打开说话人日志并锁定为 CUDA；
- 执行 powerset 重叠检测、GSS、逐人 SenseVoice；
- 将分人时间段转换回项目统一片段格式，再调用原有 DeepSeek 摘要；
- 保存自动检测重叠区间、GSS 窗口失败数、分人音轨、转写和完整 ZIP。

Web 全自动模式**不提供也不读取 TextGrid**。它只使用音频和可选的参会
人数。网页运行没有参考答案，因此不计算 cpCER 或参考重叠 F1；这些指标
只属于单独的命令行受控评测。页面摘要会明确写明“TextGrid：未使用”。
如果文本摘要 API 失败，页面仍保留 GSS 转写和指标，并明确标记
“GSS 语音分析完成，但文本摘要失败”，不会伪造会议摘要。

## 受控消融模式

`reference` 使用 TextGrid 轮次作为理想的说话活动，只隔离评估
“GSS + SenseVoice + cpCER”，不是可直接部署的自动系统：

```powershell
D:\Miniconda3\envs\voiceqa\python.exe -m scripts.run_alimeeting_gss `
  --audio ..\..\data\raw\alimeeting_eval\Eval_Ali\Eval_Ali_far\audio_dir\R8001_M8004_MS801.wav `
  --textgrid ..\..\data\raw\alimeeting_eval\Eval_Ali\Eval_Ali_far\textgrid_dir\R8001_M8004.TextGrid `
  --out ..\..\outputs\alimeeting_gss_reference `
  --start 60 --end 120 --diarization reference `
  --gss-context 1.5 --gss-iterations 20 --device cuda
```

## 输出

```text
diarization.json          # 自动日志的最终轮次
separation_turns.json     # 补入重叠活动后真正交给 GSS 的轮次
overlap_regions.json      # 检测到的重叠区间与两人活动
gss_windows.json          # 有上下文且限制长度的 GSS 作业
gss_windows_run.json      # 每个窗口成功/失败、耗时和输出能量
speaker_streams/*.wav     # 每个匿名说话人的完整时间对齐音轨
asr/*.json                # SenseVoice 词级时间戳
reference.json            # TextGrid 分说话人拼接参考
hypothesis.json           # SenseVoice 分说话人拼接识别
metrics.json              # cpCER、区间 CER、重叠 F1、DER/JER、RTF
summary.md                # 便于人工阅读的实验摘要
```

GSS 只替换检测到的重叠区间；非重叠区间使用该说话人能量最高的麦克风
通道。重叠窗口分离失败时保持零输出，错误会计入 cpCER 并记录在
`gss_run.json`，不会回退成混合音频。

## 本机真实运行结果

RTX 5060 Laptop 8 GB，AliMeeting `R8001_M8004`，60–120 秒，四个参考
说话人，20 次 cACGMM 迭代：

| 模式 | cpCER | 重叠 CER | 非重叠 CER | 重叠 F1 | GSS 窗口 | GSS 耗时 | 总 RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TextGrid 受控 | 9.09% | 33.33% | 15.35% | 100% | 4/4 成功 | 6.08 s | 0.492 |
| 全自动 | 53.29% | 77.03% | 61.32% | 77.07% | 4/4 成功 | 6.20 s | 0.576 |

受控模式中 29 个编辑错误比 319 个参考字符。全自动模式的主要退化不是
GSS 失败，而是 sherpa 声纹聚类把多个时段错误合并到 `SPEAKER_01`；
帧级近似 DER 达到 50.05%，并进一步污染逐人 ASR。因此后续提升优先级
应是中文会议日志/声纹聚类，而不是继续给 GSS 增加迭代次数。

## 评测口径与限制

- 主指标始终是 cpCER；报告中的普通区间 CER 只用于定位重叠/非重叠错误。
- 重叠/非重叠区间 CER 使用同一个全局 speaker 映射，并按字符时间中点筛选。
- `frame_der` 是多标签帧活动近似值，用于本项目的错误分析，不冒充标准
  `md-eval` 分段 DER；论文正式比较应同时使用标准 DER 工具。
- 短于约 0.2 秒的重叠可能低于 powerset 感受野或标签门槛；过短重叠仍可能漏检。
- 目前每次 GSS 作业最多处理一个有界窗口；30 分钟完整会议会分成多个窗口并
  逐窗口落盘，不会把整场 STFT 一次性放入 8 GB 显存。
- 本机结果只有一个 60 秒片段，不能外推成整个 AliMeeting Eval 的最终 SOTA。
