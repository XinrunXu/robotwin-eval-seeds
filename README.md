# RoboTwin 2.0 **Expert-Verified Evaluation Seeds**

本项目提供一套由社区生成、与具体方法无关的 RoboTwin 2.0 评测 manifest，
生成过程遵循官方 scripted expert 可行性筛选协议。

本次发布为每个 episode 同时固定环境 seed 和一条官方 `unseen` instruction：

```text
50 个任务 × 100 个 demo_clean episode      = 5,000
50 个任务 × 100 个 demo_randomized episode = 5,000
总计                                        = 10,000
```

## 项目状态

这**不是 RoboTwin 官方发布的 seed 集**。RoboTwin 官方公开了在线 expert 筛选流程，但没有发布固定的  
`50 tasks × 100 episodes × 2 settings` 标准 seed manifest。

## 目录结构

```text
robotwin-eval-seeds/
├── README.md
├── manifests/
│   ├── demo_clean.json
│   └── demo_randomized.json
├── diagnostics/
│   ├── demo_clean.json
│   └── demo_randomized.json
└── scripts/
    ├── generate_robotwin_expert_seeds.py
    └── validate_manifests.py
```

`manifests/` 只包含通过验证的 seeds、task config 标签、instructions 和来源信息。
`diagnostics/` 保存被 expert 淘汰的候选 seed 以及生成过程中的异常；这些条目
不是正式评测 episode。

## 生成协议

对每个任务和每种设置执行：

1. 从 seed `100000` 开始扫描。
2. 调用 `setup_demo(seed)`。
3. 通过 `play_once()` 执行官方 scripted expert。
4. 仅当 `plan_success && check_success()` 时接受该 seed。
5. 使用以下接口生成 instruction：
  `generate_episode_descriptions(..., instruction_type="unseen")`.
6. 保存通过验证的 seed 和对应 instruction。
7. 继续扫描，直到该任务恰好获得 100 个有效 seed。

Clean 与 Randomized manifest 相互独立生成，不能混用。

## 来源与版本

- RoboTwin commit:  
`13c3c47ff4312dd62484bcd51be034af55c062d1`
- 起始 seed：`100000`
- Instruction split：`unseen`
- 机器人本体：Aloha-AgileX
- 动作空间：14-DoF joint space

为避免 policy 阶段的成功判定依赖 expert precheck 遗留的实例状态，我们对三个任务增加了显式状态初始化：

- `open_laptop.arm_tag`
- `place_object_scale.arm_tag`
- `put_object_cabinet.arm_tag` and `origin_z`

这些补丁不改变原始 success predicate，只是在环境重新 reset 后，根据当前场景重新初始化同名字段。

## 候选 seed 统计

```text
demo_clean:
  通过: 5,000
  淘汰: 2,304
  异常:   186

demo_randomized:
  通过: 5,000
  淘汰: 3,741
  异常:   282
```

为便于审计，本项目保留 rejected/error 候选记录，但这些候选不得进入 policy  
成功率的分母。

## 可复现性说明

- Seed 是否可行取决于 RoboTwin commit、assets、task config、机器人本体以及上述本地 task patch。
- 在一种 setting 下通过验证的 seed，不默认在另一种 setting 下也有效。
- Manifest 固定了 instruction 选择，从而消除不同方法之间的语言采样差异。
- 评测 policy 自身的随机性应单独固定；本 manifest 只固定环境条件和语言条件。
- 候选生成错误保存在 `diagnostics/`，便于追踪某个 seed 为什么被跳过。

