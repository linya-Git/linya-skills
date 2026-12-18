# linya-skills

可复用的 skill 合集，不绑定具体运行时。每个 skill 是一个自包含目录，入口是 `SKILL.md`——任何能读文件的 agent（Claude Code、Codex、Cursor、自建 agent）都能直接用。

## 怎么用

1. **直接指给 agent**：把 `skills/<名字>/` 的路径给它，让它先读 `SKILL.md`，需要细节时再打开 `references/`。
2. **放进运行时的 skills 目录**：Claude Code 是 `~/.claude/skills/`，其他工具按各自约定；用软链最省事，仓库更新即生效。
3. **只用主文件**：`SKILL.md` 本身是完整的；`references/` 是展开阅读的材料，不读也能按它工作。

软链示例（路径换成你的克隆位置）：

```bash
ln -s "$PWD/linya-skills/skills/llm-serving-optimization" ~/.claude/skills/llm-serving-optimization
```

## 布局

```
skills/<skill 名>/
├── SKILL.md          # 入口：适用条件、方法、决策规则、检查清单
├── references/       # 展开阅读；cases/<项目>/ 放具体项目的数字与复盘
├── templates/        # 可直接填写的模板
└── assets/           # 可运行脚本
```

## 约定

- `SKILL.md` frontmatter 只写 `name` 和 `description`，不写任何工具专属字段或命令。
- 内部引用一律用相对路径（`references/…`、`assets/…`），移动目录不会断链。
- 主文档只写通用规则；具体项目的数字、规则、判罚、复盘隔离在 `references/cases/<项目>/`，主文档只引用它的教训。新增案例建同结构目录，至少一份 `summary.md`（结果、根因、回写规则）。
- 脚本只用命令行参数，不硬编码硬件、模型或路径；缺关键参数时直接报错，不给占位默认值。

## 新增一个 skill

1. 建 `skills/<名字>/`。
2. 写 `SKILL.md`：开头 frontmatter（`name`、`description`），正文写适用条件、方法、决策规则、检查清单。
3. 方法和案例放 `references/`，模板放 `templates/`，脚本放 `assets/`。
4. 在主文档里用相对链接指向它们，不要复制内容。

## 内容

| Skill | 用途 |
|---|---|
| [`llm-serving-optimization`](skills/llm-serving-optimization/SKILL.md) | 大模型推理吞吐/延迟优化、多芯片 serving 评测、判断路线是否到顶、复盘优化过程；六步闭环 + 七个思考模型 + 杠杆阶梯 + 五遍审查，附预算计算器与竞赛案例 |
| [`project-dev-workflow`](skills/project-dev-workflow/SKILL.md) | 跨项目开发流程：先读现状、需求对齐、最小切片、测试优先、证据分级、文档同步、规范提交；单文件，不绑定项目 |

`llm-serving-optimization` 自带一份真实竞赛案例（`references/cases/flagos-s2/`），其中包含公开榜单上的队伍名与判罚记录，仅供方法复盘参考。

## 参考

- [alchaincyf/huashu-skills](https://github.com/alchaincyf/huashu-skills) — 花叔的开源 Agent Skills 总目录（52 个 skill），本仓库的布局约定参考了它的分层与自描述思路；skill 内容均为原创。
