# 协作规则

## 分支

- `main` 是稳定基线，**不要直接 push**；
- 每次改动从 `main` 开一个分支：

```bash
git switch main
git pull
git switch -c feat/名字-主题
```

- 分支名示例：`feat/litsea-readme-fix`、`feat/zhang-feature-test`；
- 一个分支只做一件事。

## 提交

```bash
git add .
git commit -m "feat: 一句话说明改了什么"
git push -u origin feat/名字-主题
```

然后在 GitHub 开 Pull Request，base 选 `main`。

## PR 要求

- 写清楚：改了什么、为什么改、怎么验证；
- 不提交原始数据、模型大文件、密钥；
- 不把无关文件混进同一个 PR；
- 改模型/特征前，先开 Issue 写一页提案。

## 数据

- 本仓库不含原始数据；
- 需要数据请单独申请，不要上传到 Git。

## 代码风格

- 保持现有中文注释和分块；
- 不改无关逻辑；
- 提交前至少运行 `python -m py_compile`。
