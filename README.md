# 水质光谱强模型：新人入门包

这是当前四个强参照模型的**精简快照**，用于阅读和上手，不包含原始数据与研究历史。

## 四个目标

| 目标 | 算法 | 输入列数 | R²（P1/P2） |
|---|---|---|---:|
| COD | PLS | 831 | .834 / .834 |
| TN | XGBoost | 846/847 | .792 / .786 |
| NH3-N | XGBoost | 304 | .685 / .680 |
| TP | XGBoost | 300 | .693 / .716 |

## 先读什么

1. `docs/01_data.md`：数据长什么样；
2. `docs/02_features.md`：831/846/304/300 列怎么来；
3. `docs/03_models.md`：X、y、ŷ 的关系；
4. `docs/04_results.md`：成绩与边界；
5. `docs/05_glossary.md`：术语；
6. `docs/06_open_questions.md`：可以挑战的方向。

## 代码在哪

- `src/models/`：三个模型脚本（已加中文注释、分块）；
- `src/features/`：三个版本的特征入口；
- `configs/`：PLS/XGBoost 参数；
- `examples/input_schema.md`：输入格式。

## 一句话

**`02_features.py` 把光谱做成 X；`03_models.py` 用 X 和真实 y 训练，输出预测 ŷ。COD 用 PLS，TN/NH3-N/TP 用 XGBoost。**

## 边界

同池 369 组、P1/P2 两套五折开发 OOF；不是独立验证，不是化学因果。原始数据不在此仓库。
