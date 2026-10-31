# 模型怎么训

```text
原始光谱 → 02_features.py → X
X + y → 03_models.py → ŷ
```

- `X`：831/846/304/300 列特征；
- `y`：真实浓度标签；
- `ŷ`：模型预测；
- 训练时 y 参与 fit；预测时只输出 ŷ。

## 算法

- COD：`PLSRegression(n_components=10, scale=False)`；
- TN/NH3-N/TP：`XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.03, ...)`。

## 评价

- P1/P2 两套五折；
- 同池 369 组开发 OOF；
- 不是独立验证。

## 代码

- `src/models/COD_PLS.py`
- `src/models/TN_XGBoost.py`
- `src/models/NH3-N_TP_XGBoost.py`
