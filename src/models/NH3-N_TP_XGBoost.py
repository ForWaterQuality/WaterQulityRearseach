# ===== 1. 依赖与工具 =====
from pathlib import Path
import sys, os, json, importlib.util, warnings
sys.dont_write_bytecode = True
# O：当前 release 目录；R：仓库根目录
O = Path(__file__).resolve().parents[1]
R = O.parents[1]
assert O.parent.name == 'studies'
os.environ['MPLCONFIGDIR'] = str(O / 'mpl_cache')
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from xgboost import XGBRegressor
from threadpoolctl import threadpool_limits

# 动态导入同一目录下的 02_features / 00_* 模块
def imp(n, p):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m
ft = imp('morphologyinputs', O / 'scripts/02_features.py')
h = ft.h
helper = imp('fourtargetsummary', O / 'scripts/00_summary_helpers.py')
tree = imp('ownedtrees', O / 'scripts/00_tree_math.py')
legacy = imp('morphcontrols', O / 'scripts/00_legacy_control_replay.py')
score = helper.score

# 写 CSV 表
def write(n, x):
    pd.DataFrame(x).to_csv(O / 'tables' / (n + '.csv'), index=False)

# 统一特征入口：调用 02_features.py
def feature(d, target, v, phase, f, *args):
    return ft.feature(d, target, v, phase, f)

# ===== 2. 主流程 =====
def main():
    # 2.1 读取数据与配置
    d = ft.load()
    cfg = json.loads((O / 'EXECUTION_CONTRACT.json').read_text(encoding='utf-8'))
    groups = d['groups']
    der1 = der2 = None
    h.dump(O / 'data_checks/NATIVE_COORDINATE_POLICY.json', dict(own_axes=True, resampling=False, input_Gram_maps=0, frozen_V68_input_maps=10, numerical_rank_not_target_selected=True))
    # 2.2 读取 / 校验断点，避免重复拟合
    cpfile = O / 'data_checks/fit_checkpoint.json'
    cp = json.loads(cpfile.read_text(encoding='utf-8')) if cpfile.exists() else dict(contract_sha256=h.sha(O / 'EXECUTION_CONTRACT.json'), fit_attempts=0, fits={}, failures=[], pending_key=None)
    assert cp['contract_sha256'] == h.sha(O / 'EXECUTION_CONTRACT.json') and (not cp['failures']) and (cp['pending_key'] is None)
    ck = []
    h.protect(O, ck)
    # pred[(target, phase, variant)] = 该变体的 OOF 预测向量
    pred = {}
    # 历史对照预测；后面和本变体一起评分
    guards = []
    geometry = []
    # 2.3 逐个目标载入历史对照
    for target in d['targets']:
        pp, gg = legacy.control_data(d, target)
        pred.update({(target, p, v): x for (p, v), x in pp.items()})
        guards += gg
        if target == 'TN':
            for version, variant in [('v46', 'DERIVATIVE1'), ('v47', 'TN_LOG_GRADIENT')]:
                old = pd.read_csv(R / ('releases/' + version + '-2026-10-08/tables/ALL_OOF_VALUES.csv'), float_precision='round_trip')
                old = old[old.variant.eq(variant)]
                if 'target' in old:
                    old = old[old.target.eq('TN')]
                for phase in cfg['phases']:
                    pred[target, phase, variant] = old[old.phase.eq(phase)].set_index('group').loc[groups].OOF_value.to_numpy()
        previous = pd.read_csv(R / 'releases/v49-2026-10-08/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        previous = previous[previous.target.eq(target)]
        for cv in ['SC_LOG_ROLES', 'SC_LOG_GRADIENT']:
            for phase in cfg['phases']:
                pred[target, phase, cv] = previous[previous.phase.eq(phase) & previous.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        prior = pd.read_csv(R / 'releases/v50-2026-10-08/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        prior = prior[prior.target.eq(target)]
        for cv in ['CHANNEL_CONTRAST', 'CONTRAST_STATE']:
            for phase in cfg['phases']:
                pred[target, phase, 'V50_' + cv] = prior[prior.phase.eq(phase) & prior.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        latest = pd.read_csv(R / 'releases/v52-2026-10-08/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        latest = latest[latest.target.eq(target)]
        for cv in ['LOG_MAIN15', 'LOG_STATE27']:
            for phase in cfg['phases']:
                pred[target, phase, 'V52_' + cv] = latest[latest.phase.eq(phase) & latest.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        prior53 = pd.read_csv(R / 'releases/v53-2026-10-09/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        prior53 = prior53[prior53.target.eq(target)]
        for cv in ['GLOBAL_RAW_COARSE', 'GLOBAL_LOG_COARSE']:
            for phase in cfg['phases']:
                pred[target, phase, 'V53_' + cv] = prior53[prior53.phase.eq(phase) & prior53.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        previous55 = pd.read_csv(R / 'releases/v55-2026-10-09/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        previous55 = previous55[previous55.target.eq(target)]
        for cv in ['ZERO_ONLY', 'DYNAMIC_MAIN', 'DYNAMIC_STATE']:
            for phase in cfg['phases']:
                pred[target, phase, 'V55_' + cv] = previous55[previous55.phase.eq(phase) & previous55.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        if target in ['TP', 'TN']:
            previous56 = pd.read_csv(R / 'releases/v56-2026-10-09/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
            previous56 = previous56[previous56.target.eq(target)]
            for cv in ['BASE_FULL_BG8', 'BASE_SAFE_BG8', 'STRONG_FULL_BG8', 'STRONG_SAFE_BG8'] if target == 'TN' else ['BASE_FULL_BG8', 'BASE_SAFE_BG8']:
                for phase in cfg['phases']:
                    pred[target, phase, 'V56_' + cv] = previous56[previous56.phase.eq(phase) & previous56.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        for version in ['v58-2026-10-09', 'v59-2026-10-09']:
            recent = pd.read_csv(R / 'releases' / version / 'tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
            recent = recent[recent.target.eq(target)]
            keep = [cv for cv in recent.variant.unique() if cv in ['BASIC_ONLY', 'MATRIX_MAIN', 'MATRIX_STATE', 'BASE_BASIC4', 'STRONG_BASIC4']]
            for cv in keep:
                for phase in cfg['phases']:
                    pred[target, phase, version[:3].upper() + '_' + cv] = recent[recent.phase.eq(phase) & recent.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        previous61 = pd.read_csv(R / 'releases/v61-2026-10-09/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        previous61 = previous61[previous61.target.eq(target)]
        for cv in ['CROSS_MAIN6', 'CROSS_STATE15']:
            for phase in cfg['phases']:
                pred[target, phase, 'V61_' + cv] = previous61[previous61.phase.eq(phase) & previous61.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        previous62 = pd.read_csv(R / 'releases/v62-2026-10-09/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        previous62 = previous62[previous62.target.eq(target)]
        for cv in ['MULTISCALE_S0', 'MULTISCALE_S0_LATE']:
            for phase in cfg['phases']:
                pred[target, phase, 'V62_' + cv] = previous62[previous62.phase.eq(phase) & previous62.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        previous63 = pd.read_csv(R / 'releases/v63-2026-10-09/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        previous63 = previous63[previous63.target.eq(target)]
        for cv in ['PREDICTABLE_LATE', 'RESIDUAL_LATE']:
            for phase in cfg['phases']:
                pred[target, phase, 'V63_' + cv] = previous63[previous63.phase.eq(phase) & previous63.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        previous64 = pd.read_csv(R / 'releases/v64-2026-10-10/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        previous64 = previous64[previous64.target.eq(target)]
        for cv in ['TIME_BEND', 'TIME_BEND_ASYMMETRY']:
            for phase in cfg['phases']:
                pred[target, phase, 'V64_' + cv] = previous64[previous64.phase.eq(phase) & previous64.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        previous65 = pd.read_csv(R / 'releases/v65-2026-10-10/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        previous65 = previous65[previous65.target.eq(target)]
        for cv in ['FULL_LOCAL_TIME', 'FULL_LOCAL_TIME_STATE']:
            for phase in cfg['phases']:
                pred[target, phase, 'V65_' + cv] = previous65[previous65.phase.eq(phase) & previous65.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        prev66 = pd.read_csv(R / 'releases/v66-2026-10-10/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        prev66 = prev66[prev66.target.eq(target)]
        for cv in ['DUAL_NATIVE_SAFE', 'DUAL_NATIVE_FULL']:
            for phase in cfg['phases']:
                pred[target, phase, 'V66_' + cv] = prev66[prev66.phase.eq(phase) & prev66.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        prev67 = pd.read_csv(R / 'releases/v67-2026-10-10/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        prev67 = prev67[prev67.target.eq(target)]
        for cv in ['SPAN_NATIVE_SAFE', 'SPAN_NATIVE_FULL']:
            for phase in cfg['phases']:
                pred[target, phase, 'V67_' + cv] = prev67[prev67.phase.eq(phase) & prev67.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
        prev68 = pd.read_csv(R / 'releases/v68-2026-10-10/tables/ALL_OOF_VALUES.csv', float_precision='round_trip')
        prev68 = prev68[prev68.target.eq(target)]
        for cv in ['BG_SHAPE_SAFE', 'BG_SHAPE_FULL']:
            for phase in cfg['phases']:
                pred[target, phase, 'V68_' + cv] = prev68[prev68.phase.eq(phase) & prev68.variant.eq(cv)].set_index('group').loc[groups].OOF_value.to_numpy()
    write('FROZEN_ALL_TARGET_CONTROLS', guards)
    # ===== 3. 逐目标 / 阶段 / 变体 / 折训练 =====
    # 3.1 取该目标标签
    for target in d['targets']:
        # 当前目标的浓度标签（真实值）
        y = d['meta'][target].to_numpy(float)
        for phase in cfg['phases']:
            folds = d['folds'][phase]
            for v in cfg['variants_by_target'][target]:
                # 当前 variant 的 OOF 预测占位：369 个样本
                p = np.zeros(369)
                for f in range(5):
                    # 本折 TRAIN / VAL 掩码；VAL 严格排除在 TRAIN 外
                    tr = folds != f
                    va = ~tr
                    # 构造本折特征矩阵 X；列数由 target/variant 决定（831/846/304/300）。
                    X, meta, _ = feature(d, target, v, phase, f, der1, der2)
                    # 唯一键：目标:阶段:变体:折
                    key = target + ':' + phase + ':' + v + ':' + str(f)
                    # 3.2 未拟合才训练；已有记录则直接复用
                    if key not in cp['fits']:
                        assert cp['fit_attempts'] == len(cp['fits']) and cp['fit_attempts'] < 80
                        cp['fit_attempts'] += 1
                        cp['pending_key'] = key
                        h.dump(cpfile, cp)
                        try:
                            if v == 'DIRECT15':
                                with threadpool_limits(limits=1):
                                    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0, fit_intercept=True, solver='svd'))
                                    model.fit(X[tr], y[tr])
                                    pv = model.predict(X[va]).reshape(-1)
                                sc = model.steps[0][1]
                                pl = model.steps[1][1]
                                b = pl.coef_.reshape(-1) / sc.scale_
                                a = float(pl.intercept_ - sc.mean_ / sc.scale_ @ pl.coef_.reshape(-1))
                                au = dict(kind='Ridge', raw_intercept=a, raw_coefficients=b.tolist(), scaler_mean=sc.mean_.tolist(), scaler_scale=sc.scale_.tolist())
                            # COD：PLS；X 已按 TRAIN 标准化，所以 scale=False。
                            elif target == 'COD':
                                with threadpool_limits(limits=1):
                                    # COD：10 个潜变量的 PLS。
                                    model = PLSRegression(**cfg['model_params'])
                                    model.fit(X[tr], y[tr])
                                    pv = model.predict(X[va]).reshape(-1)
                                b = model.coef_.reshape(-1)
                                a = float(model.intercept_.reshape(-1)[0] - model._x_mean @ b)
                                au = dict(kind='PLS', raw_intercept=a, raw_coefficients=b.tolist(), input_pretransformed=True)
                            else:
                                # TN / NH3-N / TP：XGBoost；500 棵树、深度 3、学习率 0.03。
                                model = XGBRegressor(**cfg['original_XGB_params'])
                                model.fit(X[tr], y[tr])
                                pv = model.predict(X[va]).astype(float)
                                # 把树结构导出为 JSON，后面用独立实现复算
                                booster = model.get_booster()
                                co = json.loads(booster.save_config())
                                bs = json.loads(co['learner']['learner_model_param']['base_score'])
                                au = dict(kind='XGB', base_score=float(bs[0] if isinstance(bs, list) else bs), trees=[tree.flatten_tree(json.loads(t)) for t in booster.get_dump(dump_format='json')], n_features=X.shape[1], original_parameters=cfg['original_XGB_params'], precision='numeric float32audit only')
                            # 3.3 保存数值审计（系数 / 树 / 结构）
                            au.update(target=target, phase=phase, fold=f, variant=v, feature_metadata=meta)
                            path = O / 'numeric_audits' / (key.replace(':', '_') + '.json')
                            h.dump(path, au)
                            p2 = tree.numeric_predict(X[va], au) if au['kind'] == 'XGB' else au['raw_intercept'] + X[va] @ np.array(au['raw_coefficients'])
                            # 独立复算预测，误差必须很小，否则说明保存/重建出错
                            err = float(abs(p2 - pv).max())
                            assert err < (0.0005 if au['kind'] == 'XGB' else 1e-07)
                            cp['fits'][key] = dict(target=target, phase=phase, fold=f, variant=v, n_features=X.shape[1], train_groups=groups[tr].tolist(), validation_groups=groups[va].tolist(), OOF_values=pv.tolist(), numeric_file=str(path.relative_to(O)), numeric_sha256=h.sha(path), error=err)
                            cp['pending_key'] = None
                            h.dump(cpfile, cp)
                        except Exception as e:
                            cp['failures'].append(dict(key=key, error=str(e)))
                            h.dump(cpfile, cp)
                            raise
                    row = cp['fits'][key]
                    assert row['train_groups'] == groups[tr].tolist() and row['validation_groups'] == groups[va].tolist() and (h.sha(O / row['numeric_file']) == row['numeric_sha256'])
                    # 把本折 VAL 预测填回 OOF 向量
                    p[va] = row['OOF_values']
                pred[target, phase, v] = p
                print('morph ' + target + ' ' + phase + ' ' + v + ' ' + str(cp['fit_attempts']) + '/80', flush=True)
    # ===== 4. 汇总 OOF 指标、浓度分段、敏感性 =====
    # 所有折都完成后，才进入汇总评分
    assert cp['fit_attempts'] == len(cp['fits']) == 80
    rows = []
    metrics = []
    bins = []
    sens = []
    ys = {t: d['meta'][t].to_numpy(float) for t in d['targets']}
    for (target, phase, v), p in pred.items():
        y = ys[target]
        cb = np.searchsorted(np.quantile(y, np.linspace(0, 1, 7))[1:-1], y, side='right')
        lo = (y >= 16.257) & (y <= 28.051) if target == 'COD' else cb == 0
        metrics.append(dict(target=target, phase=phase, variant=v, **score(y, p), independent_validation=False))
        for i, g in enumerate(groups):
            rows.append(dict(target=target, phase=phase, variant=v, group=g, actual_C=y[i], OOF_value=p[i], residual=p[i] - y[i]))
        for k in range(6):
            mm = cb == k
            bins.append(dict(target=target, phase=phase, variant=v, bin=k + 1, C_min=y[mm].min(), C_max=y[mm].max(), **score(y[mm], p[mm])))
        for label, mm in dict(all369=np.ones(369, bool), fixed_low=lo, high_bin=cb == 5, no65535=~d['sat'], without_max=y != y.max(), without_upper5pct=y <= np.quantile(y, 0.95)).items():
            sens.append(dict(target=target, phase=phase, variant=v, scope=label, **score(y[mm], p[mm]), refitting=False))
    for n, x in [('ALL_MODEL_METRICS', metrics), ('ALL_OOF_VALUES', rows), ('ALL_CONCENTRATION_ERRORS', bins), ('ALL_SCORE_ONLY_SENSITIVITIES', sens)]:
        write(n, x)
    # ===== 5. 日期块 bootstrap 与门 =====
    # 按记录日期做 block bootstrap；这是不确定性诊断，不是独立验证
    dates = d['meta'].date.to_numpy()
    blocks = [np.flatnonzero(dates == v) for v in np.unique(dates)]
    rng = np.random.default_rng(2026101069)
    boots = [np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]) for _ in range(300)]
    pg = []
    dec = []
    for target in d['targets']:
        y = ys[target]
        cb = np.searchsorted(np.quantile(y, np.linspace(0, 1, 7))[1:-1], y, side='right')
        lo = (y >= 16.257) & (y <= 28.051) if target == 'COD' else cb == 0
        refs = ['BASE', 'BASE_I1', 'BASE_I1234'] if target == 'COD' else ['BASE', 'PLUS_S0E', 'DERIVATIVE1', 'TN_LOG_GRADIENT'] if target == 'TN' else ['BASE', 'PLUS_S0E']
        refs += ['SC_LOG_ROLES', 'SC_LOG_GRADIENT', 'V50_CHANNEL_CONTRAST', 'V50_CONTRAST_STATE', 'V52_LOG_MAIN15', 'V52_LOG_STATE27', 'V53_GLOBAL_RAW_COARSE', 'V53_GLOBAL_LOG_COARSE']
        refs += ['V55_ZERO_ONLY', 'V55_DYNAMIC_MAIN', 'V55_DYNAMIC_STATE']
        if target in ['TP', 'TN']:
            refs += ['V56_' + cv for cv in (['BASE_FULL_BG8', 'BASE_SAFE_BG8', 'STRONG_FULL_BG8', 'STRONG_SAFE_BG8'] if target == 'TN' else ['BASE_FULL_BG8', 'BASE_SAFE_BG8'])]
        refs += ['V68_BG_SHAPE_SAFE', 'V68_BG_SHAPE_FULL', 'V67_SPAN_NATIVE_SAFE', 'V67_SPAN_NATIVE_FULL', 'V66_DUAL_NATIVE_SAFE', 'V66_DUAL_NATIVE_FULL', 'V65_FULL_LOCAL_TIME', 'V65_FULL_LOCAL_TIME_STATE', 'V64_TIME_BEND', 'V64_TIME_BEND_ASYMMETRY', 'V63_PREDICTABLE_LATE', 'V63_RESIDUAL_LATE', 'V62_MULTISCALE_S0', 'V62_MULTISCALE_S0_LATE', 'V58_MATRIX_MAIN', 'V58_MATRIX_STATE', 'V61_CROSS_MAIN6', 'V61_CROSS_STATE15']
        if target in ['TP', 'TN']:
            refs += ['V58_BASIC_ONLY', 'V59_BASE_BASIC4'] + (['V59_STRONG_BASIC4'] if target == 'TN' else [])
        for v in cfg['variants_by_target'][target]:
            decisions = []
            for phase in cfg['phases']:
                e = pred[target, phase, v] - y
                ebase = pred[target, phase, 'BASE'] - y
                maxmae = cfg['gate']['low_MAE_max'][phase] if target == 'COD' else abs(ebase[lo]).mean()
                maxbias = cfg['gate']['abs_low_bias_max'][phase] if target == 'COD' else abs(ebase[lo].mean())
                lg = abs(e[lo]).mean() <= maxmae + 1e-08 and abs(e[lo].mean()) <= maxbias + 1e-08
                for ref in refs:
                    eb = pred[target, phase, ref] - y
                    gain = eb ** 2 - e ** 2
                    dr = gain.sum() / np.sum((y - y.mean()) ** 2)
                    rel = 1 - np.sqrt(np.mean(e ** 2) / np.mean(eb ** 2))
                    wins = sum((gain[d['folds'][phase] == f].sum() > 0 for f in range(5)))
                    ci = np.quantile([gain[ii].sum() / np.sum((y[ii] - y[ii].mean()) ** 2) for ii in boots], [0.025, 0.975])
                    tail = [abs(e[cb == k]).mean() / abs(eb[cb == k]).mean() - 1 for k in [0, 5]]
                    ok = dr >= 0.03 and rel >= 0.05 and (abs(e).mean() <= abs(eb).mean()) and (wins >= 4) and (ci[0] > 0) and (max(tail) <= 0.05)
                    if ref != 'CP_DIRECT':
                        decisions.append(bool(ok and lg))
                    pg.append(dict(target=target, phase=phase, candidate=v, reference=ref, delta_R2=dr, RMSE_relative=rel, fold_SSE_wins=int(wins), CI_low=ci[0], CI_high=ci[1], low_MAE=abs(e[lo]).mean(), low_bias=e[lo].mean(), low_MAE_limit=maxmae, abs_bias_limit=maxbias, low_guard=bool(lg), all_gate=bool(ok and lg)))
            dec.append(dict(target=target, variant=v, decisive=all(decisions), scientific_accepted=False))
    write('ALL_PAIRED_GATES', pg)
    write('ALL_DECISIONS', dec)
    helper.plot([r for r in metrics if r['variant'] in ['BASE', 'PLUS_S0E', 'V53_GLOBAL_LOG_COARSE', 'V59_BASE_BASIC4', 'V59_STRONG_BASIC4', 'V68_BG_SHAPE_SAFE', 'BACKGROUND_ONLY', 'SHAPE_ONLY']], [r for r in bins if r['variant'] in ['BASE', 'V53_GLOBAL_LOG_COARSE', 'V59_BASE_BASIC4', 'V59_STRONG_BASIC4', 'V68_BG_SHAPE_SAFE', 'BACKGROUND_ONLY', 'SHAPE_ONLY']])
    h.dump(O / 'data_checks/analysis_log.json', dict(completed_regression_fits=80, coordinate_tree_fits=60, PLS_target_fits=20, input_eigenspace_maps=0, frozen_input_maps=10, frozen_COD_rotations=0, input_background_maps=0, input_PCA_decompositions=0, verification_regression_refits=0, figure_count=2, new_PDFs=0, decisive=[r for r in dec if r['decisive']], input_stencil_label_fits=0, active_goal_not_exhausted=True))
    print('Morphology complete decisive', [r for r in dec if r['decisive']], flush=True)
if __name__ == '__main__':
    main()
