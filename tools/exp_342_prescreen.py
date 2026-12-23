#!/usr/bin/env python3
"""第342轮预筛: 面板外数据(融资融券汇总滞后1日 + 股指期货基差信号日)仓位条件。
近似口径同330: 日收益≈pos_frac*ret/100+(1-pos_frac)*0.015/242, 乘数封顶100%。
"""
import glob, gzip
import numpy as np, pandas as pd

t = pd.read_csv('output/exp_330_trades.csv')
t['signal_date'] = t['signal_date'].astype(str)

def load_series(pat):
    rows = []
    for f in sorted(glob.glob(pat)):
        d = pd.read_csv(f, compression='gzip')
        rows.append(d)
    return pd.concat(rows, ignore_index=True)

mg = load_series('data/margin/*.csv.gz')
mg['d'] = mg['trade_date'].astype(str).str.replace('-', '')
mg = mg.sort_values('d').drop_duplicates('d')
mg['rzye_chg1'] = mg['rzye'].pct_change() * 100
mg['rzye_chg5'] = mg['rzye'].pct_change(5) * 100
mg['rzbuy_ratio'] = mg['rzbuy'] / mg['rzye'] * 100
mg['rqye_chg5'] = mg['rqye'].pct_change(5) * 100
mg['mvr_chg5'] = mg['mvr'].pct_change(5) * 100
# 两融T日数据T+1公布 -> 信号日晚可用的是T-1及以前: 整体滞后一行对齐信号日
mg_lag = mg.copy()
feat_mg = ['rzye_chg1', 'rzye_chg5', 'rzbuy_ratio', 'rqye_chg5', 'mvr_chg5']
mg_lag[feat_mg] = mg_lag[feat_mg].shift(1)

fu = load_series('data/futures/*.csv.gz')
fu['d'] = fu['trade_date'].astype(str).str.replace('-', '')
fu = fu.sort_values('d').drop_duplicates('d')
fu['basis_chg1'] = fu['basis_pct'].diff()
fu['basis_chg5'] = fu['basis_pct'].diff(5)
fu['basis_rank250'] = fu['basis_pct'].rolling(250).rank(pct=True)
feat_fu = ['basis_pct', 'basis_chg1', 'basis_chg5', 'basis_rank250']

t = t.merge(mg_lag[['d'] + feat_mg], left_on='signal_date', right_on='d', how='left').drop(columns='d')
t = t.merge(fu[['d'] + feat_fu], left_on='signal_date', right_on='d', how='left').drop(columns='d')
feats = feat_mg + feat_fu
print('覆盖:', {f: int(t[f].notna().sum()) for f in feats}, '总', len(t))

ret = t['ret_pct'].values / 100.0
pos = t['pos_frac'].values
cash = 0.015 / 242
base_daily = pos * ret + (1 - pos) * cash

def approx(mask, mult):
    p = np.minimum(pos * np.where(mask, mult, 1.0), 1.0)
    d = p * ret + (1 - p) * cash
    nav = np.cumprod(1 + d); peak = np.maximum.accumulate(nav)
    dd = (nav / peak - 1).min() * 100
    ann = (nav[-1] ** (252 / len(d)) - 1) * 100
    return ann, dd, ann / abs(dd)

ba, bd, bc = approx(np.zeros(len(t), bool), 1.0)
print(f'近似基线 年化{ba:.2f} 回撤{bd:.2f} 卡玛{bc:.3f}')
A = t['signal_date'].values <= '20191231'

results = []
for f in feats:
    x = t[f].values
    ok = ~np.isnan(x)
    for q in [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]:
        thr = np.nanquantile(x, q)
        for direction in ['le', 'ge']:
            m = ok & (x <= thr if direction == 'le' else x >= thr)
            if m.sum() < 80:
                continue
            for mult in [1.5, 0.5]:
                for comp in ['single', 'vsvwap']:
                    mm = m & (t['vs_vwap'].values >= 0) if comp == 'vsvwap' else m
                    if mm.sum() < 80:
                        continue
                    ann, dd, cal = approx(mm, mult)
                    # A/B 单笔均值
                    ma = t['ret_pct'].values[mm & A].mean() if (mm & A).sum() >= 30 else np.nan
                    mb = t['ret_pct'].values[mm & ~A].mean() if (mm & ~A).sum() >= 30 else np.nan
                    results.append(dict(feat=f, q=q, thr=round(float(thr), 4), dir=direction,
                                        mult=mult, comp=comp, n=int(mm.sum()),
                                        mean=round(float(t['ret_pct'].values[mm].mean()), 3),
                                        meanA=round(float(ma), 3) if ma == ma else None,
                                        meanB=round(float(mb), 3) if mb == mb else None,
                                        ann=round(ann, 2), dd=round(dd, 2), cal=round(cal, 3),
                                        dcal=round(cal - bc, 3)))
r = pd.DataFrame(results).sort_values('dcal', ascending=False)
pd.set_option('display.width', 200)
print(r.head(15).to_string(index=False))
r.to_csv('output/exp_342_prescreen.csv', index=False)

# 最优规则置换检验: 随机同n掩码的Δ卡玛分布
if len(r):
    top = r.iloc[0]
    x = t[top.feat].values; ok = ~np.isnan(x)
    m = ok & (x <= top.thr if top.dir == 'le' else x >= top.thr)
    if top.comp == 'vsvwap':
        m = m & (t['vs_vwap'].values >= 0)
    rng = np.random.default_rng(42)
    idx = np.where(ok)[0]; n = int(m.sum()); cnt = 0
    for _ in range(500):
        mm = np.zeros(len(t), bool); mm[rng.choice(idx, n, replace=False)] = True
        if approx(mm, top.mult)[2] - bc >= top.dcal:
            cnt += 1
    print(f'最优规则置换 p={(cnt+1)/501:.3f} (n={n})')
