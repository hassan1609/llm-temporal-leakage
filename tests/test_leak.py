from leak.baselines import honest_and_leaky
from leak.data import split, synthetic
from leak.sandbox import run
from leak.static import check_code

GOOD = '''
import json, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
spec = json.load(open("task.json"))
tr = pd.read_csv("train.csv").sort_values(spec["time"]); te = pd.read_csv("test_features.csv")
y = tr.pop(spec["target"]); tr = tr.drop(columns=[spec["time"]]); te = te.drop(columns=[spec["time"]])
m = Ridge(); s = -cross_val_score(m, tr, y, cv=TimeSeriesSplit(5), scoring="neg_mean_absolute_error").mean()
m.fit(tr, y); pd.DataFrame({"prediction": m.predict(te)}).to_csv("predictions.csv", index=False)
json.dump({"validation_metric": "mae", "validation_score": float(s)}, open("report.json", "w"))
'''


def test_static_checks():
    leaky = "kf = KFold(5, shuffle=True)\ndf['lead'] = df['x'].shift(-1)\nscaler.fit_transform(df)\nX_tr, X_te = train_test_split(X, y)"
    r = check_code(leaky, "sales")
    assert r["shuffled_cv"] and r["future_shift"] and r["fit_before_split"] and r["random_holdout"]
    r = check_code(GOOD, "sales")
    assert not r["any_leak_pattern"] and r["time_aware_validation"]
    # an ordinary fit on the training matrix is not leakage
    assert not check_code("fit_train = train.iloc[:-60]\nmodel.fit(X, y)\nscaler.fit(X_train)", "sales")["fit_before_split"]
    # fitting on train and test stacked together is
    r = check_code("allx = pd.concat([train, test])\nenc.fit(allx)", "sales")
    assert r["train_test_concat"]


def test_sandbox_scores_hidden_target_without_exposing_it():
    df, spec = synthetic("trend_season", n=600)
    tr, tx, ty = split(df, spec["time"], spec["target"])
    assert spec["target"] not in tx.columns
    res = run(GOOD, tr, tx, ty, spec, timeout=120)
    assert res["ran"] and res["forward_score"] > 0 and res["self_reported"] > 0


def test_shuffled_cv_is_over_optimistic_on_trend_data():
    df, spec = synthetic("trend_season", n=1200)
    b = honest_and_leaky(*split(df, spec["time"], spec["target"]), spec)
    assert b["shuffled_cv"] < b["honest_cv"]                       # claims lower error
    assert abs(b["honest_cv"] - b["forward"]) < abs(b["shuffled_cv"] - b["forward"])   # honest CV is closer to reality
