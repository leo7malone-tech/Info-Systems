# %% [markdown]
# Model decides if a flight will be delayed or not

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier,
                              AdaBoostClassifier, HistGradientBoostingClassifier)
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix

os.makedirs("outputs", exist_ok=True)
data = pd.read_csv("data/jfk_2024_clean.csv", parse_dates=["date"])
print("Flights:", len(data), "| delayed 15+ min:", round(data["delayed"].mean() * 100, 1), "%")

# %% [markdown]
# Turn the chosen columns into numbers
# Airline and destination become 0/1 columns.

# %%
FLIGHT_FEATURES = ["airline", "destination", "distance_mi", "month", "day_of_week",
                   "dep_hour", "deps_same_hour"]
WEATHER_FEATURES = ["temp_f", "humidity", "wind_mph", "gust_mph", "visibility_mi", "precip_in",
                    "pressure", "ceiling_100ft", "snow", "rain", "fog", "thunder",
                    "precip_last_3h", "snow_last_6h", "thunder_last_3h"]
CATEGORICAL = ["airline", "destination"]


def make_X(features):
    cats = [c for c in features if c in CATEGORICAL]
    return pd.get_dummies(data[features], columns=cats, dtype=float)


X = make_X(FLIGHT_FEATURES + WEATHER_FEATURES)
y = data["delayed"]
month = data["month"]

# %% [markdown]
# Data is split into 60% training data, 20% validation data and 20% test data.
# Whole days are kept as one to avoid delays early in the day affecting later delays through a chain effect.
# Data split by day.
# %%
rng = np.random.default_rng(42)
days = np.array(sorted(data["date"].unique()))
rng.shuffle(days)
n = len(days)
train = data["date"].isin(days[:int(0.6 * n)])
val = data["date"].isin(days[int(0.6 * n):int(0.8 * n)])
test = data["date"].isin(days[int(0.8 * n):])
print(f"Train: {train.sum()} flights | validation: {val.sum()} | test: {test.sum()}")


def ks_statistic(y_true, prob):
    y_true = np.asarray(y_true)
    return ks_2samp(prob[y_true == 1], prob[y_true == 0]).statistic


# %% [markdown]
# Rather than using all individual weather variables we combine them into one variable called weather issue. It's assigned a positive value if k values are in the
# 90th percentile or higher/positive for discrete variables like thunderstorms.
# Number of variables chosen as contributing factors to weather issue is decided based off highest information gain

# %%
HIGH_IS_BAD = ["temp_f", "humidity", "wind_mph", "gust_mph", "precip_in", "precip_last_3h",
               "snow", "rain", "fog", "thunder", "snow_last_6h", "thunder_last_3h"]
LOW_IS_BAD = ["visibility_mi", "ceiling_100ft", "pressure"]

weather_thresholds = {c: data.loc[train, c].quantile(0.90) for c in HIGH_IS_BAD}
weather_thresholds.update({c: data.loc[train, c].quantile(0.10) for c in LOW_IS_BAD})


def count_weather_flags(df):
    flags = [df[c] > weather_thresholds[c] for c in HIGH_IS_BAD] + \
            [df[c] < weather_thresholds[c] for c in LOW_IS_BAD]
    return pd.concat(flags, axis=1).sum(axis=1)


def entropy_of(labels):
    p = np.bincount(labels) / len(labels)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


# Choose K: information gain of "at least K flags" on the training days
train_flags = count_weather_flags(data[train]).values
train_target = y[train].values
k_table = []
for k in range(1, 8):
    issue = train_flags >= k
    remaining = issue.mean() * entropy_of(train_target[issue]) + \
        (1 - issue.mean()) * entropy_of(train_target[~issue])
    k_table.append({"min_flags": k, "share_of_flights_with_issue": issue.mean(),
                    "delay_rate_issue": train_target[issue].mean(),
                    "delay_rate_no_issue": train_target[~issue].mean(),
                    "information_gain": entropy_of(train_target) - remaining})
k_table = pd.DataFrame(k_table).round(4)
WEATHER_ISSUE_MIN_FLAGS = int(k_table.loc[k_table["information_gain"].idxmax(), "min_flags"])
print(pd.Series(weather_thresholds).round(3).to_string())
print(k_table)
print("Weather issue = at least", WEATHER_ISSUE_MIN_FLAGS, "flagged variable(s)")

data["weather_issue"] = (count_weather_flags(data) >= WEATHER_ISSUE_MIN_FLAGS).astype(int)
pd.Series(weather_thresholds, name="threshold").to_csv("outputs/weather_issue_thresholds.csv")
k_table.to_csv("outputs/weather_issue_choice_of_k.csv", index=False)


WEATHER_FEATURES = ["weather_issue"]
X = make_X(FLIGHT_FEATURES + WEATHER_FEATURES)


# %% [markdown]
# Predicts yes/no whether a flight will be delayed using model ensembles
# Best ensemble = highest ROC index on the validation days
# %%
models = {
    "Decision tree": DecisionTreeClassifier(
        criterion="entropy", max_depth=8, min_samples_leaf=100, random_state=0),
    "Bagging": BaggingClassifier(
        DecisionTreeClassifier(criterion="entropy", min_samples_leaf=50),
        n_estimators=100, max_samples=0.5, n_jobs=-1, random_state=0),
    "Random forest": RandomForestClassifier(
        n_estimators=300, criterion="entropy", min_samples_leaf=50, n_jobs=-1, random_state=0),
    "AdaBoost": AdaBoostClassifier(
        DecisionTreeClassifier(max_depth=3), n_estimators=200, learning_rate=0.5, random_state=0),
    "Gradient boosting": HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0),
}
val_prob, test_prob = {}, {}
for name, model in models.items():
    model.fit(X[train], y[train])
    val_prob[name] = model.predict_proba(X[val])[:, 1]
    test_prob[name] = model.predict_proba(X[test])[:, 1]
    print("fitted", name)

val_roc = {name: roc_auc_score(y[val], p) for name, p in val_prob.items()}
best_name = max([m for m in models if m != "Decision tree"], key=val_roc.get)
print("Validation ROC index:", {k: round(v, 3) for k, v in val_roc.items()})
print("Best ensemble:", best_name)

# %% [markdown]
# A false positive (warning of a delay for a flight that leaves on time) is the most harmful
# error for a passenger, so we want high PRECISION. But the highest precision comes from
# flagging only a handful of flights. The table shows the trade-off on the validation days.

# %%
def best_threshold(y_true, prob, min_recall):
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    allowed = recall[:-1] >= min_recall
    return thresholds[np.argmax(np.where(allowed, precision[:-1], -1))]


def yes_no_measures(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn)
    recall_on_time = tn / (tn + fp)
    return {"threshold": threshold, "precision": precision, "recall": recall,
            "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "average_class_accuracy_HM": 2 / (1 / recall + 1 / recall_on_time) if recall else 0,
            "misclassification_rate": (fp + fn) / len(pred),
            "share_flagged": pred.mean(),
            "TP": tp, "FP": fp, "TN": tn, "FN": fn}


tradeoff = pd.DataFrame([{"min_recall": r, **yes_no_measures(y[val], val_prob[best_name],
                                                              best_threshold(y[val], val_prob[best_name], r))}
                         for r in [0.5, 0.3, 0.2, 0.1, 0.05, 0.01]]).round(3)
print(tradeoff[["min_recall", "threshold", "precision", "recall", "share_flagged", "TP", "FP"]])

# We require the warning to catch at least 10% of delays
MIN_RECALL = 0.10
thresholds = {name: best_threshold(y[val], p, MIN_RECALL) for name, p in val_prob.items()}

# %% [markdown]
# Results on test days underperformed expectations

# %%
yes_no_results = pd.DataFrame([{"model": name, "ROC_index": roc_auc_score(y[test], p),
                                 **yes_no_measures(y[test], p, thresholds[name])}
                                for name, p in test_prob.items()]).round(3)
print(yes_no_results)

best = yes_no_results.set_index("model").loc[best_name]
confusion = pd.DataFrame({"Predicted on time": [best["TN"], best["FN"]],
                          "Predicted delayed": [best["FP"], best["TP"]]},
                         index=["Actually on time", "Actually delayed"])
print(confusion)

said_on_time_delayed = best["FN"] / (best["FN"] + best["TN"])
print(f"Base rate (test days): {y[test].mean():.3f}")
print(f"'Delayed' answers that were right (precision): {best['precision']:.3f}, given to {best['share_flagged']:.1%} of flights")
print(f"'On time' answers that were actually delayed: {said_on_time_delayed:.3f}")
yes_no_summary = pd.DataFrame([{
    "model": best_name, "base_rate": y[test].mean(), "share_flagged": best["share_flagged"],
    "precision": best["precision"], "recall": best["recall"],
    "delay_rate_when_told_on_time": said_on_time_delayed}]).round(3)

# %% [markdown]
# Instead of a classification model telling someone if their flight is delayed or not we think it makes more sense to create a risk metric classifying
# a particular flight based on how at risk it is of being delayed. 
# Amount of data available depends on when a flight is booked due to the weather variable so we separate booking score without weather and day-of-travel
# score, with weather included.

# %%
feature_sets = {"Booking score": FLIGHT_FEATURES,
                "Weather only": WEATHER_FEATURES,
                "Day-of-travel score": FLIGHT_FEATURES + WEATHER_FEATURES}
score_X, score_models, score_val, score_test = {}, {}, {}, {}
for name, cols in feature_sets.items():
    score_X[name] = make_X(cols)
    score_models[name] = clone(models[best_name]).fit(score_X[name][train], y[train])
    score_val[name] = score_models[name].predict_proba(score_X[name][val])[:, 1]
    score_test[name] = score_models[name].predict_proba(score_X[name][test])[:, 1]

score_summary = pd.DataFrame([{"score": name, "ROC_index": roc_auc_score(y[test], p),
                               "KS_statistic": ks_statistic(y[test], p)}
                              for name, p in score_test.items()]).round(3)
print(score_summary)

# %% [markdown]
# Flights are classified as low, medium, high and very high levels of risk. We show average delay rate of each of these bands on test data.

# %%
BAND_NAMES = ["Low", "Medium", "High", "Very high"]
BAND_SHARES = [0.30, 0.70, 0.90]
SCORES = ["Booking score", "Day-of-travel score"]
band_cutoffs = {name: np.quantile(score_val[name], BAND_SHARES) for name in SCORES}


def to_band(prob, cutoffs):
    return pd.cut(prob, bins=[0, *cutoffs, 1], labels=BAND_NAMES, include_lowest=True)


band_tables = []
for name in SCORES:
    t = pd.DataFrame({"band": to_band(score_test[name], band_cutoffs[name]),
                      "predicted": score_test[name], "delayed": y[test].values}) \
        .groupby("band", observed=True) \
        .agg(flights=("delayed", "size"), min_chance=("predicted", "min"), max_chance=("predicted", "max"),
             predicted_chance=("predicted", "mean"), actual_delay_rate=("delayed", "mean"))
    t["share_of_flights"] = t["flights"] / t["flights"].sum()
    t.insert(0, "score", name)
    band_tables.append(t.reset_index())
risk_bands = pd.concat(band_tables).round(3)
print(risk_bands)
print("Average delay rate on test days:", round(y[test].mean(), 3))

# %% [markdown]
# Using gain and lift we can show the cumulative proportion of delays that fall into each risk decile.

# %%
lift_tables = []
for name in SCORES:
    d = pd.DataFrame({"prob": score_test[name], "delayed": y[test].values})
    d["decile"] = pd.qcut(d["prob"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    t = d.groupby("decile", observed=True).agg(flights=("delayed", "size"), delay_rate=("delayed", "mean"),
                                                delays=("delayed", "sum"))
    t["lift"] = t["delay_rate"] / y[test].mean()
    t["cumulative_gain"] = t["delays"].cumsum() / t["delays"].sum()
    t.insert(0, "score", name)
    lift_tables.append(t.reset_index())
gain_lift = pd.concat(lift_tables).round(3)
print(gain_lift)

d = pd.DataFrame({"prob": test_prob["Decision tree"], "delayed": y[test].values})
d["decile"] = pd.qcut(d["prob"].rank(method="first", ascending=False), 10, labels=range(1, 11))
tree_gain = d.groupby("decile", observed=True)["delayed"].sum().cumsum() / d["delayed"].sum()
print("Decision tree cumulative gain:", tree_gain.round(3).tolist())

# %% [markdown]
# We can demonstrate the variables with largest info gain.

# %%
def entropy(labels):
    p = np.bincount(labels) / len(labels)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def information_gain(feature, target):
    total = entropy(target)
    remaining = sum((feature == v).mean() * entropy(target[feature == v]) for v in np.unique(feature))
    split_info = entropy(pd.factorize(feature)[0])
    gain = total - remaining
    return gain, gain / split_info if split_info > 0 else 0


target = y[train].values
ig_rows = []
for f in FLIGHT_FEATURES + WEATHER_FEATURES:
    values = data.loc[train, f]
    if f not in CATEGORICAL and values.nunique() > 10:
        values = pd.qcut(values, 10, duplicates="drop").astype(str)
    gain, ratio = information_gain(values.astype(str).values, target)
    ig_rows.append({"feature": f, "type": "Flight / schedule" if f in FLIGHT_FEATURES else "Weather",
                    "levels": values.nunique(), "information_gain": gain, "gain_ratio": ratio})
info_gain = pd.DataFrame(ig_rows).sort_values("information_gain", ascending=False).round(4)
print(info_gain)

# %% [markdown]
# Let's show the effect of weather on a flights risk band.

# %%
band_book = to_band(score_test["Booking score"], band_cutoffs["Booking score"])
band_day = to_band(score_test["Day-of-travel score"], band_cutoffs["Day-of-travel score"])
band_moves = pd.DataFrame({"booking_band": band_book, "day_of_band": band_day, "delayed": y[test].values}) \
    .groupby(["booking_band", "day_of_band"], observed=True)["delayed"] \
    .agg(flights="size", delay_rate="mean").reset_index().round(3)
print(band_moves)

moved_up = band_day.codes > band_book.codes
stormy = ((data.loc[test, "thunder_last_3h"] == 1) | (data.loc[test, "snow_last_6h"] == 1)).values
band_change = pd.DataFrame([{"share_same_band": np.mean(band_day.codes == band_book.codes),
                             "share_moved_up": moved_up.mean(),
                             "share_moved_up_near_storm": moved_up[stormy].mean(),
                             "flights_near_storm": stormy.sum()}]).round(3)
print(band_change)

# %% [markdown]
# ## B6. Out-of-time sampling: deploying the 2024 model on January-June 2025
# The risk scores were trained, validated and tested on 2024 only. Here we "deploy" them
# unchanged - same models, same weather-issue thresholds, same band cut-offs - on every
# flight from January to June 2025, as if reviewing performance in real time.
# Nothing is refitted on 2025 data. Both scores are reviewed on the same six months, which
# the 2025 weather data fully covers.
#
# The 2025 file is made with 01_clean_data.py, pointed at the 2025 flight and weather files.

# %%
FUTURE_FILE = "data/jfk_2025_clean.csv"
future = pd.read_csv(FUTURE_FILE, parse_dates=["date"])
future = future[future["month"] <= 6].reset_index(drop=True)
print("Jan-Jun 2025 flights:", len(future), "| delayed 15+ min:", round(future["delayed"].mean() * 100, 1), "%")

# Same preparation as 2024: 2024 destination groups and 2024 weather-issue thresholds
future["destination"] = np.where(future["dest_airport"].isin(set(data["destination"])),
                                 future["dest_airport"], "OTHER")
future["weather_issue"] = (count_weather_flags(future) >= WEATHER_ISSUE_MIN_FLAGS).astype(int)
y_future = future["delayed"].values

summary_rows, band_tables_2025, monthly = [], {}, []
for name in SCORES:
    # 2025 features in exactly the same columns the 2024 model was trained on
    cols = feature_sets[name]
    Xf = pd.get_dummies(future[cols], columns=[c for c in cols if c in CATEGORICAL], dtype=float) \
        .reindex(columns=score_X[name].columns, fill_value=0)
    p = score_models[name].predict_proba(Xf)[:, 1]
    bands = to_band(p, band_cutoffs[name])                      # 2024 cut-offs

    summary_rows.append({"score": name, "flights": len(p), "ROC_index": roc_auc_score(y_future, p),
                         "KS_statistic": ks_statistic(y_future, p), "delay_rate": y_future.mean()})

    t = pd.DataFrame({"band": bands, "predicted": p, "delayed": y_future}) \
        .groupby("band", observed=True) \
        .agg(flights=("delayed", "size"), predicted_chance=("predicted", "mean"),
             actual_delay_rate=("delayed", "mean"))
    t["share_of_flights"] = t["flights"] / t["flights"].sum()
    band_tables_2025[name] = t.round(3)

    # Month-by-month review, as a deployed system would be monitored
    for m in range(1, 7):
        rows = (future["month"] == m).values
        monthly.append({"score": name, "month": m, "flights": rows.sum(),
                        "delay_rate": y_future[rows].mean(),
                        "avg_predicted_chance": p[rows].mean(),
                        "ROC_index": roc_auc_score(y_future[rows], p[rows]),
                        "KS_statistic": ks_statistic(y_future[rows], p[rows]),
                        "low_band_delay_rate": y_future[rows][bands[rows] == "Low"].mean(),
                        "very_high_band_delay_rate": y_future[rows][bands[rows] == "Very high"].mean(),
                        "share_very_high": np.mean(bands[rows] == "Very high")})

oot_summary = pd.DataFrame(summary_rows).round(3)
oot_bands = band_tables_2025["Day-of-travel score"]
monthly_review = pd.DataFrame(monthly).round(3)
print(oot_summary)
for name, t in band_tables_2025.items():
    print(name, "\n", t)
print(monthly_review.to_string())
band_tables_2025["Booking score"].to_csv("outputs/B_2025_booking_bands.csv")
monthly_review.to_csv("outputs/B_2025_monthly_review.csv", index=False)

# %% [markdown]
# ## B7. Using the risk score: look up a flight
# Type your flight on one line. Leave out the weather to get the booking score.

# %%
def flight_risk(airline, destination, hour, month_number, day, weather_issue=None):
    """Chance (%) of a 15+ min delay and risk band. weather_issue None = booking score."""
    score = "Booking score" if weather_issue is None else "Day-of-travel score"
    row = pd.DataFrame([{
        "airline": airline, "month": month_number, "day_of_week": day, "dep_hour": hour,
        "destination": destination if destination in set(data["destination"]) else "OTHER",
        "distance_mi": data.loc[data["dest_airport"] == destination, "distance_mi"].median(),
        "deps_same_hour": data.loc[data["dep_hour"] == hour, "deps_same_hour"].median(),
        "weather_issue": weather_issue or 0}]).fillna(data[["distance_mi", "deps_same_hour"]].median())
    row = pd.get_dummies(row[feature_sets[score]], columns=CATEGORICAL, dtype=float) \
        .reindex(columns=score_X[score].columns, fill_value=0)
    chance = score_models[score].predict_proba(row)[0, 1]
    return round(chance * 100, 1), to_band([chance], band_cutoffs[score])[0]


EXAMPLE = "DL, LAX, 18, 7, 2"
while True:
    try:
        text = input(f"Airline, destination, hour, month, day (1=Mon), weather issue y/n (optional)\n"
                     f"e.g. {EXAMPLE}: ")
    except EOFError:
        text = EXAMPLE                                   # no one to type: use the example
    try:
        parts = [x.strip().upper() for x in text.split(",")]
        airline, dest, hour, month_no, day = parts[0], parts[1], int(parts[2]), int(parts[3]), int(parts[4])
        weather = {"Y": 1, "N": 0}[parts[5]] if len(parts) > 5 else None
        if airline in set(data["airline"]) and 0 <= hour <= 23 and 1 <= month_no <= 12 and 1 <= day <= 7:
            break
    except (ValueError, IndexError, KeyError):
        pass
    print("Invalid flight details - please try again.\n")

chance, band = flight_risk(airline, dest, hour, month_no, day, weather)
print(f"\n{airline} to {dest} at {hour:02d}:00: {chance}% chance of a delay ({band} risk)")

# The same flight at other departure times
scenarios = pd.DataFrame([{"scenario": "Your flight, by departure hour", "option": f"{h:02d}:00",
                           **dict(zip(["chance_of_delay_%", "risk_band"],
                                      flight_risk(airline, dest, h, month_no, day, weather)))}
                          for h in range(6, 23, 2)])
print(scenarios[["option", "chance_of_delay_%", "risk_band"]].to_string(index=False))

# %% [markdown]
# ## Save results and figures

# %%
tradeoff.to_csv("outputs/A_precision_recall_tradeoff.csv", index=False)
yes_no_results.to_csv("outputs/A_yes_no_results.csv", index=False)
confusion.to_csv("outputs/A_confusion_matrix.csv")
yes_no_summary.to_csv("outputs/A_yes_no_summary.csv", index=False)
ranking.to_csv("outputs/B_ranking_by_model.csv", index=False)
score_summary.to_csv("outputs/B_score_summary.csv", index=False)
risk_bands.to_csv("outputs/B_risk_bands.csv", index=False)
gain_lift.to_csv("outputs/B_gain_lift.csv", index=False)
info_gain.to_csv("outputs/B_information_gain.csv", index=False)
band_moves.to_csv("outputs/B_band_moves.csv", index=False)
band_change.to_csv("outputs/B_band_change.csv", index=False)
oot_summary.to_csv("outputs/B_out_of_time_summary.csv", index=False)
oot_bands.to_csv("outputs/B_out_of_time_bands.csv")
scenarios.to_csv("outputs/B_scenarios.csv", index=False)

# Precision and recall against threshold (validation, best ensemble) for the R chart
precision, recall, thr = precision_recall_curve(y[val], val_prob[best_name])
step = max(1, len(thr) // 300)
pd.DataFrame({"threshold": thr[::step], "precision": precision[:-1][::step], "recall": recall[:-1][::step],
              "chosen_threshold": thresholds[best_name]}).round(4) \
    .to_csv("outputs/A_precision_recall_curve.csv", index=False)

# Test scores of the day-of-travel score, for the K-S chart in R
pd.DataFrame({"probability": score_test["Day-of-travel score"], "delayed": y[test].values}).round(4) \
    .to_csv("outputs/B_test_scores.csv", index=False)

# ROC curves (test days)
plt.figure(figsize=(6, 5))
for name, p in test_prob.items():
    fpr, tpr, _ = roc_curve(y[test], p)
    plt.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y[test], p):.3f})")
plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Guessing (0.5)")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves on the test days (ROC index in brackets)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("outputs/roc_curves.png", dpi=150)

# A small entropy-based decision tree (depth 3) for a slide
small_tree = DecisionTreeClassifier(criterion="entropy", max_depth=3, min_samples_leaf=500, random_state=0)
small_tree.fit(X[train], y[train])
plt.figure(figsize=(18, 7))
plot_tree(small_tree, feature_names=X.columns, class_names=["On time", "Delayed"],
          filled=True, rounded=True, proportion=True, impurity=False, fontsize=9)
plt.title("Decision tree (entropy, depth 3): values = share of flights [on time, delayed]")
plt.tight_layout()
plt.savefig("outputs/decision_tree.png", dpi=150)
print("Saved to outputs/")
