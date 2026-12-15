# Share of high-priced sales per neighborhood and year
q75 = df.groupby('year')['adj'].quantile(0.75).reset_index()
q75.columns = ['year', 'q75']
tmp = pd.merge(df, q75, on='year')
tmp['high'] = (tmp['adj'] > tmp['q75']).astype(int)
high = tmp.pivot_table(index='neighborhood', columns='year', values='high', aggfunc='mean').loc[keep]

rows = []
for t in range(2019, 2026):
    r = pd.DataFrame({'t': t,
                      'momentum': growth(t - 2, t),
                      'high_share': high[t],
                      'volume_trend': count[t] / count[t - 2] - 1})
    if t + 2 <= 2025:
        future = growth(t, t + 2)
        r['future_growth'] = future
        r['rising'] = (future >= future.quantile(2 / 3)).astype(int)
    rows.append(r)
panel = pd.concat(rows)

# Baseline: rose before (momentum in the top third that year) -> rises again
panel['baseline'] = 0
for t in range(2019, 2026):
    m = panel['t'] == t
    panel.loc[m, 'baseline'] = (panel.loc[m, 'momentum'] >= panel.loc[m, 'momentum'].quantile(2 / 3)).astype(int)
panel.head()

cols = ['momentum', 'high_share', 'volume_trend']
train = panel.loc[panel['t'].isin([2019, 2020])]
test = panel.loc[panel['t'].isin([2022, 2023])].copy()
X_train, Y_train = train[cols], train['rising']
X_test, Y_test = test[cols], test['rising']
print('Train rows:', len(train), ' Test rows:', len(test), ' Share rising in test:', round(Y_test.mean(), 3))

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier   # many decision trees (L24a) voting together
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

log_model = LogisticRegression(max_iter=1000, class_weight='balanced')
log_model.fit(X_train_s, Y_train)
test['log_pred'] = log_model.predict(X_test_s)
test['log_prob'] = log_model.predict_proba(X_test_s)[:, 1]

rf_model = RandomForestClassifier(n_estimators=300, max_depth=4, class_weight='balanced', random_state=0)
rf_model.fit(X_train, Y_train)
test['rf_pred'] = rf_model.predict(X_test)
test['rf_prob'] = rf_model.predict_proba(X_test)[:, 1]
test['always_no'] = 0

def scores(y, pred):
    return [accuracy_score(y, pred), precision_score(y, pred, zero_division=0),
            recall_score(y, pred, zero_division=0), f1_score(y, pred, zero_division=0)]

def bootstrap_ci(y, pred, n=1000):
    # 95% confidence interval: re-sample the test rows with replacement n times
    np.random.seed(0)
    y = np.array(y)
    pred = np.array(pred)
    res = []
    for _ in range(n):
        i = np.random.choice(len(y), len(y))
        res.append(scores(y[i], pred[i]))
    return np.percentile(res, [2.5, 97.5], axis=0)

methods = {'Always not rising': 'always_no', 'Rose before, rises again': 'baseline',
           'Logistic regression': 'log_pred', 'Random forest': 'rf_pred'}
results = []
for name, col in methods.items():
    s = scores(Y_test, test[col])
    lo, hi = bootstrap_ci(Y_test, test[col])
    results.append([name] + [f'{s[j]:.2f} ({lo[j]:.2f}-{hi[j]:.2f})' for j in range(4)])
pd.DataFrame(results, columns=['method', 'accuracy', 'precision', 'recall', 'F1']).set_index('method')

# Precision at 10: of each method's top 10 neighborhoods per test year, how many really rose? (random = 0.33)
def precision_at_10(score_col):
    hits = []
    for t in [2022, 2023]:
        g = test.loc[test['t'] == t]
        top10 = sorted(zip(g[score_col], g['rising']), key=lambda x: x[0], reverse=True)[:10]
        hits.append(sum(r for _, r in top10) / 10)
    return hits

for name, col in [('Rose before (momentum)', 'momentum'), ('Logistic regression', 'log_prob'), ('Random forest', 'rf_prob')]:
    print(name, '-> precision@10 for 2022, 2023:', precision_at_10(col))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
sns.heatmap(confusion_matrix(Y_test, test['log_pred']), annot=True, fmt='d', ax=ax[0])
sns.heatmap(confusion_matrix(Y_test, test['rf_pred']), annot=True, fmt='d', ax=ax[1])
ax[0].set_title('Logistic regression')
ax[1].set_title('Random forest')
for a in ax:
    a.set_xlabel('Predicted')
    a.set_ylabel('Actual')
plt.show()

# What drives the predictions?
pd.DataFrame({'logistic_coef': log_model.coef_[0], 'forest_importance': rf_model.feature_importances_}, index=cols).round(3)

labeled = panel.loc[panel['t'] <= 2023]
latest = panel.loc[panel['t'] == 2025].copy()

scaler = StandardScaler().fit(labeled[cols])
log_model.fit(scaler.transform(labeled[cols]), labeled['rising'])
rf_model.fit(labeled[cols], labeled['rising'])

latest['log_prob'] = log_model.predict_proba(scaler.transform(latest[cols]))[:, 1]
latest['rf_prob'] = rf_model.predict_proba(latest[cols])[:, 1]
latest['score'] = (latest['log_prob'] + latest['rf_prob']) / 2
hood['next_score'] = latest['score']

picks = top(latest['score'], n=10)
pd.DataFrame({'score': picks.round(3), 'borough': hood.loc[picks.index, 'borough'],
              'market_type': hood.loc[picks.index, 'market_type'],
              'growth_2023_25': latest.loc[picks.index, 'momentum'].round(3)})

plt.figure(figsize=(8, 8))
sns.scatterplot(data=hood, x='longitude', y='latitude', hue='next_score', palette='Greens', s=80)
plt.title('Map: predicted chance of rising, 2025-2027')
plt.show()
