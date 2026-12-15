from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

features = ['pre_growth', 'covid_price', 'post_growth', 'covid_volume']
ok = (np.abs(stats.zscore(hood[features])) < 3).all(axis=1)
print('Outlier neighborhoods set aside:', list(hood.index[~ok]))
X = StandardScaler().fit_transform(hood.loc[ok, features])

errors = []
s_scores = []
for k in range(2, 9):
    my_kmeans = KMeans(n_clusters=k, random_state=0, n_init=10).fit(X)
    errors.append(my_kmeans.inertia_)
    s_scores.append(silhouette_score(X, my_kmeans.labels_))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(range(2, 9), errors, marker='o')
ax[0].set_title('Elbow method')
ax[0].set_xlabel('k')
ax[1].plot(range(2, 9), s_scores, marker='o')
ax[1].set_title('Silhouette score')
ax[1].set_xlabel('k')
plt.show()

my_kmeans = KMeans(n_clusters=3, random_state=0, n_init=10).fit(X)
hood['cluster'] = -1
hood.loc[ok, 'cluster'] = my_kmeans.labels_

order = sorted(range(3), key=lambda c: hood.loc[hood['cluster'] == c, 'post_growth'].mean())
names = {order[0]: 'Declining', order[1]: 'Stable', order[2]: 'Rising', -1: 'Outlier'}
hood['market_type'] = hood['cluster'].apply(lambda c: names[c])

print('Silhouette score (k=3):', round(silhouette_score(X, my_kmeans.labels_), 3))
hood.groupby('market_type')[features].mean().round(3)

hood['market_type'].value_counts()

colors = {'Declining': 'red', 'Stable': 'grey', 'Rising': 'green', 'Outlier': 'black'}
plt.figure(figsize=(8, 8))
sns.scatterplot(data=hood, x='longitude', y='latitude', hue='market_type', palette=colors, s=80)
plt.title('Map: neighborhood market types (k-means)')
plt.show()

pd.crosstab(hood['borough'], hood['market_type'])

# Same clusters seen in 2-D with t-SNE
from sklearn.manifold import TSNE
xy = TSNE(n_components=2, perplexity=20, random_state=0).fit_transform(X)
sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=hood.loc[ok, 'market_type'].values, palette=colors)
plt.title('t-SNE view of the clusters')
plt.show()

for t in ['Rising', 'Declining', 'Outlier']:
    print(t, ':', list(hood.loc[hood['market_type'] == t].index[:15]))
