hood['post_growth'] = growth(2022, 2025)
print('Median neighborhood growth 2022-2025:', round(hood['post_growth'].median(), 3))
post_top = top(hood['post_growth'])
post_top.plot(kind='barh', title='Top 10 neighborhoods by real price growth, 2022-2025')
plt.xlabel('Growth (type-adjusted, 2025 dollars)')
plt.show()

growth_map('post_growth', 'Map: neighborhood price growth after COVID (2022-2025)')

# Did the same neighborhoods keep growing?
sns.regplot(data=hood, x='pre_growth', y='post_growth')
plt.title('Growth before vs after COVID')
plt.show()
print('Correlation:', round(hood['pre_growth'].corr(hood['post_growth']), 3))
print('Neighborhoods in the top 10 both before and after:', set(pre_top.index) & set(post_top.index))

# Recovery: 2025 price level vs 2019 (real, type-adjusted)
hood['vs_2019'] = growth(2019, 2025)
print('Neighborhoods still below their 2019 level (real terms):', len(hood.loc[hood['vs_2019'] < 0]), 'of', len(hood))
top(hood['vs_2019'], largest=False).round(3)
