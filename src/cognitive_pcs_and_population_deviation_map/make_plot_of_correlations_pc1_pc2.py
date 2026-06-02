import matplotlib.pyplot as plt
import pandas as pd
import pickle

with open("./top_10_concepts_correlations_pc1.pkl", "rb") as f:
    results_pc1 = pickle.load(f)

df = pd.DataFrame.from_dict(results_pc1, orient='index').reset_index()
df.columns = ['concept', 'correlation', 'p_value']
df = df.sort_values(by='correlation') # Sorting improves readability

# 2. Plotting Configuration
plt.rcParams['font.family'] = 'sans-serif'
fig, ax = plt.subplots(figsize=(6, 6), dpi=300)

# 3. Create Bar Plot
bars = ax.bar(df['concept'], df['correlation'], 
              color=[255/255, 0/255, 177/255], 
              edgecolor='black', 
              linewidth=0.8, 
              alpha=0.8)

# Mark statistically significant correlations
y_min, y_max = df['correlation'].min(), df['correlation'].max()
offset = (y_max - y_min) * 0.03 if y_max != y_min else 0.02
for bar, p_val in zip(bars, df['p_value']):
    if p_val < 0.05:
        height = bar.get_height()
        x = bar.get_x() + bar.get_width() / 2
        if height >= 0:
            ax.text(x, height + offset, '*', ha='center', va='bottom', fontsize=14, fontweight='bold')
        else:
            ax.text(x, height - offset, '*', ha='center', va='top', fontsize=14, fontweight='bold')

# 4. Customizing Aesthetics
ax.set_xlabel('Concept', fontweight='bold', fontsize=12)
ax.set_ylabel('Correlation Coefficient ($r$)', fontweight='bold', fontsize=12)
ax.set_title(r'Correlation Analysis of Psychological Concept maps with $\pi^{\rm{A}^+}_Z$', fontweight='bold', fontsize=14, pad=15)

# Formatting ticks and labels
plt.xticks(rotation=45, ha='right', fontsize=11)
plt.yticks(fontsize=10)

# Add a horizontal line at 0 and grid for better scale reading
ax.axhline(0, color='black', linewidth=0.8)
ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=0.4)
ax.set_axisbelow(True)

# Remove unnecessary spines (borders)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Adjust layout and save
plt.tight_layout()
plt.savefig('concept_correlation_plot_pc1.png', bbox_inches='tight')
plt.savefig('concept_correlation_plot_pc1.svg', bbox_inches='tight')


#######################
# Same but for PC2
with open("./top_10_concepts_correlations_pc2.pkl", "rb") as f:
    results_pc2 = pickle.load(f)

df = pd.DataFrame.from_dict(results_pc2, orient='index').reset_index()
df.columns = ['concept', 'correlation', 'p_value']
df = df.sort_values(by='correlation') # Sorting improves readability

# 2. Plotting Configuration
plt.rcParams['font.family'] = 'sans-serif'
fig, ax = plt.subplots(figsize=(6, 6), dpi=300)

# 3. Create Bar Plot
bars = ax.bar(df['concept'], df['correlation'], 
              color=[0/255, 177/255, 0/255], 
              edgecolor='black', 
              linewidth=0.8, 
              alpha=0.8)

# Mark statistically significant correlations
y_min, y_max = df['correlation'].min(), df['correlation'].max()
offset = (y_max - y_min) * 0.03 if y_max != y_min else 0.02
for bar, p_val in zip(bars, df['p_value']):
    if p_val < 0.05:
        height = bar.get_height()
        x = bar.get_x() + bar.get_width() / 2
        if height >= 0:
            ax.text(x, height + offset, '*', ha='center', va='bottom', fontsize=14, fontweight='bold')
        else:
            ax.text(x, height - offset, '*', ha='center', va='top', fontsize=14, fontweight='bold')

# 4. Customizing Aesthetics
ax.set_xlabel('Concept', fontweight='bold', fontsize=12)
ax.set_ylabel('Correlation Coefficient ($r$)', fontweight='bold', fontsize=12)
ax.set_title(r'Correlation Analysis of Psychological Concept maps with $\pi^{\rm{A}^+}_Z$', fontweight='bold', fontsize=14, pad=15)

# Formatting ticks and labels
plt.xticks(rotation=45, ha='right', fontsize=11)
plt.yticks(fontsize=10)

# Add a horizontal line at 0 and grid for better scale reading
ax.axhline(0, color='black', linewidth=0.8)
ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=0.4)
ax.set_axisbelow(True)

# Remove unnecessary spines (borders)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Adjust layout and save
plt.tight_layout()
plt.savefig('concept_correlation_plot_pc2.png', bbox_inches='tight')
plt.savefig('concept_correlation_plot_pc2.svg', bbox_inches='tight')

#######################
# Same but for Preclinical concepts
with open("./preclinical_concepts_correlations.pkl", "rb") as f:
    results_pc2 = pickle.load(f)

df = pd.DataFrame.from_dict(results_pc2, orient='index').reset_index()
df.columns = ['concept', 'correlation', 'p_value']
df = df.sort_values(by='correlation') # Sorting improves readability

# 2. Plotting Configuration
plt.rcParams['font.family'] = 'sans-serif'
fig, ax = plt.subplots(figsize=(6, 6), dpi=300)

# 3. Create Bar Plot
bars = ax.bar(df['concept'], df['correlation'], 
              color=[0/255, 0/255, 177/255], 
              edgecolor='black', 
              linewidth=0.8, 
              alpha=0.8)

# Mark statistically significant correlations
y_min, y_max = df['correlation'].min(), df['correlation'].max()
offset = (y_max - y_min) * 0.03 if y_max != y_min else 0.02
for bar, p_val in zip(bars, df['p_value']):
    if p_val < 0.05:
        height = bar.get_height()
        x = bar.get_x() + bar.get_width() / 2
        if height >= 0:
            ax.text(x, height + offset, '*', ha='center', va='bottom', fontsize=14, fontweight='bold')
        else:
            ax.text(x, height - offset, '*', ha='center', va='top', fontsize=14, fontweight='bold')

# 4. Customizing Aesthetics
ax.set_xlabel('Concept', fontweight='bold', fontsize=12)
ax.set_ylabel('Correlation Coefficient ($r$)', fontweight='bold', fontsize=12)
ax.set_title(r'Correlation Analysis of Psychological Concept maps with $\pi^{\rm{A}^+}_Z$', fontweight='bold', fontsize=14, pad=15)

# Formatting ticks and labels
plt.xticks(rotation=45, ha='right', fontsize=11)
plt.yticks(fontsize=10)

# Add a horizontal line at 0 and grid for better scale reading
ax.axhline(0, color='black', linewidth=0.8)
ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=0.4)
ax.set_axisbelow(True)

# Remove unnecessary spines (borders)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Adjust layout and save
plt.tight_layout()
plt.savefig('concept_correlation_plot_preclinical_concepts.png', bbox_inches='tight')
plt.savefig('concept_correlation_plot_preclinical_concepts.svg', bbox_inches='tight')