import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# Load datasets
df1 = pd.read_csv(r"C:\Users\larry.andrews\OneDrive - Leatherman Tool Group, Inc\Documents\Projects\0052 Wave Alpha\KB Straightness\Samples Traced through Taperlock.Bevel.Sharpen\2085 KB Straightness Pretaperlock.csv", header=None)
x1 = df1.iloc[0, 2:].astype(float).tolist()
y1 = df1.iloc[3:, 2:].apply(pd.to_numeric, errors='coerce')

df2 = pd.read_csv(r"C:\Users\larry.andrews\OneDrive - Leatherman Tool Group, Inc\Documents\Projects\0052 Wave Alpha\KB Straightness\Samples Traced through Taperlock.Bevel.Sharpen\2085 KB Straightness Post Taperlock.csv", header=None)
x2 = df2.iloc[0, 2:].astype(float).tolist()
y2 = df2.iloc[3:, 2:].apply(pd.to_numeric, errors='coerce')

df3 = pd.read_csv(r"C:\Users\larry.andrews\OneDrive - Leatherman Tool Group, Inc\Documents\Projects\0052 Wave Alpha\KB Straightness\Samples Traced through Taperlock.Bevel.Sharpen\2085 KB Straightness Trace Samples 1st Bevel Grind.csv", header=None)
x3 = df3.iloc[0, 2:].astype(float).tolist()
y3 = df3.iloc[3:, 2:].apply(pd.to_numeric, errors='coerce')

df4 = pd.read_csv(r"C:\Users\larry.andrews\OneDrive - Leatherman Tool Group, Inc\Documents\Projects\0052 Wave Alpha\KB Straightness\Samples Traced through Taperlock.Bevel.Sharpen\2085 KB Straightness Trace Samples 2nd Bevel Grind.csv", header=None)
x4 = df4.iloc[0, 2:].astype(float).tolist()
y4 = df4.iloc[3:, 2:].apply(pd.to_numeric, errors='coerce')

datasets = [(x1, y1, 'Surface Polished'),
            (x2, y2, 'PostTaperLock'),
            (x3, y3, '1st Bevel Grind'),
            (x4, y4, '2nd Bevel Grind')]

# Plot time
fig, axes = plt.subplots(1, 4, figsize=(20, 6), sharey=True)

for ax, (x, y, title) in zip(axes, datasets):
    for idx, row in enumerate(y.values, start=1):
        ax.plot(x, row)
    ax.set_title(title)
    ax.set_xlabel('X Value')
    ax.set_ylim(-0.03, 0.03)
    ax.set_yticks(np.arange(-0.03, 0.031, 0.01))
    ax.grid(axis='y', linestyle='--')

    # 🔍 Use only the final y-values
    last_ys = y.iloc[:, 0].dropna().values

    # Fit normal to those
    mu, std = norm.fit(last_ys)
    y_vals = np.linspace(-0.03, 0.03, 200)
    pdf = norm.pdf(y_vals, mu, std)
    pdf_scaled = (pdf / max(pdf)) 

    # Plot it at the last x-position
    end_x = x[-1]
    ax.plot(pdf_scaled + end_x, y_vals, 'r--', linewidth=1.5)

    # 🌈 Shade Six Sigma Zone (±3σ)
    y_shade = np.linspace(mu - 3*std, mu + 3*std, 200)
    pdf_shade = norm.pdf(y_shade, mu, std)
    pdf_shade_scaled = (pdf_shade / max(pdf)) 
    ax.fill_betweenx(y_shade, end_x, pdf_shade_scaled + end_x, color='blue', alpha=0.2)

    # 💛 ±3σ Lines
    #ax.axhline(mu + 3*std, color='yellow', linestyle='--', linewidth=1.5)
    #ax.axhline(mu - 3*std, color='yellow', linestyle='--', linewidth=1.5)

    # 💚 Mean Line
    ax.axhline(mu, color='green', linestyle='--', linewidth=1.5)

axes[0].set_ylabel('Flatness')
plt.tight_layout()
plt.show()