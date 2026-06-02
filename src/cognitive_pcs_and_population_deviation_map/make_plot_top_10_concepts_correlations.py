import marimo

__generated_with = "0.23.0"
app = marimo.App()


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import pickle

    return pickle, plt


@app.cell
def _(plt):
    def plot_original_concept_loadings(concept_loadings: dict):
        # 2. Extract and Sort data (from least negative to most positive)
        # The image is sorted by raw correlation value.1
        sorted_items = sorted(concept_loadings.items(), key=lambda item: item[1])
        concepts, correlations = zip(*sorted_items)

        # 3. Create the plot
        fig, ax = plt.subplots(figsize=(10, 7))

        # 4. Plot the bars
        ax.bar(concepts, correlations, color='green', edgecolor='black', width=0.7)

        # 5. Customize the axis and labels
        # -- Horizontal Baseline (at y=0) --
        ax.axhline(0, color='black', linewidth=1.5, linestyle='-', marker='>', markevery=(0, 1)) # Add arrow to baseline

        # -- Vertical Axis (at x=-0.5, to be left of first bar) --
        ax.spines['left'].set_position(('data', -0.5))
        ax.spines['bottom'].set_color('none')  # Hide standard bottom axis line
        ax.spines['top'].set_color('none')     # Hide top axis line
        ax.spines['right'].set_color('none')   # Hide right axis line
        ax.set_yticks([]) # Hide standard Y-axis ticks

        # -- Axis Labels --
        # Y-axis label with LaTeX
        ax.set_ylabel(r'Correlations with $\pi_Z^{A+}$', fontsize=16, labelpad=15)
        # Rotate y-axis label
        ax.yaxis.label.set_rotation(90)

        # X-axis labels (Concepts) - Manual placement to match image
        # They are rotated and placed above the baseline.
        max_corr = max(abs(c) for c in correlations)
        for i, (concept, corr) in enumerate(zip(concepts, correlations)):
            # Calculate vertical position based on bar height
            if corr >= 0:
                y_text_pos = corr + 0.03 * max_corr
            else:
                y_text_pos = 0.03 * max_corr # Place above baseline for negative bars
        
            ax.text(i, y_text_pos, concept, rotation=45, ha='left', va='bottom', fontsize=12)

        # -- Title --
        ax.set_title("Highest concept loadings on CogPC 2", fontsize=18, fontweight='bold', pad=30)

        # 6. Fine-tuning visual elements
        # Set y-limits with some padding
        ax.set_ylim(-max_corr * 1.15, max_corr * 1.3) # Extra space at top for labels
        # Remove grid
        ax.grid(False)

        # Save or display the plot
        plt.tight_layout()
        # plt.savefig("concept_loadings_recreation.png", dpi=300) # Save as image
        plt.show() # Display the plot

    return (plot_original_concept_loadings,)


@app.cell
def _(pickle):
    with open("./top_10_concepts_correlations_pc1.pkl", "rb") as f:
        concept_loadings_cogpc1 = pickle.load(f)

    with open("./top_10_concepts_correlations_pc2.pkl", "rb") as f:
        concept_loadings_cogpc2 = pickle.load(f)
    return (concept_loadings_cogpc1,)


@app.cell
def _(concept_loadings_cogpc1, plot_original_concept_loadings):
    # --- Run the function to create the figure ---
    plot_original_concept_loadings(concept_loadings_cogpc1)
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
