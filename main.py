"""
=============================================================================
Engineering Data Systems Pipeline — AIP-01: Inference Latency Spike Analysis
Course: Computer Programming 1 | Academic Year: 2026
Student: Marc Jorge C. Dagook | ID: 25-0518
Dataset: LLM Benchmark Performance 2024 (Kaggle)
File Used: llm_benchmark_performance_2024.csv (renamed to dataset_original.csv)
Unique Filter: is_open_source == False (proprietary/closed-source models only)
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)


class InferenceLatencyPipeline:
    """
    OOP Pipeline for AIP-01: Inference Latency Spike Analysis.
    5 Modules: ingest_data, clean_data, analyze_data,
               visualize_static, visualize_animated
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.raw_df   = None
        self.clean_df = None
        self.stats    = {}
        print("=" * 65)
        print("  AIP-01 Inference Latency Spike Analysis Pipeline")
        print("  Student: Marc Jorge C. Dagook | ID: 25-0518")
        print("=" * 65)

    # =========================================================================
    # MODULE 1: DATA INGESTION
    # =========================================================================
    def ingest_data(self):
        print("\n[1/5] INGESTING DATA...")
        try:
            df = pd.read_csv(self.filepath)
            print(f"  Loaded {len(df):,} total records.")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"File not found: {self.filepath}\n"
                "Make sure dataset_original.csv is inside the data/ folder."
            )
        except Exception as e:
            raise RuntimeError(f"Could not load file: {e}")

        # UNIQUE FILTER (Dagook 25-0518):
        # Keep only rows where is_open_source == False
        # These are proprietary/closed-source commercial LLM models
        try:
            df["is_open_source"] = df["is_open_source"].astype(str).str.strip().str.lower()
            self.raw_df = df[df["is_open_source"] == "false"].reset_index(drop=True)
            print(f"  Unique Filter: is_open_source == False (proprietary models only)")
            print(f"  Records after filter: {len(self.raw_df):,}")
        except Exception as e:
            raise RuntimeError(f"Filter failed: {e}")

        self.raw_df.to_csv("data/dataset_original.csv", index=False)
        print("  Saved to data/dataset_original.csv")
        return self.raw_df

    # =========================================================================
    # MODULE 2: DATA CLEANING
    # =========================================================================
    def clean_data(self):
        print("\n[2/5] CLEANING DATA...")
        df = self.raw_df.copy()

        try:
            before = len(df)
            df.drop_duplicates(inplace=True)
            print(f"  Duplicates removed: {before - len(df)}")

            key_cols = [
                "model_name", "provider", "benchmark_name",
                "score", "avg_latency_ms", "cost_per_1k_tokens",
                "parameter_size_B", "context_window"
            ]
            key_cols = [c for c in key_cols if c in df.columns]
            df = df[key_cols].copy()

            numeric_cols = ["score", "avg_latency_ms", "cost_per_1k_tokens",
                            "parameter_size_B", "context_window"]
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            before_null = len(df)
            df.dropna(subset=["score", "avg_latency_ms", "cost_per_1k_tokens"], inplace=True)
            df.reset_index(drop=True, inplace=True)
            print(f"  Null rows removed: {before_null - len(df)}")
            print(f"  Clean records remaining: {len(df):,}")

        except Exception as e:
            raise RuntimeError(f"Cleaning failed: {e}")

        # Latency Spike Score = latency normalized relative to cost efficiency
        # Higher score = model is slow for what you pay for
        df["latency_spike_index"] = (
            df["avg_latency_ms"] / (df["cost_per_1k_tokens"].replace(0, np.nan) + 1e-6)
        )
        df["latency_spike_index"] = df["latency_spike_index"].fillna(0)

        self.clean_df = df
        self.clean_df.to_csv("data/dataset_cleaned.csv", index=False)
        print("  Saved to data/dataset_cleaned.csv")
        return self.clean_df

    # =========================================================================
    # MODULE 3: STATISTICAL ANALYSIS (NumPy)
    # =========================================================================
    def analyze_data(self):
        print("\n[3/5] PERFORMING STATISTICAL ANALYSIS...")
        df = self.clean_df
        stats = {}

        try:
            target_cols = ["avg_latency_ms", "score", "cost_per_1k_tokens",
                           "parameter_size_B", "latency_spike_index"]
            target_cols = [c for c in target_cols if c in df.columns]

            # Descriptive Statistics
            desc = {}
            for col in target_cols:
                arr = np.array(df[col].dropna())
                desc[col] = {
                    "mean"    : np.mean(arr),
                    "median"  : np.median(arr),
                    "std"     : np.std(arr, ddof=1),
                    "variance": np.var(arr, ddof=1),
                    "min"     : np.min(arr),
                    "max"     : np.max(arr),
                }
            stats["descriptive"] = desc

            # Skewness (Fisher-Pearson adjusted)
            def skewness(arr):
                n = len(arr)
                m = np.mean(arr)
                s = np.std(arr, ddof=1)
                if s == 0:
                    return 0.0
                return (n / ((n - 1) * (n - 2))) * np.sum(((arr - m) / s) ** 3)

            stats["skewness"] = {
                col: skewness(np.array(df[col].dropna())) for col in target_cols
            }

            # Outlier Detection (IQR)
            outliers = {}
            for col in target_cols:
                arr = np.array(df[col].dropna())
                Q1  = np.percentile(arr, 25)
                Q3  = np.percentile(arr, 75)
                IQR = Q3 - Q1
                low = Q1 - 1.5 * IQR
                up  = Q3 + 1.5 * IQR
                outliers[col] = {
                    "Q1": Q1, "Q3": Q3, "IQR": IQR,
                    "lower_fence": low, "upper_fence": up,
                    "n_outliers": int(np.sum((arr < low) | (arr > up)))
                }
            stats["outliers"] = outliers

            # Pearson Correlation (use numeric cols only)
            numeric_target = [c for c in target_cols if c != "model_name"]
            clean_num = df[numeric_target].dropna()
            corr_matrix = np.corrcoef(clean_num.values.T)
            stats["correlation_matrix"] = corr_matrix
            stats["correlation_cols"]   = numeric_target

            # Comparative Group Analysis:
            # High Latency vs Low Latency (split at median avg_latency_ms)
            lat_arr     = np.array(df["avg_latency_ms"])
            median_lat  = np.median(lat_arr)
            group_low   = df[df["avg_latency_ms"] <= median_lat]
            group_high  = df[df["avg_latency_ms"] >  median_lat]

            comp = {}
            for col in ["score", "cost_per_1k_tokens", "parameter_size_B"]:
                if col not in df.columns:
                    continue
                comp[col] = {
                    "low_lat_mean" : np.mean(np.array(group_low[col].dropna())),
                    "high_lat_mean": np.mean(np.array(group_high[col].dropna())),
                    "low_lat_std"  : np.std(np.array(group_low[col].dropna()),  ddof=1),
                    "high_lat_std" : np.std(np.array(group_high[col].dropna()), ddof=1),
                }
            stats["comparative"] = comp
            stats["median_lat"]  = median_lat

        except Exception as e:
            raise RuntimeError(f"Analysis failed: {e}")

        self.stats = stats
        self._print_summary()
        return stats

    def _print_summary(self):
        print("\n  ── DESCRIPTIVE STATISTICS ───────────────────────────────────")
        for col, vals in self.stats["descriptive"].items():
            print(f"  {col:<28}  mean={vals['mean']:.4f}  "
                  f"std={vals['std']:.4f}  var={vals['variance']:.4f}")
        print("\n  ── SKEWNESS ─────────────────────────────────────────────────")
        for col, val in self.stats["skewness"].items():
            print(f"  {col:<28}  skew={val:.4f}")
        print("\n  ── OUTLIER DETECTION (IQR) ──────────────────────────────────")
        for col, vals in self.stats["outliers"].items():
            print(f"  {col:<28}  IQR={vals['IQR']:.2f}  "
                  f"outliers={vals['n_outliers']}")
        print("\n  ── COMPARATIVE: LOW vs HIGH LATENCY GROUP ───────────────────")
        for col, vals in self.stats["comparative"].items():
            print(f"  {col:<28}  "
                  f"Low Lat Mean={vals['low_lat_mean']:.3f}  "
                  f"High Lat Mean={vals['high_lat_mean']:.3f}")

    # =========================================================================
    # MODULE 4: STATIC VISUALIZATIONS (3 plots)
    # =========================================================================
    def visualize_static(self):
        print("\n[4/5] GENERATING STATIC VISUALIZATIONS...")
        df  = self.clean_df
        BG  = "#0d1117"
        PAN = "#161b22"
        C1  = "#58a6ff"
        C2  = "#f78166"
        C3  = "#3fb950"
        TXT = "#e6edf3"
        BDR = "#30363d"

        def style_ax(ax, fig):
            fig.patch.set_facecolor(BG)
            ax.set_facecolor(PAN)
            ax.tick_params(colors=TXT)
            for spine in ax.spines.values():
                spine.set_edgecolor(BDR)

        # Plot 1: Histogram of avg_latency_ms
        fig1, ax1 = plt.subplots(figsize=(10, 5))
        style_ax(ax1, fig1)
        arr = np.array(df["avg_latency_ms"].dropna())
        ax1.hist(arr, bins=35, color=C1, edgecolor=BG, alpha=0.85)
        ax1.axvline(np.mean(arr),   color=C2, linestyle="--", linewidth=2,
                    label=f"Mean = {np.mean(arr):.2f} ms")
        ax1.axvline(np.median(arr), color=C3, linestyle=":",  linewidth=2,
                    label=f"Median = {np.median(arr):.2f} ms")
        ax1.set_title(
            "Distribution of Inference Latency (avg_latency_ms)\nDagook | 25-0518",
            color=TXT, fontsize=13, fontweight="bold"
        )
        ax1.set_xlabel("Inference Latency (ms)", color=TXT)
        ax1.set_ylabel("Frequency", color=TXT)
        ax1.legend(facecolor=PAN, labelcolor=TXT)
        plt.tight_layout()
        fig1.savefig("outputs/plot1_histogram.png", dpi=150,
                     bbox_inches="tight", facecolor=BG)
        plt.close(fig1)
        print("  Saved: outputs/plot1_histogram.png")

        # Plot 2: Boxplot — Low Latency vs High Latency Groups
        median_lat = self.stats["median_lat"]
        low_grp    = df[df["avg_latency_ms"] <= median_lat]["avg_latency_ms"].values
        high_grp   = df[df["avg_latency_ms"] >  median_lat]["avg_latency_ms"].values

        fig2, ax2 = plt.subplots(figsize=(9, 6))
        style_ax(ax2, fig2)
        bp = ax2.boxplot(
            [low_grp, high_grp],
            labels=["Low Latency Group", "High Latency Group"],
            patch_artist=True,
            medianprops=dict(color=C2, linewidth=2.5),
            whiskerprops=dict(color=TXT),
            capprops=dict(color=TXT),
            flierprops=dict(marker="o", color=C3, alpha=0.5, markersize=4)
        )
        bp["boxes"][0].set_facecolor("#1e3a5f")
        bp["boxes"][1].set_facecolor("#3b1f2b")
        for box in bp["boxes"]:
            box.set_edgecolor(C1)
        ax2.set_title(
            "Boxplot: Low Latency vs High Latency Groups\nDagook | 25-0518",
            color=TXT, fontsize=13, fontweight="bold"
        )
        ax2.set_ylabel("Inference Latency (ms)", color=TXT)
        plt.tight_layout()
        fig2.savefig("outputs/plot2_boxplot.png", dpi=150,
                     bbox_inches="tight", facecolor=BG)
        plt.close(fig2)
        print("  Saved: outputs/plot2_boxplot.png")

        # Plot 3: Pearson Correlation Heatmap
        corr_cols   = self.stats["correlation_cols"]
        corr_matrix = self.stats["correlation_matrix"]

        fig3, ax3 = plt.subplots(figsize=(9, 7))
        style_ax(ax3, fig3)
        im = ax3.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
        cbar = plt.colorbar(im, ax=ax3)
        cbar.ax.yaxis.set_tick_params(color=TXT)
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TXT)
        ax3.set_xticks(range(len(corr_cols)))
        ax3.set_yticks(range(len(corr_cols)))
        ax3.set_xticklabels(corr_cols, rotation=35, ha="right",
                             color=TXT, fontsize=8)
        ax3.set_yticklabels(corr_cols, color=TXT, fontsize=8)
        for i in range(len(corr_cols)):
            for j in range(len(corr_cols)):
                val = corr_matrix[i, j]
                ax3.text(j, i, f"{val:.2f}", ha="center", va="center",
                         color="white" if abs(val) > 0.4 else "#888", fontsize=8)
        ax3.set_title("Pearson Correlation Heatmap\nDagook | 25-0518",
                      color=TXT, fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig3.savefig("outputs/plot3_heatmap.png", dpi=150,
                     bbox_inches="tight", facecolor=BG)
        plt.close(fig3)
        print("  Saved: outputs/plot3_heatmap.png")

    # =========================================================================
    # MODULE 5: ANIMATED VISUALIZATIONS (2 animations)
    # =========================================================================
    def visualize_animated(self):
        print("\n[5/5] GENERATING ANIMATED VISUALIZATIONS...")
        df  = self.clean_df
        BG  = "#0d1117"
        PAN = "#161b22"
        C1  = "#58a6ff"
        TXT = "#e6edf3"
        BDR = "#30363d"

        # Animation 1: Rolling Mean of avg_latency_ms over records
        arr    = np.array(df["avg_latency_ms"].dropna())[:200]
        window = 15
        roll   = np.convolve(arr, np.ones(window) / window, mode="valid")
        x_raw  = np.arange(len(arr))
        x_roll = np.arange(window - 1, len(arr))

        fig_a, ax_a = plt.subplots(figsize=(11, 5))
        fig_a.patch.set_facecolor(BG)
        ax_a.set_facecolor(PAN)
        ax_a.tick_params(colors=TXT)
        for sp in ax_a.spines.values():
            sp.set_edgecolor(BDR)
        ax_a.plot(x_raw, arr, color="#30363d", linewidth=0.8,
                  alpha=0.5, label="Raw Latency")
        line_m, = ax_a.plot([], [], color=C1, linewidth=2.2,
                             label=f"Rolling Mean ({window}-window)")
        ax_a.set_xlim(0, len(arr))
        ax_a.set_ylim(max(0, arr.min() - 50), arr.max() + 50)
        ax_a.set_title(
            "Animated Rolling Mean — Inference Latency\nDagook | 25-0518",
            color=TXT, fontsize=13, fontweight="bold"
        )
        ax_a.set_xlabel("Record Index", color=TXT)
        ax_a.set_ylabel("Latency (ms)", color=TXT)
        ax_a.legend(facecolor=PAN, labelcolor=TXT)

        def init():
            line_m.set_data([], [])
            return (line_m,)

        def update(frame):
            line_m.set_data(x_roll[:frame + 1], roll[:frame + 1])
            return (line_m,)

        anim1 = animation.FuncAnimation(
            fig_a, update, frames=min(len(roll), 150),
            init_func=init, blit=True, interval=30
        )
        anim1.save("outputs/animation1_rolling_mean.gif",
                   writer="pillow", fps=25, dpi=110)
        plt.close(fig_a)
        print("  Saved: outputs/animation1_rolling_mean.gif")

        # Animation 2: Scatter — Latency vs Score (Matplotlib animated GIF)
        from matplotlib.patches import Patch
        plot_df = df[["avg_latency_ms", "score"]].dropna().reset_index(drop=True)
        lats   = plot_df["avg_latency_ms"].values
        scores = plot_df["score"].values
        n      = len(lats)
        step   = max(1, n // 60)
        colors_arr = np.where(
            lats <= self.stats["median_lat"], "#58a6ff", "#f78166"
        )

        fig_b, ax_b = plt.subplots(figsize=(10, 6))
        fig_b.patch.set_facecolor(BG)
        ax_b.set_facecolor(PAN)
        ax_b.tick_params(colors=TXT)
        for sp in ax_b.spines.values():
            sp.set_edgecolor(BDR)
        ax_b.set_xlim(lats.min() - 50, lats.max() + 50)
        ax_b.set_ylim(scores.min() - 3, scores.max() + 3)
        ax_b.set_title(
            "Animated Latency vs Benchmark Score — Cluster Analysis\nDagook | 25-0518",
            color=TXT, fontsize=13, fontweight="bold"
        )
        ax_b.set_xlabel("Inference Latency (ms)", color=TXT)
        ax_b.set_ylabel("Benchmark Score (%)", color=TXT)
        legend_elements = [
            Patch(facecolor="#58a6ff", label="Low Latency"),
            Patch(facecolor="#f78166", label="High Latency"),
        ]
        ax_b.legend(handles=legend_elements, facecolor=PAN, labelcolor=TXT)
        scat = ax_b.scatter([], [], s=40, alpha=0.75)
        frame_text = ax_b.text(0.02, 0.96, "", transform=ax_b.transAxes,
                               color=TXT, fontsize=9, va="top")

        frames_b = list(range(step, n + 1, step))
        if not frames_b or frames_b[-1] < n:
            frames_b.append(n)

        def init_b():
            scat.set_offsets(np.empty((0, 2)))
            scat.set_color([])
            frame_text.set_text("")
            return scat, frame_text

        def update_b(i):
            idx = frames_b[i]
            scat.set_offsets(np.column_stack([lats[:idx], scores[:idx]]))
            scat.set_color(colors_arr[:idx])
            frame_text.set_text(f"Records: {idx}/{n}")
            return scat, frame_text

        anim2 = animation.FuncAnimation(
            fig_b, update_b, frames=len(frames_b),
            init_func=init_b, blit=True, interval=60
        )
        anim2.save("outputs/animation2_scatter_cluster.gif",
                   writer="pillow", fps=15, dpi=110)
        plt.close(fig_b)
        print("  Saved: outputs/animation2_scatter_cluster.gif")

    # =========================================================================
    # RUN FULL PIPELINE
    # =========================================================================
    def run(self):
        self.ingest_data()
        self.clean_data()
        self.analyze_data()
        self.visualize_static()
        self.visualize_animated()
        print("\n" + "=" * 65)
        print("  PIPELINE COMPLETE — check your outputs/ folder!")
        print("=" * 65)


if __name__ == "__main__":
    pipeline = InferenceLatencyPipeline(filepath="data/dataset_original.csv")
    pipeline.run()