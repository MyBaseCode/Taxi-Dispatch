from gp import get_toolbox, run_gp
from simulation import run_simulation_analyze
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import csv
import os
import math


MAX_RUN = 30
MAX_GEN = 30
ANALYSIS_SEED = 42
END_TICK = 5000
NUM_DRIVERS = 200
MAX_X = 50
MAX_Y = 50
PEAK_POISSON_LAMBDA = 10
if __name__ == "__main__":
    # Load existing seeds
    filename = "logbooks_min_fitness.csv"

    if os.path.isfile(filename):
        existing_seeds = set(pd.read_csv(filename)["seed"].tolist())
    else:
        existing_seeds = set()


    logbooks = []
    for run in range(MAX_RUN):
        if run in existing_seeds:
            print(f"Seed {run} already exists. Skipping...")
            continue

        print(f"Running GP experiment {run + 1}/{MAX_RUN}...")
        logbook, hall_of_fame = run_gp(seed=run, max_gen=MAX_GEN)
        logbooks.append(logbook)

        min_fitness = logbook.select("min")
        avg_fitness = logbook.select("avg")

        for filename, values in (
            ("logbooks_min_fitness.csv", min_fitness),
            ("logbooks_avg_fitness.csv", avg_fitness),
        ):
            file_exists = os.path.isfile(filename)
            with open(filename, "a", newline="") as csv_file:
                writer = csv.writer(csv_file)
                if not file_exists:
                    writer.writerow(["seed"] + [f"generation_{i}" for i in range(len(values))])
                writer.writerow([run] + values)

        filename = "hall_of_fames.csv"
        file_exists = os.path.isfile(filename)
        with open(filename, "a", newline="") as csv_file:
            writer = csv.writer(csv_file)
            if not file_exists:
                writer.writerow(["seed"] + ["best_individual"])
            writer.writerow([run] + [str(hall_of_fame[0])])


    # Read CSV files
    min_df = pd.read_csv("logbooks_min_fitness.csv")
    avg_df = pd.read_csv("logbooks_avg_fitness.csv")

    # Exclude the seed column
    all_min_fitness = min_df.drop(columns=["seed"]).to_numpy()
    all_avg_fitness = avg_df.drop(columns=["seed"]).to_numpy()

    # Calculate mean fitness for each generation
    avg_min_fitness = np.mean(all_min_fitness, axis=0)
    avg_avg_fitness = np.mean(all_avg_fitness, axis=0)

    # Maximum and minimum values
    max_min = np.max(avg_min_fitness)
    min_min = np.min(avg_min_fitness)

    max_avg = np.max(avg_avg_fitness)
    min_avg = np.min(avg_avg_fitness)

    generations = range(len(avg_min_fitness))
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Left Y-axis: Minimum fitness
    ax1.plot(generations, avg_min_fitness, color="blue",
            label="Average minimum fitness")

    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Minimum Fitness", color="blue")
    ax1.tick_params(axis="y", labelcolor="blue")

    # Right Y-axis: Average fitness
    ax2 = ax1.twinx()

    ax2.plot(generations, avg_avg_fitness, color="orange",
            label="Average average fitness")

    ax2.set_ylabel("Average Fitness", color="orange")
    ax2.tick_params(axis="y", labelcolor="orange")

    # Minimum fitness values on left
    ax1.set_yticks(sorted(set([min_min, max_min])))
    ax1.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda y, _: f"{y:.4f}")
    )

    # Average fitness values on right
    ax2.set_yticks(sorted(set([min_avg, max_avg])))
    ax2.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda y, _: f"{y:.4f}")
    )

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    plt.title("GP Fitness over Generations")
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("ExperimentResults.png")


    plt.figure()
    for i, fitness in enumerate(all_min_fitness):
        plt.plot(generations, fitness)
    plt.xlabel("Generation")
    plt.ylabel("Minimum Fitness")
    plt.title("Minimum Fitness by Run")
    plt.savefig("ExperimentResultsAllMinFitness.png")

    



