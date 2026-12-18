from deap import gp
from gp import run_gp, pset, toolbox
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
    hof_df = pd.read_csv("hall_of_fames.csv")

    # Find the best seed based on final generation fitness
    last_generation = min_df.columns[-1]

    best_row = min_df.loc[min_df[last_generation].idxmin()]

    best_seed = int(best_row["seed"])
    best_fitness = best_row[last_generation]

    # Retrieve the corresponding best individual
    result = hof_df.loc[
        hof_df["seed"] == best_seed,
        "best_individual"
    ].iloc[0]

    result_tree = gp.PrimitiveTree.from_string(
        result,
        pset
    )

    # Compile GP expression
    best_expression = toolbox.compile(expr=result_tree)

    gp_config = {
        "expression": str(result_tree),
        "compiled_expression": best_expression,
    }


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

    available_drivers_over_time, customers, drivers = run_simulation_analyze(
            end_tick=END_TICK,
            num_drivers=NUM_DRIVERS,
            gp=gp_config,
            max_x=MAX_X,
            max_y=MAX_Y,
            seed=ANALYSIS_SEED,
            peak_poisson_lambda=PEAK_POISSON_LAMBDA
        )
    average_waiting_time = sum(customer["waiting_time"] for customer in customers) / len(customers) if customers else 0
    average_idle_time = (
            sum(
                sum(driver["idle_times"])
                for driver in drivers.values()
            ) / sum(
                len(driver["idle_times"])
                for driver in drivers.values()
            )
            if any(driver["idle_times"] for driver in drivers.values())
            else 0
        )
    average_total_idle_time = (
        sum(sum(driver["idle_times"]) for driver in drivers.values()) / len(drivers)
        if drivers else 0
    )
    average_available_drivers = sum(available_drivers_over_time) / len(available_drivers_over_time) if available_drivers_over_time else 0
    root_mean_square_waiting_time = math.sqrt(sum(customer["waiting_time"] ** 2 for customer in customers) / len(customers)) if customers else 0
    root_mean_square_idle_time = math.sqrt(sum(driver["sum_squared_idle_time"] for driver in drivers.values()) / len(drivers)) if drivers else 0
    max_waiting_time = max(customer["waiting_time"] for customer in customers) if customers else 0
    max_idle_time = max(max(driver["idle_times"]) if driver["idle_times"] else 0 for driver in drivers.values()) if drivers else 0
    max_total_idle_time = max(sum(driver["idle_times"]) for driver in drivers.values()) if drivers else 0
    fitness = root_mean_square_waiting_time + root_mean_square_idle_time / 10
    print("Average available drivers:", average_available_drivers)
    print("Average waiting time:", average_waiting_time)
    print("Average idle time:", average_idle_time)
    print("Average total idle time:", average_total_idle_time)
    print("Root mean square waiting time:", root_mean_square_waiting_time)
    print("Root mean square idle time:", root_mean_square_idle_time)
    print("Max waiting time:", max_waiting_time)
    print("Max idle time:", max_idle_time)
    print("Max total idle time:", max_total_idle_time)
    print("Fitness :", fitness)

    csv_filename = f"result_experiment.csv"
    with open(csv_filename, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["gp_expression", gp_config["expression"]])
        writer.writerow(["Average available drivers", average_available_drivers])
        writer.writerow(["Average waiting time", average_waiting_time])
        writer.writerow(["Average idle time", average_idle_time])
        writer.writerow(["Average total idle time", average_total_idle_time])
        writer.writerow(["Root mean square waiting time", root_mean_square_waiting_time])
        writer.writerow(["Root mean square idle time", root_mean_square_idle_time])
        writer.writerow(["Max waiting time", max_waiting_time])
        writer.writerow(["Max idle time", max_idle_time])
        writer.writerow(["Max total idle time", max_total_idle_time])
        writer.writerow(["Fitness", fitness])



