import csv
import operator
import random
import math
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from deap import algorithms, base, creator, gp, tools
from simulation import run_simulation, run_simulation_analyze


def protected_div(left, right):
    return left / right if abs(right) > 1e-6 else 1.0


def random_ephemeral():
    return random.uniform(-5, 5)

def if_then_else(compare1, compare2, out1, out2):
    return out1 if compare1 < compare2 else out2

pset = gp.PrimitiveSet("MAIN", 6)
pset.renameArguments(ARG0="custLocX")
pset.renameArguments(ARG1="custLocY")
pset.renameArguments(ARG2="drivLocX")
pset.renameArguments(ARG3="drivLocY")
pset.renameArguments(ARG4="idletime")
pset.renameArguments(ARG5="distance")
pset.addPrimitive(operator.add, 2)
pset.addPrimitive(operator.sub, 2)
pset.addPrimitive(operator.mul, 2)
pset.addPrimitive(protected_div, 2)
pset.addPrimitive(operator.neg, 1)
pset.addPrimitive(if_then_else, 4)
pset.addEphemeralConstant("rand", random_ephemeral)


# Avoid duplicate creator definitions.
if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))

if not hasattr(creator, "Individual"):
    creator.create(
        "Individual",
        gp.PrimitiveTree,
        fitness=creator.FitnessMin
    )


# Simulation configuration.
END_TICK = 5000
NUM_DRIVERS = 200
MAX_X = 50
MAX_Y = 50
SEED = 2
PEAK_POISSON_LAMBDA = 10
N_POP = 50
MAX_GEN = 20


# DEAP toolbox.
toolbox = base.Toolbox()

toolbox.register(
    "expr",
    gp.genHalfAndHalf,
    pset=pset,
    min_=1,
    max_=2
)

toolbox.register(
    "individual",
    tools.initIterate,
    creator.Individual,
    toolbox.expr
)

toolbox.register(
    "population",
    tools.initRepeat,
    list,
    toolbox.individual
)

toolbox.register("compile", gp.compile, pset=pset)


# Fitness evaluation.
def evaluate(individual):
    expression = toolbox.compile(expr=individual)
    gp_config = {
        "expression": str(individual),
        "compiled_expression": expression,
    }

    total_customer_waiting_time, total_customer, drivers = run_simulation(
        end_tick=END_TICK,
        num_drivers=NUM_DRIVERS,
        gp=gp_config,
        max_x=MAX_X,
        max_y=MAX_Y,
        seed=SEED,
    )
    average_waiting_time = (
        total_customer_waiting_time / total_customer
        if total_customer > 0 else 0
    )
    root_mean_square_idle_time = (
        math.sqrt(
            sum(
                driver["sum_squared_idle_time"]
                for driver in drivers.values()
            ) / len(drivers)
        )
        if drivers else 0
    )

    normalized_waiting_time = average_waiting_time
    normalized_idle_time = root_mean_square_idle_time / 10 

    fitness = normalized_waiting_time + normalized_idle_time
    return (fitness,)


toolbox.register("evaluate", evaluate)

toolbox.register(
    "select",
    tools.selTournament,
    tournsize=3
)

toolbox.register("mate", gp.cxOnePoint)

toolbox.register(
    "expr_mut",
    gp.genFull,
    min_=0,
    max_=3
)

toolbox.register(
    "mutate",
    gp.mutUniform,
    expr=toolbox.expr_mut,
    pset=pset
)


# Limit GP tree height.
toolbox.decorate(
    "mate",
    gp.staticLimit(
        key=operator.attrgetter("height"),
        max_value=7
    )
)

toolbox.decorate(
    "mutate",
    gp.staticLimit(
        key=operator.attrgetter("height"),
        max_value=7
    )
)


def run_gp(seed=SEED, n_pop=N_POP, max_gen=MAX_GEN, end_tick=END_TICK, num_drivers=NUM_DRIVERS, max_x=MAX_X, max_y=MAX_Y, peak_poisson_lambda=PEAK_POISSON_LAMBDA):
    def evaluate(individual):
        expression = toolbox.compile(expr=individual)
        gp_config = {
            "expression": str(individual),
            "compiled_expression": expression,
        }

        total_customer_waiting_time, total_customer, drivers = run_simulation(
            end_tick=end_tick,
            num_drivers=num_drivers,
            gp=gp_config,
            max_x=max_x,
            max_y=max_y,
            seed=seed,
        )

        average_waiting_time = (
            total_customer_waiting_time / total_customer
            if total_customer > 0 else 0
        )

        root_mean_square_idle_time = (
            math.sqrt(
                sum(
                    driver["sum_squared_idle_time"]
                    for driver in drivers.values()
                ) / len(drivers)
            )
            if drivers else 0
        )
        normalized_waiting_time = average_waiting_time
        normalized_idle_time = root_mean_square_idle_time / 10
        fitness = normalized_waiting_time + normalized_idle_time
        return (fitness,)

    toolbox.register("evaluate", evaluate)
    random.seed(seed)

    population = toolbox.population(n=n_pop)
    hall_of_fame = tools.HallOfFame(1)

    stats = tools.Statistics(
        lambda ind: ind.fitness.values[0]
    )

    stats.register("avg", lambda values: sum(values) / len(values))
    stats.register("min", min)

    population, logbook = algorithms.eaSimple(
        population,
        toolbox,
        cxpb=0.5,
        mutpb=0.2,
        ngen=max_gen,
        stats=stats,
        halloffame=hall_of_fame,
        verbose=True,
    )

    return logbook, hall_of_fame

if __name__ == "__main__":

    logbook, hall_of_fame = run_gp()

    # Extract statistics.
    generations = logbook.select("gen")
    average_fitness = logbook.select("avg")
    minimum_fitness = logbook.select("min")

    # Check that statistics exist.
    if not average_fitness:
        raise ValueError("No average fitness statistics recorded!")

    # Plot.
    plt.figure(figsize=(10, 6))

    plt.plot(generations, average_fitness, label="Average fitness")
    plt.plot(generations, minimum_fitness, label="Best fitness")

    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.title("GP Evolution Progress")
    plt.legend()
    plt.grid(True)

    plt.savefig(f"fitnessIf_{MAX_GEN}_{N_POP}.png")

    print("\nBest individual:", hall_of_fame[0])
    print("Best fitness:", hall_of_fame[0].fitness.values[0])

    # Run the simulation once more using the best GP individual.
    best_expression = toolbox.compile(expr=hall_of_fame[0])
    gp_config = {
        "expression": str(hall_of_fame[0]),
        "compiled_expression": best_expression,
    }

    available_drivers_over_time, customers, drivers = run_simulation_analyze(
        end_tick=END_TICK,
        num_drivers=NUM_DRIVERS,
        gp=gp_config,
        max_x=MAX_X,
        max_y=MAX_Y,
        seed=SEED+1,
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
    print("Average available drivers:", average_available_drivers)
    print("Average waiting time:", average_waiting_time)
    print("Average idle time:", average_idle_time)
    print("Average total idle time:", average_total_idle_time)
    print("Root mean square waiting time:", root_mean_square_waiting_time)
    print("Root mean square idle time:", root_mean_square_idle_time)
    print("Max waiting time:", max_waiting_time)
    print("Max idle time:", max_idle_time)
    print("Max total idle time:", max_total_idle_time)

    csv_filename = f"result_gpIf_{MAX_GEN}_{N_POP}_{END_TICK}_{NUM_DRIVERS}_{MAX_X}_{MAX_Y}.csv"
    with open(csv_filename, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["gp_expression", str(hall_of_fame[0])])
        writer.writerow(["Average available drivers", average_available_drivers])
        writer.writerow(["Average waiting time", average_waiting_time])
        writer.writerow(["Average idle time", average_idle_time])
        writer.writerow(["Average total idle time", average_total_idle_time])
        writer.writerow(["Root mean square waiting time", root_mean_square_waiting_time])
        writer.writerow(["Root mean square idle time", root_mean_square_idle_time])
        writer.writerow(["Max waiting time", max_waiting_time])
        writer.writerow(["Max idle time", max_idle_time])
        writer.writerow(["Max total idle time", max_total_idle_time])