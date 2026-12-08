import operator
import random
import math
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from deap import algorithms, base, creator, gp, tools
from simulation import run_simulation


def protected_div(left, right):
    return left / right if abs(right) > 1e-6 else 1.0


def random_ephemeral():
    return random.uniform(-5, 5)


pset = gp.PrimitiveSet("MAIN", 2)
pset.renameArguments(ARG0="distance")
pset.renameArguments(ARG1="idletime")
pset.addPrimitive(operator.add, 2)
pset.addPrimitive(operator.sub, 2)
pset.addPrimitive(operator.mul, 2)
pset.addPrimitive(protected_div, 2)
pset.addPrimitive(operator.neg, 1)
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
SEED = 5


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

    normalized_waiting_time = average_waiting_time / 50
    normalized_idle_time = root_mean_square_idle_time / 50 
    normalized_waiting_time = max(0.0, min(1.0, normalized_waiting_time))
    normalized_idle_time = max(0.0, min(1.0, normalized_idle_time))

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
    max_=2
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
        max_value=17
    )
)

toolbox.decorate(
    "mutate",
    gp.staticLimit(
        key=operator.attrgetter("height"),
        max_value=17
    )
)


if __name__ == "__main__":

    random.seed(SEED)

    population = toolbox.population(n=50)
    hall_of_fame = tools.HallOfFame(1)

    stats = tools.Statistics(
        lambda ind: ind.fitness.values[0]
    )

    stats.register("avg", lambda values: sum(values) / len(values))
    stats.register("min", min)
    stats.register("max", max)

    population, logbook = algorithms.eaSimple(
        population,
        toolbox,
        cxpb=0.5,
        mutpb=0.2,
        ngen=20,
        stats=stats,
        halloffame=hall_of_fame,
        verbose=True,
    )

    # Extract statistics.
    generations = logbook.select("gen")
    average_fitness = logbook.select("avg")
    minimum_fitness = logbook.select("min")

    # Debug: check extracted data.
    print("Generations:", generations)
    print("Average fitness:", average_fitness)
    print("Minimum fitness:", minimum_fitness)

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

    plt.savefig("fitness.png")

    print("\nBest individual:", hall_of_fame[0])
    print("Best fitness:", hall_of_fame[0].fitness.values[0])

    # Run the simulation once more using the best GP individual.
    best_expression = toolbox.compile(expr=hall_of_fame[0])
    gp_config = {
        "expression": str(hall_of_fame[0]),
        "compiled_expression": best_expression,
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
    print("Best GP simulation average waiting time:", average_waiting_time)
    print("Best GP simulation root mean square idle time:", root_mean_square_idle_time)