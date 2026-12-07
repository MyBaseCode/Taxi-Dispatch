import operator
import random
import math
import csv

import matplotlib.pyplot as plt
from deap import algorithms, base, creator, gp, tools

from simulation import run_simulation


# Protect division so GP expressions remain valid for all inputs.
def protected_div(left, right):
    return left / right if abs(right) > 1e-6 else 1.0


pset = gp.PrimitiveSet("MAIN", 2)
pset.renameArguments(ARG0="distance")
pset.renameArguments(ARG1="idletime")
pset.addPrimitive(operator.add, 2)
pset.addPrimitive(operator.sub, 2)
pset.addPrimitive(operator.mul, 2)
pset.addPrimitive(protected_div, 2)
pset.addPrimitive(operator.neg, 1)
pset.addEphemeralConstant("rand", lambda: random.uniform(-5, 5))

creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=2)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("compile", gp.compile, pset=pset)

END_TICK = 5000
NUM_DRIVERS = 90
MAX_X = 50
MAX_Y = 50
SEED = 42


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

    average_waiting_time = total_customer_waiting_time / total_customer if total_customer > 0 else 0
    root_mean_square_idle_time = math.sqrt(sum(driver["sum_squared_idle_time"] for driver in drivers.values()) / len(drivers)) if drivers else 0
    return average_waiting_time, root_mean_square_idle_time


toolbox.register("evaluate", evaluate)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("mate", gp.cxOnePoint)
toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))
toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))


if __name__ == "__main__":
    random.seed(SEED)

    population = toolbox.population(n=100)
    hall_of_fame = tools.ParetoFront()
    algorithms.eaSimple(
        population,
        toolbox,
        cxpb=0.5,
        mutpb=0.2,
        ngen=10,
        halloffame=hall_of_fame,
        verbose=True,
    )

    csv_filename = f"result_gp_{END_TICK}_{NUM_DRIVERS}_{MAX_X}_{MAX_Y}.csv"
    with open(csv_filename, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["expression", "average_waiting_time", "rms_idle_time"])
        for individual in hall_of_fame:
            writer.writerow([
                str(individual),
                individual.fitness.values[0],
                individual.fitness.values[1],
            ])
    print("Saved hall of fame to:", csv_filename)

    plt.scatter(
        [individual.fitness.values[0] for individual in hall_of_fame],
        [individual.fitness.values[1] for individual in hall_of_fame],
    )
    plt.xlabel("Average customer waiting time")
    plt.ylabel("RMS idle time")
    plt.title("Taxi Dispatch GP Pareto Front")
    plt.show()
