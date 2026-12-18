import os
os.environ["QT_QPA_PLATFORM"] = "xcb"
from collections import defaultdict
from typing import Optional
import csv
import math
import random
import matplotlib.pyplot as plt
from entity import *

END_TICK = 5000
NUM_DRIVERS = 200
MAX_X = 50
MAX_Y = 50
PEAK_POISSON_LAMBDA = 10
ANALYSIS_SEED = 42

def calculate_distance(location1=(0, 0), location2=(0, 0)) -> float:
    x1, y1 = location1
    x2, y2 = location2
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

def findDriverClosest(gp: dict, customer: dict, drivers: dict) -> tuple:
    closest_driver = None
    closest_pickup_distance = math.inf

    for driver in drivers.values():
        if driver["status"] == 0:
            pickup_distance = calculate_distance(
                driver["location"], customer["pickup_location"]
            )
            if pickup_distance < closest_pickup_distance:
                closest_driver = driver
                closest_pickup_distance = pickup_distance

    if closest_driver is None:
        return None, 0, 0

    pickup_time = math.ceil(closest_pickup_distance/closest_driver["speed"])
    dropoff_time = math.ceil(
        calculate_distance(
            customer["pickup_location"], customer["dropoff_location"]
        ) /closest_driver["speed"]
    )
    return closest_driver, pickup_time, dropoff_time


def findDriverIdlest(gp: dict, customer: dict, drivers: dict) -> tuple:
    idlest_driver = None
    longest_idle_time = -1

    for driver in drivers.values():
        if driver["status"] == 0 and driver["current_idle_time"] > longest_idle_time:
            idlest_driver = driver
            longest_idle_time = driver["current_idle_time"]

    if idlest_driver is None:
        return None, 0, 0

    pickup_time = math.ceil(
        calculate_distance(idlest_driver["location"], customer["pickup_location"]) / idlest_driver["speed"]
    )
    dropoff_time = math.ceil(
        calculate_distance(customer["pickup_location"], customer["dropoff_location"]) / idlest_driver["speed"]
    )
    return idlest_driver, pickup_time, dropoff_time

def findDriverQuickest(gp: dict, customer: dict, drivers: dict) -> tuple:
    quickest_driver = None
    shortest_time = math.inf

    for driver in drivers.values():
        if driver["status"] == 0:
            total_time = calculate_distance(driver["location"], customer["pickup_location"]) / driver["speed"]
            if total_time < shortest_time:
                quickest_driver = driver
                shortest_time = total_time

    if quickest_driver is None:
        return None, 0, 0

    pickup_time = math.ceil(
        calculate_distance(quickest_driver["location"], customer["pickup_location"]) / quickest_driver["speed"]
    )
    dropoff_time = math.ceil(
        calculate_distance(customer["pickup_location"], customer["dropoff_location"]) / quickest_driver["speed"]
    )
    return quickest_driver, pickup_time, dropoff_time

def findDriverBasedOnGP(gp: dict, customer: dict, drivers: dict) -> tuple:
    available_drivers = [
        driver for driver in drivers.values()
        if driver["status"] == 0
    ]

    if not available_drivers:
        return None, 0, 0

    compiled_expression = gp["compiled_expression"]
    num_available_drivers = len(available_drivers)

    def gp_score(driver):
        current_idle_time = driver["current_idle_time"]

        # Evaluate the evolved GP expression.
        score = compiled_expression(
            customer["pickup_location"][0], 
            customer["pickup_location"][1], 
            driver["location"][0], 
            driver["location"][1], 
            current_idle_time, 
            calculate_distance(driver["location"], customer["pickup_location"]),
            driver["speed"],
            customer["waiting_time"],
            num_available_drivers
        )

        # Protect against invalid numerical results.
        if not math.isfinite(score):
            return math.inf

        return score


    selected_driver = min(
        available_drivers, 
        key=lambda driver: gp_score(driver)
    )

    pickup_time = math.ceil(
        calculate_distance(
            selected_driver["location"],
            customer["pickup_location"]
        ) / selected_driver["speed"]
    )

    dropoff_time = math.ceil(
        calculate_distance(
            customer["pickup_location"],
            customer["dropoff_location"]
        ) / selected_driver["speed"]
    )

    return selected_driver, pickup_time, dropoff_time


def run_simulation(
    end_tick: int,
    num_drivers: int,
    max_x: int = 99,
    max_y: int = 99,
    gp: Optional[dict] = None,
    seed: Optional[int] = None,
    peak_poisson_lambda: float = 10,
) -> tuple:

    if seed is not None:
        random.seed(seed)

    drivers = create_multiple_drivers(num_drivers, max_x=max_x, max_y=max_y)
    customer_factory = lambda poisson_lambda: create_customers(max_x, max_y, poisson_lambda)
    if gp is not None:
        find_driver = findDriverBasedOnGP
    else:
        raise ValueError(f"Invalid configuration: GP configuration is required for this simulation.")

    active_drivers = defaultdict(list)
    queue_customers = []
    sum_squared_waiting_time = 0
    total_customer = 0

    for tick in range(end_tick):
        if end_tick <= 1:
            poisson_lambda = 0
        else:
            poisson_lambda = peak_poisson_lambda * math.sin(
                math.pi * tick / (end_tick - 1)
            )

        for driver_id in active_drivers.pop(tick, []):
            if driver_id in drivers:
                drivers[driver_id]["status"] = 0

        new_customers = list(customer_factory(poisson_lambda))
        total_customer += len(new_customers)
        queue_customers.extend(new_customers)

        pending_customers = []
        for i, customer in enumerate(queue_customers):
            driver, pickup_time, dropoff_time = find_driver(gp, customer, drivers)

            if driver is not None:
                sum_squared_waiting_time += (pickup_time + customer["waiting_time"]) ** 2
                finish_tick = tick + (pickup_time + dropoff_time)
                active_drivers[finish_tick].append(driver["id"])
                driver["status"] = 1
                driver["sum_squared_idle_time"] += driver["current_idle_time"] ** 2
                driver["current_idle_time"] = 0
                driver["location"] = customer["dropoff_location"]
            else:
                for remaining_customer in queue_customers[i:]:
                    remaining_customer["waiting_time"] += 1
                    pending_customers.append(remaining_customer)
                break  # Stop processing further customers if no driver is available

        queue_customers = pending_customers


        for driver in drivers.values():
            if driver["status"] == 0:
                driver["current_idle_time"] += 1

    return sum_squared_waiting_time, total_customer, drivers

def run_simulation_analyze(
    end_tick: int,
    num_drivers: int,
    max_x: int = 99,
    max_y: int = 99,
    gp: Optional[dict] = None,
    seed: Optional[int] = None,
    dispatch_method: str = "closest",
    peak_poisson_lambda: float = 10,
) -> tuple:

    if seed is not None:
        random.seed(seed)

    drivers = create_multiple_drivers_analyze(num_drivers, max_x=max_x, max_y=max_y)
    customer_factory = lambda poisson_lambda: create_customers(max_x, max_y, poisson_lambda)
    if gp is not None:
        find_driver = findDriverBasedOnGP
        dispatch_method = "gp"
    elif dispatch_method == "closest":
        find_driver = findDriverClosest
    elif dispatch_method == "idlest":
        find_driver = findDriverIdlest
    elif dispatch_method == "quickest":
        find_driver = findDriverQuickest
    else:
        raise ValueError(f"Unknown dispatch method: {dispatch_method}")

    print(f"===========================")
    print(f"Running simulation with {num_drivers} drivers, end_tick={end_tick}, max_x={max_x}, max_y={max_y}, dispatch_method={dispatch_method}, peak_poisson_lambda={peak_poisson_lambda}, seed={seed}")
        

    active_drivers = defaultdict(list)
    queue_customers = []
    finished_customers = []

    # For arrival curve
    customer_arrivals = []

    # Track available drivers over time for visualization
    available_drivers_over_time = []

    for tick in range(end_tick):
        if end_tick <= 1:
            poisson_lambda = 0
        else:
            poisson_lambda = peak_poisson_lambda * math.sin(
                math.pi * tick / (end_tick - 1)
            )

        for driver_id in active_drivers.pop(tick, []):
            if driver_id in drivers:
                drivers[driver_id]["status"] = 0

        new_customers = list(customer_factory(poisson_lambda))
        queue_customers.extend(new_customers)
        available_drivers_over_time.append(sum(1 for driver in drivers.values() if driver["status"] == 0))

        # Track customer arrivals for the arrival curve
        customer_arrivals.append(len(new_customers))

        pending_customers = []
        for i, customer in enumerate(queue_customers):
            driver, pickup_time, dropoff_time = find_driver(gp, customer, drivers)

            if driver is not None:
                customer["waiting_time"] += pickup_time
                finish_tick = tick + (pickup_time + dropoff_time)
                active_drivers[finish_tick].append(driver["id"])
                driver["status"] = 1
                driver["sum_squared_idle_time"] += driver["current_idle_time"] ** 2
                driver["idle_times"].append(driver["current_idle_time"])
                driver["current_idle_time"] = 0
                driver["location"] = customer["dropoff_location"]
                finished_customers.append(customer)
            else:
                for remaining_customer in queue_customers[i:]:
                    remaining_customer["waiting_time"] += 1
                    pending_customers.append(remaining_customer)
                break  # Stop processing further customers if no driver is available

        queue_customers = pending_customers

        for driver in drivers.values():
            if driver["status"] == 0:
                driver["current_idle_time"] += 1

    # For Example Graphs
    new_customers = list(customer_factory(15))
    drivers_example = create_multiple_drivers_example(
        40, max_x=max_x, max_y=max_y
    )

    map_driver_customer = {}

    for customer in new_customers:
        driver, pickup_time, dropoff_time = find_driver(
            gp, customer, drivers_example
        )
        if driver is not None:
            driver["status"] = 1
            map_driver_customer[driver["id"]] = {
                "driver": driver,
                "customer": customer
            }

    # Plot driver and customer locations
    fig, ax = plt.subplots(figsize=(12, 8))

    # Draw assignment lines
    for assignment in map_driver_customer.values():
        driver = assignment["driver"]
        customer = assignment["customer"]

        plt.plot(
            [driver["location"][0], customer["pickup_location"][0]],
            [driver["location"][1], customer["pickup_location"][1]],
            color="gray",
            linestyle="--",
            linewidth=1,
            alpha=0.7,
        )
    # Plot drivers
    for driver in drivers_example.values():
        x, y = driver["location"]

        ax.scatter(
            x, y,
            s=50,
            marker="s",
            color="red",
            label="Drivers" if driver["id"] == 1 else "",
            zorder=3
        )

        ax.annotate(
            f"Idle: {driver['current_idle_time']}\nSpeed: {driver['speed']:.2f}",
            xy=(x, y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=5,
            color="black",
            ha="left",
            va="bottom",
            annotation_clip=False,
            zorder=10
        )

    # Plot customers
    plt.scatter(
        [customer["pickup_location"][0] for customer in new_customers],
        [customer["pickup_location"][1] for customer in new_customers],
        s=30,
        marker="o",
        label="Customers",
    )

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.xlim(-5, max_x + 5)
    plt.ylim(-5, max_y + 5)
    plt.title("Driver and Customer Locations")
    plt.legend()
    plt.grid()

    plt.savefig(
        f"graph/example_random={seed if seed is not None else 'none'}_method={dispatch_method}.png"
    )

    # Plot the arrival curve
    plt.figure(figsize=(10, 5))
    plt.plot(range(end_tick), customer_arrivals, linestyle="none", marker=".", label="New Customers", color="blue")
    plt.xlabel("Tick")
    plt.ylabel("Number of New Customers")
    plt.title("Customer Arrival Curve")
    plt.legend()
    plt.grid()
    plt.savefig(f"graph/arrival_curve_with_peak={peak_poisson_lambda}_random={seed if seed is not None else 'none'}.png")

    # Plot customer pickup and dropoff locations
    plt.figure(figsize=(10, 5))
    plt.scatter(
        [customer["pickup_location"][0] for customer in finished_customers],
        [customer["pickup_location"][1] for customer in finished_customers],
        s=10,
        alpha=0.5,
        label="Pickup locations",
    )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.xlim(-5, max_x+5)
    plt.ylim(-5, max_y+5)
    plt.title("Customer Pickup and Dropoff Locations")
    plt.legend()
    plt.grid()
    plt.savefig(f"graph/customer_pickup_locations_random={seed if seed is not None else 'none'}.png")

    plt.figure(figsize=(10, 5))
    plt.scatter(
        [customer["dropoff_location"][0] for customer in finished_customers],
        [customer["dropoff_location"][1] for customer in finished_customers],
        s=10,
        alpha=0.5,
        label="Dropoff locations",
    )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.xlim(-5, max_x+5)
    plt.ylim(-5, max_y+5)
    plt.title("Customer Pickup and Dropoff Locations")
    plt.legend()
    plt.grid()
    plt.savefig(f"graph/customer_dropoff_locations_random={seed if seed is not None else 'none'}.png")

    # Plot customer pickup and dropoff locations
    plt.figure(figsize=(10, 5))
    plt.scatter(
        [customer["pickup_location"][0] for customer in finished_customers],
        [customer["pickup_location"][1] for customer in finished_customers],
        s=10,
        alpha=0.5,
        label="Pickup locations",
    )


    plt.scatter(
        [customer["dropoff_location"][0] for customer in finished_customers],
        [customer["dropoff_location"][1] for customer in finished_customers],
        s=10,
        alpha=0.5,
        label="Dropoff locations",
    )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.xlim(-5, max_x+5)
    plt.ylim(-5, max_y+5)
    plt.title("Customer Pickup and Dropoff Locations")
    plt.legend()
    plt.grid()
    plt.savefig(f"graph/customer_locations_random={seed if seed is not None else 'none'}.png")

    # Plot available drivers over time
    plt.figure(figsize=(10, 5))
    plt.plot(range(end_tick), available_drivers_over_time, label="Available Drivers", color="green")
    plt.xlabel("Tick")
    plt.ylabel("Number of Available Drivers")
    plt.title(f"Available Drivers Over Time ({dispatch_method} dispatch method)")
    plt.legend()
    plt.grid()
    plt.savefig(f"graph/available_drivers_over_time_random={seed if seed is not None else 'none'}_method={dispatch_method}.png")

    return available_drivers_over_time,finished_customers, drivers


if __name__ == "__main__":
    available_drivers_over_time, customers, drivers = run_simulation_analyze(
        END_TICK, NUM_DRIVERS, max_x=MAX_X, max_y=MAX_Y, seed=RANDOM_SEED, dispatch_method="closest", peak_poisson_lambda=PEAK_POISSON_LAMBDA
    )
    average_waiting_time_closest = sum(customer["waiting_time"] for customer in customers) / len(customers) if customers else 0
    average_idle_time_closest = (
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
    average_total_idle_time_closest = (
        sum(sum(driver["idle_times"]) for driver in drivers.values()) / len(drivers)
        if drivers else 0
    )
    average_available_drivers_closest = sum(available_drivers_over_time) / len(available_drivers_over_time) if available_drivers_over_time else 0
    root_mean_square_waiting_time_closest = math.sqrt(sum(customer["waiting_time"] ** 2 for customer in customers) / len(customers)) if customers else 0
    root_mean_square_idle_time_closest = math.sqrt(sum(driver["sum_squared_idle_time"] for driver in drivers.values()) / len(drivers)) if drivers else 0
    max_waiting_time_closest = max(customer["waiting_time"] for customer in customers) if customers else 0
    max_idle_time_closest = max(max(driver["idle_times"]) if driver["idle_times"] else 0 for driver in drivers.values()) if drivers else 0
    max_total_idle_time_closest = max(sum(driver["idle_times"]) for driver in drivers.values()) if drivers else 0
    fitness_closest = root_mean_square_waiting_time_closest + root_mean_square_idle_time_closest / 10
    print("Average available drivers:", average_available_drivers_closest)
    print("Average waiting time:", average_waiting_time_closest)
    print("Average idle time:", average_idle_time_closest)
    print("Average total idle time:", average_total_idle_time_closest)
    print("Root mean square waiting time:", root_mean_square_waiting_time_closest)
    print("Root mean square idle time:", root_mean_square_idle_time_closest)
    print("Max waiting time:", max_waiting_time_closest)
    print("Max idle time:", max_idle_time_closest)
    print("Max total idle time:", max_total_idle_time_closest)
    print("Fitness :", fitness_closest)

    available_drivers_over_time, customers, drivers = run_simulation_analyze(
        END_TICK, NUM_DRIVERS, max_x=MAX_X, max_y=MAX_Y, seed=RANDOM_SEED, dispatch_method="idlest", peak_poisson_lambda=PEAK_POISSON_LAMBDA
    )
    average_waiting_time_idlest = sum(customer["waiting_time"] for customer in customers) / len(customers) if customers else 0
    average_idle_time_idlest = (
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
    average_total_idle_time_idlest = (
        sum(sum(driver["idle_times"]) for driver in drivers.values()) / len(drivers)
        if drivers else 0
    )
    average_available_drivers_idlest = sum(available_drivers_over_time) / len(available_drivers_over_time) if available_drivers_over_time else 0
    root_mean_square_waiting_time_idlest = math.sqrt(sum(customer["waiting_time"] ** 2 for customer in customers) / len(customers)) if customers else 0
    root_mean_square_idle_time_idlest = math.sqrt(sum(driver["sum_squared_idle_time"] for driver in drivers.values()) / len(drivers)) if drivers else 0
    max_waiting_time_idlest = max(customer["waiting_time"] for customer in customers) if customers else 0
    max_idle_time_idlest = max(max(driver["idle_times"]) if driver["idle_times"] else 0 for driver in drivers.values()) if drivers else 0
    max_total_idle_time_idlest = max(sum(driver["idle_times"]) for driver in drivers.values()) if drivers else 0
    fitness_idlest = root_mean_square_waiting_time_idlest + root_mean_square_idle_time_idlest / 10
    print("Average available drivers:", average_available_drivers_idlest)
    print("Average waiting time:", average_waiting_time_idlest)
    print("Average idle time:", average_idle_time_idlest)
    print("Average total idle time:", average_total_idle_time_idlest)
    print("Root mean square waiting time:", root_mean_square_waiting_time_idlest)
    print("Root mean square idle time:", root_mean_square_idle_time_idlest)
    print("Max waiting time:", max_waiting_time_idlest)
    print("Max idle time:", max_idle_time_idlest)
    print("Max total idle time:", max_total_idle_time_idlest)
    print("Fitness :", fitness_idlest)
    csv_filename = f"result_sim_{END_TICK}_{NUM_DRIVERS}_{MAX_X}_{MAX_Y}.csv"

    available_drivers_over_time, customers, drivers = run_simulation_analyze(
        END_TICK, NUM_DRIVERS, max_x=MAX_X, max_y=MAX_Y, seed=RANDOM_SEED, dispatch_method="quickest", peak_poisson_lambda=PEAK_POISSON_LAMBDA
    )
    average_waiting_time_quickest = sum(customer["waiting_time"] for customer in customers) / len(customers) if customers else 0
    average_idle_time_quickest = (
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
    average_total_idle_time_quickest = (
        sum(sum(driver["idle_times"]) for driver in drivers.values()) / len(drivers)
        if drivers else 0
    )
    average_available_drivers_quickest = sum(available_drivers_over_time) / len(available_drivers_over_time) if available_drivers_over_time else 0
    root_mean_square_waiting_time_quickest = math.sqrt(sum(customer["waiting_time"] ** 2 for customer in customers) / len(customers)) if customers else 0
    root_mean_square_idle_time_quickest = math.sqrt(sum(driver["sum_squared_idle_time"] for driver in drivers.values()) / len(drivers)) if drivers else 0
    max_waiting_time_quickest = max(customer["waiting_time"] for customer in customers) if customers else 0
    max_idle_time_quickest = max(max(driver["idle_times"]) if driver["idle_times"] else 0 for driver in drivers.values()) if drivers else 0
    max_total_idle_time_quickest = max(sum(driver["idle_times"]) for driver in drivers.values()) if drivers else 0
    fitness_quickest = root_mean_square_waiting_time_quickest + root_mean_square_idle_time_quickest / 10
    print("Average available drivers:", average_available_drivers_quickest)
    print("Average waiting time:", average_waiting_time_quickest)
    print("Average idle time:", average_idle_time_quickest)
    print("Average total idle time:", average_total_idle_time_quickest)
    print("Root mean square waiting time:", root_mean_square_waiting_time_quickest)
    print("Root mean square idle time:", root_mean_square_idle_time_quickest)
    print("Max waiting time:", max_waiting_time_quickest)
    print("Max idle time:", max_idle_time_quickest)
    print("Max total idle time:", max_total_idle_time_quickest)
    print("Fitness :", fitness_quickest)
    csv_filename = f"result_sim_{END_TICK}_{NUM_DRIVERS}_{MAX_X}_{MAX_Y}.csv"


    with open(csv_filename, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["dispatch_method", "closest", "idlest", "quickest"])
        writer.writerow(["Average available drivers", average_available_drivers_closest, average_available_drivers_idlest, average_available_drivers_quickest])
        writer.writerow(["Average waiting time", average_waiting_time_closest, average_waiting_time_idlest, average_waiting_time_quickest])
        writer.writerow(["Average idle time", average_idle_time_closest, average_idle_time_idlest, average_idle_time_quickest])
        writer.writerow(["Average total idle time", average_total_idle_time_closest, average_total_idle_time_idlest, average_total_idle_time_quickest])
        writer.writerow(["Root mean square waiting time", root_mean_square_waiting_time_closest, root_mean_square_waiting_time_idlest, root_mean_square_waiting_time_quickest])
        writer.writerow(["Root mean square idle time",  root_mean_square_idle_time_closest, root_mean_square_idle_time_idlest, root_mean_square_idle_time_quickest])
        writer.writerow(["Max waiting time", max_waiting_time_closest, max_waiting_time_idlest, max_waiting_time_quickest])
        writer.writerow(["Max idle time", max_idle_time_closest, max_idle_time_idlest, max_idle_time_quickest])
        writer.writerow(["Max total idle time", max_total_idle_time_closest, max_total_idle_time_idlest, max_total_idle_time_quickest])
        writer.writerow(["Fitness", fitness_closest, fitness_idlest, fitness_quickest])