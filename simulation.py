from collections import defaultdict
from typing import Optional
import csv
import math
import random
import matplotlib.pyplot as plt


def calculate_distance(location1=(0, 0), location2=(0, 0)) -> float:
    x1, y1 = location1
    x2, y2 = location2
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def create_customer(pickup_location=(0, 0), dropoff_location=(0, 0)):
    return {
        "pickup_location": pickup_location,
        "dropoff_location": dropoff_location,
    }


def create_driver(driver_id: int, location=None, max_x: int = 99, max_y: int = 99) -> dict:
    if location is None:
        location = (
                max(0, min(max_x, round(random.gauss(max_x / 2, max_x / 6)))),
                max(0, min(max_y, round(random.gauss(max_y / 2, max_y / 6)))),
            )
    return {
        "id": driver_id,
        "speed": 1,
        "status": 0,  # 0 = idle/free, 1 = occupied/busy
        "idle_time": 0,
        "sum_squared_idle_time": 0,
        "location": location,
    }


def create_multiple_drivers(count: int, start_id: int = 0, max_x: int = 99, max_y: int = 99) -> dict:
    return {start_id + i: create_driver(start_id + i, max_x=max_x, max_y=max_y) for i in range(count)}


def poisson(lam: float = 2.5) -> int:
    limit = math.exp(-lam)
    count = 0
    product = 1.0
    while product > limit:
        count += 1
        product *= random.random()
    return count - 1


def create_customers(max_x: int = 99, max_y: int = 99, lam: float = 2.5) -> list:
    return [
        create_customer(
            pickup_location=(
                max(0, min(max_x, round(random.gauss(max_x / 2, max_x / 6)))),
                max(0, min(max_y, round(random.gauss(max_y / 2, max_y / 6)))),
            ),
            dropoff_location=(
                max(0, min(max_x, round(random.gauss(max_x / 2, max_x / 6)))),
                max(0, min(max_y, round(random.gauss(max_y / 2, max_y / 6)))),
            ),
        )
        for _ in range(poisson(lam))
    ]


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
        if driver["status"] == 0 and driver["idle_time"] > longest_idle_time:
            idlest_driver = driver
            longest_idle_time = driver["idle_time"]

    if idlest_driver is None:
        return None, 0, 0

    pickup_time = math.ceil(
        calculate_distance(idlest_driver["location"], customer["pickup_location"]) / idlest_driver["speed"]
    )
    dropoff_time = math.ceil(
        calculate_distance(customer["pickup_location"], customer["dropoff_location"]) / idlest_driver["speed"]
    )
    return idlest_driver, pickup_time, dropoff_time


def findDriverBasedOnGP(gp: dict, customer: dict, drivers: dict) -> tuple:
    available_drivers = [
        driver for driver in drivers.values()
        if driver["status"] == 0
    ]

    if not available_drivers:
        return None, 0, 0

    compiled_expression = gp["compiled_expression"]

    def gp_score(driver):
        pickup_distance = calculate_distance(
            driver["location"],
            customer["pickup_location"]
        )

        idle_time = driver["idle_time"]

        # Evaluate the evolved GP expression.
        score = compiled_expression(pickup_distance, idle_time)

        # Protect against invalid numerical results.
        if not math.isfinite(score):
            return math.inf

        return score

    selected_driver = min(available_drivers, key=gp_score)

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
    dispatch_method: str = "closest",
    peak_poisson_lambda: float = 10,
) -> tuple:

    if seed is not None:
        random.seed(seed)

    drivers = create_multiple_drivers(num_drivers)
    customer_factory = lambda poisson_lambda: create_customers(max_x, max_y, poisson_lambda)
    if gp is not None:
        find_driver = findDriverBasedOnGP
    elif dispatch_method == "closest":
        find_driver = findDriverClosest
    elif dispatch_method == "idlest":
        find_driver = findDriverIdlest
    else:
        raise ValueError(f"Unknown dispatch method: {dispatch_method}")

    active_drivers = defaultdict(list)
    queue_customers = []
    total_customer_waiting_time = 0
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
        for customer in queue_customers:
            driver, pickup_time, dropoff_time = find_driver(gp, customer, drivers)

            if driver is not None:
                total_customer_waiting_time += pickup_time
                finish_tick = tick + (pickup_time + dropoff_time)
                active_drivers[finish_tick].append(driver["id"])
                driver["status"] = 1
                driver["sum_squared_idle_time"] += driver["idle_time"] ** 2
                driver["idle_time"] = 0
                driver["location"] = customer["dropoff_location"]
            else:
                pending_customers.append(customer)
                total_customer_waiting_time += 1
                break  # Stop processing further customers if no driver is available

        queue_customers = pending_customers


        for driver in drivers.values():
            if driver["status"] == 0:
                driver["idle_time"] += 1

    return total_customer_waiting_time, total_customer, drivers

def run_simulation_draw(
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

    drivers = create_multiple_drivers(num_drivers)
    customer_factory = lambda poisson_lambda: create_customers(max_x, max_y, poisson_lambda)
    if gp is not None:
        find_driver = findDriverBasedOnGP
    elif dispatch_method == "closest":
        find_driver = findDriverClosest
    elif dispatch_method == "idlest":
        find_driver = findDriverIdlest
    else:
        raise ValueError(f"Unknown dispatch method: {dispatch_method}")

    active_drivers = defaultdict(list)
    queue_customers = []
    total_customer_waiting_time = 0
    total_customer = 0

    # For arrival curve
    customer_arrivals = []

    # Track customer arrival locations
    customer_pickup_locations = []
    customer_dropoff_locations = []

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
        total_customer += len(new_customers)
        queue_customers.extend(new_customers)

        # Track customer arrivals for the arrival curve
        customer_arrivals.append(len(new_customers))
        customer_pickup_locations.extend([customer["pickup_location"] for customer in new_customers])
        customer_dropoff_locations.extend([customer["dropoff_location"] for customer in new_customers])

        pending_customers = []
        for customer in queue_customers:
            driver, pickup_time, dropoff_time = find_driver(gp, customer, drivers)

            if driver is not None:
                total_customer_waiting_time += pickup_time
                finish_tick = tick + (pickup_time + dropoff_time)
                active_drivers[finish_tick].append(driver["id"])
                driver["status"] = 1
                driver["sum_squared_idle_time"] += driver["idle_time"] ** 2
                driver["idle_time"] = 0
                driver["location"] = customer["dropoff_location"]
            else:
                pending_customers.append(customer)
                total_customer_waiting_time += 1
                break  # Stop processing further customers if no driver is available

        queue_customers = pending_customers
        available_drivers_over_time.append(sum(1 for driver in drivers.values() if driver["status"] == 0))

        for driver in drivers.values():
            if driver["status"] == 0:
                driver["idle_time"] += 1

    # Plot the arrival curve
    plt.figure(figsize=(10, 5))
    plt.plot(range(end_tick), customer_arrivals, linestyle="none", marker=".", label="New Customers", color="blue")
    plt.xlabel("Tick")
    plt.ylabel("Number of New Customers")
    plt.title("Customer Arrival Curve")
    plt.legend()
    plt.grid()
    plt.savefig(f"graph/arrival_curve_with_peak={peak_poisson_lambda}_random={RANDOM_SEED}.png")

    # Plot customer pickup and dropoff locations
    plt.figure(figsize=(10, 5))
    plt.scatter(
        [location[0] for location in customer_pickup_locations],
        [location[1] for location in customer_pickup_locations],
        s=10,
        alpha=0.5,
        label="Pickup locations",
    )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Customer Pickup and Dropoff Locations")
    plt.legend()
    plt.grid()
    plt.savefig(f"graph/customer_pickup_locations_random={RANDOM_SEED}.png")

    plt.figure(figsize=(10, 5))
    plt.scatter(
        [location[0] for location in customer_dropoff_locations],
        [location[1] for location in customer_dropoff_locations],
        s=10,
        alpha=0.5,
        label="Dropoff locations",
    )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Customer Pickup and Dropoff Locations")
    plt.legend()
    plt.grid()
    plt.savefig(f"graph/customer_dropoff_locations_random={RANDOM_SEED}.png")

    # Plot available drivers over time
    plt.figure(figsize=(10, 5))
    plt.plot(range(end_tick), available_drivers_over_time, label="Available Drivers", color="green")
    plt.xlabel("Tick")
    plt.ylabel("Number of Available Drivers")
    plt.title("Available Drivers Over Time")
    plt.legend()
    plt.grid()
    plt.savefig(f"graph/available_drivers_over_time_random={RANDOM_SEED}.png")

    return total_customer_waiting_time, total_customer, drivers


if __name__ == "__main__":
    RANDOM_SEED = 2
    END_TICK = 5000
    NUM_DRIVERS = 200
    MAX_X = 50
    MAX_Y = 50
    total_customer_waiting_time, total_customer, drivers = run_simulation_draw(
        END_TICK, NUM_DRIVERS, max_x=MAX_X, max_y=MAX_Y, seed=RANDOM_SEED, dispatch_method="closest"
    )
    average_waiting_time_closest = total_customer_waiting_time / total_customer if total_customer > 0 else 0
    root_mean_square_idle_time_closest = math.sqrt(sum(driver["sum_squared_idle_time"] for driver in drivers.values()) / len(drivers)) if drivers else 0
    print("Using closest driver dispatch method:")
    print("Average waiting time:", average_waiting_time_closest)
    print("Root mean square idle time:", root_mean_square_idle_time_closest)


    total_customer_waiting_time, total_customer, drivers = run_simulation(
        END_TICK, NUM_DRIVERS, max_x=MAX_X, max_y=MAX_Y, seed=RANDOM_SEED, dispatch_method="idlest"
    )
    average_waiting_time_idlest = total_customer_waiting_time / total_customer if total_customer > 0 else 0
    root_mean_square_idle_time_idlest = math.sqrt(sum(driver["sum_squared_idle_time"] for driver in drivers.values()) / len(drivers)) if drivers else 0
    print("Using idlest driver dispatch method:")
    print("Average waiting time:", average_waiting_time_idlest)
    print("Root mean square idle time:", root_mean_square_idle_time_idlest)

    csv_filename = f"result_sim_{END_TICK}_{NUM_DRIVERS}_{MAX_X}_{MAX_Y}.csv"
    with open(csv_filename, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["dispatch_method", "average_waiting_time", "root_mean_square_idle_time"])
        writer.writerow(["closest", average_waiting_time_closest, root_mean_square_idle_time_closest])
        writer.writerow(["idlest", average_waiting_time_idlest, root_mean_square_idle_time_idlest])
