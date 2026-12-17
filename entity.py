import math
import random

def create_customer(pickup_location=(0, 0), dropoff_location=(0, 0)):
    return {
        "pickup_location": pickup_location,
        "dropoff_location": dropoff_location,
    }

def create_customer_analyze(pickup_location=(0, 0), dropoff_location=(0, 0)):
    return {
        "pickup_location": pickup_location,
        "dropoff_location": dropoff_location,
        "waiting_time": 0,
    }

def create_driver(driver_id: int, location=None, max_x: int = 99, max_y: int = 99) -> dict:
    if location is None:
        location = (
                max(0, min(max_x, random.gauss(max_x / 2, max_x / 6))),
                max(0, min(max_y, random.gauss(max_y / 2, max_y / 6))),
            )
    return {
        "id": driver_id,
        "speed": random.uniform(1, 1.5),
        "status": 0,  # 0 = idle/free, 1 = occupied/busy
        "current_idle_time": 0,
        "sum_squared_idle_time": 0,
        "location": location,
    }


def create_driver_analyze(driver_id: int, location=None, max_x: int = 99, max_y: int = 99) -> dict:
    if location is None:
        location = (
                max(0, min(max_x, random.gauss(max_x / 2, max_x / 6))),
                max(0, min(max_y, random.gauss(max_y / 2, max_y / 6))),
            )
    return {
        "id": driver_id,
        "speed": random.uniform(1, 1.5),
        "status": 0,  # 0 = idle/free, 1 = occupied/busy
        "current_idle_time": 0,
        "idle_times": [],
        "sum_squared_idle_time": 0,
        "location": location,
    }

def create_driver_example(driver_id: int, location=None, max_x: int = 99, max_y: int = 99) -> dict:
    if location is None:
        location = (
                max(0, min(max_x, random.gauss(max_x / 2, max_x / 6))),
                max(0, min(max_y, random.gauss(max_y / 2, max_y / 6))),
            )
    return {
        "id": driver_id,
        "speed": random.uniform(1, 1.5),
        "status": 0,  # 0 = idle/free, 1 = occupied/busy
        "current_idle_time": random.randint(0, 5),
        "location": location,
    }

def create_multiple_drivers(count: int, start_id: int = 0, max_x: int = 99, max_y: int = 99) -> dict:
    return {start_id + i: create_driver(start_id + i, max_x=max_x, max_y=max_y) for i in range(count)}

def create_multiple_drivers_analyze(count: int, start_id: int = 0, max_x: int = 99, max_y: int = 99) -> dict:
    return {start_id + i: create_driver_analyze(start_id + i, max_x=max_x, max_y=max_y) for i in range(count)}

def create_multiple_drivers_example(count: int, start_id: int = 0, max_x: int = 99, max_y: int = 99) -> dict:
    return {start_id + i: create_driver_example(start_id + i, max_x=max_x, max_y=max_y) for i in range(count)}

def poisson(lam: float = 2.5) -> int:
    if lam <= 0:
        return 0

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
                max(0, min(max_x, random.gauss(max_x / 2, max_x / 6))),
                max(0, min(max_y, random.gauss(max_y / 2, max_y / 6))),
            ),
            dropoff_location=(
                max(0, min(max_x, random.gauss(max_x / 2, max_x / 6))),
                max(0, min(max_y, random.gauss(max_y / 2, max_y / 6))),
            ),
        )
        for _ in range(poisson(lam))
    ]

def create_customers_analyze(max_x: int = 99, max_y: int = 99, lam: float = 2.5) -> list:
    return [
        create_customer_analyze(
            pickup_location=(
                max(0, min(max_x, random.gauss(max_x / 2, max_x / 6))),
                max(0, min(max_y, random.gauss(max_y / 2, max_y / 6))),
            ),
            dropoff_location=(
                max(0, min(max_x, random.gauss(max_x / 2, max_x / 6))),
                max(0, min(max_y, random.gauss(max_y / 2, max_y / 6))),
            ),
        )
        for _ in range(poisson(lam))
    ]
