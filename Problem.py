import json

def load_problem():
    with open("instances.json","r") as file :
        data = json.load(file)
        num_machines = data["num_machines"]
        jobs = data["jobs"]
        return num_machines,jobs


num_machines,jobs = load_problem()


print(num_machines)
print(jobs)



def validate_problem(num_machines, jobs):

    if num_machines <= 0:
        raise ValueError("Number of machines must be positive")

    if not jobs:
        raise ValueError("Jobs list cannot be empty")

    for job in jobs:

        if not job:
            raise ValueError("Job cannot be empty")

        for operation in job:

            if len(operation) != 2:
                raise ValueError("Invalid operation format")

            machine_id = operation[0]
            processing_time = operation[1]

            if machine_id < 0 or machine_id >= num_machines:
                raise ValueError("Invalid machine ID")

            if processing_time <= 0:
                raise ValueError("Processing time must be positive")

    return True


isvalid = validate_problem(num_machines, jobs)
print(isvalid)