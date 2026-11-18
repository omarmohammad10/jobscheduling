


def generate_schedule(jobs,num_machine,sequence):
    if not validate_sequence(sequence, jobs):
        raise ValueError("Invalid sequence")
    job_available = [0] * len(jobs)


    machine_available = [0] * num_machine
    next_operation = [0] * len(jobs)
    schedule = []

    

    for job_id in sequence:
        operation_index = next_operation[job_id]
        operation = jobs[job_id][operation_index]
        machine_id = operation[0]
        Processing_time = operation[1]

        start = max(job_available[job_id],machine_available[machine_id])
        End = start + Processing_time

        schedule.append({
            "job": job_id,
            "operation": operation_index,
            "machine": machine_id,
            "start": start,
            "end": End
        })

        job_available[job_id] = End
        machine_available[machine_id] = End

        next_operation[job_id] += 1
    return schedule




def calculate_makespan(schedule):
    if not schedule:
        return 0

    makespan = max(operation["end"] for operation in schedule)

    return makespan




def validate_schedule(schedule, jobs):

    total_operations = sum(len(job) for job in jobs)

    if len(schedule) != total_operations:
        return False

    for job_id, job in enumerate(jobs):

        job_operations = [
            op for op in schedule
            if op["job"] == job_id
        ]

        job_operations.sort(key=lambda op: op["operation"])

        if len(job_operations) != len(job):
            return False

        for i, operation in enumerate(job_operations):

            if operation["operation"] != i:
                return False

            if operation["start"] < 0:
                return False

            if operation["end"] - operation["start"] != job[i][1]:
                return False

            if i > 0:
                previous_operation = job_operations[i - 1]

                if operation["start"] < previous_operation["end"]:
                    return False

    for i in range(len(schedule)):

        for j in range(i + 1, len(schedule)):

            first = schedule[i]
            second = schedule[j]

            if first["machine"] == second["machine"]:

                if (
                    first["start"] < second["end"]
                    and second["start"] < first["end"]
                ):
                    return False

    return True


def validate_sequence(sequence, jobs):

    total_operations = sum(len(job) for job in jobs)

    if len(sequence) != total_operations:
        return False

    for job_id in sequence:
        if job_id < 0 or job_id >= len(jobs):
            return False

    for job_id, job in enumerate(jobs):
        if sequence.count(job_id) != len(job):
            return False

    return True


jobs = [
    [[0, 3], [1, 2], [2, 2]],
    [[0, 2], [2, 1], [1, 4]],
    [[1, 4], [2, 3]]
]

sequence = [0, 1, 2, 0, 1, 2, 0, 1]

result = generate_schedule(jobs, 3, sequence)

for operation in result:
    print(operation)






makespan = calculate_makespan(result)

print("Makespan:", makespan)
