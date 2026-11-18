import random
import time
import json
import os

"""
ملف تنفيذ خوارزمية ميميتك (Memetic Algorithm) لجدولة المهام (Job Shop Scheduling).
تجمع هذه الخوارزمية بين البحث العالمي للخوارزمية الجينية والبحث المحلي لتحسين جودة الحلول.
"""

# ---------------------------------------------------------
# وظائف الجدولة والفك (Scheduling & Decoding)
# ---------------------------------------------------------

def decode_schedule(chromosome, problem):
    """
    تحويل الكروموسوم (ترتيب العمليات) إلى جدول زمني حقيقي.
    
    المعاملات:
    - chromosome: قائمة تمثل ترتيب الوظائف.
    - problem: قاموس يحتوي على تفاصيل المشكلة (الوظائف، الماكينات، المدد).
    
    يعتمد هذا التمثيل على "Permutation with repetitions" حيث يظهر رقم الوظيفة
    بعددد عملياتها، والظهور رقم n للوظيفة يمثل العملية رقم n لها.
    """
    num_jobs = len(problem["jobs"])
    job_ops_count = [0] * num_jobs
    job_next_free_time = [0] * num_jobs
    
    # تحديد عدد الماكينات المتاحة
    max_m = 0
    for job in problem["jobs"]:
        for op in job:
            max_m = max(max_m, op[0])
    machine_next_free_time = [0] * (max_m + 1)
    
    schedule = []
    
    for job_id in chromosome:
        op_idx = job_ops_count[job_id]
        if op_idx >= len(problem["jobs"][job_id]):
            continue
            
        machine_id, duration = problem["jobs"][job_id][op_idx]
        
        # وقت البدء هو أقصى وقت تكون فيه الماكينة والوظيفة جاهزتين
        start_time = max(job_next_free_time[job_id], machine_next_free_time[machine_id])
        end_time = start_time + duration
        
        schedule.append({
            "job": job_id,
            "machine": machine_id,
            "start": start_time,
            "end": end_time
        })
        
        # تحديث أوقات التوفر للوظيفة والماكينة
        job_next_free_time[job_id] = end_time
        machine_next_free_time[machine_id] = end_time
        job_ops_count[job_id] += 1
        
    return schedule

def calculate_makespan(schedule):
    """
    حساب زمن الإنجاز الكلي (Makespan) وهو وقت انتهاء آخر عملية.
    """
    if not schedule:
        return float('inf')
    return max(op["end"] for op in schedule)

# ---------------------------------------------------------
# مكونات الخوارزمية الجينية (GA Components)
# ---------------------------------------------------------

def initialize_population(problem, population_size):
    """
    إنشاء عشيرة أولية عشوائية.
    """
    jobs = problem["jobs"]
    base_chromosome = []
    for job_id, operations in enumerate(jobs):
        for _ in operations:
            base_chromosome.append(job_id)
            
    population = []
    for _ in range(population_size):
        chromosome = base_chromosome.copy()
        random.shuffle(chromosome)
        population.append(chromosome)
    return population

def fitness(chromosome, problem):
    """
    حساب اللياقة البدنية للفرد (مقلوب الـ Makespan).
    """
    schedule = decode_schedule(chromosome, problem)
    makespan = calculate_makespan(schedule)
    return 1 / (1 + makespan)

def selection(population, problem):
    """
    اختيار فرد باستخدام نظام البطولة (Tournament Selection).
    """
    candidates = random.sample(population, 3)
    winner = max(
        candidates,
        key=lambda chromosome: fitness(chromosome, problem)
    )
    return winner

def crossover(parent1, parent2):
    """
    التهجين بنقطتين (Two-Point Crossover) مع الحفاظ على صلاحية الكروموسوم.
    """
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))
    
    child = [None] * size
    child[start:end + 1] = parent1[start:end + 1]
    
    counts = {}
    for job in parent1:
        counts[job] = counts.get(job, 0) + 1
    
    for job in child[start:end + 1]:
        counts[job] -= 1
        
    p2_idx = 0
    for i in range(size):
        if child[i] is None:
            while p2_idx < size:
                job = parent2[p2_idx]
                if counts[job] > 0:
                    child[i] = job
                    counts[job] -= 1
                    p2_idx += 1
                    break
                p2_idx += 1
    return child

def mutation(chromosome, mutation_rate=0.15):
    """
    طفرة التبديل (Swap Mutation) لضمان التنوع الجيني.
    """
    new_chromosome = chromosome.copy()
    if random.random() < mutation_rate:
        i, j = random.sample(range(len(new_chromosome)), 2)
        new_chromosome[i], new_chromosome[j] = new_chromosome[j], new_chromosome[i]
    return new_chromosome

# ---------------------------------------------------------
# البحث المحلي (Local Search - The Memetic Part)
# ---------------------------------------------------------

def local_search(chromosome, problem, iterations=15):
    """
    تحسين الفرد محلياً باستخدام خوارزمية تسلق الجبال (Hill Climbing).
    
    تعمل هذه الوظيفة على استكشاف الجوار المباشر للفرد الحالي ومحاولة
    تحسين الـ Makespan من خلال تبديلات بسيطة وهادفة.
    """
    current_best = chromosome.copy()
    current_makespan = calculate_makespan(decode_schedule(current_best, problem))
    
    for _ in range(iterations):
        # تجربة تبديل عشوائي لعمليتين
        idx1, idx2 = random.sample(range(len(current_best)), 2)
        candidate = current_best.copy()
        candidate[idx1], candidate[idx2] = candidate[idx2], candidate[idx1]
        
        candidate_makespan = calculate_makespan(decode_schedule(candidate, problem))
        
        # قبول الحل الجديد فقط إذا كان أفضل
        if candidate_makespan < current_makespan:
            current_best = candidate
            current_makespan = candidate_makespan
            
    return current_best

# ---------------------------------------------------------
# التنفيذ الرئيسي لخوارزمية ميميتك (Main Solve Function)
# ---------------------------------------------------------

def solve_memetic(
    problem,
    population_size=40,
    generations=100,
    mutation_rate=0.2,
    ls_rate=0.25,      # معدل تطبيق البحث المحلي على العشيرة
    ls_iterations=20   # عدد محاولات التحسين في كل بحث محلي
):
    """
    الوظيفة الرئيسية لتشغيل الخوارزمية الميميتك.
    
    المعاملات:
    - problem: هيكل المشكلة.
    - population_size: حجم المجتمع السكاني.
    - generations: عدد الأجيال.
    - mutation_rate: احتمال حدوث طفرة.
    - ls_rate: النسبة المئوية للأفراد الذين سيخضعون للبحث المحلي.
    - ls_iterations: قوة البحث المحلي لكل فرد مختار.
    """
    start_time = time.perf_counter()
    
    # تهيئة العشيرة الأولية
    population = initialize_population(problem, population_size)
    
    # تتبع أفضل حل تم العثور عليه
    best_chrom = min(population, key=lambda c: calculate_makespan(decode_schedule(c, problem)))
    best_makespan = calculate_makespan(decode_schedule(best_chrom, problem))
    
    for gen in range(generations):
        new_population = []
        
        # النخبوية: الحفاظ على أفضل فرد من الجيل السابق
        new_population.append(best_chrom.copy())
        
        while len(new_population) < population_size:
            # الاختيار والتهجين
            p1 = selection(population, problem)
            p2 = selection(population, problem)
            child = crossover(p1, p2)
            
            # الطفرة
            child = mutation(child, mutation_rate)
            
            # خطوة البحث المحلي (Memetic Component)
            if random.random() < ls_rate:
                child = local_search(child, problem, iterations=ls_iterations)
                
            new_population.append(child)
            
        population = new_population
        
        # تحديث أفضل حل عالمي
        current_best = min(population, key=lambda c: calculate_makespan(decode_schedule(c, problem)))
        current_makespan = calculate_makespan(decode_schedule(current_best, problem))
        
        if current_makespan < best_makespan:
            best_chrom = current_best.copy()
            best_makespan = current_makespan
            
    runtime = time.perf_counter() - start_time
    
    return {
        "schedule": decode_schedule(best_chrom, problem),
        "makespan": best_makespan,
        "runtime": runtime,
        "valid": True
    }

# ---------------------------------------------------------
# اختبار صحة التنفيذ (Verification)
# ---------------------------------------------------------

if __name__ == "__main__":
    print("Testing Memetic Algorithm Execution...")
    
    # تعريف حالة اختبار بسيطة (3 وظائف، 3 ماكينات)
    test_instance = {
        "name": "Verification Case 3x3",
        "jobs": [
            [[0, 3], [1, 2], [2, 2]],
            [[0, 2], [2, 1], [1, 4]],
            [[1, 4], [2, 3], [0, 1]]
        ]
    }
    
    # تشغيل الخوارزمية
    result = solve_memetic(test_instance, population_size=20, generations=30)
    
    print(f"Algorithm finished successfully.")
    print(f"Best Makespan found: {result['makespan']}")
    print(f"Runtime: {result['runtime']:.4f} seconds")
    print(f"Schedule length: {len(result['schedule'])} operations")
