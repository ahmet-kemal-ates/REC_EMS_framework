import os

def save_results(results, of_name, start_time, end_time, ex):
    """
    :param results: optimization results
    :param of_name: objective function name
    """
    path = "optimization_results"
    if not os.path.exists(path):
        os.makedirs(path)
        # print("path created")
    sub_path = os.path.join(path, f"OF_{of_name}")
    if not os.path.exists(sub_path):
        os.makedirs(sub_path)
        # print("sub_path created")
    sub_sub_path = os.path.join(sub_path, f"execution_{str(ex)}")
    if not os.path.exists(sub_sub_path):
        os.makedirs(sub_sub_path)
        # print("sub_sub_path created")

    file_path_r = os.path.join(sub_sub_path, f"{of_name}_results.txt")
    file_path_cost = os.path.join(sub_sub_path, f"{of_name}_computation_cost.txt")
    comp_cost = end_time - start_time
    with open(file_path_cost, 'w') as file:
        file.write(f"Computation cost:{comp_cost}")
    with open(file_path_r, "w") as file:
        file.write(f"{str(results)}")

        # file.write("Generation, Best Problem, Mean Problem\n")
        # for i, (best_of, mean_of) in enumerate(zip(results[2][0], results[2][1])):
        #     file.write(f"{i}, {best_of}, {mean_of}\n")
