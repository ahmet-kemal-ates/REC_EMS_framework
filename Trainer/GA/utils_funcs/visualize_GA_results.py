import matplotlib.pyplot as plt
import os

def visualize_GA_results(results, of_name, best_ofs, avg_ofs, ex):
    """
    Visualize the results of a GA optimization
    :param results: optimization results
    :param of_name: name of the objective function
    :param best_ofs: the best objective function values
    :param avg_ofs: mean objective function values
    """
    print("I'm showing the results of the GA optimization")
    best_c_ofs = results[2][0]

    # Create a figure and an axes object
    fig, ax = plt.subplots()  # This replaces plt.figure()

    title = f"Best-mean Problem-{of_name}, best = {str(round(best_c_ofs, 3))}, exec.={str(ex)}"
    ax.set_title(title)

    # Now use the axes object (`ax`) for plotting
    ax.plot(best_ofs, 'k*', label="Best")
    ax.plot(avg_ofs, 'b+', label="Mean")

    ax.set_xlabel('Generation')
    ax.set_ylabel('Problem')
    ax.legend()

    plt.show()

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

    fig.savefig(os.path.join(sub_sub_path, f"best-mean{of_name}.eps"), format='eps')
