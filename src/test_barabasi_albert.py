#%%
import sys
from pathlib import Path
root = Path.cwd().parent
sys.path.append(str(root / "external" / "abcnet"))

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from generators import build_barabasi_albert, nx2gt     # type: ignore
from graph_operations import extract_observables        # type: ignore
import smc_abc as sa                                    # type: ignore
from plot import plot_ID, plot_smc_evo, plot_smc_joint_evo                # type: ignore
import pyabc
from operators import discrepancy, get_data
#%%
'''  
    Now the task is to infer relevant generative parameters using the
    ABC-SMC procedure for both networks (pre and during crisis).

    I've chosen to apply this procedure based on the classic Barabasi-Albert
    model for its mechanism of preferential attachment.
    In our case, the BA network model supposes that stocks with more connections
    (degree) tend to be more likely to acquire new connections. This is called
    the hub formation phenomenon.

    The ABC-NET repository has a build_barabasi_albert() function
    under the generators.py module.
        n = 483 (number of nodes)
        m = 1   (each node can only introduce at max 1 connection)
        gamma, c: to be infered, thus theta = (gamma, c)
    
    we will start with theta = (1, 0)
'''
#%%
# Define a simulation function:

def simulator(gamma, c):
    return build_barabasi_albert(
        n = 483,
        m = 1,
        gamma = gamma,
        c = c
    )

def simulation(gammas: list, constants: list):
    n = len(gammas)
    assert n == len(constants), "Lists should have the same length"

    for i in range(n):
        G = simulator(gamma = gammas[i],
                      c = constants[i])
        ID = extract_observables(G)["ID"]

        plt.plot(ID,
                 label = f"gamma = {gammas[i]}, c = {constants[i]}")

    plt.xlabel("Scale")
    plt.ylabel("Intrinsic Dimension")
    plt.title("ID simulations, BA")
    plt.legend()
    plt.show()

#%%
if __name__ == "__main__":
    '''
        Sensitivity experiment:
        how do the two parameters individually
        affect ID signatures?
    '''

    # Fixed c
    gammas = [0, 0.5, 1, 1.5, 2, 3, 5, 7, 10]
    constants = [1] * len(gammas)
    simulation(gammas, constants)

    gammas = [0, 0.5, 1, 1.5, 2, 3, 5, 7, 10]
    constants = [2] * len(gammas)
    simulation(gammas, constants)
    #%%
    # Fixed gamma
    constants = [0, 0.5, 1, 1.5, 2, 3, 5, 7, 10]
    gammas = [1] * len(constants)
    simulation(gammas, constants)

    constants = [0, 0.5, 1, 1.5, 2, 3, 5, 7, 10]
    gammas = [2] * len(constants)
    simulation(gammas, constants)

#%%
'''
    ABC SMC procedure, estimate theta = (gamma, c)

    We establish the following prior distributions:
    gamma: uniformly distributed between 0 and 2,
    c: uniformly distributed between 0 and 6
'''
prior = pyabc.Distribution(
    gamma = pyabc.RV("uniform", 0, 2),
    c = pyabc.RV("uniform", 0, 6)
)

G_before = get_data("before")
obs_before = extract_observables(G_before)
G_during = get_data("during")
obs_during = extract_observables(G_during)

# %%
# Experiment 1
'''
    I'll start with applying SMC-ABC on the pre-crisis dataset,
    d_max = 10 (max distance), t = 5 generations, population size = 30 particles per generation.
    Quicker computation; initial testing.
'''


model1 = sa.Model(
    generator = build_barabasi_albert,
    d_max = obs_before["diameter"],
    n_replicas = 1,

    n = 483,
    m = 1
)

abc1 = pyabc.ABCSMC(
    models = model1,
    parameter_priors = prior,
    distance_function = discrepancy,
    population_size = 30,
    sampler = pyabc.sampler.MulticoreEvalParallelSampler(
        n_procs = 4
    )
)

abc1.new(
    "sqlite:///abc_before_crisis.db",
    observed_sum_stat = obs_before
)

history1 = abc1.run(
    minimum_epsilon = 0.1
)
#%%
plot_ID(history1, type = "evo")
#%%
plot_smc_evo(history1, p_true = False)
#%%
plot_smc_joint_evo(history1,
                    p_true = False,
                    p1 = "c",
                    p2 = "gamma",
                    xmin = 0,
                    ymin = 0,
                    xmax = 6,
                    ymax = 2)
#%%  
distribution, weights = history1.get_distribution()
print(f"Pointwise estimate, gamma: {np.average(distribution['gamma'], weights = weights)}")
print(f"Pointwise estimate, c: {np.average(distribution['c'], weights = weights)}")
# %%
# Experiment 2:
'''
    Pre-crisis dataset, increased parameters:
    t = 7
    d_max = dataset's diameter
'''
model2 = sa.Model(
generator = build_barabasi_albert,
d_max = obs_before["diameter"],
n_replicas = 1,

n = 483,
m = 1
)

abc2 = pyabc.ABCSMC(
    models = model2,
    parameter_priors = prior,
    distance_function = discrepancy,
    population_size = 30,
    sampler = pyabc.sampler.SingleCoreSampler()
)

abc2.new(
    "sqlite:///abc_before_crisis_exp2.db",
    observed_sum_stat = obs_before
)

history2 = abc2.run(
    max_nr_populations = 7,
)

#%%
plot_ID(history2, type = "evo")
#%%
plot_smc_evo(history2, p_true = False, xmin = 0, xmax = 2)
#%%
plot_smc_joint_evo(history2,
                    p_true = False,
                    p1 = "c",
                    p2 = "gamma",
                    xmin = 0,
                    ymin = 0,
                    xmax = 6,
                    ymax = 2)
# %%
distribution, weights = history2.get_distribution()
print(f"Pointwise estimate, gamma: {np.average(distribution['gamma'], weights = weights)}")
print(f"Pointwise estimate, c: {np.average(distribution['c'], weights = weights)}")
# %%
# Iteration 3: apply inference on post-crisis dataset:
model3 = sa.Model(
    generator = build_barabasi_albert,
    d_max = obs_during["diameter"],
    n_replicas = 1,

    n = 483,
    m = 1
)

abc3 = pyabc.ABCSMC(
    models = model3,
    parameter_priors = prior,
    distance_function = discrepancy,
    population_size = 30,
    sampler = pyabc.sampler.SingleCoreSampler()
)

abc3.new(
    "sqlite:///abc_during_crisis.db",
    observed_sum_stat = obs_during
)

history3 = abc3.run(
    max_nr_populations = 7,
)

# %%
plot_ID(history3, type = "evo")
# %%
plot_smc_evo(history3, p_true = False, xmax = 4)
# %%
plot_smc_joint_evo(history3,
                    p_true = False,
                    p1 = "c",
                    p2 = "gamma",
                    xmin = 0,
                    ymin = 0,
                    xmax = 6,
                    ymax = 2)
# %%
distribution, weights = history3.get_distribution()
print(f"Pointwise estimate, gamma: {np.average(distribution['gamma'], weights = weights)}")
print(f"Pointwise estimate, c: {np.average(distribution['c'], weights = weights)}")


