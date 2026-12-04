#%%
import sys
import os
sys.path.append(os.path.abspath("external/abcnet"))

import subprocess
import time
import numpy as np
import pandas as pd
from uuid import uuid4

import graph_operations as go # type: ignore
import custom_pyabc as cp     # type: ignore
import generators as gn       # type: ignore
import smc_abc as sa          # type: ignore
from plot import plot_ID, plot_smc_evo  # type: ignore
import pyabc
import graph_tool as gt
import networkx as nx

from operators import discrepancy

root = os.getcwd()
julia_path = os.path.join(root, "julia_external/julia_packages")
exe = "exe_empty.jl"
# %%

def graph_julia_ABNG(theta: list,
                   filename: str):
    '''
        The exe_empty.jl takes in two arguments when executed with a system command:
        1. theta: vector of probabilities, with 1.0 attached in the end (len(theta) = 9)
            (Node type probability)
        2. filename

        An example command line invocation:
        > julia exe_empty.jl "[0.1, 0.2, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 1.0]" results1.txt

        This function creates a .txt file containing edges
    '''
    path = os.path.join("julia_graphs", filename)
    subprocess.call(["julia",
                    os.path.join(julia_path, exe),
                    str(theta + [1.0]),
                    path
                    ],
                    cwd = root)

def txt2gt(filename, folder, n_vertices = 483) -> gt.Graph:
    G = gt.Graph(directed = False)
    G.add_vertex(n_vertices)

    path = os.path.join(root, folder, filename)
    with open(path, "r") as file:
        lines = file.read().splitlines()
        for line in lines:
            edge = line.split(",")
            G.add_edge(int(edge[0]) - 1, int(edge[1]) -1) # julia indices start from 1

    return G

def ABNG_model(filename: str,
               folder_from_cwd: str,
               *theta):
    
    filename = filename + uuid4().hex + ".txt" # Assigns a unique name to edge list files
    theta = list(theta)    
    graph_julia_ABNG(theta, filename)
    G = txt2gt(filename, folder_from_cwd)

    return G
#%%
def main(*theta,
         n_procs = None,
         population_size = 30,
         before = True, # if False run on during-crisis dataset
         min_eps = None,
         max_nr_pops = 3,

         filename = "test_",
         folder_from_cwd = "julia_graphs"
         ):
    
    adj_before = pd.read_excel(
        "data/Dataset.xlsx",
        "MST network before crisis",
        index_col = 0
    )

    adj_during = pd.read_excel(
        "data/Dataset.xlsx",
        "MST network during crisis",
        index_col = 0
    )

    G_before = gn.nx2gt(nx.from_pandas_adjacency(adj_before))
    G_during = gn.nx2gt(nx.from_pandas_adjacency(adj_during))

    obs_before = go.extract_observables(G_before)
    obs_during = go.extract_observables(G_during)

    prior = cp.Dirichlet_marg(theta, 1)
    if n_procs is None:
        sampler = pyabc.sampler.SingleCoreSampler()
    else:
        sampler = pyabc.sampler.MulticoreEvalParallelSampler(n_procs = n_procs)
    sampler.show_progress = True

    abc = pyabc.ABCSMC(models = sa.Model(generator = ABNG_model,
                                         d_max = obs_before["diameter"] if before else obs_during["diameter"],
                                         n_replicas = 1,
                                         
                                         filename = filename,
                                         folder_from_cwd = folder_from_cwd),
                       parameter_priors = prior,
                       distance_function = discrepancy,
                       population_size = population_size,
                       sampler = sampler
                       )

    db_name = "exp_" + str(time.strftime("%Y%m%d_%H.%M.%S")) + ".db"
    db_path = os.path.abspath("abc_output_databases")

    abc.new(db_path + "sqlite:///" + db_name,
            observed_sum_stat = obs_before if before else obs_during)

    history = abc.run(minimum_epsilon = min_eps,
            max_nr_populations = max_nr_pops)

    return history

if __name__ == "__main__":
    results = main(1/8,
                    1/8,
                    1/8,
                    1/8,
                    1/8,
                    1/8,
                    1/8,
                    1/8,
                    # n_procs =,
                    # population_size = ,
                    # before = False,
                    # min_eps = ,
                    max_nr_pops = 3) 
    plot_ID(results, type = "evo")
    plot_smc_evo(results)

#from time import perf_counter
#start = perf_counter()
#G = ABNG_model("benchmark_", "julia_graphs", *([1/8]*8))
#time_graph = perf_counter()
#obs = go.extract_observables(G)
#time_id = perf_counter()
#print(f"Graph generation {time_graph - start:.2f}")
#print(f"ID observables {time_id - time_graph:.2f}")
#print(f"Total {time_id - start:.2f}")
