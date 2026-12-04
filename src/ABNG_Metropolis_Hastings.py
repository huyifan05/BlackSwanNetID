#%%
import sys
from pathlib import Path
root = Path.cwd().parent
sys.path.append(str(root / "external" / "abcnet"))

import graph_tool.all as gt
import numpy as np
from math import exp
import random as rd
from time import perf_counter
import pyabc
from uuid import uuid4
from typing import Literal

from operators import extract_ID, discrepancy, get_data
from custom_pyabc_custom_MHABNG import Dirichlet_marg             # type: ignore
from smc_abc_custom_MHABNG import Model                           # type: ignore
from plot import plot_ID, plot_smc_evo                                                # type: ignore

#%%
def metropolis_accept(delta_current, delta_candidate, beta = 3) -> bool:
    acceptance = min(1, exp(beta * (delta_current - delta_candidate)))
    return rd.random() < acceptance

#%%
def MH_ABNG(reference,
            num_nodes,
            theta: list,
            actions: list = ["PAND", "PAD", "PAPR", "PAB", "NA"],
            beta = 1) -> gt.Graph:
    
    if isinstance(reference, gt.Graph):
        ID_reference = extract_ID(reference)
    elif isinstance(reference, np.ndarray):
        ID_reference = reference
    # Check the validity of theta
    theta = np.asarray(theta)
    assert len(theta) == len(actions)
    assert abs(sum(theta) - 1) <= 0.01
    assert all(theta >= 0)

    # Initialize Graph
    if not isinstance(num_nodes, int):
        n = reference.num_vertices()
    else:
        n = num_nodes
    m = n - 1
    G = gt.Graph(directed = False)
    G.add_vertex(n)
    delta_current = None
    idx = 1
    V = G.get_vertices()
    # Initialize loop: reiterate until desired number of edges m = n - 1 is reached.
    while G.num_edges() < m:
        
        degrees = G.get_out_degrees(V)        
        i_candidates = V[degrees == 0] # Isolated nodes are candidates to connection
        j_candidates = V[degrees != 0] # Candidates are all already connected nodes

        if len(j_candidates) == 0: # Initialize first edge
            i, j = np.random.choice(V, 2, replace = False)
            G.add_edge(i,j)
            continue

        i = np.random.choice(i_candidates)
        action = np.random.choice(actions, p = theta) # Draw action
        '''
            For each action calculate a list of scores for all nodes.
            The score determines which candidate j is more favourable
            to connect to i.
        '''
    
        if action == "PAND":
            scores = np.array([np.mean(degrees[neighbors]) if len(neighbors) else 0 for neighbors in (G.get_out_neighbors(v) for v in V)])
        elif action == "PAD":
            scores = degrees
        elif action == "PAPR":
            scores = np.array(gt.pagerank(G))
        elif action == "PAB":
            scores = np.array(gt.betweenness(G)[0])
        elif action == "NA":
            scores = np.ones(len(V))

        '''
            Each candidate j gets assigned a probability (weight)
            based on its score compared to other candidates.
            Candidate j gets selected for connection with that probability
        '''
        scores = scores[j_candidates]
        if sum(scores) == 0:
            scores = np.ones(len(scores))
        weights = scores/sum(scores)

        j = np.random.choice(j_candidates, p = weights)
        
        G_candidate = G.copy()
        G_candidate.add_edge(i,j)

        ID_candidate = extract_ID(G_candidate)

        if len(ID_candidate) == 0:
            if delta_current is None:
                G = G_candidate
            continue

        delta_candidate = discrepancy(ID_reference, ID_candidate)

        if delta_current is None or metropolis_accept(
            delta_current, delta_candidate, beta
        ):
            G = G_candidate
            delta_current = delta_candidate

    return G
    

# %%
def main(type: Literal["before", "during"],
         beta = 3,
         n_procs = None,
         population_size = 30,
         max_populations = 3
         ):

    G = get_data(type)
    n = G.num_vertices()
    ID_reference = extract_ID(G)
    
    db_path = (root / "abc_output_databases" / f"MH_ABNG_{type}_{uuid4()}.db")

    sampler = pyabc.sampler.SingleCoreSampler() if n_procs is None else pyabc.sampler.MulticoreEvalParallelSampler(n_procs = n_procs)
    
    model_MH_before_crisis = Model(
        generator = MH_ABNG,

        reference = ID_reference,
        num_nodes = n,
        beta = beta
    )

    abc = pyabc.ABCSMC(
        models = model_MH_before_crisis,
        parameter_priors = Dirichlet_marg([1]*5),
        distance_function = discrepancy,
        population_size = population_size,
        sampler = sampler
    )

    abc.new(
         "sqlite:///" + db_path,
         observed_sum_stat = {"ID": ID_reference}
    )

    history = abc.run(
        max_nr_populations = max_populations
    )

    return  history
#%%
if __name__ == "__main__":
    results = main(type = "before",
                    n_procs = 8,
                    population_size = 30,
                    max_populations = 6)

    plot_ID(results, type = "evo")
    plot_smc_evo(results)

