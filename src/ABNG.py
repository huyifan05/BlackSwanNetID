#%%
import networkx as nx
import graph_tool.all as gt

from pathlib import Path
import sys
root = Path.cwd().parent
sys.path.append(str(root / "external" / "abcnet"))

import pandas as pd
import numpy as np
import random as rd
import pyabc
import smc_abc_custom_MHABNG as sa  # type: ignore
import custom_pyabc_custom_MHABNG as cp # type: ignore
from generators import nx2gt    # type: ignore
from graph_operations import extract_observables # type: ignore
from plot import plot_ID, plot_smc_evo  # type: ignore
from operators import discrepancy, get_data
from typing import Literal

'''
    The Action Based Network Generator (ABNG) is a graph generating
    algorithm that combines 8 edge formation actions.
    Each action defines a rule for choosing which nodes should be
    connected based on the topology of the graph.

    1. PAND; Preferential attachment by average neighbor degree
        For each candidate node i, it connects preferentially
        to neighbors with higher degrees
    
    2. PAD; Preferential attachment by degree
        Basic preferential attachment mechanism, similar to
        Barabasi-Albert model: popular nodes are more likely
        to connect.

    3. PAPR; Preferential attachment by page rank
        Nodes are more likely to connect to nodes with
        high page rank.
    
    4. PAB; Preferential attachment by betweeness and centrality

    5. TC; Triadic closure
        If two unconnected vertices share a common neighbor,
        connect them

    6. SLW; Inverse log-weighted similarity
        Connect nodes sharing neighbors, but prioritize shared
        neighbors that are themselves less connected.

    7. SJ; Jaccard similarity
        Connect nodes with similar neighborhoods
    
    8. NA; No action
'''

#%%
def ABNG_tree_generator(n: int,
                        theta: list,
                        actions: list = ["PAND", "PAD", "PAPR", "PAB",
                                         "NA"]
                        ):
    '''
        n = number of nodes
        actions: list of possible actions, default length 5
        theta = vector of len(actions) probabilities assigned to each action
    '''

    # Check the validity of theta
    theta = np.asarray(theta, dtype=float)
    assert len(theta) == len(actions)
    assert np.all(np.isfinite(theta))
    assert np.all(theta >= 0)
    assert theta.sum() > 0
    theta = theta / theta.sum()

    # Initialize Graph
    m = n - 1
    G = nx.Graph()
    G.add_nodes_from(range(n))

    # Initialize while loop: reiterate until desired number of edges m = n - 1 is reached.
    while G.number_of_edges() < m:
        i = rd.choice(list(G.nodes())) # Pick candidate node
        action = np.random.choice(actions, p = theta) # Draw action

        # The candidates to connect to i are all nodes NOT connected to i
        j_candidates = list(G.nodes() - nx.node_connected_component(G, i))

        '''
            For each action calculate a list of scores for all nodes.
            The score determines which candidate j is more favourable
            to connect to i.
        '''
    
        if action == "PAND":
            scores = nx.average_neighbor_degree(G)
        elif action == "PAD":
            scores = dict(nx.degree(G))
        elif action == "PAPR":
            scores = nx.pagerank(G)
        elif action == "PAB":
            scores = nx.betweenness_centrality(G)
        elif action == "NA":
            scores = dict.fromkeys(G.nodes(), 1.0)

        '''
            Each candidate j gets assigned a probability (weight)
            based on its score compared to other candidates.
            Candidate j gets selected for connection with that probability
        '''
        scores = np.array([scores[j] for j in j_candidates])
        if sum(scores) == 0:
            scores = np.ones(len(scores))
        weights = scores/sum(scores)

        j = np.random.choice(j_candidates, p = weights)

        G.add_edge(i,j)

    return nx2gt(G)
    
# %%
def main(db_name: str,
         type: Literal["before", "during"]):
    G = get_data(type)
    obs = extract_observables(G)

    model_ABNG = sa.Model(
        generator = ABNG_tree_generator,

        n = 483
    )

    abc_ABNG = pyabc.ABCSMC(
        models = model_ABNG,
        parameter_priors = cp.Dirichlet_marg(alpha = [1]*5),
        distance_function = discrepancy,
        population_size = 30,
        #sampler = pyabc.sampler.SingleCoreSampler()
        sampler = pyabc.sampler.MulticoreEvalParallelSampler(n_procs = 8)
    )

    abc_ABNG.new(
        f"sqlite:///{db_name}.db",
        observed_sum_stat = obs
    )

    history = abc_ABNG.run(
        max_nr_populations = 5
    )

    return history

if __name__ == "__main__":
    
    results = main() # insert parameters here

    plot_ID(results, type = "evo")
    plot_smc_evo(results)
