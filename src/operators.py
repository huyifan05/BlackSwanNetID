import sys
from pathlib import Path
root = Path.cwd().parent
sys.path.append(str(root / "external" / "abcnet"))
from graph_operations import gt_to_ide                            # type: ignore
from generators import nx2gt                                      # type: ignore

from typing import Literal
import networkx as nx
import graph_tool.all as gt
import numpy as np
import pandas as pd

'''
    This folder contains functions widely used throughout the reserach project
'''

def get_data(type: Literal["before", "during"]) -> gt.Graph:

    if type not in ("before", "during"):
        raise ValueError("Invalid period, select either 'before' or 'during'")
    
    adj = pd.read_excel(
        str(root / "data" / "Dataset.xlsx"),
        f"MST network {type} crisis",
        index_col = 0
    )
    G = nx2gt(nx.from_pandas_adjacency(adj))
    return G

def extract_ID(G: gt.Graph, d_max = None): # extract_observables computes unnecessary statistics
    if d_max is None:
        d_max = int(max(gt.pseudo_diameter(G)[0], gt.pseudo_diameter(G, source = G.num_vertices() - 1)[0],
                        gt.pseudo_diameter(G, source = G.num_vertices()//2)[0]))
    I3D, _ = gt_to_ide(G, elems = None, d_max = d_max + 1)

    return I3D.return_id_scaling(
        np.arange(1, d_max + 1),
        plot = False,
    )[0]

def discrepancy(obs, sim):
    if isinstance(obs, nx.Graph):
        obs_ID = extract_ID(nx2gt(obs))
        sim_ID = extract_ID(nx2gt(sim))
    elif isinstance(obs, gt.Graph):
        obs_ID = extract_ID(obs)
        sim_ID = extract_ID(sim)
    elif isinstance(obs, dict):
        obs_ID = obs["ID"]
        sim_ID = sim["ID"]
    elif isinstance(obs, np.ndarray):
        obs_ID = obs
        sim_ID = sim
    
    sup = min(len(obs_ID), len(sim_ID))
    D = np.max(np.abs(np.subtract(obs_ID[:sup], sim_ID[:sup])))

    return D

