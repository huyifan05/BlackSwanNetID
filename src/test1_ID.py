# %%
import os
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dadapy import IdDiscrete

'''The data set consists of 483 stocks that were continuously traded on the S&P 500 Index in the period from June 28, 2016 to August 9, 2023, and each stock has 1,791 data points of the daily closing price adjusted for splits and dividends. Sample data are separated into two subsets: the stabilization period before the market crash and the market disruption period during the COVID-19 pandemic and the Russian-Ukrainian war. The cut-off point for the separation of the two sub-periods was set on January 20, 2020. Therefore, the stabilization period is defined between June 29, 2016 and January 17, 2020; the market disruption period is set between January 21, 2020 and August 09, 2023. The split between the two periods is equal, with 895 time series in each period (approximately 3.5 years). Companies are classified into 11 economic sectors according to the classification of Yahoo Finance. These historical data were collected from Yahoo Finance (https://finance.yahoo.com; accessed on 10.09.2023). The data set contains two matrices of cross-correlation networks of stock returns, based on the minimal spanning tree approach for the aforementioned time periods.'''

# %%
''' Create a class of ID signatures from Graph object:
    its methods return a tuple of integer scales
    from 1 to the graph's diameter and its respective ID estimate.
    
    Also plots a simple ID signature line chart.'''
class ID_signatures:

    def __init__(self, Graph: nx.Graph, name: str):
        self.Graph = Graph
        self.name = name

    def compute_ID_signatures(self):
        D = np.array(nx.floyd_warshall_numpy(self.Graph))
        id_data = IdDiscrete(
            distances = D,
            is_network = True,
            maxk = self.Graph.number_of_nodes()
        )
        scales = np.arange(1, nx.diameter(self.Graph))
        ID_signatures = []
        for ln in scales:
            result = id_data.compute_id_binomial_lk(
                lk = ln + 1,
                ln = ln,
                plot = False
            )
            ID_signatures.append(result[0])

        return scales, ID_signatures

    def plot_ID_signatures(self):
        scales, signatures = self.compute_ID_signatures()
        plt.plot(scales,
                 signatures)
        plt.xlabel("Scale")
        plt.ylabel("Intrinsic Dimension")
        plt.show()

def compare_ID(*IDs: ID_signatures):
    for ID in IDs:
        scales, signatures = ID.compute_ID_signatures()
        plt.plot(scales, signatures,
                 label = ID.name)
    plt.xlabel("Scales")
    plt.ylabel("Intrinsic Dimension")
    plt.legend()
    plt.show()

# %%
# Reading data: before and after 

adj_before = pd.read_excel(
    "Dataset.xlsx",
    "MST network before crisis",
    index_col = 0
)

adj_during = pd.read_excel(
    "Dataset.xlsx",
    "MST network during crisis",
    index_col = 0
)

G_before = nx.from_pandas_adjacency(adj_before)

G_during = nx.from_pandas_adjacency(adj_during)

# %%
''' 
    Alternative manual transformation of
    adjacency matrix to nx.Graph object.
    Educational purposes only:

def from_adj_to_graph(M: pd.DataFrame):
    G = nx.Graph()
    G.add_nodes_from(M.index)
    
    for i in M.index:
        for j in M.columns:
            if M.loc[i,j]:
                G.add_edge(i,j)
    return G
'''
# %%

G_before_ID_Signatures = ID_signatures(G_before, "Network before crisis")
G_during_ID_Signatures = ID_signatures(G_during, "Network during crisis")

compare_ID(G_before_ID_Signatures,
           G_during_ID_Signatures)

# %%
