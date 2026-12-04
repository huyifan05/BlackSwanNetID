# %%
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dadapy import IdDiscrete

# %%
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
        scales = np.arange(2, nx.diameter(self.Graph))
        ID_signatures = []
        ID_errors = []
        for lk in scales:
            result = id_data.compute_id_binomial_lk(
                lk = lk,
                ln = lk // 2,
                plot = False
            )
            ID_signatures.append(result[0])
            ID_errors.append(result[1])

        return np.asarray(scales), np.asarray(ID_signatures), np.asarray(ID_errors)

    def plot_ID_signatures(self):
        scales, signatures = self.compute_ID_signatures()
        plt.plot(scales,
                 signatures)
        plt.xlabel("Scale")
        plt.ylabel("Estimated ID")
        plt.show()

# Function to create a line plot of different ID signature estimates
# Added error bands, confidence 95%, z = 1.96.
def compare_ID(*IDs: ID_signatures):
    for ID in IDs:
        scales, signatures, errors = ID.compute_ID_signatures()
        plt.plot(scales, signatures,
                 label = ID.name)

        plt.fill_between(scales,
                         signatures + 1.96 * errors,
                         signatures - 1.96 * errors,
                         alpha = 0.3)
    plt.xlabel("Scales R2")
    plt.ylabel("Estimated ID")
    plt.legend()
    plt.show()

def ID_diff(input1, input2):
    if isinstance(input1, tuple) and isinstance(input2, tuple):
        longer, shorter = (input1, input2) if len(input1[0]) > len(input2[0]) else (input2, input1)
        longer_ID = np.asarray(longer[1])
        shorter_ID = np.asarray(shorter[1])

        corrected_ID = longer_ID[:len(shorter_ID)]

        print(f"Left out {len(longer[0]) - len(shorter[0])} observations, largest scale: {len(shorter[0])}")
        return np.abs(corrected_ID - shorter_ID)    
# %%
# Reading data: before and after 
if __name__ == "__main__":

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
# Calculate and compare the ID signatures of the two datasets
    
ID_before = ID_signatures(G_before, "Network before crisis")
ID_during = ID_signatures(G_during, "Network during crisis")

# %%
compare_ID(ID_before, ID_during)

# %%

before_signatures = ID_before.compute_ID_signatures()
during_signatures = ID_during.compute_ID_signatures()
differences = ID_diff(before_signatures, during_signatures)

plt.plot(differences)
