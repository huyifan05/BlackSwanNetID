#module ABNG_loader

using ABNG
using Graphs
using JSON
using GraphIO

# select which actions to use
actionSet=[action1,action2,action3,action4,action5,action6,action7,action8]

#tarNet = load_ref()
node_target = 4941
edge_target = 6594#ne(tarNet)
R_max = 50

#function model(am)
    #append!(ami,1.)
#    g = my_main(SimpleGraph(node_target), edge_target, am, actionSet)
#    return Dict(
#        "cum_nn"=>compute_vertex_distances(g,R_max),
        # "page_rank"=>pagerank(g),
        # "degree"=>degree(g),
        # "betweennes"=>betweenness_centrality(g),
        # "loc_clust"=>local_clustering_coefficient(g),
        # "eigen_centr"=>eigenvector_centrality(g),
        # "closeness"=>closeness_centrality(g)
#    )
#end

#export model

#end # module
