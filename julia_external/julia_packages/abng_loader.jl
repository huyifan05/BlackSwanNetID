#module ABNG_loader

using ABNG
using Graphs
using JSON
using DelimitedFiles

function load_ref()::SimpleGraph{Int64}
    aa = readdlm("../../new_simulations/US_PowerGrid/power-US-Grid.edges",' ',Int)
    source = aa[:,1]
    tar = aa[:,2]
    iter = (Edge(i[1], i[2]) for i in zip(source,tar) )
    return Graph(collect(iter))
end

# select which actions to use
actionSet=[action1,action2,action3,action4,action5,action6,action7,action8]

tarNet = load_ref()
#node_target = 4941
edge_target = ne(tarNet)
R_max = 50

function model(am, frac)
    #append!(ami,1.)
    g = my_main(starting_network(tarNet,frac), edge_target, am, actionSet)
	#g = my_main(SimpleGraph(10), edge_target, am, actionSet)
    return Dict(
        "cum_nn"=>compute_vertex_distances(g,R_max),
        # "page_rank"=>pagerank(g),
        # "degree"=>degree(g),
        # "betweennes"=>betweenness_centrality(g),
        # "loc_clust"=>local_clustering_coefficient(g),
        # "eigen_centr"=>eigenvector_centrality(g),
        # "closeness"=>closeness_centrality(g)
    )
end

#export model

#end # module
