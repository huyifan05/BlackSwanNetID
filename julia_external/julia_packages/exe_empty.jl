#include("abng_loader_empty.jl")

using ABNG
using Graphs
using JSON
using GraphIO.EdgeList

# select which actions to use
actionSet=[action1,action2,action3,action4,action5,action6,action7,action8]

#tarNet = load_ref()
node_target = 483
edge_target = 482

function main(arr,filename)
    #open(filename,"w") do f
    #    JSON.print(f, model(arr))
	#end
	savegraph(filename,
			my_main(SimpleGraph(node_target), edge_target, arr, actionSet),
			EdgeListFormat()
			)
end
#println(ARGS[1])
#println(ARGS[2])
v = let expr = Meta.parse(ARGS[1])
    @assert expr.head == :vect
    Float32.(expr.args)
end
main(v,ARGS[2])
