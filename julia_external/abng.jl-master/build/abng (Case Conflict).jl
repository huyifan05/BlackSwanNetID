using LightGraphs, GraphPlot, StatsBase, LinearAlgebra, Random, Distributions, HypothesisTests

"""
Import helper functions
"""
include("actions.jl")
include("optimize.jl")
include("pure_functions.jl")


"""
Set random seed and initialize target network, and network targets for convergence.
"""
Random.seed!(777)
tarNet=erdos_renyi(50,50)
tarLC, tarLA, tarDD=create_targets(tarNet)

"""
Generate starting network by pruning the target; select action set.
"""
input=starting_network(tarNet, 0.7)
actionSet=[action1,action2,action3,action4,action5,action6,action7,action8]

"""
Specify node_type behavior: current number of node types and maximum number of node types
"""
nnt =1
max_nnt=2
numObj=1:3
eff_global=[]
PF_global=[]

while nnt≤max_nnt && true
	effNnt=[]
	pfNnt=[]
	for i∈1:3
		effIter=[]
	 	pfIter=[]
		j=1
		iter_max=200
		newRow=rand(length(actionSet))
		if nnt==1
			M=normalize_am(newRow)
		else
			M=hcat(eff_prev,newRow)
		end
		eff_iter[1]=M
		#Make parallel runs, then take means over the columns/rows.
		dat=main(input,M)

		while(j≤iter_max)
			ap=exp(-j*5/iter_max)	
			choice=rand(1:length(actionSet))
			while true
				M_old=M
				M=






		end



	end
