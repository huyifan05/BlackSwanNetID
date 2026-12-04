#Note, I should really think about splitting the matrix into actions and node probabilities. This seems to be a really REALLY wonky way to do things IMO.
#When possible, code has been refactored to store data in column major order to improve run time.

"""
    assign_node_type(n::Int64, M::Vector/Matrix{Float64})

Assigns node types to each node (each with different probability across the action space). The cumulative probability of the last row 
adds up to 1 to make sure that when a column is sampled to determine the node type, the probabilities of actions occurring are simple to compute.

These are overloaded via Multiple Dispatch to optimize to the compiler for each case: either a vector when nnt==1, or a matrix when nnt>1.
"""
function assign_node_type(n::Int64,M::Vector{Float64})
	temp=rand(n)
	csum=cumsum(M[size(M)[1],:])
	node_type=map(x->findfirst(csum.>=temp[x]),1:n)
	return(node_type)
end

function assign_node_type(n::Int64,M::Matrix{Float64})
	temp=rand(n)
	csum=cumsum(M[size(M)[1],:])
	node_type=map(x->findfirst(csum.>=temp[x]),1:n)
	return(node_type)
end

"""

    normalize_am(M::Vector/Matrix{Float64})

Normalize the action matrix by setting the CDF of each row to the probability in the final row, which is the probability it will be set
to that action type in the asssignNodeType function. 

These are overloaded via Multiple Dispatch to optimize to the compiler for each case: either a vector when nnt==1, or a matrix when nnt>1.
"""
function normalize_am(M::Vector{Float64})::Vector{Float64}
	N=M./sum(M)
	return(vcat(N,sum(N)))
end

function normalize_am(M::Matrix{Float64})::Matrix{Float64}
	temp=map(x->sum(M[:,x])/sum(M),1:size(M)[2])'
	N=deepcopy(M)
	for i in 1:size(N)[2]
		N[:,i]=N[:,i]./sum(N[:,i])
	end
	return(vcat(N,temp))
end

#Equivalent to the rowUpdate in the original R code.
"""
    pap(ActionMatrix::Matrix{Float64},NumberOfNodeTypes::Int64, ActionChoice::Int64, e::ExponentialRNG)

Perturb action probabilities for a given node type.
"""
function pap(M,nnt,choice,e)
	N=deepcopy(M)
	ntc=size(M,1)
	u=2*rand().-1
	b=M[1:ntc-1,nnt]
	b[choice]=b[choice]+u/abs(u)*rand(e)
	b[b.<0].=0
	N[1:ntc-1,nnt]=b/sum(b)
	return(N)
end

#Equivalent to the colUpdate in the original R code.
"""
    pnp(ActionMatrix::Matrix{Float64}, NodeTypeChoice::Int64, e::ExponentialRNG)

Perturb probabilities for selecting a given node type. 
"""
function pnp(M,choice,e)
	u=2*rand()-1
	ntc=size(M,1)
	b=M[ntc,:]
	b[choice]=b[choice]+u/abs(u)*rand(e)
	b[b.<0].=0
	c=b/sum(b)
	return(vcat(M[1:ntc-1,:],c'))
end
