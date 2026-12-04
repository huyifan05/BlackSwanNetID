#Note, I should really think about splitting the matrix into actions and node probabilities. This seems to be a really REALLY wonky way to do things IMO.

"""
Assigns node types to each node (each with different probability types across the action space). The cumulative probability of the last column
adds up to 1 to make sure that when we sample that column to determine the node type, we can easily select the probabilities.

I've refactored this to column first notation, which should provide a nice speed increase, considering this is how R and Julia store data. 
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
Normalize the action matrix by setting the CDF of each row to the probability in the final row, which is the probability it will be set
to that action type in the asssignNodeType function. 
These are overloaded via Multiple Dispatch to optimize to the compiler for each case: either a vector when nnt==1, or a matrix when nnt==2.
"""
function normalize_am(M::Vector{Float64})::Vector{Float64}
	N=M./sum(M)
	return(vcat(N,sum(N)))
end

function normalize_am(M::Matrix{Float64})::Matrix{Float64}
	N=M./sum(M)
	return(vcat(N,map(x->sum(N[:,x]),1:size(N)[2])'))
end

e=Exponential(1/25)

"""
Perturb action probabilities for a given node type. 
Equivalent to the rowUpdate in the original R code.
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

"""
Perturb probabilities for selecting a given node type. 
Equivalent to the colUpdate in the original R code.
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
