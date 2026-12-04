"""
Computes target measures for our starting graph.
"""
function create_targets(g::SimpleGraph{Int64})::Tuple{Vector{Float64},Vector{Float64},Vector{Float64}}
	tarLC=local_clustering_coefficient(g,1:nv(g))
	tarLA=local_assortivity(g)
	tarDD=degree(g)
	return((tarLC,tarLA,tarDD))
end

"""
Generates a deep copy of our starting network, and prunes a defined number of edges, given
by the edgePercent parameter.
"""
function starting_network(g::SimpleGraph{Int64}, edgePercent::Float64)::SimpleGraph{Int64}
	G=deepcopy(g)
	se=sample(collect(edges(G)),floor(Int,(1-edgePercent)*ne(G)),replace=false)
	map(x->rem_edge!(G,x),se)
	return(G)
end

"""
Runs the network generation with random birth/death events at a currently defined rate of 1/10
"""
function main(g::SimpleGraph{Int64},M::AbstractArray, BD=false)
	nodeType=assign_node_type(nv(g),M)
	if BD #&& rand()>0.9
		outnet=bd_synth_alg(g,M,nodeType,actionSet)
	else
		outnet=synth_alg(g,M,nodeType,actionSet)
	end
	res=eval_objectives(outnet)
	return(outnet,res)
end

"""
Synthesizes the new network after the actions, and possibly the birth/death process, has occurred.
Pure function, returns edited copy of graph.
"""     
function synth_alg(g::SimpleGraph{Int64}, M::AbstractArray, nodeType, actionList::Vector)
	G=deepcopy(g)
	m=ne(tarNet)
	actionMatrix=M[1:size(M)[1]-1,:]
	tmp1=map(x->sum(actionMatrix[x,:])!=0, 1:size(actionMatrix)[1])
	tmp2=Vector{Array{Float64,N} where N}(undef,8)
	cumulativeAM=cumsum(actionMatrix[tmp1,:],dims=1)
	A=actionList[tmp1]
	availableActions=length(A)
	counter=nv(G)
	while true
		edgeList=Tuple{Int, Int}[]
		for i ∈ 1:length(A)
			tmp2[i]=A[i](G)
		end
		adj=adjacency_matrix(G)		
		u1=rand(counter)
		u2=rand(counter)
		n=nv(G)
		for i ∈ 1:n
			selAction=findfirst(x->x≥u1[i],cumulativeAM[:,nodeType[i]])
			tmp3=tmp2[selAction]
			if length(size(tmp3))==1 && tmp3[n]!=0 && !isnan(tmp3[n])
				push!(edgeList,(i,findfirst(x->x≥u2[i],tmp3)))
			elseif length(size(tmp3))>1 && tmp3[i,n]!=0 && !isnan(tmp3[i,n])
				push!(edgeList,(i,findfirst(x->x≥u2[i],tmp3[i,:])))
			end
		end
		if !isempty(edgeList)
			map(x->add_edge!(G,edgeList[x]),1:length(edgeList))
		end
		if ne(G)>=m
			break
		end
	end
	return(G)
end

"""
1/2 of the birth/death process. Kills n-randomly selected nodes by deleting all their edges.
Any nodes that would have been inadvertently "killed" by losing all their edges form a random edge
to keep themselves alive. Modifies input, to minimize allocations. 
"""
function kill_nodes!(g::SimpleGraph{Int64},n=1)
	if(n==0)
		return null
	end
	dead_nodes=dead(g);
	living_nodes=alive(g);
	dying=sample(living_nodes,n,replace=false);
	pairs=map(x->collect(zip(repeat([x],length(neighbors(g,x))),neighbors(g,x))),dying);
	updated_network=map(x->rem_edge!(g,x[1],x[2]),reduce(vcat,pairs))
	new_dead=dead(g);
	if(new_dead!=sort(vcat(dead_nodes,dying)))
		temp=collect(setdiff(new_dead,vcat(dead_nodes,dying)))
		temp2=sample(living_nodes,length(temp),replace=true)
		pairs2=collect(zip(temp,temp2))
		updated_network=map(x->add_edge!(g,x[1],x[2]),pairs2)	
	end	
#	new_dead=dead(g)
#	new_dead==sort(vcat(dead_nodes,dying))
#	map(x->rem_edge!(g,x[1],x[2]),dat)
end

"""
1/2 of the birth/death process. Births n-randomly selected nodes by sampling a living node,
and forcing a connection between it and a sampled dead node. Modifies input to minimize allocations.
"""
function birth_nodes!(g::SimpleGraph{Int64},n=1)
	if(n==0)
		return(g)
	end
	dead_nodes=dead(g);
	living_nodes=alive(g);
	births=sample(dead_nodes,n,replace=false);
	birthers=sample(living_nodes,length(births),replace=true)
	pairs2=collect(zip(births,birthers))
	dat=reduce(vcat,pairs2)
	if(n==1)
		add_edge!(g,dat[1],dat[2])
	else
		map(x->add_edge!(g,x[1],x[2]),dat)
	end
end

"""
Finds all living nodes in the network
Living nodes are any node with at least
one edge. This criterion can be adjusted depending
on the system in question
"""
function alive(g::SimpleGraph{Int64})::Vector{Int64}
	return(findall(x->x!=0,degree(g)))
end

"""
Finds all dead nodes in the network
Dead nodes are defined as the complement of living nodes.
"""
function dead(g::SimpleGraph{Int64})::Vector{Int64}
	return(findall(x->x==0,degree(g)))
end

"""
Extracts the Kolmogorov-Smirnov statistic from a KS-Test object.
Extension of the HypothesisTests.jl package
"""
function ks_stat(x::ApproximateTwoSampleKSTest; tail=:both)::Float64
	n = x.n_x*x.n_y/(x.n_x+x.n_y)
	return(sqrt(n)*x.δ)
end

"""
Determines how close the distributions of local_clustering, assortivity, and degree
are between the starting and target networks. 
"""
function eval_objectives(g::SimpleGraph{Int64})::Vector{Float64}
	lc=local_clustering_coefficient(g,1:nv(g))
	la=local_assortivity(g)
	dd=degree(g)	
	if tarLC==lc
		LC=0
	else
		LC=ApproximateTwoSampleKSTest(tarLC,local_clustering_coefficient(g,1:nv(g))).δ
	end
	if tarLA==la
		LA=0
	else
		LA=ApproximateTwoSampleKSTest(tarLA,local_assortivity(g)).δ
	end
	if tarDD==dd
		DD=0
	else
		DD=ApproximateTwoSampleKSTest(tarDD, degree(g)).δ
	end
	return(vcat(LC,LA,DD))
end

"""
Computes local assortivity of a network.
"""
function local_assortivity(g::SimpleGraph{Int64})
	m1=ne(g)
	n1=nv(g)
	if(m1==0)
		return(repeat([0],n1))
	end
	tmp=collect(edges(g))
	sr=map(x->x.src,tmp)
	ds=map(x->x.dst,tmp)
	tmp=hcat(sr,ds)
	d1=degree(g)
	alpha=fill(0.0,n1)
	for i in 1:m1
		alpha[tmp[i,1]]=alpha[tmp[i,1]]+(d1[sr[i]]-1)*(d1[ds[i]]-1)/(2*m1)
		alpha[tmp[i,2]]=alpha[tmp[i,2]]+(d1[sr[i]]-1)*(d1[ds[i]]-1)/(2*m1)
	end
	dd=degree_distribution(g)
	rd=map(x->x*dd[x+1]./sum((0:length(dd)-1).*dd),1:length(dd)-1)
	rd1=sum((0:length(rd)-1).*rd)
	beta=(d1.*(d1.-1).*rd1)/(2*m1)
	rd2=sum(((0:length(rd)-1).^2).*rd)
	sig=rd2-rd1.^2
	return((alpha-beta)./sig)
end

"""
Computes degree distribution of a network.
"""
function degree_distribution(g::SimpleGraph{Int64})
	m=nv(g)
	d=degree(g)
	map(x->length(
		      findall(d.==x))/m,
	    0:maximum(d))
end

"""
Updates the current solution set with the computed Pareto filter.
Determines if the solution set has converged by checking if the values 
in the old Pareto filter are duplicates, implying the new solutions are
degenerate.
"""
function update_solution_set(oldParetoFront::Matrix, effectiveSolutions)
	paretoFront=pareto_filter(oldParetoFront)
	temp=duplicated(vcat(paretoFront,oldParetoFront),1)
	temp1=temp[(size(paretoFront)[1]+1):length(temp)]
	effectiveSolutions=effectiveSolutions[temp1]
	bool=temp1[length(temp1)]
	return (paretoFront, effectiveSolutions, bool)
end

""" 
Pareto filter implementation from the mco R package 
"""
function pareto_filter(x::AbstractArray)
	d,n=size(x)
	io=repeat([true],n)
	for i∈ 1:n-1, j∈ i:n
		if i!=j && (io[i] || io[j])
			xi=x[:,i]
			xj=x[:,j]
			if all(xi<= xj) && any(xi<xj)
				io[j]=false	
			elseif all(xj<= xi) && any(xj<xi)
				io[i]=false	
			end

		end
	end
	return(x[:,io])
end


"""
Returns a true/false value for each row/column (depending on dims) 
in a matrix if it's a duplicate. Doesn't identify the first occurrence
as a duplicate. 
Ported from R.
"""
function duplicated(x::AbstractArray,dims::Int64)::Vector{Bool}
	tf=repeat([false],size(x)[dims])
	for i ∈ 1:size(x)[dims]-1, j∈ i+1:size(x)[dims]
		if(dims==2)
			x=x'
		end
		if(x[i]==x[j])
			tf[j]=true
		end
	end
	return tf
end
