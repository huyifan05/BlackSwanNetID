"""
    action1(g::LightGraphs.SimpleGraph{Int64})::AbstractVector{Float64}

Computes the probability of a node forming an edge based on the average degree of neighbors.
"""
function action1(g::SimpleGraph{Int64};cum=true)::AbstractVector{Float64}
	deg=degree(g)
	d2=replace((adjacency_matrix(g)*deg)./deg,NaN=>0)
	if cum
		return(cumsum(d2./sum(d2)))
	else
		return(d2./sum(d2))
	end
end

"""
    action2(g::LightGraphs.SimpleGraph{Int64})::AbstractVector{Float64}

Computes the probability of a node forming an edge based on the degree of neighbors.
"""
function action2(g::SimpleGraph{Int64};cum=true)::AbstractVector{Float64}
	deg=degree(g)
	if cum
		return(cumsum(deg/sum(deg)))
	else
		return(deg/sum(deg))
	end
end

"""
    action3(g::LightGraphs.SimpleGraph{Int64})::AbstractVector{Float64}

Computes the probability of a node forming an edge based on the page rank score of neighbors.
"""
function action3(g::SimpleGraph{Int64};cum=true)::AbstractVector{Float64}
	pr=pagerank(g)
	if cum
	return(cumsum(pr/sum(pr)))
	else
	return(pr/sum(pr))
	end
end

"""
    action4(g::LightGraphs.SimpleGraph{Int64})::AbstractVector{Float64}

Computes the probability of a node forming an edge based on vertex betweenness of neighbors.
"""
function action4(g::SimpleGraph{Int64};cum=true)::AbstractVector{Float64}
	bc=betweenness_centrality(g,normalize=false)
	if cum
		return(cumsum(bc/sum(bc)))
	else
		return(bc/sum(bc))
	end
end

"""
    action5(g::LightGraphs.SimpleGraph{Int64})::Matrix{Float64}

Computes the probability of a node forming an edge with a second neighbor, i.e. triadic closure.
"""
function action5(g::SimpleGraph{Int64};cum=true)::Matrix{Float64}
	adj=adjacency_matrix(g)	
	a2=adj*adj
	a3=zeros(nv(g),nv(g))
	a3[findall(x->x>0,a2-adj)] .= 1
	a3[diagind(a3)] .= 0
	if cum
		sec_nei=cumsum(replace(a3./sum(a3,dims=2),NaN=>0),dims=2)
	else
		sec_nei=replace(a3./sum(a3,dims=2),NaN=>0)
	end
	return(sec_nei)
end

"""
    action6(g::LightGraphs.SimpleGraph{Int64})::Matrix{Float64}

Computes the probability of a node forming an edge based on the inverse log-weighted similarity of neighbors.
"""
function action6(g::SimpleGraph{Int64};cum=true)::Matrix{Float64}
	neighbor_list=map(x->neighbors(g,x),1:nv(g))
	pairwise=map(x->collect(zip(repeat([x],length(neighbor_list)),neighbor_list)),neighbor_list)
	ilog=replace(map(y->map(x->inv_log(g,x),pairwise[[y]][1]),1:length(pairwise)),Int64[]=>repeat([0.0],length(pairwise)))
	ilog=permutedims(reshape(hcat(ilog...), (length(ilog[1]), length(ilog))))
	ilog[diagind(ilog)] .= 0
	if cum
		sec_nei=cumsum(replace(ilog./sum(ilog,dims=2),NaN=>0),dims=2)
	else
		sec_nei=replace(ilog./sum(ilog,dims=2),NaN=>0)
	end
	return(sec_nei)
end

"""
    action7(g::LightGraphs.SimpleGraph{Int64})::Matrix{Float64}

Computes the probability of a node forming an edge based on the Jaccard similarity of neighbors.
"""
function action7(g::SimpleGraph{Int64};cum=true)::Matrix{Float64}
	neighbor_list=map(x->neighbors(g,x),1:nv(g))
	pairwise=map(x->collect(zip(repeat([x],length(neighbor_list)),neighbor_list)),neighbor_list)
	jaccard=replace(map(y->map(x->jacc(x),pairwise[[y]][1]),1:length(pairwise)),Int64[]=>repeat([0.0],length(pairwise)))
	jaccard=permutedims(reshape(hcat(jaccard...), (length(jaccard[1]), length(jaccard))))
	jaccard[diagind(jaccard)] .= 0
	if cum
		sec_nei=cumsum(replace(jaccard./sum(jaccard,dims=2),NaN=>0),dims=2)
	else
		sec_nei=replace(jaccard./sum(jaccard,dims=2),NaN=>0)
	end
	return(sec_nei)
end

"""
    action8(g::LightGraphs.SimpleGraph{Int64})::AbstractVector{Float64}

Sets the probability of forming any edge to 0 for the given node, during this round in the simulation.
"""
function action8(g::SimpleGraph{Int64})::AbstractVector{Float64}
	return(repeat([0],nv(g)))
end

"""
    action9(g::LightGraphs.SimpleGraph{Int64})::AbstractVector{Float64}

Computes the probability of a node forming an edge based on a sigmoid of the degree of neighbors.
"""
function action9(g::SimpleGraph{Int64};cum=true)::AbstractVector{Float64}
	deg=1. ./(1. .+exp.((degree(g).-1.5)./0.1))
	if cum
		return(cumsum(deg/sum(deg)))
	else
		return(deg/sum(deg))
	end
end

"""
    action10(g::LightGraphs.SimpleGraph{Int64})::AbstractVector{Float64}

Computes the probability of a node forming an edge based on the exp of -degree of neighbors.
"""
function action10(g::SimpleGraph{Int64};cum=true)::AbstractVector{Float64}
	deg=exp.(.-degree(g))
	if cum
		return(cumsum(deg/sum(deg)))
	else
		return(deg/sum(deg))
	end
end

"""
    jacc(x::Tuple{AbstractVector{Int64}},AbstractVector{Int64}})::Float64

Computes the jaccard similarity between two AbstractVectors. 
"""
function jacc(x::Tuple{AbstractVector{Int64},AbstractVector{Int64}})::Float64
	a=x[1]
	b=x[2]
	return(length(intersect(a,b))/length(union(a,b)))	
end

"""
    inv_log(g::LightGraphs.SimpleGraph{Int64},x::Tuple{AbstractVector{Int64}},AbstractVector{Int64}})::Float64

Computes the inverse-weighted log similarity between two nodes given a graph and a Tuple of neighbor lists. 
"""
function inv_log(g::SimpleGraph{Int64},x::Tuple{AbstractVector{Int64},AbstractVector{Int64}})::Float64
	a=x[1]
	b=x[2]
	c=intersect(a,b)
	if(c==[])
		return(0.0)
	else
		deg=map(x->1/log(degree(g,x)),collect(Set(c)))
		return(sum(deg))
	end
end
