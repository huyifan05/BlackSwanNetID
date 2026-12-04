function action1(g::SimpleGraph{Int64},cum=true)::Vector{Float64}
	deg=degree(g)
	d2=replace((adjacency_matrix(g)*deg)./deg,NaN=>0)
	return(cumsum(d2./sum(d2)))
end

function action2(g::SimpleGraph{Int64},cum=true)::Vector{Float64}
	deg=degree(g)	
	return(cumsum(deg/sum(deg)))
end

function action3(g::SimpleGraph{Int64},cum=true)::Vector{Float64}
	pr=pagerank(g)
	return(cumsum(pr/sum(pr)))
end

function action4(g::SimpleGraph{Int64},cum=true)::Vector{Float64}
	bc=betweenness_centrality(g,normalize=false)
	return(cumsum(bc/sum(bc)))
end

function action5(g::SimpleGraph{Int64},cum=true)::Matrix{Float64}
	adj=adjacency_matrix(g)	
	a2=adj*adj
	a3=zeros(nv(g),nv(g))
	a3[findall(x->x>0,a2-adj)] .= 1
	a3[diagind(a3)] .= 0
	sec_nei=cumsum(replace(a3./sum(a3,dims=2),NaN=>0),dims=2)
	return(sec_nei)
end

function action6(g::SimpleGraph{Int64},cum=true)::Matrix{Float64}
	neighbor_list=map(x->neighbors(g,x),1:nv(g))
	pairwise=map(x->collect(zip(repeat([x],length(neighbor_list)),neighbor_list)),neighbor_list)
	ilog=replace(map(y->map(x->inv_log(g,x),pairwise[[y]][1]),1:length(pairwise)),Int64[]=>repeat([0.0],length(pairwise)))
	ilog=permutedims(reshape(hcat(ilog...), (length(ilog[1]), length(ilog))))
	ilog[diagind(ilog)] .= 0
	sec_nei=cumsum(replace(ilog./sum(ilog,dims=2),NaN=>0),dims=2)
	return(sec_nei)
end

function action7(g::SimpleGraph{Int64},cum=true)::Matrix{Float64}
	neighbor_list=map(x->neighbors(g,x),1:nv(g))
	pairwise=map(x->collect(zip(repeat([x],length(neighbor_list)),neighbor_list)),neighbor_list)
	jaccard=replace(map(y->map(x->jacc(x),pairwise[[y]][1]),1:length(pairwise)),Int64[]=>repeat([0.0],length(pairwise)))
	jaccard=permutedims(reshape(hcat(jaccard...), (length(jaccard[1]), length(jaccard))))
	jaccard[diagind(jaccard)] .= 0
	sec_nei=cumsum(replace(jaccard./sum(jaccard,dims=2),NaN=>0),dims=2)
	return(sec_nei)
end

function action8(g::SimpleGraph{Int64},cum=true)::Vector{Float64}
	return(repeat([0],nv(g)))
end

function jacc(x::Tuple{Vector{Int64},Vector{Int64}})::Float64
	a=x[1]
	b=x[2]
	return(length(intersect(a,b))/length(union(a,b)))	
end

function inv_log(g::SimpleGraph{Int64},x::Tuple{Vector{Int64},Vector{Int64}})::Float64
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


##Backup action 6 and 7 just in case
#function action7(g::SimpleGraph{Int64},cum=true)::Matrix{Float64}
#	neighbor_list=map(x->neighbors(g,x),1:nv(g))
#	pairwise=map(x->collect(zip(repeat([x],length(neighbor_list)),neighbor_list)),neighbor_list)
#	jaccard=replace(map(y->map(x->jacc(x),pairwise[[y]][1]),1:length(pairwise)),Int64[]=>repeat([0.0],length(pairwise)))
#	jaccard=permutedims(reshape(hcat(jaccard...), (length(jaccard[1]), length(jaccard))))
#	jaccard[diagind(jaccard)] .= 0
#	sec_nei=cumsum(replace(jaccard./sum(jaccard,dims=2),NaN=>0),dims=2)
#	return(sec_nei)
#end
#
#function action6(g::SimpleGraph{Int64},cum=true)::Matrix{Float64}
#	neighbor_list=map(x->neighbors(g,x),1:nv(g))
#	pairwise=map(x->collect(zip(repeat([x],length(neighbor_list)),neighbor_list)),neighbor_list)
#	ilog=replace(map(y->map(x->invlog(g,x),pairwise[[y]][1]),1:length(pairwise)),Int64[]=>repeat([0.0],length(pairwise)))
#	ilog=permutedims(reshape(hcat(ilog...), (length(ilog[1]), length(ilog))))
#	ilog[diagind(ilog)] .= 0
#	sec_nei=cumsum(replace(ilog./sum(ilog,dims=2),NaN=>0),dims=2)
#	return(sec_nei)
#end
##
