using Pipe: @pipe
using Graphs
"""
    create_targets(g::SimpleGraph{Int64})::Tuple{Vector{Float64},Vector{Float64},Vector{Float64}}

Computes target measures for our starting graph: local clustering, local assortivity, and degree distribution.
"""
function create_targets(g::SimpleGraph{Int64})::Tuple{Vector{Float64},Vector{Float64},Vector{Float64}}
	global tarLC=local_clustering_coefficient(g,1:nv(g))
	global tarLA=local_assortivity(g)
	global tarDD=degree(g)
	return((tarLC,tarLA,tarDD))
end

"""
    starting_network(g::SimpleGraph{Int64}, edgePercent::Float64)::SimpleGraph{Int64}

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
    main(g::SimpleGraph{Int64},M::AbstractArray, BD=false)

Runs the network generation with random birth/death events at a currently defined rate of 1/10
"""
function main(g::SimpleGraph{Int64},target::SimpleGraph{Int64}, M::AbstractArray, actionSet, BD=false)
	res=Array{Float64}(undef,3)
	if BD #&& rand()>0.900
		outnet=bd_synth_alg(g,M,nodeType,actionSet)
	else
		nodeType=assign_node_type(nv(g),M)#actionList
		outnet=synth_alg(g,target,M,nodeType,actionSet)
		res=hcat(res,eval_objectives(outnet))
	end
	return(res)
end

"""
    synth_alg(g::SimpleGraph{Int64}, M::AbstractArray, nodeType, actionList::Vector)

Synthesizes the new network after the actions, and possibly the birth/death process, has occurred.
Pure function, returns edited copy of graph.
"""     
function synth_alg(g::SimpleGraph{Int64},target::SimpleGraph{Int64}, M::AbstractArray, nodeType, actionList::Vector)
	G=deepcopy(g)
	m=ne(target)
	actionMatrix=M[1:size(M)[1]-1,:]
	tmp1=map(x->sum(actionMatrix[x,:])!=0, 1:size(actionMatrix)[1])
	tmp2=Vector{Array{Float64,N} where N}(undef,8)
	cumulativeAM=cumsum(actionMatrix[tmp1,:],dims=1)
	A=actionList[tmp1]
	availableActions=length(A)
	counter=nv(G)
	iter=0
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
			if (length(edgeList)+ne(G))<=m
				map(x->add_edge!(G,edgeList[x]),1:length(edgeList))
			else
				edgeList=sample(edgeList,m-ne(G),replace=false)
				map(x->add_edge!(G,edgeList[x]),1:length(edgeList))
			end
		elseif iter>50
			add_edge!(G,sample(1:nv(G),2,replace=false)...)
		end
		if ne(G)>=m
			break
		end
		iter+=1
	end
	return(G)
end


"""
    eval_objectives(g::SimpleGraph{Int64})::Vector{Float64}

Determines how close the distributions of local_clustering, assortivity, and degree
are between the starting and target networks via the KS Statistic. Returns 0 for an
entry if the values in the vector are identical.
"""
function eval_objectives(g::SimpleGraph{Int64})::Vector{Float64}
	lc=local_clustering_coefficient(g,1:nv(g))
	la=local_assortivity(g)
	dd=degree(g)	
	if tarLC==lc
		LC=0
	else
		LC=round(ApproximateTwoSampleKSTest(tarLC,local_clustering_coefficient(g,1:nv(g))).δ;digits=7)
	end
	if tarLA==la
		LA=0
	else
		LA=round(ApproximateTwoSampleKSTest(tarLA,local_assortivity(g)).δ;digits=7)
	end
	if tarDD==dd
		DD=0
	else
		DD=round(ApproximateTwoSampleKSTest(tarDD, degree(g)).δ;digits=7)
	end
	temp=vcat(LC,LA,DD)
	replace!(x->x>1 ? 1.0 : x,temp)
	replace!(temp,NaN=>1.0)
	replace!(x->x<0.0 ? 0.0 : x, temp)
	return(temp)
end

"""
    local_assortivity(g::SimpleGraph{Int64})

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
    degree_distribution(g::SimpleGraph{Int64})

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
    update_solution_set(oldParetoFront::Matrix, effectiveSolutions)

Updates the current solution set with the computed Pareto filter.
Determines if the solution set has converged by checking if the values 
in the old Pareto filter are duplicates, implying the new solutions are
degenerate. Returns the new paretoFront, a list of effective solutions, 
and a boolean to determine if the encapsulating loop has completed.
"""
function update_solution_set(oldParetoFront::Matrix, effectiveSolutions)
	paretoFrontIndices=pareto_filter(oldParetoFront)
	effectiveSolutions=effectiveSolutions[paretoFrontIndices]
	bool=last(paretoFrontIndices)
	return (oldParetoFront[:,paretoFrontIndices], effectiveSolutions, bool)
end

""" 
    pareto_filter(x::AbstractArray)

Pareto filter computed for each row in a matrix or vector. 

Ported from the R mco package 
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
	return(io)
end

"""
    duplicated(x::AbstractArray, dims::{Int64})::Vector{Bool}

Returns a true/false value for each row/column (depending on dims) 
in a matrix if it's a duplicate. Doesn't identify the first occurrence
as a duplicate. 

Ported from R.
"""
function duplicated(x::AbstractArray,dim::Int64)::Vector{Bool}
	tf=repeat([false],size(x)[dim])
	dims=size(x)
	if(dim==2)
		x=x'
		dim=1
	end
	for i ∈ 1:(size(x,dim))-1, j∈ (i+1):size(x,dim)
		if(all(x[i,:].==x[j,:]))
			tf[j]=true
		end
	end
	return tf
end

function extract_action_matrix(tarNet,actionSet,maxNNT,sparsity=0.7, ex=1/25, numCores=24)
	global e=Exponential(ex)
	global tarLC, tarLA, tarDD = create_targets(tarNet)
	input=starting_network(tarNet, sparsity)
	nnt=1
	eff_global=[]
	PF_global=[]
	M_old=[]
	M=[]
	eff_prev=[]
	while nnt≤maxNNT
		println("Current node type exploration:", nnt)
		effNnt=[]
		pfNnt=[]
		for i∈1:3
		println("Sub-loop:",i)
			effIter=[]
			PF_Iter=[]
			j=1
			iter_max=200
			newRow=rand(length(actionSet))
			if nnt==1
				M=normalize_am(newRow)
			else
				old=eff_prev[1][1:(end-1),:]
				M=hcat(old,newRow)
				M=normalize_am(M)
			end
			push!(effIter, M)
			#Make parallel runs, then take means over the columns/rows (I think rows since julia is in column major order).
			map_data=map(x->repeat([x],numCores),[input, tarNet, M, actionSet])
			PF_iter = dat = res = @pipe pmap(main, map_data[1], map_data[2], map_data[3], map_data[4]) |>  hvncat((3),_...) |> mapslices(sum,_,dims=[2,3])./numCores |> vec

			while j ≤ iter_max
                print("\rIteration: $(j)/$(iter_max)")
				ap=exp(-j*5/iter_max)
				choice=rand(1:length(actionSet))
				while true
					M_old=M
					M=pap(M,nnt,choice,e)
					map_data=map(x->repeat([x],numCores),[input, tarNet, M, actionSet])
					res = @pipe pmap(main, map_data[1], map_data[2], map_data[3], map_data[4]) |>  hvncat((3),_...) |> mapslices(sum,_,dims=[2,3])./numCores |> vec
					PF_iter=hcat(PF_iter,res)
					push!(effIter,M)
					PF_iter, effIter, b = update_solution_set(PF_iter, effIter)
					b || break
				end

				if nnt > 1
					choice=rand(1:nnt)
					while true
						M_old=M
						M=pnp(M,choice,e)
						map_data=map(x->repeat([x],numCores),[input, tarNet, M, actionSet])
						res = @pipe pmap(main, map_data[1], map_data[2], map_data[3], map_data[4]) |>  hvncat((3),_...) |> mapslices(sum,_,dims=[2,3])./numCores |> vec
						PF_iter=hcat(PF_iter,res)
						push!(effIter,M)
						PF_iter, effIter, b = update_solution_set(PF_iter, effIter)
						b || break
					end
				end
				res = @pipe pmap(main, map_data[1], map_data[2], map_data[3], map_data[4]) |>  hvncat((3),_...) |> mapslices(sum,_,dims=[2,3])./numCores |> vec
				dat=hcat(dat,res)
				if(ap<rand(1)[1])
					M=M_old
				end
				if j==iter_max && iter_max<500#1000
					temp3=dat[:,(iter_max-99):(iter_max)]
					temp=duplicated(temp3,1)
                    println(temp)
					if(sum(1 .-temp)>1)
						iter_max+=100
					end
				end
				j+=1
			end
			push!(pfNnt,PF_iter...)
			push!(effNnt,effIter)
		end

		PF_prev, eff_prev, b= update_solution_set(reshape(pfNnt,3,:),vcat(effNnt...))
		if(PF_global==[])
			PF_global=reshape(PF_prev,3,:)
		else
			PF_global=hcat(PF_global,reshape(PF_prev,3,:))
		end

		map(x->push!(eff_global,x),eff_prev)
		#temp2=duplicated(hcat(PF_global,PF_prev),2)[(size(PF_global,2)+1):end]
		#temp4=[]
		#if sum(temp2)==0
		#	println("Solution converged before all nnt values were explored. Current nnt:",nnt)
		#	return M,PF_global[:,pareto_filter(reshape(PF_global,3,:))]
		#else
		#	eff=eff_prev[temp2]
		#	for ab ∈ 1:length(eff)
		#		push!(temp4,last(eff[ab]).>0.05)
		#	end
		#	sum(temp4)==0 && return M
		#end
		nnt+=1
	end
	#println(PF_global)
	#println(size(PF_global))
	#println(pareto_filter(reshape(PF_global,3,:)))
	#print(PF_global[:,pareto_filter(reshape(PF_global,3,:))])
	#println(size(PF_global[:,pareto_filter(reshape(PF_global,3,:))]))
	#println(eff_prev)
	#println(eff_global)
	#println(size(eff_global))
	#println(pareto_filter(reshape(PF_global,3,:)))
	temp=vcat(eff_global)[pareto_filter(reshape(PF_global,3,:))][1]
	#println(temp)
	return temp[:,temp[9,:].> 0],PF_global[:,pareto_filter(reshape(PF_global,3,:))][:,1]
end

function generate_action_graph(startingGraph,target,actionSet,actionMatrix,scoreThreshold; maxIter=1000)
	iter=1
	nodeType=assign_node_type(nv(startingGraph),actionMatrix)
	outnet=synth_alg(startingGraph,target,actionMatrix,nodeType,actionSet)
	res=eval_objectives(outnet)
	curbest=[res,outnet]
	while sum(res)>scoreThreshold && iter<=maxIter
		print(iter,"\t",sum(res),"\n")
		outnet=synth_alg(startingGraph,target,actionMatrix,nodeType,actionSet)
		res=eval_objectives(outnet)
		if(hcat(res,curbest[1])[:,pareto_filter(hcat(res,curbest[1]))]==reshape(res,:,1))
			curbest=[res,outnet]
		end
		iter+=1
	end
	return curbest[1],iter,curbest[2]#,outnet
end


## TWO SAMPLE KS-TEST

### APPROXIMATE KOLMOGOROV SMIRNOV TEST


struct ApproximateTwoSampleKSTest
    n_x::Int    # number of observations
    n_y::Int    # number of observations
    δ::Float64  # supremum of CDF differences
    δp::Float64 # supremum of the positive CDF differences
    δn::Float64 # suproemum of the negative CDF differences
end

"""
    ApproximateTwoSampleKSTest(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
Perform an asymptotic two-sample Kolmogorov–Smirnov-test of the null hypothesis that `x`
and `y` are drawn from the same distribution against the alternative hypothesis that they
come from different distributions.
Implements: [`pvalue`](@ref)
# External links
  * [Approximation of one-sided test (Encyclopedia of Mathematics)
    ](https://www.encyclopediaofmath.org/index.php/Kolmogorov-Smirnov_test)
"""
function ApproximateTwoSampleKSTest(x::AbstractVector{T}, y::AbstractVector{S}, warn=false) where {T<:Real, S<:Real}
    n_x, n_y = length(x), length(y)
    if n_x+n_y > length(unique([x; y])) && warn
        @warn("This test is inaccurate with ties")
    end
    ApproximateTwoSampleKSTest(ksstats(x, y)...)
end

testname(::ApproximateTwoSampleKSTest) = "Approximate two sample Kolmogorov-Smirnov test"

function show_params(io::IO, x::ApproximateTwoSampleKSTest, ident="")
    n = x.n_x*x.n_y/(x.n_x+x.n_y)
    println(io, ident, "number of observations:   [$(x.n_x),$(x.n_y)]")
    println(io, ident, "KS-statistic:              $(sqrt(n)*x.δ)")
end

function pvalue(x::ApproximateTwoSampleKSTest; tail=:both)
    n = x.n_x*x.n_y/(x.n_x+x.n_y)
    if tail == :left
        exp(-2*n*x.δn^2)
    elseif tail == :right
        exp(-2*n*x.δp^2)
    elseif tail == :both
        pvalue(Kolmogorov(), sqrt(n)*x.δ; tail=:right)
    else
        throw(ArgumentError("tail=$(tail) is invalid"))
    end
end

# compute supremum of differences between empirical cdfs.
function ksstats(x::AbstractVector{T}, y::AbstractVector{S}) where {T<:Real, S<:Real}
    n_x, n_y = length(x), length(y)
    sort_idx = sortperm([x; y])
    pdf_diffs = [ones(n_x)/n_x; -ones(n_y)/n_y][sort_idx]
    cdf_diffs = cumsum(pdf_diffs)
    δp = maximum(cdf_diffs)
    δn = -minimum(cdf_diffs)
    δ = max(δp, δn)
    (n_x, n_y, δ, δp, δn)
end

##### ------------------ MY ROUTINES --------------------------------

function my_main(g::SimpleGraph{Int64},edge_target::Int64, M::AbstractArray, actionSet)
	# nodeType=assign_node_type(nv(g),M)
    	nodeType=ones(Int64, nv(g))
	outnet=my_synth_alg(g,edge_target,M,nodeType,actionSet)
	#res=hcat(res,eval_objectives(outnet))
	#res=eval_objectives(outnet)
	return(outnet)
end

function my_synth_alg(g::SimpleGraph{Int64},edge_target::Int64, M::AbstractArray, nodeType, actionList::Vector)
	G=deepcopy(g)
	m=edge_target
	actionMatrix=M[1:size(M)[1]-1,:]
	tmp1=map(x->sum(actionMatrix[x,:])!=0, 1:size(actionMatrix)[1])
	tmp2=Vector{Array{Float64,N} where N}(undef,8)
	cumulativeAM=cumsum(actionMatrix[tmp1,:],dims=1)
	A=actionList[tmp1]
	availableActions=length(A)
	counter=nv(G)
	iter=0
	while true
        #print(iter,"\n")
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
			if (length(edgeList)+ne(G))<=m
				map(x->add_edge!(G,edgeList[x]),1:length(edgeList))
			else
				edgeList=sample(edgeList,m-ne(G),replace=false)
				map(x->add_edge!(G,edgeList[x]),1:length(edgeList))
			end
		elseif iter>50
			add_edge!(G,sample(1:nv(G),2,replace=false)...)
		end
		if ne(G)>=m
			break
		end
		iter+=1
	end
	return(G)
end

function compute_vertex_distances(g::SimpleGraph{Int64},D::Int64=10)
    # D = diameter(g)
    temp = 0:D
    appo = zeros(Int64, (nv(g),D+1))#*nv(g)
    for i in 1:nv(g)
        d = bellman_ford_shortest_paths(g,i).dists
        #temp = unique(sort(d))
        #temp = temp[ temp .<= D ] 
        appo[i,temp.+1] = cumsum([count(==(element),d) for element in temp])
    end
    # list comprehension is slower
    # appo = [  cumsum([count(==(element),bellman_ford_shortest_paths(g,i).dists) for element in temp]) for i in 1:nv(g) ]
    return appo
end
