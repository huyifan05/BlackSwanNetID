include("abng_loader.jl")

function main(arr,filename,frac)
    open(filename,"w") do f
        JSON.print(f, model(arr,frac))
end
end
println(ARGS[1])
#println(ARGS[2])
v = let expr = Meta.parse(ARGS[1])
    @assert expr.head == :vect
    Float32.(expr.args)
end
main(v, ARGS[2], tryparse(Float64,ARGS[3]))
