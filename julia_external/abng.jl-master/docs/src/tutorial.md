```@meta
CurrentModule = ABNG
```

#  Tutorial 

## Extracting Action Matrices
For network analysis and action matrix extraction from graphs, use the "extract_matrix" function, like so:

    extract_matrix(g::SimpleGraph{Int64},numberOfNodeTypes::Int64, actionSet::Tuple(Function::action))
   
   
## Constructing Graphs from an Action Matrix 
To construct networks from a given action matrix, use the "generate_action_graph" function:

    generate_action_graph(M::Matrix{Float64}, actionSet::Tuple(Function::action), graphTargets::Vector(Float64))

Where graph targets is formatted in the following way:

    graphTargets=[nodeCount::Int64, edgeCount::Int64, localAssortivity, ]

## Defining new actions for the actionSet variable. 

Actions are defined as either a set of probabilities in a vector form, or something similar in Matrix form. The difference being 
