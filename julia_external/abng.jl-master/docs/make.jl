push!(LOAD_PATH, "../src/")
using ABNG
using Documenter

DocMeta.setdocmeta!(ABNG, :DocTestSetup, :(using ABNG); recursive=true)

makedocs(;
    modules=[ABNG],
    authors="John Biechele-Speziale <johnabs@mailbox.org> and contributors",
    repo="https://gitlab.com/ABNG/ABNG.jl/blob/{commit}{path}#{line}",
    sitename="ABNG.jl",
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://abng.gitlab.io/abng.jl",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
        "Basic Tutorial" => "tutorial.md",
        "Manual" => Any[ 
		"Action Definitions" => "actions.md",
		"Action Matrix" => "actionmatrix.md",
		"Simulations" => "simulation.md",
	],
        "Functions" => "functions.md",
    ],
)
