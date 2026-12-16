### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ eaf7e278-7f39-5f54-8d5f-f8da4ffc8106
md"""
# The Diagnose method: checking gradients

CmdStan's `diagnose` method compares the model's gradients (from automatic
differentiation) with finite differences, at a random point. This checks a
model's implementation, not a sampler run (for that, see the funnel notebook).

This notebook runs `examples/Methods/Diagnose/diagnose.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 65763250-5cc7-5f78-805d-1411016adfa4
using Pkg

# ╔═╡ acb084f7-8bef-5f21-9ce8-2e51e29a5d5a
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 162cb5a6-615a-5ab0-b873-b6741f77f14e
begin
	# Stan, and the examples' data files
	using CmdStan, CmdStanExamples
	# Results as tables
	using DataFrames, MCMCChains, Statistics
	# Graphics
	using CairoMakie, AlgebraOfGraphics
	# Plot helpers of this project, Pluto widgets, checks
	using CmdStanExamplesPluto, PlutoUI, Test
	# Page layout, from the StatisticalRethinking support package
	using StatisticalRethinkingCmdStanPlutoSupport: notebook_layout
end

# ╔═╡ 18fec590-7064-5dfb-8433-4efe9e1c3796
notebook_layout()

# ╔═╡ 48eb1810-5bb0-5b6a-83de-c2df405c4ce7
TableOfContents()

# ╔═╡ b84b6adb-3a29-5411-827d-d5610a2f8329
md"""
## The Stan program and the data
"""

# ╔═╡ 24849ad3-2727-53b5-a56f-d67ff91d9b8a
diag_stan = "
data {
  int<lower=1> N;
  array[N] int<lower=0,upper=1> y;
}
parameters {
  real<lower=0,upper=1> theta;
}
model {
  theta ~ beta(1,1);
  y ~ bernoulli(theta);
}
";

# ╔═╡ 5e354919-0e7e-56fd-8cad-6ef6d98c9b7e
diag_data = Dict("N" => 10, "y" => [0, 1, 0, 1, 0, 0, 0, 0, 0, 1])

# ╔═╡ 92c6ebca-f2ff-5ff4-8cda-08a0ad4bb7eb
m = StanModel("bernoulli", diag_stan)

# ╔═╡ 65e0b11d-5c26-5aa5-b942-fafb3ad5209b
md"""
## Run `Diagnose`
"""

# ╔═╡ 3049b844-4ab3-5489-8a7e-2a707df78650
diag_result = stan(m, Diagnose(); data = diag_data)

# ╔═╡ f53aef96-fd3f-5e9e-b947-ab0c0f6eeff7
md"""
The comparison, one row per parameter (on the unconstrained scale):
"""

# ╔═╡ 67d5b7bf-fe57-5bf1-9f4b-0a97ce8fd04b
gradients = DataFrame(diag_result)

# ╔═╡ 9e0dcca6-547b-508b-9b2b-0623bc9f4a99
let
	long = stack(select(gradients, :param_idx, :model, :finite_diff), [:model, :finite_diff];
		variable_name = :how, value_name = :gradient)
	draw(data(long) * mapping(:param_idx => nonnumeric => "parameter index", :gradient,
		dodge = :how, color = :how) * visual(BarPlot);
		axis = (; title = "Autodiff (model) vs finite-difference gradient"),
		figure = (; size = (600, 400)))
end

# ╔═╡ f438b16b-dff1-5d11-b2f3-f3b22d1a1d41
md"""
## Checks
"""

# ╔═╡ 0436f9fb-2af0-5df9-a2eb-203051271889
@testset "Diagnose" begin
	@test all(abs.(gradients.error) .< 1e-6)
end

# ╔═╡ Cell order:
# ╟─eaf7e278-7f39-5f54-8d5f-f8da4ffc8106
# ╠═65763250-5cc7-5f78-805d-1411016adfa4
# ╠═acb084f7-8bef-5f21-9ce8-2e51e29a5d5a
# ╠═162cb5a6-615a-5ab0-b873-b6741f77f14e
# ╠═18fec590-7064-5dfb-8433-4efe9e1c3796
# ╠═48eb1810-5bb0-5b6a-83de-c2df405c4ce7
# ╟─b84b6adb-3a29-5411-827d-d5610a2f8329
# ╠═24849ad3-2727-53b5-a56f-d67ff91d9b8a
# ╠═5e354919-0e7e-56fd-8cad-6ef6d98c9b7e
# ╠═92c6ebca-f2ff-5ff4-8cda-08a0ad4bb7eb
# ╟─65e0b11d-5c26-5aa5-b942-fafb3ad5209b
# ╠═3049b844-4ab3-5489-8a7e-2a707df78650
# ╟─f53aef96-fd3f-5e9e-b947-ab0c0f6eeff7
# ╠═67d5b7bf-fe57-5bf1-9f4b-0a97ce8fd04b
# ╠═9e0dcca6-547b-508b-9b2b-0623bc9f4a99
# ╟─f438b16b-dff1-5d11-b2f3-f3b22d1a1d41
# ╠═0436f9fb-2af0-5df9-a2eb-203051271889
