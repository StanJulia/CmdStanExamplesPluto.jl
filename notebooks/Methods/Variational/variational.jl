### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 50eca435-30ce-5e1f-b555-de1780a75c58
md"""
# Variational inference (ADVI)

ADVI fits a normal approximation on the unconstrained scale. Its draws are
compared with the exact posterior `Beta(4, 8)`.

This notebook runs `examples/Methods/Variational/variational.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 8f4812cb-13e2-57e1-846f-19dc968e697f
using Pkg

# ╔═╡ ad5330c9-8fa5-5457-a6bc-03e9a07c9f79
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 2152e925-e23c-57b1-b7a3-97b48ff05ad7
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
	# Used by this example
	using Distributions
end

# ╔═╡ 72b0cca1-dc94-5c46-a04a-92e0cc19a3f3
notebook_layout()

# ╔═╡ 6c369198-92b5-5551-b70a-3457895fdc44
TableOfContents()

# ╔═╡ f80dc079-9721-5fcc-acb8-754b0f98f669
md"""
## The Stan program and the data
"""

# ╔═╡ 2465f011-b973-5dd4-8d0e-ddb0d817b7ac
vi_stan = "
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

# ╔═╡ 5f15fd42-9932-537a-a7a3-198e9aa09922
vi_data = Dict("N" => 10, "y" => [0, 1, 0, 1, 0, 0, 0, 0, 0, 1])

# ╔═╡ 6862f29e-cca8-516a-87c6-e092e7ab1439
m = StanModel("bernoulli", vi_stan)

# ╔═╡ 5cb3d733-c61b-5b28-9b89-a2fef5b988eb
md"""
## Run ADVI
"""

# ╔═╡ 8f8ad660-6bcc-5c0b-9bff-5ecea4bde0b4
vi = stan(m, Variational(output_samples = 2000); data = vi_data, seed = 1)

# ╔═╡ 6614304f-ac64-52a6-9ecc-6f0f2950cad8
md"""
The approximation's mean:
"""

# ╔═╡ 6b43a7eb-7cea-5fe1-ab0b-1f5b7e6f1443
variational_params(vi)

# ╔═╡ 2bd5e640-c9fb-5148-b5ce-3bbcfaa0a471
md"""
Draws from the approximation:
"""

# ╔═╡ ff31575f-d0df-5975-9feb-9854b2b36a3c
first(DataFrame(vi), 5)

# ╔═╡ 8eb458f7-9a36-54e4-b922-108d277b1bed
md"""
ESS and R̂ are not meaningful for these draws:
"""

# ╔═╡ 97bfe30b-9b6f-5389-b138-a8957910f8c3
summary_df(vi)

# ╔═╡ 6e3297b4-a882-5936-afc7-3d0ee86437a7
md"""
## Against the exact posterior
"""

# ╔═╡ 127fffe2-d842-542a-9441-646f593258b8
let
	theta = stan_variable(vi, :theta)
	x = range(0, 1; length = 201)
	exact = DataFrame(theta = x, density = pdf.(Beta(4, 8), x))
	plt = data(DataFrame(theta = theta)) * mapping(:theta) *
			AlgebraOfGraphics.histogram(; bins = 40, normalization = :pdf) +
		data(exact) * mapping(:theta, :density) * visual(Lines; color = :red, linewidth = 2)
	draw(plt; axis = (; ylabel = "density",
		title = "ADVI draws (bars) and the exact Beta(4, 8) posterior (red)"))
end

# ╔═╡ 8ac538b7-ea9f-584d-b92a-229927773c85
md"""
## Checks
"""

# ╔═╡ 3ee90e0b-9cc2-5f70-99c1-580d800f8b9c
@testset "variational" begin
	@test length(stan_variable(vi, :theta)) == 2000
	@test mean(stan_variable(vi, :theta)) ≈ 0.33 atol = 0.1
end

# ╔═╡ Cell order:
# ╟─50eca435-30ce-5e1f-b555-de1780a75c58
# ╠═8f4812cb-13e2-57e1-846f-19dc968e697f
# ╠═ad5330c9-8fa5-5457-a6bc-03e9a07c9f79
# ╠═2152e925-e23c-57b1-b7a3-97b48ff05ad7
# ╠═72b0cca1-dc94-5c46-a04a-92e0cc19a3f3
# ╠═6c369198-92b5-5551-b70a-3457895fdc44
# ╟─f80dc079-9721-5fcc-acb8-754b0f98f669
# ╠═2465f011-b973-5dd4-8d0e-ddb0d817b7ac
# ╠═5f15fd42-9932-537a-a7a3-198e9aa09922
# ╠═6862f29e-cca8-516a-87c6-e092e7ab1439
# ╟─5cb3d733-c61b-5b28-9b89-a2fef5b988eb
# ╠═8f8ad660-6bcc-5c0b-9bff-5ecea4bde0b4
# ╟─6614304f-ac64-52a6-9ecc-6f0f2950cad8
# ╠═6b43a7eb-7cea-5fe1-ab0b-1f5b7e6f1443
# ╟─2bd5e640-c9fb-5148-b5ce-3bbcfaa0a471
# ╠═ff31575f-d0df-5975-9feb-9854b2b36a3c
# ╟─8eb458f7-9a36-54e4-b922-108d277b1bed
# ╠═97bfe30b-9b6f-5389-b138-a8957910f8c3
# ╟─6e3297b4-a882-5936-afc7-3d0ee86437a7
# ╠═127fffe2-d842-542a-9441-646f593258b8
# ╟─8ac538b7-ea9f-584d-b92a-229927773c85
# ╠═3ee90e0b-9cc2-5f70-99c1-580d800f8b9c
