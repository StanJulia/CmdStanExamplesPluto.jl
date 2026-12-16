### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 55cec120-1688-5013-bb5a-6be2e5fe008a
md"""
# A posteriordb model against its reference posterior

[posteriordb](https://github.com/stan-dev/posteriordb) collects models, data
and reference posteriors. This notebook runs the centered eight schools model
from it and compares the result with the reference draws. The centered form
has divergent transitions, even with `delta = 0.95`.

This notebook runs `examples/PosteriorDB/posteriordb.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 5abbe568-0ae1-5787-ae42-f7fcb53785cd
using Pkg

# ╔═╡ 22814595-8b6c-5584-be8d-2d7de1d9b494
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 3478156e-4d36-5c38-900e-baefdeaf98be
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
	using PosteriorDB
end

# ╔═╡ 46f8566f-e21b-5ff6-8943-c4d7213a8de2
notebook_layout()

# ╔═╡ 5b8bbf0e-48c7-5e0f-a35c-8321e1a0784a
TableOfContents()

# ╔═╡ 66683a23-d215-5107-b037-7782f6554aad
md"""
## The posterior, its Stan program and its data
"""

# ╔═╡ 824c7bc1-1611-50e6-96ce-c36f58c130bd
pdb = PosteriorDB.database()

# ╔═╡ 481fe3d1-4882-53c1-af9a-9f6c2170893d
pdb_post = PosteriorDB.posterior(pdb, "eight_schools-eight_schools_centered")

# ╔═╡ 30173302-3564-5cf7-9145-2267917e4925
pdb_code = PosteriorDB.load(PosteriorDB.implementation(PosteriorDB.model(pdb_post), "stan"))

# ╔═╡ 57008c65-23c9-5522-a2e7-3242e3defc6e
Base.Text(pdb_code)

# ╔═╡ b1b6f442-1843-54fb-8e38-1d22f3a5dc4b
md"""
The data is a `Dict`, ready for `stan`:
"""

# ╔═╡ 80e0586d-4cd4-5030-b7a1-392aec744e76
pdb_data = PosteriorDB.load(PosteriorDB.dataset(pdb_post))

# ╔═╡ 5f2ad9ae-451f-599d-ac5f-df83961f8b04
md"""
## The reference posterior
"""

# ╔═╡ 49d8a4ef-3f89-5d4a-ad81-c6e2dfc39c9b
ref = DataFrame(PosteriorDB.load(PosteriorDB.reference_posterior(pdb_post)))

# ╔═╡ ca3a89c3-d9d8-5a46-932c-0dd6bebcb29e
md"""
## Sample
"""

# ╔═╡ 07a5eda8-3a76-5480-83c9-c90523d7790d
m = StanModel("eight_schools_centered", pdb_code)

# ╔═╡ e776f564-f3e4-527d-b151-72c4e915f827
pdb_fit = stan(m, Sample(delta = 0.95); data = pdb_data)

# ╔═╡ d44ca4f7-5216-5ed4-87da-409c08c53394
summary_df(pdb_fit, [:mu, :tau, :theta])

# ╔═╡ 2ac3250f-8214-566d-8aab-ea2d8dd7ef20
sampler_diagnostics(pdb_fit)

# ╔═╡ 33f98a31-95f8-56dd-9f9e-9eff31bde56e
md"""
## Against the reference
"""

# ╔═╡ a72a243d-0e4c-56fd-a2f0-91e33df494a6
let
	ours = draws_long(pdb_fit, [:mu, :tau])
	ours[!, :source] .= "CmdStan.jl"
	theirs = vcat(DataFrame(parameter = "mu", value = reduce(vcat, ref.mu)),
		DataFrame(parameter = "tau", value = reduce(vcat, ref.tau)))
	theirs[!, :source] .= "posteriordb reference"
	rows = vcat(select(ours, :parameter, :value, :source), theirs)
	draw(data(rows) * mapping(:value, color = :source, layout = :parameter) *
		AlgebraOfGraphics.density();
		facet = (; linkxaxes = :none, linkyaxes = :none), figure = (; size = (950, 380)))
end

# ╔═╡ 69fcb6bd-3d8e-54c8-9856-b34c1cfe66f5
plot_pairs(pdb_fit, "theta.1", "tau")

# ╔═╡ 2c8355ef-cd28-5088-85ac-f8967ee289cb
md"""
## Checks
"""

# ╔═╡ e5d5b1a2-0d79-52b9-a805-1084faa6fe21
@testset "posteriordb" begin
	@test mean(stan_variable(pdb_fit, :mu)) ≈ mean(reduce(vcat, ref.mu)) atol = 1.5
end

# ╔═╡ Cell order:
# ╟─55cec120-1688-5013-bb5a-6be2e5fe008a
# ╠═5abbe568-0ae1-5787-ae42-f7fcb53785cd
# ╠═22814595-8b6c-5584-be8d-2d7de1d9b494
# ╠═3478156e-4d36-5c38-900e-baefdeaf98be
# ╠═46f8566f-e21b-5ff6-8943-c4d7213a8de2
# ╠═5b8bbf0e-48c7-5e0f-a35c-8321e1a0784a
# ╟─66683a23-d215-5107-b037-7782f6554aad
# ╠═824c7bc1-1611-50e6-96ce-c36f58c130bd
# ╠═481fe3d1-4882-53c1-af9a-9f6c2170893d
# ╠═30173302-3564-5cf7-9145-2267917e4925
# ╠═57008c65-23c9-5522-a2e7-3242e3defc6e
# ╟─b1b6f442-1843-54fb-8e38-1d22f3a5dc4b
# ╠═80e0586d-4cd4-5030-b7a1-392aec744e76
# ╟─5f2ad9ae-451f-599d-ac5f-df83961f8b04
# ╠═49d8a4ef-3f89-5d4a-ad81-c6e2dfc39c9b
# ╟─ca3a89c3-d9d8-5a46-932c-0dd6bebcb29e
# ╠═07a5eda8-3a76-5480-83c9-c90523d7790d
# ╠═e776f564-f3e4-527d-b151-72c4e915f827
# ╠═d44ca4f7-5216-5ed4-87da-409c08c53394
# ╠═2ac3250f-8214-566d-8aab-ea2d8dd7ef20
# ╟─33f98a31-95f8-56dd-9f9e-9eff31bde56e
# ╠═a72a243d-0e4c-56fd-a2f0-91e33df494a6
# ╠═69fcb6bd-3d8e-54c8-9856-b34c1cfe66f5
# ╟─2c8355ef-cd28-5088-85ac-f8967ee289cb
# ╠═e5d5b1a2-0d79-52b9-a805-1084faa6fe21
