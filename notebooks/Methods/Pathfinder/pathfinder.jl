### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 629cf80c-22ec-52ff-ac35-ec8b8114d994
md"""
# Pathfinder, and starting the sampler from it

Pathfinder gives fast approximate draws from the posterior. Passed as `init`,
its draws start the sampler: one init per chain, drawn from the Pathfinder
draws.

This notebook runs `examples/Methods/Pathfinder/pathfinder.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ da51f2c7-3f51-5a99-99d6-eb8444ecfd66
using Pkg

# ╔═╡ 917b87fd-a4b4-5dec-b724-f887d76118d7
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 54e3c53c-161d-52f9-b2b2-fe0b4f4acea2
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

# ╔═╡ a069b78e-8dcc-5651-968c-9cf25f22cfc5
notebook_layout()

# ╔═╡ 5564f84e-9b34-562e-b122-8237202ce080
TableOfContents()

# ╔═╡ 4cac8488-1902-5217-b651-fc3e52faafd8
md"""
## The Stan program and the data
"""

# ╔═╡ c8fe691f-9b26-55b3-bd02-d5252f4cc559
pf_stan = "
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

# ╔═╡ 82d1f522-3c00-5894-a73e-204a18f785da
pf_data = Dict("N" => 10, "y" => [0, 1, 0, 1, 0, 0, 0, 0, 0, 1])

# ╔═╡ d2cf46a8-4ab0-5fee-be8c-e08e1c71ed54
m = StanModel("bernoulli", pf_stan)

# ╔═╡ 20b80943-5ae7-5565-932d-c1fdb1060885
md"""
## Pathfinder
"""

# ╔═╡ 0db57ebe-581c-5afe-94ea-ca579f62f28c
pf = stan(m, Pathfinder(num_paths = 4); data = pf_data, seed = 1)

# ╔═╡ d03fca70-fa07-5df7-9a4c-5320bcc503ec
mean(stan_variable(pf, :theta))

# ╔═╡ 3da088dd-4e28-5382-8ddb-b6ceeaaefc30
md"""
ESS and R̂ are not meaningful for these draws:
"""

# ╔═╡ 11bf34df-2d51-5757-8efd-a7cba1adb58d
summary_df(pf)

# ╔═╡ 62bfaec2-d4a1-552c-83a5-453b06f37609
md"""
## NUTS, started from Pathfinder
"""

# ╔═╡ 8c9596a8-c138-57bc-81ff-1445ced7cb50
pf_fit = stan(m; data = pf_data, init = pf, seed = 1)

# ╔═╡ f6db4115-0685-572e-9e77-78445d80f4ff
basename.(pf_fit.init_files)

# ╔═╡ c989eaa6-6719-59bd-9951-0aae3f61da7e
summary_df(pf_fit)

# ╔═╡ 32f71234-8a53-531f-9900-1175e8e8cb97
md"""
## The two posteriors
"""

# ╔═╡ 0eb01b27-ee8e-5f2d-8d9e-936a7afef297
let
	both = vcat(DataFrame(theta = stan_variable(pf, :theta), method = "Pathfinder"),
		DataFrame(theta = stan_variable(pf_fit, :theta), method = "NUTS, started from Pathfinder"))
	draw(data(both) * mapping(:theta, color = :method) *
		AlgebraOfGraphics.density(); figure = (; size = (750, 400)))
end

# ╔═╡ c9ef5b0c-bc5e-5fe2-b2cf-7559a42a5810
plot_trace(pf_fit, [:theta])

# ╔═╡ c729c5ac-5e03-5b7c-8e70-b61974be6793
md"""
## Checks
"""

# ╔═╡ c367f02e-b0c6-5150-a5c4-c12c01f117dc
@testset "pathfinder" begin
	@test mean(stan_variable(pf, :theta)) ≈ 0.33 atol = 0.1
	@test mean(stan_variable(pf_fit, :theta)) ≈ 0.33 rtol = 0.2
	@test length(pf_fit.init_files) == 4
end

# ╔═╡ Cell order:
# ╟─629cf80c-22ec-52ff-ac35-ec8b8114d994
# ╠═da51f2c7-3f51-5a99-99d6-eb8444ecfd66
# ╠═917b87fd-a4b4-5dec-b724-f887d76118d7
# ╠═54e3c53c-161d-52f9-b2b2-fe0b4f4acea2
# ╠═a069b78e-8dcc-5651-968c-9cf25f22cfc5
# ╠═5564f84e-9b34-562e-b122-8237202ce080
# ╟─4cac8488-1902-5217-b651-fc3e52faafd8
# ╠═c8fe691f-9b26-55b3-bd02-d5252f4cc559
# ╠═82d1f522-3c00-5894-a73e-204a18f785da
# ╠═d2cf46a8-4ab0-5fee-be8c-e08e1c71ed54
# ╟─20b80943-5ae7-5565-932d-c1fdb1060885
# ╠═0db57ebe-581c-5afe-94ea-ca579f62f28c
# ╠═d03fca70-fa07-5df7-9a4c-5320bcc503ec
# ╟─3da088dd-4e28-5382-8ddb-b6ceeaaefc30
# ╠═11bf34df-2d51-5757-8efd-a7cba1adb58d
# ╟─62bfaec2-d4a1-552c-83a5-453b06f37609
# ╠═8c9596a8-c138-57bc-81ff-1445ced7cb50
# ╠═f6db4115-0685-572e-9e77-78445d80f4ff
# ╠═c989eaa6-6719-59bd-9951-0aae3f61da7e
# ╟─32f71234-8a53-531f-9900-1175e8e8cb97
# ╠═0eb01b27-ee8e-5f2d-8d9e-936a7afef297
# ╠═c9ef5b0c-bc5e-5fe2-b2cf-7559a42a5810
# ╟─c729c5ac-5e03-5b7c-8e70-b61974be6793
# ╠═c367f02e-b0c6-5150-a5c4-c12c01f117dc
