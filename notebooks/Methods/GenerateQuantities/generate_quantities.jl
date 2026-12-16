### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ db7cfd04-478e-5e40-8d2d-d62b6f8841f7
md"""
# Generating quantities from existing draws

`GenerateQuantities(fitted_params = fit)` reruns only the `generated
quantities` block on the draws of an earlier run. v10's
`stan_generate_quantities(sm, chain)` took one chain of the last run; here all
chains of a result (or chosen CSV files) are handled by one CmdStan process.

This notebook runs `examples/Methods/GenerateQuantities/generate_quantities.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ c2590349-1e3d-529b-8b74-c1bfb33c33b3
using Pkg

# ╔═╡ b443028b-6928-5aab-9c7f-24fb9d5a349e
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 45019f95-34ee-5e1c-af32-835bb04b5a49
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

# ╔═╡ 20f10dcf-f065-5d0a-906d-9f2102046557
notebook_layout()

# ╔═╡ 7a4ac867-be36-5303-9bf5-74102ce912c4
TableOfContents()

# ╔═╡ d399fa0c-7aa8-5d0b-b283-a14c76f1b513
md"""
## The Stan program and the data
"""

# ╔═╡ cc4fd93f-94d5-50fa-9b77-31b331d2fbae
gq_stan = "
data {
  int<lower=0> N;
  array[N] int<lower=0> y;
}
parameters {
  real<lower=0.00001> Theta;
}
model {
  Theta ~ gamma(4, 1000);
  for (n in 1:N)
    y[n] ~ exponential(Theta);
}
generated quantities{
  real y_pred;
  y_pred = exponential_rng(Theta);
}
";

# ╔═╡ a05d4dca-1618-505b-876a-86c34bb0f2b0
gq_data = Dict("N" => 3, "y" => [100, 950, 450])

# ╔═╡ 06dc4b4a-65d2-59d3-a838-e9b2eb8ca8cd
m = StanModel("generate_quantities", gq_stan)

# ╔═╡ 3a801fff-fe6e-541d-a1c1-9906a2b16783
md"""
## Sample
"""

# ╔═╡ 6e8a8c6e-6e07-52d3-9cd6-3d7d90876193
gq_fit = stan(m; data = gq_data, seed = 1)

# ╔═╡ 6c4c36e2-2ac4-5b71-8520-5deedf17287d
summary_df(gq_fit)

# ╔═╡ 40e7daf4-4bbc-50df-8663-5eec6bc10c23
md"""
## New draws of `y_pred`, from all chains
"""

# ╔═╡ 9be10697-b08a-5160-8646-4ac20e9eb94d
gqs = stan(m, GenerateQuantities(fitted_params = gq_fit); data = gq_data, seed = 2)

# ╔═╡ 02a99c19-dab1-5214-8559-dc80510e5b3e
first(DataFrame(gqs), 5)

# ╔═╡ 6d7c083b-5c6e-56a6-b488-754de58f6bdc
md"""
## From chains 2 and 3 only
"""

# ╔═╡ c67b16eb-7f6b-507f-9775-70eb0950c2f7
gq23 = stan(m, GenerateQuantities(fitted_params = gq_fit.output_files[2:3]); data = gq_data)

# ╔═╡ ec0b91b8-c033-580b-8843-32581774e18e
y_pred = stan_variable(gqs, :y_pred)

# ╔═╡ f537ba9b-d726-54fc-b8a4-04ecd96b8471
md"""
## Plots

`Theta` is the same in both results; `y_pred` is a new, independent set of predictive draws.
"""

# ╔═╡ f1b5ea81-5467-56da-a62e-1198e2497725
plot_density(gq_fit, [:Theta])

# ╔═╡ bac1aefc-41e6-5e71-9799-8c999281768e
let
	both = vcat(DataFrame(y_pred = stan_variable(gq_fit, :y_pred), source = "sampling run"),
		DataFrame(y_pred = y_pred, source = "GenerateQuantities"))
	draw(data(both) * mapping(:y_pred, color = :source) *
		AlgebraOfGraphics.density();
		axis = (; title = "Posterior predictive draws of y"))
end

# ╔═╡ 95c40d5c-ca52-5efc-adbb-f2a5029983dd
md"""
## Checks
"""

# ╔═╡ 872f8ac8-93ab-5b9c-909d-074de2308916
@testset "generate_quantities" begin
	@test length(y_pred) == 4000
	@test stan_variable(gqs, :Theta) == stan_variable(gq_fit, :Theta)
	@test y_pred != stan_variable(gq_fit, :y_pred)
	@test mean(y_pred) ≈ 412.0 rtol = 0.3
	@test length(stan_variable(gq23, :y_pred)) == 2000
end

# ╔═╡ Cell order:
# ╟─db7cfd04-478e-5e40-8d2d-d62b6f8841f7
# ╠═c2590349-1e3d-529b-8b74-c1bfb33c33b3
# ╠═b443028b-6928-5aab-9c7f-24fb9d5a349e
# ╠═45019f95-34ee-5e1c-af32-835bb04b5a49
# ╠═20f10dcf-f065-5d0a-906d-9f2102046557
# ╠═7a4ac867-be36-5303-9bf5-74102ce912c4
# ╟─d399fa0c-7aa8-5d0b-b283-a14c76f1b513
# ╠═cc4fd93f-94d5-50fa-9b77-31b331d2fbae
# ╠═a05d4dca-1618-505b-876a-86c34bb0f2b0
# ╠═06dc4b4a-65d2-59d3-a838-e9b2eb8ca8cd
# ╟─3a801fff-fe6e-541d-a1c1-9906a2b16783
# ╠═6e8a8c6e-6e07-52d3-9cd6-3d7d90876193
# ╠═6c4c36e2-2ac4-5b71-8520-5deedf17287d
# ╟─40e7daf4-4bbc-50df-8663-5eec6bc10c23
# ╠═9be10697-b08a-5160-8646-4ac20e9eb94d
# ╠═02a99c19-dab1-5214-8559-dc80510e5b3e
# ╟─6d7c083b-5c6e-56a6-b488-754de58f6bdc
# ╠═c67b16eb-7f6b-507f-9775-70eb0950c2f7
# ╠═ec0b91b8-c033-580b-8843-32581774e18e
# ╟─f537ba9b-d726-54fc-b8a4-04ecd96b8471
# ╠═f1b5ea81-5467-56da-a62e-1198e2497725
# ╠═bac1aefc-41e6-5e71-9799-8c999281768e
# ╟─95c40d5c-ca52-5efc-adbb-f2a5029983dd
# ╠═872f8ac8-93ab-5b9c-909d-074de2308916
