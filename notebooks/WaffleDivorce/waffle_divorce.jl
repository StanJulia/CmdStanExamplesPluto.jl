### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ e3773a4c-bb59-5e98-9483-8bea871943d4
md"""
# Divorce rate and age at marriage (Statistical Rethinking m5.1)

The divorce rate of the 50 US states on the median age at marriage, both
standardized. The program also computes the pointwise log likelihood.

This notebook runs `examples/WaffleDivorce/waffle_divorce.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 6da0354e-382d-5c98-92eb-e36e2672e668
using Pkg

# ╔═╡ 6bfeb179-1fba-5470-9be1-2a136e5af143
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ aeec056c-ac8d-5989-bc3f-ba4a4884a49c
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
	using CSV, StatsBase
end

# ╔═╡ 4d9561f4-7849-5306-9e4f-2922d9fbb003
notebook_layout()

# ╔═╡ aafa35d6-bb35-5206-bade-1ba009f557b2
TableOfContents()

# ╔═╡ 0b52b978-1ce6-56ba-8560-ee9b3e71070e
md"""
## The data
"""

# ╔═╡ 9fc47d91-93eb-5fe7-9e7b-3d92cda6d01c
waffle = let
	df = CSV.read(data_path("WaffleDivorce.csv"), DataFrame)
	df.D = zscore(df.Divorce)
	df.M = zscore(df.Marriage)
	df.A = zscore(df.MedianAgeMarriage)
	df
end

# ╔═╡ 1e3f092a-fa9f-5906-a88a-6e6d177b7867
waffle_data = (N = nrow(waffle), D = waffle.D, A = waffle.A, M = waffle.M)

# ╔═╡ 954f72d8-f740-514f-bd3a-ad19920e1188
md"""
## The Stan program
"""

# ╔═╡ 07a8f83d-f783-5ac4-8cda-9a8b7b6ff360
m5_1_stan = "
data {
  int < lower = 1 > N; // Sample size
  vector[N] D; // Outcome
  vector[N] A; // Predictor
}
parameters {
  real a; // Intercept
  real bA; // Slope (regression coefficients)
  real < lower = 0 > sigma;    // Error SD
}
transformed parameters {
  vector[N] mu;
  for (i in 1:N)
    mu[i] = a + bA * A[i];
}
model {
  a ~ normal(0, 0.2);
  bA ~ normal(0, 0.5);
  sigma ~ exponential(1);
  D ~ normal(mu , sigma);
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N)
    log_lik[i] = normal_lpdf(D[i] | mu[i], sigma);
}
";

# ╔═╡ 91813cea-a56a-5cfb-a7f5-17ce5c88ca50
md"""
## Sample
"""

# ╔═╡ 34f39313-9d9d-52da-a92d-d2dedeee23f3
m5_1s = StanModel("m5.1s", m5_1_stan)

# ╔═╡ a61ec34b-eb25-56fd-8b28-a220bdb9ca51
waffle_fit = stan(m5_1s; data = waffle_data)

# ╔═╡ dd5bcdfc-1da8-54c8-8439-5b742d2111f9
md"""
## Summary
"""

# ╔═╡ 914698c0-29bf-5bdd-a064-7c7c7cdf0c4a
summary_df(waffle_fit, [:a, :bA, :sigma])

# ╔═╡ bd81e656-21cf-5c60-883d-9820e7a74c84
nt = stan_variables(waffle_fit)

# ╔═╡ 20cfbb18-e4ee-5ba1-aadf-1ff0ebb89faa
map(x -> (mean = mean(x), sd = std(x)), (a = nt.a, bA = nt.bA, sigma = nt.sigma))

# ╔═╡ 47cbd9d3-b626-54bc-ad8c-b75cf9932f28
Chains(waffle_fit)

# ╔═╡ 247bc8bf-dc63-5f39-a580-7aa5d52c5836
md"""
## Plots
"""

# ╔═╡ 9d16e7c6-b7a6-5af8-91a2-f00507802083
plot_density(waffle_fit, [:a, :bA, :sigma])

# ╔═╡ ffb527b9-82fc-56d4-8538-f68d3c6dc73f
plot_trace(waffle_fit, [:a, :bA, :sigma])

# ╔═╡ bc91ef40-657a-5286-b803-2d7af829a4f9
md"""
## The regression line

The posterior mean of `mu` and its 90% interval, with the states' data.
"""

# ╔═╡ ea73e189-bb08-5ba2-953c-2f428fd74da3
let
	mu = stan_variable(waffle_fit, :mu)
	band = sort(DataFrame(A = waffle.A, mu_mean = vec(mean(mu; dims = 1)),
		lower = [quantile(c, 0.05) for c in eachcol(mu)],
		upper = [quantile(c, 0.95) for c in eachcol(mu)]), :A)
	x = :A => "median age at marriage (standardized)"
	y = "divorce rate (standardized)"
	plt = data(band) * mapping(x, :lower => y, :upper => y) * visual(Band; alpha = 0.3) +
		data(band) * mapping(x, :mu_mean => y) * visual(Lines; linewidth = 2) +
		data(waffle) * mapping(x, :D => y) * visual(Scatter)
	draw(plt; figure = (; size = (750, 480)))
end

# ╔═╡ cb90b8f6-eefb-5bd1-89b7-f368fba4d0eb
md"""
## Checks

Statistical Rethinking: `a` ≈ 0, `bA` ≈ -0.57, `sigma` ≈ 0.82.
"""

# ╔═╡ 4991923d-a92a-5276-a6d1-99d15ba19541
@testset "waffle_divorce" begin
	@test mean(nt.a) ≈ 0 atol = 0.1
	@test mean(nt.bA) ≈ -0.57 atol = 0.1
	@test mean(nt.sigma) ≈ 0.82 atol = 0.1
	@test size(nt.log_lik) == (4000, 50)
end

# ╔═╡ Cell order:
# ╟─e3773a4c-bb59-5e98-9483-8bea871943d4
# ╠═6da0354e-382d-5c98-92eb-e36e2672e668
# ╠═6bfeb179-1fba-5470-9be1-2a136e5af143
# ╠═aeec056c-ac8d-5989-bc3f-ba4a4884a49c
# ╠═4d9561f4-7849-5306-9e4f-2922d9fbb003
# ╠═aafa35d6-bb35-5206-bade-1ba009f557b2
# ╟─0b52b978-1ce6-56ba-8560-ee9b3e71070e
# ╠═9fc47d91-93eb-5fe7-9e7b-3d92cda6d01c
# ╠═1e3f092a-fa9f-5906-a88a-6e6d177b7867
# ╟─954f72d8-f740-514f-bd3a-ad19920e1188
# ╠═07a8f83d-f783-5ac4-8cda-9a8b7b6ff360
# ╟─91813cea-a56a-5cfb-a7f5-17ce5c88ca50
# ╠═34f39313-9d9d-52da-a92d-d2dedeee23f3
# ╠═a61ec34b-eb25-56fd-8b28-a220bdb9ca51
# ╟─dd5bcdfc-1da8-54c8-8439-5b742d2111f9
# ╠═914698c0-29bf-5bdd-a064-7c7c7cdf0c4a
# ╠═bd81e656-21cf-5c60-883d-9820e7a74c84
# ╠═20cfbb18-e4ee-5ba1-aadf-1ff0ebb89faa
# ╠═47cbd9d3-b626-54bc-ad8c-b75cf9932f28
# ╟─247bc8bf-dc63-5f39-a580-7aa5d52c5836
# ╠═9d16e7c6-b7a6-5af8-91a2-f00507802083
# ╠═ffb527b9-82fc-56d4-8538-f68d3c6dc73f
# ╟─bc91ef40-657a-5286-b803-2d7af829a4f9
# ╠═ea73e189-bb08-5ba2-953c-2f428fd74da3
# ╟─cb90b8f6-eefb-5bd1-89b7-f368fba4d0eb
# ╠═4991923d-a92a-5276-a6d1-99d15ba19541
