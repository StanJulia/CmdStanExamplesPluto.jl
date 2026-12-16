### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 809d0a7b-9a5b-510b-b9a2-da74d8109a30
md"""
# Eight schools, non-centered

The classic hierarchical model of coaching effects in eight schools, in its
non-centered form (`theta = mu + tau * eta`). The plots show the partial
pooling: each school's estimate is pulled toward the overall mean.

This notebook runs `examples/EightSchools/schools8.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 4f983593-9218-57b9-9732-7f22e93c907b
using Pkg

# ╔═╡ 3498219e-c50d-5dde-8cda-0e24d6b4b01e
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ ff816671-002a-5900-b320-f148a4030aef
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

# ╔═╡ 21a87a65-24f0-590a-acb9-fabc69db04c0
notebook_layout()

# ╔═╡ d3cb6ba0-834e-5f1e-a451-6efee83435f2
TableOfContents()

# ╔═╡ 0b2028b1-e01d-5fdf-b376-d77fff5356bd
md"""
## The Stan program and the data
"""

# ╔═╡ 2b0afe68-7c80-5c1b-97c5-23173c201287
schools_stan = "
data {
  int<lower=0> J; // number of schools
  array[J] real y; // estimated treatment effects
  array[J] real<lower=0> sigma; // s.e. of effect estimates
}
parameters {
  real mu;
  real<lower=0> tau;
  array[J] real eta;
}
transformed parameters {
  array[J] real theta;
  for (j in 1:J)
    theta[j] = mu + tau * eta[j];
}
model {
  eta ~ normal(0, 1);
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 08ec84fd-7c33-554a-9682-8df7c31e7144
md"""
CmdStan ignores data the program doesn't declare (`tau` here).
"""

# ╔═╡ ea520677-6331-5046-be81-2e1ed5d72947
schools_data = Dict("J" => 8,
	"y" => [28,  8, -3,  7, -1,  1, 18, 12],
	"sigma" => [15, 10, 16, 11,  9, 11, 10, 18],
	"tau" => 25)

# ╔═╡ cf98ebbc-6f68-56e7-bbb7-85a08df1d5c6
md"""
## Sample
"""

# ╔═╡ 9fa46d74-9f5e-546c-84f2-e81331b39c5d
m = StanModel("schools8", schools_stan)

# ╔═╡ 00f714da-7111-5dc4-95e9-5e1aaf42cb4f
schools_fit = stan(m; data = schools_data)

# ╔═╡ 0779fb35-9004-5544-aee1-30f9ae01ec2c
md"""
## Summary
"""

# ╔═╡ 89ab1d62-5169-5479-a774-d71cba9918c2
summary_df(schools_fit, [:mu, :tau, :theta])

# ╔═╡ bf5e6e09-bc2c-5020-a097-de0054f64524
Chains(schools_fit)

# ╔═╡ b804e262-bc58-5e4e-8d95-267b82836567
md"""
## A nested DataFrame

`nested = true` keeps `eta` and `theta` as one vector per draw.
"""

# ╔═╡ 9d5cda1c-2924-5a8d-abdd-1422d868e461
ndf = DataFrame(schools_fit; nested = true)

# ╔═╡ afd4250b-cb1b-5d2f-a074-49887dfaf7cc
ndf[1:5, [:chain, :draw, :mu, :tau, :eta]]

# ╔═╡ f1256265-2382-5613-b659-80a35c360e8a
md"""
## Population parameters
"""

# ╔═╡ d45a7ebf-d8d9-5b46-a633-330753666a9a
plot_density(schools_fit, [:mu, :tau])

# ╔═╡ 95077286-6a3d-5786-9bad-654baf32afc9
plot_trace(schools_fit, [:mu, :tau])

# ╔═╡ 1922b82f-4c5c-5ea5-a242-ae0bbf6bd710
md"""
## School effects
"""

# ╔═╡ 0350a65f-bcf8-5b5e-9122-63ed457622fc
plot_intervals(schools_fit, [:theta])

# ╔═╡ 6a1490a9-be99-5ebf-b50c-e7d0970ec73c
md"""
Posterior mean and 90% interval of each school's effect, against the observed estimate:
"""

# ╔═╡ 7ef43627-4567-5106-a23e-6bebb3987506
let
	theta = stan_variable(schools_fit, :theta)
	est = DataFrame(school = 1:8, observed = schools_data["y"],
		posterior = vec(mean(theta; dims = 1)),
		lower = [quantile(c, 0.05) for c in eachcol(theta)],
		upper = [quantile(c, 0.95) for c in eachcol(theta)])
	plt = data(est) * (
		mapping(:school, :lower => "effect", :upper => "effect") * visual(Rangebars) +
		mapping(:school, :posterior => "effect") * visual(Scatter; markersize = 12) +
		mapping(:school, :observed => "effect") *
			visual(Scatter; marker = :xcross, color = :red, markersize = 14))
	draw(plt; axis = (; title = "Posterior (blue) and observed (red ×): shrinkage toward mu"))
end

# ╔═╡ 9160dd05-4495-5dce-b649-580ff5bef36e
md"""
## `tau` against one school's effect
"""

# ╔═╡ 30d01f98-2f71-5caf-8ba3-62a11445ab40
plot_pairs(schools_fit, "tau", "theta.1")

# ╔═╡ 30c2cd80-38f5-555a-8ed7-483b9c710eea
md"""
## Checks
"""

# ╔═╡ 18d4d1ab-2c84-5bd9-bfd8-6fa781700175
@testset "schools8" begin
	theta = stan_variable(schools_fit, :theta)
	@test size(ndf, 1) == 4000
	@test length(ndf.eta[1]) == 8
	@test mean(stan_variable(schools_fit, :mu)) ≈ 7.64 rtol = 0.5
	@test mean(stan_variable(schools_fit, :tau)) ≈ 6.50 rtol = 0.5
	@test mean(theta[:, 1]) ≈ 11.1 rtol = 0.5
	@test mean(theta[:, 8]) ≈ 8.3 rtol = 0.5
end

# ╔═╡ Cell order:
# ╟─809d0a7b-9a5b-510b-b9a2-da74d8109a30
# ╠═4f983593-9218-57b9-9732-7f22e93c907b
# ╠═3498219e-c50d-5dde-8cda-0e24d6b4b01e
# ╠═ff816671-002a-5900-b320-f148a4030aef
# ╠═21a87a65-24f0-590a-acb9-fabc69db04c0
# ╠═d3cb6ba0-834e-5f1e-a451-6efee83435f2
# ╟─0b2028b1-e01d-5fdf-b376-d77fff5356bd
# ╠═2b0afe68-7c80-5c1b-97c5-23173c201287
# ╟─08ec84fd-7c33-554a-9682-8df7c31e7144
# ╠═ea520677-6331-5046-be81-2e1ed5d72947
# ╟─cf98ebbc-6f68-56e7-bbb7-85a08df1d5c6
# ╠═9fa46d74-9f5e-546c-84f2-e81331b39c5d
# ╠═00f714da-7111-5dc4-95e9-5e1aaf42cb4f
# ╟─0779fb35-9004-5544-aee1-30f9ae01ec2c
# ╠═89ab1d62-5169-5479-a774-d71cba9918c2
# ╠═bf5e6e09-bc2c-5020-a097-de0054f64524
# ╟─b804e262-bc58-5e4e-8d95-267b82836567
# ╠═9d5cda1c-2924-5a8d-abdd-1422d868e461
# ╠═afd4250b-cb1b-5d2f-a074-49887dfaf7cc
# ╟─f1256265-2382-5613-b659-80a35c360e8a
# ╠═d45a7ebf-d8d9-5b46-a633-330753666a9a
# ╠═95077286-6a3d-5786-9bad-654baf32afc9
# ╟─1922b82f-4c5c-5ea5-a242-ae0bbf6bd710
# ╠═0350a65f-bcf8-5b5e-9122-63ed457622fc
# ╟─6a1490a9-be99-5ebf-b50c-e7d0970ec73c
# ╠═7ef43627-4567-5106-a23e-6bebb3987506
# ╟─9160dd05-4495-5dce-b649-580ff5bef36e
# ╠═30d01f98-2f71-5caf-8ba3-62a11445ab40
# ╟─30c2cd80-38f5-555a-8ed7-483b9c710eea
# ╠═18d4d1ab-2c84-5bd9-bfd8-6fa781700175
