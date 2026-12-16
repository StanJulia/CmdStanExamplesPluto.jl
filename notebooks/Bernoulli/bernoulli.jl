### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 400b2c14-f92c-5e24-aa28-15ac8b5619b3
using Pkg

# ╔═╡ f4c002b4-f67c-5bae-9ff2-3933fa244b6b
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ a3bb243c-ea17-5d11-9e3a-121ab65fda62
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

# ╔═╡ 66f2086f-3f92-5ccf-85f7-955986a1c27d
md"""
# Bernoulli: the "hello world" of Stan

Ten coin flips, three heads: what is the probability `theta` of heads? With a
`beta(1, 1)` prior the exact posterior is `Beta(4, 8)`, so the draws can be
checked against it. The results are read back in several forms.

This notebook runs `examples/Bernoulli/bernoulli.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 04bc56dd-41a7-5069-b204-7d36625df25b
notebook_layout()

# ╔═╡ 83a7d30f-234b-5e5b-860e-9430e0475b5b
TableOfContents()

# ╔═╡ 00f0bdd5-8888-51d1-a600-94b41654cbed
md"""
## The Stan program and the data
"""

# ╔═╡ 3e7b9d0b-5fba-5b09-ad1d-0e8b6497223e
bernoulli_stan = "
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

# ╔═╡ 69cbc8d6-d0cc-543b-b4e8-95561ad8a4c8
bernoulli_data = (N = 10, y = [0, 1, 0, 1, 0, 0, 0, 0, 0, 1])

# ╔═╡ de7bf3cd-bc9f-5735-a8b3-b650571d3c55
md"""
## Compile and sample

The model is compiled once; the executable is cached, so a new session
doesn't rebuild it.
"""

# ╔═╡ 9a8e3f8b-22ad-5835-8bcf-622ae31f8f2b
m = StanModel("bernoulli", bernoulli_stan)

# ╔═╡ 4770dbe9-8a39-539c-b214-6a3091b57df9
bernoulli_fit = stan(m, Sample(); data = bernoulli_data, seed = 123)

# ╔═╡ 347c8e39-e1c5-438f-a839-61ac4aab4d70
DataFrame(stan_summary(bernoulli_fit))

# ╔═╡ 53c465e9-ae72-5d2c-8a70-eccba63ff8a3
md"""
## Summary

CmdStan's `stansummary`, as a DataFrame.
"""

# ╔═╡ 425101b5-6ec7-543e-ae1f-71391618704b
summary_df(bernoulli_fit)

# ╔═╡ c371a00c-aab6-5590-890e-bb0325ee7aaa
md"""
## The draws as `MCMCChains.Chains`
"""

# ╔═╡ 4229965d-82f9-584a-87c9-02113c57fe6c
chns = Chains(bernoulli_fit)

# ╔═╡ 772cd4d0-01a4-5522-9d25-bdbda022d5f1
md"""
## The draws as a DataFrame

One row per draw, with `chain` and `draw` columns and CmdStan's own columns (`lp__`, …).
"""

# ╔═╡ 98cd1c6b-cba3-58e6-bbed-208c9dc28093
df = DataFrame(bernoulli_fit)

# ╔═╡ 3900dcf6-14f6-5b40-be45-a0cf837e3939
md"""
## Posterior density and trace, per chain
"""

# ╔═╡ 6b9727ef-5c82-50e1-8b4d-41b60f08e173
plot_density(bernoulli_fit, [:theta])

# ╔═╡ c3ceb431-dca3-5c6d-8e4a-0481100eb8c3
plot_trace(bernoulli_fit, [:theta])

# ╔═╡ f80a71fc-3671-5c98-9a8a-6dc534727baa
md"""
## The draws against the exact posterior
"""

# ╔═╡ eb4bffc8-d3bf-5e5e-bbcf-7c843b864f65
let
	theta = stan_variable(bernoulli_fit, :theta)
	x = range(0, 1; length = 201)
	exact = DataFrame(theta = x, density = pdf.(Beta(4, 8), x))
	plt = data(DataFrame(theta = theta)) * mapping(:theta) *
			AlgebraOfGraphics.histogram(; bins = 40, normalization = :pdf) +
		data(exact) * mapping(:theta, :density) * visual(Lines; color = :red, linewidth = 2)
	draw(plt; axis = (; ylabel = "density",
		title = "Draws (bars) and the exact Beta(4, 8) posterior (red)"))
end

# ╔═╡ 81d730c0-afed-5479-827f-b5f43ce1bf87
md"""
## Checks
"""

# ╔═╡ 19ecec87-f99d-5695-ba2a-7edd98c2a05c
@testset "bernoulli" begin
	@test size(df, 1) == 4000
	@test mean(stan_variable(bernoulli_fit, :theta)) ≈ 0.33 rtol = 0.2
	@test mean(stan_variable(bernoulli_fit, :theta)) ≈ mean(Beta(4, 8)) atol = 0.02
end

# ╔═╡ Cell order:
# ╟─66f2086f-3f92-5ccf-85f7-955986a1c27d
# ╠═400b2c14-f92c-5e24-aa28-15ac8b5619b3
# ╠═f4c002b4-f67c-5bae-9ff2-3933fa244b6b
# ╠═a3bb243c-ea17-5d11-9e3a-121ab65fda62
# ╠═04bc56dd-41a7-5069-b204-7d36625df25b
# ╠═83a7d30f-234b-5e5b-860e-9430e0475b5b
# ╟─00f0bdd5-8888-51d1-a600-94b41654cbed
# ╠═3e7b9d0b-5fba-5b09-ad1d-0e8b6497223e
# ╠═69cbc8d6-d0cc-543b-b4e8-95561ad8a4c8
# ╟─de7bf3cd-bc9f-5735-a8b3-b650571d3c55
# ╠═9a8e3f8b-22ad-5835-8bcf-622ae31f8f2b
# ╠═4770dbe9-8a39-539c-b214-6a3091b57df9
# ╠═347c8e39-e1c5-438f-a839-61ac4aab4d70
# ╟─53c465e9-ae72-5d2c-8a70-eccba63ff8a3
# ╠═425101b5-6ec7-543e-ae1f-71391618704b
# ╟─c371a00c-aab6-5590-890e-bb0325ee7aaa
# ╠═4229965d-82f9-584a-87c9-02113c57fe6c
# ╟─772cd4d0-01a4-5522-9d25-bdbda022d5f1
# ╠═98cd1c6b-cba3-58e6-bbed-208c9dc28093
# ╟─3900dcf6-14f6-5b40-be45-a0cf837e3939
# ╠═6b9727ef-5c82-50e1-8b4d-41b60f08e173
# ╠═c3ceb431-dca3-5c6d-8e4a-0481100eb8c3
# ╟─f80a71fc-3671-5c98-9a8a-6dc534727baa
# ╠═eb4bffc8-d3bf-5e5e-bbcf-7c843b864f65
# ╟─81d730c0-afed-5479-827f-b5f43ce1bf87
# ╠═19ecec87-f99d-5695-ba2a-7edd98c2a05c
