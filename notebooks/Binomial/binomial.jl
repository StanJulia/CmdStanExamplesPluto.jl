### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ ddc7b9ef-b29d-560a-89f8-d5a0060cb996
using Pkg

# ╔═╡ 290f9567-7d4c-5487-b829-9f49b62f2315
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 833a46ff-4f00-560a-a8f4-7b73d2fd0ded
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

# ╔═╡ c8e6ddf4-0116-5667-b609-c76e4f621d96
md"""
# Binomial: inferring a rate

Five successes in ten trials. The program also draws from the prior
(`thetaprior`) and makes prior and posterior predictive draws of the count in
`generated quantities`.

This notebook runs `examples/Binomial/binomial.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 0c9aac1c-6418-5ab1-8a7f-a9f718f40653
notebook_layout()

# ╔═╡ 7b1a0bc1-964f-57d5-bc87-d838a3950624
TableOfContents()

# ╔═╡ 3f7261b8-1eb6-5994-977c-14d82667203b
md"""
## The Stan program
"""

# ╔═╡ 41f04f66-2996-5acb-890f-133110988b97
binomial_stan = "
data {
  int<lower=1> n;
  int<lower=0> k;
}
parameters {
  real<lower=0,upper=1> theta;
  real<lower=0,upper=1> thetaprior;
}
model {
  // Prior distribution for rate theta
  theta ~ beta(1, 1);
  thetaprior ~ beta(1, 1);
  // Observed counts
  k ~ binomial(n, theta);
}
generated quantities {
  int<lower=0> postpredk;
  int<lower=0> priorpredk;
  postpredk = binomial_rng(n, theta);
  priorpredk = binomial_rng(n, thetaprior);
}
";

# ╔═╡ b476ab5f-a851-5277-8a21-b724453f4dd2
md"""
## Sample
"""

# ╔═╡ 91baa5e6-7787-5c54-bae6-de36eddbe3ef
m = StanModel("binomial", binomial_stan)

# ╔═╡ 9076b5e5-b11c-563b-b49c-b8f027e7cc36
binomial_fit = stan(m; data = (n = 10, k = 5))

# ╔═╡ c391ade5-48af-4daa-af90-eebc29c5b6eb
DataFrame(stan_summary(binomial_fit))

# ╔═╡ 2c9ca3c3-9216-5ff2-9b79-26dd8ad37f89
md"""
## Summary
"""

# ╔═╡ 5a9603c7-7514-5799-9ed5-982745649c6f
summary_df(binomial_fit)

# ╔═╡ efb9bd69-29e9-516c-b0c2-f10e65046af3
Chains(binomial_fit)

# ╔═╡ 75dd6fc8-1627-56e5-a779-c028f41582c0
md"""
## Variables

`stan_variables` gives every variable shaped as declared; `postpredk` was declared `int`, so it is a `Vector{Int}`.
"""

# ╔═╡ 3be2d1b8-58f1-55ee-9295-1945ba5be084
post = stan_variables(binomial_fit)

# ╔═╡ 248dd3ed-fbf4-58eb-8a1c-687303dedef0
md"""
## Prior and posterior of the rate
"""

# ╔═╡ b915f4b9-6778-54d4-ad97-39e2ac3349af
plot_density(binomial_fit, [:theta, :thetaprior])

# ╔═╡ 0ef10666-84d6-51b1-834b-ce85c1e74408
md"""
## Prior and posterior predictive counts
"""

# ╔═╡ 4ee3e8ff-064d-5161-b656-b66493f3997a
let
	pred = vcat(DataFrame(k = post.postpredk, kind = "posterior predictive"),
		DataFrame(k = post.priorpredk, kind = "prior predictive"))
	plt = data(pred) * mapping(:k => "k (successes in 10 trials)", col = :kind) * frequency()
	draw(plt; figure = (; size = (900, 350)))
end

# ╔═╡ b02cae69-3095-50e9-9cc1-8e820798ccfa
md"""
## Checks
"""

# ╔═╡ 0b18a9ce-0643-5509-a9ff-3c47a7f8e46f
@testset "binomial" begin
	@test post.postpredk isa Vector{Int}
	@test mean(post.theta) ≈ 0.5 rtol = 0.1
	@test mean(post.postpredk) ≈ 5 rtol = 0.2
end

# ╔═╡ Cell order:
# ╟─c8e6ddf4-0116-5667-b609-c76e4f621d96
# ╠═ddc7b9ef-b29d-560a-89f8-d5a0060cb996
# ╠═290f9567-7d4c-5487-b829-9f49b62f2315
# ╠═833a46ff-4f00-560a-a8f4-7b73d2fd0ded
# ╠═0c9aac1c-6418-5ab1-8a7f-a9f718f40653
# ╠═7b1a0bc1-964f-57d5-bc87-d838a3950624
# ╟─3f7261b8-1eb6-5994-977c-14d82667203b
# ╠═41f04f66-2996-5acb-890f-133110988b97
# ╟─b476ab5f-a851-5277-8a21-b724453f4dd2
# ╠═91baa5e6-7787-5c54-bae6-de36eddbe3ef
# ╠═9076b5e5-b11c-563b-b49c-b8f027e7cc36
# ╠═c391ade5-48af-4daa-af90-eebc29c5b6eb
# ╟─2c9ca3c3-9216-5ff2-9b79-26dd8ad37f89
# ╠═5a9603c7-7514-5799-9ed5-982745649c6f
# ╠═efb9bd69-29e9-516c-b0c2-f10e65046af3
# ╟─75dd6fc8-1627-56e5-a779-c028f41582c0
# ╠═3be2d1b8-58f1-55ee-9295-1945ba5be084
# ╟─248dd3ed-fbf4-58eb-8a1c-687303dedef0
# ╠═b915f4b9-6778-54d4-ad97-39e2ac3349af
# ╟─0ef10666-84d6-51b1-834b-ce85c1e74408
# ╠═4ee3e8ff-064d-5161-b656-b66493f3997a
# ╟─b02cae69-3095-50e9-9cc1-8e820798ccfa
# ╠═0b18a9ce-0643-5509-a9ff-3c47a7f8e46f
