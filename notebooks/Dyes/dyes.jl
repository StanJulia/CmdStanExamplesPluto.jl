### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 63ca3a37-4cae-53d4-89a7-16c3e94d1935
md"""
# Dyes: matrix data and Chains sections

The BUGS Dyes example: yields of 5 samples from each of 6 batches. The data
are a matrix, passed once as a `Dict` with `Symbol` keys and once as a
`NamedTuple`; with the same seed both give the same draws. The `Chains`
object is regrouped so the batch means get their own section.

This notebook runs `examples/Dyes/dyes.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 4664a1a6-6eea-507b-9566-465dafb51fa3
using Pkg

# ╔═╡ 44c0d2bb-a80d-5ada-8b87-90f6226ea4ca
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ c5e67da5-042e-55a4-9e23-3b09cffd960a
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

# ╔═╡ 2a02a1a8-716f-5654-96cb-12ef8e911680
notebook_layout()

# ╔═╡ 1dc8d587-5f96-543b-addf-78e186d1e41b
TableOfContents()

# ╔═╡ 66073f51-a6da-50ba-bd2e-a5f943f617d7
md"""
## The Stan program and the data
"""

# ╔═╡ caccb9f9-391b-5ac9-9b1d-4bfcaa3d0478
dyes_stan = "
data {
  int BATCHES;
  int SAMPLES;
  matrix[BATCHES, SAMPLES] y;
}
parameters {
  real<lower=0> tau_between;
  real<lower=0> tau_within;
  real theta;
  array[BATCHES] real mu;
}
transformed parameters {
  real sigma_between;
  real sigma_within;
  sigma_between = 1/sqrt(tau_between);
  sigma_within = 1/sqrt(tau_within);
}
model {
  theta ~ normal(0.0, 1E5);
  tau_between ~ gamma(.001, .001);
  tau_within ~ gamma(.001, .001);
  mu ~ normal(theta, sigma_between);
  for (n in 1:BATCHES)
    y[n] ~ normal(mu[n], sigma_within);
}
generated quantities {
  real sigmasq_between;
  real sigmasq_within;
  sigmasq_between = 1 / tau_between;
  sigmasq_within = 1 / tau_within;
}
";

# ╔═╡ 9c154deb-aec8-58e6-9b90-9c1bf7b4489a
dyes_y = [1545 1540 1595 1445 1595;
	1520 1440 1555 1550 1440;
	1630 1455 1440 1490 1605;
	1595 1515 1450 1520 1560;
	1510 1465 1635 1480 1580;
	1495 1560 1545 1625 1445]

# ╔═╡ 26af1d3d-88bf-5534-9bc8-7dd97b322e92
md"""
## Sample, with the data in two containers
"""

# ╔═╡ e9471264-e6e5-5aa4-86e4-8f5c3a644c2c
m = StanModel("dyes", dyes_stan)

# ╔═╡ f4c6af97-0091-58cf-9135-c25ff8d1ccde
dyes_fit = stan(m; data = Dict(:BATCHES => 6, :SAMPLES => 5, :y => dyes_y), seed = 1)

# ╔═╡ 251bf8d8-4922-5c5a-9535-69ff11471998
dyes_fit2 = stan(m; data = (BATCHES = 6, SAMPLES = 5, y = dyes_y), seed = 1)

# ╔═╡ b2e97725-a0f9-55a2-958f-ec7690b2bc63
md"""
## Summary
"""

# ╔═╡ 4c2dc2d4-2349-5af3-ad93-3ea11831a026
summary_df(dyes_fit)

# ╔═╡ 79ae0063-378f-5f64-84f6-c15ddbdd2f7e
md"""
## Regrouped Chains sections
"""

# ╔═╡ 7dcc4aec-8ae6-59a6-bd1f-09ed92be4578
chns = Chains(dyes_fit)

# ╔═╡ fed2360b-4bf1-53aa-9730-69ede352eddf
mus = filter(n -> startswith(String(n), "mu."), names(chns))

# ╔═╡ df5faa8f-936a-5947-88d5-95d1b9836ddc
chn = set_section(chns, Dict(
	:parameters => ["theta", "tau_between", "tau_within", "sigma_between",
		"sigma_within", "sigmasq_between", "sigmasq_within"],
	:mu => String.(mus),
	:internals => String.(names(chns, :internals))))

# ╔═╡ dbdd9a7b-0d0c-5b28-943f-dbfd8aab16ac
MCMCChains.describe(chn; sections = [:mu])

# ╔═╡ 4bcb136d-a0fc-5ee1-ac87-921f2458c5a2
md"""
## Batch means against the data

Gray: the observations; red: posterior mean and 90% interval of each batch mean.
"""

# ╔═╡ c5d016e6-676d-5ec8-a5fa-faa6eb5f8a79
let
	obs = DataFrame(batch = repeat(1:6, outer = 5), yield = vec(dyes_y))
	mu = stan_variable(dyes_fit, :mu)
	est = DataFrame(batch = 1:6, yield = vec(mean(mu; dims = 1)),
		lower = [quantile(c, 0.05) for c in eachcol(mu)],
		upper = [quantile(c, 0.95) for c in eachcol(mu)])
	plt = data(obs) * mapping(:batch, :yield) * visual(Scatter; color = :gray) +
		data(est) * mapping(:batch, :lower => "yield", :upper => "yield") *
			visual(Rangebars; color = :red) +
		data(est) * mapping(:batch, :yield) * visual(Scatter; color = :red, markersize = 12)
	draw(plt)
end

# ╔═╡ b2cd8290-bb8d-56e1-8cab-59e90ae1b02d
plot_density(dyes_fit, [:theta, :sigma_between, :sigma_within])

# ╔═╡ 49582127-9779-550f-9759-cb7b6d0a373d
md"""
## Checks
"""

# ╔═╡ 0f470548-91f0-5bb5-a508-0aef144aa3f5
@testset "dyes" begin
	@test stan_variable(dyes_fit, :theta) == stan_variable(dyes_fit2, :theta)
	@test length(mus) == 6
	@test mean(stan_variable(dyes_fit, :theta)) ≈ 1527 rtol = 0.05
end

# ╔═╡ Cell order:
# ╟─63ca3a37-4cae-53d4-89a7-16c3e94d1935
# ╠═4664a1a6-6eea-507b-9566-465dafb51fa3
# ╠═44c0d2bb-a80d-5ada-8b87-90f6226ea4ca
# ╠═c5e67da5-042e-55a4-9e23-3b09cffd960a
# ╠═2a02a1a8-716f-5654-96cb-12ef8e911680
# ╠═1dc8d587-5f96-543b-addf-78e186d1e41b
# ╟─66073f51-a6da-50ba-bd2e-a5f943f617d7
# ╠═caccb9f9-391b-5ac9-9b1d-4bfcaa3d0478
# ╠═9c154deb-aec8-58e6-9b90-9c1bf7b4489a
# ╟─26af1d3d-88bf-5534-9bc8-7dd97b322e92
# ╠═e9471264-e6e5-5aa4-86e4-8f5c3a644c2c
# ╠═f4c6af97-0091-58cf-9135-c25ff8d1ccde
# ╠═251bf8d8-4922-5c5a-9535-69ff11471998
# ╟─b2e97725-a0f9-55a2-958f-ec7690b2bc63
# ╠═4c2dc2d4-2349-5af3-ad93-3ea11831a026
# ╟─79ae0063-378f-5f64-84f6-c15ddbdd2f7e
# ╠═7dcc4aec-8ae6-59a6-bd1f-09ed92be4578
# ╠═fed2360b-4bf1-53aa-9730-69ede352eddf
# ╠═df5faa8f-936a-5947-88d5-95d1b9836ddc
# ╠═dbdd9a7b-0d0c-5b28-943f-dbfd8aab16ac
# ╟─4bcb136d-a0fc-5ee1-ac87-921f2458c5a2
# ╠═c5d016e6-676d-5ec8-a5fa-faa6eb5f8a79
# ╠═b2cd8290-bb8d-56e1-8cab-59e90ae1b02d
# ╟─49582127-9779-550f-9759-cb7b6d0a373d
# ╠═0f470548-91f0-5bb5-a508-0aef144aa3f5
