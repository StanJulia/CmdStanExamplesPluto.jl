### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 21b6544c-504e-598c-aaec-8adc16055e5a
md"""
# Eight schools as InferenceData

The eight schools results as an `InferenceObjects.InferenceData`, with groups
for the warmup draws, the log likelihood, the posterior predictive draws and
the observed data.

This notebook runs `examples/InferenceData/inferencedata.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 8ee9cd56-ca29-59db-9d48-64039ae36beb
using Pkg

# ╔═╡ ffa9cd98-9f8d-518b-885e-9abd86a32755
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 62e39f21-bde7-5eb2-bff9-05e6ed661241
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
	using InferenceObjects
end

# ╔═╡ 9531dab8-c4c8-5417-930c-f375326a280c
notebook_layout()

# ╔═╡ ffaac4c4-60a5-50f1-bfe8-1068c20f7257
TableOfContents()

# ╔═╡ d091cfd6-daca-55f4-8d18-000a166ad06d
md"""
## The Stan program and the data
"""

# ╔═╡ 22e7dd91-6c7b-5098-b329-16c6b9a23a37
idata_stan = """
data {
    int<lower=0> J;
    array[J] real y;
    array[J] real<lower=0> sigma;
}
parameters {
    real mu;
    real<lower=0> tau;
    array[J] real theta_tilde;
}
transformed parameters {
    array[J] real theta;
    for (j in 1:J)
        theta[j] = mu + tau * theta_tilde[j];
}
model {
    mu ~ normal(0, 5);
    tau ~ cauchy(0, 5);
    theta_tilde ~ normal(0, 1);
    y ~ normal(theta, sigma);
}
generated quantities {
    vector[J] log_lik;
    vector[J] y_hat;
    for (j in 1:J) {
        log_lik[j] = normal_lpdf(y[j] | theta[j], sigma[j]);
        y_hat[j] = normal_rng(theta[j], sigma[j]);
    }
}
""";

# ╔═╡ c2c3c1e0-3f38-54b0-8797-4a44197ee96b
eight_data = (J = 8,
	y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
	sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])

# ╔═╡ cda59519-1fbc-5bc2-9741-6084368123c6
md"""
## Sample, keeping the warmup draws
"""

# ╔═╡ c49f4d5a-8f3f-57ca-a5bb-51ddc5a9a142
m = StanModel("eight_schools", idata_stan)

# ╔═╡ ae04fd86-b174-5e7c-8700-5e31def02cb9
idata_fit = stan(m, Sample(save_warmup = true); data = eight_data)

# ╔═╡ b504239a-7c29-52b7-babb-cac6855c458d
summary_df(idata_fit, [:mu, :tau, :theta])

# ╔═╡ 54eb2ef2-5b9e-5311-a77e-0d2f94241fef
md"""
## InferenceData
"""

# ╔═╡ 932918e4-eb46-5ce8-a116-f500dd3d477b
idata_dims = (; theta = [:school], theta_tilde = [:school], log_lik = [:school], y_hat = [:school])

# ╔═╡ af6e76d5-435c-5217-afbe-b4ce54bfcec9
idata = let
	id = inferencedata(idata_fit; log_likelihood_var = :log_lik,
		posterior_predictive_var = :y_hat, dims = idata_dims)
	merge(id, from_namedtuple(; observed_data = (y = eight_data.y,),
		dims = (; y = [:school])))
end

# ╔═╡ 56ab8162-1515-5899-a9a4-3b6f103effcd
idata.posterior

# ╔═╡ 06c570c6-e5c6-58f9-9495-68400c202876
idata.posterior_predictive

# ╔═╡ d94d3845-7eef-5c95-b549-6cae7584e5a3
md"""
## Warmup and sampling

The adaptation of the first draws is visible at the start of the traces.
"""

# ╔═╡ 7cae4788-bf03-56ef-9461-c2ba42ce7f5e
plot_trace(DataFrame(idata_fit; warmup = true), [:mu, :tau])

# ╔═╡ 78e8905d-b8ad-5756-ad75-d66b81e43311
md"""
## Posterior predictive check

The predictive distribution of each school's estimate (violins) and the observed estimate (red).
"""

# ╔═╡ 7fd5299d-7fdf-5168-a0ac-dcb18302cf01
let
	yhat = stan_variable(idata_fit, :y_hat)
	pp = DataFrame(school = repeat(1:8, inner = size(yhat, 1)), y = vec(yhat))
	obs = DataFrame(school = 1:8, y = eight_data.y)
	plt = data(pp) * mapping(:school => nonnumeric, :y) * visual(Violin; color = (:steelblue, 0.4)) +
		data(obs) * mapping(:school => nonnumeric, :y) * visual(Scatter; color = :red, markersize = 12)
	draw(plt; figure = (; size = (850, 420)))
end

# ╔═╡ a8acc272-97ff-5ed4-9b74-9cac99bf0ecb
plot_intervals(idata_fit, [:theta])

# ╔═╡ c168fd78-64ee-531c-b2f8-9545f278df37
md"""
## Checks
"""

# ╔═╡ db49097b-3bbd-5f39-9516-5d90a91ecf9f
@testset "inferencedata" begin
	@test :posterior in propertynames(idata)
	@test :warmup_posterior in propertynames(idata)
	@test :log_likelihood in propertynames(idata)
	@test :posterior_predictive in propertynames(idata)
	@test :observed_data in propertynames(idata)
	@test size(idata.posterior[:theta]) == (1000, 4, 8)
	@test !haskey(idata.posterior, :log_lik)
end

# ╔═╡ Cell order:
# ╟─21b6544c-504e-598c-aaec-8adc16055e5a
# ╠═8ee9cd56-ca29-59db-9d48-64039ae36beb
# ╠═ffa9cd98-9f8d-518b-885e-9abd86a32755
# ╠═62e39f21-bde7-5eb2-bff9-05e6ed661241
# ╠═9531dab8-c4c8-5417-930c-f375326a280c
# ╠═ffaac4c4-60a5-50f1-bfe8-1068c20f7257
# ╟─d091cfd6-daca-55f4-8d18-000a166ad06d
# ╠═22e7dd91-6c7b-5098-b329-16c6b9a23a37
# ╠═c2c3c1e0-3f38-54b0-8797-4a44197ee96b
# ╟─cda59519-1fbc-5bc2-9741-6084368123c6
# ╠═c49f4d5a-8f3f-57ca-a5bb-51ddc5a9a142
# ╠═ae04fd86-b174-5e7c-8700-5e31def02cb9
# ╠═b504239a-7c29-52b7-babb-cac6855c458d
# ╟─54eb2ef2-5b9e-5311-a77e-0d2f94241fef
# ╠═932918e4-eb46-5ce8-a116-f500dd3d477b
# ╠═af6e76d5-435c-5217-afbe-b4ce54bfcec9
# ╠═56ab8162-1515-5899-a9a4-3b6f103effcd
# ╠═06c570c6-e5c6-58f9-9495-68400c202876
# ╟─d94d3845-7eef-5c95-b549-6cae7584e5a3
# ╠═7cae4788-bf03-56ef-9461-c2ba42ce7f5e
# ╟─78e8905d-b8ad-5756-ad75-d66b81e43311
# ╠═7fd5299d-7fdf-5168-a0ac-dcb18302cf01
# ╠═a8acc272-97ff-5ed4-9b74-9cac99bf0ecb
# ╟─c168fd78-64ee-531c-b2f8-9545f278df37
# ╠═db49097b-3bbd-5f39-9516-5d90a91ecf9f
