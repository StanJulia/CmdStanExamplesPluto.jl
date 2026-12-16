### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 4626c90b-3c33-587e-81a9-e0facb356a0b
md"""
# Red cards study: within-chain parallelism

Do soccer referees give more red cards to players with darker skin? A
logistic regression on 146,000 player–referee pairs, written twice: plainly,
and with `reduce_sum` so each chain can use several threads. The runs compare
one process per chain with CmdStan's own chains and C++ threads (models are
built with `STAN_THREADS` by default). It takes a few minutes.

The 32 MB data file comes from Stan.jl; the notebook downloads it once into
its own folder.

This notebook runs `examples/RedCardsStudy/redcardstudy.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ aa5e31d2-accb-53eb-9230-561417316e6b
using Pkg

# ╔═╡ d6273ce0-da37-59af-bd4f-1ab5a8140dd9
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ f0266cea-3502-5d19-8a95-18f82e7ca827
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
	using CSV, Downloads
end

# ╔═╡ ab70df19-79cd-5fed-959a-c45ac8d157e8
notebook_layout()

# ╔═╡ c960486c-17ba-59f9-933e-32dad0ea57c2
TableOfContents()

# ╔═╡ 4a7d27d4-0d47-59bf-9d04-334965b06e1f
md"""
## The data
"""

# ╔═╡ 330b831e-8dcb-5f6c-91ec-ba824ab1b320
redcard_file = let
	file = joinpath(@__DIR__, "RedCardData.csv")
	isfile(file) || Downloads.download(
		"https://raw.githubusercontent.com/StanJulia/Stan.jl/master/Examples/RedCardsStudy/RedCardData.csv",
		file)
	file
end

# ╔═╡ 666b0989-4ad0-5c37-8a00-e575e62d90c2
rcd = let
	df = CSV.read(redcard_file, DataFrame; missingstring = "NA")
	df = dropmissing(df, :rater1)
	df[!, :rater1] = Float64.(df.rater1)
	df
end

# ╔═╡ 811c8c6e-779c-5c1f-a9f6-31b839084530
draw(data(combine(groupby(rcd, :rater1), :redCards => sum => :red_cards, :games => sum => :games,
		[:redCards, :games] => ((r, g) -> sum(r) / sum(g)) => :rate)) *
	mapping(:rater1 => "skin tone rating (rater 1)", :rate => "red cards per game") *
	(visual(Lines) + visual(Scatter)); figure = (; size = (650, 380)))

# ╔═╡ 10315742-9e6e-5a84-bc40-0ad9f49403da
md"""
## The two Stan programs
"""

# ╔═╡ 8f638d64-db73-57b9-9e2d-b4a058c915ea
logistic0_stan = "
data {
  int<lower=0> N;
  array[N] int<lower=0> n_redcards;
  array[N] int<lower=0> n_games;
  vector[N] rating;
}
parameters {
  vector[2] beta;
}
model {
  beta[1] ~ normal(0, 10);
  beta[2] ~ normal(0, 1);
  n_redcards ~ binomial_logit(n_games, beta[1] + beta[2] * rating);
}
";

# ╔═╡ 146e76ca-a466-5751-ab24-94f8a04b4d31
logistic1_stan = "
functions {
  real partial_sum_lpmf(array[] int slice_n_redcards,
                        int start, int end,
                        array[] int n_games,
                        vector rating,
                        vector beta) {
    return binomial_logit_lupmf(slice_n_redcards |
                               n_games[start:end],
                               beta[1] + beta[2] * rating[start:end]);
  }
}
data {
  int<lower=0> N;
  array[N] int<lower=0> n_redcards;
  array[N] int<lower=0> n_games;
  vector[N] rating;
  int<lower=1> grainsize;
}
parameters {
  vector[2] beta;
}
model {
  beta[1] ~ normal(0, 10);
  beta[2] ~ normal(0, 1);
  target += reduce_sum(partial_sum_lupmf, n_redcards, grainsize,
                       n_games, rating, beta);
}
";

# ╔═╡ 5aa6aa00-ef06-5b9c-beee-2976425478d9
logistic_0 = StanModel("logistic0", logistic0_stan)

# ╔═╡ 2c9c9ab5-1f5b-5121-b6c8-65d78c273809
logistic_1 = StanModel("logistic1", logistic1_stan)

# ╔═╡ 00eac68b-f832-565c-b327-1f46a30f8fa7
rc_data = (N = nrow(rcd), grainsize = 1, n_redcards = rcd.redCards,
	n_games = rcd.games, rating = rcd.rater1)

# ╔═╡ 45beebdc-88d6-56a8-8cbc-c334200aeb1c
md"""
## Four ways to run 4 chains
"""

# ╔═╡ f8a75159-cde4-5e5e-a1cb-e26ae4c4cfd3
timed(f) = (t = time(); r = f(); (r, round(time() - t; digits = 1)))

# ╔═╡ 6b4267f3-1472-50bc-ac6c-0191e274fce8
rc_fit0, rc_t0 = timed(() -> stan(logistic_0; data = rc_data, num_chains = 4, chains = :processes))

# ╔═╡ 8b42123a-b63f-5784-9b06-9753df442f1f
rc_fit1, rc_t1 = timed(() -> stan(logistic_1; data = rc_data, num_chains = 4, chains = :processes))

# ╔═╡ 109f5800-c47e-547b-914e-304ee921b3b7
rc_fit2, rc_t2 = timed(() -> stan(logistic_1; data = rc_data, num_chains = 4, num_threads = 4))

# ╔═╡ 52b4fc93-652b-5a25-8cb5-18524a594386
rc_fit3, rc_t3 = timed(() -> stan(logistic_1; data = rc_data, num_chains = 4, num_threads = 8))

# ╔═╡ 93601a2c-e029-5a11-a205-707519c20fe5
runs = DataFrame(
	run = ["logistic_0, 4 processes", "logistic_1, 4 processes",
		"logistic_1, 4 chains, 4 threads", "logistic_1, 4 chains, 8 threads"],
	fit = [rc_fit0, rc_fit1, rc_fit2, rc_fit3],
	seconds = [rc_t0, rc_t1, rc_t2, rc_t3])

# ╔═╡ ed62fa4e-d328-5969-ab4b-0029f31af7f7
md"""
## Timings

The timings include writing the data file for each run.
"""

# ╔═╡ f9c105db-f4c3-5141-a39a-0b78423b5c2d
draw(data(select(runs, :run, :seconds)) * mapping(:run => presorted => "", :seconds) *
	visual(BarPlot); axis = (; xticklabelrotation = π / 8), figure = (; size = (750, 420)))

# ╔═╡ a00d3db8-7ea9-5305-87d1-dafb09418bc2
md"""
## The estimates agree
"""

# ╔═╡ d7e32672-28ad-52fa-a05a-5925bbb34bea
vcat([insertcols!(summary_df(r.fit, [:beta]), 1, :run => r.run) for r in eachrow(runs)]...)

# ╔═╡ a0e8d82e-0ca3-590c-9072-7ab1420f45b7
let
	rows = vcat([DataFrame(beta2 = stan_variable(r.fit, :beta)[:, 2], run = r.run)
		for r in eachrow(runs)]...)
	draw(data(rows) * mapping(:beta2 => "beta[2] (effect of skin tone rating)",
		color = :run => presorted) * AlgebraOfGraphics.density();
		figure = (; size = (850, 420)))
end

# ╔═╡ b9e653e5-ca79-5f23-bae9-933de44029c5
md"""
## Checks
"""

# ╔═╡ 1c5175e8-149f-5888-b4e6-ee2bac5281bd
@testset "redcards" begin
	b(r) = vec(mean(stan_variable(r, :beta); dims = 1))
	@test b(rc_fit1) ≈ b(rc_fit0) rtol = 0.05
	@test b(rc_fit2) ≈ b(rc_fit0) rtol = 0.05
	@test b(rc_fit3) ≈ b(rc_fit0) rtol = 0.05
end

# ╔═╡ Cell order:
# ╟─4626c90b-3c33-587e-81a9-e0facb356a0b
# ╠═aa5e31d2-accb-53eb-9230-561417316e6b
# ╠═d6273ce0-da37-59af-bd4f-1ab5a8140dd9
# ╠═f0266cea-3502-5d19-8a95-18f82e7ca827
# ╠═ab70df19-79cd-5fed-959a-c45ac8d157e8
# ╠═c960486c-17ba-59f9-933e-32dad0ea57c2
# ╟─4a7d27d4-0d47-59bf-9d04-334965b06e1f
# ╠═330b831e-8dcb-5f6c-91ec-ba824ab1b320
# ╠═666b0989-4ad0-5c37-8a00-e575e62d90c2
# ╠═811c8c6e-779c-5c1f-a9f6-31b839084530
# ╟─10315742-9e6e-5a84-bc40-0ad9f49403da
# ╠═8f638d64-db73-57b9-9e2d-b4a058c915ea
# ╠═146e76ca-a466-5751-ab24-94f8a04b4d31
# ╠═5aa6aa00-ef06-5b9c-beee-2976425478d9
# ╠═2c9c9ab5-1f5b-5121-b6c8-65d78c273809
# ╠═00eac68b-f832-565c-b327-1f46a30f8fa7
# ╟─45beebdc-88d6-56a8-8cbc-c334200aeb1c
# ╠═f8a75159-cde4-5e5e-a1cb-e26ae4c4cfd3
# ╠═6b4267f3-1472-50bc-ac6c-0191e274fce8
# ╠═8b42123a-b63f-5784-9b06-9753df442f1f
# ╠═109f5800-c47e-547b-914e-304ee921b3b7
# ╠═52b4fc93-652b-5a25-8cb5-18524a594386
# ╠═93601a2c-e029-5a11-a205-707519c20fe5
# ╟─ed62fa4e-d328-5969-ab4b-0029f31af7f7
# ╠═f9c105db-f4c3-5141-a39a-0b78423b5c2d
# ╟─a00d3db8-7ea9-5305-87d1-dafb09418bc2
# ╠═d7e32672-28ad-52fa-a05a-5925bbb34bea
# ╠═a0e8d82e-0ca3-590c-9072-7ab1420f45b7
# ╟─b9e653e5-ca79-5f23-bae9-933de44029c5
# ╠═1c5175e8-149f-5888-b4e6-ee2bac5281bd
