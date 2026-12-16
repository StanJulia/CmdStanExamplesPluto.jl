### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ b4b7b137-df31-52bf-a14c-de2fafe9d148
md"""
# Collinear predictors (Statistical Rethinking m6.1)

Model m6.1 again (height on both leg lengths), this time to show more ways of
reading results: a nested DataFrame, selected chains, and a run with fixed
starting values.

This notebook runs `examples/Chimpanzees/chimpanzees.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 14031381-6d92-5075-8e02-b2048ae01821
using Pkg

# ╔═╡ 0ff2f7d8-707b-53d0-a9d0-afe2f90681b2
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ df0909fd-d16c-5cdb-8b11-48359e8eec9f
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
	using Distributions, Random
end

# ╔═╡ 4d2c175e-13ae-5894-b9d5-6c364fc1f87f
notebook_layout()

# ╔═╡ 5929e203-1c40-5ab1-8408-cea5fcd6667c
TableOfContents()

# ╔═╡ 8beae815-9860-5300-ba26-ba48daa5e412
md"""
## Simulated data
"""

# ╔═╡ a029bc61-f519-5742-b7de-b218dc9952aa
legs = let
	Random.seed!(2)
	N = 100
	df = DataFrame(height = rand(Normal(10, 2), N), leg_prop = rand(Uniform(0.4, 0.5), N))
	df.leg_left = df.leg_prop .* df.height + rand(Normal(0, 0.02), N)
	df.leg_right = df.leg_prop .* df.height + rand(Normal(0, 0.03), N)
	df
end

# ╔═╡ a2556f88-b10e-5abb-96b1-2740bd2b2bf2
let
	long = stack(legs, [:leg_left, :leg_right]; variable_name = :leg, value_name = :length)
	draw(data(long) * mapping(:length => "leg length", :height, color = :leg) *
		visual(Scatter; alpha = 0.6))
end

# ╔═╡ 23f9d347-6798-540c-a9d6-10768fac5afd
md"""
## The Stan program
"""

# ╔═╡ 66139874-6e07-5333-a86f-38a80bf3d1df
m6_1_stan = "
data {
  int <lower=1> N;
  vector[N] H;
  vector[N] LL;
  vector[N] LR;
}
parameters {
  real a;
  vector[2] b;
  real <lower=0> sigma;
}
model {
  vector[N] mu;
  mu = a + b[1] * LL + b[2] * LR;
  a ~ normal(10, 100);
  b ~ normal(2, 10);
  sigma ~ exponential(1);
  H ~ normal(mu, sigma);
}
";

# ╔═╡ 3e764d07-6a90-5b36-9c85-e93bd9e879f2
m6_1s = StanModel("m6.1s", m6_1_stan)

# ╔═╡ 5dd14971-30fb-5312-9bdf-4072d6eff47d
legs_data = (H = legs.height, LL = legs.leg_left, LR = legs.leg_right, N = nrow(legs))

# ╔═╡ fb575ab9-45e1-507f-9533-08423ce62e18
md"""
## Sample
"""

# ╔═╡ 737b5854-4c01-50ef-b78d-940870dcb934
chimp_fit = stan(m6_1s; data = legs_data)

# ╔═╡ e7ba21b1-bfe8-56c3-819a-e5e7420d88ca
summary_df(chimp_fit)

# ╔═╡ f4cf0a62-8374-5b69-90b7-03af1df94594
md"""
## A nested DataFrame
"""

# ╔═╡ 3196bf3d-2084-59d0-a8c0-ad066fdbcaea
ndf = DataFrame(chimp_fit; nested = true)

# ╔═╡ 07722102-abcb-5eda-9f19-f7c3cdb6960b
md"""
## Only chains 2 and 4

(In v10: `read_samples(...; chains = [2, 4])`.)
"""

# ╔═╡ 1a04095b-2b16-5633-9007-ab3675c6bc93
d24 = let d = DataFrame(chimp_fit)
	d[in.(d.chain, Ref([2, 4])), Not([:chain, :draw])]
end

# ╔═╡ 71539d7a-eb1f-55a9-9977-c6e1d3404ecd
DataFrame(column = names(d24), mean = mean.(eachcol(d24)))

# ╔═╡ d0ac898b-1826-5011-897c-7ea6c7f5a3a8
md"""
## Every chain started at the same values
"""

# ╔═╡ c8679ffc-6e54-51d2-b32f-7eca72da2140
chimp_fit2 = stan(m6_1s; data = legs_data, init = (a = 2.0, b = [1.0, 2.0], sigma = 1.0))

# ╔═╡ d397f013-d108-592e-829f-511cf68d1c95
nt = stan_variables(chimp_fit2)

# ╔═╡ f6f76416-b7c9-5297-b4fe-ec160ed8e39e
vec(mean(nt.b; dims = 1))

# ╔═╡ fa5e1998-e71a-500e-af3a-e71242ebb21d
md"""
## Plots
"""

# ╔═╡ 073d36d9-33d3-52d4-bff6-6a9dbb2e2a97
plot_density(chimp_fit, [:a, :b, :sigma])

# ╔═╡ 4b38498d-33b7-5cb1-9428-04fe9ff7e61c
plot_trace(chimp_fit, [:b])

# ╔═╡ d4485a59-84ca-5acd-b383-ae9dbf841a75
plot_pairs(chimp_fit, "b.1", "b.2")

# ╔═╡ addc67b1-9596-5e17-ac70-eaa4073e9fac
md"""
## Checks
"""

# ╔═╡ f499f207-a146-5145-9539-fe631133440d
@testset "chimpanzees" begin
	@test size(d24, 1) == 2000
	@test size(nt.b) == (4000, 2)
	@test mean(nt.sigma) ≈ 0.6 rtol = 0.5
end

# ╔═╡ Cell order:
# ╟─b4b7b137-df31-52bf-a14c-de2fafe9d148
# ╠═14031381-6d92-5075-8e02-b2048ae01821
# ╠═0ff2f7d8-707b-53d0-a9d0-afe2f90681b2
# ╠═df0909fd-d16c-5cdb-8b11-48359e8eec9f
# ╠═4d2c175e-13ae-5894-b9d5-6c364fc1f87f
# ╠═5929e203-1c40-5ab1-8408-cea5fcd6667c
# ╟─8beae815-9860-5300-ba26-ba48daa5e412
# ╠═a029bc61-f519-5742-b7de-b218dc9952aa
# ╠═a2556f88-b10e-5abb-96b1-2740bd2b2bf2
# ╟─23f9d347-6798-540c-a9d6-10768fac5afd
# ╠═66139874-6e07-5333-a86f-38a80bf3d1df
# ╠═3e764d07-6a90-5b36-9c85-e93bd9e879f2
# ╠═5dd14971-30fb-5312-9bdf-4072d6eff47d
# ╟─fb575ab9-45e1-507f-9533-08423ce62e18
# ╠═737b5854-4c01-50ef-b78d-940870dcb934
# ╠═e7ba21b1-bfe8-56c3-819a-e5e7420d88ca
# ╟─f4cf0a62-8374-5b69-90b7-03af1df94594
# ╠═3196bf3d-2084-59d0-a8c0-ad066fdbcaea
# ╟─07722102-abcb-5eda-9f19-f7c3cdb6960b
# ╠═1a04095b-2b16-5633-9007-ab3675c6bc93
# ╠═71539d7a-eb1f-55a9-9977-c6e1d3404ecd
# ╟─d0ac898b-1826-5011-897c-7ea6c7f5a3a8
# ╠═c8679ffc-6e54-51d2-b32f-7eca72da2140
# ╠═d397f013-d108-592e-829f-511cf68d1c95
# ╠═f6f76416-b7c9-5297-b4fe-ec160ed8e39e
# ╟─fa5e1998-e71a-500e-af3a-e71242ebb21d
# ╠═073d36d9-33d3-52d4-bff6-6a9dbb2e2a97
# ╠═4b38498d-33b7-5cb1-9428-04fe9ff7e61c
# ╠═d4485a59-84ca-5acd-b383-ae9dbf841a75
# ╟─addc67b1-9596-5e17-ac70-eaa4073e9fac
# ╠═f499f207-a146-5145-9539-fe631133440d
