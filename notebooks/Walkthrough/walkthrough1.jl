### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 1137348f-a173-5df7-a257-5102c4063c1b
using Pkg

# ╔═╡ af16980b-74df-5d77-83fd-d7239e861706
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ b7fdece0-3e72-5143-99f2-78097d1005ad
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

# ╔═╡ ce867035-61d9-54ca-925c-103965bee0cd
md"""
# Walkthrough 1: run a model, read the draws

The smallest complete run: compile the Bernoulli model, sample 4 chains and
look at the draws as a DataFrame.

This notebook runs `examples/Walkthrough/walkthrough1.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 2e251740-a5ca-56a0-9bb7-6f5c3ae10008
notebook_layout()

# ╔═╡ 717435f5-7e00-5913-a43f-a70398c4411c
TableOfContents()

# ╔═╡ 5bbcf04d-8874-530f-95c6-34776bb791f8
md"""
## The Stan program and the data
"""

# ╔═╡ a9a0970d-67e5-50a6-adcd-38ad5eb47f48
walk1_stan = "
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

# ╔═╡ ae307398-d9fe-568a-8882-13f530be72d8
walk1_data = Dict("N" => 10, "y" => [0, 1, 0, 1, 0, 0, 0, 0, 0, 1])

# ╔═╡ 1ae13407-a7bb-5d6d-8aaf-169c52f0bed2
md"""
## Sample 4 chains
"""

# ╔═╡ d082531c-738f-5eb5-a4a6-b4af047adaad
m = StanModel("bernoulli", walk1_stan)

# ╔═╡ 1f7ad2bd-d1ae-5258-8e39-8923a0a3f715
walk1_fit = stan(m; num_chains = 4, data = walk1_data)

# ╔═╡ 74543a41-c7b9-5538-8e47-e34dfa66d50d
md"""
## The draws
"""

# ╔═╡ a7f398a5-8ea5-510b-9bc3-a6f404601c87
df = DataFrame(walk1_fit)

# ╔═╡ ea6ea1d5-8a59-5b70-a75e-aabfe2b25073
md"""
Per chain:
"""

# ╔═╡ c807a969-b6d5-5a45-b293-a9c3889f1557
combine(groupby(df, :chain), :theta => mean => :mean, :theta => std => :sd, nrow => :draws)

# ╔═╡ 58decbbe-a15c-5605-b84f-f5b90372a180
md"""
## Summary
"""

# ╔═╡ 9e2e924c-eddc-52d1-8264-655eec3dcf4c
summary_df(walk1_fit)

# ╔═╡ af83ff47-1674-4f64-bf6d-02229e502192


# ╔═╡ ce134934-71b8-5fe5-8a61-eb91d9a96234
md"""
## Plots
"""

# ╔═╡ 043441f3-50c2-5d6b-945b-e8710e982dbc
plot_density(walk1_fit, [:theta])

# ╔═╡ 3342455f-d76b-5edb-bae0-30306d74649a
plot_trace(walk1_fit, [:theta])

# ╔═╡ 4381ce20-70f7-5fac-bda7-d37b2d1d95b7
md"""
## Checks
"""

# ╔═╡ 87090ae7-73c9-5870-9192-781363222c67
@testset "walkthrough1" begin
	@test sort(unique(df.chain)) == 1:4
	@test mean(df.theta) ≈ 0.33 rtol = 0.2
end

# ╔═╡ Cell order:
# ╟─ce867035-61d9-54ca-925c-103965bee0cd
# ╠═1137348f-a173-5df7-a257-5102c4063c1b
# ╠═af16980b-74df-5d77-83fd-d7239e861706
# ╠═b7fdece0-3e72-5143-99f2-78097d1005ad
# ╠═2e251740-a5ca-56a0-9bb7-6f5c3ae10008
# ╠═717435f5-7e00-5913-a43f-a70398c4411c
# ╟─5bbcf04d-8874-530f-95c6-34776bb791f8
# ╠═a9a0970d-67e5-50a6-adcd-38ad5eb47f48
# ╠═ae307398-d9fe-568a-8882-13f530be72d8
# ╟─1ae13407-a7bb-5d6d-8aaf-169c52f0bed2
# ╠═d082531c-738f-5eb5-a4a6-b4af047adaad
# ╠═1f7ad2bd-d1ae-5258-8e39-8923a0a3f715
# ╟─74543a41-c7b9-5538-8e47-e34dfa66d50d
# ╠═a7f398a5-8ea5-510b-9bc3-a6f404601c87
# ╟─ea6ea1d5-8a59-5b70-a75e-aabfe2b25073
# ╠═c807a969-b6d5-5a45-b293-a9c3889f1557
# ╟─58decbbe-a15c-5605-b84f-f5b90372a180
# ╠═9e2e924c-eddc-52d1-8264-655eec3dcf4c
# ╠═af83ff47-1674-4f64-bf6d-02229e502192
# ╟─ce134934-71b8-5fe5-8a61-eb91d9a96234
# ╠═043441f3-50c2-5d6b-945b-e8710e982dbc
# ╠═3342455f-d76b-5edb-bae0-30306d74649a
# ╟─4381ce20-70f7-5fac-bda7-d37b2d1d95b7
# ╠═87090ae7-73c9-5870-9192-781363222c67
