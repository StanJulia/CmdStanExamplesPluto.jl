### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 13700d5a-421d-5650-b507-be24c227a852
md"""
# Walkthrough 3: plot the posterior

The script plots the posterior of `theta` with GLMakie. Here the same plot is
made with CairoMakie, followed by the AlgebraOfGraphics versions.

This notebook runs `examples/Walkthrough/walkthrough3.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ d9520b4c-2644-533a-a598-9b77b6704b38
using Pkg

# ╔═╡ 2abaef1e-23bc-5bc3-be06-5a88e14f743c
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 90677d95-6c54-5614-8370-0abbbfd5918c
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

# ╔═╡ 17fe7b97-c83b-59a6-b8ea-ff58f001dabf
notebook_layout()

# ╔═╡ 555ac9ba-aa6e-5fa6-9285-27ea6b6ada20
TableOfContents()

# ╔═╡ 9e925cf5-92b1-5506-bd9a-ad18fc587499
md"""
## Sample
"""

# ╔═╡ 31557390-0993-5099-ac7a-c909bba34c6d
walk3_stan = "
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

# ╔═╡ 2992a59f-3cdb-5b5e-b13a-55024cbd92b0
walk3_data = Dict("N" => 10, "y" => [0, 1, 0, 1, 0, 0, 0, 0, 0, 1])

# ╔═╡ 93df9bfc-808e-533b-b72f-69037c7e63ef
m = StanModel("bernoulli", walk3_stan)

# ╔═╡ 154278c9-a285-5d43-a244-efa9c9e866ba
walk3_fit = stan(m; data = walk3_data)

# ╔═╡ 121a0fcc-00a5-5b94-bc14-c701bc5cfccc
theta = stan_variable(walk3_fit, :theta)

# ╔═╡ adae6423-52a7-5c77-b986-8da72599428f
md"""
## With Makie

`density` is exported by both Makie and AlgebraOfGraphics, so `density!` is used here.
"""

# ╔═╡ bffb83c8-c6ef-5dce-bc0d-7f6ddbab5c96
let
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "theta", ylabel = "density", title = "Posterior of theta")
	lo, hi = quantile(theta, [0.05, 0.95])
	vspan!(ax, lo, hi; color = (:gray, 0.2))
	density!(ax, theta; color = (:steelblue, 0.4), strokecolor = :steelblue, strokewidth = 2)
	vlines!(ax, [mean(theta)]; color = :red, linestyle = :dash)
	f
end

# ╔═╡ 45c99caa-5945-548b-8a91-eb426f80fb9c
md"""
The shaded band is the 90% interval; the dashed line the mean.
"""

# ╔═╡ b7e8f10b-4706-533e-b633-776349df1f62
md"""
## With AlgebraOfGraphics
"""

# ╔═╡ 2e99cd6a-7fbe-515d-88e4-3843f8446cfb
plot_density(walk3_fit, [:theta])

# ╔═╡ 773ff9f1-80f0-5938-92f2-69990f7e666c
draw(data(DataFrame(theta = theta)) * mapping(:theta) *
	AlgebraOfGraphics.histogram(; bins = 50, normalization = :pdf))

# ╔═╡ 005eaec6-775e-5e47-97fb-bc7eba31c6aa
md"""
## Checks
"""

# ╔═╡ 2e7a1bbc-3cba-50ed-9315-c8727117d9fc
@testset "walkthrough3" begin
	@test length(theta) == 4000
	@test mean(theta) ≈ 0.33 rtol = 0.2
end

# ╔═╡ Cell order:
# ╟─13700d5a-421d-5650-b507-be24c227a852
# ╠═d9520b4c-2644-533a-a598-9b77b6704b38
# ╠═2abaef1e-23bc-5bc3-be06-5a88e14f743c
# ╠═90677d95-6c54-5614-8370-0abbbfd5918c
# ╠═17fe7b97-c83b-59a6-b8ea-ff58f001dabf
# ╠═555ac9ba-aa6e-5fa6-9285-27ea6b6ada20
# ╟─9e925cf5-92b1-5506-bd9a-ad18fc587499
# ╠═31557390-0993-5099-ac7a-c909bba34c6d
# ╠═2992a59f-3cdb-5b5e-b13a-55024cbd92b0
# ╠═93df9bfc-808e-533b-b72f-69037c7e63ef
# ╠═154278c9-a285-5d43-a244-efa9c9e866ba
# ╠═121a0fcc-00a5-5b94-bc14-c701bc5cfccc
# ╟─adae6423-52a7-5c77-b986-8da72599428f
# ╠═bffb83c8-c6ef-5dce-bc0d-7f6ddbab5c96
# ╟─45c99caa-5945-548b-8a91-eb426f80fb9c
# ╟─b7e8f10b-4706-533e-b633-776349df1f62
# ╠═2e99cd6a-7fbe-515d-88e4-3843f8446cfb
# ╠═773ff9f1-80f0-5938-92f2-69990f7e666c
# ╟─005eaec6-775e-5e47-97fb-bc7eba31c6aa
# ╠═2e7a1bbc-3cba-50ed-9315-c8727117d9fc
