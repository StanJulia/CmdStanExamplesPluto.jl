### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ a3e26387-a86b-5523-a3a2-66852508c638
md"""
# Optimize: the posterior mode

`Optimize` finds the mode with L-BFGS. With `save_iterations = true` every
iteration is kept; with `jacobian = true` the mode is taken on the
unconstrained scale (a MAP estimate of the transformed density), which for
this model moves it from 3/10 toward 4/12.

This notebook runs `examples/Methods/Optimize/optimize.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ be2b8e76-e60c-5d66-a4a7-fcf2eed8a203
using Pkg

# ╔═╡ accd9de8-3cca-5a9f-b477-039fcd04296c
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ d2cb2e10-463f-56cf-ae9c-71f10dc2569d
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

# ╔═╡ a9ca308a-4805-5299-a610-097ee3c31af2
notebook_layout()

# ╔═╡ 1b0f6a4f-f5f8-56f5-a024-216095295433
TableOfContents()

# ╔═╡ 5abb70d7-0115-5eca-85b2-310c3a97800c
md"""
## The Stan program and the data
"""

# ╔═╡ 5958f90b-8f3a-5448-b531-2d064be49bb9
opt_stan = "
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

# ╔═╡ efaf608e-f3a0-59ab-8438-483e8f49d68c
opt_data = Dict("N" => 10, "y" => [0, 1, 0, 1, 0, 0, 0, 0, 0, 1])

# ╔═╡ 6db13cb2-81f7-5a81-89b3-14c8ffc79848
m = StanModel("bernoulli", opt_stan)

# ╔═╡ b2db6484-ee39-5eed-ae7f-b667b342f2a9
md"""
## The mode
"""

# ╔═╡ 5adfbcd2-8c87-5a33-91d0-2b2ee9884caf
opt = stan(m, Optimize(); data = opt_data)

# ╔═╡ 64acb074-8358-5ca3-b378-578e53684a71
stan_variables(opt)

# ╔═╡ d4820824-8576-56a1-9cab-96208a3ba122
method_variables(opt)

# ╔═╡ 6675798d-2d81-57e4-bab6-45ad7035921e
md"""
## With the iterations saved

Every iteration is a row of `draws(opt2)`; `stan_variable` still gives the optimum (the last row).
"""

# ╔═╡ 140271b9-5e0f-5e2a-9f50-55fb2fdb9e58
opt2 = stan(m, Optimize(save_iterations = true); data = opt_data)

# ╔═╡ 6dafb762-31d8-55ea-a3c6-cf2ff378daf3
iters = draws(opt2)[:, findfirst(==("theta"), column_names(opt2)), 1]

# ╔═╡ 706ccf95-3cc0-564c-92bc-aed6b6c93d35
draw(data(DataFrame(iteration = 0:length(iters) - 1, theta = iters)) *
	mapping(:iteration, :theta) * (visual(Lines) + visual(Scatter));
	axis = (; title = "L-BFGS iterations"), figure = (; size = (650, 380)))

# ╔═╡ 1dab2587-610b-5a32-a846-45164ede828b
md"""
## On the unconstrained scale
"""

# ╔═╡ ead1493d-c228-5247-a3b7-57323ca6f733
opt3 = stan(m, Optimize(jacobian = true); data = opt_data)

# ╔═╡ dc7453a7-d8ab-5de3-b906-c86ade739774
modes = DataFrame(run = ["Optimize()", "save_iterations = true", "jacobian = true"],
	theta = [stan_variables(opt).theta, stan_variable(opt2, :theta), stan_variables(opt3).theta])

# ╔═╡ 604f70fb-2333-5a45-867f-5f283d601021
md"""
The two modes on the exact posterior `Beta(4, 8)`:
"""

# ╔═╡ 47e2594a-5ed1-5b00-8031-e9a6e0e408fe
let
	x = range(0, 1; length = 201)
	curve = DataFrame(theta = x, density = pdf.(Beta(4, 8), x))
	plt = data(curve) * mapping(:theta, :density) * visual(Lines) +
		data(modes[[1, 3], :]) * mapping(:theta, color = :run) * visual(VLines; linestyle = :dash)
	draw(plt; figure = (; size = (700, 400)))
end

# ╔═╡ a84f05d2-9564-5620-ba73-5d7404f7f1bb
md"""
## Checks
"""

# ╔═╡ a9d1d7d3-ddeb-57cb-9768-1ea9d76f91fa
@testset "optimize" begin
	@test stan_variables(opt).theta ≈ 0.3 atol = 0.001
	@test length(iters) > 1
	@test iters[end] == stan_variable(opt2, :theta)
	@test iters[end] ≈ 0.3 rtol = 0.01
	@test stan_variables(opt3).theta > stan_variables(opt).theta
end

# ╔═╡ Cell order:
# ╟─a3e26387-a86b-5523-a3a2-66852508c638
# ╠═be2b8e76-e60c-5d66-a4a7-fcf2eed8a203
# ╠═accd9de8-3cca-5a9f-b477-039fcd04296c
# ╠═d2cb2e10-463f-56cf-ae9c-71f10dc2569d
# ╠═a9ca308a-4805-5299-a610-097ee3c31af2
# ╠═1b0f6a4f-f5f8-56f5-a024-216095295433
# ╟─5abb70d7-0115-5eca-85b2-310c3a97800c
# ╠═5958f90b-8f3a-5448-b531-2d064be49bb9
# ╠═efaf608e-f3a0-59ab-8438-483e8f49d68c
# ╠═6db13cb2-81f7-5a81-89b3-14c8ffc79848
# ╟─b2db6484-ee39-5eed-ae7f-b667b342f2a9
# ╠═5adfbcd2-8c87-5a33-91d0-2b2ee9884caf
# ╠═64acb074-8358-5ca3-b378-578e53684a71
# ╠═d4820824-8576-56a1-9cab-96208a3ba122
# ╟─6675798d-2d81-57e4-bab6-45ad7035921e
# ╠═140271b9-5e0f-5e2a-9f50-55fb2fdb9e58
# ╠═6dafb762-31d8-55ea-a3c6-cf2ff378daf3
# ╠═706ccf95-3cc0-564c-92bc-aed6b6c93d35
# ╟─1dab2587-610b-5a32-a846-45164ede828b
# ╠═ead1493d-c228-5247-a3b7-57323ca6f733
# ╠═dc7453a7-d8ab-5de3-b906-c86ade739774
# ╟─604f70fb-2333-5a45-867f-5f283d601021
# ╠═47e2594a-5ed1-5b00-8031-e9a6e0e408fe
# ╟─a84f05d2-9564-5620-ba73-5d7404f7f1bb
# ╠═a9d1d7d3-ddeb-57cb-9768-1ea9d76f91fa
