### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 490f81a0-83e5-5f27-a5a8-e6de697f8459
md"""
# Binormal: a model without data

No data at all: the sampler draws from a bivariate normal with correlation 0.1.
`y` is a vector, so its columns in the DataFrame are `y.1` and `y.2`.

This notebook runs `examples/Binormal/binormal.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ dd366bd5-0b40-5d02-a866-acf2d6a49717
using Pkg

# ╔═╡ 01841f73-2406-57ba-81e8-c1296ef916de
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ f663682d-f263-5cf2-8238-243fcfe280f6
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

# ╔═╡ 2cd5e1c9-2e1f-52d2-a512-af45dc14990f
notebook_layout()

# ╔═╡ 934f6658-2295-5aad-ac0f-8bb4dec867f2
TableOfContents()

# ╔═╡ 0e5debc4-02d4-5f04-bde1-156f3d6a9688
md"""
## The Stan program
"""

# ╔═╡ 1d0cfba0-a6b4-51b9-a4c0-cacfd41c6441
binormal_stan = "
transformed data {
  matrix[2,2] Sigma;
  vector[2] mu;
  mu[1] = 0.0;
  mu[2] = 0.0;
  Sigma[1,1] = 1.0;
  Sigma[2,2] = 1.0;
  Sigma[1,2] = 0.10;
  Sigma[2,1] = 0.10;
}
parameters {
  vector[2] y;
}
model {
  y ~ multi_normal(mu, Sigma);
}
";

# ╔═╡ 7722d95a-8358-547d-a68e-1d450d7d2ece
md"""
## Sample
"""

# ╔═╡ 23962f98-4e1e-593c-83cc-9809322038f3
m = StanModel("binormal", binormal_stan)

# ╔═╡ 2b40877a-883e-5283-a8c2-74bd59835121
binormal_fit = stan(m)

# ╔═╡ efe29998-5de5-5a7b-a3be-3dabfe37f7fb
md"""
## Summary
"""

# ╔═╡ 7c1fe2a5-b6c6-5fdf-a9e2-c585a56fc904
summary_df(binormal_fit)

# ╔═╡ 5a556bc5-50cd-53d7-996b-a134aaebcb56
Chains(binormal_fit)

# ╔═╡ 88d49a43-02b8-5e6c-9a85-ad216315a200
md"""
## `y` as a draws × 2 matrix
"""

# ╔═╡ 92ba9be9-b115-5db1-a3af-07f69118e878
y = stan_variable(binormal_fit, :y)

# ╔═╡ 71db8fb1-158e-5e7d-9087-71fb35fb09f5
(means = vec(mean(y; dims = 1)), correlation = cor(y[:, 1], y[:, 2]))

# ╔═╡ b9e1e02b-6e05-5c0f-8d16-8fc04d337d58
md"""
## Plots
"""

# ╔═╡ e33bdf1d-7993-5dac-a370-b86716a7a5d8
plot_density(binormal_fit, [:y])

# ╔═╡ eda5d96c-c7a3-5ef2-822a-0c0d92504f17
plot_pairs(binormal_fit, "y.1", "y.2")

# ╔═╡ fadf59c8-0a7f-5774-96e2-fb03fc43dbe1
md"""
## Checks
"""

# ╔═╡ 53b68b43-b96d-515f-83aa-5d09256aac9d
@testset "binormal" begin
	@test size(y) == (4000, 2)
	@test vec(mean(y; dims = 1)) ≈ [0.0, 0.0] atol = 0.2
	@test cor(y[:, 1], y[:, 2]) ≈ 0.1 atol = 0.1
end

# ╔═╡ Cell order:
# ╟─490f81a0-83e5-5f27-a5a8-e6de697f8459
# ╠═dd366bd5-0b40-5d02-a866-acf2d6a49717
# ╠═01841f73-2406-57ba-81e8-c1296ef916de
# ╠═f663682d-f263-5cf2-8238-243fcfe280f6
# ╠═2cd5e1c9-2e1f-52d2-a512-af45dc14990f
# ╠═934f6658-2295-5aad-ac0f-8bb4dec867f2
# ╟─0e5debc4-02d4-5f04-bde1-156f3d6a9688
# ╠═1d0cfba0-a6b4-51b9-a4c0-cacfd41c6441
# ╟─7722d95a-8358-547d-a68e-1d450d7d2ece
# ╠═23962f98-4e1e-593c-83cc-9809322038f3
# ╠═2b40877a-883e-5283-a8c2-74bd59835121
# ╟─efe29998-5de5-5a7b-a3be-3dabfe37f7fb
# ╠═7c1fe2a5-b6c6-5fdf-a9e2-c585a56fc904
# ╠═5a556bc5-50cd-53d7-996b-a134aaebcb56
# ╟─88d49a43-02b8-5e6c-9a85-ad216315a200
# ╠═92ba9be9-b115-5db1-a3af-07f69118e878
# ╠═71db8fb1-158e-5e7d-9087-71fb35fb09f5
# ╟─b9e1e02b-6e05-5c0f-8d16-8fc04d337d58
# ╠═e33bdf1d-7993-5dac-a370-b86716a7a5d8
# ╠═eda5d96c-c7a3-5ef2-822a-0c0d92504f17
# ╟─fadf59c8-0a7f-5774-96e2-fb03fc43dbe1
# ╠═53b68b43-b96d-515f-83aa-5d09256aac9d
