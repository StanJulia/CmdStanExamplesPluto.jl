### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ fe8f36c0-6851-5370-aa84-a6a90534c9f4
md"""
# Bernoulli: one model, two runs

One compiled model, run twice with different seeds. In Stan.jl v10 a second
run overwrote the first one's files unless the model was copied to a new
`tmpdir`. In CmdStan.jl every run gets its own files
(`<name>_sample_run<k>_<chain>.csv`), so both results stay readable. The
warmup draws are saved too.

This notebook runs `examples/Bernoulli/bernoulli2.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 4348a689-3843-5c78-915e-117a9b84c724
using Pkg

# ╔═╡ 71cd236f-6ff1-5885-ac03-15b38df87493
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 4dc05dc5-a242-5680-a6c6-c4e74cbc3633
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

# ╔═╡ ad376a70-3171-510c-9af3-e49a2df8e522
notebook_layout()

# ╔═╡ 9e4556a1-c227-5be2-aa97-1317482dec90
TableOfContents()

# ╔═╡ 8cc4097c-8d36-560e-87bd-3a75d6a38a67
md"""
## The Stan program and the data
"""

# ╔═╡ d18af27e-8b46-5d83-9f05-eb1f2cbe665e
bernoulli2_stan = "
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

# ╔═╡ da51e6e5-556a-58c2-996c-25ddbcf1895b
bernoulli2_data = Dict("N" => 10, "y" => [0, 1, 0, 1, 0, 0, 0, 0, 0, 1])

# ╔═╡ 6ec9300f-3102-518c-b7ca-57198e18106b
md"""
## One model, one method, two runs
"""

# ╔═╡ 884f04ad-f9d8-5660-8efa-c0993268f2bf
m = StanModel("bernoulli2", bernoulli2_stan; tmpdir = mktempdir())

# ╔═╡ d5106a56-5a89-5cc2-861c-09771d2bda78
sample_method = Sample(num_warmup = 1000, num_samples = 1000, thin = 1,
	save_warmup = true, delta = 0.85)

# ╔═╡ f6d9fc2d-df89-5e10-95ec-e03f13fb80de
run1 = stan(m, sample_method; data = bernoulli2_data, seed = 1)

# ╔═╡ 02d09e6c-f06c-5b06-82a2-7a1c27ca7657
run2 = stan(m, sample_method; data = bernoulli2_data, seed = 2)

# ╔═╡ ecbf30b7-45c4-56de-9902-cf7095daa7a3
md"""
Each run has its own output files:
"""

# ╔═╡ 12ce5e44-f765-5c9d-8072-3969d7da50e3
(run1 = basename.(run1.output_files), run2 = basename.(run2.output_files))

# ╔═╡ fe714514-f404-5170-b8ed-bae33d453f3e
md"""
## The draws, warmup included

Draws 1–1000 of each chain are warmup.
"""

# ╔═╡ 6d32cfae-4b56-5fc8-87f6-7a93594926f1
df1 = DataFrame(run1; warmup = true)

# ╔═╡ 581c68cd-7f9d-5c62-8682-2f5124807bd6
df2 = DataFrame(run2; warmup = true)

# ╔═╡ 02c70f70-d170-5605-888f-4798bd05ff46
DataFrame(run1 = df1.theta[1001:1006], run2 = df2.theta[1001:1006])

# ╔═╡ c16c9b85-4499-55be-95f0-2d144812fe62
md"""
## Summary of run 1

`stansummary` leaves the warmup draws out.
"""

# ╔═╡ 636301d2-4728-5ff2-9abf-4744fa99ad69
summary_df(run1)

# ╔═╡ f3556bb6-69e0-537a-bba5-8de82eaf076b
md"""
## Traces, warmup included
"""

# ╔═╡ e3f301de-8561-57db-a9f5-01312d5be70a
let
	both = vcat(insertcols(df1[:, [:chain, :draw, :theta]], :run => "seed 1"),
		insertcols(df2[:, [:chain, :draw, :theta]], :run => "seed 2"))
	plt = data(both) *
		mapping(:draw, :theta, color = :chain => nonnumeric => "chain", row = :run) *
		visual(Lines; linewidth = 0.5)
	draw(plt; figure = (; size = (900, 450)))
end

# ╔═╡ acfab47c-9fe5-5905-a4f6-deb2e0b354da
md"""
## The two posteriors
"""

# ╔═╡ 15963529-1df0-56d4-aa03-fca37d5a4f8a
let
	post = vcat(DataFrame(theta = stan_variable(run1, :theta), run = "seed 1"),
		DataFrame(theta = stan_variable(run2, :theta), run = "seed 2"))
	draw(data(post) * mapping(:theta, color = :run) *
		AlgebraOfGraphics.density())
end

# ╔═╡ 9f97643a-d58b-5364-9968-19f89963a7f9
md"""
## Checks
"""

# ╔═╡ 14b7d609-b869-5b2d-aae1-6e35ebcde2b4
@testset "bernoulli2" begin
	@test run1.output_files != run2.output_files
	@test size(df1, 1) == 4 * 2000
	@test df1.theta != df2.theta
	@test mean(stan_variable(run2, :theta)) ≈ 0.33 rtol = 0.2
end

# ╔═╡ Cell order:
# ╟─fe8f36c0-6851-5370-aa84-a6a90534c9f4
# ╠═4348a689-3843-5c78-915e-117a9b84c724
# ╠═71cd236f-6ff1-5885-ac03-15b38df87493
# ╠═4dc05dc5-a242-5680-a6c6-c4e74cbc3633
# ╠═ad376a70-3171-510c-9af3-e49a2df8e522
# ╠═9e4556a1-c227-5be2-aa97-1317482dec90
# ╟─8cc4097c-8d36-560e-87bd-3a75d6a38a67
# ╠═d18af27e-8b46-5d83-9f05-eb1f2cbe665e
# ╠═da51e6e5-556a-58c2-996c-25ddbcf1895b
# ╟─6ec9300f-3102-518c-b7ca-57198e18106b
# ╠═884f04ad-f9d8-5660-8efa-c0993268f2bf
# ╠═d5106a56-5a89-5cc2-861c-09771d2bda78
# ╠═f6d9fc2d-df89-5e10-95ec-e03f13fb80de
# ╠═02d09e6c-f06c-5b06-82a2-7a1c27ca7657
# ╟─ecbf30b7-45c4-56de-9902-cf7095daa7a3
# ╠═12ce5e44-f765-5c9d-8072-3969d7da50e3
# ╟─fe714514-f404-5170-b8ed-bae33d453f3e
# ╠═6d32cfae-4b56-5fc8-87f6-7a93594926f1
# ╠═581c68cd-7f9d-5c62-8682-2f5124807bd6
# ╠═02c70f70-d170-5605-888f-4798bd05ff46
# ╟─c16c9b85-4499-55be-95f0-2d144812fe62
# ╠═636301d2-4728-5ff2-9abf-4744fa99ad69
# ╟─f3556bb6-69e0-537a-bba5-8de82eaf076b
# ╠═e3f301de-8561-57db-a9f5-01312d5be70a
# ╟─acfab47c-9fe5-5905-a4f6-deb2e0b354da
# ╠═15963529-1df0-56d4-aa03-fca37d5a4f8a
# ╟─9f97643a-d58b-5364-9968-19f89963a7f9
# ╠═14b7d609-b869-5b2d-aae1-6e35ebcde2b4
