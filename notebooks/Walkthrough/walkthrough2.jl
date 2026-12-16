### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ d4389980-f60d-5356-bc84-84d47ab549aa
md"""
# Walkthrough 2: simulated data, inits, reading results

Statistical Rethinking's model m6.1: height on the lengths of both legs. The
two legs are almost the same length, so the two slopes are nearly collinear:
their sum is well determined, each on its own is not. The notebook also
shows starting values and the ways to read results.

This notebook runs `examples/Walkthrough/walkthrough2.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 70c4006e-1f6f-5407-b9e2-50454e674cba
using Pkg

# ╔═╡ 2d230fd6-13ec-5919-a59c-426bf74507e2
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 80253309-20b0-5dea-99be-e93fbae5d376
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

# ╔═╡ 130519b7-f80a-5aef-bea3-d835f5241163
notebook_layout()

# ╔═╡ 67180e29-a86d-5a6a-88b2-0de1f0d22df0
TableOfContents()

# ╔═╡ 21513146-97ef-5582-b193-2d602c2c87cb
md"""
## Simulated data

The seed makes the data reproducible (the script itself is not seeded).
"""

# ╔═╡ 707eeda4-c2ea-5d67-b25b-d5ff0cc958b2
legs = let
	Random.seed!(1)
	N = 100
	df = DataFrame(height = rand(Normal(10, 2), N), leg_prop = rand(Uniform(0.4, 0.5), N))
	df.leg_left = df.leg_prop .* df.height + rand(Normal(0, 0.02), N)
	df.leg_right = df.leg_prop .* df.height + rand(Normal(0, 0.03), N)
	df
end

# ╔═╡ 4df79935-83a0-5517-bb99-c28394ae40fa
let
	long = stack(legs, [:leg_left, :leg_right]; variable_name = :leg, value_name = :length)
	draw(data(long) * mapping(:length => "leg length", :height, color = :leg) *
		visual(Scatter; alpha = 0.6))
end

# ╔═╡ 60aa49b4-9592-5b1a-9028-a81b9948cb99
md"""
## The Stan program
"""

# ╔═╡ 17d24ac2-d2d4-5bcd-950c-effad5b399e4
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

# ╔═╡ bd8a9de1-4ee3-5520-88ba-ea9d9b120f39
m6_1s = StanModel("m6.1s", m6_1_stan)

# ╔═╡ 5a26a2e5-c28f-5459-8fb0-c4f92435281e
legs_data = (H = legs.height, LL = legs.leg_left, LR = legs.leg_right, N = nrow(legs))

# ╔═╡ 270d4058-9b15-5335-8393-18772426365c
md"""
## A run with a higher `delta`, read as a nested DataFrame
"""

# ╔═╡ 08e4805f-3ade-501c-943e-3a38ec33ccc0
walk2_fit1 = stan(m6_1s, Sample(delta = 0.85); data = legs_data)

# ╔═╡ 9b070641-0409-52c2-bf22-1d2363ecb17f
ndf = DataFrame(walk2_fit1; nested = true)

# ╔═╡ 759d9b00-ec18-561c-9d29-1435fdebab05
md"""
## A run with starting values
"""

# ╔═╡ 4b4c88ab-aa7e-59c8-989f-8a440b0038ad
inits = (a = 2.0, b = [1.0, 2.0], sigma = 1.0)

# ╔═╡ b34ad67b-34f5-5d8a-b9d3-a31d255fbbf9
walk2_fit2 = stan(m6_1s; data = legs_data, init = inits)

# ╔═╡ 4bc2f424-fa35-5fea-9a07-fe41fec4f4b6
md"""
## Summary
"""

# ╔═╡ bd5e2e75-b44d-5c04-8a8a-799a4060361c
summary_df(walk2_fit2)

# ╔═╡ 5befd27f-277a-5ad6-82b9-47a663a72565
md"""
## Flat and shaped results

`DataFrame` is flat (`b.1`, `b.2`); `stan_variables` keeps `b` as a draws × 2 matrix.
"""

# ╔═╡ 01ca399f-2b39-5661-93c4-c8ac970be1db
post = DataFrame(walk2_fit2)

# ╔═╡ a2e5191e-0272-52d2-a9af-2cb5a5f24221
nt = stan_variables(walk2_fit2)

# ╔═╡ 9bffd7f7-73bd-55f6-b47a-dc9acc6d4abd
b_mean = vec(mean(nt.b; dims = 1))

# ╔═╡ faf93f92-b6aa-5e72-be74-b5856abb5686
md"""
## Plots
"""

# ╔═╡ f3148c3d-4973-52f4-8b4c-56015143f934
plot_density(walk2_fit2, [:a, :b, :sigma])

# ╔═╡ ba795141-f48d-52a4-a21b-9584373496da
md"""
The slopes are strongly negatively correlated:
"""

# ╔═╡ 54053fee-e01d-547a-88fe-a7ff2d755f31
plot_pairs(walk2_fit2, "b.1", "b.2")

# ╔═╡ 1db9e6da-fe11-5cb2-8303-47eeb7fe5df9
md"""
Their sum is close to `1 / 0.45`, the inverse of the average leg proportion:
"""

# ╔═╡ c039a8a2-7c19-59c5-961c-4802683956cd
let
	b = stan_variable(walk2_fit2, :b)
	draw(data(DataFrame(sum_b = b[:, 1] .+ b[:, 2])) * mapping(:sum_b => "b[1] + b[2]") *
		AlgebraOfGraphics.density();
		axis = (; title = "Only the sum of the slopes is well determined"))
end

# ╔═╡ c0f8d0fa-116a-5299-90ac-8b2fdfda4cdc
md"""
## Checks
"""

# ╔═╡ 0fcafeaa-1436-5b36-b43f-83cb0f46cff4
@testset "walkthrough2" begin
	@test size(nt.b) == (4000, 2)
	@test "b.1" in names(post)
	@test sum(b_mean) ≈ 1 / 0.45 rtol = 0.2
end

# ╔═╡ Cell order:
# ╟─d4389980-f60d-5356-bc84-84d47ab549aa
# ╠═70c4006e-1f6f-5407-b9e2-50454e674cba
# ╠═2d230fd6-13ec-5919-a59c-426bf74507e2
# ╠═80253309-20b0-5dea-99be-e93fbae5d376
# ╠═130519b7-f80a-5aef-bea3-d835f5241163
# ╠═67180e29-a86d-5a6a-88b2-0de1f0d22df0
# ╟─21513146-97ef-5582-b193-2d602c2c87cb
# ╠═707eeda4-c2ea-5d67-b25b-d5ff0cc958b2
# ╠═4df79935-83a0-5517-bb99-c28394ae40fa
# ╟─60aa49b4-9592-5b1a-9028-a81b9948cb99
# ╠═17d24ac2-d2d4-5bcd-950c-effad5b399e4
# ╠═bd8a9de1-4ee3-5520-88ba-ea9d9b120f39
# ╠═5a26a2e5-c28f-5459-8fb0-c4f92435281e
# ╟─270d4058-9b15-5335-8393-18772426365c
# ╠═08e4805f-3ade-501c-943e-3a38ec33ccc0
# ╠═9b070641-0409-52c2-bf22-1d2363ecb17f
# ╟─759d9b00-ec18-561c-9d29-1435fdebab05
# ╠═4b4c88ab-aa7e-59c8-989f-8a440b0038ad
# ╠═b34ad67b-34f5-5d8a-b9d3-a31d255fbbf9
# ╟─4bc2f424-fa35-5fea-9a07-fe41fec4f4b6
# ╠═bd5e2e75-b44d-5c04-8a8a-799a4060361c
# ╟─5befd27f-277a-5ad6-82b9-47a663a72565
# ╠═01ca399f-2b39-5661-93c4-c8ac970be1db
# ╠═a2e5191e-0272-52d2-a9af-2cb5a5f24221
# ╠═9bffd7f7-73bd-55f6-b47a-dc9acc6d4abd
# ╟─faf93f92-b6aa-5e72-be74-b5856abb5686
# ╠═f3148c3d-4973-52f4-8b4c-56015143f934
# ╟─ba795141-f48d-52a4-a21b-9584373496da
# ╠═54053fee-e01d-547a-88fe-a7ff2d755f31
# ╟─1db9e6da-fe11-5cb2-8303-47eeb7fe5df9
# ╠═c039a8a2-7c19-59c5-961c-4802683956cd
# ╟─c0f8d0fa-116a-5299-90ac-8b2fdfda4cdc
# ╠═0fcafeaa-1436-5b36-b43f-83cb0f46cff4
