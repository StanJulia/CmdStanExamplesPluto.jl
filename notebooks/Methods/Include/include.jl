### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ f1d8188b-54b5-5891-8834-dc89d6670b37
md"""
# #include and string interpolation

A Stan program can `#include` files; the folders searched are given with
`include_paths`. A Julia string can also interpolate into the program:
here the name of the included file.

This notebook runs `examples/Methods/Include/include.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 23854835-7262-5627-8af9-e50276493c05
using Pkg

# ╔═╡ 1f46f9e8-7c52-5ec2-9235-9790948c77c4
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 741d1abc-f755-5b26-be0b-8610f2908147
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

# ╔═╡ ec0730b7-fd3b-55a9-a8ab-154a1d3710f9
notebook_layout()

# ╔═╡ 0107343a-9edc-5599-82f9-362ebc8e1a41
TableOfContents()

# ╔═╡ 76d15a14-7b48-5b90-901d-fc689996a3ba
md"""
## The included file
"""

# ╔═╡ ed0a1314-6bf0-5ea8-b182-fec4026fb244
include_dir = example_path("Methods", "Include")

# ╔═╡ 86456de4-5eb6-534c-8f16-b4158f565778
Base.Text(read(joinpath(include_dir, "shared_funcs.stan"), String))

# ╔═╡ a2904a0e-4677-5ed6-88ac-9f017f413703
md"""
## The Stan program
"""

# ╔═╡ 45447a17-2d48-5f4e-9272-a5f47555d9ad
shared_file = "shared_funcs.stan"

# ╔═╡ cada0033-1573-5a5f-a4fb-25001c92031b
include_stan = "
functions {
  #include $(shared_file)
  //#include shared_funcs.stan // a comment
  void model_specific_function(){
      real x = 1.0;
      return;
  }
}
data {
  int<lower=1> N;
  array[N] int<lower=0,upper=1> y;
}
parameters {
  real<lower=0,upper=1> theta;
}
model {
  model_specific_function();
  theta ~ beta(my_function(),1);
  y ~ bernoulli(theta);
}
";

# ╔═╡ e8ddb701-bdd4-59ea-99bd-2b830755db30
md"""
## Compile and sample
"""

# ╔═╡ 5f9eaade-ee4d-5438-9b99-7ff053e3f87a
m = StanModel("parse_and_include", include_stan; include_paths = [include_dir])

# ╔═╡ 1d6970f5-4959-53a8-aca6-ae9de775157a
include_fit = stan(m; data = Dict("N" => 10, "y" => [0, 1, 0, 1, 0, 0, 0, 0, 0, 1]))

# ╔═╡ f3aa3594-2194-5bb0-9db4-bc899568ed75
md"""
## Summary
"""

# ╔═╡ f16582fc-12bf-5a96-b86f-02614c973847
summary_df(include_fit)

# ╔═╡ 10aa2240-23d1-5551-9229-998baecc1dba
plot_density(include_fit, [:theta])

# ╔═╡ 9c4fe01b-007d-57e0-a438-26f2b5c00b19
md"""
## Checks
"""

# ╔═╡ 9d6a2b26-36fd-55d2-819d-885812a9b93a
@testset "include" begin
	@test mean(stan_variable(include_fit, :theta)) ≈ 0.33 rtol = 0.1
end

# ╔═╡ Cell order:
# ╟─f1d8188b-54b5-5891-8834-dc89d6670b37
# ╠═23854835-7262-5627-8af9-e50276493c05
# ╠═1f46f9e8-7c52-5ec2-9235-9790948c77c4
# ╠═741d1abc-f755-5b26-be0b-8610f2908147
# ╠═ec0730b7-fd3b-55a9-a8ab-154a1d3710f9
# ╠═0107343a-9edc-5599-82f9-362ebc8e1a41
# ╟─76d15a14-7b48-5b90-901d-fc689996a3ba
# ╠═ed0a1314-6bf0-5ea8-b182-fec4026fb244
# ╠═86456de4-5eb6-534c-8f16-b4158f565778
# ╟─a2904a0e-4677-5ed6-88ac-9f017f413703
# ╠═45447a17-2d48-5f4e-9272-a5f47555d9ad
# ╠═cada0033-1573-5a5f-a4fb-25001c92031b
# ╟─e8ddb701-bdd4-59ea-99bd-2b830755db30
# ╠═5f9eaade-ee4d-5438-9b99-7ff053e3f87a
# ╠═1d6970f5-4959-53a8-aca6-ae9de775157a
# ╟─f3aa3594-2194-5bb0-9db4-bc899568ed75
# ╠═f16582fc-12bf-5a96-b86f-02614c973847
# ╠═10aa2240-23d1-5551-9229-998baecc1dba
# ╟─9c4fe01b-007d-57e0-a438-26f2b5c00b19
# ╠═9d6a2b26-36fd-55d2-819d-885812a9b93a
