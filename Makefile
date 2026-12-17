# nuclis task runner: thin wrappers around `zig build`. Run `make help`.
#
# Variables (override on the command line, e.g. `make bench MODEL=/x.gguf`):
#   MODEL     GGUF path for full-model targets (default: the pinned artifact)
#   OPT       Zig optimize mode for release/metal targets (ReleaseSafe)
#   BACKEND   cpu | metal for run targets (metal)
#   PROMPT    prompt text for run/bench targets
#   ARGS      extra arguments appended to run/bench/generate, and to the gate, shot, and watch targets
#   PREFIX    install root for `make install` ($(HOME)/.local: the binary goes to $(PREFIX)/bin)
#   VARIANT   agent-eval: the label of the run (baseline)
#   NAME      workload, gate: which (a name or a glob)
#   BASE      verify-auto, verify-changed: the revision to compare against
#   V, TIERS  release, tag, version: the version, and what the release tiers did
#   CAPTURE   bench-kernels, bench-matvec-rows, bench-attention: the kernels to capture
#   LINUX_OPT, LINUX_PREFIX  build-linux: the optimize mode (Debug) and the install prefix

ZIG      ?= zig
# The main checkout, whose global Zig cache and downloads its worktrees share.
MAIN_ROOT := $(abspath $(dir $(shell git rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo .git)))
# `zig build` reads the global cache location from the environment only.
export ZIG_GLOBAL_CACHE_DIR ?= $(MAIN_ROOT)/.zig-cache/global
OPT      ?= ReleaseSafe
MODEL    ?= $(HOME)/.nuclis/models/unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf
BACKEND  ?= metal
VARIANT  ?= baseline
PROMPT   ?= Write a Zig function that reverses a string.
ARGS     ?=
PREFIX   ?= $(HOME)/.local
BIN      := ./zig-out/bin/nuclis
# The release's Linux build: CPU only, x86-64 with AVX2 and glibc 2.35 or
# newer (docs/development.md § Linux); release.yml builds through this target.
LINUX_TARGET := x86_64-linux-gnu.2.35
LINUX_CPU    := x86_64_v3
LINUX_OPT    ?= Debug
LINUX_PREFIX ?= .zig-cache/linux
METAL    := -Dmetal=true -Doptimize=$(OPT)

.DEFAULT_GOAL := build
.PHONY: help build index debug build-cpu build-linux metal install uninstall test test-metal test-tiny test-tiny-all fuzz input-safety kernel-hashes-check check check-gpu check-all watch ci-test scripts-validate gates-tool verify-auto verify verify-release verify-long verify-cpu verify-changed sweep gate gates-list gates-costs gates-validate \
        fmt fmt-check fmt-py lint-py inspect validate generate bench bench-profile bench-kernels bench-matvec-split bench-matmul bench-matvec-rows bench-hadamard bench-experts bench-attention \
        workload workloads-list workloads-validate speed speed-base spec-matrix \
        agent agent-eval api-check shot playground model-ls eval-corpus speech-corpus trace capture clean clean-cache distclean hf-downloader test-hf release-draft tag site-check site-serve docs-check docs-gen docs-facts-bin docs-facts-check

help: ## Show this help
	@awk 'BEGIN{FS=":.*##"} /^[a-zA-Z_-]+:.*##/{printf "  \033[36m%-24s\033[0m %s\n",$$1,$$2}' $(MAKEFILE_LIST)
	@echo; echo "Variables: MODEL OPT BACKEND PROMPT ARGS PREFIX VARIANT NAME BASE V TIERS CAPTURE LINUX_OPT LINUX_PREFIX  (see Makefile header)"

# ---- build -----------------------------------------------------------------

build: ## Release build (Metal is on by default on Apple Silicon)
	$(ZIG) build -Doptimize=$(OPT)

debug: ## Debug build
	$(ZIG) build

build-cpu: ## Release build without the Metal backend (-Dmetal=false)
	$(ZIG) build -Doptimize=$(OPT) -Dmetal=false

# The release's Linux target, into its own prefix so ./zig-out keeps this
# machine's binary. It proves the tree compiles for Linux; the Linux tests
# run in CI.
build-linux: ## Cross-compile the CPU-only Linux build into $(LINUX_PREFIX) (compiles only; CI runs its tests)
	$(ZIG) build -Dmetal=false -Doptimize=$(LINUX_OPT) -Dtarget=$(LINUX_TARGET) -Dcpu=$(LINUX_CPU) --prefix $(LINUX_PREFIX)

metal: ## Release build with the Metal backend stated explicitly
	$(ZIG) build $(METAL)

# The old binary is removed before the copy, never overwritten in place: on
# Apple Silicon the kernel keeps the old file's code signature cached, and a
# binary rewritten under it is killed at launch.
install: metal ## Install the Metal build as PREFIX/bin/nuclis (PREFIX=~/.local by default)
	@mkdir -p "$(PREFIX)/bin"
	@rm -f "$(PREFIX)/bin/nuclis"
	@cp $(BIN) "$(PREFIX)/bin/nuclis"
	@echo "installed $(PREFIX)/bin/nuclis ($$("$(PREFIX)/bin/nuclis" --version))"
	@case ":$$PATH:" in *":$(PREFIX)/bin:"*) ;; *) echo "note: $(PREFIX)/bin is not on PATH";; esac
	@echo "shell completion: nuclis completion --help"

uninstall: ## Remove PREFIX/bin/nuclis
	rm -f "$(PREFIX)/bin/nuclis"

# ---- tests -----------------------------------------------------------------

test: ## Default unit tests (no model, no GPU)
	$(ZIG) build test --summary all

test-metal: ## GPU kernel fixture/lifecycle checks (needs a Metal device, no model)
	$(ZIG) build test-metal $(METAL)

test-tiny: ## Metal against the CPU reference on active generated models (needs a Metal device, no download)
	$(ZIG) build test-tiny $(METAL)

test-tiny-all: ## Metal against the CPU reference on every generated model, archived families included
	$(ZIG) build test-tiny $(METAL) -- all

watch: ## Compile errors on every save, in about 0.25 s (Ctrl-C to stop; docs/guide/code.md § Toolchain)
	$(ZIG) build check -fincremental --watch $(ARGS)

fuzz: ## One fuzz test under the fuzzer for SECONDS (default 60): TARGET=NAME; without TARGET, the list (docs/guide/code.md § Hostile input)
	python3 scripts/gate/fuzz.py $(if $(TARGET),--target $(TARGET) --seconds $(or $(SECONDS),60),--list)

input-safety: ## No panic, assert, unchecked cast, or forced optional on outside input without a `// checked:` reason
	python3 scripts/repo/input-safety-check.py --self-test
	python3 scripts/repo/input-safety-check.py

kernel-hashes-check: ## No Metal function modified or added since the baseline in the main checkout's .zig-cache (whole ones may go; passes without a baseline)
	python3 scripts/repo/kernel-hashes-check.py --self-test
	python3 scripts/repo/kernel-hashes-check.py

check: fmt-check input-safety kernel-hashes-check test gates-validate workloads-validate scripts-validate docs-facts-check ## Fast check: format, input-safety, kernel hashes, unit tests (fuzz corpora included), manifests, scripts, and docs facts (no GPU)

check-gpu: test-metal test-tiny ## Metal kernel checks and active tiny-model checks (needs a Metal device, no download)

check-all: check test-metal test-tiny-all ## Full check: `make check` plus GPU kernel checks and every tiny-model variant (archived included)

# ---- gates (gates.json; docs/development.md § Gates) ----------------------
# Every model-specific numerical check is a gate in the manifest, run by the
# Zig runner in tools/gates: a tier (verify = Metal, minutes; verify-release =
# whole files, before a release; verify-cpu = the CPU reference, hours), and
# impact from the import graph, not hand-kept paths. `make verify-auto` runs
# what a change needs: the model-free checks, the impacted gates, then names
# the tiers it requires. A pass is remembered; ARGS=--no-cache runs it again.

GATES := ./zig-out/bin/nuclis-gates

gates-tool: ## Build the gate runner (zig-out/bin/nuclis-gates)
	$(ZIG) build gates-tool -Doptimize=$(OPT)

BASE ?= HEAD
verify-auto: eval-corpus gates-tool ## What a change needs: the model-free checks its paths select, the gates its impact selects (cheapest first, stop at the first failure), then the tiers it requires; BASE= defaults to where the branch left origin/main
	$(GATES) --auto $(if $(filter command line,$(origin BASE)),$(BASE)) $(ARGS)

verify: eval-corpus gates-tool ## The fast Metal tier: one representative file per family and the paths only a variant has (once per unit)
	$(GATES) --tier verify $(ARGS)

verify-release: eval-corpus gates-tool ## Whole-file acceptance before a release: 8-window perplexities, draft statistics, second sizes of a verify path
	$(GATES) --tier verify-release --strict $(ARGS)

verify-long: eval-corpus gates-tool ## The long-context tier: 4K-token perplexity (Gemma 4 E4B so far), when a unit touches attention, the caches, or a windowed schedule, and before a release
	$(GATES) --tier verify-long $(ARGS)

verify-cpu: gates-tool ## The CPU-reference tier (hours): when a unit changes what the CPU reference computes, and before a release
	$(GATES) --tier verify-cpu $(ARGS)

verify-changed: eval-corpus gates-tool ## The gates the change from $(BASE) selects (BASE=HEAD, untracked files count); ARGS='--tier verify-long' or '--tier verify-cpu' for those tiers
	$(GATES) --changed $(BASE) $(ARGS)

sweep: eval-corpus gates-tool ## Every tier's gates not already cached, cheapest first, with skips reported
	$(GATES) --sweep $(ARGS)

gate: eval-corpus gates-tool ## Gates by name or pattern: make gate NAME=gemma4-e4b-trace-f16, NAME='qwen38-*' (ARGS=--dry-run prints the commands)
	$(GATES) --gate $(NAME) $(ARGS)

gates-list: gates-tool ## Every gate with its tier, family, model, evidence, and last seconds
	$(GATES) --list

gates-costs: gates-tool ## Each tier's and the canaries' last passing seconds against their budgets, as Markdown
	$(GATES) --costs

gates-validate: gates-tool ## Validate gates.json against the tree (no model)
	$(GATES) --validate

# ---- workloads (workloads.json; docs/benchmarks/README.md § The record) ---------
# Every benchmark workload is data: one `nuclis bench` invocation (or the
# acceptance script) with its model from gates.json; reports are saved under
# .zig-cache/bench/<workload>/ and scripts/bench/bench-report.py makes the tables.

workload: ## Run workloads by name or glob: make workload NAME=qwen38/prose512-draft, NAME='gemma4-e4b/*' (ARGS=--dry-run)
	python3 scripts/bench/workloads.py --run $(NAME) $(ARGS)

workloads-list: ## Every workload with its model's status, shape, and evidence
	python3 scripts/bench/workloads.py --list

workloads-validate: ## Validate workloads.json and run the driver's, the report script's, the speed loop's, the speculative matrix's, and the acceptance baseline's self-tests (no model)
	python3 scripts/bench/workloads.py --validate
	python3 scripts/bench/bench-report.py --self-test
	python3 scripts/bench/speed.py --self-test
	python3 scripts/bench/spec-matrix.py --self-test
	python3 scripts/bench/nuclis-baseline.py --self-test

# ---- the speed loop (scripts/bench/speed.py; docs/benchmarks/README.md § The speed loop) --
# A saved base binary against the tree, interleaved on saved prefixes under
# .zig-cache/speed/; the keep rule decides.

speed-base: metal ## Save the built binary as the speed loop's base (.zig-cache/speed/base, with its revision)
	python3 scripts/bench/speed.py --save-base

speed: metal ## Interleaved A/B of the tree against the base: make speed ARGS='--contexts 512,4096 --verify-rows 1,4,8 --model qwen38'
	python3 scripts/bench/speed.py $(ARGS)

spec-matrix: metal ## Real speculation, off/on pairs per cell: make spec-matrix ARGS='--model qwen38 --contexts 512,4096,code --drafts 2-7'
	python3 scripts/bench/spec-matrix.py $(ARGS)

# ---- formatting ------------------------------------------------------------

fmt: ## Format Zig sources and build files in place
	$(ZIG) fmt build.zig build.zig.zon src/ inference/ huggingface/ tools/

# What CI's test job and release.yml run: the checks that need no GPU, no
# model, and no network.
ci-test: fmt-check input-safety gates-validate ## CI's checks without a GPU: format, input safety, unit tests, the gate manifest
	$(ZIG) build test --summary all

scripts-validate: ## The self-tests of the script helpers: the shared server module and the screenshot harness (no model)
	python3 scripts/lib/serve.py
	python3 scripts/app/tui-shot.py --self-test

fmt-check: ## Fail if any Zig source is not formatted
	$(ZIG) fmt --check build.zig build.zig.zon src/ inference/ huggingface/ tools/

# The Python scripts' tools, pinned and fetched by uv (pyproject.toml).
RUFF    := uvx ruff@0.14.11
PYRIGHT := uvx basedpyright@1.40.1

fmt-py: ## Format the Python scripts in place (ruff)
	$(RUFF) format scripts

docs-check: ## The documents hold: links and anchors, generated blocks current against docs/facts.json and the manifests, kinds, named things, budgets, listing (no build, no network); ARGS='--move old=new' moves documents and rewrites them
	python3 scripts/repo/docs-check.py --self-test
	python3 scripts/repo/docs-gen.py --self-test
	python3 scripts/repo/docs-gen.py --check
	python3 scripts/repo/docs-check.py $(ARGS)

# The facts the generated blocks render from (docs/README.md § Generated
# blocks), collected with a Debug build in its own prefix so ./zig-out keeps
# this machine's binary.
DOCS_BIN := .zig-cache/docs-facts/bin/nuclis
docs-facts-bin:
	$(ZIG) build --prefix .zig-cache/docs-facts

docs-gen: docs-facts-bin ## Collect docs/facts.json from the code and rewrite every generated block in the documents
	python3 scripts/repo/docs-gen.py --facts $(DOCS_BIN)

docs-facts-check: docs-facts-bin ## docs/facts.json agrees with the code (a new flag, key, limit, or encoding needs make docs-gen)
	python3 scripts/repo/docs-gen.py --check-facts $(DOCS_BIN)

site-check: ## Check the engine.nuclis.dev site in site/: references, head tags, CSP fit, versions, and the README's figures (no model, no network)
	python3 scripts/repo/site-check.py --self-test
	python3 scripts/repo/site-check.py

site-serve: ## Preview the engine.nuclis.dev site at http://localhost:8000 (Cloudflare's _headers are not applied)
	python3 -m http.server 8000 --directory site

lint-py: ## Lint, format-check, and type-check the Python scripts (ruff, basedpyright)
	$(RUFF) check scripts
	$(RUFF) format --check scripts
	$(PYRIGHT) scripts

# ---- run (always the freshly built binary) --------------------------------

inspect: metal ## Inspect the model container
	$(BIN) inspect --model "$(MODEL)" $(ARGS)

validate: metal ## Check MODEL against its family's adapter (any family)
	$(BIN) validate --model "$(MODEL)" $(ARGS)

generate: metal ## Generate text: make generate PROMPT='...' BACKEND=cpu|metal ARGS='--max-tokens 64'
	$(BIN) generate --backend $(BACKEND) --model "$(MODEL)" --prompt "$(PROMPT)" $(ARGS)

bench: metal ## Repeated prefill/decode measurement (see docs/benchmarks/README.md)
	$(BIN) bench --backend $(BACKEND) --model "$(MODEL)" --prompt "$(PROMPT)" --max-tokens 64 --ctx-size 2048 $(ARGS)

bench-profile: metal ## Per-kernel GPU time per token from GPU timestamps (diagnostic; see docs/benchmarks/README.md)
	$(BIN) bench --backend metal --model "$(MODEL)" --prompt "$(PROMPT)" --max-tokens 64 --ctx-size 2048 --profile $(ARGS)

# CAPTURE=<substring> on bench-kernels, bench-matvec-rows, bench-attention:
# each matching case's last warm-up command buffer into
# .zig-cache/trace/kernels/<label>.gputrace (small; open in Xcode for counters).
CAPTURE_ENV = $(if $(CAPTURE),rm -rf .zig-cache/trace/kernels && mkdir -p .zig-cache/trace/kernels && MTL_CAPTURE_ENABLED=1 NUCLIS_CAPTURE="$(CAPTURE)")

bench-kernels: ## Achieved GB/s of each matvec kernel on model-shaped matrices, or ARGS="<ENCODING> [<shape substring>]" (no model)
	$(CAPTURE_ENV) $(ZIG) build bench-kernels $(METAL) $(if $(ARGS),-- $(ARGS))

bench-matvec-split: ## Split-K matvec GB/s on the row-poor shapes at 1/2/4/8 splits, or ARGS=<ENCODING> (no model)
	$(ZIG) build bench-matvec-split $(METAL) $(if $(ARGS),-- $(ARGS))

bench-matmul: ## Throughput of the batched prefill matmul on model shapes, 256 tokens or ARGS=<tokens> (no model)
	$(ZIG) build bench-matmul $(METAL) $(if $(ARGS),-- $(ARGS))

bench-matvec-rows: ## Multi-row matvec vs the 16x8 tile at 1-8 rows, or ARGS="<max rows> [head|frag|gemma|inkling]" (no model)
	$(CAPTURE_ENV) $(ZIG) build bench-matvec-rows $(METAL) $(if $(ARGS),-- $(ARGS))

bench-hadamard: ## GPU time of one token's 258 Hadamard transforms on the Bonsai schedule, and per block (no model; docs/engine/metal-backend.md)
	$(ZIG) build bench-hadamard $(METAL)

bench-experts: ## GB/s of the gathered expert kernels on model shapes, 8 of 128 experts; prefill tiles over ARGS=<chunk> [encoding] (no model)
	$(ZIG) build bench-experts $(METAL) $(if $(ARGS),-- $(ARGS))

bench-attention: ## Prefill chunk attention, row-split vs register-reuse, 4K-32K visible and the verify-shaped counts; ARGS="gemma [<case>]" for Gemma 4's shapes (no model)
	$(CAPTURE_ENV) $(ZIG) build bench-attention $(METAL) $(if $(ARGS),-- $(ARGS))

agent: metal ## Interactive agent surface on the engine (Metal by default; ARGS="--think low")
	$(BIN) agent --backend $(BACKEND) --model "$(MODEL)" $(ARGS)

playground: ## Generate the agent's scratch project under .zig-cache/playground/ (scripts/app/playground.py) and print its path
	python3 scripts/app/playground.py

api-check: metal ## nuclis serve's OpenAI-compatible routes against a real model (not a gate): make api-check ARGS='--model gemma-4-e4b-qat' (scripts/app/api-check.py --help)
	python3 scripts/app/api-check.py --binary $(BIN) $(ARGS)

agent-eval: build ## The agent's task list against the playground: make agent-eval VARIANT=name ARGS='--system-prompt p.txt --seeds 1,2' (scripts/app/agent-eval.py --help)
	python3 scripts/app/agent-eval.py --variant $(VARIANT) $(ARGS)

shot: metal ## Drive `nuclis agent` in a Rex terminal and capture its screen: make shot ARGS='until=ready,60 capture=idle --stop' (scripts/app/tui-shot.py --help)
	python3 scripts/app/tui-shot.py --command "$(BIN) agent --backend $(BACKEND) --model $(MODEL)" $(ARGS)

model-ls: build ## List the model files (GGUF, safetensors) under <root>/models with their provenance sidecars
	$(BIN) model ls $(ARGS)

index: build ## Write src/catalog.json, the index as data for the gate runner and the bench scripts
	$(BIN) __index > src/catalog.json

# ---- the perplexity gates' text (docs/guide/eval.md) --------------------
# Fetched, never committed; the pinned references name its SHA-256 and
# `nuclis eval --reference` refuses any other file.

# The gates read .reference/ under the tree they run in, so a worktree links the
# main checkout's folder unless it has its own.
link_reference = @[ -e .reference/$(1) ] || { mkdir -p .reference && ln -sfn "$(MAIN_ROOT)/.reference/$(1)" .reference/$(1); }

EVAL_DIR := $(MAIN_ROOT)/.reference/eval
EVAL_TEXT := $(EVAL_DIR)/wikitext-2-raw/wiki.test.raw
eval-corpus: ## Fetch wikitext-2-raw (the perplexity gates' text) into the main checkout's .reference/eval and check its SHA-256
	@mkdir -p $(EVAL_DIR)
	$(call link_reference,eval)
	@test -f $(EVAL_TEXT) || (curl -fsSL -o $(EVAL_DIR)/wikitext-2-raw-v1.zip \
	  https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && \
	  unzip -o -q $(EVAL_DIR)/wikitext-2-raw-v1.zip -d $(EVAL_DIR))
	@echo "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08  $(EVAL_TEXT)" | shasum -a 256 -c -

# ---- the speech corpus (docs/models/nemotron-asr.md) ---------------------
# Public clips with human transcripts, each pinned by SHA-256 in
# tests/fixtures/speech-corpus.json; fetched, never committed.

speech-corpus: ## Fetch the speech corpus (LibriSpeech test-clean, FLEURS) into the main checkout's .reference/speech and check every clip's SHA-256
	@mkdir -p $(MAIN_ROOT)/.reference/speech
	$(call link_reference,speech)
	python3 scripts/fixtures/speech-corpus.py fetch

# ---- GPU trace (Xcode Instruments via xctrace; see AGENTS.md § Local toolchain) --

XCODE_DEV ?= /Applications/Xcode.app/Contents/Developer
TRACE_OUT ?= .zig-cache/trace/bench.trace
# RUN="BINARY ARGS" launches that command instead of `bench`; under `capture`
# it must take `--capture PATH`, as a family check's --bench does.
RUN ?=
trace: metal ## Metal System Trace of one `bench` run, or of RUN="BINARY ARGS", under xctrace (needs Xcode.app; output under .zig-cache/trace)
	mkdir -p $(dir $(TRACE_OUT)) && rm -rf "$(TRACE_OUT)"
	DEVELOPER_DIR=$(XCODE_DEV) xcrun xctrace record --template 'Metal System Trace' --instrument 'Metal GPU Counters' \
	  --output "$(TRACE_OUT)" --no-prompt --launch -- \
	  $(if $(RUN),$(RUN),$(BIN) bench --backend metal --model "$(MODEL)" \
	  --prompt "$(PROMPT)" --max-tokens 64 --ctx-size 2048 --repeat 1 --warmup 1 $(ARGS))
	DEVELOPER_DIR=$(XCODE_DEV) xcrun xctrace export --input "$(TRACE_OUT)" --toc | grep -o '<table schema="metal-gpu[^"]*"' | sort -u

CAPTURE_OUT ?= .zig-cache/trace/decode.gputrace
capture: metal ## One decode step, or one command buffer of RUN="BINARY ARGS", captured into a .gputrace for Xcode's Metal debugger (counters, limiters, occupancy; output under .zig-cache/trace)
	mkdir -p $(dir $(CAPTURE_OUT)) && rm -rf "$(CAPTURE_OUT)"
	MTL_CAPTURE_ENABLED=1 $(if $(RUN),$(RUN) --capture "$(CAPTURE_OUT)",$(BIN) bench --backend metal --model "$(MODEL)" --prompt "$(PROMPT)" --max-tokens 8 \
	  --ctx-size 2048 --repeat 1 --warmup 0 --capture "$(CAPTURE_OUT)" $(ARGS))
	@echo "open $(CAPTURE_OUT)   # Xcode: Metal debugger, Performance / Counters"

# ---- huggingface package (a path dependency of the root build) -----------------

hf-downloader: ## Build the package's standalone downloader (zig-out/bin/hf-downloader)
	$(ZIG) build hf-downloader -Doptimize=$(OPT)

test-hf: ## Offline tests of the huggingface package only (`make test` includes them)
	$(ZIG) build test-hf

# ---- releases (docs/development.md § Versioning) ----------------------------
# What merged, for the highlights; the annotated tag on main, which
# `release.yml` builds, attests, and publishes (scripts/repo/release.py).

release-draft: ## What merged since the last tag, the suggested version, where the highlights go
	python3 scripts/repo/release.py --self-test
	python3 scripts/repo/release.py draft

tag: ## Tag main with the highlights and push: make tag V=X.Y.Z (release.yml publishes)
	python3 scripts/repo/release.py tag "$(V)"

# ---- housekeeping ----------------------------------------------------------

clean: ## Remove build outputs (keeps the caches and .reference/)
	rm -rf zig-out

clean-cache: ## Remove Zig's build cache, the part of .zig-cache that grows with every build
	rm -rf .zig-cache/o .zig-cache/h .zig-cache/z .zig-cache/tmp .zig-cache/global

distclean: clean ## Also remove .zig-cache (builds, traces, results; .reference/ is kept)
	rm -rf .zig-cache
